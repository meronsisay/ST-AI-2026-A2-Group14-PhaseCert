"""Publish versioned CPU corrective evidence from verified saved results."""

import argparse
import json
from collections import Counter
from datetime import datetime
from math import log, sqrt
from pathlib import Path
from statistics import fmean

from scipy.stats import binomtest, t

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_corrective import MANIFEST as NATIVE, RAW, verify_records
from .cpu_de_final import METHOD_LABELS, SEEDS, TASKS, VERIFIED_RESULTS, holm, paired, study_artifacts, summary
from .cpu_de_study import MANIFEST as OPTIMIZER
from .cpu_optimizer_exploratory import analyze, power_design
from .m2_protocol import read
from .m2_summary import atomic_text, table as table_lines
from .m3_stream import parse_visit
from .manifest import sha256, write_json
from .pack import tensor_units

OUT = ROOT / "runs/manifests/cpu-de-corrective-results.json"
EVIDENCE = ROOT / "runs/evidence/cpu-de-corrective.md"
PAPER = ROOT / "paper/draft.md"
WORKLOADS = ("short", "long")
TIMINGS = ("ttft_ms", "tpot_ms", "decode_tokens_per_second")
ARMS = ("penalty_only", "hard_verified")
METHODS = ("phasecert_de", "fp16", "q8_0", "q4_k", "q5_k", "activation", "gptq_cpu")
LABELS = {**METHOD_LABELS, "gptq_cpu": "Vendor GPTQ Int4, packed CPU"}


def table(columns, rows):
    return "\n".join(table_lines(columns, rows))


def native_visit(data, label, pack, *, archive=NATIVE, raw_root=RAW):
    from .cpu_de_final import verified_visit

    source = data["visits"][label]
    if source["status"] == "another failure":
        return {"name": label, "status": source["status"], "reason": source["reason"], "workloads": {}}
    row = verified_visit(data, archive, label, pack, raw_root=raw_root)
    if row["status"] in pilot.DONE:
        command = data["commands"][source["receipt"]["command_id"]]
        requests = parse_visit(command, pack, data["frozen_prompt_token_ids"], require_commit_covers_file=False)["requests"]
        for work in WORKLOADS:
            samples = [1000/r["tpot_ms"] for r in requests if r["workload"] == work and not r["warmup"]]
            row["workloads"][work]["server_decode_tokens_per_second"] = row["workloads"][work]["decode_tokens_per_second"]
            row["workloads"][work]["decode_tokens_per_second"] = fmean(samples)
    return {"name": label, **row}


def effective_bits(pack, eligible):
    from gguf import GGUFReader

    reader = GGUFReader(pack["path"])
    scope = [tensor for tensor in reader.tensors if tensor.name in eligible]
    weights = [tensor for tensor in reader.tensors if tensor.name.endswith(".weight")]
    if len(scope) != 196:
        raise ValueError("Unexpected block readback for effective bits")
    density = lambda group: 8*sum(t.n_bytes for t in group)/sum(t.n_elements for t in group)
    return {"eligible": density(scope), "all_weights": density(weights),
            "file_bytes": pack["total_file_bytes"],
            "formats": dict(Counter(x.tensor_type.name for x in scope))}


def vendor_bits(root, historical):
    from math import prod

    snapshot = root / "runs/raw/cpu-feasibility/quant-backend/recovery" / historical["identity"]["revision"]
    source = snapshot / "model.safetensors"
    if sha256(source) != historical["identity"]["weights_sha256"]:
        raise ValueError("Vendor weight bytes differ from the verified checkpoint")
    with source.open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
    payloads = Counter()
    original_weights = fixed_weights = fixed_weight_bytes = 0
    for name, item in header.items():
        suffix = name.rsplit(".", 1)[-1]
        if suffix in ("qweight", "qzeros", "scales", "g_idx"):
            begin, end = item["data_offsets"]
            payloads[suffix] += end - begin
        if suffix == "qweight":
            original_weights += 8*prod(item["shape"])
        elif suffix == "weight":
            begin, end = item["data_offsets"]
            fixed_weights += prod(item["shape"])
            fixed_weight_bytes += end - begin
    eligible_bytes = sum(payloads.values())
    return {"eligible": 8*eligible_bytes/original_weights,
            "all_weights": 8*(eligible_bytes + fixed_weight_bytes)/(original_weights + fixed_weights),
            "file_bytes": source.stat().st_size, "eligible_payload_bytes": dict(payloads),
            "fixed_weight_bytes": fixed_weight_bytes}


def metric_values(rows):
    metrics = {**{key: [row[key] for row in rows if row.get(key) is not None]
                  for key in ("peak_working_set_bytes", "peak_commit_bytes", "working_set_headroom_bytes")}}
    for work in WORKLOADS:
        for key in TIMINGS:
            metrics[f"{work}_{key}"] = [row["workloads"][work][key] for row in rows if row.get("workloads")]
    return {key: summary(values) for key, values in metrics.items()}


def effect(row):
    values = list(row["differences"].values())
    result = summary(values)
    if len(values) > 1:
        radius = t.ppf(.975, len(values)-1)*result["sd"]/sqrt(len(values))
        result["normal_difference_95_ci"] = [result["mean"] - radius, result["mean"] + radius]
    return result


def matches(data, planned, old):
    packs = {(seed, method): pack for method, seed, _, _, pack, _ in planned}
    eligible = tensor_units(read(pilot.SIGNOFF)["config"])
    bits = {}
    grouped = {}
    for ordered in data["plan"]["matched"]["order"]:
        seed, method, label = (ordered[field] for field in ("seed", "method", "visit"))
        if label not in data["visits"]:
            continue
        pack = packs[(seed, method)]
        if pack["sha256"] not in bits:
            bits[pack["sha256"]] = effective_bits(pack, eligible)
        key = (seed, method)
        prior = old[key]["quality"]
        row = grouped.setdefault(key, {"seed": seed, "method": method, "quality": prior,
                                       "bits": bits[pack["sha256"]], "visits": []})
        row["visits"].append(native_visit(data, label, pack))
    for row in grouped.values():
        row["deployment"] = metric_values(row["visits"])
        if len(row["visits"]) == 2 and all(r["status"] == "completed within cap" for r in row["visits"]):
            row["cap_status"] = "within on both visits"
        else:
            row["cap_status"] = " / ".join(r["status"] for r in row["visits"])
    close = {}
    for seed in SEEDS:
        left, right = grouped.get((seed, "phasecert_de")), grouped.get((seed, "activation"))
        if not left or not right:
            continue
        key = "peak_working_set_bytes"
        a, b = left["deployment"][key]["mean"], right["deployment"][key]["mean"]
        history = old[(seed, "phasecert_de")]["deployment"][key] - old[(seed, "activation")]["deployment"][key]
        delta = a-b if a is not None and b is not None else None
        close[str(seed)] = {"historical_delta_bytes": history, "fresh_delta_bytes": delta,
                            "exact_file_size": left["bits"]["file_bytes"] == right["bits"]["file_bytes"],
                            "within_margin": delta is not None and abs(delta) <= data["plan"]["matched"][
                                "same_draw_abs_mean_peak_tolerance_bytes"] and
                                all(row["cap_status"] == "within on both visits" for row in (left, right))}
    return list(grouped.values()), close


def matched_tests(rows):
    compared = ("phasecert_de", "activation")
    families = {"quality": {}, "deployment": {}}
    for field, keys in (("quality", TASKS), ("deployment", ("peak_working_set_bytes",
                        *(f"{work}_{key}" for work in WORKLOADS for key in TIMINGS)))):
        family = families[field]
        for key in keys:
            groups = [{str(r["seed"]): (r[field]["metrics"][key] if field == "quality" else r[field][key]["mean"])
                       for r in rows if r["method"] == arm and (field == "quality" or r[field][key]["n"] == 2)}
                      for arm in compared]
            row = paired(*groups, higher=(key in TASKS[2:] or key.endswith("tokens_per_second")))
            family[key] = {**row, "effect": effect(row)}
        holm(family)
    return families


def competitive(data, *, archive=NATIVE, raw_root=RAW):
    pairs = {}
    for seed, arms in data.get("competitive", {}).items():
        if arms["status"] != "complete":
            continue
        pair = pairs[seed] = {}
        for arm in ARMS:
            item = arms[arm]
            pack = item.get("pack")
            final = [native_visit(data, label, pack, archive=archive, raw_root=raw_root)
                     for label in item.get("visits", ())]
            screen = [native_visit(data, row["visit"], row["pack"], archive=archive, raw_root=raw_root)
                      for row in item["screening"]]
            build_seconds = sum(row["build"]["seconds"] for row in item["screening"]) if screen else item.get(
                "build", {}).get("seconds", 0)
            outcomes = {r["status"] for r in final}
            success = len(final) == 2 and outcomes == {"completed within cap"}
            metrics = metric_values(final)
            pair[arm] = {"map": pack["map_sha256"] if pack else None, "packed_bytes": pack["total_file_bytes"] if pack else None,
                         "screening": screen, "visits": final, "outcomes": dict(Counter(r["status"] for r in final)),
                         "screening_rejections": sum(r["rejected"] for r in item["screening"]),
                         "no_output": not pack, "oom": "confirmed OOM" in outcomes,
                         "classifiable": bool(pack and len(final) == 2 and
                                              outcomes <= (pilot.DONE | {"confirmed OOM"})),
                         "success": success, "violation": "completed over cap" in outcomes,
                         "mean_peak": metrics["peak_working_set_bytes"]["mean"],
                         "mean_headroom": metrics["working_set_headroom_bytes"]["mean"],
                         "seconds": {"packing": build_seconds, "screening": sum(r.get("seconds", 0) for r in screen),
                                     "independent_validation": sum(r.get("seconds", 0) for r in final),
                                     "optimizer": data["proposals"][seed]["penalty_seconds" if arm == ARMS[0] else "hard_seconds"]}}
    left, right = ({seed: pair[arm]["mean_headroom"] for seed, pair in pairs.items()
                    if pair[arm]["classifiable"] and sum(pair[arm]["outcomes"].get(key, 0) for key in pilot.DONE) == 2}
                   for arm in ARMS)
    comparison = paired(right, left, higher=True)
    holm({"headroom": comparison})
    discordance = Counter((pair[ARMS[0]]["oom"], pair[ARMS[1]]["oom"]) for pair in pairs.values()
                          if all(row["classifiable"] for row in pair.values()))
    a, b = discordance[True, False], discordance[False, True]
    return {"pairs": pairs, "headroom": {**comparison, "effect": effect(comparison)},
            "mcnemar": {"paired_draws": sum(discordance.values()), "penalty_only_oom": a, "hard_only_oom": b,
                        "p": binomtest(a, a+b).pvalue if a+b else (1.0 if discordance else None)}}


def collect(*, partial=False):
    planned, draws = study_artifacts()
    original = read(VERIFIED_RESULTS)
    native = read(NATIVE) if NATIVE.exists() else None
    rows, footprints, comparisons, memory = [], {}, {}, {}
    if native:
        if (not partial and (native.get("matched_status") != "complete"
                or any(native.get("competitive", {}).get(str(seed), {}).get("status") != "complete" for seed in SEEDS))):
            raise ValueError("The native corrective runs are incomplete")
        verify_records(native, planned)
        old = {(row["seed"], row["method"]): row for row in original["observations"]}
        rows, footprints = matches(native, planned, old)
        comparisons, memory = matched_tests(rows), competitive(native)
    portable = ROOT / "runs/manifests/cpu-gptq-packed-ov.json"
    packed = read(portable) if portable.exists() else None
    if not partial and (not native or not packed or packed.get("status") != "complete"
                        or any(packed["stages"].get(stage, {}).get("status") != "complete"
                               for stage in ("parity", "deployment", *TASKS))):
        raise ValueError("The corrective study is incomplete; use --partial to preserve a blocked result")
    if packed and packed["stages"].get("parity", {}).get("status") == "complete":
        if (packed["identity"].get("backend") != "openvino" or packed["identity"]["cap_bytes"] != pilot.CAP
                or packed["identity"]["historical_manifest_sha256"] != sha256(
                    ROOT / "runs/manifests/cpu-gptq-validation.json")):
            raise ValueError("The packed comparison does not bind to the frozen vendor checkpoint, workload and cap")
        historical = read(ROOT / "runs/manifests/cpu-gptq-validation.json")
        native_stage = packed["stages"]
        for key, receipt in native_stage.items():
            if receipt["status"] != "complete":
                continue
            for field in ("stdout", "stderr"):
                if sha256(ROOT / receipt[field]) != receipt["sha256"][field]:
                    raise ValueError(f"Packed GPTQ {key} raw receipt differs")
            raw_result = (ROOT / receipt["stdout"]).read_text(encoding="utf-8").splitlines()
            if not raw_result or json.loads(raw_result[-1])["result"] != receipt["measurement"]:
                raise ValueError(f"Packed GPTQ {key} summary differs from raw stdout")
            process_path = ROOT / receipt["process_receipt"]
            post_exit = read(process_path)
            peaks = ("peak_working_set_bytes", "peak_commit_bytes")
            fields = ("backend", "stage", "pid", "command", "exit_code", "snapshot_sha256", "workloads_sha256", *peaks)
            if (sha256(process_path) != receipt["sha256"]["process"]
                    or post_exit != {field: receipt[field] for field in fields}
                    or post_exit["backend"] != "openvino" or post_exit["stage"] != key
                    or post_exit["snapshot_sha256"] != historical["identity"]["weights_sha256"]
                    or post_exit["workloads_sha256"] != historical["identity"]["workloads_sha256"]
                    or any(type(post_exit[field]) is not int or post_exit[field] <= 0 for field in peaks)
                    or post_exit["exit_code"] != 0 or receipt["sleep_events"]):
                raise ValueError(f"Packed GPTQ {key} validity checks failed")
        proof = native_stage["parity"]["measurement"]
        if proof.get("compressed_cpu_projections") != 196 or proof.get("compressed_cpu_calls") != 392:
            raise ValueError("Missing packed dispatch evidence")
        vendor = native_stage.get("deployment")
        quality = {"metrics": {key: native_stage[key]["measurement"]["ppl" if key in TASKS[:2] else "accuracy"]
                               for key in TASKS if native_stage.get(key, {}).get("status") == "complete"}}
        visits = []
        if vendor and vendor["status"] == "complete":
            outcome = pilot.cap_result(vendor["peak_working_set_bytes"])
            if (type(vendor["peak_working_set_bytes"]) is not int or vendor["peak_working_set_bytes"] <= 0
                    or vendor["cap_status"] != outcome["status"]
                    or vendor["working_set_headroom_bytes"] != outcome["working_set_headroom_bytes"]):
                raise ValueError("Packed GPTQ cap decision differs from the recorded lifetime working set")
            visits.append({"status": vendor["cap_status"], "workloads": vendor["measurement"]["workloads"],
                           "receipt": vendor["stdout"], "peak_working_set_bytes": vendor["peak_working_set_bytes"],
                           "peak_commit_bytes": vendor["peak_commit_bytes"],
                           "working_set_headroom_bytes": vendor["working_set_headroom_bytes"]})
        rows.append({"seed": None, "method": "gptq_cpu", "quality": quality, "bits": vendor_bits(
            ROOT, historical), "visits": visits, "deployment": metric_values(visits),
                     "cap_status": vendor["cap_status"] if visits else "deployment pending"})
    proof_path = ROOT / "runs/manifests/cpu-resident-ceiling.json"
    live_path = ROOT / "runs/manifests/cpu-resident-ceiling-native.json"
    aten = ROOT / "runs/manifests/cpu-gptq-packed.json"
    command_seconds = Counter()
    if native:
        for command in native["commands"]:
            command_seconds[Path(command["argv"][0]).name] += command.get("wall_seconds", 0)
    return {"corrected_original_sha256": sha256(VERIFIED_RESULTS), "native_sha256": sha256(NATIVE) if native else None,
            "packed_sha256": sha256(portable) if packed else None,
            "rows": rows, "footprints": footprints, "matched_tests": comparisons, "competitive": memory,
            "optimizer_posthoc": analyze(read(OPTIMIZER)), "confirmatory_power": power_design(),
            "native_command_seconds": dict(command_seconds),
            "native_elapsed_seconds": (datetime.fromisoformat(native["updated_at"])
                                       - datetime.fromisoformat(native["started_at"])).total_seconds() if native else None,
            "packed": packed, "aten_parity": read(aten)["stages"].get("parity") if aten.exists() else None,
            "working_set_ceiling": read(proof_path) if proof_path.exists() else None,
            "working_set_ceiling_native": read(live_path).get("visits") if live_path.exists() else None,
            "frozen_plan": native["plan"] if native else None, "distinct_draws": sorted(draws), "partial": partial}


def number(value, places=3):
    return "n/r" if value is None else f"{value:,.{places}f}"


def mean_sd(values, scale=1, places=3):
    stat = summary(values)
    if stat["mean"] is None:
        return "n/r"
    center = number(stat["mean"]*scale, places)
    return center if len(values) == 1 else center + " ± " + number(stat["sd"]*scale, places)


def main_comparison(data):
    rows = []
    for method in METHODS:
        group = [row for row in data["rows"] if row["method"] == method]
        if not group:
            rows.append((LABELS[method], *("n/r",) * 12))
            continue
        is_calibration = group[0]["seed"] is not None
        quality = [mean_sd([row["quality"]["metrics"][task] for row in group if task in row["quality"]["metrics"]],
                           1 if task in TASKS[:2] else 100, 4 if task in TASKS[:2] else 2) for task in TASKS]
        visits = [visit for row in group for visit in row["visits"]]
        metrics = ("peak_working_set_bytes", "peak_commit_bytes", "working_set_headroom_bytes",
                   *(f"{work}_decode_tokens_per_second" for work in WORKLOADS))
        if is_calibration:
            stats = [mean_sd([row["deployment"][key]["mean"] for row in group if row["deployment"][key]["n"] == 2],
                             1e-6 if key.endswith("bytes") else 1) for key in metrics]
        else:
            stats = [mean_sd([x for row in group for x in _visit_metric(row["visits"], key)],
                             1e-6 if key.endswith("bytes") else 1) for key in metrics]
        decoded_bits = sorted({row["bits"]["eligible"] for row in group})
        bit_text = "–".join(number(v, 3) for v in (decoded_bits if len(decoded_bits) == 1 else
                                                 (decoded_bits[0], decoded_bits[-1])))
        pass_count = sum(row["status"] == "completed within cap" for row in visits)
        cap_text = f"{pass_count}/{len(visits)} within" if visits else "n/r"
        rows.append((LABELS[method], *quality, *stats, bit_text, cap_text))
    return table(("Method", "WikiText-2 PPL", "C4 PPL", "PIQA %", "HellaSwag %", "ARC-Easy %",
                  "Working set MB", "Commit MB", "Headroom MB", "Short tok/s", "Long tok/s",
                  "Bits/eligible weight", "Cap outcome"), rows)


def _visit_metric(visits, key):
    if key.endswith("_decode_tokens_per_second"):
        work = key.split("_", 1)[0]
        return [v["workloads"][work]["decode_tokens_per_second"] for v in visits if v.get("workloads")]
    return [visit[key] for visit in visits if visit.get(key) is not None]


def rate(n, d):
    if not d:
        return "n/r"
    ci = binomtest(n, d).proportion_ci()
    return f"{n}/{d} ({n/d:.0%}, 95% CI {ci.low:.0%}–{ci.high:.0%})"


def ablation_table(data):
    memory = data["competitive"]
    cases = memory.get("pairs", {})
    rows = []
    for arm in ARMS:
        values = [pair[arm] for pair in cases.values()]
        peaks = [row["mean_peak"] for row in values if row["mean_peak"] is not None]
        room = [row["mean_headroom"] for row in values if row["mean_headroom"] is not None]
        eligible = sum(r["classifiable"] for r in values)
        completed = sum(any(k in pilot.DONE for k in r["outcomes"]) for r in values)
        outcomes = (rate(sum(r["violation"] for r in values), completed),
                    rate(sum(r["oom"] for r in values if r["classifiable"]), eligible),
                    rate(sum(r["success"] for r in values), len(values)))
        costs = [sum(row["seconds"][key] for row in values) for key in
                 ("optimizer", "packing", "screening", "independent_validation")]
        rows.append((arm, mean_sd(peaks, 1e-6), mean_sd(room, 1e-6), *outcomes,
                     sum(row["screening_rejections"] for row in values), sum(r["no_output"] for r in values),
                     " / ".join(number(v, 2) for v in costs)))
    return table(("Arm", "Peak MB", "Headroom MB", "Over cap / completed", "OOM / classifiable",
                  "Successful / draws", "Verifier rejections", "No output",
                  "Total s: search / build / screen / final"), rows)


def paired_table(data):
    rows = []
    families = list(data["matched_tests"].items())
    if data["competitive"]:
        families.append(("competitive memory", {"headroom_bytes": data["competitive"]["headroom"]}))
    for family, values in families:
        for endpoint, row in values.items():
            stat = row["effect"]
            scale = 1e-6 if endpoint.endswith("bytes") else 100 if endpoint in TASKS[2:] else 1
            units = " (MB)" if endpoint.endswith("bytes") else " (pp)" if endpoint in TASKS[2:] else ""
            ci = stat.get("normal_difference_95_ci")
            means = [v*scale for v in row["differences"].values()]
            rows.append((family, endpoint + units, row["pairs"], f"{row['wins']}/{row['ties']}/{row['losses']}",
                         mean_sd(means, places=5), " to ".join(number(v*scale, 5) for v in ci) if ci else "n/r",
                         number(row["p_exact_two_sided"], 4), number(row.get("p_holm"), 4)))
    return table(("Family", "Endpoint", "Pairs", "Win/Tie/Loss", "Paired difference ± SD",
                  "95% t interval", "Exact p", "Holm p"), rows)


def details(data):
    rows = []
    for row in data["rows"]:
        for i, visit in enumerate(row["visits"], 1):
            work = visit.get("workloads", {})
            values = [number(work.get(w, {}).get(key), 3) for w in WORKLOADS for key in TIMINGS]
            mem = [number(visit[k]/1e6, 6) if visit.get(k) is not None else "n/r" for k in
                   ("peak_working_set_bytes", "peak_commit_bytes", "working_set_headroom_bytes")]
            receipt = visit.get("receipt")
            rows.append((row["seed"] or "fixed", LABELS[row["method"]], visit.get("name", i), *mem, *values,
                         visit["status"], f"[raw receipt](../../{receipt})" if receipt else "n/r"))
    return table(("Draw", "Method", "Fresh visit", "Working set MB", "Commit MB", "Headroom MB",
                  "Short TTFT ms", "Short TPOT ms", "Short tok/s", "Long TTFT ms", "Long TPOT ms", "Long tok/s",
                  "Cap decision", "Source"), rows)


def encoding_table(data):
    rows = []
    for method in METHODS:
        group = [row["bits"] for row in data["rows"] if row["method"] == method]
        if not group:
            continue
        def range_of(field, places):
            values = [row[field] for row in group if row.get(field) is not None]
            return "–".join(dict.fromkeys(number(value, places) for value in (min(values), max(values)))) if values else "n/r"

        rows.append((LABELS[method], range_of("eligible", 5), range_of("all_weights", 5),
                     range_of("file_bytes", 0), "vendor safetensors" if method == "gptq_cpu" else "GGUF"))
    return table(("Method", "Bits per eligible weight", "Bits per weight across all .weight tensors",
                  "Serialized file bytes", "Container"), rows)


def headline(data):
    proof = (data["packed"] or {}).get("stages", {}).get("parity", {})
    metrics = proof.get("measurement") or {}
    vendor_note = (
        f"The OpenVINO CPU profiler recorded {metrics['compressed_cpu_calls']} vectorized compressed calls over prefill "
        f"and one decode step ({', '.join(metrics['compressed_cpu_primitives'])}). "
        f"Maximum logit RMS difference across the two parity prompts was "
        f"{max(row['rms'] for row in metrics['logits'].values()):.5f}, and all 16 checked greedy token IDs matched. "
        "The tied output head uses a floating-point linear path."
        if "compressed_cpu_calls" in metrics else
        "The historical Torch FP32 GPTQ reference remains separate. An optimized result is shown only after packed-kernel parity.")
    return (
        "The corrective comparison applies the same 1,600,000,000-byte acceptance threshold to all fresh workers. "
        "The main sessions observe the operating system's lifetime peak including loading. "
        "Rows that exceed the threshold are references. Decode rates use the mean per-request reciprocal TPOT "
        "with 63 intervals between 64 token arrivals. Native HTTP timing includes transport. "
        "The packed vendor worker records the input preparation and completion of each token in process. "
        "The native model uses its original FP16 KV settings. Vendor cache and operator details remain a backend difference. "
        + vendor_note)


def render(data):
    lines = ["# PhaseCert-DE corrective CPU study", "", headline(data), "",
             "Native quality uses the frozen 16/16 perplexity windows and 128 items for each of the three accuracy tasks. "
             "PhaseCert-DE and paired activation results report mean ± sample SD over the three calibration draws. "
             "Fixed baseline latency and memory SD describe fresh process repetitions. Fixed quality appears once. "
             "Native effective bits count quantization metadata within eligible tensor payloads and exclude fixed tensors "
             "and container overhead. Vendor effective bits include stored scales, packed zero points and group indices. "
             "The all-weight scope adds each serialized .weight tensor once, including the tied embedding where applicable. "
             "Container metadata and bias tensors are outside the per-weight calculation.", "",
             main_comparison(data), "", "## Encoded precision", "", encoding_table(data), "",
             "## Backend and live-ceiling evidence", ""]
    packed = data["packed"]
    aten = data["aten_parity"] or {}
    if aten.get("status") == "complete":
        proof = aten["measurement"]
        lines += [f"The local Torch 2.6 ATen path passed parity with "
                  f"{proof['operator_counts']['aten::_weight_int4pack_mm_for_cpu']} packed calls. Its parity run took "
                  f"{number(aten['wall_seconds'], 2)} s. The pinned PyTorch x86 SIMD specialization excludes the "
                  "Windows MSVC path. This result establishes packed compatibility on this machine. "
                  "[Pinned PyTorch kernel](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/cpu/int4mm_kernel.cpp)", ""]
    if packed:
        for stage, stage_row in packed["stages"].items():
            lines += [f"- {stage}: {stage_row['status']}, {number(stage_row['wall_seconds'], 2)} s. "
                      f"[Worker output](../../{stage_row['stdout']}) · [Worker counters](../../{stage_row['stderr']})"
                      + (f" · [Post-exit process receipt](../../{stage_row['process_receipt']})"
                         if stage_row.get("process_receipt") else "")]
        lines += [""]
        for stage, attempts in packed["attempts"].items():
            for row in attempts:
                if row["status"] != "complete":
                    lines += [f"- Rejected {stage} attempt. Exit code {row['exit_code']}. "
                              f"{number(row['wall_seconds'], 2)} s. "
                              f"[Worker output](../../{row['stdout']}) and [stderr](../../{row['stderr']})."]
        lines += [""]
    if data["working_set_ceiling"]:
        ceiling = data["working_set_ceiling"]
        probe = ceiling["results"]
        failed_checks = [key for key, passed in ceiling.get("checks", {}).items() if not passed]
        status = ("The bounded probe substantiated the ceiling under that workload." if not failed_checks
                  else "The bounded probe did not establish reliable enforcement. Failed checks: "
                       + ", ".join(failed_checks) + ".")
        lines += [
            "A suspended-child Windows probe installed QUOTA_LIMITS_HARDWS_MAX_ENABLE before resuming. "
            f"With {probe[1]['touched_bytes']:,} bytes touched, the uncapped worker peaked at "
            f"{probe[0]['peak_working_set_bytes']:,} and the 256 MiB capped worker at "
            f"{probe[1]['peak_working_set_bytes']:,} working-set bytes. Windows also accepted exactly "
            f"{probe[2]['accepted_settings']['maximum_bytes']:,} bytes. Peak commit remained a separate counter. "
            "The hardware probe measures pageable process working set and the cap changes paging behavior. "
            + status + " "
            "[Probe receipt](../manifests/cpu-resident-ceiling.json) "
            "[Windows API](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-setprocessworkingsetsizeex)", "",
        ]
    if data["working_set_ceiling_native"]:
        capped = data["working_set_ceiling_native"].get("capped-q8_0", {})
        lines += [f"A separate live-capped Q8_0 workload visit returned {capped.get('status', 'n/r')}, with "
                  f"peak working set {number(capped.get('peak_working_set_bytes'), 0)} bytes and process commit "
                  f"{number(capped.get('peak_commit_bytes'), 0)} bytes. The common comparison retains its "
                  "measured acceptance gate and does not pool the capped run. "
                  "[Separate visit evidence](../manifests/cpu-resident-ceiling-native.json)", ""]
    times = data["native_command_seconds"]
    lines += ["## Recorded computation", "",
              f"The native corrective session took {number(data['native_elapsed_seconds'], 2)} s from its "
              "initial manifest to the final checkpoint. The subprocess totals below include warm-ups and failed "
              "attempts. Cache verification, solver setup and report replay are outside those command totals.", "",
              table(("Native executable", "Summed command seconds"), [(exe, number(sec, 2)) for exe, sec in times.items()]),
              "", "## Matched footprints", ""]
    rows = [(seed, row["historical_delta_bytes"], row["fresh_delta_bytes"], row["exact_file_size"], row["within_margin"])
            for seed, row in data["footprints"].items()]
    lines += ["DE minus activation. The frozen descriptive matching margin is 5,000,000 bytes and both fresh visits per method must pass.", "",
              table(("Draw", "Historical RSS delta B", "Fresh mean RSS delta B", "Identical file bytes", "Close footprint"), rows),
              "", "## Individual fresh visits", "", details(data), "", "## Competitive memory-certificate ablation", "",
              "Starts, seeds, profiles, format space, mutation and crossover are shared. Each arm scores 9,696 candidates "
              "over three allocation attempts per draw. The soft arm selects using predicted RAM and never screens a "
              "candidate during selection. The hard arm uses encoded-byte repair and measures proposals in descending "
              "file-limit order before selection. The adaptive mutation function and constants are shared. "
              "In the unconstrained penalty arm the encoded-repair violation indicator remains zero, so its "
              "scale stays at 0.85. The comparison estimates the effect of the entire enforcement policy and "
              "does not isolate the measured gate alone. Final deployments are separate, in ABBA or BAAB order.", "",
              ablation_table(data), ""]
    if data["frozen_plan"]:
        rules = data["frozen_plan"]["ablation"]
        proxy = data["frozen_plan"]["training_proxy"]
        lines += [f"The proxy adds the median fixed-prefix uniform-control residual of "
                  f"{proxy['overhead_bytes']:,} bytes to encoded size. The selected penalty is "
                  f"λ = {rules['lambda']}; the table preserves every predeclared development-grid outcome. "
                  "The hard file boundaries start from the same proxy target and then tighten by 32 MiB per attempt.",
                  "", table(("λ", "Development winning map", "Predicted peak working set B"),
                            [(row["lambda"], row["chosen_map"][:12] if row["chosen_map"] else "no mixed map",
                              number(row["estimated_peak_bytes"], 0)) for row in rules["development_sensitivity"]]), ""]
    outcomes = []
    for seed, case in data["competitive"].get("pairs", {}).items():
        for arm, row in case.items():
            outcomes.append((seed, arm,
                             " / ".join(number(v["peak_working_set_bytes"]/1e6, 6)
                                        if v.get("peak_working_set_bytes") is not None else "n/r" for v in row["visits"]),
                             " / ".join(number(v["peak_commit_bytes"]/1e6, 6)
                                        if v.get("peak_commit_bytes") is not None else "n/r" for v in row["visits"]),
                             " / ".join(number(v["working_set_headroom_bytes"]/1e6, 6)
                                        if v.get("working_set_headroom_bytes") is not None else "n/r" for v in row["visits"]),
                             row["success"]))
    lines += [table(("Draw", "Arm", "Final RSS MB by visit", "Final commit MB by visit", "Headroom MB by visit",
                     "Both within cap"), outcomes), ""]
    for seed, case in data["competitive"].get("pairs", {}).items():
        for arm, row in case.items():
            final = ", ".join(f"[{v['status']}](../../{v['receipt']})" if v.get("receipt") else v["status"] for v in row["visits"])
            screen = ", ".join(f"[{v['status']}](../../{v['receipt']})" if v.get("receipt") else v["status"] for v in row["screening"])
            if final or screen:
                lines.append(f"- {seed}, {arm}. Map {row['map'][:12] if row['map'] else 'none'}, "
                             f"{number(row['packed_bytes'], 0)} packed bytes. Final visits {final or 'none'}. Screening {screen or 'none'}.")
    lines += ["", "The over-cap denominator counts draws with a completed visit, the OOM denominator counts draws with "
              "classifiable outcomes on both scheduled visits for that arm, and success requires both visits within cap. "
              "Means use completed visits. Confidence intervals on rates are exact binomial intervals over draws. "
              "The build column covers recorded candidate materialization, including its cache checks. The quantizer "
              "subprocess total is recorded separately. Screening durations cover model requests only. "
              "The original two-candidate selection-policy ablation is archived separately.", "",
              "## Paired statistical analysis", "",
              "The technical visits are averaged within a draw. Differences are DE minus activation, or hard minus "
              "penalty for headroom. Exact equalities are ties and are omitted in the two-sided signed-rank test. "
              "Holm is applied separately to the five quality tests and the seven deployment tests. "
              "The headroom test is separate. Small-sample t intervals assume approximately normal paired differences "
              "and are descriptive at three draws.", "", paired_table(data), ""]
    if data["competitive"]:
        oom = data["competitive"]["mcnemar"]
        lines += [f"Exact paired McNemar for actual OOM used {oom['paired_draws']} draws, with "
                  f"{oom['penalty_only_oom']} penalty-only and {oom['hard_only_oom']} hard-only OOM outcomes "
                  f"(p = {number(oom['p'], 4)}).", ""]
    opt = data["optimizer_posthoc"]
    rows = []
    for arm, item in opt["performance"].items():
        hits = list(item["first_hit_successful_generations"].values())
        from statistics import median

        rows.append((arm, item["successes"], median(hits), number(item["gap_area"]["mean"], 2),
                     number(item["over_cap_fraction"]*100, 3), number(item["repair_moves"]["mean"], 2),
                     number(item["repair_options"]["mean"], 2), number(item["seconds"]["mean"], 4),
                     number(item["final_gap"]["mean"], 2)))
    lines += ["## Post-hoc optimizer analysis", "",
              "All 120 seed trajectories are included. The first-hit generation identifies a batch, and misses rank "
              "after the last batch. Gap area is the average trapezoidal gap over the recorded evaluation grid. "
              "The six post-hoc endpoints crossed with three comparators share one Holm family. "
              "The archived final-fitness comparison is kept separate. All statements are conditional on the single fixed profile.", "",
              table(("Arm", "Exact hits", "Median first hit generation (successes)", "Gap area", "Pre-repair over cap %",
                     "Mean moves", "Mean repair options", "Mean seconds", "Mean final gap"), rows), ""]
    rows = [(key, r["pairs"], f"{r['wins']}/{r['ties']}/{r['losses']}",
             mean_sd(list(r["differences"].values()), places=6),
             number(r["p_exact_two_sided"], 9), number(r.get("p_holm"), 9)) for key, r in opt["exploratory_family"].items()]
    quality = {(row["seed"], row["method"]): row["quality"]["metrics"] for row in data["rows"]
               if row["seed"] is not None}
    exploratory_log_ppl = [
        fmean(log(quality[seed, "phasecert_de"][task]/quality[seed, "activation"][task]) for task in TASKS[:2])
        for seed in SEEDS if all((seed, method) in quality for method in ("phasecert_de", "activation"))
    ]
    lines += [table(("Comparison / endpoint", "Seed pairs", "Win/Tie/Loss", "DE minus comparator (mean and SD)",
                     "Exact p", "Holm p"), rows), "",
              "## Prospective study planning", "",
              f"The exploratory paired log-PPL estimate was {mean_sd(exploratory_log_ppl, places=6)}. "
              "The 1% planning effect is a practical target. The pilot offers little precision for the across-draw "
              "SD and does not supply evidence that this effect will occur.", "",
              "Primary endpoint is equal-weight mean log PPL across the two frozen corpora, comparing PhaseCert-DE "
              "with fixed-count activation sensitivity under the measured cap and 5 MB paired footprint margin. "
              "This values intrinsic predictive fidelity across domains without selecting the favorable corpus. "
              "The planning effect is a 1% lower geometric-mean PPL. The exact two-sided signed-rank rejection "
              "region is simulated under normal paired log-PPL differences, with power for a favorable rejection.", "",
              table(("Usable pairs", "Assumed SD of paired log PPL", "Estimated power", "Monte Carlo 95% half-width"),
                    [(x["n"], x["assumed_sd"], number(x["power"], 3), number(x["simulation_half_width"], 4))
                     for x in data["confirmatory_power"]]), "",
              "Proposed fixed schedule is 28 fresh TRAIN seeds 2027011401–2027011428. The experiment runs all 28. "
              "Disjoint rows and token windows must be frozen before profile generation, including separation from "
              "the current draws and validation windows. A replacement schedule, if needed for duplicate windows, "
              "must be frozen before inspecting quality. Predeclare the primary test at two-sided alpha 0.05. "
              "Drop zero signed ranks, report unmatched cases and failures separately, and use a single Holm family "
              "for the two individual PPL endpoints, the three zero-shot accuracies, short and long TTFT, TPOT and "
              "decode rates, and peak working set. The 1% planning effect and raw interval must accompany any "
              "significance claim. At SD 0.015, 24 usable pairs give about 87% power. At SD 0.020, even 28 usable pairs "
              "give only about 70%. Use the footprint margin as an inclusion rule fixed in advance and report all "
              "excluded draws and success rates. No outcome-based top-up. The inference conditions on the frozen "
              "validation corpora and the held workload.", "",
              "Each proposed draw needs its own FP16 TRAIN reference, 84 KL profiles, activation scores, "
              "two verified artifacts, two interleaved visits per arm, and the same five frozen validation tasks. "
              "Budget 64–79 h at 2.3–2.8 h per draw with shared profile packing. With two distinct packed artifacts "
              "and a 1.55 GB reference per draw, retaining everything would occupy up to about 120 GB plus scratch. "
              "A one-profile spool, batched reference retention, and archived deterministic receipts can reduce "
              "scratch demand if independently approved. No additional draws are part of the corrective pass.", "",
              "[Native protocol](../manifests/cpu-de-corrective-plan.json) · "
              "[Native visits and candidate receipts](../manifests/cpu-de-corrective.json) · "
              "[Versioned results](../manifests/cpu-de-corrective-results.json)"]
    return "\n".join(lines).rstrip() + "\n"


def update_paper(data, path=PAPER):
    start = "<!-- cpu-de-corrective begin -->"
    end = "<!-- cpu-de-corrective end -->"
    text = path.read_text(encoding="utf-8")
    heading = "### 4.3 Limitations\n"
    if text.count(start) != text.count(end) or text.count(start) > 1 or text.count(heading) != 1:
        raise ValueError("Cannot identify the single bounded manuscript insertion")
    block = "\n\n".join((
        start, "#### 4.2.7 Corrective CPU comparison",
        headline(data),
        "**Table 7.** Corrective benchmark on the same frozen quality subsets. Accuracy is shown in percent, "
        "memory in decimal MB, throughput in tokens/s. Dispersion is across calibration draws for PhaseCert-DE "
        "and activation sensitivity, and across fresh visits for the fixed native baselines.",
        main_comparison(data),
        "**Table 8.** Competitive memory-certificate ablation. Independent final visits are distinct from candidate screening.",
        ablation_table(data),
        "**Table 9.** Paired comparisons with technical visits aggregated within each draw. The t intervals assume "
        "normal paired differences and are descriptive with this sample. Exact ties contribute to Win/Tie/Loss and are "
        "omitted from signed ranks.",
        paired_table(data),
        "The original two-candidate ablation is retained in Table 6. The corrective soft comparator now searches "
        "with DE over the same precision menu, common seeds and candidate budget. Its penalty coefficient was "
        "selected on the archived fixed TRAIN prefix and frozen before the paired deployments. The close-footprint "
        "comparison uses a predeclared 5 MB margin and two interleaved visits per method and draw. "
        "Exploratory seed-level convergence comparisons use the full Holm family. They do not identify deployment "
        "superiority. The evidence report gives individual receipts and the separate confirmatory design.",
        "[Corrected original evidence replay](../runs/evidence/cpu-de-final-verified.md) · "
        "[Corrective evidence and independent study design](../runs/evidence/cpu-de-corrective.md)",
        end,
    ))
    if start in text:
        i, j = text.index(start), text.index(end) + len(end)
        if j <= i:
            raise ValueError("Corrective manuscript markers are out of order")
        updated = text[:i] + block + text[j:]
    else:
        updated = text.replace(heading, block + "\n\n" + heading, 1)
    if updated != text:
        atomic_text(path, updated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--update-paper", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    data = collect(partial=args.partial)
    text = render(data)
    if args.verify:
        if data != read(OUT) or text != EVIDENCE.read_text(encoding="utf-8"):
            raise ValueError("Corrective results do not reproduce")
    else:
        if args.partial and OUT.exists() and not read(OUT)["partial"]:
            raise ValueError("A partial report cannot replace complete evidence")
        write_json(OUT, data)
        atomic_text(EVIDENCE, text)
        if args.update_paper:
            update_paper(data)
    print(f"Verified corrective evidence for {len(data['rows'])} method/draw rows.")


if __name__ == "__main__":
    main()
