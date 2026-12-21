"""Join the frozen PhaseCert-DE draw, validation and deployment receipts."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev

from scipy.stats import binomtest

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_calibration import PATH as SAVED_DRAW
from .cpu_de_study import MANIFEST as OPTIMIZER, paired_objectives
from .cpu_study_validation import NAME as VALIDATION, OUTPUT, SPEC
from .m2_protocol import fingerprint, read
from .m2_summary import atomic_text, table
from .m3_stream import request_key
from .manifest import now, sha256, write_json

PLAN_PATH = ROOT / "runs/manifests/cpu-de-final-plan.json"
RESULTS_PATH = ROOT / "runs/manifests/cpu-de-final.json"
EVIDENCE = ROOT / "runs/evidence/cpu-de-final.md"
VERIFIED_RESULTS = ROOT / "runs/manifests/cpu-de-final-verified.json"
VERIFIED_EVIDENCE = ROOT / "runs/evidence/cpu-de-final-verified.md"
PAPER = ROOT / "paper/draft.md"
SEEDS = (2026121201, 2026121202, 2026121203)
BASELINES = ("fp16", "q8_0", "q4_k", "q5_k")
TASKS = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
DRAW_LABELS = ("phasecert_de", "activation")
METHODS = (*DRAW_LABELS, *BASELINES)
ARMS = ("penalty_only", "hard_verified")
QUALITY = {"wikitext2": "ppl", "c4": "ppl", **dict.fromkeys(TASKS[2:], "accuracy")}
METHOD_LABELS = {"phasecert_de": "PhaseCert-DE", "activation": "Activation sensitivity", "fp16": "FP16",
                 "q4_k": "Uniform Q4_K", "q5_k": "Uniform Q5_K", "q8_0": "Uniform Q8_0"}


def freeze_plan():
    """Freeze pair membership and analysis rules before checking new outcomes."""
    plan = {
        "optimizer_sha256": sha256(OPTIMIZER), "saved_random_draw_sha256": sha256(SAVED_DRAW),
        "validation_inputs_sha256": sha256(SPEC), "calibration_seeds": list(SEEDS),
        "fixed_prefix": "descriptive only, excluded from calibration statistics",
        "optimizer_seed": read(OPTIMIZER)["identity"]["plan"]["fixed_deployment_seed"],
        "deployment_rule": "first mixed PhaseCert-DE proposal passing both packed-byte and measured working-set gates over frozen descending file budgets",
        "working_set_cap_bytes": pilot.CAP, "validation": "16 windows per PPL corpus and 128 items per accuracy task",
        "paired_quality_and_runtime": "PhaseCert-DE versus same-draw activation control",
        "paired_memory_ablation": "hard verified versus penalty only, independent deployments within draw",
        "endpoint_directions": {"PPL": "lower", "accuracy": "higher", "working_set": "lower", "decode_speed": "higher",
                                "TTFT": "lower", "TPOT": "lower", "headroom": "higher"},
        "ties": "exact equality in saved endpoint units; omit zero differences from signed ranks",
        "signed_rank": "exact two-sided sign permutations with averaged absolute ranks; no test without any nonzero differences",
        "multiplicity": "Holm within the five quality endpoints and the seven deployment endpoints; separate memory-ablation headroom endpoint",
        "oom": "exact McNemar among pairs where both independently tested artifacts have classifiable OOM outcomes",
        "missing": "retain explicit missing, invalid, or no eligible outcome; omit only from paired endpoint statistics requiring both values",
        "dispersion": "sample SD across independent random draws, descriptive range; exact 95% binomial intervals for deployment rates",
    }
    if PLAN_PATH.exists():
        if read(PLAN_PATH)["plan"] != plan:
            raise ValueError("Frozen PhaseCert-DE comparison protocol differs")
    else:
        write_json(PLAN_PATH, {"frozen_at": now(), "plan": plan})
    return plan


def draw_path(seed):
    if seed == SEEDS[0]:
        return SAVED_DRAW
    return ROOT / "runs/manifests" / f"cpu-de-study-3-seed-{seed}.json"


def verify_selection_budget(draw, row, signed):
    from .cpu_de_study import problem_for

    pilot.verify_runtime_cap(draw)
    plan, artifact = draw["plan"], row["pack"]
    reductions = signed["plan"]["packed_budget_reductions_bytes"]
    original_cap = signed["frozen_targets"]["packed_file_bytes_cap"]
    if plan["packed_cap_bytes"] != original_cap or plan["budget_reductions_bytes"] not in (reductions, reductions[1:]):
        raise ValueError("Selected DE file limits differ from the frozen budgets")
    ordered_budgets = [original_cap - reduction for reduction in plan["budget_reductions_bytes"]]
    label = draw["phase_selection"]
    index = int(label.removeprefix("phase-draw-"))
    if not 0 <= index < len(ordered_budgets) or label != f"phase-draw-{index}":
        raise ValueError("Invalid selected DE budget slot")
    budget = row["packed_budget_bytes"]
    formats = artifact["unit_map"]
    if (budget != ordered_budgets[index] or budget > original_cap - reductions[1]
            or row["map_sha256"] != fingerprint(formats) or artifact["map_sha256"] != row["map_sha256"]
            or row["unit_map"] != formats or len(set(formats.values())) < 2
            or row.get("selection_status") != "memory-verified"):
        raise ValueError("Selected DE map or frozen byte budget differs")
    problem = problem_for(signed, draw["draw_losses"], budget)
    encoded = problem.bytes(problem.vector(formats))
    if not 0 < encoded == artifact["total_file_bytes"] <= budget:
        raise ValueError("Selected DE encoded bytes or realized size exceed or differ from the frozen budget")


def study_artifacts(*, partial=False):
    """Return labels with their verified source manifests and deployment identities."""
    plan = freeze_plan()
    pilot_data = read(pilot.PATH)
    signed = read(pilot.SIGNOFF)
    signed_digest = sha256(pilot.SIGNOFF)
    pilot.verify_runtime_cap(pilot_data)
    if (pilot_data["archived_signoff_sha256"] != signed_digest
            or pilot_data["inputs"] != signed["inputs"]
            or pilot_data["frozen_prompt_token_ids"] != signed["frozen_prompt_token_ids"]):
        raise ValueError("Pilot model or workload differs from the signed protocol")
    cases = {}
    calibration_windows = set()
    validation = read(SPEC)
    validation_windows = {h for dataset in validation["datasets"].values() for span in dataset.get("spans", [])
                          for h in span["window_sha256"]}
    for seed in SEEDS:
        path = draw_path(seed)
        if not path.exists():
            if partial:
                continue
            raise ValueError(f"Missing paired calibration case {seed}")
        draw = read(path)
        pilot.verify_runtime_cap(draw)
        if (draw["archived_signoff_sha256"] != signed_digest or draw["inputs"] != signed["inputs"]
                or draw["frozen_prompt_token_ids"] != signed["frozen_prompt_token_ids"]):
            raise ValueError(f"Draw {seed} inputs or frozen prompt IDs differ from the signed protocol")
        if not draw.get("draw") or (draw.get("ablation") or {}).get("status") != "complete":
            if partial:
                continue
            raise ValueError(f"Paired draw {seed} has not finished")
        windows = set(draw["draw"]["windows"])
        if draw["draw"]["seed"] != seed or len(windows) != 20 or windows & (calibration_windows | validation_windows):
            raise ValueError(f"Calibration identity or subset separation failed for draw {seed}")
        calibration_windows.update(windows)
        if seed != SEEDS[0] and (draw["plan"].get("de_seed") != plan["optimizer_seed"]
                                  or draw["ablation_definition"].get("optimizer_seed") != plan["optimizer_seed"]):
            raise ValueError(f"Draw {seed} did not use the frozen PhaseCert-DE seed")
        cases[seed] = draw
    observations = []
    for label in BASELINES:
        observations.append((label, None, pilot.PATH, pilot_data, pilot_data["artifacts"][label], label))
    for seed, draw in cases.items():
        selected = draw.get("phase_selection")
        if selected:
            row = draw["phase_attempts"][selected]
            verify_selection_budget(draw, row, signed)
            if seed == SEEDS[0]:
                optimizer = read(OPTIMIZER)
                proposal = optimizer["runs"][str(plan["optimizer_seed"])]["phasecert_de"]
                if row["unit_map"] != proposal["allocation"] or row["map_sha256"] != proposal["map_sha256"]:
                    raise ValueError("Prior randomized draw cannot be reused for the selected DE artifact")
            elif row.get("optimizer") != "PhaseCert-DE":
                raise ValueError("Selected calibration artifact came from a different allocator")
            observations.append(("phasecert_de", seed, draw_path(seed), draw, row["pack"], selected))
        else:
            observations.append(("phasecert_de", seed, draw_path(seed), draw, None, None))
        observations.append(("activation", seed, draw_path(seed), draw, draw["activation_pack"], "activation-new-draw"))
    return observations, cases


def verified_visit(draw, archive, name, artifact=None, *, raw_root=None):
    pilot.verify_runtime_cap(draw)
    visit = draw["visits"][name]
    artifact = artifact or {"path": visit["gguf_path"], "sha256": visit["gguf_sha256"],
                            "total_file_bytes": Path(visit["gguf_path"]).stat().st_size}
    if (visit.get("gguf_sha256", artifact["sha256"]) != artifact["sha256"]
            or Path(visit.get("gguf_path", artifact["path"])).resolve() != Path(artifact["path"]).resolve()):
        raise ValueError(f"Visit {name} belongs to a different artifact")
    receipt = visit.get("receipt") or {}
    ids = visit.get("command_ids") or []
    command_id = receipt.get("command_id")
    if (not ids or type(command_id) is not int or not 0 <= command_id < len(draw["commands"])
            or ids[-1] != command_id or receipt.get("sleep_events") != []):
        raise ValueError(f"Missing or invalid deployment receipt for {name}")
    raw = raw_root or (pilot.RAW if archive == pilot.PATH else
           ROOT / "runs/raw/cpu-calibration-draw" if archive == SAVED_DRAW else
           ROOT / "runs/raw/cpu-study" / archive.stem)
    receipt_path = raw / "commands" / f"{command_id:06}.json"
    command = draw["commands"][command_id]
    key = request_key(draw["inputs"], artifact, f"pilot-{name}", draw["frozen_prompt_token_ids"])
    if (not receipt_path.is_file() or read(receipt_path) != command or command.get("command_id") != command_id
            or command.get("job_key") != key or receipt.get("key") != key or receipt.get("timing") is not True
            or Path(command["argv"][2]).resolve() != Path(artifact["path"]).resolve()):
        raise ValueError(f"Independent command receipt differs for {name}")
    measured = pilot.visit_result(command, artifact, draw["frozen_prompt_token_ids"])
    fields = ("status", "peak_working_set_bytes", "peak_commit_bytes", "working_set_headroom_bytes", "workloads")
    if receipt.get("measurement") != measured or any(visit.get(key) != measured.get(key) for key in fields):
        raise ValueError(f"Saved summary differs from the authoritative raw measurement for {name}")
    if measured["status"] in pilot.DONE:
        peak = measured.get("peak_working_set_bytes")
        if type(peak) is not int or peak <= 0 or any(measured[key] != value for key, value in pilot.cap_result(peak).items()):
            raise ValueError(f"Invalid measured working set or headroom for {name}")
    return {"archive": archive.relative_to(ROOT).as_posix(), "visit": name,
            "receipt": receipt_path.relative_to(ROOT).as_posix(), "seconds": command["wall_seconds"],
            "gguf_sha256": artifact["sha256"], **{key: measured.get(key) for key in fields}}


def quality_for(artifact, *, partial):
    path = OUTPUT / f"{artifact['sha256']}-scores.json"
    if not path.exists() and partial:
        return None
    data = read(path)
    if data["validation_manifest_sha256"] != sha256(SPEC) or data["artifact"]["sha256"] != artifact["sha256"]:
        raise ValueError(f"Validation result belongs to another artifact or protocol: {path}")
    return {"source": path.relative_to(ROOT).as_posix(), "metrics": {k: data["results"][k][v] for k, v in QUALITY.items()}}


def summary(values):
    return {"n": len(values), "mean": fmean(values) if values else None, "sd": stdev(values) if len(values) > 1 else None,
            "range": [min(values), max(values)] if values else None}


def paired(first, second, *, higher=False):
    common = sorted(first.keys() & second.keys())
    if not common:
        return {"pairs": 0, "wins": 0, "ties": 0, "losses": 0, "differences": {}, "p_exact_two_sided": None}
    differences = {seed: first[seed]-second[seed] for seed in common}
    direction = -1 if higher else 1
    result = paired_objectives({seed: direction*first[seed] for seed in common},
                               {seed: direction*second[seed] for seed in common})
    if not result["nonzero_pairs"]:
        result["p_exact_two_sided"] = None
    return {**result, "differences": differences, "raw_difference_summary": summary(list(differences.values()))}


def holm(family):
    tests = sorted((entry for entry in family.values() if entry["p_exact_two_sided"] is not None),
                   key=lambda entry: entry["p_exact_two_sided"])
    last = 0
    for factor, entry in zip(range(len(family), 0, -1), tests):
        last = max(last, min(1, entry["p_exact_two_sided"] * factor))
        entry["p_holm"] = last


def comparison(rows):
    def subset(method, value):
        return {str(row["seed"]): value(row) for row in rows if row["method"] == method and value(row) is not None}

    quality = {}
    for task, key in QUALITY.items():
        phase = subset("phasecert_de", lambda row: (row["quality"] or {}).get("metrics", {}).get(task))
        activation = subset("activation", lambda row: (row["quality"] or {}).get("metrics", {}).get(task))
        quality[task] = paired(phase, activation, higher=key == "accuracy")
    deployment = {}
    for workload in ("short", "long"):
        for metric in ("ttft_ms", "tpot_ms", "decode_tokens_per_second"):
            def get(row):
                return (row["deployment"].get("workloads") or {}).get(workload, {}).get(metric)
            deployment[f"{workload}_{metric}"] = paired(subset("phasecert_de", get), subset("activation", get),
                                                        higher=metric == "decode_tokens_per_second")
    deployment["peak_working_set_bytes"] = paired(
        subset("phasecert_de", lambda row: row["deployment"].get("peak_working_set_bytes")),
        subset("activation", lambda row: row["deployment"].get("peak_working_set_bytes")))
    holm(quality)
    holm(deployment)
    return {"quality": quality, "deployment": deployment}


def memory_ablation(cases):
    paired_data = {}
    for seed, draw in cases.items():
        paired_data[str(seed)] = comparison = {}
        for arm in ARMS:
            record = draw["ablation"]["arms"][arm]
            deployed = record["deployment_visit"]
            measurement = (verified_visit(draw, draw_path(seed), deployed) if deployed else {"status": "no eligible output"})
            if measurement["status"] != record["deployment_status"]:
                raise ValueError("Memory ablation outcome differs from paired receipt")
            comparison[arm] = {**measurement, "verifier_rejections": sum(v["verifier_rejected"] for v in record["search_visits"])}
    statuses, headroom, arms = {}, {}, {}
    classifiable = ("confirmed OOM", "completed over cap", "completed within cap")
    for arm in ARMS:
        rows = {seed: pair[arm] for seed, pair in paired_data.items()}
        statuses[arm] = {seed: row["status"] for seed, row in rows.items()}
        headroom[arm] = {seed: row["working_set_headroom_bytes"] for seed, row in rows.items()
                         if row["status"] in pilot.DONE}
        arms[arm] = {"outcomes": dict(Counter(statuses[arm].values())),
                     "classifiable": sum(status in classifiable for status in statuses[arm].values()),
                     "peak_working_set": summary([pilot.CAP-n for n in headroom[arm].values()]),
                     "headroom": summary(list(headroom[arm].values())),
                     "verifier_rejections": sum(row["verifier_rejections"] for row in rows.values())}
    valid = [seed for seed in paired_data if all(statuses[arm][seed] in classifiable for arm in ARMS)]
    cells = Counter((statuses[ARMS[0]][seed] == "confirmed OOM", statuses[ARMS[1]][seed] == "confirmed OOM") for seed in valid)
    left, right = cells[True, False], cells[False, True]
    p = binomtest(left, left+right).pvalue if left+right else (1.0 if valid else None)
    return {"pairs": paired_data, "arms": arms, "headroom": paired(headroom[ARMS[1]], headroom[ARMS[0]], higher=True),
            "mcnemar": {"pairs": len(valid), "penalty_only_oom": left, "hard_verified_oom": right, "p_exact": p}}


def displayed(value, precision=3):
    return f"{value:,.{precision}f}" if value is not None else "n/r"


def quality_cells(row):
    metrics = (row["quality"] or {}).get("metrics", {})
    return [displayed(metrics.get(task), 4) if task in TASKS[:2] else
            (f"{metrics[task]:.2%}" if task in metrics else "n/r") for task in TASKS]


def use_vendor_worker_memory(vendor):
    """Bind the deployment memory decision to the actual inference process."""
    from datetime import datetime

    if not vendor or "deployment" not in vendor["stages"]:
        return
    deployment = vendor["stages"]["deployment"]
    counters = ("peak_working_set_bytes", "peak_commit_bytes")
    for counter in counters:
        deployment[f"launcher_{counter}"] = deployment.pop(counter, None)
    deployment["launcher_cap_status"] = deployment["cap_status"]
    deployment["cap_status"] = "worker memory unverified"
    stdout = ROOT / deployment["stdout"]
    receipt = stdout.with_suffix(".process.json")
    if not receipt.exists():
        return
    record = read(receipt)
    if record["status"] != "complete" or deployment["status"] != "complete":
        return
    started, finished = (datetime.fromisoformat(deployment[key]) for key in ("start", "end"))
    worker_started = datetime.fromisoformat(record["worker_started_at"])
    if (not started <= worker_started <= finished or record["worker_exit_code"] != 0
            or deployment["exit_code"] != 0 or record["worker_pid"] == record["launcher_pid"]
            or record["worker_argv"][1:] != deployment["command"][1:]
            or record["launcher_argv"][1:] != deployment["command"][1:]
            or sha256(stdout) != record["stdout_sha256"]
            or record["stdout_sha256"] != deployment["sha256"]["stdout"]
            or any(type(record[key]) is not int or record[key] < record["peak_live_sample"][key]
                   or record["peak_live_sample"][key] <= 0 for key in counters)):
        raise ValueError("GPTQ worker memory receipt does not bind to the completed deployment")
    deployment.update({key: record[key] for key in counters})
    outcome = pilot.cap_result(deployment["peak_working_set_bytes"])
    deployment.update(cap_status=outcome["status"], working_set_headroom_bytes=outcome["working_set_headroom_bytes"],
                      worker_memory_receipt=receipt.relative_to(ROOT).as_posix())


def render(data):
    lines = ["# PhaseCert-DE CPU deployment and validation", "",
             f"Status **{data['status']}**. Random calibration seeds 2026121201, 2026121202 and 2026121203. "
             "The fixed TRAIN prefix is descriptive. Each perplexity result uses 16 validation windows. "
             "Each zero-shot score uses 128 items. Peak working set is decimal MB. "
             "Rate and latency columns show short / long workloads with 128 / 1,024 input tokens and 64 generated tokens. "
             "The native deployment protocol uses llama-server b12900 on the Ryzen 7 8840HS, eight CPU threads, one slot "
             "and no mmap. The frozen working-set cap is 1,600,000,000 bytes. Peak process commit is in the manifest.", ""]
    comparison_rows = []
    for row in data["observations"]:
        d = row["deployment"]
        workloads = d.get("workloads") or {}
        timings = [" / ".join(displayed(workloads.get(w, {}).get(metric), 2) for w in ("short", "long"))
                   for metric in ("decode_tokens_per_second", "ttft_ms", "tpot_ms")]
        method = METHOD_LABELS[row["method"]]
        name = method if row["seed"] is None else f"{method} ({row['seed']})"
        peak = d.get("peak_working_set_bytes")
        deployment = d.get("receipt")
        quality = (row["quality"] or {}).get("source")
        reference = " · ".join(f"[{label}](../../{path})" for label, path in (("visit", deployment), ("scores", quality)) if path)
        comparison_rows.append([name, *quality_cells(row), displayed(peak/1e6 if peak is not None else None, 2),
                                *timings, d["status"], reference or "n/r"])
    vendor = data["vendor"]
    if vendor:
        stages = vendor["stages"]
        d = stages.get("deployment", {})
        workloads = d.get("measurement", {}).get("workloads", {})
        metrics = {task: stages[task]["measurement"][QUALITY[task]] for task in TASKS
                   if stages.get(task, {}).get("status") == "complete"}
        peak = d.get("peak_working_set_bytes")
        worker_receipt = d.get("worker_memory_receipt")
        receipt = "[manifest](../manifests/cpu-gptq-validation.json)"
        if worker_receipt:
            receipt += f" · [worker peak](../../{worker_receipt})"
        timings = [" / ".join(displayed(workloads.get(w, {}).get(metric), 2) for w in ("short", "long"))
                   for metric in ("decode_tokens_per_second", "ttft_ms", "tpot_ms")]
        comparison_rows.append(["Vendor GPTQ (Torch CPU reference)", *quality_cells({"quality": {"metrics": metrics}}),
                                displayed(peak/1e6 if peak is not None else None, 2), *timings,
                                d.get("cap_status", "pending"), receipt])
    else:
        comparison_rows.append(["Vendor GPTQ", "n/r", "n/r", "n/r", "n/r", "n/r", "n/r", "n/r", "n/r", "n/r",
                                "checkpoint unavailable or evaluation pending", "[setup](cpu-de-handoff.md)"])
    lines += table(("Method", "WikiText-2 PPL", "C4 PPL", "PIQA", "HellaSwag", "ARC-Easy", "Peak RSS (MB)",
                    "Decode (tok/s)", "TTFT (ms)", "TPOT (ms/token)", "Budget status", "Receipts"), comparison_rows)
    lines += ["", "## Selected allocations by draw", ""]
    allocations = []
    for row in data["observations"]:
        if row["seed"] is None:
            continue
        info = row["allocation"]
        allocations.append((row["seed"], METHOD_LABELS[row["method"]], info["map_sha256"][:12] if info else "n/r",
                            ", ".join(f"{n} {fmt.upper()}" for fmt, n in info["formats"].items()) if info else "n/r",
                            displayed(info["packed_bytes"], 0) if info else "n/r",
                            displayed(info.get("optimizer_seconds"), 4) if info else "n/r",
                            str(info.get("fitness_evaluations", "n/r")) if info else "n/r"))
    lines += table(("Draw", "Method", "Map", "Block formats", "Packed bytes", "Optimizer s", "Objective evaluations"), allocations)
    lines += ["", "## Calibration variability", ""]
    variability = []
    for method in DRAW_LABELS:
        for endpoint, entry in data["variability"].get(method, {}).items():
            variability.append((METHOD_LABELS[method], endpoint, entry["n"], displayed(entry["mean"]), displayed(entry["sd"]),
                                " to ".join(displayed(v) for v in entry["range"]) if entry["range"] else "n/r"))
    lines += table(("Method", "Endpoint", "Draws", "Mean", "Sample SD", "Range"), variability)
    lines += ["", "## Wilcoxon and Win/Tie/Loss", "",
              "The comparison is PhaseCert-DE versus the same-draw activation control. "
              "Positive raw differences mean PhaseCert-DE is numerically larger. A win follows the endpoint direction. "
              "With at most three nonzero independent pairs the exact two-sided p-value cannot be below 0.25. "
              "P-values below are descriptive and carry no calibration-level significance claim.", ""]
    stats = []
    for family, cases in data["comparisons"].items():
        for endpoint, e in cases.items():
            stats.append((family, endpoint, e["pairs"], " / ".join(str(e[key]) for key in ("wins", "ties", "losses")),
                          displayed(e["p_exact_two_sided"]), displayed(e.get("p_holm")),
                          " / ".join(displayed(value) for value in e["differences"].values()) or "n/r"))
    lines += table(("Family", "Endpoint", "Pairs", "Win / Tie / Loss", "Exact p", "Holm p", "Raw paired differences in seed order"), stats)
    lines += ["", "## Paired memory-certificate ablation", ""]
    memory = data["memory_ablation"]
    total = len(memory["pairs"])

    def rate(count, denominator):
        if not denominator:
            return "n/r"
        ci = binomtest(count, denominator).proportion_ci()
        return f"{count}/{denominator} ({count/denominator:.0%}, exact 95% CI {ci.low:.0%}–{ci.high:.0%})"

    rows = []
    for arm, result in memory["arms"].items():
        outcomes = result["outcomes"]
        peak, room = result["peak_working_set"], result["headroom"]
        units = lambda value: displayed(value / 1e6 if value is not None else None, 2)
        rows.append((arm, f"{units(peak['mean'])} ± {units(peak['sd'])}", f"{units(room['mean'])} ± {units(room['sd'])}",
                     rate(outcomes.get("completed over cap", 0), peak["n"]),
                     rate(outcomes.get("confirmed OOM", 0), result["classifiable"]),
                     rate(outcomes.get("completed within cap", 0), total), result["verifier_rejections"],
                     outcomes.get("no eligible output", 0), outcomes.get("another failure", 0)))
    lines += table(("Arm", "Peak RSS MB, mean ± SD", "Headroom MB, mean ± SD", "Over cap / completed",
                    "OOM / classifiable", "Success / draws", "Verifier rejections", "No eligible output", "Other failure"), rows)
    headroom = memory["headroom"]
    wtl = " / ".join(str(headroom[key]) for key in ("wins", "ties", "losses"))
    lines += ["", f"Headroom Wilcoxon p = {displayed(headroom['p_exact_two_sided'])}. "
              f"Hard versus penalty headroom wins / ties / losses = {wtl}. "
              f"Exact McNemar p = {displayed(memory['mcnemar']['p_exact'])} over "
              f"{memory['mcnemar']['pairs']} classifiable pairs. The number of discordant pairs is "
              f"{memory['mcnemar']['penalty_only_oom']+memory['mcnemar']['hard_verified_oom']}. "
              "Over-cap completions are counted separately from OOM.", ""]
    for seed, arms in memory["pairs"].items():
        for arm, row in arms.items():
            receipt = row.get("receipt")
            values = (row.get("peak_working_set_bytes"), row.get("working_set_headroom_bytes"))
            source = f" [Raw visit](../../{receipt})" if receipt else ""
            lines.append(f"- {seed}, {arm}, {row['status']}, peak and headroom bytes "
                         f"{displayed(values[0], 0)} / {displayed(values[1], 0)}.{source}")
    lines += ["", "## Cost and limits", "",
              f"Calibration batch elapsed from its first saved command through its last saved command: "
              f"{displayed(data['timings']['new_draw_elapsed_seconds'], 2)} seconds, including intervening work. "
              f"The sum of command wall times was {displayed(data['timings']['new_draw_command_seconds'], 2)} seconds. "
              f"Validation scoring command time was {displayed(data['timings']['validation_command_seconds'], 2)} seconds. "
              "The 30-run optimizer study and both final-objective operator ablations are reported separately. "
              "A 0% surrogate gap does not measure language-model performance.", "",
              "[Optimizer experiment](cpu-de-optimizer.md) · [Final data manifest](../manifests/cpu-de-final.json)", ""]
    for seed, recoveries in data["standby_recoveries"].items():
        for recovery in recoveries.values():
            rejected = ", ".join(str(row["command_id"]) for row in recovery["rejected_attempts"])
            lines += [f"Draw {seed} recovered {recovery['label']} after standby invalidated commands {rejected}. "
                      "The recovery used the same profile, inputs and scoring settings. The invalid commands remain archived.", ""]
    if vendor:
        lines += ["## CPU GPTQ", "", vendor.get("summary", "The vendor evaluation has incomplete stages."), ""]
        if vendor["stages"].get("deployment", {}).get("worker_memory_receipt"):
            lines += ["The budget classification uses the actual Torch process's lifetime counters. "
                      "The separate Windows launcher counters are retained as diagnostics.", ""]
        lines += table(("Stage", "Outcome", "Wall seconds"),
                       [(stage, row["status"], displayed(row.get("wall_seconds"), 2))
                        for stage, row in vendor["stages"].items()])
        lines += [""]
        for stage, row in vendor["stages"].items():
            if recovery := row.get("recovery"):
                lines += [f"{stage} reused {recovery['prefix_items']} saved item scores after a supervisor timeout. "
                          f"[Original output](../../{recovery['prefix_stdout']}) · "
                          f"[Verified result](../../{row['stdout']})", ""]
    return "\n".join(lines)


def collect(*, partial=False):
    from datetime import datetime

    planned, draws = study_artifacts(partial=partial)
    rows = []
    for method, seed, path, source, artifact, label in planned:
        quality = quality_for(artifact, partial=partial) if artifact else None
        deployment = verified_visit(source, path, label, artifact) if artifact else {"status": "no eligible output"}
        if method == "phasecert_de" and artifact and deployment["status"] != "completed within cap":
            raise ValueError("Selected PhaseCert-DE deployment did not certify the frozen working-set cap")
        allocation = None
        if seed is not None and artifact:
            allocation = {"map_sha256": artifact["map_sha256"], "packed_bytes": artifact["total_file_bytes"],
                          "formats": dict(sorted(Counter(artifact["unit_map"].values()).items()))}
            if method == "phasecert_de":
                if seed == SEEDS[0]:
                    selected = read(OPTIMIZER)
                    proposal = selected["runs"][str(selected["identity"]["plan"]["fixed_deployment_seed"])]["phasecert_de"]
                    allocation.update(optimizer_seconds=proposal["seconds"], fitness_evaluations=proposal["fitness_evaluations"])
                else:
                    proposal = source["phase_attempts"][label]
                    allocation.update(optimizer_seconds=proposal["proposal_seconds"], fitness_evaluations=proposal["fitness_evaluations"])
        rows.append({"method": method, "seed": seed, "artifact_sha256": artifact["sha256"] if artifact else None,
                     "deployment": deployment, "quality": quality, "allocation": allocation})
    variability = {}
    for method in DRAW_LABELS:
        group = [row for row in rows if row["method"] == method]
        variability[method] = {
            "peak_working_set_mb": summary([row["deployment"]["peak_working_set_bytes"] / 1e6 for row in group
                                            if row["deployment"].get("peak_working_set_bytes") is not None]),
            **{task: summary([row["quality"]["metrics"][task] for row in group if row["quality"]]) for task in TASKS}}
        for work in ("short", "long"):
            for field in ("ttft_ms", "tpot_ms", "decode_tokens_per_second"):
                variability[method][f"{work}_{field}"] = summary([row["deployment"]["workloads"][work][field] for row in group
                                                                  if row["deployment"].get("workloads")])
    commands = [command for seed, draw in draws.items() if seed != SEEDS[0] for command in draw["commands"]
                if command.get("finished_at")]
    timestamps = [datetime.fromisoformat(command[name]) for command in commands for name in ("started_at", "finished_at")]
    validation_path = ROOT / "runs/manifests" / f"{VALIDATION}.json"
    validation_commands = read(validation_path)["commands"]
    vendor_path = ROOT / "runs/manifests/cpu-gptq-validation.json"
    vendor = read(vendor_path) if vendor_path.exists() else None
    use_vendor_worker_memory(vendor)
    for stage, result in (vendor or {}).get("stages", {}).items():
        if not (recovery := result.get("recovery")):
            continue
        for label in ("prefix", "suffix"):
            if label == "suffix" and "suffix_stdout" not in recovery:
                continue
            if sha256(ROOT / recovery[f"{label}_stdout"]) != recovery[f"{label}_sha256"]:
                raise ValueError(f"Recovered GPTQ {stage} {label} changed")
        if "worker_exit_receipt" in recovery:
            witness = read(ROOT / recovery["worker_exit_receipt"])
            if witness["worker_exit_code"] != 0 or witness["stdout_sha256"] != recovery["prefix_sha256"]:
                raise ValueError(f"Recovered GPTQ {stage} worker exit differs from its saved output")
    vendor_verified = (vendor and vendor["status"] == "complete"
                       and vendor["stages"]["deployment"].get("worker_memory_receipt"))
    status = "complete native and GPTQ" if vendor_verified else "complete native"
    return {"status": "partial" if partial else status, "plan_sha256": sha256(PLAN_PATH), "observations": rows,
            "memory_ablation": memory_ablation(draws), "variability": variability, "comparisons": comparison(rows),
            "standby_recoveries": {str(seed): draw["standby_recoveries"] for seed, draw in draws.items() if draw.get("standby_recoveries")},
            "timings": {"new_draw_elapsed_seconds": (max(timestamps)-min(timestamps)).total_seconds() if timestamps else None,
                        "new_draw_command_seconds": sum(row.get("wall_seconds", 0) for row in commands),
                        "validation_command_seconds": sum(row.get("wall_seconds", 0) for row in validation_commands
                                                          if "llama-perplexity" in row["argv"][0].lower()
                                                          and "-m" in row["argv"][1:])}, "vendor": vendor}


def verify_sources(*, partial):
    from .cpu_study import original_and_new
    from .pack import verify

    signed = read(pilot.SIGNOFF)
    planned, draws = study_artifacts(partial=partial)
    for draw in draws.values():
        original_and_new(signed, draw)
    model = ROOT / signed["config"]["model"]["path"]
    seen = set()
    for _, _, _, _, artifact, _ in planned:
        if not artifact:
            continue
        path = ROOT / artifact["path"]
        identity = (path.resolve(), artifact["sha256"])
        if identity in seen:
            continue
        seen.add(identity)
        if sha256(path) != artifact["sha256"] or path.stat().st_size != artifact["total_file_bytes"]:
            raise ValueError(f"GGUF size or SHA256 differs for {path.name}")
        if "unit_map" in artifact:
            inventory = verify(path, model, artifact["unit_map"], signed["config"])
            if any(artifact[key] != value for key, value in inventory.items()):
                raise ValueError(f"Tensor format or size differs for {path.name}")
    print(f"Verified {len(draws)} raw calibration profile sets and {len(seen)} distinct saved GGUFs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--update-paper", action="store_true")
    parser.add_argument("--partial", action="store_true")
    options = parser.parse_args()
    freeze_plan()
    if options.freeze:
        return
    data = collect(partial=options.partial)
    text = render(data)
    verify_sources(partial=options.partial)
    if options.verify:
        target, evidence = ((VERIFIED_RESULTS, VERIFIED_EVIDENCE) if VERIFIED_RESULTS.exists()
                            else (RESULTS_PATH, EVIDENCE))
        if data != read(target) or text != evidence.read_text(encoding="utf-8"):
            raise ValueError("Final evidence differs from archived experiment receipts")
    else:
        if options.partial and VERIFIED_RESULTS.exists() and read(VERIFIED_RESULTS)["status"] != "partial":
            raise ValueError("Partial collection cannot replace a complete verified report")
        write_json(VERIFIED_RESULTS, data)
        atomic_text(VERIFIED_EVIDENCE, text)
    if options.update_paper:
        update_paper_verification_note()
    print(f"{data['status']}: {len(data['observations'])} observations and {len(data['memory_ablation']['pairs'])} paired draw records")


def update_paper_verification_note():
    existing = PAPER.read_text(encoding="utf-8")
    note = "[Revalidated original CPU receipts](../runs/evidence/cpu-de-final-verified.md)"
    if note not in existing:
        heading = "## 6. Open Science and Artifact Availability\n"
        if existing.count(heading) != 1:
            raise ValueError("The manuscript does not contain its expected artifact-availability section")
        atomic_text(PAPER, existing.replace(heading, heading + "\n" + note + "\n", 1))


if __name__ == "__main__":
    main()
