"""Independently summarize saved observations for the instructor-feedback audit.

From the repository root, set PYTHONPATH=src and run with the project's venv.
This reads only saved manifests, validation metadata, GGUF headers, and source.
It writes only audit CSV and JSON files next to this script.
"""

import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import comb, isclose
from pathlib import Path
from statistics import fmean, median, stdev

from gguf import GGUFReader
from scipy.stats import rankdata, t

from phasecert.config import ROOT
from phasecert.cpu_final_extension import INPUTS
from phasecert.cpu_prospective_plan import manifest
from phasecert.cpu_study_validation import SPEC
from phasecert.m2_protocol import read
from phasecert.manifest import sha256
from phasecert.pack import tensor_units
from phasecert.ram_pilot import SIGNOFF

OUT = Path(__file__).resolve().parent
TASKS = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
METHODS = ("phasecert_de", "fp16", "q8_0", "q4_k", "q5_k", "activation", "gptq_cpu")
CAPS = ("1500000000", "1600000000", "1700000000")
COMPLETED = {"completed within cap", "completed over cap"}


def write_csv(name, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def stats(values):
    return {"n": len(values), "mean": fmean(values), "sample_sd": stdev(values) if len(values) > 1 else None} if values else {
        "n": 0, "mean": None, "sample_sd": None}


def quality_rows(prospective, budget, final, gptq):
    for panel, count in (("original", 16), ("Option A", 32)):
        for method in METHODS:
            matches = [row for row in final["expanded_native"] if row["method"] == method]
            for task in TASKS:
                scale = 100 if task in TASKS[2:] else 1
                if panel == "Option A":
                    if method == "gptq_cpu":
                        values = [gptq["vendor"]["expanded"][task]["value"]]
                        evidence = f"cpu-gptq-completion-v1-results.json#/vendor/expanded/{task}"
                    else:
                        values = [r["tasks"][task]["expanded"]["value"] for r in matches]
                        evidence = f"cpu-de-final-supplement-v1-results.json#/expanded_native [method={method}]/tasks/{task}"
                elif method in ("phasecert_de", "activation"):
                    values = [r["observations"][method]["quality"][task] for r in prospective["draws"].values()]
                    evidence = f"cpu-de-prospective-analysis.json#/draws/*/observations/{method}/quality/{task}"
                elif method == "gptq_cpu":
                    original = gptq["vendor_original_panel"][task]["result"]
                    values = [original["accuracy" if scale == 100 else "ppl"]]
                    evidence = f"cpu-gptq-completion-v1-results.json#/vendor_original_panel/{task}"
                else:
                    values = [budget["historical_fixed"][method][CAPS[1]]["quality"][task]]
                    evidence = f"cpu-de-budget-v1-results.json#/historical_fixed/{method}/{CAPS[1]}/quality/{task}"
                unique = len({r["sha256"] for r in matches}) if matches else 1
                if method == "activation" and (unique != 1 or len(set(values)) != 1 or len(values) != 7):
                    raise ValueError("Activation score reuse is inconsistent across draws")
                yield {"panel": panel, "method": method, "metric": task, "units": "percent" if scale == 100 else "PPL",
                       "items_or_windows_per_artifact": count*8 if scale == 100 else count,
                       "scored_tokens_per_artifact": count*255 if scale != 100 else None,
                       "distinct_artifacts": unique,
                       "aggregation_unit": "calibration draw (same hash reused)" if method == "activation" else
                       "calibration draw" if method == "phasecert_de" else "one fixed artifact",
                       **stats([x*scale for x in values]), "evidence_under_runs_manifests": evidence,
                       "protocol": "zero-shot mean divergent suffix log-likelihood" if scale == 100 else "512-token windows, 255 scored tokens per window",
                       "remaining_limitation": "Pinned validation subset; vendor dense revision and calibration unattested" if method == "gptq_cpu" else
                       "Pinned validation subset; identical activation hash reused" if method == "activation" else "Pinned validation subset",
                       "manuscript": "draft.md §4.2.1/§4.2.7 uses earlier cohort; current row absent"}


def runtime_value(visit, metric):
    if metric in ("peak_working_set_bytes", "peak_commit_bytes"):
        return visit[metric]
    phase, key = metric.split("_", 1)
    return visit["workloads"][phase][key]


def deployment_rows(prospective, budget, gptq):
    metrics = ("peak_working_set_bytes", "peak_commit_bytes", *(f"{phase}_{key}" for phase in ("short", "long")
                 for key in ("ttft_ms", "tpot_ms", "decode_tokens_per_second")))
    for method in METHODS:
        if method in ("phasecert_de", "activation"):
            groups = [r["observations"][method]["visits"] for r in prospective["draws"].values()]
            source = f"cpu-de-prospective-analysis.json#/draws/*/observations/{method}/visits"
            unit = "calibration-draw mean of two visits"
        elif method == "gptq_cpu":
            groups = [[{**v["record"], "workloads": v["measurement"]["workloads"]}]
                      for v in gptq["vendor_visits"].values() if v["compatible"]]
            source = "cpu-gptq-completion-v1-results.json#/vendor_visits"
            unit = "technical fresh process"
        else:
            groups = [[v] for v in budget["historical_fixed"][method][CAPS[1]]["visits"]]
            source = f"cpu-de-budget-v1-results.json#/historical_fixed/{method}/{CAPS[1]}/visits"
            unit = "technical fresh process"
        if any(not group for group in groups):
            raise ValueError("Missing deployment group")
        for metric in metrics:
            scale = 1e-6 if metric.endswith("_bytes") else 1
            independent = [fmean(runtime_value(v, metric) for v in group)*scale for group in groups]
            summary = stats(independent)
            archived = gptq["rows"][method]["runtime"][metric]
            if (summary["n"] != archived["n"] or not isclose(summary["mean"], archived["mean"]*scale, abs_tol=1e-9)
                    or not isclose(summary["sample_sd"], archived["sd"]*scale, abs_tol=1e-9)):
                raise ValueError(f"Independent deployment aggregation differs for {method}/{metric}")
            yield {"panel": "shared deployment workload", "method": method, "metric": metric,
                   "units": "MB (decimal)" if scale != 1 else "ms" if metric.endswith("_ms") else "tokens/s",
                   "process_visits": sum(map(len, groups)), "aggregation_unit": unit, **summary,
                   "evidence_under_runs_manifests": source,
                   "protocol": "128/1024 input IDs, 64 greedy tokens, 63 gaps; 4 measured requests/workload per fresh process",
                   "remaining_limitation": "Worker-only measurement; in-process GPTQ timing and vendor loading" if method == "gptq_cpu" else
                   "Worker-only measurement; native HTTP/SSE timing and single-device setting",
                   "manuscript": "draft.md §4.1, §4.2.7 Table 7 earlier visit/cohort values; TTFT and TPOT receipt tables external"}


def p_signed(differences):
    nonzero = [x for x in differences if x]
    if not nonzero:
        return None
    ranks = [int(2*x) for x in rankdata([abs(x) for x in nonzero], method="average")]
    total = sum(ranks)
    observed = abs(2*sum(r for x, r in zip(nonzero, ranks) if x > 0)-total)
    if len(ranks) <= 12:
        extreme = sum(abs(sum(r*s for r, s in zip(ranks, signs))) >= observed
                      for signs in product((-1, 1), repeat=len(ranks)))
    else:
        counts = Counter({0: 1})
        for rank in ranks:
            updated = Counter()
            for value, amount in counts.items():
                updated[value+rank] += amount
                updated[value-rank] += amount
            counts = updated
        extreme = sum(amount for value, amount in counts.items() if abs(value) >= observed)
    return extreme/(2**len(ranks))


def p_mcnemar(x, y):
    n = x+y
    return min(1, 2*sum(comb(n, k) for k in range(min(x, y)+1))/2**n)


def signed_family(name, family, source):
    ordered = sorted((key for key, row in family.items() if row.get("p_exact_two_sided") is not None),
                     key=lambda key: family[key]["p_exact_two_sided"])
    envelope, adjusted = 0, {}
    for i, key in enumerate(ordered):
        envelope = max(envelope, min(1, (len(family)-i)*family[key]["p_exact_two_sided"]))
        adjusted[key] = envelope
    for endpoint, row in family.items():
        ds = list(row.get("differences", {}).values())
        sign = 1 if endpoint in (*TASKS[2:], "short", "long") or "headroom" in endpoint or "tokens_per_second" in endpoint else -1
        wins, ties, losses = (sum(x*sign > 0 for x in ds), ds.count(0), sum(x*sign < 0 for x in ds))
        raw = row.get("p_exact_two_sided")
        holm = row.get("p_holm")
        candidate = p_signed(ds)
        if candidate is None and raw == 1 and ds and ties == len(ds):
            candidate = 1  # Historical convention for an entirely tied family member.
        if len(ds) != row["pairs"] or (wins, ties, losses) != tuple(row[k] for k in ("wins", "ties", "losses")):
            raise ValueError(f"Pair count or direction differs in {name}/{endpoint}")
        if raw is not None and (candidate != raw or (holm is not None and adjusted[endpoint] != holm)):
            raise ValueError(f"Exact or adjusted p differs in {name}/{endpoint}")
        info = stats(ds)
        ci = None
        if len(ds) > 1:
            h = t.ppf(.975, len(ds)-1)*info["sample_sd"]/len(ds)**.5
            ci = [info["mean"]-h, info["mean"]+h]
        saved_ci = row.get("effect", {}).get("normal_difference_95_ci")
        if saved_ci and any(not isclose(x, y, rel_tol=1e-10, abs_tol=1e-10) for x, y in zip(ci, saved_ci, strict=True)):
            raise ValueError(f"Paired interval differs in {name}/{endpoint}")
        yield {"family": name, "endpoint": endpoint, "pairs": len(ds), "nonzero_pairs": len(ds)-ties,
               "+": wins, "=": ties, "−": losses, "mean_raw_difference": info["mean"], "sample_sd": info["sample_sd"],
               "median": median(ds) if ds else None, "paired_t_ci95_native_units": ci, "exact_p": raw,
               "holm_p": holm, "raw_differences": row.get("differences"), "evidence": f"{source}/{endpoint}"}


def binary_row(name, endpoint, row, source):
    calculated = p_mcnemar(row["hard_only"], row.get("penalty_only", row.get("control_only", 0)))
    raw = row.get("p_exact_mcnemar", row.get("p_exact_two_sided"))
    if raw is not None and calculated != raw:
        raise ValueError(f"McNemar replay differs in {name}/{endpoint}")
    return {"family": name, "endpoint": endpoint, "pairs": row.get("classifiable_pairs", row.get("pairs")), "exact_p": raw,
            "holm_p": row.get("p_holm"), "discordance": row, "evidence": f"{source}/{endpoint}"}


def supplemental_stats(prospective, budget, final):
    ps = "cpu-de-prospective-analysis.json#/analysis"
    analysis = prospective["analysis"]
    yield from signed_family("Registered primary 1600", {"working_set_headroom_bytes": analysis["primary_headroom"]}, ps+"/primary_headroom")
    for category in ("matched_tests", "nested_optimizer_tests"):
        for name, family in analysis[category].items():
            yield from signed_family(name, family, f"{ps}/{category}/{name}")
    for endpoint, row in analysis["competitive_binary"].items():
        yield binary_row("Registered 1600 binary", endpoint, row, ps+"/competitive_binary")
    for cap, contrasts in budget["statistics"].items():
        for comparator, groups in contrasts.items():
            for category in ("quality", "deployment", "binary"):
                name = f"{cap} hard vs {comparator} {category}"
                source = f"cpu-de-budget-v1-results.json#/statistics/{cap}/{comparator}/{category}"
                if category == "binary":
                    family = groups[category]
                    envelope = 0
                    for i, (key, row) in enumerate(sorted(family.items(), key=lambda pair: pair[1]["p_exact_two_sided"])):
                        envelope = max(envelope, min(1, (len(family)-i)*row["p_exact_two_sided"]))
                        if envelope != row["p_holm"]:
                            raise ValueError(f"McNemar Holm replay differs in {name}/{key}")
                        yield binary_row(name, key, row, source)
                else:
                    yield from signed_family(name, groups[category], source)
    for key in ("night1_original_quality_tests", "night1_original_speed_tests", "expanded_ablation_tests"):
        yield from signed_family(key, final[key], f"cpu-de-final-supplement-v1-results.json#/{key}")
    for file, paired_key, ablation_key in (("cpu-de-corrective-results", "matched_tests", "competitive"),
                                           ("cpu-de-final-verified", "comparisons", "memory_ablation")):
        saved = read(manifest(file))
        for family, rows in saved[paired_key].items():
            yield from signed_family(f"historical {file} {family}", rows, f"{file}.json#/{paired_key}/{family}")
        old = saved[ablation_key]
        yield from signed_family(f"historical {file} headroom", {"headroom": old["headroom"]}, f"{file}.json#/{ablation_key}")
        result = old["mcnemar"]
        recorded = {"pairs": result.get("paired_draws", result.get("pairs")), "hard_only": result.get("hard_only_oom", result.get("hard_verified_oom")),
                    "penalty_only": result["penalty_only_oom"], "p_exact_mcnemar": result.get("p", result.get("p_exact"))}
        yield binary_row(f"historical {file}", "oom", recorded, f"{file}.json#/{ablation_key}/mcnemar")
    optimizer = read(manifest("cpu-de-optimizer"))
    optimizer_rows = {arm: {**row, "differences": {seed: traces["phasecert_de"]["objective"]-traces[arm]["objective"]
                                                  for seed, traces in optimizer["runs"].items()}}
                      for arm, row in optimizer["summary"]["comparisons"].items()}
    yield from signed_family("historical 30-seed fixed-profile optimizer", optimizer_rows, "cpu-de-optimizer.json#/summary/comparisons")


def ablation_rows(budget, final):
    for cap, group in budget["cases"].items():
        for seed, draw in group.items():
            for method, arm in draw["arms"].items():
                proof = draw["proof"] if method == "hard_verified" else {}
                counts = Counter(v["status"] for v in arm["visits"])
                if dict(counts) != arm["outcomes"]:
                    raise ValueError("Final-visit counts differ from source data")
                row = {"cap_bytes": int(cap), "draw": seed, "method": method, "hash": arm["sha256"], "map": arm["map_sha256"],
                       "format_counts": arm["block_counts"], "effective_bits_eligible": arm["effective_bits"], "encoded_file_bytes": arm["file_bytes"],
                       "visit_count": sum(counts.values()), "within_cap": counts["completed within cap"], "over_cap": counts["completed over cap"],
                       "confirmed_oom": counts["confirmed OOM"], "terminal_invalid": counts["another failure"],
                       "eligible_draw": arm["eligible"], "no_output": arm["status"] == "no eligible output", "source": arm["source"],
                       "visits": arm["visits"], "screens": proof.get("screening"), "verifier_rejections": proof.get("rejections", 0),
                       "fallback_screens": proof.get("fallback_screens", 0), "uniform_skips": proof.get("uniform_skips", 0),
                       **{f"{key}_mean": v["mean"] for key, v in arm["metrics"].items()}}
                row.update({f"original_{k}": v for k, v in (arm["quality"] or {}).items()})
                if cap == CAPS[1] and method in ("hard_verified", "penalty_only"):
                    expanded = final["expanded_ablation"][seed][method]
                    if expanded["sha256"] != arm["sha256"]:
                        raise ValueError("Competitive quality and deployment hashes differ")
                    row.update({f"Option_A_{k}": v["value"] for k, v in expanded["quality"].items()})
                yield row


def check_samples():
    original, expanded = read(SPEC), read(INPUTS)
    if sha256(SPEC) != expanded["original_sha256"]:
        raise ValueError("Expanded input panel does not identify the original")
    result = {}
    calibration = read(manifest("cpu-de-prospective-samples"))["samples"]
    occupied = set()
    for draw, record in calibration.items():
        windows = set(record["windows"])
        if occupied & windows or len(windows) != 20:
            raise ValueError(f"Expected twenty unique and disjoint TRAIN windows on {draw}")
        occupied.update(windows)
    for task in TASKS:
        a, b = (panel["datasets"][task] for panel in (original, expanded))
        if any(a[k] != b[k] for k in ("repo", "revision", "split", "member", "source_sha256")) or a["split"] != "validation":
            raise ValueError("Validation source differs across panels")
        if "spans" in a:
            sets = [{h for span in group["spans"] for h in span["window_sha256"]} for group in (a, b)]
            if any(ids & occupied for ids in sets):
                raise ValueError("A validation window matches a selected calibration window")
            for group in (a, b):
                for span in group["spans"]:
                    if sha256(ROOT/span["path"]) != span["sha256"]:
                        raise ValueError("A frozen validation span changed")
            sizes = [16, 16]
        else:
            sets = [{entry["source_id"] for entry in group["items"]} for group in (a,b)]
            for group in (a,b):
                if sha256(ROOT/group["path"]) != group["sha256"]:
                    raise ValueError("A frozen classification payload changed")
            sizes = [128, 128]
        if sets[0] & sets[1] or list(map(len, sets)) != sizes:
            raise ValueError("Evaluation panels overlap or have incomplete IDs")
        result[task] = {"revision": a["revision"], "repo": a["repo"], "split": a["split"], "sizes": sizes,
                        "option_counts": [dict(Counter(len(x["choices"]) for x in g["items"])) for g in (a,b)] if "items" in a else None}
    result["prospective_calibration_window_count"] = len(occupied)
    return result


def check_gguf():
    signed = read(SIGNOFF)
    model = signed["config"]["model"]
    state = {"fp16": model, **{f: signed["uniform_packs"][f] for f in ("q4_k", "q5_k", "q8_0")}}
    units = tensor_units(signed["config"])
    def bits(group):
        return 8*sum(x.n_bytes for x in group)/sum(x.n_elements for x in group)
    return {method: inventory(GGUFReader(ROOT/row["path"]).tensors, units, bits) for method, row in state.items()}


def inventory(tensors, units, bits):
    return {"weight_type_counts": dict(Counter(x.tensor_type.name for x in tensors if x.name.endswith(".weight"))),
            "all_tensor_type_counts": dict(Counter(x.tensor_type.name for x in tensors)),
            "eligible_bits": bits([x for x in tensors if x.name in units]),
            "all_weight_bits_excluding_container": bits([x for x in tensors if x.name.endswith(".weight")]),
            "all_tensor_bits_excluding_container": bits(tensors),
            "fixed_types": {x.name: x.tensor_type.name for x in tensors if x.name in ("token_embd.weight", "output.weight")}}


def main():
    gptq, budget, prospective, final = (read(manifest(name)) for name in ("cpu-gptq-completion-v1-results",
        "cpu-de-budget-v1-results", "cpu-de-prospective-analysis", "cpu-de-final-supplement-v1-results"))
    evidence = {"dataset_payloads": check_samples(), "native_tensor_headers": check_gguf()}
    raw = list(ablation_rows(budget, final))
    write_csv("competitive-cases.csv", raw)
    write_csv("metrics.csv", list(quality_rows(prospective, budget, final, gptq))+list(deployment_rows(prospective, budget, gptq)))
    verified = list(supplemental_stats(prospective, budget, final))
    write_csv("paired-statistics.csv", verified)
    counters = defaultdict(Counter)
    for row in raw:
        vals = counters[f'{row["cap_bytes"]}|{row["method"]}']
        for key in ("visit_count", "within_cap", "over_cap", "confirmed_oom", "terminal_invalid", "eligible_draw", "no_output",
                    "verifier_rejections", "fallback_screens", "uniform_skips"):
            vals[key] += row[key]
    evidence.update(paired_rows=len(verified), counts=counters)
    (OUT/"replay-checks.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    print(f"Checked {len(verified)} statistical rows and produced per-artifact metric and outcome tables.")


if __name__ == "__main__":
    main()
