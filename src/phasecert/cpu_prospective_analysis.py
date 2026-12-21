"""Analyze prospective draw-level outcomes using the existing exact paired tests."""

import json
import math
from collections import Counter
from datetime import datetime, timezone
from statistics import fmean

from scipy.stats import binomtest

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_corrective_report import ARMS, competitive, effect, metric_values, native_visit
from .cpu_de_final import holm, paired, summary
from .cpu_prospective_plan import (DEPLOYMENT, FOOTPRINT_MARGIN, NAME, OPT_ENDPOINTS, PLAN_PATH, QUALITY,
                                   RAW, manifest)
from .discrete_de import ARMS as OPT_ARMS
from .cpu_quality import parse_choice, parse_ppl
from .cpu_study import evaluation_key
from .cpu_study_validation import OUTPUT as OLD_VALIDATION, PLAN as VALIDATION_PLAN, SPEC
from .m2_protocol import check_command, read
from .manifest import sha256, write_json

OUT = manifest(f"{NAME}-analysis")


def has_footprint_match(observations):
    a, b = (observations.get(key) for key in ("phasecert_de", "activation"))
    if not a or not b:
        return False
    for row in (a,b):
        if len(row["visits"]) != 2 or any(v["status"] != "completed within cap" for v in row["visits"]):
            return False
    return abs(a["deployment"]["peak_working_set_bytes"]["mean"]
               - b["deployment"]["peak_working_set_bytes"]["mean"]) <= FOOTPRINT_MARGIN


def trace_summary(path, receipt, protocol):
    reference = path/"milp.json"
    if sha256(reference) != receipt["milp_sha256"] or read(reference)["identity"] != receipt["identity"]:
        raise ValueError("Exact reference receipt differs")
    optimum = read(reference)["reference"]["objective"]
    traces = {f"{seed:02}-{arm}.json" for seed in protocol["optimizer_seeds"] for arm in OPT_ARMS}
    if traces != receipt["traces_sha256"].keys():
        raise ValueError("Optimizer checkpoint is incomplete")
    runs = {a: [] for a in OPT_ARMS}
    for arm in OPT_ARMS:
        for seed in protocol["optimizer_seeds"]:
            label = f"{seed:02}-{arm}.json"
            if sha256(path/label) != receipt["traces_sha256"][label]:
                raise ValueError("Optimizer trajectory digest differs")
            saved = read(path/label)
            row = saved["run"]
            history = [x-optimum for x in row["best_objective_history"]]
            if (row["arm"] != arm or row["seed"] != seed or saved["identity"] != receipt["identity"]
                    or len(history) != protocol["generations"]+1 or min(history) < 0
                    or row["fitness_evaluations"] != len(history)*protocol["population"]):
                raise ValueError("Optimizer trajectory does not match its frozen profile")
            runs[arm].append({
                "first_hit": history.index(0) if 0 in history else len(history),
                "gap_area": (sum(history[1:-1])+(history[0]+history[-1])/2)/(len(history)-1),
                "final_gap": history[-1],
                "infeasible_fraction": row["pre_repair_over_cap_candidates"]/row["fitness_evaluations"],
                "repair_moves": row["repair_steps"], "seconds": row["seconds"]})
    return {a: {k: fmean(r[k] for r in rows) for k in OPT_ENDPOINTS} for a,rows in runs.items()}


def compare(first, second, *, higher=False, infer=True):
    out = paired(first, second, higher=higher)
    if not infer:
        out["p_exact_two_sided"] = None
    return {**out, "effect": effect(out)}


def rate(events, total):
    ci = binomtest(events, total).proportion_ci() if total else None
    return {"events": events, "denominator": total, "rate": events/total if total else None,
            "exact_95_ci": [ci.low, ci.high] if ci else None}


def binary_pairs(pairs, event, *, infer=True):
    counts = Counter(p for p in pairs if None not in p)
    a, b = counts[True,False], counts[False,True]
    n = sum(counts.values())
    return {"event": event, "classifiable_pairs": n, "penalty_only": a, "hard_only": b,
            "p_exact_mcnemar": (binomtest(a,a+b).pvalue if a+b else 1.0) if infer and n else None}


def success_observed(row):
    return row["success"] if row["classifiable"] or row["no_output"] else None


def comparisons(cases, scheduled, *, infer):
    matched = {s: row for s,row in cases.items() if has_footprint_match(row["observations"])}
    groups = {}
    for family, endpoints in (("matched_quality", QUALITY), ("matched_deployment", DEPLOYMENT)):
        groups[family] = {}
        for endpoint in endpoints:
            def value(row):
                return ((row["quality"] or {}).get(endpoint) if family == "matched_quality"
                        else row["deployment"][endpoint]["mean"])
            a,b = ({seed: val for seed, case in matched.items()
                    if (val := value(case["observations"][method])) is not None}
                   for method in ("phasecert_de", "activation"))
            groups[family][endpoint] = compare(a,b, higher=endpoint in QUALITY[2:] or endpoint.endswith("per_second"),
                                               infer=infer)
        holm(groups[family])
    families = {"adaptive_vs_fixed": {}, "optimizer_controls_exploratory": {}}
    for comparator in ("fixed_mutation","plain_repair","random_search"):
        tests = families["adaptive_vs_fixed" if comparator=="fixed_mutation" else "optimizer_controls_exploratory"]
        for key in OPT_ENDPOINTS:
            a,b = ({seed: v["nested"][arm][key] for seed,v in cases.items()}
                   for arm in ("phasecert_de", comparator))
            tests[f"{comparator}/{key}"] = compare(a,b,infer=infer)
    for family in families.values():
        holm(family)
    arms = {arm: {seed: row["ablation"][arm] for seed,row in cases.items()} for arm in ARMS}
    a,b = ({seed: row["mean_headroom"] for seed,row in arms[arm].items()
            if row["classifiable"] and sum(row["outcomes"].get(key,0) for key in pilot.DONE) == 2}
           for arm in ARMS)
    headroom = compare(b,a,higher=True,infer=infer)
    holm({"headroom":headroom})
    rates = {}
    for arm, records in arms.items():
        rows = list(records.values())
        observed = [row for row in rows if row["classifiable"]]
        completed = sum(any(key in pilot.DONE for key in row["outcomes"]) for row in rows)
        rates[arm] = {"final_violations": rate(sum(row["violation"] for row in rows),completed),
                      "confirmed_oom": rate(sum(row["oom"] for row in observed),len(observed)),
                      "observed_success": rate(sum(row["success"] for row in rows),
                                               sum(success_observed(row) is not None for row in rows)),
                      "successful_over_scheduled": [sum(row["success"] for row in rows),len(scheduled)],
                      "incomplete_draws": sorted(set(scheduled)-records.keys()),
                      "peaks_bytes": summary([row["mean_peak"] for row in rows if row["mean_peak"] is not None]),
                      "headroom_bytes": summary([row["mean_headroom"] for row in rows if row["mean_headroom"] is not None]),
                      "verifier_rejections": sum(row["screening_rejections"] for row in rows),
                      "no_output": sum(row["no_output"] for row in rows),
                      "seconds": {key: sum(row["seconds"][key] for row in rows)
                                  for key in ("optimizer","packing","screening","independent_validation")}}
    quality_and_timing = {}
    for method in ("phasecert_de","activation"):
        rows = [case["observations"][method] for case in cases.values()]
        quality_and_timing[method] = {
            "quality": {k: summary([row["quality"][k] for row in rows if row["quality"]]) for k in QUALITY},
            "deployment": {k: summary([row["deployment"][k]["mean"] for row in rows
                                       if row["deployment"][k]["n"] == 2])
                           for k in (*DEPLOYMENT,"peak_commit_bytes")},
            "visit_statuses": dict(Counter(v["status"] for row in rows for v in row["visits"])),
            "no_output": sum(row["pack"] is None for row in rows)}
    def paired_binary(key, value):
        return binary_pairs([(value(case["ablation"][ARMS[0]]),value(case["ablation"][ARMS[1]]))
                             for case in cases.values()],key,infer=infer)
    return {"scheduled": scheduled, "matched_seeds": sorted(matched),
            "observed_unmatched_seeds": sorted(cases.keys()-matched.keys()),
            "incomplete_seeds": sorted(set(scheduled)-cases.keys()), "inference_unsealed": infer,
            "primary_headroom": headroom, "competitive_rates": rates,
            "competitive_binary": {
                "oom": paired_binary("actual confirmed OOM",lambda row: row["oom"] if row["classifiable"] else None),
                "success": paired_binary("both visits within cap",success_observed)},
            "common_budget_descriptive": quality_and_timing,
            "matched_tests": groups, "nested_optimizer_tests": families}


def recheck_quality(row, evidence, plan):
    frozen = read(SPEC)
    current = RAW / f"{NAME}-validation"
    old = read(manifest("cpu-study-validation"))
    new = read(manifest(f"{NAME}-validation"))
    score = read(ROOT / evidence["score_path"])
    digest = row["pack"]["sha256"]
    if score["artifact"]["sha256"] != digest or score["validation_manifest_sha256"] != sha256(SPEC):
        raise ValueError("Archived validation aggregate belongs to another artifact or subset")
    metrics = {}
    for key, dataset in frozen["datasets"].items():
        specs = dataset.get("spans", [dataset])
        records = evidence["score_receipts"][key]
        if len(records) != len(specs):
            raise ValueError("Missing frozen validation piece")
        measured = []
        for spec, record in zip(specs, records, strict=True):
            path = ROOT / record["cache_receipt"]
            choices = "items" in spec
            protocol = VALIDATION_PLAN["choice_protocol" if choices else "ppl_protocol_per_span"]
            expected = evaluation_key(digest, spec["sha256"], new["inputs"]["runtime_archive_sha256"],
                                      {"task": key,"protocol": protocol,
                                       "evaluator_sha256": plan["sources"]["src/phasecert/cpu_quality.py"]})
            allowed = (current/"score-cache"/f"{expected}.json", OLD_VALIDATION/"score-cache"/f"{expected}.json")
            if (path not in allowed or record["evaluation_key"] != expected
                    or sha256(path) != record["receipt_sha256"] or sha256(ROOT/spec["path"]) != spec["sha256"]):
                raise ValueError("Validation receipt does not match the frozen input or cache key")
            saved = read(path)
            source = new if path == allowed[0] else old
            if saved["command_id"] != record["command_id"] or saved["evaluation_key"] != expected:
                raise ValueError("Validation command identity changed")
            out, err = check_command(source["commands"][record["command_id"]])
            if choices:
                value = parse_choice(out,spec["items"])
            else:
                tokens, _ = check_command(old["commands"][spec["token_command_id"]])
                ids = json.loads(tokens)
                value = parse_ppl(out+"\n"+err,ids)
            if value != saved["measurement"]:
                raise ValueError("Validation measurement differs from raw scorer output")
            measured.append(value["accuracy" if choices else "ppl"])
        metrics[key] = measured[0] if "spans" not in dataset else math.exp(fmean(map(math.log,measured)))
    expected = {k: v["ppl" if "ppl" in v else "accuracy"] for k,v in score["results"].items()}
    if set(metrics) != set(QUALITY) or any(not math.isclose(metrics[k], expected[k], rel_tol=1e-14) for k in metrics):
        raise ValueError("Recomputed scores differ from the archived validation aggregate")
    return expected


def recheck_draw(path, data, plan):
    record = data["archived_result"]
    seed = record["seed"]
    raw = RAW/path.stem
    if (data.get("phase_selection") is not None or data["plan"]["plan_sha256"] != sha256(PLAN_PATH)
            or record["status"] != "archived observed outcomes; no eligible handoff"):
        raise ValueError("Archived draw was not finalized under this protocol")
    for method, row in record["observations"].items():
        labels = [x["visit"] for x in data["plan"]["matched"]["order"] if x["method"] == method]
        visits = [native_visit(data,label,row["pack"],archive=path,raw_root=raw) for label in labels] if row["pack"] else []
        if visits != row["visits"] or metric_values(visits) != row["deployment"]:
            raise ValueError("Archived deployment differs from raw receipts")
        quality = data.get("prospective_validation", {}).get(method)
        if quality:
            if recheck_quality(row,quality,plan) != row["quality"]:
                raise ValueError("Archived validation differs from the per-draw report")
        elif row["quality"] is not None or row["pack"] is not None:
            raise ValueError("Returned artifact is missing its frozen validation receipt")
    if competitive(data,archive=path,raw_root=raw)["pairs"][str(seed)] != record["ablation"]:
        raise ValueError("Archived competitive comparison differs from raw receipts")
    return {**record,"nested":trace_summary(ROOT/record["optimizer"]["path"],record["optimizer"],plan["optimizer_plan"])}


def publish(plan):
    scheduled = [str(seed) for batch in plan["batches"] for seed in batch]
    cases = {}
    for seed in scheduled:
        path = manifest(f"{NAME}-seed-{seed}")
        data = read(path)
        if "archived_result" in data:
            cases[seed] = recheck_draw(path,data,plan)
    state = manifest(NAME)
    if not cases and not state.exists():
        print("No prospective measurements. The frozen protocol is ready.")
        return
    third = read(state)["nights"].get("3") if state.exists() else None
    infer = len(cases) == len(scheduled) or (bool(third) and
            datetime.now(timezone.utc) >= datetime.fromisoformat(third["deadline"]))
    data = {"protocol_sha256":sha256(PLAN_PATH),"draws":cases,
            "fixed_baselines":{"native":manifest("cpu-de-corrective-results").relative_to(ROOT).as_posix(),
                               "optimized_gptq":manifest("cpu-gptq-packed-ov").relative_to(ROOT).as_posix()},
            "analysis":comparisons(cases,scheduled,infer=infer)}
    write_json(OUT,data)
    print(f"Verified {len(cases)}/{len(scheduled)} draws. Final tests available: {infer}.")

