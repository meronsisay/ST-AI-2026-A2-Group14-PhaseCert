"""Consolidate PhaseCert-DE evidence and replay the final addition receipts."""

import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_budget_report import LABELS as BUDGET_LABELS
from .cpu_calibration_eval import losses
from .cpu_de_final import holm, summary
from .cpu_extension import OLD_VALIDATION
from .cpu_extension_report import contrast
from .cpu_extension_validation import native_panel, panel_metrics, relative, summarize_task, tokens_for
from .cpu_final_extension import (BUDGET_RESULTS, DEPLOYMENTS, EVIDENCE, GPTQ, INPUTS, JOURNAL, NIGHT1,
                                  NIGHT1_PLAN, NIGHT1_RAW, NIGHT1_RESULTS, PLAN, RAW, RESULTS, SESSION,
                                  SPEC, TASKS, added_panel, gptq)
from .cpu_prospective import draw_name
from .cpu_prospective_analysis import OUT, comparisons, trace_summary
from .cpu_prospective_plan import PLAN_PATH, manifest
from .m2 import decode_kl
from .m2_protocol import check_command, fingerprint, read
from .m2_summary import atomic_text, table
from .manifest import sha256, write_json
from .runtime import Runtime

TITLE = ("WikiText-2 PPL", "C4 PPL", "PIQA %", "HellaSwag %", "ARC-Easy %")
METHOD_LABELS = {"phasecert_de": "PhaseCert-DE", "fp16": "FP16", "q8_0": "Q8_0",
                 "q4_k": "Q4_K", "q5_k": "Q5_K", "activation": "Activation sensitivity",
                 "gptq_cpu": "OpenVINO GPTQ Int4"}
ARM_LABELS = {"hard_verified": "Hard PhaseCert-DE", "penalty_only": "Penalty DE"}
STUDY_REPORT = "cpu-de-prospective.md"
NIGHT1_REPORT = "cpu-de-extension-v1.md"
BUDGET_REPORT = "cpu-de-budget-v1.md"
FIGURE_PATHS = tuple(sorted(relative(p) for p in (ROOT/"runs/evidence").glob("cpu-de-budget-v1-*.svg")))


def reader(data, path):
    return Runtime(data["config"], SimpleNamespace(data=data, raw=path))


def expanded_ablation(plan, old, supplement):
    original = read(SPEC)
    tokenizer = read(NIGHT1)
    original_runtime = reader(tokenizer, NIGHT1_RAW)
    runtime = reader(read(JOURNAL), RAW) if JOURNAL.is_file() else None
    archive = read(NIGHT1_PLAN)["artifact_sources"]
    old_tokens = read(OLD_VALIDATION)
    rows = {}
    for seed, pair in plan["artifacts"].items():
        rows[seed] = {}
        for arm, digest in pair.items():
            data = old["ablation"][seed][arm]
            if data["sha256"] != digest or archive[digest]["pack"]["sha256"] != digest:
                raise ValueError("Ablation artifact differs from the frozen allocation")
            pack = archive[digest]["pack"]
            saved = native_panel(original_runtime, pack, original, old_tokens, verify_only=True)
            if saved != data["score_receipts"] or panel_metrics(saved) != data["quality"]:
                raise ValueError("Night 1 original-panel score differs from raw receipts")
            added = (added_panel(runtime, pack, supplement, tokenizer, verify_only=True) if runtime else
                     {task: [None]*len(dataset.get("spans", [dataset])) for task, dataset in supplement["datasets"].items()})
            quality = {k: summarize_task([p["measurement"] for p in saved[k]+v]) if all(v) else None
                       for k, v in added.items()}
            for index, k in enumerate(TASKS):
                if quality[k] and quality[k].get("tokens" if index < 2 else "items") != (8160 if index < 2 else 256):
                    raise ValueError(f"Expanded validation denominator differs for {k}")
            rows[seed][arm] = {**data, "old_quality": data["quality"], "quality": quality,
                               "added_receipts": added, "map_sha256": pack["map_sha256"], "unit_map": pack["unit_map"]}
    stats = {}
    for task in TASKS:
        a, b = ({seed: pair[arm]["quality"][task]["value"] for seed, pair in rows.items() if pair[arm]["quality"][task]}
                for arm in ("hard_verified", "penalty_only"))
        stats[task] = contrast(a, b, task in TASKS[2:])
    holm(stats)
    return rows, stats


def same_task(actual, expected, journal):
    if "items" in expected:
        return actual["items"] == expected["items"]
    if len(actual["spans"]) != len(expected["spans"]):
        return False
    return all((ROOT/a["path"]).resolve() == (ROOT/b["path"]).resolve()
               and a["token_ids"] == tokens_for(b, journal)[:2048]
               for a, b in zip(actual["spans"], expected["spans"], strict=True))


def phase_attribution(phases, lifetime_peak):
    reached = next((i for i, p in enumerate(phases) if p["peak_working_set_bytes"] == lifetime_peak), None)
    if reached is None:
        return {"first_equal_marker": None, "previous_marker": phases[-1]["phase"] if phases else None}
    return {"first_equal_marker": phases[reached]["phase"],
            "previous_marker": phases[reached-1]["phase"] if reached > 0 else None,
            "layer": phases[reached].get("layer")}


def vendor_report(supplement, *, stage_roots=None):
    with patch.object(sys, "path", [str(ROOT/"tools"), *sys.path]):
        from evaluate_cpu_gptq_packed import checked_result

        base = gptq.VENDOR_RAW/"validation"/"workloads.json"
        workloads = read(base)
        old = read(gptq.GPTQ_EVIDENCE)
        checkpoint = read(manifest("cpu-gptq-validation"))["identity"]["weights_sha256"]
        stages = old["stages"]
        original = read(SPEC)
        original_tokens = read(OLD_VALIDATION)
        for task in TASKS:
            if not same_task(workloads["datasets"][task], original["datasets"][task], original_tokens):
                raise ValueError("Archived GPTQ validation inputs differ from the first half of Option A")
        for stage, receipt in stages.items():
            if (receipt["snapshot_sha256"] != checkpoint or receipt["workloads_sha256"] != sha256(base)
                    or receipt["backend"] != "openvino"
                    or checked_result(ROOT, receipt, workloads, stage) != receipt["measurement"]):
                raise ValueError(f"Original vendor receipt failed replay for {stage}")
    reference = stages["deployment"]
    original_stdout = [json.loads(line) for line in (ROOT/reference["stdout"]).read_text(encoding="utf-8").splitlines()]
    reference_trace = [entry["request"]["token_ids"] for entry in original_stdout if "request" in entry]
    vendor = {"archive": relative(gptq.GPTQ_EVIDENCE), "weight_sha256": checkpoint,
              "parity": {k: stages["parity"]["measurement"][k] for k in
                         ("compressed_cpu_primitives", "compressed_cpu_calls", "compressed_cpu_projections")},
              "original": reference, "repeats": {}, "expanded": {}, "readiness": read(RAW/"backend-readiness.json")}
    for label in (*DEPLOYMENTS, *TASKS):
        roots = (GPTQ, NIGHT1_RAW/"gptq") if stage_roots is None else stage_roots
        source = next((directory/f"{label}.json" for directory in roots
                       if (directory/f"{label}.json").is_file()), None)
        if source is None:
            continue
        record = read(source)
        stdout, phases = gptq.verify_receipt(record)
        if record["snapshot_sha256"] != checkpoint:
            raise ValueError("New GPTQ score or deployment does not identify the pinned vendor checkpoint")
        if label in DEPLOYMENTS:
            trace = [entry["request"]["token_ids"] for entry in stdout if "request" in entry]
            vendor["repeats"][label] = {
                "receipt": relative(source), "record": record, "measurement": stdout[-1]["result"],
                "phases": phases, "attribution": phase_attribution(phases, record["peak_working_set_bytes"]),
                "same_workload": record["sha256"]["input"] == sha256(base),
                "token_parity": trace == reference_trace}
        else:
            frozen_task = supplement["datasets"][label]
            new_task = read(ROOT/record["input"])["datasets"][label]
            if not same_task(new_task, frozen_task, read(NIGHT1)):
                raise ValueError("New GPTQ validation no longer matches the frozen added panel")
            base_rows = [json.loads(line)["score"] for line in (ROOT/stages[label]["stdout"]).read_text(
                encoding="utf-8").splitlines()[1:-1]]
            added_rows = [entry["score"] for entry in stdout[1:-1]]
            combined = base_rows+added_rows if "nll" in base_rows[0] else [{"items": base_rows}, {"items": added_rows}]
            scores = summarize_task(combined)
            if scores.get("items", scores.get("tokens")) != (8160 if "nll" in base_rows[0] else 256):
                raise ValueError("Expanded vendor score has a different denominator")
            vendor["expanded"][label] = {**scores, "receipt": relative(source),
                                          "original_receipt": stages[label]["stdout"]}
    compatible = [{"record": reference, "measurement": reference["measurement"]}]
    compatible.extend(row for row in vendor["repeats"].values() if row["same_workload"] and row["token_parity"])
    vendor["visit_summary"] = {"n": len(compatible), **{key: summary([r["record"][key] for r in compatible])
                                           for key in ("peak_working_set_bytes", "peak_commit_bytes")},
                               "workloads": {w: {k: summary([r["measurement"]["workloads"][w][k] for r in compatible])
                                                  for k in ("ttft_ms", "tpot_ms", "decode_tokens_per_second")}
                                             for w in ("short", "long")}}
    return vendor


def receipt_scope(budgets):
    checks = {}
    for cap, draws in sorted(budgets["cases"].items()):
        states = {"hard_eligible": 0, "penalty_eligible": 0, "changes": 0, "screens": 0, "uniform_skips": 0,
                  "screening_seconds": 0.0, "fallback_seconds": 0.0, "receipts": {}}
        for seed, case in draws.items():
            proof = case["proof"]
            hard, soft = (case["arms"][k] for k in ("hard_verified", "penalty_only"))
            states["hard_eligible"] += hard["eligible"]
            states["penalty_eligible"] += soft["eligible"]
            states["changes"] += proof["selection_changed"]
            states["uniform_skips"] += proof["uniform_skips"]
            states["screening_seconds"] += proof["screening_seconds"]
            screens = [row for row in proof["screening"] if "measurement" in row]
            states["screens"] += len(screens)
            states["fallback_seconds"] += sum(row["measurement"]["seconds"] for row in screens if row.get("slot") == 2)
            states["receipts"][seed] = {"initial": proof["initial"], "encoded_only": proof["encoded_only"],
                                        "returned_hard_sha256": hard["sha256"], "returned_hard_map": hard["map_sha256"],
                                        "penalty_sha256": soft["sha256"], "screens": screens, "independent": hard["visits"]}
            if cap == "1700000000":
                bound = read(ROOT/"runs/manifests/cpu-de-budget-v1-plan.json")["scheduled"][cap]["file_caps"][0]
                face, fallback = screens
                if (proof["initial"]["encoded_bytes"] > bound or face["slot"] != 1 or fallback["slot"] != 2
                        or face["measurement"]["peak_working_set_bytes"] <= int(cap)
                        or fallback["measurement"]["peak_working_set_bytes"] > int(cap)
                        or fallback["artifact"]["sha256"] != hard["sha256"]
                        or not hard["eligible"] or len(hard["visits"]) != 2
                        or any(v["peak_working_set_bytes"] > int(cap) for v in hard["visits"])):
                    raise ValueError(f"Scope of 1,700 MB measured-verifier finding differs for {seed}")
        checks[cap] = states
    return checks


def verify_prospective(prospective):
    plan = read(PLAN_PATH)
    draws = prospective["draws"]
    profiles = traces = 0
    for seed, case in draws.items():
        source = read(manifest(draw_name(seed)))
        measured = source["draw_profiles"]
        reference = source["draw_reference"]["measurement"]
        baseline = source["draw_baseline"]
        if (len(measured) != 84 or source["profiles_complete"] != fingerprint(
                {"profiles": measured, "losses": source["draw_losses"]})
                or reference["raw_sha256"] != source["draw"]["sha256"]):
            raise ValueError("Archived sensitivity profile inventory differs")
        scores = {}
        for name, record in {"baseline": baseline, **measured}.items():
            command = source["commands"][record["command_id"]]
            metrics = decode_kl(check_command(command))
            if (record["sleep_events"] != [] or command["job_key"] != record["key"]
                    or record["reference_sha256"] != reference["sha256"]
                    or record["measurement"]["metrics"] != metrics):
                raise ValueError(f"Sensitivity receipt failed replay for {seed} {name}")
            scores[name] = metrics["mean_kl"]["mean"]
        baseline_value = scores.pop("baseline")
        if losses(scores, baseline_value, source["draw_losses"]) != source["draw_losses"]:
            raise ValueError("Frozen sensitivity loss table differs from the profile scores")
        profiles += len(measured)
        optimizer = case["optimizer"]
        traces += len(optimizer["traces_sha256"])
        if trace_summary(ROOT/optimizer["path"], optimizer, plan["optimizer_plan"]) != case["nested"]:
            raise ValueError("Closed optimizer statistic differs from its trace receipts")
    if profiles != 588 or traces != 840:
        raise ValueError("Closed study profile or optimizer coverage differs")
    if comparisons(draws, prospective["analysis"]["scheduled"], infer=True) != prospective["analysis"]:
        raise ValueError("Replayed prospective statistical decisions differ from the registered analysis")
    return {"draws": len(draws), "sensitivity_profiles": profiles, "optimizer_runs": traces}


def build():
    plan = read(PLAN)
    for name, digest in plan["sources"].items():
        if sha256(ROOT/name) != digest:
            raise ValueError(f"Protected source or final-session protocol changed: {name}")
    old = read(NIGHT1_RESULTS)
    supplement = read(INPUTS)
    prospective = read(OUT)
    budget = read(BUDGET_RESULTS)
    ablation, tests = expanded_ablation(plan, old, supplement)
    vendor = vendor_report(supplement)
    return {"protocol_sha256": sha256(PLAN), "prospective": prospective["analysis"],
            "prospective_integrity": verify_prospective(prospective),
            "nested_optimizer": {seed: draw["nested"] for seed, draw in prospective["draws"].items()},
            "night1_original_quality_tests": old["paired_quality"], "night1_original_speed_tests": old["paired_throughput"],
            "matched_q5": old["matched_q5"], "expanded_native": old["expanded_native"],
            "expanded_ablation": ablation, "expanded_ablation_tests": tests,
            "vendor": vendor, "budget_checks": receipt_scope(budget), "budget_descriptive": budget["descriptive"],
            "budget_statistics": budget["statistics"], "footprint_matches": budget["footprint_matches"],
            "session": read(SESSION), "raw_bytes": sum(p.stat().st_size for p in RAW.rglob("*") if p.is_file())}


def nfmt(value, places=3):
    return f"{value:,.{places}f}" if value is not None else "n/r"


def mean_sd(stats, scale=1):
    return "n/r" if stats["mean"] is None else nfmt(stats["mean"]*scale) + (
        " ± " + nfmt(stats["sd"]*scale) if stats["sd"] is not None else "")


def change_table(stats, scale_by_key=None):
    scale_by_key = scale_by_key or {}
    data = []
    for key, row in stats.items():
        scale = scale_by_key.get(key, 100 if key in TASKS[2:] else 1e-6 if key.endswith("_bytes") else 1)
        effect = row["effect"]
        ci = effect.get("normal_difference_95_ci")
        data.append((key, row["pairs"], mean_sd(effect, scale), " to ".join(nfmt(v*scale) for v in ci) if ci else "n/r",
                     f"{row['wins']}/{row['ties']}/{row['losses']}",
                     nfmt(row["p_exact_two_sided"], 6), nfmt(row.get("p_holm"), 6),
                     ("yes" if row["p_holm"] < .05 else "no") if row.get("p_holm") is not None else "n/r"))
    return table(("Endpoint","Pairs","Mean difference ± SD","95% paired t interval","Win/Tie/Loss",
                  "Exact p","Holm p","Holm p < 0.05"), data)


def quality_row(rows, field):
    measurements = []
    for i, k in enumerate(TASKS):
        values = [r[field][k]["value"] for r in rows if r[field][k]]
        measurements.append(mean_sd(summary(values), 100 if i >= 2 else 1))
    return measurements


def render(data):
    ongoing = data["session"]["attempts"]
    checks = data["session"].get("gptq_checks", [])
    p = data["prospective"]
    lines = ["# PhaseCert-DE consolidated experimental evidence", "",
             "The closed prospective study uses seven frozen calibration draws. The initial exploratory comparison "
             "uses three other draws. Option A and the resident-budget transfer reuse the seven prospective draws. "
             "Deployment repeats measure process variability. Optimizer seeds are nested within draws. "
             "No analysis treats those repetitions as additional calibration draws.", "",
             "## A. Closed prospective study", "",
             "The registered primary endpoint is hard-minus-penalty resident headroom in decimal MB at the 1,600 MB cap. "
             "It is a paired seven-draw comparison with a separate one-test family. The effect is positive for each draw. "
             "The practical effect is increased measured headroom for the combined search, repair and verification policy.", ""]
    lines += change_table({"working_set_headroom_bytes": p["primary_headroom"]})
    lines += ["", "The source contains the prespecified binary results, individual visit receipts and common-budget descriptive rows. "
              "At this cap, hard-verified deployment succeeded on seven draws and penalty-only deployment on four. "
              "The paired McNemar p-value for deployment success is "
              f"{p['competitive_binary']['success']['p_exact_mcnemar']:.6f}.",
              "", "Receipt replay verified 588 sensitivity profiles and 840 optimizer runs across seven draws.",
              "", f"[Prospective report]({STUDY_REPORT}) · [Registered analysis](../manifests/{OUT.name}) · "
              "[Per-draw receipts](../manifests/cpu-de-prospective.json) · [Earlier exploratory study](cpu-de-final.md)",
              "", "## B. Competitive memory-certificate ablation", "",
              "The original panel has 16 windows per perplexity corpus and 128 items per classification task. Option A "
              "adds a disjoint set of the same size. The 14 GGUF identities and all deployment measurements are the Night 1 "
              "competitive pair outputs. Original receipts are reused and only the added data are scored. Perplexity "
              "aggregates negative log-likelihood over scored tokens. Native negative log-likelihood is reconstructed "
              "at the precision of the printed span perplexities. Accuracy aggregates exact correct counts.", ""]
    rows = []
    for arm, label in ARM_LABELS.items():
        selected = [pair[arm] for pair in data["expanded_ablation"].values()]
        n = sum(all(row["quality"].values()) for row in selected)
        rows.append((label, f"{n}/7", *quality_row(selected, "quality"),
                     mean_sd(summary([r["effective_bits"] for r in selected])),
                     mean_sd(summary([r["deployment"]["mean_peak"] for r in selected]), 1e-6),
                     *(mean_sd(summary([r["timing"][f"{w}_decode_tokens_per_second"]["mean"] for r in selected]))
                       for w in ("short", "long"))))
    lines += table(("Arm","Complete artifacts",*TITLE,"Effective bits","Peak RAM MB","Short tok/s","Long tok/s"), rows)
    detail = []
    for seed, pair in data["expanded_ablation"].items():
        for arm, row in pair.items():
            detail.append((seed, ARM_LABELS[arm], row["sha256"][:12],
                           *(nfmt(row["quality"][k]["value"]*(100 if k in TASKS[2:] else 1))
                             if row["quality"][k] else "n/r" for k in TASKS),
                           nfmt(row["effective_bits"]), nfmt(row["deployment"]["mean_peak"]/1e6),
                           *(nfmt(row["timing"][f"{w}_decode_tokens_per_second"]["mean"]) for w in ("short","long"))))
    lines += ["", *table(("Draw","Arm","GGUF hash",*TITLE,"Effective bits","Peak RAM MB","Short tok/s","Long tok/s"), detail)]
    lines += ["", "The supplementary hard-minus-penalty contrasts pair the same artifact-producing draw. "
              "Accuracy effects are percentage points. Holm covers these five Option A quality endpoints.", ""]
    lines += change_table(data["expanded_ablation_tests"])
    directions = []
    for k, row in data["expanded_ablation_tests"].items():
        old = data["night1_original_quality_tests"][k]["effect"]["mean"]
        new = row["effect"]["mean"]
        scale = 100 if k in TASKS[2:] else 1
        comparison = ("pending" if new is None or row["pairs"] < 7 else
                      "same direction" if (old > 0)-(old < 0) == (new > 0)-(new < 0) else "changed direction")
        directions.append((k, nfmt(old*scale), nfmt(new*scale if new is not None else None), comparison))
    lines += ["", *table(("Endpoint","Original hard minus penalty","Option A hard minus penalty","Direction"), directions),
              "", "Night 1 throughput contrasts use the same deployment receipts. The two timings have their own Holm family.", ""]
    lines += change_table(data["night1_original_speed_tests"])
    lines += ["", f"[Original-panel paired findings]({NIGHT1_REPORT}#paired-hard-minus-penalty-contrasts) · "
              f"[Exact artifact maps and added scoring receipts](../manifests/{RESULTS.name})",
              "", "## C. Matched activation sensitivity", "",
              "The closed 1,600 MB comparison pairs seven draws at the same packed size and format counts, within a 5 MB "
              "measured footprint tolerance. The effects are PhaseCert minus activation. Quality and deployment have separate "
              "Holm families. Accuracy is in percentage points, latency in ms and decode rate in tokens/s.", ""]
    for family in p["matched_tests"].values():
        lines += [*change_table(family), ""]
    lines += [f"[Original matched allocation and visit receipts]({STUDY_REPORT}#b-matched-footprint-comparison)",
              "", "## D. Matched Q5_K comparisons", "",
              "Two prespecified mixed artifacts and their uniform Q5_K references had two fresh process visits per method. "
              "The two distinct artifact comparisons are descriptive. All eight visits passed the cap and both pairs "
              "met the 5 MB measured-footprint tolerance.", ""]
    q5_rows = []
    for seed, pair in data["matched_q5"].items():
        a, b = (pair["arms"][method] for method in ("mixed", "q5_k"))
        q5_rows.append((seed, pair["status"], a["file_bytes"]-b["file_bytes"],
                        nfmt(pair["mean_peak_difference_bytes"]/1e6),
                        *(nfmt(a["quality"][k]-b["quality"][k]) for k in TASKS[:2]),
                        *(nfmt(a["timing"][f"{w}_decode_tokens_per_second"]["mean"]
                               -b["timing"][f"{w}_decode_tokens_per_second"]["mean"]) for w in ("short","long"))))
    lines += table(("Draw","Status","Packed bytes Δ","Peak MB Δ","WikiText-2 PPL Δ","C4 PPL Δ","Short tok/s Δ","Long tok/s Δ"), q5_rows)
    lines += ["", f"[Eight matched Q5_K deployment receipts]({NIGHT1_REPORT}#two-map-uniform-q5_k-comparison)", "",
              "## E. Option A seven-method panel", "",
              "The frozen targets are 32 windows per corpus and 256 items per task. PhaseCert-DE has seven calibration "
              "draws. The activation control has one distinct artifact shared across seven draws. The fixed references "
              "have one artifact each. Available native rows reuse the Night 1 panel.", ""]
    panel = []
    for method, label in METHOD_LABELS.items():
        if method == "gptq_cpu":
            v = data["vendor"]["expanded"]
            panel.append((label, 1, *(nfmt(v[k]["value"]*(100 if k in TASKS[2:] else 1)) if k in v else "n/r" for k in TASKS),
                          f"{len(v)}/5 tasks"))
        else:
            rows = [r for r in data["expanded_native"] if r["method"] == method]
            measurements = [{k: v["expanded"] for k, v in row["tasks"].items()} for row in rows]
            panel.append((label, len({r["sha256"] for r in rows}),
                          *quality_row([{"quality": values} for values in measurements], "quality"),
                          f"{sum(all(m.values()) for m in measurements)}/{len(rows)} rows"))
    lines += table(("Method","Distinct artifacts",*TITLE,"Coverage"), panel)
    lines += ["", f"[Frozen Option A inputs]({relative_link(INPUTS)}) · [Native Option A replay]({NIGHT1_REPORT}#option-a-expanded-native-and-vendor-validation)",
              "", "## F. Resident-memory budget transfer", "",
              "The 1,600 MB figures below use the archived competitive comparison. The 1,500 and 1,700 MB figures use "
              "the same seven calibration draws and original-panel quality. Valid deployment pairs use both independent "
              "process observations. Over-cap completed models remain in the descriptive quality and speed summaries.", ""]
    transfer = []
    for cap, arms in sorted(data["budget_descriptive"].items()):
        for arm, v in arms.items():
            t = v["deployment"]
            transfer.append((int(cap)//1_000_000,BUDGET_LABELS[arm],f"{v['eligible']}/{v['scheduled']}",
                             v["over_cap"],v["oom"],mean_sd(t["peak_working_set_bytes"],1e-6),
                             *(mean_sd(v["quality"][k],100 if k in TASKS[2:] else 1) for k in TASKS),
                             *(mean_sd(t[f"{w}_decode_tokens_per_second"]) for w in ("short","long"))))
    lines += table(("Cap MB","Method","Within cap","Over-cap draws","OOM draws","Peak MB",*TITLE,"Short tok/s","Long tok/s"), transfer)
    lines += ["", "Hard-minus-penalty headroom is in decimal MB. The supplementary headroom tests use the deployment "
              "family for each budget. The registered 1,600 MB primary test is shown in section A.", ""]
    headroom = {cap+" MB": row["penalty_only"]["deployment"]["working_set_headroom_bytes"]
                for cap, row in sorted(data["budget_statistics"].items()) if cap != "1600000000"}
    lines += change_table(headroom, dict.fromkeys(headroom, 1e-6))
    binary = []
    for cap, groups in sorted(data["budget_statistics"].items()):
        for arm, families in groups.items():
            for endpoint, row in families["binary"].items():
                binary.append((int(cap)//1_000_000,BUDGET_LABELS[arm],endpoint,row["pairs"],row["hard_only"],row["control_only"],
                               nfmt(row["p_exact_two_sided"],6),nfmt(row.get("p_holm"),6),
                               ("yes" if row["p_holm"] < .05 else "no") if row.get("p_holm") is not None else "n/r"))
    lines += ["", *table(("Cap MB","Control","Binary endpoint","Pairs","Hard only","Control only","Exact McNemar p","Holm p",
                         "Holm p < 0.05"), binary),
              "", f"[All per-budget tests, raw effects, intervals and sample counts]({BUDGET_REPORT}#exploratory-paired-results)"
              f" · [Allocation and request timing]({BUDGET_REPORT}#allocation-and-request-timing)",
              "", "## G. Isolated measured-verifier contribution", ""]
    lines += table(("Cap MB","Hard within","Penalty within","Selections changed","Uniform skips","Measured screens","Screening seconds"),
                   [(int(cap)//1_000_000,v["hard_eligible"],v["penalty_eligible"],v["changes"],v["uniform_skips"],
                     v["screens"],nfmt(v["screening_seconds"])) for cap,v in data["budget_checks"].items()])
    upper = data["budget_checks"]["1700000000"]
    lines += ["", "At 1,700 MB each initial candidate passed the encoded-byte rule and exceeded the measured resident cap. "
              "Every second screened candidate passed, matched its returned GGUF hash and passed two independent process visits. "
              f"The seven fallback screens took {nfmt(upper['fallback_seconds'],2)} s. The five historical 1,600 MB uniform "
              "skips occurred before measurement.", ""]
    lines += table(("Draw","Initial map","Initial peak MB","Fallback map","Screen peak MB","Independent peaks MB"),
                   [(seed, r["screens"][0]["map_sha256"][:12],
                     nfmt(r["screens"][0]["measurement"]["peak_working_set_bytes"]/1e6),
                     r["returned_hard_map"][:12],nfmt(r["screens"][1]["measurement"]["peak_working_set_bytes"]/1e6),
                     " / ".join(nfmt(v["peak_working_set_bytes"]/1e6) for v in r["independent"]))
                    for seed,r in upper["receipts"].items()])
    lines += ["", f"[All cap-scoped screening and independent acceptance receipts](../manifests/{BUDGET_RESULTS.name})",
              "", "## H. Optimizer performance and component ablations", "",
              "The prospective optimizer study nests 30 seeds per arm within each of seven draws. Component effects pair "
              "draw means. First hit is in generations, gap area and final gap are in integer surrogate objective units, "
              "and runtime is in seconds per optimizer run. Each of the four arms reached the independent MILP surrogate "
              "optimum on 210/210 runs. The earlier fixed-profile 30-seed experiment and three exploratory calibration "
              "draws have separate evidence.", ""]
    for family, contrasts in p["nested_optimizer_tests"].items():
        lines += [f"### {family.replace('_',' ').capitalize()}", ""]
        scale = {key: 100 for key in contrasts if key.endswith("/infeasible_fraction")}
        lines += [*change_table(contrasts, scale), ""]
    lines += [f"[Optimizer protocol, arm means and all contrasts]({STUDY_REPORT}#c-optimizer-component-confirmation) · "
              "[Separate fixed-profile 30-seed evidence](cpu-de-optimizer.md)", "",
              "## I. Optimized GPTQ CPU measurements", ""]
    vendor = data["vendor"]
    originals = {"Original": {"record": vendor["original"], "measurement": vendor["original"]["measurement"],
                                "compatible": "reference"}}
    repeats = {k: {**v, "compatible": v["same_workload"] and v["token_parity"]} for k, v in vendor["repeats"].items()}
    visit_rows = []
    for name,v in (originals | repeats).items():
        row = v["record"]
        visit_rows.append((name,v["compatible"],row.get("cap_status"),nfmt(row["peak_working_set_bytes"]/1e6),nfmt(row["peak_commit_bytes"]/1e6),
                           *(nfmt(v["measurement"]["workloads"][w][k]) for w in ("short","long")
                             for k in ("ttft_ms","tpot_ms","decode_tokens_per_second"))))
    labels = ("Peak MB","Commit MB","Short TTFT ms","Short TPOT ms","Short tok/s","Long TTFT ms","Long TPOT ms","Long tok/s")
    lines += table(("Visit","Compatibility","1,600 MB gate",*labels), visit_rows)
    avg = vendor["visit_summary"]
    lines += ["", *table(("Compatible visits",*labels), [(avg["n"],*(mean_sd(avg[k],1e-6) for k in
                  ("peak_working_set_bytes","peak_commit_bytes")),*(mean_sd(avg["workloads"][w][k]) for w in
                   ("short","long") for k in ("ttft_ms","tpot_ms","decode_tokens_per_second")))]), ""]
    if repeats:
        phases = [(k,x["phase"],nfmt(x["working_set_bytes"]/1e6),nfmt(x["peak_working_set_bytes"]/1e6))
                  for k,v in vendor["repeats"].items() for x in v["phases"] if x["phase"] != "projection_compiled"]
        lines += table(("Visit","Phase marker","Current resident MB","Lifetime peak MB"), phases)
        for k,v in vendor["repeats"].items():
            a=v["attribution"]
            lines += ["", f"{k} first observed the final lifetime high-water mark at {a['first_equal_marker'] or 'no sampled marker'}. "
                      f"The preceding marker was {a['previous_marker'] or 'process launch'}."]
    else:
        lines += ["The original receipt measures the lifetime peak including loading. It has no phase-resolved measurement "
                  "for attributing the observed peak or estimating visit-to-visit SD.", ""]
    lines += ["The vendor checkpoint has a separately pinned revision. Its exact dense source and calibration are unattested. "
              "Vendor timing uses an in-process inference boundary. The archived model parity stage and the small backend-readiness probe document "
              "compressed AVX-512 execution.", ""]
    eat = timezone(timedelta(hours=3), "EAT")
    lines += table(("Admission check (EAT)","Available GB","Required GB","Decision"),
                   [(datetime.fromisoformat(c["at"]).astimezone(eat).strftime("%Y-%m-%d %H:%M:%S"),
                     nfmt(c["available_ram_bytes"]/1e9),nfmt(c["required_ram_bytes"]/1e9),c["status"]) for c in checks])
    lines += ["", f"[Pinned GPTQ raw receipt index](../manifests/{gptq.GPTQ_EVIDENCE.name}) · "
              f"[Checkpoint and compressed-kernel readiness]({relative_link(RAW/'backend-readiness.json')})",
              "", "## Instructor-feedback coverage", "",
              *table(("Requested evidence","Status","Boundary"),
                     (("Native and CPU GPTQ original-panel baselines","Measured","One archived optimized GPTQ process visit. Native timing uses a different request boundary."),
                      ("Option A seven-method comparison","Complete" if len(vendor["expanded"]) == 5 else "Partial","Separate frozen validation panel with GPTQ coverage shown above."),
                      ("Significant, practically relevant memory endpoint","Supported","Registered 1,600 MB headroom and supplementary 1,500 MB compliance."),
                      ("Attribution to the measured verifier","Supported at 1,700 MB","Seven encoded-pass candidates rejected and seven verified fallbacks."),
                      ("Predictive-quality superiority","Unestablished","Report all paired quality directions, intervals and adjusted decisions."),
                      ("Optimizer and component evidence","Measured","Four arms and exact reference. Equal final surrogate fitness."),
                      ("Exact live resident limit","Unverified","P4 applies to the measured artifact and workload at the stipulated OS lifetime-peak gate."))),
              "", "## Scope of P1–P5", "",
              *table(("Property","Verified scope"),
                     (("P1","The proposed DE allocates without gradients on precision choices."),
                      ("P2","Each eligible block has four legal precision formats."),
                      ("P3","The journals report scored proposals, optimizer time, packing time, and measurement cost."),
                      ("P4","A returned hard allocation must satisfy the explicit measured budget for the exact artifact and workload."),
                      ("P5","The purpose-built DE and its component controls use the original search and repair rules."))),
              "", "## Session evidence", ""]
    checks_time = sum((datetime.fromisoformat(a["finished_at"])-datetime.fromisoformat(a["started_at"])).total_seconds()
                      for a in ongoing if "finished_at" in a)
    complete = sum(all(r["quality"].values()) for d in data["expanded_ablation"].values() for r in d.values())
    new_pieces = sum(piece is not None for d in data["expanded_ablation"].values() for r in d.values()
                     for pieces in r["added_receipts"].values() for piece in pieces)
    lines += [f"Option A ablation completed {complete}/14 artifacts and verified {new_pieces}/154 added scoring pieces. "
              f"The seven-method panel includes {len(vendor['expanded'])}/5 GPTQ tasks and "
              f"{len(vendor['repeats'])}/2 additional GPTQ deployment visits.", "",
              f"Runner elapsed across admitted attempts was {checks_time/3600:.3f} h. "
              f"Retained final-session raw files occupy {data['raw_bytes']/1e6:.3f} MB.", "",
              f"[Frozen final-session protocol](../manifests/{PLAN.name}) · [Consolidated manifest and receipts](../manifests/{RESULTS.name})", "",
              "Existing budget figures", ""]
    lines += [f"- [{Path(path).name}]({Path(path).name})" for path in FIGURE_PATHS]
    return "\n".join(lines)+"\n"


def relative_link(path):
    return (Path("..")/".."/relative(path)).as_posix()


def publish(*, verify_only=False):
    result = build()
    markdown = render(result)
    if verify_only:
        if result != read(RESULTS) or markdown != EVIDENCE.read_text(encoding="utf-8"):
            raise ValueError("Consolidated evidence differs from source receipt replay")
        print("Verified final supplementary report and manifest against source receipts.")
    else:
        write_json(RESULTS, result)
        atomic_text(EVIDENCE, markdown)
        print(f"Published {relative(EVIDENCE)} and {relative(RESULTS)}.")
