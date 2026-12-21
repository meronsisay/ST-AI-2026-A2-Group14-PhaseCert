"""Replay the new deployment receipts and report bounded memory reliability."""

from collections import Counter
from datetime import datetime
from statistics import fmean, median
from xml.etree import ElementTree

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_budget_figures import COLORS, canvas, label, line, node, ticks
from .cpu_budget_protocol import CAPS, verify_visit
from .cpu_de_final import summary
from .cpu_memory_robustness import EVIDENCE, FIGURE, PLAN, RESULTS, SESSION, VERIFICATION, cap_directory, journal_path
from .m2_protocol import read
from .m2_summary import atomic_text, table
from .manifest import now, sha256, write_json

MB = 1_000_000


def observations(plan, session):
    journals = {cap: read(journal_path(cap)) for cap in CAPS if journal_path(cap).is_file()}
    indexed = {}
    used = set()
    workers = set()
    last_finish = None
    for slot in plan["schedule"]:
        cap, name = slot["cap"], slot["label"]
        data = journals.get(cap, {})
        if name not in data.get("visits", {}):
            continue
        case = plan["cases"][slot["case"]]
        artifact = session["artifacts"][case["pack"]["sha256"]]["pack"]
        if any(artifact[k] != case["pack"][k] for k in ("sha256", "map_sha256", "unit_map", "total_file_bytes")):
            raise ValueError("Robustness measurement belongs to a different accepted GGUF")
        parsed = verify_visit(data, cap_directory(cap), name, artifact, cap, sha256(PLAN))
        checkpoint = data["visits"][name]
        if "receipt" in checkpoint:
            command_ids = [checkpoint["receipt"]["command_id"]]
            command_ids.extend(r["command_id"] for r in checkpoint["receipt"]["invalid_attempts"])
        else:
            command_ids = checkpoint["command_ids"]
        attempts = []
        for i in sorted(command_ids):
            command = data["commands"][i]
            path = cap_directory(cap)/"commands"/f"{i:06}.json"
            key = cap_directory(cap)/"records"/f"{command['job_key']}-invalid-{i}.json"
            if path in used or read(path) != command:
                raise ValueError("Robustness command was reused or differs from its raw receipt")
            used.add(path)
            launched = datetime.fromisoformat(command["started_at"])
            if last_finish is not None and launched < last_finish:
                raise ValueError("Deployment attempts overlap or differ from the frozen order")
            if command.get("finished_at"):
                last_finish = datetime.fromisoformat(command["finished_at"])
            if command.get("pid") is not None:
                worker = (command["pid"], launched)
                if worker in workers:
                    raise ValueError("The robustness plan reused a server worker")
                workers.add(worker)
            attempts.append({"command_id": i, "command_receipt": path.relative_to(ROOT).as_posix(),
                             "sha256": sha256(path), "started_at": command["started_at"],
                             "finished_at": command.get("finished_at"), "seconds": command.get("wall_seconds"),
                             "ac_at_start": command.get("ac_at_start"), "ac_at_end": command.get("ac_at_end"),
                             "ac_losses": command.get("ac_losses", []), "pid": command.get("pid"),
                             "invalid": read(key) if key.is_file() else None})
        indexed.setdefault(slot["case"], {})[str(slot["visit"])] = {**parsed, "label": name, "attempts": attempts,
                    "launch_conditions": data["launch_conditions"].get(name, []),
                    "encoded_bytes": case["encoded_bytes"], "actual_gguf_bytes": artifact["total_file_bytes"],
                    "peak_mb": parsed["peak_working_set_bytes"]/MB if parsed.get("peak_working_set_bytes") else None}
    if len(used) != sum(len(d["commands"]) for d in journals.values()) and all(
            len(indexed.get(case, {})) == plan["visits_per_case"] for case in plan["cases"]):
        raise ValueError("An unindexed deployment command remains after completion")
    return indexed


def per_case(case, visits, expected):
    cap = case["cap"]
    completed = [v for v in visits.values() if v["status"] in pilot.DONE]
    peaks = [v["peak_working_set_bytes"] for v in completed]
    historical = [v["peak_working_set_bytes"] for v in case["independent"]]
    screening = case["screening"][-1]["peak_working_set_bytes"]
    outcomes = Counter(v["status"] for v in visits.values())
    overruns = outcomes["completed over cap"]
    within = outcomes["completed within cap"]
    oom = outcomes["confirmed OOM"]
    invalid = outcomes["another failure"]
    status = ("over cap" if overruns else "confirmed OOM" if oom else "invalid or incomplete" if invalid
              else "all renewed visits within cap" if within == expected else "pending")
    return {"scheduled": expected, "new": visits, "status": status, "screening_bytes": screening,
            "historical_independent_peaks_bytes": historical, "new_stats": summary(peaks),
            "with_historical_independent": summary(historical+peaks), "visit_outcomes": dict(outcomes),
            "within": within, "overruns": overruns, "oom": oom, "invalid": invalid, "missing": expected-len(visits),
            "classifiable": len(completed)+oom, "all_new_within": within == expected,
            "any_valid_overrun": bool(overruns) if overruns or len(completed) == expected else None,
            "min_headroom_bytes": cap-max(peaks) if peaks else None, "max_headroom_bytes": cap-min(peaks) if peaks else None,
            "peak_range_bytes": max(peaks)-min(peaks) if peaks else None,
            "screening_to_new_worst_bytes": max(peaks)-screening if peaks else None,
            "screening_to_worst_independent_bytes": max(historical+peaks)-screening}


def by_budget(plan, cases):
    budgets = {}
    for cap in CAPS:
        group = {k: row for k, row in cases.items() if plan["cases"][k]["cap"] == cap}
        rows = list(group.values())
        draw_means = [r["new_stats"]["mean"] for r in rows if r["new_stats"]["mean"] is not None]
        complete_means = [r["new_stats"]["mean"] for r in rows if r["new_stats"]["n"] == r["scheduled"]]
        outcome = {k: sum(r[k] for r in rows) for k in ("within", "overruns", "oom", "invalid", "missing", "classifiable", "scheduled")}
        gaps = [r["min_headroom_bytes"] for r in rows if r["min_headroom_bytes"] is not None]
        spreads = [r["peak_range_bytes"] for r in rows if r["peak_range_bytes"] is not None]
        shifts = [r["screening_to_new_worst_bytes"] for r in rows if r["screening_to_new_worst_bytes"] is not None]
        budgets[str(cap)] = {**outcome, "draws": len(group), "distinct_artifacts": len({
            plan["cases"][k]["pack"]["sha256"] for k in group}), "completed_with_peak": outcome["within"]+outcome["overruns"],
            "fully_compliant_draws": sum(r["all_new_within"] for r in rows), "mean_peak_by_complete_draw": summary(complete_means),
            "median_complete_draw_mean_bytes": median(complete_means) if complete_means else None,
            "mean_peak_by_available_draw": summary(draw_means), "worst_peak_bytes": cap-min(gaps) if gaps else None,
            "min_headroom_bytes": min(gaps) if gaps else None, "max_within_case_peak_range_bytes": max(spreads) if spreads else None,
            "largest_screen_to_new_increase_bytes": max(shifts) if shifts else None,
            "screening_peaks_bytes": {k: row["screening_bytes"] for k, row in group.items()},
            "screen_to_new_increase_by_case_bytes": {k: r["screening_to_new_worst_bytes"] for k, r in group.items()}}
    return budgets


def build(plan):
    session = read(SESSION) if SESSION.exists() else {"attempts": [], "artifacts": {}}
    if session.get("protocol_sha256", sha256(PLAN)) != sha256(PLAN):
        raise ValueError("Execution journal is not bound to the current frozen protocol")
    indexed = observations(plan, session)
    cases = {key: per_case(case, indexed.get(key, {}), plan["visits_per_case"]) for key, case in plan["cases"].items()}
    attempts = [a for case in cases.values() for visit in case["new"].values() for a in visit["attempts"]]
    budgets = by_budget(plan, cases)
    total = {k: sum(row[k] for row in budgets.values()) for k in ("within", "overruns", "oom", "invalid", "missing", "classifiable", "scheduled")}
    total.update(attempts=len(attempts), invalid_attempts=sum(r["invalid"] is not None for r in attempts),
                 ac_interruptions=[loss for a in session["attempts"] for loss in a.get("guard", {}).get("ac_losses", [])],
                 sleep_invalid_attempts=sum(a["invalid"] is not None and "sleep/resume" in a["invalid"]["reason"] for a in attempts),
                 acquisition_seconds=sum(a["seconds"] or 0 for a in attempts),
                 materialization_seconds=sum(a["seconds"] for a in session["artifacts"].values()),
                 session_seconds=sum(a.get("seconds", 0) for a in session["attempts"]))
    return {"plan_sha256": sha256(PLAN), "status": "complete" if not total["missing"] else "in progress",
            "cases": cases, "budgets": budgets, "total": total, "session": session,
            "assessment": [list(row) for row in assessment(total)]}


def assessment(total):
    same_artifact = "Historical accepted deployments are verified."
    if not total["missing"]:
        same_artifact += f" {total['within']}/{total['scheduled']} scheduled robustness visits completed within cap."
    lead = "Fully satisfied"
    partial = "Partially satisfied"
    no = "Unsatisfied"
    p4 = partial if any(total[k] for k in ("overruns", "oom", "invalid", "missing")) else lead
    return [
        ("P1 Derivative-free allocation", "cpu-de-optimizer.md and cpu-de-prospective.md", lead,
         "Inference computes the TRAIN score before DE", "The method searches discrete weights using scores and no gradients."),
        ("P2 Multi-bit flexibility", "p1-p5-blocks.md and the accepted GGUF tensor inventory", lead,
         "Observed formats vary by artifact", "Each eligible block supports four legal formats."),
        ("P3 Quantified search cost", "cpu-de-prospective.md and CPU run journals", lead,
         "Measured on Ryzen 7 8840HS", "Report DE, profiling, packing and deployment costs separately."),
        ("P4 Hard memory-budget feasibility", "Competitive acceptance receipts and this repeat-deployment study", p4,
         "Post-exit artifact gate on a frozen workload. Live OS enforcement and future guarantees are outside the evidence.", same_artifact),
        ("P5 Custom allocation algorithm", "discrete_de.py and cpu-de-optimizer.md", lead,
         "MILP runs are independent diagnostics", "The allocator uses a custom discrete DE search and bounded verification."),
        ("FP16", "cpu-gptq-completion-v1.md", lead, "Exceeds tested caps", "Include as a common-protocol over-cap reference."),
        ("Uniform INT8", "cpu-gptq-completion-v1.md", lead, "Q8_0 native GGUF", "Include Q8_0 with its observed cap outcomes."),
        ("Uniform INT4", "cpu-gptq-completion-v1.md", lead, "Q4_K native GGUF", "Include Q4_K with its observed cap outcomes."),
        ("Activation-sensitivity mixed precision", "cpu-de-prospective.md and cpu-de-budget-v1.md", lead,
         "Original match and adjusted controls have separate scopes", "Use the designated activation arm for each contrast."),
        ("Optimized CPU GPTQ", "cpu-gptq-completion-v1.md", lead,
         "Vendor revision/calibration provenance and timing boundary differ; GPTQ exceeded all caps", "Report all three technical visits and the compatible Option A scores."),
        ("Common measured memory budgets", "cpu-de-budget-v1.md and this study", lead,
         "Post-exit resident classification", "Apply the identical observed-peak caps within each named comparison."),
        ("Comparable measured memory footprints", "cpu-de-budget-v1.md and cpu-de-q5-surrogate-audit-v1.md", partial,
         "Activation matches and two historical Q5_K matches; GPTQ cannot enter an equal-footprint contrast", "Claim comparable footprints only for verified pairs."),
        ("WikiText-2 and C4 perplexity", "cpu-gptq-completion-v1.md", lead,
         "Frozen Option A windows", "All seven methods are scored on 32 windows per corpus."),
        ("PIQA, HellaSwag and ARC-Easy accuracy", "cpu-gptq-completion-v1.md", lead,
         "Frozen subset, 256 items per task", "Report benchmark accuracy on the named subsets."),
        ("Actual measured peak resident memory", "cpu-de-budget-v1.md and new raw visit receipts", lead,
         "Windows process lifetime peak includes loading", "Report working set separately from process commit and encoded file bytes."),
        ("CPU inference throughput", "cpu-gptq-completion-v1.md and new raw visit receipts", lead,
         "Native HTTP and GPTQ in-process boundaries differ", "Report TTFT, TPOT and decode throughput with their workload and backend."),
        ("Calibration-seed uncertainty", "cpu-de-prospective.md", lead,
         "Seven recurring calibration draws; fixed methods have technical variation only", "Describe uncertainty by draw and label technical repetitions."),
        ("Wilcoxon signed-rank tests", "cpu-de-prospective.md and cpu-de-budget-v1.md", lead,
         "Applies to the prior eligible paired contrasts", "Use the original signed-rank decisions with their stated correction families."),
        ("Win/Tie/Loss tables", "cpu-de-prospective.md and cpu-de-budget-v1.md", lead,
         "Metric preferred direction is prespecified", "Retain the recorded draw-level contrast counts."),
        ("Penalty-only versus hard-verification ablation", "cpu-de-prospective.md and cpu-de-budget-v1.md", lead,
         "Robustness repeats the returned hard-arm artifacts", "Report the unchanged competitive ablation at all three budgets."),
        ("OOM rates", "cpu-de-budget-v1.md and new raw visit receipts", lead,
         "Observed process outcomes only", "Keep confirmed OOM, measured cap overruns, and invalid attempts separate."),
        ("Statistically significant memory improvements", "Original registered 1,600 MB paired headroom endpoint", lead,
         "Conditioned on the prespecified hard-versus-penalty comparison", "The registered paired mean gain was 24.591 MB, exact p=0.015625."),
        ("Statistically significant matched-footprint predictive or throughput superiority", "Closed prospective, activation and Q5_K comparisons", no,
         "Available evidence leaves superiority unsupported", "Report descriptive quality and speed trade-offs."),
        ("Section 3 editable SVG diagram", "paper/phasecert-allocation.svg", lead,
         "Describes the existing pipeline", "Use the editable block-search and verification diagram."),
        ("Formal time and space complexity", "paper/draft.md §3.3", lead,
         "Profiling, DE, MILP diagnostic and runtime have separate scopes", "Keep the stated time and space bounds with their variables."),
    ]


def mb(value):
    return "n/r" if value is None else f"{value/MB:,.3f}"


def mean_sd(stat):
    return mb(stat["mean"]) + (f" ± {mb(stat['sd'])}" if stat["sd"] is not None else "")


def percentage(numerator, denominator):
    return f"{numerator}/{denominator} ({100*numerator/denominator:.1f}%)" if denominator else "n/r"


def format_peak(visit):
    if not visit:
        return "pending"
    if visit["status"] not in pilot.DONE:
        return visit["status"]
    return mb(visit["peak_working_set_bytes"]) + (" over" if visit["status"] == "completed over cap" else "")


def render(plan, result):
    rows, budgets, total = (result[key] for key in ("cases", "budgets", "total"))
    resource = plan["resources"]
    estimate = sum(resource[k] for k in ("benchmark_seconds", "reconstruction_seconds", "recovery_seconds"))
    lines = ["# Experiment 3 memory-certificate robustness", "",
             "The frozen study schedules three independent fresh-process visits for each of 21 previously accepted "
             "budget-and-draw cases. These are the competitive hard-verification artifacts. The schedule balances "
             "the three budget positions within each repeat, with a fixed shuffle over the seven recurring draws. "
             "The two 1,500 MB cases sharing a hash keep distinct new visits and remain a shared artifact. ",
             "", f"The plan identifies {resource['distinct_artifacts']} unique GGUF hashes and calls for "
             f"{resource['target_materializations']} exact reconstructions. The conservative estimate was "
             f"{estimate/60:.1f} minutes including recovery, with {resource['temporary_bytes']/1e9:.2f} GB temporary "
             f"disk plus a {plan['disk_reserve_bytes']/1e9:g} GB reserve. At planning the machine had "
             f"{resource['launch_snapshot']['available_ram_bytes']/1e9:.2f} GB physical RAM available.", "",
             "The pinned Ryzen 7 8840HS, llama.cpp binary, eight CPU threads, no mmap, F16 KV cache, batch settings, "
             "frozen 128- and 1,024-token inputs, and 64-token greedy output match the original native protocol. "
             "Each visit starts a new server, runs the original warm-ups and repeats, and clears each request slot. "
             "Peak resident memory is the Windows process-lifetime working-set peak including model loading. "
             "Process commit, launch RAM and request timings are in the visit receipts. All memory units below are decimal MB.",
             "", "## A. Per-artifact robustness", ""]
    lines += table(("Budget", "Draw", "Map ID", "Accepted screen", "Historical independent peaks", "New 1", "New 2", "New 3",
                    "Worst new peak", "Min new headroom", "Overruns", "Status"),
                   [(plan["cases"][k]["cap"]//MB, plan["cases"][k]["seed"],
                     f"`{plan['cases'][k]['pack']['map_sha256'][:12]}`", mb(r["screening_bytes"]),
                     " / ".join(map(mb, r["historical_independent_peaks_bytes"])),
                     *(format_peak(r["new"].get(str(i))) for i in range(1, 4)),
                     mb(r["new_stats"]["range"][1] if r["new_stats"]["range"] else None), mb(r["min_headroom_bytes"]),
                     r["overruns"], r["status"]) for k, r in rows.items()])
    lines += ["", "### Per-case variation and outcomes", ""]
    lines += table(("Case", "New peak mean ± SD", "New min", "New max", "Peak range", "Min headroom", "Max headroom",
                    "New worst minus screen", "All five independent peak mean ± SD", "Within cap", "OOM", "Unresolved"),
                   [(k, mean_sd(r["new_stats"]), *(map(mb, r["new_stats"]["range"] or (None, None))),
                     mb(r["peak_range_bytes"]), mb(r["min_headroom_bytes"]), mb(r["max_headroom_bytes"]),
                     mb(r["screening_to_new_worst_bytes"]), mean_sd(r["with_historical_independent"]),
                     r["within"], r["oom"], r["invalid"]+r["missing"]) for k, r in rows.items()])
    lines += ["", "Combined descriptive means use historical independent visits and new completed visits. "
              "The original screening visit is excluded from those means.", "", "## B. Budget-level reliability", ""]
    lines += table(("Budget MB", "Draws", "Distinct artifacts", "Valid new visits", "Draw mean peak ± SD", "Median", "Range of draw means",
                    "Worst peak", "Minimum headroom", "Within budget", "Fully compliant draws", "Confirmed OOM"),
                   [(int(cap)//MB, r["draws"], r["distinct_artifacts"], r["classifiable"], mean_sd(r["mean_peak_by_complete_draw"]),
                     mb(r["median_complete_draw_mean_bytes"]),
                     " to ".join(map(mb, r["mean_peak_by_complete_draw"]["range"] or (None, None))),
                     mb(r["worst_peak_bytes"]), mb(r["min_headroom_bytes"]),
                     percentage(r["within"], r["classifiable"]), percentage(r["fully_compliant_draws"], r["draws"]),
                     percentage(r["oom"], r["classifiable"])) for cap, r in budgets.items()])
    lines += ["", "Valid process outcomes include completed visits and confirmed OOM. Means and sample SDs use draw-level "
              "means with three measured peaks. The three budgets reuse the same seven draws. The repeated measurements "
              "and shared hash are dependent, so future-failure binomial intervals and new significance tests are outside "
              "this descriptive study.", "", "## C. Screening versus deployment", ""]
    lines += table(("Budget MB", "Draw", "Accepted screening peak", "Worst new peak", "New increase",
                    "Worst independent increase including history", "Original fallback", "Outcome"),
                   [(plan["cases"][k]["cap"]//MB, plan["cases"][k]["seed"], mb(r["screening_bytes"]),
                     mb(r["new_stats"]["range"][1] if r["new_stats"]["range"] else None), mb(r["screening_to_new_worst_bytes"]),
                     mb(r["screening_to_worst_independent_bytes"]), plan["cases"][k]["fallback"], r["status"])
                    for k, r in rows.items()])
    measured = {k: v for k, v in rows.items() if v["min_headroom_bytes"] is not None}
    if measured:
        tight = min(measured, key=lambda k: measured[k]["min_headroom_bytes"])
        spread = max(measured, key=lambda k: measured[k]["peak_range_bytes"])
        shifted = max(measured, key=lambda k: measured[k]["screening_to_new_worst_bytes"])
        combined = max(measured, key=lambda k: measured[k]["screening_to_worst_independent_bytes"])
        lines += ["", f"The smallest new headroom was {mb(rows[tight]['min_headroom_bytes'])} MB on {tight}. "
                  f"The widest new within-case peak range was {mb(rows[spread]['peak_range_bytes'])} MB on {spread}. "
                  f"The largest increase from the accepted screen to a new peak was "
                  f"{mb(rows[shifted]['screening_to_new_worst_bytes'])} MB on {shifted}. Including the historical "
                  f"independent visits, the largest increase was {mb(rows[combined]['screening_to_worst_independent_bytes'])} MB on {combined}."]
    lines += ["", "## D. Scientific assessment", "",
              "Surrogate optimality is a cached TRAIN-objective conclusion. Original deployment feasibility is an "
              "artifact-specific measured admission decision. The new visits investigate its repeatability for the "
              "same workload. Predictive quality comes from the unchanged validation panels. Statistical significance "
              "applies only to its defined contrast and analysis family. The registered 1,600 MB hard-versus-penalty "
              "headroom endpoint had exact p=0.015625 in its single-test family. The three-budget supplementary "
              "headroom contrasts against penalty DE each had Holm p=0.109375 in their larger frozen families.", ""]
    lines += table(("Requirement", "Evidence", "Verdict", "Limitation", "Permissible manuscript claim"), result["assessment"])
    affected = [(key, number, visit["status"], format_peak(visit)) for key, row in rows.items() for number, visit in row["new"].items()
                if visit["status"] != "completed within cap"]
    invalid = [(key, number, a["command_receipt"], a["invalid"]["reason"]) for key, row in rows.items()
               for number, visit in row["new"].items() for a in visit["attempts"] if a["invalid"]]
    lines += ["", "## Violations, outages, and verification", "",
              f"Observed outcomes include {total['within']} completed within cap, {total['overruns']} cap overruns, "
              f"{total['oom']} confirmed OOM, {total['invalid']} terminal invalid slots, and {total['missing']} missing visits. "
              f"The raw journals preserve {total['attempts']} attempts, with {total['invalid_attempts']} invalid attempts, "
              f"{total['sleep_invalid_attempts']} sleep-invalid attempts, and {len(total['ac_interruptions'])} recorded AC interruptions.", ""]
    if affected:
        lines += [*table(("Case", "Visit", "Outcome", "Observed peak"), affected), ""]
    if invalid:
        lines += [*table(("Case", "Visit", "Raw command", "Invalid reason"), invalid), ""]
    lines += [f"Runtime was {total['session_seconds']/60:.2f} minutes across logged sessions. Deployment commands "
              f"accounted for {total['acquisition_seconds']/60:.2f} minutes and GGUF preparation and readback took "
              f"{total['materialization_seconds']/60:.2f} minutes. Session receipts retain resource admission and any "
              "AC interruptions. Returned models remain bound to their original GGUF hashes. The working-set gate is "
              "post-exit. Positive headroom describes these measurements. Future work can evaluate a safety margin "
              "against the observed spread and workloads with different cache or process behavior.", "",
              f"[Frozen protocol](../manifests/{PLAN.name}) · [Results and receipts](../manifests/{RESULTS.name}) · "
              f"[Verification](../manifests/{VERIFICATION.name}) · [Editable robustness figure]({FIGURE.name})", ""]
    return "\n".join(line.rstrip() for line in lines)


def figure(plan, result):
    parts = canvas("Peak resident-memory headroom across repeated deployments",
                   "Decimal MB below cap. Each dot is a completed fresh-process visit. Dashed lines show the memory limit.",
                   width=1020, height=865)
    for i, cap in enumerate(CAPS):
        group = [(plan["cases"][k]["seed"], r) for k, r in result["cases"].items() if plan["cases"][k]["cap"] == cap]
        numbers = [(cap-v["peak_working_set_bytes"])/MB for _, r in group for v in r["new"].values() if v["status"] in pilot.DONE]
        axes = ticks(min([0.0]+numbers)-0.1, max([0.0]+numbers)+0.1)
        top, left, right = 108+250*i, 190, 965

        def x(value):
            return left+(value-axes[0])/(axes[-1]-axes[0])*(right-left)

        parts.append(label(36, top+4, f"{cap//MB:,} MB cap", size=16, extra='font-weight="600"'))
        for tick in axes:
            parts.extend((line(x(tick), top+18, x(tick), top+187), label(x(tick), top+204, f"{tick:g}", anchor="middle", size=11)))
        parts.append(line(x(0), top+16, x(0), top+187, stroke="#a63e46", width=2, extra='stroke-dasharray="5 4"'))
        for j, (seed, row) in enumerate(group):
            y = top+33+j*22
            parts.append(label(left-12, y+4, seed, anchor="end", size=12))
            for repeat, visit in row["new"].items():
                if visit["status"] in pilot.DONE:
                    val = (cap-visit["peak_working_set_bytes"])/MB
                    parts.append(node(x(val), y+(int(repeat)-2)*4, COLORS["hard_verified"],
                                      "within cap" if val >= 0 else "over cap", f"{seed} R{repeat}: {val:.6f} MB headroom"))
    return "\n".join(parts+["</g>", "</svg>", ""])


def publish(plan, *, verify=False):
    result = build(plan)
    report, svg = render(plan, result), figure(plan, result)
    ElementTree.fromstring(svg)
    if verify:
        if read(RESULTS) != result or EVIDENCE.read_text(encoding="utf-8") != report or FIGURE.read_text(encoding="utf-8") != svg:
            raise ValueError("The robustness report does not replay from its raw visit receipts")
        write_json(VERIFICATION, {"verified_at": now(), "plan_sha256": sha256(PLAN), "results_sha256": sha256(RESULTS),
                                  "evidence_sha256": sha256(EVIDENCE), "figure_sha256": sha256(FIGURE), "status": result["status"],
                                  "commands_verified": result["total"]["attempts"], "sources_verified": len(plan["sources"]),
                                  "resolved_visits": result["total"]["scheduled"]-result["total"]["missing"]})
    else:
        write_json(RESULTS, result)
        atomic_text(EVIDENCE, report)
        atomic_text(FIGURE, svg)
    print(f"Verified {result['total']['classifiable']} valid outcomes in {len(result['cases'])} frozen cases.")
