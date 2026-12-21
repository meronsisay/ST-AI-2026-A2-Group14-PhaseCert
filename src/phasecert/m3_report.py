"""Export auditable M3 comparison and paper evidence from saved records."""

import csv
import io
from pathlib import Path

from .config import ROOT
from .m2_summary import atomic_text, table
from .m3_search import METRICS, WORKLOADS, value

EVIDENCE = ROOT / "runs/evidence"
PAPER = ROOT / "paper/draft.md"


def number(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def candidates(data):
    for arm, rows in data.get("arms", {}).items():
        for row in rows:
            candidate = row["candidate"]
            driver = row["failed_metric"] or {}
            output = {"arm": arm, "ordinal": row["ordinal"], "role": row["role"], "map_id": candidate["map_id"],
                      "downgrade": candidate["downgrade"], "upgrade": candidate["upgrade"],
                      "failed_workload": driver.get("workload"), "failed_metric": driver.get("metric"),
                      "ordering_signal": row["ordering_signal"], "packed_bytes": row["actual_packed_bytes"],
                      "peak_commit_bytes": row["peak_commit_bytes"], "predicted_train_kl": candidate["predicted_train_kl"],
                      "measured_train_kl": row.get("measured_train_kl"), "evaluator_kl_error": row.get("evaluator_kl_error"),
                      "pass": row.get("pass"), "reasons": "; ".join(row.get("pass_reasons", ["TRAIN KL pending"])),
                      "measurement_reused": row["measurement_reused"], "timing_visit": row["timing"]["visit_label"],
                      "before_reference": row["timing"]["before_reference"], "after_reference": row["timing"]["after_reference"],
                      "drift_flags": len(row["drift_flags"]), "repeatability_flags": len(row["repeatability_flags"]),
                      "candidate_timing_seconds": row.get("logical_candidate_timing_seconds"),
                      "packing_seconds": row.get("logical_packing_seconds"), "train_kl_seconds": row.get("logical_kl_seconds"),
                      "confirmation_elapsed_seconds": row.get("confirmation_elapsed_seconds")}
            for work in WORKLOADS:
                output.update({f"{work}_predicted_prefill_delta_ms_proxy": candidate["predicted_prefill_delta_ms"][work],
                               f"{work}_decode_delta_ms_per_token_diagnostic": candidate["diagnostic_decode_delta_ms_per_token"][work]})
                for metric in METRICS:
                    output[f"{work}_{metric}"] = row["observations"][work][metric]
                    output[f"{work}_{metric}_minus_nearby_reference"] = row["reference_relative_effects"][work][metric]
            yield output


def summary_lines(data):
    scenario = data.get("scenario")
    if not scenario:
        return ["The initial allocation is pending."]
    lines = [scenario["description"]+"."]
    driver = scenario["driver"]
    if driver:
        pp = ", ".join(f"{100*v:+.2f}%" for v in driver["proportional_violations"])
        lines.append(f"The frozen start failed **{driver['workload']} {driver['metric']}** most severely among repeatably failed metrics. The two proportional violations were {pp}.")
    result = data.get("comparison")
    if result is not None:
        change = "changed" if result["order_changed"] else "matched"
        group = "different" if result["set_changed"] else "the same"
        alternative = "changes" if result.get("first_choice_changes_under_alternate_phase") else "matches"
        lines.append(f"The guided order **{change}** relative to quality order, and the tried map sets were **{group}**. "
                     f"The arms shared {result['overlap']} maps. The counterfactual first selection for the alternate phase {alternative} the observed first guided selection. The alternate phase was evaluated in code using the frozen pool.")
        budget = data['effective_candidate_budget']
        lines.append(f"Each arm had {budget} logical candidate evaluations. The search used {result['unique_candidate_timings']} physically distinct candidate timing visits and {result['shared_reference_visits']} common start-reference visits. The common references applied equally to both arms. The paired comparison including packing, timing and TRAIN KL took {result['elapsed_seconds']:.2f} elapsed seconds.")
    return lines


def report(data, rows):
    lines = ["# PhaseCert M3 development repair", "", f"Status **{data['status']}**. P6 is **pending**.", ""]
    if data.get("blocker"):
        lines += [f"Blocker · {data['blocker']}", ""]
    if data.get("m2_hashes"):
        lines += ["The checkpoint, TRAIN reference, runtime binaries and hardware match M2. Both M2 cost CSVs were regenerated from the archived manifest for verification. Their hashes and the prior evidence hashes are recorded in the M3 manifest. TEST quality and held-out timing prompts were untouched.", ""]
    lines += ["## Request protocol", "",
              "The pinned b12900 server bound to IPv4 loopback. Each visit used a fresh CPU-only process, eight generation and batch threads, one slot, context 1,280, and `--load-mode none`. The native `/completion` endpoint streamed one raw token ID per data event. A visit verifies server identity, the model and context, the CPU/no-mmap startup logs, and the terminal prompt and generation counts. Prompt cache RAM and reuse were disabled and slot 0 was erased before each request. One complete short and one complete long request warmed up each process. Each of four synthetic prompts then ran twice, in a fixed order. All requests generated 64 tokens at temperature zero with EOS ignored and speculation disabled.", "",
              "TTFT is the client time from the start of the HTTP POST on a connected socket to the first token event. TPOT is first-to-last token arrival time divided by 63 observed token intervals. Workload statistics are means across four requests in milliseconds and milliseconds per token. The one-sided bounds on the means are descriptive. M2 prefill and decode remain microbenchmark proxies. Peak process commit is the Windows lifetime peak through the final response, including loading. The runner verified the counter live and after exit on the request process.", "",
              *table(("Prompt ID", "Workload", "Tokens"), ((name, row["workload"], row["tokens"]) for name, row in data["request_protocol"]["workloads"].items())), "",
              "Valid slow observations are retained. The same-prompt spread limit is 20% of the mean of the two repetitions. A flagged candidate cannot pass. A reference change above 10% is reported and flagged probes are excluded from direct ordering. A failed instrument, power, or sleep check can be retried once, with raw invalid attempts retained. The manifest keeps the measurement-protocol revisions made before the first verified visit.", "",
              "## Uniform control and starting allocation", ""]
    keys = [key for key in ("uniform-1", "uniform-2", *data.get("starting_allocation", {}).get("visit_labels", [])) if key in data.get("request_visits", {})]
    lines += table(("Visit", "Packed bytes", "Peak commit bytes", "Short TTFT", "Short TPOT", "Long TTFT", "Long TPOT"),
                   ((key, result["file_bytes"], result["peak_commit_bytes"], *(number(value(result, work, metric))
                     for work in WORKLOADS for metric in METRICS)) for key in keys
                    for result in [data["request_visits"][key]["measurement"]]), "Verified request visits are pending.")
    frozen = data.get("frozen_targets")
    if frozen:
        lines += ["", f"The frozen packed budget was **{frozen['packed_file_bytes_cap']:,} bytes**, the measured peak commit cap was **{frozen['peak_commit_bytes']:,} bytes**, and the measured TRAIN KL limit was **{frozen['train_kl']:.6f}**. The latency limits equal the larger of the two uniform Q5_K means for each workload and metric. The uniform visit's maximum live peak commit established the cap with 64 MiB headroom. The KL tolerance was the measured uniform TRAIN KL plus 0.003.", "",
                  *table(("Workload", "TTFT limit (ms)", "TPOT limit (ms/token)"),
                         ((work, *(number(frozen['latency'][work][metric]) for metric in METRICS)) for work in WORKLOADS))]
        uniform = data.get("uniform_pack")
        if uniform and data.get("measured_quality", {}).get(uniform["map_sha256"]):
            record = data["measured_quality"][uniform["map_sha256"]]
            lines.append(f"\nUniform Q5_K measured TRAIN KL was **{record['metrics']['mean_kl']['mean']:.6f}**.")
    start = data.get("starting_allocation")
    if start:
        assignment = start["pack"]["unit_map"]
        formats = data["config"]["formats"]
        count = ", ".join(f"{fmt} {list(assignment.values()).count(fmt)}" for fmt in formats)
        lines += ["", f"The deterministic starting allocator minimized the M2 isolated TRAIN KL proxy across 28 matrix-type × depth-group units, subject to the encoded packed-byte budget. The start map is `{start['map_id']}` ({count}). Measured TRAIN KL was **{start['measured_train_kl']:.6f}** versus proxy **{start['predicted_train_kl']:.6f}**. Fixed tensor payload and non-tensor GGUF overhead were each counted once. Both repair arms use this verified map."]
    lines += ["", "## Same-budget repair", "", *summary_lines(data), "",
              "A legal move downgrades one unit and upgrades another by one format step. Both arms use the same quality-screened pool of at most 48 pairs, the same actual packed cap and ±4 MiB matched-size tolerance, and the same acceptance rule. Each candidate is measured end to end against both request latency limits, peak commit, repeatability, and TRAIN KL. The quality arm orders by the isolated TRAIN proxy. Prefill guidance orders by the M2 prefill delta for the failed workload. If decode fails, the guided arm can spend three of its six slots on direct probes of distinct matrix-pair types. It then orders related candidates by the measured decode effects of repeatable, unflagged nearby probes. Additive decode predictions are diagnostic. Identical maps reuse raw measurements with a full logical charge in each arm.", ""]
    result = data.get("comparison")
    if result is not None:
        lines += table(("Arm", "Logical evals", "Probes", "Result", "First passing ordinal", "Elapsed to confirmation (s)", "Best measured TRAIN KL"),
                       ((arm, len(data["arms"][arm]), sum(row["role"] == "probe" for row in data["arms"][arm]), result[arm]["result"],
                         result[arm]["first"]["ordinal"] if result[arm]["first"] else "—",
                         number(result[arm]["first"]["confirmation_elapsed_seconds"], 2) if result[arm]["first"] else "—",
                         number(result[arm]["best"]["measured_train_kl"], 6) if result[arm]["best"] else "—") for arm in ("quality", "guided")))
        reference_cost = sum(data["commands"][record["command_id"]]["wall_seconds"]
                             for label, record in data["request_visits"].items() if label.endswith(("-before", "-after")))
        lines += ["", f"Shared reference processes took {reference_cost:.2f} seconds in total and are counted in elapsed cost.", "",
                  *table(("Arm", "Logically charged packing (s)", "Logically charged candidate timing (s)", "Logically charged KL (s)"),
                         ((arm, *(number(sum(row.get(key, 0) for row in data["arms"][arm]), 2) for key in
                           ("logical_packing_seconds", "logical_candidate_timing_seconds", "logical_kl_seconds")))
                          for arm in ("quality", "guided")))]
    lines += ["", *table(("Arm", "Order", "Role", "Map ID prefix", "Short TTFT", "Short TPOT", "Long TTFT", "Long TPOT", "TRAIN KL", "Outcome"),
                   ((x["arm"], x["ordinal"], x["role"], x["map_id"][:12], *(number(x[f"{work}_{metric}"]) for work in WORKLOADS for metric in METRICS),
                     number(x["measured_train_kl"], 6), "pass" if x["pass"] else x["reasons"]) for x in rows), "Candidate outcomes are pending."), "",
              "[Candidate CSV](m3-comparison.csv) records both logical orderings, proxy and direct effects, raw mean measurements, memory, packed bytes, TRAIN KL and charged cost. Full maps and raw command receipts are in the [manifest](../manifests/m3.json) and `runs/raw/m3/`.", "",
              "## Run costs and verification", "",
              *table(("Window", "Wall time (s)", "Sleep/resume events"),
                     ((name, number(sum(w.get("wall_seconds", 0) for w in step["windows"]), 2),
                       sum(len(w.get("sleep_events", [])) for w in step["windows"])) for name, step in data.get("steps", {}).items()), "Recorded stage windows are pending."), ""]
    if data.get("commands"):
        by_category = {}
        for command in data["commands"]:
            tool = Path(command["argv"][0]).name
            if tool == "llama-server.exe" or "--help" not in command["argv"]:
                by_category.setdefault(tool, []).append(command)
        lines += [*table(("Physical work", "Command attempts", "Command wall time (s)"),
                         ((tool, len(commands), number(sum(c.get("wall_seconds", 0) for c in commands), 2))
                          for tool, commands in by_category.items())), ""]
    if data.get("post_run_validation"):
        check = data["post_run_validation"]
        lines += [f"Verification matched {check['request_receipts']} request visits and {check['train_kl_receipts']} TRAIN KL receipts to raw logs. {check['tests_passed']} tests passed. Evidence regenerated byte-identically. Whitespace and Git checks passed.", ""]
    lines += [
              "The comparison covers one model, one laptop and these fixed synthetic development prompts. The small M2 TRAIN additivity sample provides no general KL error bound. A development pass does not establish held-out P6. M4 can freeze the chosen maps and protocol before the separate held-out quality and timing evaluation.", ""]
    return "\n".join(lines)


def update_paper(data):
    if "starting_allocation" not in data:
        return
    begin, end = "<!-- PhaseCert M3 start -->", "<!-- PhaseCert M3 end -->"
    text = PAPER.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    if begin in text:
        before, rest = text.split(begin, 1)
        text = before + rest.split(end+newline*2, 1)[1]
    s = data["starting_allocation"]
    result = data.get("comparison")
    outcome = " ".join(summary_lines(data))
    if result:
        outcome += f" Quality order {result['quality']['result']}. Phase-guided order {result['guided']['result']}."
    section = f"""{begin}
#### M3 development repair

The starting allocation uses 28 matrix-type × depth-group units. A quality-only integer program minimizes isolated TRAIN KL costs under the uniform Q5_K file-byte budget, counting fixed tensors and GGUF overhead once. The verified start `{s['map_id']}` occupied {s['pack']['total_file_bytes']:,} file bytes and committed up to {s['peak_commit_bytes']:,} bytes in the server. Its measured TRAIN KL was {s['measured_train_kl']:.6f}.

The device ran fresh no-mmap server processes on AC with eight CPU threads and one slot. For each synthetic 128- or 1,024-token prompt, the client measured the POST-to-first-token interval and the first-to-last interval divided by 63. The 64 token IDs came from individual streaming events. The timing thresholds were frozen from repeated uniform observations before repair. Two same-prompt observations support the repeatability check, and fresh starting-map references bracket each candidate pair to reveal drift.

Both arms use the same matched-size pairs and candidate-evaluation budget. Quality order uses the isolated TRAIN KL proxy. Phase guidance uses the M2 prefill delta for a first-token failure or charged direct probes for an output-token failure. Both arms require the measured commit cap, both workload latency limits, repeatability and measured TRAIN KL. {outcome}

The comparison evaluates development prompts on one machine. M2's isolated quality estimates and three TRAIN mixtures give no general error bound, and weak M2 decode ranking motivates direct measurements. The earlier evidence and the separate held-out P6 evaluation retain their original scope. See the [M3 evidence](../runs/evidence/m3.md) for the candidate decisions and raw measurement provenance.
{end}

"""
    target = "## 5. Conclusion"
    if target not in text:
        raise ValueError("M3 paper insertion requires the Section 5 heading")
    atomic_text(PAPER, text.replace(target, section.replace("\n", newline)+target, 1))


def export(data):
    rows = list(candidates(data))
    out = EVIDENCE / "m3-comparison.csv"
    csv_data = io.StringIO(newline="")
    writer = csv.DictWriter(csv_data, fieldnames=list(rows[0]) if rows else ["arm", "ordinal", "map_id", "pass", "reasons"],
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(out, csv_data.getvalue())
    path = EVIDENCE / "m3.md"
    atomic_text(path, report(data, rows))
    update_paper(data)
    return out, path
