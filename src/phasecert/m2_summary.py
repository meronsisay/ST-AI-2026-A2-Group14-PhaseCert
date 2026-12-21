"""Regenerate M2 tables and the M2 portion of the paper from saved records."""

import csv
import io
import statistics
from pathlib import Path
from time import sleep
from uuid import uuid4

from .config import ROOT
from .m2_analysis import (base_drift, quality_additivity, quality_table, timing_additivity,
                          timing_metrics, timing_table)
from .m2_protocol import M1_MANIFEST, PHASES, PROMPTS, RAW, read

EVIDENCE = ROOT / "runs/evidence"
PAPER = ROOT / "paper/draft.md"


def atomic_text(path, text):
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        for index in range(10):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if index == 9:
                    raise
                sleep(0.025*(index+1))
    finally:
        temporary.unlink(missing_ok=True)


def table(columns, rows, fallback=None):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in rows)
    if len(lines) == 2 and fallback:
        return [fallback]
    return lines


def write_csv(path, rows, headers):
    content = io.StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=list(rows[0]) if rows else headers, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, content.getvalue())


def visit_phases(data, stage):
    for visit, bundle in data.get("visits", {}).items():
        if bundle["stage"] != stage:
            continue
        for workload, phases in bundle["phases"].items():
            for phase, record in phases.items():
                yield visit, int(workload), phase, record["measurement"]


def m1_comparison(data):
    old = read(M1_MANIFEST)
    old_runs = {run["label"]: run for run in old["foundation"]["benchmarks"]}
    commands = [c for c in old["commands"] if "-r" in c["argv"] and Path(c["argv"][0]).name == "llama-bench.exe"]
    original = {}
    for run in old["foundation"]["benchmarks"]:
        for prompt in map(str, PROMPTS):
            for phase in PHASES:
                command = commands.pop(0)
                row, = read(ROOT / command["stdout"])
                original[run["label"], run["attempt"], prompt, phase] = row
    for visit, prompt, phase, observed in visit_phases(data, 0):
        packed = next((name for name, pack in data["packs_m2"].items()
                       if pack["origin"] == "M1" and pack["sha256"] == data["visits"][visit]["packed_sha256"]), None)
        old_run = old_runs.get(packed)
        if old_run is None:
            yield (visit, prompt, phase, "—", f"{observed['mean']:.3f}", "No matching M1 timing row")
            continue
        metric = "ttft" if phase == PHASES[0] else "tpot"
        old_row = original[packed, old_run["attempt"], str(prompt), phase]
        different = ", ".join(f"{key} {old_row.get(key)} → {value}" for key, value in observed["settings"].items()
                              if old_row.get(key) != value)
        mean = old_run["workloads"][str(prompt)][metric]["mean_ms"]
        yield (visit, prompt, phase, f"{mean:.3f}", f"{observed['mean']:.3f}", different or "Reported settings match")


def recommendations(timing, sensitivity, quality_mix, stage3=False):
    if timing and all(row["maps"] == 10 for row in timing) and len(timing) == 4:
        verdict = ", ".join(f"{row['workload']} {row['phase']} {row['assessment']}" for row in timing)
        timing_text = f"The timing table can guide M3 according to the observed workload and phase rankings ({verdict}). Candidate feasibility needs direct measurement."
    else:
        timing_text = "Timing guidance for M3 is pending the ten-map validation in each workload and phase."
    if stage3 and len(quality_mix) == 3:
        typical = statistics.median(abs(row["delta_kl"]) for row in sensitivity if row["format"] != "q8_0")
        residual = statistics.mean(abs(row["residual_measured_minus_predicted"]) for row in quality_mix)
        use = ("The isolated quality costs support exploratory screening in M3."
               if residual <= typical else "Use the isolated costs to identify sensitive units in M3 and refine the additive model before ranking mixtures.")
        quality_text = f"{use} Mean absolute mixed-map residual was {residual:.6f} against a median absolute isolated delta of {typical:.6f}. The quality validation covers three TRAIN maps."
    else:
        quality_text = "Quality guidance for M3 is pending the isolated profiles and three mixed-map checks."
    return timing_text, quality_text


def evidence(data, timing, additive, quality, quality_mix):
    metrics = list(timing_metrics(additive))
    guide = recommendations(metrics, quality, quality_mix,
                            data.get("steps", {}).get("stage3_quality_costs", {}).get("state") == "complete")
    inputs = data.get("inputs", {})
    lines = ["# PhaseCert M2", "", f"Status **{data['status']}**. P6 is **pending**.", ""]
    if data.get("blocker"):
        lines += [f"Blocker · {data['blocker']}", ""]
    if inputs:
        lines += ["The recorded Windows platform, CPU, core counts and RAM match M1 on this checkout. The pinned ZIP, installed executables and DLLs, FP16 GGUF, WikiText TRAIN and TRAIN reference were verified. All compiler identity and input hashes are in the manifest. TEST was untouched.", ""]
    if data.get("operator_confirmed_other_apps_closed"):
        lines += ["The operator confirmed other apps were closed before the measurements.", ""]
    lines += ["## Measurement protocol", "",
              "llama.cpp b12900 uses `--load-mode none` for no-mmap operation. The legacy `-mmp 0` option is absent from the pinned help. Separate prefill and decode processes use eight CPU threads, zero GPU layers, and 128 or 1,024 prompt tokens. Decode runs 64 tokens at the matching context depth. `--no-warmup --progress -r 12` disables the built-in warm-up. The trace verifies twelve repetitions and the first two complete repetitions serve as warm-ups. Decode context setup is outside its timer. The ten retained samples give the run SD, CV, and a one-sided Student t upper confidence bound on the mean. Request-level TTFT and TPOT are reserved for final evaluation.", "",
              "GetProcessMemoryInfo reads PeakWorkingSetSize and PeakPagefileUsage after exit while the fresh process handle remains valid. Both are lifetime peaks and include model loading. Peak commit minus file bytes is a diagnostic and can include model repacking, context allocations, and runtime overhead. A dedicated live Windows thread requests system and display wakefulness. The manifest records whether its prior execution state was restored at cleanup. Sleep and AC transitions are checked for the recorded run windows.", "",
              "An interrupted, malformed, incorrectly configured, or instrumentally invalid phase can be repeated once from a fresh process. A Windows sleep/resume event during the phase invalidates that attempt. Every attempt retains its logs and its receipt. A valid slow sample is retained. Durable raw receipts allow summary recovery without replaying completed measurements.", "",
              "## Stage 0 measurement gate", ""]
    phases = list(visit_phases(data, 0))
    memory = data.get("gates_m2", {}).get("memory")
    if memory:
        state = "pass" if memory["final"]["passes"] else "unresolved"
        lines.append(f"The memory gate is **{state}**. Each same-workload phase requires increasing peak commit as uniform-file bytes increase and nonnegative commit minus file bytes.")
        if memory["initial"]["issues"]:
            lines += ["", *[f"- Initial check · {issue}" for issue in memory["initial"]["issues"]]]
        if memory["final"]["issues"] and memory["final"] != memory["initial"]:
            lines += ["", *[f"- Recheck · {issue}" for issue in memory["final"]["issues"]]]
        lines += ["", *table(("Workload and phase", "Min commit less file (MiB)", "Max (MiB)", "Spread (MiB)"),
                             ((name, *(f"{values[key]/2**20:.2f}" for key in ("min_bytes", "max_bytes", "spread_bytes")))
                              for name, values in memory["final"]["diagnostics"].items())), ""]
    lines += table(("Visit", "Workload", "Phase", "Mean", "Run SD", "CV %", "Upper 95% on mean", "File bytes", "Peak working set (MiB)", "Peak commit (MiB)", "Commit less file (MiB)"),
                   ((visit, workload, phase, f"{result['mean']:.3f}", f"{result['run_sd']:.3f}", f"{100*result['run_cv']:.2f}",
                     f"{result['mean_upper95']:.3f}", result["file_bytes"], *(f"{result[key]/2**20:.2f}" for key in
                        ("peak_working_set_bytes", "peak_commit_bytes", "peak_commit_minus_file_bytes")))
                    for visit, workload, phase, result in phases), "Measurement results are pending.")
    anomaly = data.get("gates_m2", {}).get("anomaly")
    if anomaly:
        diffs = ", ".join(f"{value:+.3f}" for value in anomaly["seed1_minus_seed0_ms_per_token"])
        verdict = "reproduced in both pairs" if anomaly["reproduces"] else "did not reproduce in both pairs"
        lines += ["", f"The M1 depth-1,024 decode ordering {verdict}. Seed 1 minus seed 0 was {diffs} ms/token across the alternating pairs.", "",
                  *table(("Visit", "Seed", "Decode mean at 1024 (ms/token)"),
                         ((row["visit"], row["seed"], f"{row['decode_1024']:.3f}") for row in anomaly["visits"])), "",
                  *table(("Unit", "Seed 0", "Seed 1"), ((row["unit"], row["seed0"], row["seed1"]) for row in anomaly["unit_differences"]))]
    if phases:
        lines += ["", "### Comparison with M1", "", "M1 reported `load_mode=auto` and did not emit the progress trace used in M2. The comparison uses the same maps and phase dimensions where available, including the passing Q4_K retry. Loading mode, instrumentation and run conditions differ, so the observed differences cannot isolate a causal effect of mmap.", "",
                  *table(("M2 visit", "Workload", "Phase", "M1 mean", "M2 mean", "Unmatched settings"), m1_comparison(data))]
    lines += ["", "## Stage 1 timing costs", "",
              f"The seed-0 order promotes all four depth groups of one matrix type together. A per-unit delta is the variant mean minus the nearest scheduled base mean, divided by four. Ties use the earlier base. Q4_K has structural zero cost. The CSV records raw run SD separately from the propagated SE of the difference under independent sample means. Current rows **{len(timing)}/224**. [Timing cost CSV](m2-timing-table.csv).", "",
              *table(("Workload", "Phase", "Start", "Middle", "End", "Middle change %", "End change %"),
                     ((x["workload"], x["phase"], *(f"{x[k]:.3f}" for k in ("start", "middle", "end", "middle_pct", "end_pct")))
                      for x in base_drift(data)), "The three base visits are pending."), "",
              "## Stage 2 timing additivity", "",
              "Predictions add the unit deltas to the Stage 1 end base. Positive residuals mean underprediction. MAPE divides by measured means. Rank summaries use Spearman rho and Kendall tau-b. The descriptive ranking rubric treats rho below 0.5 as unreliable, rho below 0.8 or MAPE above 10% as requiring refinement, and the remainder as provisional ranking only. This ten-map check provides no certified latency bound. [Timing additivity CSV](m2-additivity.csv).", "",
              *table(("Workload", "Phase", "Maps", "MAE", "MAPE %", "Worst underprediction", "Spearman rho", "Kendall tau-b", "Assessment"),
                     ((x["workload"], x["phase"], x["maps"], *(f"{x[k]:.3f}" if x[k] is not None else "—" for k in
                      ("mae", "mape_pct", "worst_underprediction", "spearman_rho", "kendall_tau_b")), x["assessment"])
                      for x in metrics), "The seed-10–19 measurements are pending."), "", guide[0], "",
              "## Stage 3 quality costs", "",
              f"The design evaluates 84 isolated changes from uniform Q8_0 on the pinned TRAIN reference. Current profiles **{len(data.get('quality_profiles', {}))}/84**. The table keeps fixed tensor and non-tensor bytes separate from allocatable unit payload bytes. The evaluator's error is reported separately for candidate and baseline. Delta uncertainty is blank because token-wise covariance is unavailable. [Quality cost CSV](m2-quality-table.csv). [Exploratory quality additivity CSV](m2-quality-additivity.csv).", ""]
    baseline = data.get("quality_baseline")
    if baseline:
        lines += [f"The baseline ({baseline['provenance']}) reports mean KL {baseline['metrics']['mean_kl']['mean']:.6f}. Fixed tensor payload is {baseline['pack']['fixed_tensor_bytes']:,} bytes. The baseline file has {baseline['pack']['gguf_non_tensor_bytes']:,} non-tensor bytes.", ""]
    by_type = {}
    for row in quality:
        if row["format"] != "q8_0":
            by_type.setdefault((row["unit"].split("@")[0], row["format"]), []).append(row["delta_kl"])
    lines += [*table(("Matrix", "Format", "Groups measured", "Mean isolated KL delta", "Largest isolated KL delta"),
                     ((matrix, fmt, len(vals), f"{statistics.mean(vals):.6f}", f"{max(vals):.6f}")
                      for (matrix, fmt), vals in sorted(by_type.items())), "Isolated sensitivity results are pending."), "",
              *table(("Seed", "Predicted TRAIN KL", "Measured TRAIN KL", "Residual"),
                     ((x["seed"], *(f"{x[k]:.6f}" for k in ("prediction", "measured_mean_kl", "residual_measured_minus_predicted")))
                      for x in quality_mix), "The three exploratory quality additivity checks are pending."), "", guide[1], "",
              "## Run windows and recovery", "",
              *table(("Stage", "State", "Recorded window time (s)", "Sleep/resume event IDs"),
                     ((name, stage["state"], f"{sum(win.get('wall_seconds', 0) for win in stage['windows']):.2f}",
                       ", ".join(str(event["event_id"]) for win in stage["windows"] for event in win.get("sleep_events", [])) or "—")
                      for name, stage in data.get("steps", {}).items())), ""]
    invalid = [read(path) for path in sorted((RAW / "records").glob("*-invalid-*.json"))]
    lines += [f"Recorded invalid attempts **{len(invalid)}**. Removed M2 temporary packs **{len(data.get('cleanup', {}))}**.", ""]
    for attempt in invalid:
        lines.append(f"- Command {attempt['command_id']} · {attempt['reason']}")
    if data.get("final_checks"):
        lines += ["", f"Final checks · unittest exit {data['final_checks'].get('tests', {}).get('exit_code')}, whitespace {data['final_checks'].get('whitespace', 'pending')}, regeneration {data['final_checks'].get('deterministic_regeneration', 'pending')}."]
    lines += ["", "[M2 manifest](../manifests/m2.json) contains command lines, input hashes, complete raw repetition receipts, and stage windows. [Windows memory counter definitions](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters).", ""]
    return "\n".join(lines)


def paper(data, timing, additive, quality, quality_mix):
    begin = "<!-- PhaseCert M2 start -->"
    end = "<!-- PhaseCert M2 end -->"
    text = PAPER.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    if begin in text:
        before, rest = text.split(begin, 1)
        text = before + rest.split(end+newline*2, 1)[1]
    if not data.get("inputs"):
        return
    notes = data.get("gates_m2", {})
    status = "passed" if notes.get("memory", {}).get("final", {}).get("passes") else "pending or unresolved"
    timing_description, quality_description = recommendations(list(timing_metrics(additive)), quality, quality_mix,
                                                              len(data.get("quality_profiles", {})) == 84)
    section = f"""{begin}
#### M2 measurement and profiling

M2 verified the M1 FP16 GGUF, WikiText TRAIN data and reference, and llama.cpp b12900 runtime. The protocol uses eight CPU threads on AC with `--load-mode none`. A fresh process runs each phase and workload. Prompts are 128 or 1,024 tokens, and decode processes generate 64 tokens at the corresponding prepared context depth. The two warm-ups are the first two of twelve trace-verified iterations with the built-in warm-up disabled. The retained ten samples estimate prefill time in milliseconds and decode time in milliseconds per token. Reported upper confidence bounds are one-sided 95% t bounds on the phase means. Peak working set and peak process commit are process-lifetime measurements and include model loading. The uniform memory gate {status if status == 'passed' else 'is '+status}.

The timing design profiles 21 matrix-type promotions over a uniform Q4_K base and uses base visits at the start, middle and end of the randomized order. Each variant promotes all four groups of its matrix type. Its phase delta relative to the nearest scheduled base is divided by four, producing a shared matrix-type estimate across depth groups. Timing additivity is checked on ten random maps, using the Stage 1 end base for prediction. M2 recorded {len(timing)} timing cost rows and {len(additive)} phase-level timing validations. {timing_description}

The quality design isolates each of the three lower formats for each unit from a uniform Q8_0 TRAIN baseline, then compares predicted and measured TRAIN KL on three mixed maps. M2 recorded {len(data.get('quality_profiles', {}))} isolated TRAIN profiles and {len(quality_mix)} mixed-map quality checks. {quality_description} See the [M2 evidence](../runs/evidence/m2.md) for the observed results and run windows.
{end}

"""
    target = "## 5. Conclusion"
    if target not in text:
        raise ValueError("Paper has no insertion point following Section 4")
    atomic_text(PAPER, text.replace(target, section.replace("\n", newline)+target, 1))


def export(data):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    timing = list(timing_table(data))
    additive = list(timing_additivity(data, timing))
    quality = list(quality_table(data))
    quality_mix = list(quality_additivity(data, quality))
    data["derived_metrics"] = {"timing_cost_rows": len(timing), "timing_base_drift": list(base_drift(data)),
                               "timing_additivity": list(timing_metrics(additive)), "quality_cost_rows": len(quality),
                               "quality_additivity": quality_mix}
    tables = [("m2-timing-table.csv", timing, ["unit", "format", "workload", "prefill_delta_ms", "decode_delta_ms_per_token"]),
              ("m2-additivity.csv", additive, ["seed", "workload", "phase", "prediction", "measured_mean", "residual_measured_minus_predicted"]),
              ("m2-quality-table.csv", quality, ["unit", "format", "unit_encoded_bytes", "delta_kl", "candidate_evaluator_kl_error"]),
              ("m2-quality-additivity.csv", quality_mix, ["seed", "prediction", "measured_mean_kl", "residual_measured_minus_predicted"])]
    for name, rows, headers in tables:
        write_csv(EVIDENCE / name, rows, headers)
    evidence_path = EVIDENCE / "m2.md"
    atomic_text(evidence_path, evidence(data, timing, additive, quality, quality_mix))
    paper(data, timing, additive, quality, quality_mix)
    return [*(EVIDENCE / name for name, _, _ in tables), evidence_path, PAPER]
