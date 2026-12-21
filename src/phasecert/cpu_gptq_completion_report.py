"""Publish the seven-method benchmark from compatible preserved receipts."""

from datetime import datetime, timedelta, timezone

from .config import ROOT
from .cpu_budget_study import RESULTS as BUDGET_RESULTS
from .cpu_de_final import summary
from .cpu_final_extension_report import METHOD_LABELS, TITLE, mean_sd, nfmt, vendor_report
from .cpu_gptq_completion import (DEPLOYMENTS, EVIDENCE, LABELS, NIGHT3_RESULTS, OOM_CODES, PLAN, RAW, RESULTS, ROOTS,
                                  SESSION, TASKS, freeze, gptq, manifest, read, relative, sha256, write_json)
from .cpu_prospective_analysis import OUT
from .m2_summary import atomic_text, table

CAPS = ("1500000000", "1600000000", "1700000000")
REQUEST = ("ttft_ms", "tpot_ms", "decode_tokens_per_second")
MEMORY = ("peak_working_set_bytes", "peak_commit_bytes")
MEASURES = (*MEMORY, *(f"{w}_{k}" for w in ("short", "long") for k in REQUEST))


def elapsed(archive, missing):
    return sum(archive["stages"]["deployment" if label in DEPLOYMENTS else label]["wall_seconds"]
               for label in missing)


def vendor_stats(vendor):
    visits = {"Archived": {"record": vendor["original"], "measurement": vendor["original"]["measurement"],
                           "compatible": True}}
    visits.update({name: {**entry, "compatible": entry["same_workload"] and entry["token_parity"]}
                   for name, entry in vendor["repeats"].items()})
    cohort = [entry for entry in visits.values() if entry["compatible"]]
    if not cohort:
        raise ValueError("Missing compatible archived reference")
    metrics = {k: summary([v["record"][k] for v in cohort]) for k in MEMORY}
    metrics.update({f"{w}_{k}": summary([v["measurement"]["workloads"][w][k] for v in cohort])
                    for w in ("short", "long") for k in REQUEST})
    feasibility = {cap: [sum(v["record"]["peak_working_set_bytes"] <= int(cap) for v in cohort), len(cohort)]
                   for cap in CAPS}
    return visits, metrics, feasibility


def worker_attempts():
    attempts = []
    for directory in ROOTS:
        for path in sorted(directory.glob("attempt-*.json")):
            record = read(path)
            code = record.get("exit_code")
            attempts.append({"label": record["label"], "status": record["status"], "receipt": relative(path),
                             "confirmed_oom": type(code) is int and (code & 0xFFFFFFFF) in OOM_CODES})
    return attempts


def build():
    supplement = freeze()
    snapshot, identity = gptq.vendor_identity()
    previous = read(NIGHT3_RESULTS)
    old = read(OUT)["analysis"]
    budgets = read(BUDGET_RESULTS)
    vendor = vendor_report(supplement, stage_roots=ROOTS)
    visits, vendor_runtime, vendor_fit = vendor_stats(vendor)
    archive = read(gptq.GPTQ_EVIDENCE)
    probe_path = RAW/"backend-probe.json"
    probe = read(probe_path) if probe_path.is_file() else None
    if probe and (probe["sha256"] != identity["weights_sha256"] or probe["exit_code"] != 0
                  or probe["backend"] != vendor["readiness"]["backend"]):
        raise ValueError("Fresh OpenVINO kernel probe differs from the archived backend")
    outstanding = [label for label in LABELS if label not in (vendor["repeats"] | vendor["expanded"])]
    rows = {}
    for method, label in METHOD_LABELS.items():
        if method == "gptq_cpu":
            fixed = budgets["historical_fixed"][method][CAPS[1]]
            rows[method] = {"label": label, "quality": {k: summary([vendor["expanded"][k]["value"]]
                            if k in vendor["expanded"] else []) for k in TASKS},
                            "quality_artifacts": int(bool(vendor["expanded"])),
                            "effective_bits": summary([fixed["effective_bits"]]),
                            "runtime": vendor_runtime, "visits": len(visits), "compatible_visits": vendor_runtime[MEMORY[0]]["n"],
                            "runtime_unit": "technical process visits", "feasibility": vendor_fit, "source": vendor["archive"]}
            continue
        selected = [r for r in previous["expanded_native"] if r["method"] == method]
        unique = {r["sha256"]: r for r in selected}
        quality = {k: summary([r["tasks"][k]["expanded"]["value"] for r in unique.values()
                              if r["tasks"][k]["expanded"]]) for k in TASKS}
        if method in ("phasecert_de", "activation"):
            arm = "hard_verified" if method == "phasecert_de" else "activation_original"
            grouped = [draw[arm] for draw in budgets["historical_matched"].values()]
            runtime = old["common_budget_descriptive"][method]["deployment"]
            bits = summary([row[CAPS[1]]["effective_bits"] for row in grouped])
            count = sum(len(r[CAPS[1]]["visits"]) for r in grouped)
            fit = {cap: [sum(r[cap]["eligible"] for r in grouped), len(grouped)] for cap in CAPS}
            unit = "mean of two process visits per draw"
            source = relative(OUT)
        else:
            grouped = budgets["historical_fixed"][method]
            original = grouped[CAPS[1]]
            runtime = original["metrics"]
            bits = summary([original["effective_bits"]])
            count = len(original["visits"])
            fit = {cap: [sum(v["status"] == "completed within cap" for v in grouped[cap]["visits"]), count]
                   for cap in CAPS}
            unit = "technical process visits"
            source = relative(manifest("cpu-de-corrective-results"))
        rows[method] = {"label": label, "quality": quality, "quality_artifacts": len(unique), "effective_bits": bits,
                        "runtime": {k: runtime[k] for k in MEASURES}, "visits": count, "runtime_unit": unit,
                        "feasibility": fit, "source": source}
    original_quality = {task: {"result": archive["stages"][task]["measurement"],
                               "receipt": archive["stages"][task]["stdout"]} for task in TASKS}
    return {"protocol_sha256": sha256(PLAN), "checkpoint_verified": {"path": relative(snapshot/"model.safetensors"),
            "sha256": identity["weights_sha256"]}, "rows": rows, "vendor": vendor, "vendor_visits": visits,
            "vendor_original_panel": original_quality,
            "backend_probe": {"receipt": relative(probe_path), "sha256": sha256(probe_path), **probe} if probe else None,
            "outstanding_stages": outstanding, "historical_wall_estimate_seconds": elapsed(archive, outstanding),
            "worker_attempts": worker_attempts(),
            "session": read(SESSION) if SESSION.is_file() else {"attempts": []}}


def render(result):
    vendor = result["vendor"]
    rows = result["rows"]
    n = rows["gptq_cpu"]["compatible_visits"]
    workload_done = not result["outstanding_stages"]
    lines = ["# Optimized CPU GPTQ completion and seven-method benchmark", "",
             "Option A uses the frozen 32-window WikiText-2 and C4 panels and 256 items per accuracy task. "
             "Native Option A values reuse the completed supplementary panel. The deployment observations use the "
             "original matched PhaseCert and activation artifacts, the archived fixed models, and compatible GPTQ visits. "
             "This report keeps the closed 1,600 MB statistical analysis separate.", "",
             "## Option A quality", "",
             "PhaseCert-DE uncertainty is sample SD across calibration draws. Each single-artifact result is deterministic "
             "on the frozen inputs. Perplexity uses total negative log-likelihood and scored tokens. Accuracy uses total "
             "correct and evaluated items. Unavailable expanded results are marked n/r.", ""]
    lines += table(("Method", "Distinct artifacts", *TITLE),
                   [(r["label"], r["quality_artifacts"], *(mean_sd(r["quality"][k], 100 if k in TASKS[2:] else 1)
                     for k in TASKS)) for r in rows.values()])
    original = result["vendor_original_panel"]
    lines += ["", "## Archived GPTQ quality on the original panel", "",
              "The original panel used 16 windows per perplexity dataset and 128 items per accuracy task.", ""]
    lines += table(("Task", "Archived result", "Raw score receipt"),
                   [(title, nfmt(original[task]["result"]["ppl"]) if task in TASKS[:2] else
                     nfmt(100*original[task]["result"]["accuracy"]), f"[Raw scores](../../{original[task]['receipt']})")
                    for task, title in zip(TASKS, TITLE, strict=True)])
    lines += ["", "## Deployment and resident-memory feasibility", "",
              "Memory is decimal MB and uses the process-lifetime working-set peak, including load and conversion. Process "
              "commit is separate. Visits use the Ryzen 7 8840HS CPU, eight threads, 128- and 1,024-token inputs and 64 "
              "generated tokens. TTFT and TPOT are in milliseconds. Decode measures tokens per second. Native PhaseCert "
              "and activation dispersion is across per-draw means. Their cap ratios count draws whose two visits passed. "
              "The other cap ratios and dispersion use compatible technical visits. Reclassifying an archived observation "
              "at another cap adds no repetitions.", ""]
    lines += table(("Method", "Bits", "Visits", "Peak MB", "Commit MB", "Short TTFT", "Short TPOT", "Short tok/s",
                    "Long TTFT", "Long TPOT", "Long tok/s", "1,500 MB", "1,600 MB", "1,700 MB"),
                   [(r["label"], mean_sd(r["effective_bits"]), r["visits"],
                     *(mean_sd(r["runtime"][k],1e-6 if k in MEMORY else 1) for k in MEASURES),
                     *(f"{r['feasibility'][cap][0]}/{r['feasibility'][cap][1]}" for cap in CAPS)) for r in rows.values()])
    lines += ["", *table(("Method","Deployment SD unit","Indexed provenance"),
                         [(r["label"],r["runtime_unit"], f"[Source](../../{r['source']})") for r in rows.values()]),
              "", "## Individual GPTQ deployment observations", ""]
    individual = []
    for label, entry in result["vendor_visits"].items():
        row, scores = entry["record"], entry["measurement"]["workloads"]
        launch = row.get("available_ram_bytes", row.get("available_ram_at_start_bytes"))
        individual.append((label, row.get("cap_status"), "yes" if entry["compatible"] else "no",
                           nfmt(launch/1e9) if launch is not None else "n/r",
                           *(nfmt(row[k]/1e6) for k in MEMORY),
                           *(nfmt(scores[w][k]) for w in ("short", "long") for k in REQUEST)))
    lines += table(("Visit","Completion at 1,600 MB","Compatible","Launch GB","Peak MB","Commit MB","Short TTFT",
                    "Short TPOT","Short tok/s","Long TTFT","Long TPOT","Long tok/s"), individual)
    measure_labels = ("Peak MB", "Commit MB", "Short TTFT ms", "Short TPOT ms", "Short tok/s", "Long TTFT ms",
                      "Long TPOT ms", "Long tok/s")
    stats = []
    for key, label in zip(MEASURES, measure_labels, strict=True):
        values = rows["gptq_cpu"]["runtime"][key]
        scale = 1e-6 if key in MEMORY else 1
        stats.append((label,n,mean_sd(values,scale),*(nfmt(v*scale) for v in values["range"])))
    lines += ["", *table(("GPTQ metric","Compatible visits","Mean ± sample SD","Minimum","Maximum"), stats),
              "", f"The supplemental worker receipts contain {sum(r['confirmed_oom'] for r in result['worker_attempts'])} confirmed OOM exits. "
              "The archived packed-model parity run verified 196 U4 projections and 392 compressed calls using "
              "`brgemm_avx512_f32`. Model and tokenizer files, vendor workload, and evaluator hashes were checked. "
              "The vendor uses an in-process inference boundary. Native timing includes the local HTTP boundary. "
              "The vendor checkpoint has an unattested dense source revision and calibration.", ""]
    if vendor["repeats"]:
        for label, entry in vendor["repeats"].items():
            a = entry["attribution"]
            lines.append(f"{label} had its first matching high-water marker at {a['first_equal_marker'] or 'an unsampled boundary'}. "
                         f"The preceding observed marker was {a['previous_marker'] or 'unavailable'}.")
    else:
        lines.append("One archived process supplies the lifetime peak. Phase attribution and technical sample SD are unavailable.")
    if probe := result["backend_probe"]:
        lines += ["", f"A fresh {probe['duration_seconds']:.2f}-second synthetic probe matched the archived OpenVINO and "
                  f"CPU Torch versions and reproduced exact packed-U4 output with `brgemm_avx512_f32`. "
                  f"[Probe receipt](../../{probe['receipt']})"]
    lines += ["", "The native ARC-Easy extension used an identical frozen five-choice item with verified five-slot scorer "
              "parity. The GPTQ evaluator scores every supplied option via normalized suffix log-probability. The vendor "
              "added-panel rows are subject to exact input and original-receipt replay.", "",
              "## Completion and instructor compliance", ""]
    lines += table(("Requirement","Evidence assessment"),
                   (("Requested baseline categories","Native fixed formats, activation sensitivity and optimized CPU GPTQ are covered on the original panel."),
                    ("Expanded seven-method benchmark","Complete." if len(vendor["expanded"]) == 5 else
                     "Six native methods complete. GPTQ coverage is shown in the Option A table."),
                    ("GPTQ technical reliability",f"{n} compatible visit(s)."),
                    ("Common resident cap and equal-footprint inference","The cap classifications are shared. The observed optimized GPTQ footprint exceeds all three tested budgets."
                     if not rows["gptq_cpu"]["feasibility"][CAPS[-1]][0] else "See individual GPTQ peaks and the shared cap classifications."),
                    ("Statistical interpretation","The original paired memory result keeps its registered decision. Individual GPTQ runs are technical repetitions. No paired GPTQ quality superiority test is supported."),
                    ("P1–P5","The closed allocation study retains derivative-free search, four legal formats, measured costs, artifact-specific feasibility and purpose-built DE.")))
    checks = result["session"]["attempts"]
    eat = timezone(timedelta(hours=3), "EAT")
    lines += ["", "## Resource and recovery evidence", ""]
    lines += table(("Preflight EAT","Available GB","Commit GB","Limit GB","Free disk GB","Status"),
                   [(datetime.fromisoformat(a["started_at"]).astimezone(eat).strftime("%Y-%m-%d %H:%M:%S"),
                     *(nfmt(a["preflight"][k]/1e9) for k in ("available_ram_bytes","commit_bytes","commit_limit_bytes","free_disk_bytes")),
                     a.get("reason", a.get("status", "running"))) for a in checks])
    estimate = result["historical_wall_estimate_seconds"]/60
    lines += ["", ("All seven outstanding stages have verified receipts." if workload_done else
                  f"The remaining stages are {', '.join(result['outstanding_stages'])}. Archived GPTQ subprocess times "
                  f"give a {estimate:.1f}-minute lower-overhead estimate for these stages under comparable utilization."), "",
              f"[Pinned protocol](../manifests/{PLAN.name}) · [Results and individual receipts](../manifests/{RESULTS.name}) · "
              f"[Launcher](../../tools/run_cpu_gptq_completion.cmd) · [Prior consolidated evidence](cpu-de-final-supplement-v1.md)", ""]
    return "\n".join(lines)


def publish(*, verify_only=False):
    if verify_only and not PLAN.is_file():
        raise ValueError("The GPTQ completion protocol has no saved definition")
    result = build()
    report = render(result)
    if verify_only:
        if read(RESULTS) != result or EVIDENCE.read_text(encoding="utf-8") != report:
            raise ValueError("GPTQ completion report differs from the measurement receipts")
        print("Verified seven-method benchmark, checkpoint and all available technical receipts.")
    else:
        write_json(RESULTS, result)
        atomic_text(EVIDENCE, report)
        print(f"Saved {relative(RESULTS)} and {relative(EVIDENCE)}.")
