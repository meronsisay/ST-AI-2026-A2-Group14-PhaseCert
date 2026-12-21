"""Replay Night 1 receipts into a separate supplementary report."""

import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_corrective_report import effect, metric_values, native_visit
from .cpu_de_final import holm, paired, summary
from .cpu_extension import EVIDENCE, JOURNAL, OLD_VALIDATION, PROTOCOL, RAW, RESULTS, TOLERANCE
from .cpu_extension_gptq import GPTQ_EVIDENCE, stage_dir, verify_receipt
from .cpu_extension_validation import native_panel, panel_metrics, relative, summarize_task, tokens_for
from .cpu_study_validation import SPEC
from .m2_protocol import check_command, read
from .m2_summary import atomic_text, table
from .manifest import sha256, write_json
from .runtime import Runtime
from .cpu_quality import parse_choice, parse_ppl


def archived_native(record, original, old_journal, new_journal):
    score_path = ROOT/record["score"]
    data = read(score_path)
    if data["artifact"]["sha256"] != record["sha256"] or data["validation_manifest_sha256"] != sha256(SPEC):
        raise ValueError("The saved original score belongs to a different artifact or panel")
    panels = {}
    for task, dataset in original["datasets"].items():
        rows = []
        for spec, result in zip(dataset.get("spans", [dataset]), data["results"][task]["receipts"], strict=True):
            receipt_path = result.get("cache_receipt", "")
            journal = old_journal if score_path.parent == SPEC.parent or receipt_path.startswith(
                SPEC.parent.relative_to(ROOT).as_posix()+"/") else new_journal
            command = journal["commands"][result["command_id"]]
            out, err = check_command(command)
            if sha256(ROOT/spec["path"]) != spec["sha256"]:
                raise ValueError("Original validation data changed")
            parsed = (parse_choice(out, spec["items"]) if "items" in spec
                      else parse_ppl(out+"\n"+err, tokens_for(spec, old_journal)))
            if parsed != result["measurement"]:
                raise ValueError("Original validation score differs from raw output")
            rows.append(parsed)
        panels[task] = rows
    return panels


def contrast(a, b, higher):
    result = paired(a, b, higher=higher)
    if result["pairs"] != 7:
        result["p_exact_two_sided"] = None
    result["effect"] = effect(result)
    return result


def build():
    plan = read(PROTOCOL)
    for path, digest in {**plan["source_sha256"], **plan["protocol_code"]}.items():
        if sha256(ROOT/path) != digest:
            raise ValueError(f"Protected source or supplementary protocol changed: {path}")
    if sha256(RAW/"validation"/"inputs.json") != plan["expanded_inputs_sha256"]:
        raise ValueError("Frozen expanded inputs differ")
    data = read(JOURNAL)
    runtime = Runtime(data["config"], type("ReadJournal", (), {"data": data, "raw": RAW})())
    cache = plan["artifact_sources"]
    original = read(SPEC)
    old_journal = read(OLD_VALIDATION)
    new_journal = read(ROOT/"runs/manifests/cpu-de-prospective-validation.json")
    historical = read(ROOT/"runs/manifests/cpu-de-prospective-analysis.json")["draws"]
    rows = {}
    for seed, pair in plan["ablation"].items():
        rows[seed] = {}
        for arm, digest in pair.items():
            pack = cache[digest]["pack"]
            deployment = historical[seed]["ablation"][arm]
            native = native_panel(runtime, pack, original, old_journal, verify_only=True)
            rows[seed][arm] = {
                "sha256": digest, "file_bytes": pack["total_file_bytes"],
                "effective_bits": 8*sum(pack["unit_bytes"].values())/read(pilot.SIGNOFF)["eligible_weight_elements"],
                "quality": panel_metrics(native), "score_receipts": native,
                "deployment": deployment, "timing": metric_values(deployment["visits"])}
    quality = {}
    for task in original["datasets"]:
        higher = task in ("piqa", "hellaswag", "arc_easy")
        a, b = ({seed: v[arm]["quality"][task]["value"] for seed, v in rows.items() if v[arm]["quality"][task]}
                for arm in ("hard_verified", "penalty_only"))
        quality[task] = contrast(a, b, higher)
    holm(quality)
    speed = {}
    for workload in ("short", "long"):
        key = f"{workload}_decode_tokens_per_second"
        a, b = ({seed: v[arm]["timing"][key]["mean"] for seed, v in rows.items() if v[arm]["timing"][key]["n"] == 2}
                for arm in ("hard_verified", "penalty_only"))
        speed[workload] = contrast(a, b, True)
    holm(speed)
    q5 = next(record for record in plan["comparison_panel"] if record["method"] == "q5_k")
    q5_scores = {task: summarize_task(metrics)["value"] for task, metrics in archived_native(
                 q5, original, old_journal, new_journal).items()}
    matched = {}
    for seed, order in plan["q5_orders"].items():
        arms = {}
        mix = rows[seed]["hard_verified"]
        for method, digest in (("mixed", mix["sha256"]), ("q5_k", q5["sha256"])):
            pack = cache[digest]["pack"]
            visits = []
            for position, label in enumerate(order, 1):
                slot = f"q5-{seed}-{position}-{label}"
                if label == method and slot in data["visits"]:
                    saved = data["visits"][slot]
                    identity = {**pack, "path": saved["gguf_path"]}
                    visits.append(native_visit(data, slot, identity, archive=JOURNAL, raw_root=RAW))
            arms[method] = {"visits": visits, "timing": metric_values(visits), "sha256": digest,
                            "file_bytes": pack.get("total_file_bytes"),
                            "quality": q5_scores if method == "q5_k" else {
                                task: score["value"] if score else None for task, score in mix["quality"].items()},
                            "effective_bits": 5.5 if method == "q5_k" else mix["effective_bits"]}
        m, q = (arms[key]["timing"]["peak_working_set_bytes"]["mean"] for key in ("mixed", "q5_k"))
        margin = None if m is None or q is None else m-q
        full = all(len(arm["visits"]) == 2 for arm in arms.values())
        passes = all(v["status"] == "completed within cap" for arm in arms.values() for v in arm["visits"])
        matched[seed] = {"arms": arms, "mean_peak_difference_bytes": margin,
                         "status": ("matched" if passes and margin is not None and abs(margin) <= TOLERANCE
                                    else "unmatched") if full else "incomplete"}
    expanded = []
    computed = {}
    for record in plan["comparison_panel"]:
        digest = record["sha256"]
        if digest not in computed:
            added = native_panel(runtime, cache[digest]["pack"], plan["expanded_validation"], data, verify_only=True)
            old = archived_native(record, original, old_journal, new_journal)
            computed[digest] = {task: {"added_complete": sum(row is not None for row in parts),
                                       "added_expected": len(parts), "scores": parts,
                                       "expanded": summarize_task(old[task]+[r["measurement"] for r in parts])
                                       if all(parts) else None} for task, parts in added.items()}
        expanded.append({**record, "tasks": computed[digest]})
    vendor_archive = read(GPTQ_EVIDENCE)["stages"]
    vendor = {"original": vendor_archive["deployment"], "repeats": {}, "blocked": {}, "expanded": {}}
    for path in sorted(stage_dir().glob("blocked-*.json")):
        label = path.stem.removeprefix("blocked-")
        if not (stage_dir()/f"{label}.json").is_file():
            vendor["blocked"][label] = read(path)
    for label in ("deployment-1", "deployment-2", *original["datasets"]):
        path = stage_dir()/f"{label}.json"
        if not path.is_file():
            continue
        receipt = read(path)
        lines, phases = verify_receipt(receipt)
        if label.startswith("deployment"):
            vendor["repeats"][label] = {"receipt": relative(path), "measurement": lines[-1]["result"],
                                        "phase_memory": phases, **{k: receipt[k] for k in (
                                            "peak_working_set_bytes", "peak_commit_bytes", "cap_status", "duration_seconds")}}
        else:
            archive = vendor_archive[label]
            stdout = ROOT/archive["stdout"]
            if sha256(stdout) != archive["sha256"]["stdout"]:
                raise ValueError("Saved original vendor validation stdout changed")
            old = [json.loads(line)["score"] for line in stdout.read_text(encoding="utf-8").splitlines()[1:-1]]
            new = [line["score"] for line in lines[1:-1]]
            values = old+new if "nll" in old[0] else [{"items": old}, {"items": new}]
            vendor["expanded"][label] = {"receipt": relative(path), **summarize_task(values)}
    verifier = {"changed_selections": 0, "screens": 0, "rejections": 0, "screening_seconds": 0.0}
    for row in rows.values():
        hard = row["hard_verified"]["deployment"]
        verifier["screens"] += len(hard["screening"])
        verifier["rejections"] += hard["screening_rejections"]
        verifier["screening_seconds"] += hard["seconds"]["screening"]
    verifier["screening_seconds_per_draw"] = verifier["screening_seconds"]/len(rows)
    for arm, name in (("hard_verified", "hard"), ("penalty_only", "penalty")):
        verifier[name] = {k: sum(bool(r[arm]["deployment"][k]) for r in rows.values()) for k in ("success", "oom", "violation")}
    actual = {k: sum(p.stat().st_size for p in RAW.rglob("*") if p.is_file() and p.parent.name != "gguf-cache")
              for k in ("retained_evidence_bytes",)}
    actual["gguf_cache_bytes"] = sum(p.stat().st_size for p in (RAW/"gguf-cache").glob("*.gguf"))
    return {"protocol_sha256": sha256(PROTOCOL), "ablation": rows, "paired_quality": quality,
            "paired_throughput": speed, "matched_q5": matched, "expanded_native": expanded, "vendor": vendor,
            "isolated_verifier": verifier, "storage": actual, "session": read(RAW/"session.json")}


def fmt(value, places=3):
    return "n/r" if value is None else f"{value:,.{places}f}"


def ave(values, *, scale=1):
    row = summary([v*scale for v in values if v is not None])
    return f"{fmt(row['mean'])} ± {fmt(row['sd'])}" if row["n"] else "n/r"


def render(data):
    rows = data["ablation"]
    tasks = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
    titles = ("WikiText-2 PPL", "C4 PPL", "PIQA %", "HellaSwag %", "ARC-Easy %")
    hypotheses = data["paired_quality"] | {f"{name} decode tok/s": row for name, row in data["paired_throughput"].items()}
    b = data["isolated_verifier"]
    lines = ["# PhaseCert-DE supplementary Night 1", "",
             "Exploratory results on the closed study's seven calibration draws. Original results and testing families are preserved.", "",
             "## Exact competitive memory-ablation artifacts", ""]
    columns = ("Method", "Effective bits", "Packed bytes", *titles, "Peak RAM MB", "Headroom MB",
               "Short tok/s", "Long tok/s", "Cap compliant", "Confirmed OOM")
    aggregates = []
    detailed = []
    for arm in ("penalty_only", "hard_verified"):
        selected = [row[arm] for row in rows.values()]
        scales = (1, 1, 100, 100, 100)
        metrics = [ave((r["quality"][task]["value"] if r["quality"][task] else None for r in selected),
                       scale=scale) for task, scale in zip(tasks, scales, strict=True)]
        sums = b["hard" if arm == "hard_verified" else "penalty"]
        aggregates.append([arm, ave(r["effective_bits"] for r in selected),
                           ave(r["file_bytes"] for r in selected), *metrics,
                           ave((r["deployment"]["mean_peak"] for r in selected), scale=1e-6),
                           ave((r["deployment"]["mean_headroom"] for r in selected), scale=1e-6),
                           *(ave(r["timing"][f"{work}_decode_tokens_per_second"]["mean"] for r in selected)
                             for work in ("short", "long")), f"{sums['success']}/7", f"{sums['oom']}/7"])
        for seed, row in rows.items():
            r = row[arm]
            detailed.append((seed, arm, r["sha256"][:12], fmt(r["effective_bits"], 6), str(r["file_bytes"]),
                             *(fmt(r["quality"][task]["value"]*scale) if r["quality"][task] else "n/r"
                               for task, scale in zip(tasks, scales, strict=True)),
                             *(fmt(r["deployment"][key]/1e6) for key in ("mean_peak", "mean_headroom")),
                             *(fmt(r["timing"][f"{work}_decode_tokens_per_second"]["mean"]) for work in ("short", "long")),
                             str(r["deployment"]["success"]), str(r["deployment"]["oom"])))
    lines += table(columns, aggregates)
    lines += ["", "Memory and latency reuse the two verified independent visits per arm and draw. Peak RAM is Windows process-lifetime peak working set.", ""]
    lines += table(("Draw", "Arm", "GGUF SHA prefix", *columns[1:]), detailed)
    lines += ["", "### Paired hard minus penalty contrasts", "",
              "Accuracy changes are percentage points. Confidence intervals use the paired t approximation. Exact signed-rank tests require seven verified pairs and omit exact zero differences.", ""]
    contrast_rows = []
    for endpoint, row in hypotheses.items():
        scale = 100 if endpoint in tasks[2:] else 1
        stats = row["effect"]
        ci = stats.get("normal_difference_95_ci")
        contrast_rows.append((endpoint, row["pairs"], fmt(stats["mean"]*scale if stats["mean"] is not None else None),
                              fmt(stats["sd"]*scale if stats["sd"] is not None else None),
                              " to ".join(fmt(x*scale) for x in ci) if ci else "n/r",
                              f"{row['wins']}/{row['ties']}/{row['losses']}",
                              fmt(row["p_exact_two_sided"], 6), fmt(row.get("p_holm"), 6)))
    lines += table(("Endpoint", "Pairs", "Mean Δ", "SD", "95% CI", "W/T/L", "Exact p", "Holm p"), contrast_rows)
    lines += ["", "The closed study reported +24.591 MB mean headroom for the hard arm. Across the same pairs, the hard-arm files were "
              f"{(fmean(r['penalty_only']['file_bytes']-r['hard_verified']['file_bytes'] for r in rows.values()))/1e6:.3f} MB smaller "
              f"and used {fmean(r['penalty_only']['effective_bits']-r['hard_verified']['effective_bits'] for r in rows.values()):.6f} fewer eligible bits on average. "
              "The arms differ in allocation and file size. These paired outcomes do not identify a causal share attributable to precision, nor do they test equivalence.", "",
              "## Two-map uniform Q5_K comparison", ""]
    q5_rows = []
    for seed, pair in data["matched_q5"].items():
        for method, arm in pair["arms"].items():
            timing = arm["timing"]
            q5_rows.append((seed, method, pair["status"], str(len(arm["visits"])), fmt(arm["file_bytes"], 0),
                            fmt(arm["effective_bits"], 6),
                            fmt(pair["mean_peak_difference_bytes"]/1e6 if pair["mean_peak_difference_bytes"] is not None else None),
                            fmt(timing["peak_working_set_bytes"]["mean"]/1e6 if timing["peak_working_set_bytes"]["n"] else None),
                            *(fmt(timing[f"{w}_{metric}"]["mean"]) for w in ("short","long")
                              for metric in ("ttft_ms","tpot_ms","decode_tokens_per_second")),
                            *(fmt(arm["quality"].get(task)*scale if arm["quality"].get(task) is not None else None)
                              for task, scale in zip(tasks, (1,1,100,100,100), strict=True)),
                            "/".join(v["status"] for v in arm["visits"]) or "n/r"))
    lines += table(("Draw", "Method", "Match", "Visits", "Bytes", "Bits", "Mixed − Q5_K MB", "Peak MB",
                    "Short TTFT ms", "Short TPOT ms", "Short tok/s", "Long TTFT ms", "Long TPOT ms", "Long tok/s",
                    *titles, "Cap outcomes"), q5_rows)
    vendor = data["vendor"]
    lines += ["", "## Optimized OpenVINO GPTQ", "",
              "Timing uses the vendor in-process boundary. Phase samples are diagnostics; the OS lifetime peak controls cap classification.", ""]
    gptq = []
    for label, row in {"original": vendor["original"], **vendor["repeats"]}.items():
        work = row["measurement"]["workloads"]
        gptq.append((label, fmt(row["peak_working_set_bytes"]/1e6), fmt(row["peak_commit_bytes"]/1e6),
                     *(fmt(work[w][metric]) for w in ("short","long") for metric in ("ttft_ms","tpot_ms","decode_tokens_per_second")),
                     row["cap_status"]))
    lines += table(("Visit", "Peak RAM MB", "Commit MB", "Short TTFT ms", "Short TPOT ms", "Short tok/s",
                    "Long TTFT ms", "Long TPOT ms", "Long tok/s", "Cap result"), gptq)
    if vendor["repeats"]:
        lines += ["", "Compatible visit mean ± sample SD appears below. The repeated rows preserve the original workload and backend; phase instrumentation is outside request timing.", ""]
        visits = [vendor["original"], *vendor["repeats"].values()]
        gptq_means = [ave((r[k] for r in visits), scale=1e-6) for k in ("peak_working_set_bytes","peak_commit_bytes")]
        gptq_means += [ave(r["measurement"]["workloads"][w][metric] for r in visits) for w in ("short","long")
                       for metric in ("ttft_ms","tpot_ms","decode_tokens_per_second")]
        lines += table(("Peak RAM MB","Commit MB","Short TTFT ms","Short TPOT ms","Short tok/s","Long TTFT ms",
                        "Long TPOT ms","Long tok/s"), [gptq_means])
        phases = [(label, p["phase"], fmt(p["working_set_bytes"]/1e6), fmt(p["peak_working_set_bytes"]/1e6))
                  for label, r in vendor["repeats"].items() for p in r["phase_memory"] if p["phase"] not in ("projection_compiled","request_end")]
        lines += ["", *table(("Visit", "Phase", "Current RAM MB", "Lifetime peak MB"), phases)]
    else:
        lines += ["", "The original single visit includes loading and cannot localize the peak to a specific phase."]
    for label, reason in vendor["blocked"].items():
        lines.append(f"- {label} unavailable. {reason.get('reason') or format(reason.get('available_ram_bytes',0), ',')+' bytes available; '+format(reason.get('required_ram_bytes',0),',')+' required'}.")
    lines += ["", "## Option A expanded native and vendor validation", "",
              "Perplexity aggregates total NLL over scored tokens. Native NLL is reconstructed at the printed span precision. "
              "The manifest includes approximate span-level t intervals and Wilson item intervals by exact artifact.", ""]
    expanded_rows = []
    for method in ("phasecert_de", "fp16", "q8_0", "q4_k", "q5_k", "activation", "gptq_cpu"):
        records = [r for r in data["expanded_native"] if r["method"] == method]
        if method == "gptq_cpu":
            expanded_rows.append((method, "1", *(fmt(vendor["expanded"][task]["value"]*scale)
                                 if task in vendor["expanded"] else "n/r" for task,scale in zip(tasks,(1,1,100,100,100), strict=True)),
                                  f"{len(vendor['expanded'])}/5"))
            continue
        complete = sum(bool(r["tasks"][task]["expanded"]) for r in records for task in tasks)
        metric = [ave([r["tasks"][task]["expanded"]["value"] for r in records if r["tasks"][task]["expanded"]],scale=scale)
                  for task, scale in zip(tasks,(1,1,100,100,100),strict=True)]
        expanded_rows.append((method, str(len({r["sha256"] for r in records})), *metric, f"{complete}/{len(records)*5}"))
    lines += table(("Method", "Distinct artifacts", *titles, "Draw-method task coverage"), expanded_rows)
    lines += ["", "Across-draw SD applies to draw-level method rows. A fixed artifact has no calibration-level SD.", "",
              "## Encoded search and measured verifier", "",
              "Configuration B reconstructs the first eligible mixed proposal in the hard arm's saved ordered encoded search. Its deployment receipts are the same artifacts as C.", ""]
    lines += table(("Configuration", "Compliant draws", "Over-cap draws", "Confirmed OOMs", "Measured rejections", "Screen seconds"),
                   (("A penalty DE", b["penalty"]["success"], b["penalty"]["violation"], b["penalty"]["oom"], 0, "0"),
                    ("B encoded-only counterfactual", b["hard"]["success"], b["hard"]["violation"], b["hard"]["oom"], "n/a", "n/a"),
                    ("C full hard arm", b["hard"]["success"], b["hard"]["violation"], b["hard"]["oom"], b["rejections"], fmt(b["screening_seconds"]))))
    lines += ["", f"The measured gate changed {b['changed_selections']} of 7 saved selections. "
              f"Average screening overhead was {fmt(b['screening_seconds_per_draw'])} s per draw.", "",
              "## Provenance", "", f"- Protocol and frozen identities in `{relative(PROTOCOL)}`.",
              f"- Individual scores, request receipts and paired results in `{relative(RESULTS)}`.",
              f"- Native command, raw output and checkpoint journal in `{relative(JOURNAL)}`.",
              "- Reserved TEST inputs are outside this supplementary protocol.", ""]
    return "\n".join(lines)


def publish(*, verify_only=False):
    result = build()
    report = render(result)
    if verify_only:
        saved = read(RESULTS)
        # On-disk storage can change independently of the scientific receipts.
        saved.pop("storage")
        result.pop("storage")
        if saved != result or EVIDENCE.read_text(encoding="utf-8") != report:
            raise ValueError("Supplementary report differs from raw receipt replay")
        print("Verified supplementary results and evidence from source receipts.")
    else:
        write_json(RESULTS, result)
        atomic_text(EVIDENCE, report)
        print(f"Saved {relative(RESULTS)} and {relative(EVIDENCE)}", flush=True)
