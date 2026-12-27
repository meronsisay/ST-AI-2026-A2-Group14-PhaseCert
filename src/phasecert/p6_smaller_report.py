"""Export and verify the strictly-smaller P6 follow-up from saved receipts."""

from datetime import datetime
from pathlib import Path

from . import p6_followup as base
from . import p6_smaller as study
from .block_report import kl_args
from .config import ROOT
from .finalize import validate_map
from .m2_protocol import fingerprint, read
from .m2_summary import atomic_text, table, write_csv
from .m3_search import METRICS, WORKLOADS, repeatability_flags, value
from .m3_stream import parse_visit, request_key
from .finalize import scope_for
from .manifest import sha256
from .pack import verify as verify_tensor_map
from .p6_report import server_settings

REPORT = ROOT / "runs/evidence/p6-smaller-maps.md"
CSV = ROOT / "runs/evidence/p6-smaller-maps-comparison.csv"


def reference_checks(data):
    if not data.get("archived_controls"):
        return []
    targets = data["frozen_targets"]
    group = data["archived_controls"]["uniform"]
    uniform = group["pack"]
    train = group["train"]
    kl, ppl = train["mean_kl"]["mean"], train["ppl_q"]["mean"]
    results = []
    for (label, visit), command in zip(group["visits"].items(), group["verdict"]["timing_command_ids"]):
        observations = {work: {metric: value(visit, work, metric) for metric in METRICS} for work in WORKLOADS}
        peak = visit["post_exit_peak_commit_bytes"]
        flags = repeatability_flags(visit, targets["rule"]["same_prompt_relative_spread_limit"])
        reasons = [f"{work} {metric} above limit" for work in WORKLOADS for metric in METRICS
                   if observations[work][metric] > targets["latency"][work][metric]]
        if flags:
            reasons.append("repeatability")
        if uniform["total_file_bytes"] > targets["packed_file_bytes_cap"] or peak > targets["peak_commit_bytes"]:
            reasons.append("memory cap")
        results.append(("P1–P5", label, command, observations, peak, reasons))
    for label in data.get("request_visits", {}):
        if "-uniform-" in label:
            row = study.receipts(data, uniform, label, smaller=False)
            results.append((study.NAME, label, row["command_id"], row["latency"], row["peak_commit_bytes"], row["reasons"]))
    return [(source, label, command, *(f"{obs[w][m]:.6f}" for w in WORKLOADS for m in METRICS),
             uniform["total_file_bytes"], peak, f"{kl:.6f}", f"{ppl:.6f}",
             "pass" if not reasons and kl <= targets["train_kl"] else " / ".join(
                 reasons + (["TRAIN KL above tolerance"] if kl > targets["train_kl"] else [])))
             for source, label, command, obs, peak, reasons in results]


def control_drift(data):
    visits = data["request_visits"]
    suffix = "-uniform-before"
    limit = data["frozen_targets"]["rule"]["reference_drift_flag"]
    flags = []
    for label, before in visits.items():
        if not label.endswith(suffix):
            continue
        pair = label[:-len(suffix)]
        after = visits[f"{pair}-uniform-after"]
        for work in WORKLOADS:
            for metric in METRICS:
                old, new = (value(item["measurement"], work, metric) for item in (before, after))
                relative = (new-old)/old
                if abs(relative) > limit:
                    flags.append(f"{pair} {work} {metric} {relative:+.2%}")
    return flags


def export(data):
    targets = data["frozen_targets"]
    report = ["# PhaseCert strictly smaller P6 follow-up", "",
              f"Status **{data['status']}**. P6 **pending**.", "",
              "## Frozen protocol", "",
              "Numeric gates and retry rules come from runs/manifests/p6-followup.json, field frozen_targets, "
              "originally set in runs/manifests/m3.json. Post-exit peak process commit comes from "
              "runs/manifests/p1-p5-blocks.json, field frozen_targets.commit_observation.", "",
              f"Packed file cap {targets['packed_file_bytes_cap']:,} B. Peak commit cap {targets['peak_commit_bytes']:,} B. "
              f"TRAIN KL cap {targets['train_kl']:.6f}. A candidate must also be strictly below {study.START_BYTES:,} B.",
              "", *table(("Workload", "TTFT limit, ms", "TPOT limit, ms/token"),
                         ((f"{w}, {n} tokens", *(targets["latency"][w][m] for m in METRICS)) for w, n in WORKLOADS.items())),
              "", "Pinned Windows CPU llama.cpp b12900, eight threads, no mmap, one slot, context 1280, "
              "batch/microbatch 2048/512, 64 greedy output tokens per request. Fresh processes use two full warm-ups and "
              "four measured requests per workload. TTFT is client POST to first streamed token. TPOT is "
              "first-to-last token arrival divided by 63 intervals. Decisions use the per-visit arithmetic means "
              "and reject same-prompt spread above 20%. Invalid instrumentation, AC or sleep receipts allow one "
              "retry in the same slot. Valid slow observations remain in the reported means.", "",
              "## Start and uniform gate check", ""]
    controls = data.get("archived_controls")
    if controls:
        start = controls["start"]
        report += [f"Start {start['pack']['map_sha256'][:12]}, {start['pack']['total_file_bytes']:,} B, archived "
                   f"commands {start['verdict']['timing_command_ids']}. Long TTFT means "
                   + " and ".join(f"{value(visit,'long','ttft_ms'):.6f} ms" for visit in start["visits"].values())
                   + ". Both exceed the frozen limit.", "",
                   *table(("Source", "Uniform visit", "Command", "Short TTFT", "Short TPOT", "Long TTFT", "Long TPOT",
                           "GGUF B", "Peak commit B", "TRAIN KL", "TRAIN PPL", "Development gates"),
                          reference_checks(data))]
    report += ["", "## Smaller-map comparison", ""]
    if design := data.get("design"):
        report += [f"Frozen pool {len(design['pool'])} eligible encoded maps from {design.get('legal_count', 0)} "
                   "legal maps. The guided score sums the old seven M2 matrix-type prefill deltas over changed "
                   "blocks at their former depth groups. The grouped estimates give equal scores to placements "
                   "of the same format transition. Each arm covers one map per transition pattern before a repeat. "
                   "Each arm uses five initial slots and reserves one "
                   "for a fresh confirmation of its lowest measured-TRAIN-KL provisional pass.", ""]
    details = []
    if result := data.get("comparison"):
        rows = []
        for arm, finding in result["arms"].items():
            for row in finding["search"]:
                details.append(csv_row(arm, "search", row))
            if row := finding["confirmation"]:
                original = next(item for item in finding["search"] if item["map_id"] == finding["nomination"])
                details.append(csv_row(arm, "confirmation", {**original, **row, "status": "measured", "position": ""}))
            best = next((row for row in finding["search"] if row["map_id"] == finding["closest_map_id"]), None)
            margins = ", ".join(f"{best['margins'][w][m]:+.6f}" for w in WORKLOADS for m in METRICS) if best else "n/r"
            train = (f"{best['train']['mean_kl']['mean']:.6f} / {best['train']['ppl_q']['mean']:.6f}"
                     if best and best["train"] else "n/r")
            confirmation = ("passed" if finding["confirmed_pass"] else "failed") if finding["nomination"] else "none nominated"
            rows.append((arm, finding["evaluations"], ", ".join(row["map_id"][:12] for row in finding["search"]),
                         best["map_id"][:12] if best else "n/r", best["bytes_saved"] if best else "n/r", margins,
                         f"{best['file_margin_bytes']:,} / {best['commit_margin_bytes']:,}" if best else "n/r",
                         train, confirmation))
        report += table(("Arm", "Slots charged", "Map order", "Closest map", "Bytes saved", "S TTFT, S TPOT, L TTFT, L TPOT margins",
                         "File / commit margins B", "TRAIN KL / PPL", "Confirmation"), rows)
        report += ["", f"Order changed **{result['order_changed']}**. Map set changed **{result['set_changed']}**. "
                   f"Overlap {len(result['overlap'])}. Positive margins pass. Uniform controls are outside both budgets."]
        flags = control_drift(data)
        report += ["", "Uniform drift above 10% " + (", ".join(flags) if flags else "none") + "."]
        if not any(arm["confirmed_pass"] for arm in result["arms"].values()):
            report += ["", "Neither arm found a confirmed feasible smaller map."]
    if data.get("blocker"):
        report += ["", f"Blocker **{data['blocker']}**."]
    report += ["", "## Held-out gate", "",
               "The checkout lacks authorized reserved short/long prompt specifications, held-out "
              "repetitions and aggregation, and a mapping from those workloads to the frozen limits. "
               "No reserved prompts or TEST quality inputs were accessed.", ""]
    atomic_text(REPORT, "\n".join(report))
    if details:
        write_csv(CSV, details, ())


def csv_row(arm, stage, row):
    score = row["train"]
    return {"arm": arm, "stage": stage, "position": row["position"], "map_id": row["map_id"], "status": row["status"],
            "packed_bytes": row["packed_bytes"], "bytes_saved": row["bytes_saved"],
            "file_margin_bytes": row.get("file_margin_bytes"), "peak_commit_bytes": row.get("peak_commit_bytes"),
            "commit_margin_bytes": row.get("commit_margin_bytes"),
            **{f"{w}_{m}": row.get("latency", {}).get(w, {}).get(m) for w in WORKLOADS for m in METRICS},
            **{f"{w}_{m}_margin": row.get("margins", {}).get(w, {}).get(m) for w in WORKLOADS for m in METRICS},
            "train_kl": score["mean_kl"]["mean"] if score else None, "train_ppl": score["ppl_q"]["mean"] if score else None,
            "timing_command_id": row.get("command_id"), "quality_command_id": row["quality_command_id"],
            "reasons": " / ".join(row["reasons"])}


def verify():
    data, signed, m3, prior = (read(path) for path in (study.PATH, base.SIGNED, base.M3, base.PATH))
    model = ROOT / data["config"]["model"]["path"]
    if (data["status"] != "complete" or data["p6"] != "pending" or data["inputs"] != signed["inputs"]
            or data["config"] != signed["config"] or data["preserved_sha256"] != study.preserve(signed)
            or sha256(model) != data["inputs"]["model_sha256"]):
        raise ValueError("Finished study or original provenance could not be verified")
    controls = base.pilot(signed, m3, model)
    design = study.freeze(data, signed, m3, prior, controls)
    if (design != data["design"] or design != read(study.FREEZE) or data["archived_controls"] != controls
            or fingerprint(design) != data["design_sha256"]):
        raise ValueError("Frozen design or archived controls differ")
    pool = {row["map_id"]: row for row in design["pool"]}
    expected_maps = set().union(*map(set, design["orders"].values()))
    if set(data["verified_maps"]) != expected_maps:
        raise ValueError("Packed map IDs differ from the frozen order")
    for map_id, packed in data["verified_maps"].items():
        path = Path(packed["path"])
        if (packed["unit_map"] != pool[map_id]["unit_map"] or path.stat().st_size != packed["total_file_bytes"]
                or sha256(path) != packed["sha256"] or fingerprint(packed["unit_map"]) != map_id
                or any(packed[key] != item for key, item in
                       verify_tensor_map(path, model, packed["unit_map"], data["config"]).items())):
            raise ValueError(f"Candidate GGUF failed readback {map_id}")
    rows = study.search_rows(data, design)
    quality_ids = study.scoring_set(rows, data["frozen_targets"])
    if set(quality_ids) != set(data["measured_quality"]):
        raise ValueError("TRAIN scoring differs from the frozen rule")
    for map_id in quality_ids:
        packed = data["verified_maps"][map_id]
        base.quality_for(data, packed, data["measured_quality"][map_id], kl_args(data, packed["path"]))
    nominees = study.nominations(rows, data["measured_quality"], data["frozen_targets"])
    if nominees != data["confirmation_nominees"]:
        raise ValueError("Confirmation rule does not replay")
    verify_visits(data, design, rows, nominees, controls["uniform"]["pack"], m3)
    finalization = [validate_map(data, model, map_id, packed, labels, mode="repair",
                                 quality_args=lambda path: kl_args(data, path))
                    for map_id, packed, labels, _ in study.final_inputs(data, nominees)]
    passing = sorted((item for item in finalization if item["eligible"]),
                     key=lambda item: (item["measured_train_kl"], item["map_id"]))
    if (finalization != data["finalization"] or study.summarize(data, rows, nominees, finalization) != data["comparison"]
            or data["final_selection"] != next(iter(passing), None)
            or data["candidate_map_ids_for_protocol_freeze"] != [item["map_id"] for item in passing]):
        raise ValueError("Final verdict or comparison does not replay")
    before = [sha256(path) for path in (REPORT, CSV)]
    export(data)
    if before != [sha256(path) for path in (REPORT, CSV)]:
        raise ValueError("Evidence summaries did not regenerate byte-identically")
    print(f"Verified {len(expected_maps)} GGUFs, {len(data['request_visits'])} SSE visits, "
          f"{len(quality_ids)} TRAIN results and {len(data['preserved_sha256'])} preserved artifact hashes.")
    return 0


def verify_visits(data, design, rows, nominees, uniform, m3):
    stages = []
    seen = set()
    skipped = {row["map_id"] for entries in rows.values() for row in entries if row["status"] == "skipped"}
    for index, choices, order in base.schedule(design):
        stages.append(f"r{index}-uniform-before")
        for arm in order:
            map_id = choices[arm]
            if map_id not in seen and map_id not in skipped:
                stages.append(base.visit_label(map_id))
                seen.add(map_id)
        stages.append(f"r{index}-uniform-after")
    if any(nominees.values()):
        stages += ["confirm-uniform-before", *(study.confirm_label(key) for key in dict.fromkeys(nominees.values()) if key),
                   "confirm-uniform-after"]
    invalid = data["invalid_visits"]
    if set(stages) != set(data["request_visits"]) | set(invalid) or set(invalid) & set(data["request_visits"]):
        raise ValueError("SSE visits do not match the frozen and confirmed schedule")
    if invalid:
        packs_by_label = {label: packed for map_id, packed in data["verified_maps"].items()
                          for label in (base.visit_label(map_id), study.confirm_label(map_id))}
        for label in invalid:
            verify_invalid_visit(data, label, packs_by_label[label])
    server = server_settings(m3["commands"][m3["request_visits"]["uniform-1"]["command_id"]])
    ordered = []
    for label in stages:
        if label in data["invalid_visits"]:
            continue
        command_id = data["request_visits"][label]["command_id"]
        command = data["commands"][command_id]
        if server_settings(command) != server:
            raise ValueError(f"llama-server settings differ at {label}")
        if "-uniform-" in label:
            study.receipts(data, uniform, label, smaller=False)
        ordered.append(command)
    if [item["command_id"] for item in ordered] != sorted(item["command_id"] for item in ordered):
        raise ValueError("The performed visits do not follow the frozen interleaving")
    freeze = datetime.fromisoformat(data["frozen_at"])
    for index, command in enumerate(data["commands"]):
        if (read(study.RAW / "commands" / f"{index:06}.json") != command
                or any(Path(arg).name in ("wiki.test.raw", "ref_test.kld") for arg in command["argv"])):
            raise ValueError(f"Unexpected command provenance or inputs at {index}")
        if Path(command["argv"][0]).name not in ("llama-quantize.exe", "llama-perplexity.exe") or not command["job_key"]:
            continue
        start, finish = (datetime.fromisoformat(command[key]) for key in ("started_at", "finished_at"))
        if start < freeze or any(start < datetime.fromisoformat(visit["finished_at"]) and
                                 datetime.fromisoformat(visit["started_at"]) < finish for visit in ordered):
            raise ValueError("Packing or scoring preceded the freeze or overlapped a timing visit")
    for state in data["execution_state"]:
        if state.get("started_at") and not state.get("restored"):
            raise ValueError("The wakefulness request was not restored")


def verify_invalid_visit(data, label, packed):
    prompts = data["frozen_prompt_token_ids"]
    key = request_key(data["inputs"], packed, label, prompts, scope_for(data))
    commands = [command for command in data["commands"] if command["job_key"] == key]
    if len(commands) != 2:
        raise ValueError(f"Invalid visit {label} does not have two documented attempts")
    for command in commands:
        index = command["command_id"]
        rejected = read(study.RAW / "records" / f"{key}-invalid-{index}.json")
        if rejected["command_id"] != index:
            raise ValueError(f"Invalid visit {label} has the wrong receipt ID")
        try:
            parse_visit(command, packed, prompts)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            if str(error) != rejected["reason"]:
                raise ValueError(f"Invalid visit {label} has a mismatched rejection reason") from error
        else:
            if not rejected["reason"].startswith("Windows sleep/resume during command: "):
                raise ValueError(f"Visit {label} replayed as valid")
