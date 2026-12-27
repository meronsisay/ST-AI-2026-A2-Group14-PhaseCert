"""Export and replay the P6 development follow-up evidence."""

from datetime import datetime
from pathlib import Path

from .p6_followup import (ARMS, EVIDENCE, M3, METRICS, NAME, PATH, RAW, ROOT, SIGNED, WORKLOADS,
                          comparison, fingerprint, freeze_design, kl_args, load_config, measured_rows, pilot,
                          read, schedule, scoring_ids, sha256, source_hashes, validate_map, value, visit_label)
from .m2_summary import atomic_text, table, write_csv


def export(data):
    targets = data["frozen_targets"]
    report = ["# PhaseCert P6 follow-up", "", f"Run status **{data['status']}**. P6 **{data['p6']}**.", "",
              "## Frozen development protocol", "",
              "Source runs/manifests/m3.json, fields frozen_targets and request_protocol. "
              "The commit cap uses the signed-off block study's post-exit observation rule.", "",
              f"Packed file cap {targets['packed_file_bytes_cap']:,} B. Peak commit cap {targets['peak_commit_bytes']:,} B. "
              f"TRAIN KL limit {targets['train_kl']:.6f}. Historical numeric limits are unchanged.", "",
              *table(("Workload", "TTFT limit, ms", "TPOT limit, ms/token"),
                     ((f"{work} ({tokens} tokens)", *(targets["latency"][work][metric] for metric in METRICS))
                      for work, tokens in WORKLOADS.items())), "",
              "The Windows AMD Ryzen 7 8840HS and llama.cpp b12900 ran eight threads, CPU-only, no mmap, "
              "batch/microbatch 2048/512, one slot, context 1280, and 64 greedy tokens per request. "
              "Each fresh server had two warm-ups and four measured requests per workload. "
              "TTFT is client POST to first streamed token. TPOT is first-to-last arrival time divided by "
              "63 token intervals. Each criterion uses a per-visit mean. Same-prompt spread above 20% "
              "fails repeatability. Invalid instrumentation, power, or sleep receipts get one retry. "
              "Valid slow samples are retained. Uniform-control drift over 10% is flagged.", "",
              "## Start and reference", ""]
    if data.get("archived_controls"):
        rows = []
        for name, group in data["archived_controls"].items():
            for (label, visit), cmd in zip(group["visits"].items(), group["verdict"]["timing_command_ids"]):
                rows.append((name, group["pack"]["map_sha256"][:12], label, cmd,
                    *(f"{value(visit,w,m):.5f}" for w in WORKLOADS for m in METRICS),
                    visit["post_exit_peak_commit_bytes"], group["train"]["mean_kl"]["mean"], group["train"]["ppl_q"]["mean"]))
        report += table(("Role", "Map", "Visit", "Signed-off command", "Short TTFT", "Short TPOT",
                         "Long TTFT", "Long TPOT", "Peak commit B", "TRAIN KL", "TRAIN PPL"), rows)
    report += ["", "## Development repair comparison", ""]
    design = data.get("design", {})
    detected = design.get("starting_scenario", {})
    if driver := detected.get("driver"):
        violations = ", ".join(f"{100*excess:+.2f}%" for excess in driver["proportional_violations"])
        report.append(f"Repeatable driver **{driver['workload']} {driver['metric']}** ({violations}).")
    elif detected:
        report.append("Both start visits met all limits." if detected["start_passes"] else
                      "The start did not establish a repeatable violation.")
    if pool := design.get("pool"):
        report += ["", f"Frozen pool {len(pool)} maps. Legal counts before the per-stratum cap "
                   f"{design['legal_counts_by_stratum']}. The heuristic sums the M2 prefill proxy over the "
                   "seven matrices in each changed block. The old depth groups share matrix-type estimates. "
                   "The score provides an ordering and cannot resolve block placement within the same format changes."]
    details = []
    if result := data.get("comparison"):
        body, details = comparison_tables(data, result)
        report += ["", *table(("Arm", "Evaluations", "Probes", "Maps in order", "Feasible",
                                "Closest latency map", "Margins S TTFT, S TPOT, L TTFT, L TPOT",
                                "Closest TRAIN KL / PPL"), body), "",
                   f"Physical candidate visits {result['unique_candidate_visits']}. Shared uniform visits "
                   f"{result['shared_uniform_visits']}. Timing overlap {len(result['overlap'])}. "
                   f"Guidance changed which maps were tried: {result['set_changed']}. "
                   "Positive latency margins are below the cap."]
        steps = data["steps"]
        rounds = sum(window["wall_seconds"] for key, step in steps.items() if key.startswith("round-")
                     for window in step["windows"])
        scoring = sum(window["wall_seconds"] for key, step in steps.items() if key.startswith("train-")
                      for window in step["windows"])
        report.append(f"Shared packing and timing windows {rounds:.2f} s. TRAIN scoring windows {scoring:.2f} s.")
    if data.get("blocker"):
        report += ["", f"Blocker **{data['blocker']}**."]
    report += ["", "## Held-out gate", "",
               "No frozen held-out timing workloads or acceptance protocol were found in the checkout. "
               "No reserved timing or quality inputs were accessed. P6 remains pending.", ""]
    atomic_text(EVIDENCE / f"{NAME}.md", "\n".join(report))
    if details:
        write_csv(EVIDENCE / f"{NAME}-comparison.csv", details, ())


def comparison_tables(data, comparison_result):
    body, details = [], []
    for arm in ARMS:
        row = comparison_result["arms"][arm]
        tried = row["evaluations"]
        best = next((item for item in tried if item["map_id"] == row["closest_latency_map_id"]), None)
        margin = ", ".join(f"{best['margins'][w][m]:+.3f}" for w in WORKLOADS for m in METRICS) if best else "n/r"
        quality = (f"{best['train']['mean_kl']['mean']:.6f} / {best['train']['ppl_q']['mean']:.6f}"
                   if best and best["train"] else "n/r")
        body.append((arm, len(tried), row["probes"], ", ".join(item["map_id"][:12] for item in tried),
                     len(row["passing_map_ids"]), best["map_id"][:12] if best else "n/r", margin, quality))
        for item in tried:
            details.append({"arm": arm, "position": item["position"], "map_id": item["map_id"],
                "stratum": item["stratum"], "packed_bytes": item["actual_packed_bytes"],
                "peak_commit_bytes": item["peak_commit_bytes"],
                **{f"{w}_{m}": item["latency"][w][m] for w in WORKLOADS for m in METRICS},
                **{f"{w}_{m}_margin": item["margins"][w][m] for w in WORKLOADS for m in METRICS},
                "timing_command_id": item["timing_command_id"], "quality_command_id": item["quality_command_id"],
                "uniform_before_command_id": data["request_visits"][f"r{item['physical_round']}-uniform-before"]["command_id"],
                "uniform_after_command_id": data["request_visits"][f"r{item['physical_round']}-uniform-after"]["command_id"],
                "train_kl": item["train"]["mean_kl"]["mean"] if item["train"] else None,
                "train_ppl": item["train"]["ppl_q"]["mean"] if item["train"] else None,
                "reused": item["reused"], "drift_flag_count": len(item["drift_flags"]),
                "eligible": item["eligible"], "reasons": " / ".join(item["reasons"])})
    return body, details


def server_settings(command):
    argv = command["argv"].copy()
    for option in ("-m", "--port", "--slot-save-path"):
        argv[argv.index(option) + 1] = "<visit>"
    return argv


def verify_order(data, signed, m3, design):
    expected = server_settings(m3["commands"][m3["request_visits"]["uniform-1"]["command_id"]])
    seen = set()
    labels = []
    for index, choices, order in schedule(design):
        labels.append(f"r{index}-uniform-before")
        for arm in order:
            chosen = choices[arm]
            if chosen not in seen:
                labels.append(visit_label(chosen))
                seen.add(chosen)
        labels.append(f"r{index}-uniform-after")
    for archive, visits in ((m3, ("uniform-1", "uniform-2")),
                            (signed, ("uniform-1", "uniform-2", "candidate-1-1", "candidate-1-2")),
                            (data, labels)):
        for label in visits:
            command = archive["commands"][archive["request_visits"][label]["command_id"]]
            if server_settings(command) != expected:
                raise ValueError(f"Server argv differs from M3 at {label}")
    commands = [data["commands"][data["request_visits"][label]["command_id"]] for label in labels]
    if commands != sorted(commands, key=lambda item: item["command_id"]):
        raise ValueError("The executed timing order differs from the frozen schedule")
    frozen = datetime.fromisoformat(data["frozen_at"])
    for command in data["commands"]:
        if Path(command["argv"][0]).name not in ("llama-quantize.exe", "llama-perplexity.exe") or not command["job_key"]:
            continue
        start, finish = (datetime.fromisoformat(command[key]) for key in ("started_at", "finished_at"))
        if start < frozen or any(start < datetime.fromisoformat(visit["finished_at"]) and
                                 datetime.fromisoformat(visit["started_at"]) < finish for visit in commands):
            raise ValueError("Heavy work overlapped timing or preceded the protocol freeze")


def verify():
    data, signed, m3 = read(PATH), read(SIGNED), read(M3)
    config = load_config(ROOT / "configs/phasecert.blocks.json")
    model = ROOT / config["model"]["path"]
    targets = {**m3["frozen_targets"], "commit_observation": "post_exit_lifetime_max"}
    if (data["status"] != "complete" or data["p6"] != "pending" or data["frozen_targets"] != targets
            or data["preserved_sha256"] != source_hashes(signed) or data["inputs"] != signed["inputs"]
            or data["config"] != config or sha256(model) != data["inputs"]["model_sha256"]):
        raise ValueError("Finished run, caps, provenance or preserved evidence differ")
    for index, command in enumerate(data["commands"]):
        if (read(RAW / "commands" / f"{index:06}.json") != command
                or any(Path(arg).name in ("wiki.test.raw", "ref_test.kld") for arg in command["argv"])):
            raise ValueError(f"Unexpected command provenance or input at {index}")
    controls = pilot(signed, m3, model)
    design = freeze_design(data, signed, m3, controls)
    if (design != data["design"] or fingerprint(design) != data["design_sha256"]
            or design != read(RAW / "frozen-development.json") or controls != data["archived_controls"]):
        raise ValueError("Archived controls or frozen design do not replay")
    expected_visits, expected_maps = set(), set()
    for index, choices, _ in schedule(design):
        expected_maps.update(choices.values())
        expected_visits.update({f"r{index}-uniform-before", f"r{index}-uniform-after",
                                *(visit_label(key) for key in choices.values())})
    if set(data["request_visits"]) != expected_visits or set(data["verified_maps"]) != expected_maps:
        raise ValueError("Candidate and visit counts differ from the frozen schedule")
    verify_order(data, signed, m3, design)
    sizes = {row["map_id"]: row["encoded_file_bytes"] for row in design["pool"]}
    for map_id, packed in data["verified_maps"].items():
        result = validate_map(data, model, map_id, packed, {visit_label(map_id): True}, mode="memory")
        if result["packed_file_bytes"] != sizes[map_id]:
            raise ValueError("Measured pack differs from frozen byte accounting")
    rows = measured_rows(data, design, controls["uniform"]["pack"])
    quality_ids = scoring_ids(rows, targets)
    if set(quality_ids) != set(data["measured_quality"]):
        raise ValueError("TRAIN scoring differs from the frozen rule")
    replayed = {map_id: validate_map(data, model, map_id, data["verified_maps"][map_id],
                {visit_label(map_id): True}, mode="repair", quality_args=lambda path: kl_args(data, path))
                for map_id in quality_ids}
    eligible = sorted((row for row in replayed.values() if row["eligible"]),
                      key=lambda row: (row["measured_train_kl"], row["map_id"]))
    if (list(replayed.values()) != data["finalization"] or comparison(rows, data, replayed) != data["comparison"]
            or data["final_selection"] != next(iter(eligible), None)
            or data["candidate_map_ids_for_protocol_freeze"] != [item["map_id"] for item in eligible]):
        raise ValueError("Saved P6 selection or comparison differs from raw evidence")
    for state in data["execution_state"]:
        if state.get("started_at") and not state.get("restored"):
            raise ValueError("A wakefulness request was not restored")
    files = [EVIDENCE / f"{NAME}.md", EVIDENCE / f"{NAME}-comparison.csv"]
    before = [sha256(path) for path in files]
    export(data)
    if before != [sha256(path) for path in files]:
        raise ValueError("P6 evidence did not regenerate byte-identically")
    print(f"Verified {len(expected_maps)} GGUFs, {len(expected_visits)} new SSE visits, "
          f"{len(quality_ids)} new TRAIN results and the preserved evidence.")
    return 0
