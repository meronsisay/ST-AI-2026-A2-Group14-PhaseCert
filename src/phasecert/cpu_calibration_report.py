"""Render and verify the shared-cache calibration draw and independent RAM receipts."""

import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import ram_pilot as pilot
from .calibration_cost import cost
from .config import ROOT
from .cpu_calibration import PATH, RAW
from .cpu_calibration_eval import solve
from .cpu_feasibility import PATH as FEASIBILITY
from .cpu_quality import DATASETS, INPUTS, parse_choice, parse_ppl
from .cpu_repair_smoke import decision
from .m2 import decode_kl
from .m2_protocol import check_command, read
from .m2_summary import atomic_text, table, write_csv
from .manifest import sha256
from .pack import verify as verify_gguf

REPORT = ROOT / "runs/evidence/cpu-calibration-draw.md"
COSTS = ROOT / "runs/evidence/cpu-calibration-draw-costs.csv"
BACKEND = ROOT / "runs/raw/cpu-feasibility/quant-backend"


def receipt(data, index):
    command = data["commands"][index]
    if command != read(RAW / "commands" / f"{index:06}.json"):
        raise ValueError(f"Raw command receipt {index} differs from the snapshot")
    return command


def verify(data, signed, prior):
    if data["archived_signoff_sha256"] != sha256(pilot.SIGNOFF) or sha256(FEASIBILITY) != data["plan"]["source_feasibility_sha256"]:
        raise ValueError("Prior signed-off and feasibility artifacts changed")
    new_ref = data["draw_reference"]["measurement"]
    for record in (data["draw"], new_ref):
        if sha256(ROOT/record["path"]) != record["sha256"]:
            raise ValueError("Saved calibration text or reference changed")
    check_command(receipt(data, data["draw_reference"]["command_id"]))
    proofs = data.get("original_seed_replay", {}).get("pack_bytes_and_raw_scores", {})
    scores = data.get("draw_profiles", {})
    for label, result in scores.items():
        old = signed["profiles"][label]
        proof = proofs[label]
        if (proof["sha256"] != old["pack"]["sha256"] or proof["sha256"] != result["pack_sha256"] or proof["metrics"] != old["metrics"]
                or proof["original_command_id"] != old["record"]["command_id"]):
            raise ValueError(f"Archived GGUF or source score differs at {label}")
    kl = [*scores.values(), *(row["receipt"] for row in data.get("original_seed_replay", {}).get("fresh_checks", {}).values())]
    kl += [data[name] for name in ("draw_baseline", "activation_train_quality") if name in data]
    kl += [row["quality"] for row in data.get("phase_attempts", {}).values() if "quality" in row]
    ref_hashes = {str(ROOT/r["path"]): r["sha256"] for r in (new_ref, signed["references"]["train"])}
    for record in kl:
        cmd = receipt(data, record["command_id"])
        logs = check_command(cmd)
        ref = cmd["argv"][cmd["argv"].index("--kl-divergence-base")+1]
        if ({"metrics": decode_kl(logs), "cost": cost(cmd, logs)} != record["measurement"]
                or ref_hashes[ref] != record["reference_sha256"]):
            raise ValueError(f"KL result or reference did not replay for {record['command_id']}")
    if data.get("phase_selection"):
        row = data["phase_attempts"][data["phase_selection"]]
        expected = solve(signed, data["draw_losses"], row["packed_budget_bytes"])
        visit = data["visits"][data["phase_selection"]]
        if (expected != row["unit_map"] or not decision(visit, pilot.CAP)[0]
                or visit["gguf_sha256"] != row["pack"]["sha256"]
                or row["pack"]["total_file_bytes"] > row["packed_budget_bytes"]):
            raise ValueError("New PhaseCert solve or actual acceptance did not replay")
    packed = {r["sha256"]: r for r in signed["uniform_packs"].values()}
    for record in [*(r["pack"] for r in data.get("phase_attempts", {}).values() if "pack" in r),
                   *([data["activation_pack"]] if "activation_pack" in data else [])]:
        path = Path(record["path"])
        if sha256(path) != record["sha256"] or any(record[k] != v for k, v in verify_gguf(
                path, ROOT/signed["config"]["model"]["path"], record["unit_map"], signed["config"]).items()):
            raise ValueError("Saved new-draw GGUF failed hash or readback")
        packed[record["sha256"]] = record
    for label, row in data["visits"].items():
        commands = [receipt(data, index) for index in row["command_ids"]]
        saved = row.get("receipt")
        if saved:
            observed = pilot.visit_result(commands[-1], packed[row["gguf_sha256"]], data["frozen_prompt_token_ids"])
            if observed != saved["measurement"] or any(row[key] != value for key, value in observed.items()):
                raise ValueError(f"Saved deployment does not replay for {label}")
    ablation = data.get("ablation") or {}
    if ablation.get("status") == "complete":
        spec = data["ablation_definition"]
        if spec["draw_sha256"] != data["draw"]["sha256"] or spec["cap_bytes"] != pilot.CAP:
            raise ValueError("Paired ablation changed draw or RAM threshold")
        used_commands = set()
        for name, arm in ablation["arms"].items():
            if len(arm["considered"]) > spec["candidate_allowance_per_arm"]:
                raise ValueError("An arm exceeded its frozen candidate allowance")
            for attempt in arm["search_visits"]:
                row = data["visits"][attempt["visit"]]
                passed, reason = decision(row, pilot.CAP)
                if ((attempt["verifier_rejected"], attempt["rejection_reason"], attempt["observed_outcome"])
                        != (not passed, reason, row["status"])):
                    raise ValueError("Hard rejection differs from raw measurement")
                used_commands.update(row["command_ids"])
        for name, arm in ablation["arms"].items():
            if arm["returned"] is None:
                if arm["deployment_status"] != "no eligible output" or arm["deployment_visit"] is not None:
                    raise ValueError("Missing selection was promoted to a deployment")
                continue
            if name == "hard_verified" and not any(x["candidate"] == arm["returned"] and not x["verifier_rejected"]
                                                   for x in arm["search_visits"]):
                raise ValueError("Hard arm returned an artifact without a passing screen")
            row = data["visits"][arm["deployment_visit"]]
            if (row["status"] != arm["deployment_status"] or used_commands.intersection(row["command_ids"])
                    or row["gguf_sha256"] != spec["candidates"][arm["returned"]]["gguf_sha256"]):
                raise ValueError("Paired deployment is not an independent receipt of the selected artifact")
            used_commands.update(row["command_ids"])
    specs = read(INPUTS)
    if sha256(INPUTS) != prior["heldout_inputs"]["sha256"]:
        raise ValueError("Held-out evaluation inputs changed")
    for task, rows in data.get("activation_heldout", {}).items():
        spec = specs["datasets"][task]
        if sha256(ROOT/spec["path"]) != spec["sha256"]:
            raise ValueError(f"Held-out task payload changed for {task}")
        ids = None
        if "items" not in spec:
            import json
            cmd = next(c for c in data["commands"] if f"heldout-tokenize-{task}.stdout" in c["stdout"])
            logs = check_command(receipt(data, cmd["command_id"]))
            ids = json.loads(logs[0].strip())
        for result in rows.values():
            out, err = check_command(receipt(data, result["command_id"]))
            raw = parse_choice(out, spec["items"]) if "items" in spec else parse_ppl(out+"\n"+err, ids)
            if raw != result["measurement"]:
                raise ValueError(f"Held-out {task} result did not replay")


def score_cell(record):
    if record is None:
        return "n/r"
    value = record["measurement"]
    result = f"{value['ppl']:.4f}" if "ppl" in value else f"{value['correct']}/{len(value['items'])}"
    return f"{result} ({record['command_id']:06})"


def cost_rows(data):
    proof = data.get("original_seed_replay", {}).get("pack_bytes_and_raw_scores", {})
    measured = data.get("draw_profiles", {})
    for old in data.get("archived_costs", []):
        label = old["profile"]
        result = measured.get(label)
        cache = proof.get(label, {}).get("cache", {})
        row = {"profile": label, "original_pack_command": old["pack_command"], "original_kl_command": old["kl_command"],
               "original_packer_s": old["packer_process_s"], "original_pack_total_s": old["packing_readback_hash_wall_s"],
               "original_kl_s": old["command_wall_s"], "original_setup_s": old["setup_through_model_load_s"],
               "original_decode_wall_first_batch_scaled_s": old["first_batch_scaled_decode_estimate_s"],
               "cache_origin": cache.get("origin"),
               "shared_cache_materialization_s": cache.get("seconds") if cache.get("origin") != "verified file hit" else None,
               "draw_kl_command": result["command_id"] if result else None}
        obs = result["measurement"]["cost"] if result else {}
        for name in ("command_wall_s", "setup_through_model_load_s", "native_prompt_eval_s", "other_post_setup_s",
                     "scoring_plus_reference_io_15_observed_chunks_s"):
            row[name] = obs.get(name)
        partial = obs.get("scoring_plus_reference_io_15_observed_chunks_s")
        if partial is not None:
            arrivals = [seconds for _, seconds in obs["chunk_observations"]]
            gaps = sum(arrivals[i] - arrivals[i-1] for i in range(4, 20, 4))
            row["estimated_decode_batch_wall_s"] = obs["first_decode_batch_s"] + gaps - 4*partial/15
            row["estimated_scoring_plus_reference_io_20_chunks_s"] = partial*20/15
        else:
            row["estimated_decode_batch_wall_s"] = row["estimated_scoring_plus_reference_io_20_chunks_s"] = None
        yield row


def stat(rows, key):
    return f"{sum(values):.2f} ({len(values)})" if (values := [r[key] for r in rows if r.get(key) is not None]) else "n/r"


def measured_windows(data, windows):
    completed = [c["finished_at"] for c in data["commands"] if "finished_at" in c]
    for index, window in enumerate(windows):
        if "wall_seconds" in window or index == len(windows)-1:
            yield window
            continue
        start, next_start = window["started_at"], windows[index+1]["started_at"]
        end = max((stamp for stamp in completed if start <= stamp < next_start), default=start)
        yield {**window, "status": "interrupted, through last finished command",
               "wall_seconds": (datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()}


def render(data, prior, rows):
    done = len(data.get("draw_profiles", {}))
    replay = data.get("original_seed_replay", {})
    checks = [((key), r["receipt"]["command_id"], *(r["mean_absolute_error"][metric] for metric in data["plan"]["tolerance"]))
              for key, r in replay.get("fresh_checks", {}).items()]
    totals = [("Archived quantizer commands", "original_packer_s"), ("Archived packing, readback and hash", "original_pack_total_s"),
              ("Archived KL commands", "original_kl_s"), ("Archived KL startup through model loading", "original_setup_s"),
              ("Archived decode-wall estimate from first batch", "original_decode_wall_first_batch_scaled_s"),
              ("Cache materialization, hash and readback", "shared_cache_materialization_s"),
              ("Draw KL subprocess wall", "command_wall_s"), ("Draw KL startup through model loading", "setup_through_model_load_s"),
              ("Draw native prompt evaluation counter", "native_prompt_eval_s"), ("Draw wall remainder after setup and native evaluation", "other_post_setup_s"),
              ("Draw scoring and reference I/O, 15 directly observed chunk intervals per command", "scoring_plus_reference_io_15_observed_chunks_s"),
              ("Draw decode-batch wall estimate", "estimated_decode_batch_wall_s"),
              ("Draw scoring and reference-I/O estimate for 20 chunks", "estimated_scoring_plus_reference_io_20_chunks_s")]
    lines = ["# Additional PhaseCert CPU calibration draw", "",
             f"**{done}/84** new profiles checkpointed. Seed **{data['plan']['seed']}**, WikiText-2 raw v1 TRAIN row "
             f"**{data['draw']['source_row']}**. The 20 token windows of length 512 do not exactly overlap the original windows. "
             "The reserved TEST inputs stayed sealed.", "",
             "The common working-set threshold is 1,600,000,000 bytes. Commit is logged separately. "
             "The common llama-server workload is unchanged.", "", "## Profiling and cache cost", "",
             "Two packing totals overlap. KL startup includes model load and setup. Native prompt evaluation is a runtime counter. "
             "The wall remainder includes scoring, reference I/O, and runtime overhead. The 15 directly observed chunk intervals "
             "have no intervening decode batch. The 20-chunk estimate scales their mean, and the decode-wall estimate subtracts "
             "that mean from cross-batch gaps and adds the timed first decode batch.", "",
             *table(("Component", "Total seconds (observations)"), [(label, stat(rows, key)) for label, key in totals]), "",
             "The cache uses verified source GGUF tensor ranges, a reconstructed directory, and the archived full-file SHA256. "
             "The key includes the FP16 checkpoint, precision map, packer binaries and options. A reusable profile need not "
             "occupy a full extra 1.9 GB on disk. File hits are counted in the hash checks and excluded from the measured "
             "materialization total. Model-dependent calibration outputs are scoped to their draw.", "",
             f"Reconstructed profile hashes compared with archived packs: **{len(replay.get('pack_bytes_and_raw_scores', {}))}**. "
             f"Original selected map replay: **{replay.get('selected_map_sha256', 'pending')}**.", "",
             *table(("Fresh old-draw probe", "Raw command", "Absolute KL difference", "Absolute PPL difference",
                     "Absolute same-top difference (pp)"), checks), "",
             f"Absolute replay tolerances are {data['plan']['tolerance']}. The archived raw scores account for all original profile inputs. "
             "The fresh validation probes quantify numerical agreement separately.", "", "## Held-out feasibility subsets", "",
             *table(("Task", "PhaseCert original", "Uniform Q5_K", "Activation original", "Activation new draw"),
                    [(task, *(score_cell(prior["heldout_quality"][task].get(label)) for label in ("phasecert","q5_k")),
                      *(score_cell(data.get("activation_heldout", {}).get(task, {}).get(label))
                        for label in ("activation_original", "activation_new_draw"))) for task in DATASETS]), "",
             "Cells give the subset score and zero-padded command ID. PhaseCert and Q5_K IDs refer to the previous feasibility run. "
             "Validation subsets and evaluator settings are unchanged.", "", "## Deployment and paired ablation", ""]
    allocations = []
    if selected := data.get("phase_selection"):
        row = data["phase_attempts"][selected]
        allocations.append(("PhaseCert", row["pack"], row["quality"]))
    if "activation_train_quality" in data:
        allocations.append(("Activation", data["activation_pack"], data["activation_train_quality"]))
    lines += [*table(("Allocation", "Map", "Format counts", "Packed bytes", "TRAIN KL", "TRAIN PPL", "TRAIN command"),
                    [(name, pack["map_sha256"][:12], dict(Counter(pack["unit_map"].values())), pack["total_file_bytes"],
                      quality["measurement"]["metrics"]["mean_kl"]["mean"], quality["measurement"]["metrics"]["ppl_q"]["mean"],
                      quality["command_id"]) for name, pack, quality in allocations]), ""]
    if len(allocations) == 2:
        difference = allocations[1][1]["total_file_bytes"] - allocations[0][1]["total_file_bytes"]
        lines += [f"The activation control keeps six Q4_K and 22 Q5_K blocks. Its packed size differs from the new "
                  f"PhaseCert allocation by {difference:+,} bytes (activation minus PhaseCert).", ""]
    lines += table(("Visit", "Status", "Peak working set B", "Peak commit B", "Working-set headroom B", "Raw commands"),
                   [(label, row["status"], row.get("peak_working_set_bytes", "n/r"), row.get("peak_commit_bytes", "n/r"),
                     row.get("working_set_headroom_bytes", "n/r"), row["command_ids"]) for label, row in data["visits"].items()])
    lines += ["", *table(("Arm", "Returned", "Deployment outcome", "Verifier rejections"),
                         [(arm, row.get("returned"), row.get("deployment_status", "pending"),
                           sum(v["verifier_rejected"] for v in row["search_visits"]))
                          for arm, row in (data.get("ablation") or {}).get("arms", {}).items()]), "", "## Stage wall time", ""]
    stages = {**data["stages"], **data.get("comparison_steps", {})}
    lines += table(("Stage", "Status", "Wall seconds"), [(label, current["status"], f"{current.get('wall_seconds',0):.2f}")
                                                        for label, history in stages.items() for current in measured_windows(data, history)])
    draw_windows = [w for w in measured_windows(data, data["stages"].get("draw", ())) if "wall_seconds" in w]
    prep = sum(w["wall_seconds"] for w in data["stages"].get("prepare", ()) if w["status"] == "complete")
    active = sum(w["wall_seconds"] for w in draw_windows)
    old_probes = sum(row["receipt"]["measurement"]["cost"]["command_wall_s"] for row in replay.get("fresh_checks", {}).values())
    if done == 84 and draw_windows and draw_windows[-1]["status"] == "complete":
        lines += ["", f"Recorded additional-draw work including reference preparation and original-draw probes: "
                  f"{(active+prep)/3600:.3f} h. Subtracting the original-draw probe subprocess wall yields "
                  f"{(active+prep-old_probes)/3600:.3f} h per future draw as a planning estimate. "
                  "This excludes held-out scoring, pause time, dependency setup, and unfinished work after the last recorded "
                  "command of an interrupted window."]
    backend = read(BACKEND/"receipt.json")
    fallback = read(BACKEND/"recovery/fetch.json")
    local = read(RAW/"backend-local-check.json")
    lines += ["", "## CPU backend status", "",
              f"Previous Windows setup outcome: {backend['blocker']}. Range transfer: {fallback['reason']}. "
              "CPU-only generation requires a complete compatible Torch wheel, a supported quantized loader, and the pinned vendor weights. "
              f"The local Windows and WSL audit found {local['compatible_complete_torch_wheels_found']} compatible complete Torch wheels. "
              f"The recovery cache holds {local['recovery_parts_8mib']} complete 8 MiB ranges. "
              "See `runs/raw/cpu-calibration-draw/backend-local-check.json`.", "",
              "Trial-count projection uses independent TRAIN draws. The local guideline calls for statistical evidence and gives "
              "no fixed independent-draw count. Repeated requests are nested observations. Use Wilcoxon and Win/Tie/Loss on "
              "paired deployment headroom and exact McNemar on classifiable paired OOM outcomes only after the full study.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data, signed, prior = read(PATH), read(pilot.SIGNOFF), read(FEASIBILITY)
    if args.verify:
        verify(data, signed, prior)
    costs = list(cost_rows(data))
    result = render(data, prior, costs)
    if args.verify:
        if result != REPORT.read_text(encoding="utf-8"):
            raise ValueError("Saved summary differs from receipts")
        if costs:
            with COSTS.open(encoding="utf-8", newline="") as stream:
                expected = [{key: str(value) if value is not None else "" for key, value in row.items()} for row in costs]
                if list(csv.DictReader(stream)) != expected:
                    raise ValueError("Saved cost CSV differs from the verified measurements")
        print(f"Verified {len(data.get('draw_profiles', {}))} draw profiles and {len(data['visits'])} deployment receipts.")
    else:
        atomic_text(REPORT, result)
        if costs:
            write_csv(COSTS, costs, ())


if __name__ == "__main__":
    main()
