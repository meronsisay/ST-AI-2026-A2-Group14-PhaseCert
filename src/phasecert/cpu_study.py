"""Inspect and benchmark PhaseCert's deterministic allocation from saved profiles."""

import argparse
from collections import Counter
from math import isfinite
from shutil import disk_usage
from statistics import median
from time import perf_counter_ns

import pyarrow.parquet as pq
import scipy

from . import ram_pilot as pilot
from .calibration_cost import historical
from .config import ROOT
from .cpu_calibration import PATH as DRAW, SEED, TEXT_BYTES, draw_source
from .cpu_calibration_eval import losses, solve
from .cpu_calibration_report import measured_windows
from .cpu_feasibility import PATH as FEASIBILITY
from .cpu_quality import INPUTS
from .m2 import decode_kl
from .m2_protocol import check_command, fingerprint, read
from .m3_search import file_bytes, predicted_kl
from .manifest import sha256, write_json

RAW = ROOT / "runs/raw/cpu-study"
EVIDENCE = ROOT / "runs/evidence/cpu-study-feasibility.json"
SEEDS = tuple(range(SEED, SEED + 6))


def original_and_new(signed, draw):
    historical(signed)
    archive = {key: row["metrics"]["mean_kl"]["mean"] for key, row in signed["profiles"].items()}
    base = signed["profile_baseline"]["metrics"]["mean_kl"]["mean"]
    units = signed["config"]["units"]
    new_ref = draw["draw_reference"]["measurement"]["sha256"]
    new_base = draw["draw_baseline"]["measurement"]["metrics"]["mean_kl"]["mean"]
    profiles = {}
    for label, row in draw["draw_profiles"].items():
        command = draw["commands"][row["command_id"]]
        metrics = decode_kl(check_command(command))
        if (row["reference_sha256"] != new_ref or row["pack_sha256"] != signed["profiles"][label]["pack"]["sha256"]
                or metrics != row["measurement"]["metrics"]):
            raise ValueError(f"Saved draw profile {label} changed or uses different inputs")
        profiles[label] = metrics["mean_kl"]["mean"]
    baseline = draw["draw_baseline"]
    if (baseline["reference_sha256"] != new_ref
            or baseline["pack_sha256"] != signed["uniform_packs"]["q8_0"]["sha256"]
            or decode_kl(check_command(draw["commands"][baseline["command_id"]])) != baseline["measurement"]["metrics"]):
        raise ValueError("Sample-specific Q8_0 baseline did not replay")
    fresh_loss = losses(profiles, new_base, units)
    if profiles.keys() != archive.keys() or fresh_loss != draw["draw_losses"]:
        raise ValueError("Cached draw is incomplete or its established loss table differs")
    return {"fixed-prefix": (losses(archive, base, units), base), str(SEED): (fresh_loss, new_base)}


def time_allocations(signed, cases, repeats):
    result = {}
    for name, (loss, base) in cases.items():
        attempted = []
        for reduction in signed["plan"]["packed_budget_reductions_bytes"]:
            attempted.append(signed["frozen_targets"]["packed_file_bytes_cap"]-reduction)
        durations, first_mix, first_solve = [], [], []
        for _ in range(repeats):
            start = perf_counter_ns()
            for budget in attempted:
                assignment = solve(signed, loss, budget)
                if budget == attempted[0]:
                    first_solve.append((perf_counter_ns()-start)/1e6)
                if len(set(assignment.values())) >= 2:
                    break
            else:
                raise ValueError("No mixed optimizer proposal at the archived budgets")
            durations.append((perf_counter_ns()-start)/1e6)
            first_mix.append(fingerprint(assignment))
        if len(set(first_mix)) != 1:
            raise ValueError(f"Optimizer output changed across repeats on {name}")
        result[name] = {"timing_repeats": repeats, "assignment_sha256": first_mix[0], "budget_bytes": budget,
                        "formats": dict(Counter(assignment.values())), "single_milp_ms": first_solve,
                        "first_mixed_proposal_ms": durations, "median_proposal_ms": median(durations),
                        "predicted_train_kl": predicted_kl(assignment, loss, base),
                        "predicted_file_bytes": file_bytes(assignment, signed["encoded_block_bytes"],
                                                          signed["fixed_tensor_bytes"], signed["gguf_non_tensor_bytes"])}
    return result


def sample_plan(signed, draw):
    parquet = ROOT / "data/wikitext" / signed["config"]["quality"]["train"]["parquet"]
    if sha256(parquet) != draw["draw"]["parquet_sha256"]:
        raise ValueError("TRAIN parquet changed")
    rows = pq.read_table(parquet, columns=["text"])["text"].to_pylist()
    result = {}
    for seed in SEEDS:
        _, _, row, offset, _ = draw_source(rows, seed)
        result[str(seed)] = {"train_row": row, "start_byte": offset, "maximum_input_bytes": TEXT_BYTES}
    if result[str(SEED)]["train_row"] != draw["draw"]["source_row"]:
        raise ValueError("Saved randomized draw did not reproduce")
    offsets = sorted(item["start_byte"] for item in result.values())
    if any(right-left < TEXT_BYTES for left, right in zip(offsets, offsets[1:])):
        raise ValueError("Predeclared byte ranges overlap")
    return result


def evaluation_key(artifact_sha, input_sha, model_evaluator, arguments):
    return fingerprint({"artifact_sha256": artifact_sha, "input_sha256": input_sha,
                        "runtime": model_evaluator, "scoring_arguments": arguments})


def replay_heldout(prior, draw):
    spec = read(INPUTS)
    pack = prior["activation_pack"]
    if pack["sha256"] != draw["activation_pack"]["sha256"]:
        raise ValueError("The two activation artifacts are not byte-identical")
    result, models_verified = {}, set()
    for task, measurements in draw["activation_heldout"].items():
        rows = [measurements[label] for label in ("activation_original", "activation_new_draw")]
        commands = [draw["commands"][row["command_id"]] for row in rows]
        input_path = ROOT/spec["datasets"][task]["path"]
        for command in commands:
            model = command["argv"][2]
            if model not in models_verified:
                if sha256(model) != pack["sha256"]:
                    raise ValueError("Held-out artifact changed")
                models_verified.add(model)
        if sha256(input_path) != spec["datasets"][task]["sha256"]:
            raise ValueError("Held-out input or artifact changed")
        for command in commands:
            check_command(command)
        args = [command["argv"][3:] for command in commands]
        if args[0] != args[1] or rows[0]["measurement"] != rows[1]["measurement"]:
            raise ValueError(f"Two held-out cache-equivalence receipts differ for {task}")
        result[task] = {"reused_inputs_key": evaluation_key(pack["sha256"], spec["datasets"][task]["sha256"],
                        draw["inputs"]["runtime_archive_sha256"], args[0]),
                        "command_ids": [row["command_id"] for row in rows], "saved_scores_equal": True,
                        "maximum_pilot_wall_seconds": max(command["wall_seconds"] for command in commands)}
    return result


def plan_cost(signed, draw, replay):
    size = sum(profile["pack"]["total_file_bytes"] for profile in signed["profiles"].values())
    free = disk_usage(ROOT).free
    materialize_seconds = sum(p["cache"]["seconds"]
                              for p in draw["original_seed_replay"]["pack_bytes_and_raw_scores"].values())
    original_probe = sum(p["receipt"]["measurement"]["cost"]["command_wall_s"]
                         for p in draw["original_seed_replay"]["fresh_checks"].values())
    prepare = sum(w["wall_seconds"] for w in draw["stages"]["prepare"] if w["status"] == "complete")
    work = sum(w["wall_seconds"] for w in measured_windows(draw, draw["stages"]["draw"]))
    repeat_hours = (prepare + work-original_probe)/3600
    one_pass = materialize_seconds/3600
    per_draw = repeat_hours-one_pass
    # Extrapolate the full pilot wall, including startup, as a planning allowance.
    heldout_seconds = sum(row["maximum_pilot_wall_seconds"]*(16/4 if task in ("wikitext2", "c4") else 128/6)
                          for task, row in replay.items())
    if not isfinite(heldout_seconds):
        raise ValueError("Invalid held-out timing estimate")
    return {"free_bytes": free, "flat_84_profile_bytes": size, "flat_cache_shortfall_bytes": max(0, size-free),
            "observed_materialization_seconds": materialize_seconds, "estimated_single_draw_hours": repeat_hours,
            "profile_major_estimated_hours": {str(n): n*per_draw+one_pass for n in (3,4,5)},
            "heldout_16_chunks_128_items_seconds_per_distinct_gguf": heldout_seconds}


def run(repeats):
    signed, draw, prior = read(pilot.SIGNOFF), read(DRAW), read(FEASIBILITY)
    if draw["archived_signoff_sha256"] != sha256(pilot.SIGNOFF) or draw["plan"]["source_feasibility_sha256"] != sha256(FEASIBILITY):
        raise ValueError("Saved draw provenance differs")
    cases = original_and_new(signed, draw)
    times = time_allocations(signed, cases, repeats)
    expected = {"fixed-prefix": signed["final_selection"]["map_id"],
                str(SEED): draw["phase_attempts"][draw["phase_selection"]]["map_sha256"]}
    if any(result["assignment_sha256"] != expected[name] for name, result in times.items()):
        raise ValueError("Optimizer replay differs from the recorded selected map")
    heldout = replay_heldout(prior, draw)
    receipt = {"optimizer": "SciPy/HiGHS MILP", "scipy_version": scipy.__version__, "machine": signed["machine"],
               "optimization_replicates_are_independent": False, "optimizer_only": times, "calibration_plan": sample_plan(signed, draw),
               "deterministic_evaluation_equivalence": heldout, "cost": plan_cost(signed, draw, heldout),
               "exact_two_sided_p_floors": {str(n): 2/(2**n) for n in (4,5,6)},
               "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in (pilot.SIGNOFF, DRAW, FEASIBILITY, INPUTS)}}
    write_json(EVIDENCE, receipt)
    for label, value in times.items():
        print(f"{label}: {repeats} timing repeats, median {value['median_proposal_ms']:.2f} ms to mixed proposal, "
              f"map {value['assignment_sha256'][:12]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats-per-saved-case", type=int, default=15)
    args = parser.parse_args()
    if args.repeats_per_saved_case <= 0:
        parser.error("The timing repeat count must be positive")
    run(args.repeats_per_saved_case)


if __name__ == "__main__":
    main()
