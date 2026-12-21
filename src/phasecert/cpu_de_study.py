"""Run and verify the 30-seed CPU allocation study from saved TRAIN profiles."""

import argparse
import platform
from collections import Counter
from pathlib import Path
from statistics import fmean, median, stdev
from time import perf_counter

from filelock import FileLock

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_calibration import PATH as DRAW, SEED as DRAW_SEED
from .cpu_study import original_and_new
from .discrete_de import ARMS, CROSSOVER, FIXED_MUTATION, GENERATIONS, MAX_MUTATION, MIN_MUTATION, POPULATION, Problem, optimize
from .m2_protocol import fingerprint, read
from .manifest import machine_info, now, sha256, write_json
from .solver import solve_quality_only

NAME = "cpu-de-optimizer"
MANIFEST = ROOT / "runs/manifests" / f"{NAME}.json"
RAW = ROOT / "runs/raw" / NAME
SEEDS = tuple(range(1, 31))
INITIAL_BUDGET_INDEX = 1


def problem_for(signed, losses, budget):
    return Problem.from_tables(losses, signed["encoded_block_bytes"], signed["config"]["formats"],
                               signed["fixed_tensor_bytes"] + signed["gguf_non_tensor_bytes"], budget)


def inputs():
    sources = (pilot.SIGNOFF, DRAW, Path(__file__), Path(__file__).with_name("discrete_de.py"),
               Path(__file__).with_name("allocation_objective.py"), Path(__file__).with_name("solver.py"))
    digests = {path.relative_to(ROOT).as_posix(): sha256(path) for path in sources}
    signed, draw = read(pilot.SIGNOFF), read(DRAW)
    if draw["archived_signoff_sha256"] != digests[pilot.SIGNOFF.relative_to(ROOT).as_posix()]:
        raise ValueError("Saved calibration draw does not belong to the signed-off model")
    loss, baseline = original_and_new(signed, draw)[str(DRAW_SEED)]
    cap = draw["plan"]["packed_cap_bytes"]
    reductions = draw["plan"]["budget_reductions_bytes"]
    if (cap != signed["frozen_targets"]["packed_file_bytes_cap"] or
            reductions != signed["plan"]["packed_budget_reductions_bytes"] or draw["plan"]["working_set_cap_bytes"] != pilot.CAP):
        raise ValueError("Saved budgets or launch conditions do not match the CPU experiment")
    plan = {"calibration_seed": DRAW_SEED, "calibration_sha256": draw["draw"]["sha256"],
            "reference_sha256": draw["draw_reference"]["measurement"]["sha256"],
            "loss_table_sha256": fingerprint(loss), "baseline_train_kl": baseline,
            "packed_cap_bytes": cap-reductions[INITIAL_BUDGET_INDEX], "working_set_cap_bytes": pilot.CAP,
            "fixed_deployment_seed": SEEDS[0], "optimizer_seeds": list(SEEDS), "population": POPULATION,
            "generations": GENERATIONS, "crossover": CROSSOVER, "adaptive_mutation_range": [MIN_MUTATION, MAX_MUTATION],
            "fixed_mutation": FIXED_MUTATION, "arms": list(ARMS), "tie_integer_objective_units": 0, "alpha": 0.05,
            "deployment_status": "optimizer study only"}
    return signed, draw, loss, plan, digests


def exact_reference(signed, problem, loss):
    costs = {u: dict(zip(problem.formats, row)) for u, row in zip(problem.units, problem.costs)}
    certificate = {}
    start = perf_counter()
    assignment = solve_quality_only(costs, signed["encoded_block_bytes"], problem.fixed_bytes, problem.cap_bytes,
                                    certificate=certificate)
    seconds = perf_counter()-start
    if assignment is None:
        raise ValueError("Frozen study budget is infeasible")
    vector = problem.vector(assignment)
    objective = problem.objective(vector)
    size = problem.bytes(vector)
    if (certificate["status"] != 0 or certificate["relative_gap"] != 0 or size > problem.cap_bytes or
            abs(certificate["objective"]-objective) > 1e-6 or abs(certificate["dual_bound"]-objective) > 1e-6):
        raise ValueError("MILP result lacks a matching integer optimality certificate")
    return {"allocation": assignment, "map_sha256": fingerprint(assignment), "objective": objective,
            "encoded_bytes": size, "unrounded_delta_kl": sum(loss[u][f] for u, f in assignment.items()),
            "seconds": seconds, "certificate": certificate}


def paired_objectives(full, other):
    """Exact signed-rank sign flips with midranks for ties and zeros omitted."""
    if full.keys() != other.keys() or not full:
        raise ValueError("Paired comparisons require identical nonempty sets of optimizer seeds")
    differences = [full[seed]-other[seed] for seed in full]
    ranked = sorted((abs(delta), delta) for delta in differences if delta)
    tally = Counter({0: 1})
    weight = 0
    start = 0
    while start < len(ranked):
        stop = start + 1
        while stop < len(ranked) and ranked[stop][0] == ranked[start][0]:
            stop += 1
        doubled_rank = start + stop + 1
        for _, delta in ranked[start:stop]:
            weight += doubled_rank if delta > 0 else 0
            tally.update({score+doubled_rank: count for score, count in tally.items()})
        start = stop
    total_weight = len(ranked) * (len(ranked) + 1)
    observed = abs(2 * weight - total_weight)
    extreme = sum(count for score, count in tally.items() if abs(2*score-total_weight) >= observed)
    return {"pairs": len(differences), "nonzero_pairs": len(ranked),
            "wins": sum(d < 0 for d in differences), "ties": differences.count(0), "losses": sum(d > 0 for d in differences),
            "mean_paired_difference": fmean(differences), "median_paired_difference": median(differences),
            "p_exact_two_sided": extreme / (2 ** len(ranked))}


def summarize(rows):
    by_arm = {arm: {row["seed"]: row for row in rows if row["arm"] == arm} for arm in ARMS}
    arms, comparisons, unique = {}, {}, {}
    for arm, entries in by_arm.items():
        objectives = {seed: row["objective"] for seed, row in entries.items()}
        gaps = [row["objective_gap"] for row in entries.values()]
        seconds = [row["seconds"] for row in entries.values()]
        maps = Counter(row["map_sha256"] for row in entries.values())
        for digest, count in maps.items():
            unique.setdefault(digest, {})[arm] = count
        arms[arm] = {"run_count": len(entries), "distinct_maps": len(maps), "integer_gap_mean": fmean(gaps),
                     "integer_gap_sd": stdev(gaps), "integer_gap_best": min(gaps), "integer_gap_worst": max(gaps),
                     "exact_matches": gaps.count(0), "mean_seconds": fmean(seconds), "sd_seconds": stdev(seconds),
                     "total_seconds": sum(seconds), "total_evaluations": sum(row["fitness_evaluations"] for row in entries.values())}
        if arm != ARMS[0]:
            comparisons[arm] = paired_objectives({seed: row["objective"] for seed, row in by_arm[ARMS[0]].items()}, objectives)
    adjusted = 0
    for remaining, row in zip(range(len(comparisons), 0, -1), sorted(comparisons.values(), key=lambda x: x["p_exact_two_sided"])):
        adjusted = max(adjusted, min(1, remaining * row["p_exact_two_sided"]))
        row["p_holm"] = adjusted
    return {"arms": arms, "comparisons": comparisons, "unique_allocations": unique}


def verify_row(row, problem, reference, arm, seed):
    vector = problem.vector(row["allocation"])
    history = row["best_objective_history"]
    if (row["arm"] != arm or row["seed"] != seed or row["map_sha256"] != fingerprint(row["allocation"]) or
            row["objective"] != problem.objective(vector) or row["encoded_bytes"] != problem.bytes(vector) or
            row["encoded_bytes"] > problem.cap_bytes or row["objective_gap"] != row["objective"] - reference["objective"] or
            row["objective_gap"] < 0 or row["fitness_evaluations"] != POPULATION * (GENERATIONS+1) or
            len(history) != GENERATIONS+1 or history[-1] != row["objective"] or any(a < b for a, b in zip(history, history[1:]))):
        raise ValueError(f"Invalid optimizer evidence for {arm} seed {seed}")


def run(verify=False):
    start = perf_counter()
    signed, draw, loss, plan, digests = inputs()
    problem = problem_for(signed, loss, plan["packed_cap_bytes"])
    machine = machine_info()
    ac = machine.pop("ac_power")
    if any(signed["machine"][key] != value for key, value in machine.items()):
        raise ValueError("Optimizer timing machine differs from the verified CPU study")
    identity = {"plan": plan, "source_sha256": digests, "python": platform.python_version(),
                "machine": machine, "optimizer_threads": 1, "profiling_seconds_reused": sum(
                    row["measurement"]["cost"]["command_wall_s"] for row in draw["draw_profiles"].values())}
    input_seconds = perf_counter()-start
    if MANIFEST.exists():
        data = read(MANIFEST)
        if data["identity"] != identity:
            raise ValueError("Study inputs or allocator code changed since the saved run")
    elif verify:
        raise ValueError("No saved optimizer experiment")
    else:
        data = {"identity": identity, "started_at": now(), "status": "running", "verification_input_seconds": input_seconds,
                "ac_at_launch": ac, "milp": exact_reference(signed, problem, loss), "runs": {}}
        write_json(MANIFEST, data)
    reference = data["milp"]
    if verify:
        current = exact_reference(signed, problem, loss)
        if current["objective"] != reference["objective"] or current["allocation"] != reference["allocation"]:
            raise ValueError("Independent MILP replay disagrees with the saved reference")
    rows = []
    for seed in SEEDS:
        arms = data["runs"].setdefault(str(seed), {})
        for arm in ARMS:
            if arm not in arms and not verify:
                before = perf_counter()
                result = optimize(problem, seed, arm=arm)
                seconds = perf_counter()-before
                if result is None:
                    raise ValueError("Optimizer reported infeasibility for a certified feasible encoded cap")
                allocation = result["allocation"]
                result.update(seconds=seconds, map_sha256=fingerprint(allocation),
                              objective_gap=result["objective"]-reference["objective"],
                              unrounded_delta_kl=sum(loss[u][f] for u, f in allocation.items()),
                              encoded_feasible=True)
                verify_row(result, problem, reference, arm, seed)
                arms[arm] = result
                write_json(MANIFEST, data)
                if seed == SEEDS[0] and arm == ARMS[0]:
                    print(f"Complete PhaseCert-DE seed {seed}: {seconds:.4f} s for {result['fitness_evaluations']} evaluations", flush=True)
            verify_row(arms[arm], problem, reference, arm, seed)
            rows.append(arms[arm])
        if not verify:
            print(f"Optimizer seed {seed}/{len(SEEDS)} complete", flush=True)
    summary = summarize(rows)
    if verify:
        if data.get("summary") != summary or data.get("status") != "complete":
            raise ValueError("The saved optimizer study summary does not reproduce")
    elif data["status"] != "complete":
        data.update(status="complete", finished_at=now(), summary=summary)
        write_json(MANIFEST, data)
    print(f"Verified {len(rows)} stochastic runs and one MILP reference under {problem.cap_bytes:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        run(options.verify)


if __name__ == "__main__":
    main()
