"""Exploratory Q5_K comparison with a serialized-size allocation budget."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from filelock import FileLock

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_budget_protocol import FORMATS, file_caps
from .cpu_corrective import compact
from .cpu_de_study import problem_for
from .cpu_extension import RESULTS as PREVIOUS_Q5, TOLERANCE
from .cpu_extension_validation import relative
from .cpu_final_extension import INPUTS, TASKS, machine
from .cpu_gptq_completion import RESULTS as GPTQ_RESULTS
from .cpu_night1_arc import AMENDMENT, PROBE
from .cpu_prospective import draw_name
from .cpu_prospective_plan import DISK_FLOOR, RAM_FLOOR, manifest
from .cpu_study_validation import SPEC
from .discrete_de import GENERATIONS, POPULATION, optimize
from .m2_protocol import fingerprint, read
from .m3_stream import MEASUREMENT
from .manifest import now, sha256, write_json

NAME = "cpu-de-q5-matched-v1"
RAW = ROOT/"runs/raw"/NAME
PLAN = manifest(f"{NAME}-plan")
JOURNAL = manifest(NAME)
RESULTS = manifest(f"{NAME}-results")
EVIDENCE = ROOT/"runs/evidence"/f"{NAME}.md"
SEEDS = tuple(map(str, (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)))
LIMIT_SECONDS = 3*3600
DEPLOYMENT = ("peak_working_set_bytes", "working_set_headroom_bytes", "peak_commit_bytes",
              *(f"{phase}_{metric}" for phase in ("short", "long")
                for metric in ("ttft_ms", "tpot_ms", "decode_tokens_per_second")))


def freeze():
    fixed = read(pilot.PATH)["artifacts"]["q5_k"]
    q5 = {**fixed, "unit_map": {f"blk.{i}": "q5_k" for i in range(28)}}
    q5["map_sha256"] = fingerprint(q5["unit_map"])
    paths = (pilot.SIGNOFF, pilot.PATH, INPUTS, SPEC, AMENDMENT, PROBE, GPTQ_RESULTS,
             PREVIOUS_Q5, ROOT/"paper/draft.md", ROOT/"runs/evidence/cpu-gptq-completion-v1.md",
             *(manifest(name) for name in ("cpu-de-prospective-plan", "cpu-de-prospective-analysis",
               "cpu-de-extension-v1-plan", "cpu-de-budget-v1-plan", "cpu-de-budget-v1-results",
               "cpu-de-final-supplement-v1-plan", "cpu-de-final-supplement-v1-results")),
             *(manifest(draw_name(seed)) for seed in SEEDS),
             *(Path(__file__).with_name(name) for name in ("discrete_de.py", "cpu_de_study.py",
               "allocation_objective.py", "cpu_budget_protocol.py", "m3_stream.py", "cpu_extension_validation.py",
               "cpu_night1_arc.py", "calibration_cache.py", "pack.py", "cpu_quality.py")))
    definition = {
        "schema": 1, "inference": "supplementary exploratory comparison after earlier Q5_K outcomes",
        "draws": list(SEEDS), "sources": {relative(p): sha256(p) for p in paths},
        "uniform": q5, "formats": list(FORMATS), "working_set_cap_bytes": pilot.CAP, "tolerance_bytes": TOLERANCE,
        "encoded_cap_bytes": min(fixed["total_file_bytes"], file_caps(pilot.CAP, 1)[0]),
        "encoded_rule": "min(serialized uniform Q5_K bytes, existing resident cap minus accounting overhead)",
        "allocation": {"optimizer": "phasecert_de", "seed": 1, "population": POPULATION, "generations": GENERATIONS,
                       "slots": 1, "score": "cached calibration TRAIN losses only", "fallback": "none"},
        "visit_order": {seed: list(("mixed", "q5_k", "q5_k", "mixed") if i % 2 == 0 else
                                    ("q5_k", "mixed", "mixed", "q5_k")) for i, seed in enumerate(SEEDS)},
        "request_protocol": MEASUREMENT, "max_seconds": LIMIT_SECONDS,
        "gates": {"ac": True, "free_physical_ram_bytes": RAM_FLOOR, "free_disk_reserve_bytes": DISK_FLOOR},
        "eligibility": "A genuinely mixed output and two valid visits per arm at or below the resident cap. "
                       "Absolute difference of observed arm mean peaks at most the 5 MB tolerance. "
                       "Retain uniform returns, over-cap, missing, and unmatched draws. No substitute map. "
                       "Reuse a prior full interleaved series only with identical map, order, and raw workload receipts.",
        "retry": "Reuse the existing cap-scoped independent visit verifier and its one invalid retry rule.",
        "quality": "Exact original and added Option A panels, validated artifact and cache keys, five-slot added ARC-Easy. "
                   "Score each distinct mixed output irrespective of cap result if benchmarking finishes within the time budget.",
        "statistics": {"unit": "independent calibration draw; technical visits averaged within each draw",
                       "quality_family": list(TASKS), "deployment_family": list(DEPLOYMENT), "alpha": 0.05,
                       "ties": "Exact zeros omitted from ranks; use midranks for absolute ties.",
                       "interval": "95% paired t interval for mean difference with approximately normal independent draw differences",
                       "family_correction": "Holm with the fixed family sizes, accounting for untestable endpoints",
                       "match_only": "Exploratory quality and deployment contrasts on genuinely mixed matched pairs. "
                                     "Show available unmatched observations separately. Uniform returns are structural quality ties."},
    }
    if PLAN.is_file():
        if read(PLAN) != definition:
            raise ValueError("Frozen Q5_K protocol or protected evidence has changed")
    else:
        write_json(PLAN, definition)
    return definition


def plan_allocations(plan, state):
    signed = read(pilot.SIGNOFF)
    for seed in SEEDS:
        source = read(manifest(draw_name(seed)))
        losses = source["draw_losses"]
        if (len(source["draw_profiles"]) != 84 or source["profiles_complete"] != fingerprint(
                {"profiles": source["draw_profiles"], "losses": losses})):
            raise ValueError(f"Cached sensitivity profile inventory differs for {seed}")
        if seed in state["draws"]:
            continue
        t0 = perf_counter()
        optimizer_result = optimize(problem_for(signed, losses, plan["encoded_cap_bytes"]),
                                    plan["allocation"]["seed"], population=POPULATION, generations=GENERATIONS)
        row = None if optimizer_result is None else compact(optimizer_result)
        if row is not None:
            assignment = row["allocation"]
            counts = Counter(assignment.values())
            if (assignment.keys() != plan["uniform"]["unit_map"].keys() or counts.keys()-set(FORMATS)
                    or row["encoded_bytes"] > plan["encoded_cap_bytes"]):
                raise ValueError(f"DE returned an invalid allocation for {seed}")
            row.update(map_sha256=fingerprint(assignment), counts={fmt: counts[fmt] for fmt in FORMATS})
        state["draws"][seed] = {"allocation": row, "optimizer_seconds": perf_counter()-t0}
        write_json(JOURNAL, state)
        print(seed, row and (row["counts"], row["encoded_bytes"], row["map_sha256"][:12]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "report", "verify"))
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"runner.lock"), timeout=0):
        plan = freeze()
        state = read(JOURNAL) if JOURNAL.is_file() else {"protocol_sha256": sha256(PLAN), "started_at": now(), "draws": {}}
        if state["protocol_sha256"] != sha256(PLAN):
            raise ValueError("Q5_K execution journal uses a different frozen protocol")
        if args.mode in ("plan", "run"):
            plan_allocations(plan, state)
        if args.mode == "plan":
            print(machine())
            return
        from .cpu_q5_matched_report import dispatch

        dispatch(args.mode, plan, state)


if __name__ == "__main__":
    main()
