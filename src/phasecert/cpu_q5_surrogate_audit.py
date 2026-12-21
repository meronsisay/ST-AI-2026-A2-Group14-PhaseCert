"""Audit both Q5_K encoded bounds using archived TRAIN losses and CPU-only optimization."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from filelock import FileLock
from scipy import __version__ as scipy_version

from . import cpu_q5_matched as prior
from . import ram_pilot as pilot
from .config import ROOT
from .cpu_budget_protocol import file_caps
from .cpu_de_study import SEEDS as OPTIMIZER_SEEDS, exact_reference, problem_for, verify_row
from .cpu_prospective_plan import manifest
from .discrete_de import CROSSOVER, GENERATIONS, MAX_MUTATION, MIN_MUTATION, POPULATION, optimize
from .m2_protocol import fingerprint, read
from .manifest import now, sha256, write_json
from .solver import _solve

NAME = "cpu-de-q5-surrogate-audit-v1"
RAW = ROOT / "runs/raw" / NAME
PLAN = manifest(f"{NAME}-plan")
RESULTS = manifest(f"{NAME}-results")
VERIFICATION = manifest(f"{NAME}-verification")
EVIDENCE = ROOT / "runs/evidence" / f"{NAME}.md"


def freeze():
    old = read(prior.PLAN)
    bounds = file_caps(pilot.CAP, 1)
    code = Path(__file__).parent
    paths = (prior.PLAN, prior.JOURNAL, prior.RESULTS, prior.EVIDENCE, pilot.SIGNOFF,
             *(ROOT / path for path in old["sources"]),
             *(code / name for name in ("solver.py", "allocation_objective.py", "cpu_de_study.py", "discrete_de.py")))
    hashes = {prior.relative(path): sha256(path) for path in dict.fromkeys(paths)}
    if any(hashes[name] != digest for name, digest in old["sources"].items()):
        raise ValueError("Experiment 2 or one of its protected sources changed")
    plan = {
        "purpose": "Exploratory follow-up after Experiment 2 and historical measured outcomes were available",
        "caps": {"serialized": old["encoded_cap_bytes"], "resident_derived": bounds[0]},
        "working_set_cap_bytes": pilot.CAP, "tolerance_bytes": old["tolerance_bytes"],
        "draws": old["draws"], "formats": old["formats"], "optimizer_seeds": list(OPTIMIZER_SEEDS),
        "population": POPULATION, "generations": GENERATIONS, "crossover": CROSSOVER,
        "adaptive_mutation_range": [MIN_MUTATION, MAX_MUTATION], "scipy": scipy_version,
        "max_seconds": 3*3600, "source_sha256": hashes,
        "milp": "Diagnostic only. Certify the existing integer objective unrestricted, with all uniform maps "
                "excluded, and with the unrestricted optimum map excluded. Report the primary and tie terms directly.",
        "deployment": {"encoded_budget": "Original first-slot accounting cap from file_caps(resident cap, 1)",
                       "seed": old["allocation"]["seed"], "workload": old["request_protocol"],
                       "rule": "Use the original first-slot PhaseCert-DE proposal for every draw and retain uniform "
                               "returns. No substitute for a uniform output. Other seeds and MILP maps are diagnostic.",
                       "eligibility": "Mixed output only for the mixed-specific contrast. Both independently launched "
                                      "visits per arm pass the resident cap; absolute mean peak difference at most 5 MB.",
                       "reuse": "Require the same candidate and reference hashes, frozen workloads, and complete verified "
                                "interleaved series. Keep the established ABBA/BAAB order for archived series.",
                       "quality_panel": "Frozen Option A, including the five-slot ARC-Easy scorer correction",
                       "statistics": old["statistics"]},
    }
    if PLAN.exists():
        if read(PLAN) != plan:
            raise ValueError("The diagnostic protocol or its protected inputs changed")
    else:
        write_json(PLAN, plan)
    return plan


def objective_fields(problem, loss, assignment, eligible_elements):
    vector = problem.vector(assignment)
    scale = len(problem.units)**2*len(problem.formats)+1
    primary = sum(round(loss[u][f]*1_000_000) for u, f in assignment.items())
    tie = sum(i*rank for i, rank in enumerate(vector, 1))
    combined = problem.objective(vector)
    if not 0 <= tie < scale or primary*scale+tie != combined:
        raise ValueError("The integer tie-break does not preserve the primary objective")
    encoded = problem.bytes(vector)
    return {"allocation": assignment, "map_sha256": fingerprint(assignment), "primary_micro_kl": primary,
            "tie_term": tie, "objective": combined, "encoded_bytes": encoded,
            "unrounded_delta_kl": sum(loss[u][f] for u, f in assignment.items()),
            "effective_bits": 8*(encoded-problem.fixed_bytes)/eligible_elements,
            "counts": dict(sorted(Counter(assignment.values()).items()))}


def restricted_reference(problem, loss, eligible_elements, forbidden_maps):
    cost = {u: dict(zip(problem.formats, row)) for u, row in zip(problem.units, problem.costs, strict=True)}
    sizes = {u: dict(zip(problem.formats, row)) for u, row in zip(problem.units, problem.sizes, strict=True)}
    # The existing MILP backend accepts additional linear rows. Each row requires
    # the assignment to differ from one forbidden map in at least one position.
    rows = [({u: {f: int(f == excluded[u]) for f in problem.formats} for u in problem.units},
             0, len(problem.units)-1) for excluded in forbidden_maps]
    certificate = {}
    assignment = _solve(cost, sizes, problem.fixed_bytes, problem.cap_bytes, rows, certificate=certificate)
    if assignment is None or assignment in forbidden_maps:
        raise ValueError("Expected a feasible, distinct candidate for the Q5_K diagnostic")
    fields = objective_fields(problem, loss, assignment, eligible_elements)
    if (certificate["status"] != 0 or certificate["relative_gap"] != 0
            or abs(certificate["objective"]-fields["objective"]) > 1e-6
            or abs(certificate["dual_bound"]-fields["objective"]) > 1e-6):
        raise ValueError("Restricted MILP did not certify the integer optimum")
    return {**fields, "certificate": certificate}


def milp_diagnostics(signed, problem, loss):
    elements = signed["eligible_weight_elements"]
    ref = exact_reference(signed, problem, loss)
    optimum = objective_fields(problem, loss, ref["allocation"], elements)
    uniform_maps = [dict.fromkeys(problem.units, fmt) for fmt in problem.formats]
    uniform = objective_fields(problem, loss, dict.fromkeys(problem.units, "q5_k"), elements)
    return {"optimum": {**optimum, "certificate": ref["certificate"]}, "uniform_q5": uniform,
            "best_mixed": restricted_reference(problem, loss, elements, uniform_maps),
            "best_distinct": restricted_reference(problem, loss, elements, [ref["allocation"]])}


def trace(problem, loss, elements, reference, seed):
    start = perf_counter()
    result = optimize(problem, seed)
    elapsed = perf_counter()-start
    if result is None:
        raise ValueError("DE reported an infeasible certified encoded cap")
    return {**result, **objective_fields(problem, loss, result["allocation"], elements), "seconds": elapsed,
            "objective_gap": result["objective"]-reference["objective"]}


def check_traces(rows, problem, loss, elements, reference, seeds):
    if [row["seed"] for row in rows] != seeds:
        raise ValueError("Archived DE trace set is incomplete or reordered")
    for row in rows:
        verify_row(row, problem, reference, "phasecert_de", row["seed"])
        fields = objective_fields(problem, loss, row["allocation"], elements)
        if any(row[key] != value for key, value in fields.items()) or row["seconds"] < 0:
            raise ValueError("DE objective, precision, or timings are inconsistent")


def same_certificates(current, saved):
    """Check certified optima without assuming a MILP chooses the same tied map."""
    for key, row in current.items():
        other = saved[key]
        fields = ("objective", "primary_micro_kl", "tie_term")
        if any(row[field] != other[field] for field in fields):
            return False
        if key != "uniform_q5" and other["certificate"]["relative_gap"] != 0:
            return False
    return True


def cases(plan, *, verify=False):
    signed = read(pilot.SIGNOFF)
    total_start = perf_counter()
    found = {}
    for kind, cap in plan["caps"].items():
        found[kind] = {}
        for draw in plan["draws"]:
            if perf_counter()-total_start >= plan["max_seconds"]:
                raise TimeoutError("Three-hour diagnostic budget reached; finished cases are checkpointed")
            data = read(manifest(prior.draw_name(draw)))
            loss = data["draw_losses"]
            if (len(data["draw_profiles"]) != 84 or data["profiles_complete"] != fingerprint(
                    {"profiles": data["draw_profiles"], "losses": loss})):
                raise ValueError(f"Cached TRAIN sensitivity table differs for {draw}")
            path = RAW / f"{kind}-{draw}.json"
            problem = problem_for(signed, loss, cap)
            if path.exists():
                row = read(path)
                if (row["plan_sha256"], row["draw"], row["cap"], row["loss_sha256"]) != (
                        sha256(PLAN), draw, cap, fingerprint(loss)):
                    raise ValueError("DE diagnostic checkpoint identity differs")
                if verify and not same_certificates(milp_diagnostics(signed, problem, loss), row["milp"]):
                    raise ValueError("Independent MILP verification differs from the checkpoint")
            else:
                if verify:
                    raise ValueError(f"Missing diagnostic checkpoint {path}")
                start = perf_counter()
                milp = milp_diagnostics(signed, problem, loss)
                milp_seconds = perf_counter()-start
                traces = [trace(problem, loss, signed["eligible_weight_elements"], milp["optimum"], seed)
                          for seed in plan["optimizer_seeds"]]
                row = {"plan_sha256": sha256(PLAN), "draw": draw, "cap": cap, "loss_sha256": fingerprint(loss),
                       "milp": milp, "milp_seconds": milp_seconds, "traces": traces, "finished_at": now()}
                write_json(path, row)
                print(f"{kind} {draw}: 30 DE traces and three certified MILP optima", flush=True)
            check_traces(row["traces"], problem, loss, signed["eligible_weight_elements"], row["milp"]["optimum"],
                         plan["optimizer_seeds"])
            found[kind][draw] = {**row, "receipt": prior.relative(path), "sha256": sha256(path)}
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    options = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        from .cpu_q5_surrogate_report import publish

        plan = freeze()
        verification = options.mode == "verify"
        publish(plan, cases(plan, verify=verification), verify=verification)


if __name__ == "__main__":
    main()
