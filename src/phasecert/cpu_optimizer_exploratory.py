"""Reproduce post-hoc comparisons from the frozen 30-seed optimizer traces."""

from statistics import fmean, stdev

from .cpu_de_final import holm, paired, summary
from .discrete_de import ARMS

ENDPOINTS = ("hit_batch", "gap_area", "over_cap", "repair_moves", "repair_options", "seconds")


def analyze(data):
    optimum = data["milp"]["objective"]
    population = data["identity"]["plan"]["population"]
    generations = data["identity"]["plan"]["generations"]
    if population != 32 or generations != 100:
        raise ValueError("Exploratory analysis expects the archived population and generation grid")
    observations = {arm: {} for arm in ARMS}
    performance = {}
    for arm in ARMS:
        curves, successes = [], {}
        for seed, variants in data["runs"].items():
            row = variants[arm]
            gap = [value-optimum for value in row["best_objective_history"]]
            if len(gap) != generations+1 or row["fitness_evaluations"] != population*(generations+1):
                raise ValueError("Archived trace does not cover the frozen evaluation grid")
            hit = gap.index(0) if 0 in gap else None
            if hit is not None:
                successes[seed] = hit
            curves.append(gap)
            observations[arm][seed] = {
                "hit_batch": hit+1 if hit is not None else generations+2,
                "gap_area": (sum(gap[1:-1]) + (gap[0]+gap[-1])/2)/generations,
                "over_cap": row["pre_repair_over_cap_candidates"],
                "repair_moves": row["repair_steps"], "repair_options": row["repair_options_scored"],
                "seconds": row["seconds"], "final_gap": gap[-1]}
        values = list(observations[arm].values())
        performance[arm] = {
            "successes": len(successes), "first_hit_successful_generations": successes,
            "mean_checkpoint_gaps": {str(g): fmean(c[g] for c in curves) for g in (0, 10, 25, 50, 75, 100)},
            "over_cap_fraction": sum(r["over_cap"] for r in values) / (len(values)*population*(generations+1)),
            **{key: summary([row[key] for row in values]) for key in (*ENDPOINTS, "final_gap")},
        }
    tests = {f"{arm}/{key}": paired({s: row[key] for s, row in observations[ARMS[0]].items()},
                                  {s: row[key] for s, row in observations[arm].items()})
             for arm in ARMS[1:] for key in ENDPOINTS}
    holm(tests)
    return {"scope": "post-hoc optimizer comparisons conditional on one frozen training profile",
            "hit_censoring": "Compare first successful batch. Runs without a hit rank after the last batch.",
            "gap_area": "Trapezoidal area divided by 3,200 evaluations from end of initialization to final batch",
            "fitness_tests_archived": data["summary"]["comparisons"], "observations": observations,
            "performance": performance, "exploratory_family": tests}


def power_design(draws=(16, 20, 24, 28, 32), trials=20000, *, effect=None, sds=(0.010, 0.015, 0.020)):
    """Normal-difference planning sensitivity using the exact no-tie signed-rank rejection region."""
    import numpy as np
    from scipy.stats import norm

    rng = np.random.default_rng(812627)
    outputs = []
    for n in draws:
        mass = [1]
        for rank in range(1, n+1):
            next_mass = [0]*(len(mass)+rank)
            for i, count in enumerate(mass):
                next_mass[i] += count
                next_mass[i+rank] += count
            mass = next_mass
        total = len(mass)-1
        tail = np.cumsum(mass) / 2**n
        critical = max(i for i in range((total+1)//2) if 2*tail[i] <= 0.05)
        draws_standard = rng.standard_normal((trials, n))
        for sd in sds:
            difference = sd*draws_standard - (abs(np.log(0.99)) if effect is None else effect)
            signed_ranks = np.argsort(np.abs(difference), axis=1)
            positive = np.take_along_axis(difference, signed_ranks, axis=1) > 0
            w = positive @ np.arange(1, n+1)
            fraction = float(np.mean(w <= critical))
            error = float(norm.ppf(.975)*(fraction*(1-fraction)/trials)**.5)
            outputs.append({"n": n, "assumed_sd": sd, "power": fraction, "simulation_half_width": error})
    return outputs
