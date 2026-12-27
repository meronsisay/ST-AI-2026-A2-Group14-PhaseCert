"""Tables for part 2 of the review task. Fixed in runs/review_2026_12/PLAN.md before scoring. Launches nothing.

    python -B tools/review_quality_analysis.py              the real tables
    python -B tools/review_quality_analysis.py --self-test  checks on made-up numbers
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "runs/review_2026_12"
SEEDS = (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)
RESAMPLES, SEED, BLOCKS, MAIN_BLOCK = 10_000, 20261227, (16, 4, 64), 16
EXPECTED_GAIN = -0.2            # percent, the earlier estimate from the KL tables
SEEN = 20                       # windows used once on 1 December with the full-precision model
percent = lambda x: 100 * (math.exp(x) - 1)


def per_window(cumulative):
    total = np.asarray(cumulative) * np.arange(1, len(cumulative) + 1)
    return np.diff(total, prepend=0.0)


def block_means(d, size, rng):
    """Circular moving blocks: every window has the same chance of being drawn."""
    n, count = len(d), math.ceil(len(d) / size)
    result = np.empty(RESAMPLES)
    for i in range(0, RESAMPLES, 500):
        starts = rng.integers(0, n, (min(500, RESAMPLES - i), count))
        index = (starts[..., None] + np.arange(size)) % n
        result[i:i + len(starts)] = d[index.reshape(len(starts), -1)[:, :n]].mean(axis=1)
    return result


def test(first, second, size, rng):
    d = first - second
    means = block_means(d, size, rng)
    p = min(1.0, 2 * min((means <= 0).sum() + 1, (means >= 0).sum() + 1) / (RESAMPLES + 1))
    low, high = np.percentile(means, [2.5, 97.5])
    return {"windows": len(d), "block": size, "difference_percent": percent(d.mean()), "ci_low": percent(low), "ci_high": percent(high), "p": p}


def holm(rows):
    top = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        top = max(top, min(1.0, (len(rows) - i) * row["p"]))
        row["p_holm"] = top


def tables(scores):
    """scores: name -> per-window NLL. Returns the score table and the test table."""
    maps = [f"b-{s}" for s in SEEDS if f"b-{s}" in scores]
    models = {k: v for k, v in scores.items()}
    if len(maps) >= 3:
        models["B mean"] = np.mean([scores[m] for m in maps], axis=0)
    listed = [{"model": k, "windows": len(v), "perplexity": math.exp(v.mean()), "maps_averaged": len(maps) if k == "B mean" else ""} for k, v in models.items()]
    families = {"main": [("B mean", "q5_k_m-imatrix"), ("B mean", "c-uniform-q5_k")],
                "secondary": [(f"mixed-1500-{SEEDS[0]}", "uniform-q4_k"), (f"mixed-1500-{SEEDS[0]}", "q5_k_m-imatrix")],
                "extra": [("q5_k_m-imatrix", "c-uniform-q5_k")]}
    rows = []
    for windows, skip in (("all", 0), ("without the first 20", SEEN)):
        for family, pairs in families.items():
            for size in BLOCKS:
                rng, found = np.random.default_rng(SEED), []
                for a, b in pairs:
                    if a in models and b in models:
                        found.append({"family": family, "first": a, "second": b, "used": windows, **test(models[a][skip:], models[b][skip:], size, rng)})
                holm(found)
                for r in found:
                    if r["second"] == "c-uniform-q5_k" and r["first"] == "B mean":
                        r["rules_out_0.2_percent_gain"] = bool(r["ci_low"] > EXPECTED_GAIN)
                rows += found
    return listed, rows


def save(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def self_test():
    rng = np.random.default_rng(1)
    truth = rng.normal(2.5, 0.5, 600)
    scores = {"q5_k_m-imatrix": truth, "c-uniform-q5_k": truth + 0.003 + rng.normal(0, 0.005, 600), "uniform-q4_k": truth + 0.05, f"mixed-1500-{SEEDS[0]}": truth + 0.02}
    scores |= {f"b-{s}": truth + rng.normal(0, 0.005, 600) for s in SEEDS}
    back = per_window(np.round(np.cumsum(truth) / np.arange(1, 601), 6))
    assert np.abs(back - truth).max() < 7e-4 and abs(back.sum() - truth.sum()) < 4e-4
    _, rows = tables(scores)
    find = lambda a, b, s: next(r for r in rows if (r["first"], r["second"], r["block"], r["used"]) == (a, b, s, "all"))
    assert find("B mean", "q5_k_m-imatrix", 16)["p"] > 0.01 and find("B mean", "c-uniform-q5_k", 16)["ci_high"] < 0
    assert find("B mean", "c-uniform-q5_k", 16)["rules_out_0.2_percent_gain"] is False and len(rows) == 30
    # With independent windows, the interval of a block bootstrap must match the usual one.
    noise = rng.normal(0, 1, 640)
    width = np.percentile(block_means(noise, 4, rng), 97.5) - np.percentile(block_means(noise, 4, rng), 2.5)
    assert abs(width / (2 * 1.96 * noise.std() / 640 ** 0.5) - 1) < 0.2
    print("self-test passed")


def main():
    if "--self-test" in sys.argv:
        return self_test()
    saved = json.loads((OUT / "part2_scores.json").read_text(encoding="utf-8"))
    done = {name: next(t for t in tries if t["status"] == "completed") for name, tries in saved.items() if any(t["status"] == "completed" for t in tries)}
    scores = {name: per_window(t["cumulative_nll"]) for name, t in done.items()}
    listed, rows = tables(scores)
    save("part2_scores.csv", listed)
    save("part2_tests.csv", rows)
    save("part2_windows.csv", [{"window": i + 1, **{k: round(v[i], 6) for k, v in scores.items()}} for i in range(len(next(iter(scores.values()))))])
    for r in listed + rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
