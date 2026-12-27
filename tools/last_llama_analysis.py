"""Tables of part A. Fixed before scoring. Launches nothing. The resampling is that of review_quality_analysis.py."""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_quality_analysis as qa

OUT = Path(__file__).resolve().parents[1] / "runs/last_2026_12"
OURS = "llama-exact-map"
FAMILIES = {"main": [(OURS, "llama-q5_k_m", "higher"), (OURS, "llama-uniform-q5_k", "lower")], "secondary": [(OURS, "llama-uniform-q4_k", "lower")]}


def main():
    qa.OUT = OUT
    saved = json.loads((OUT / "part_a_scores.json").read_text(encoding="utf-8"))
    done = {n: next(t for t in tries if t["status"] == "completed") for n, tries in saved.items() if any(t["status"] == "completed" for t in tries)}
    scores = {n: qa.per_window(t["cumulative_nll"]) for n, t in done.items()}
    rows = []
    for family, pairs in FAMILIES.items():
        for size in qa.BLOCKS:
            rng, found = np.random.default_rng(qa.SEED), []
            for a, b, direction in pairs:
                if a in scores and b in scores:
                    r = {"family": family, "first": a, "second": b, "predicted": direction, **qa.test(scores[a], scores[b], size, rng)}
                    r["direction_right"] = (r["difference_percent"] > 0) == (direction == "higher")
                    r["windows_where_first_is_better"] = int((scores[a] < scores[b]).sum())
                    found.append(r)
            qa.holm(found)
            rows += found
    listed = [{"file": n, "windows": len(v), "perplexity": math.exp(v.mean())} for n, v in scores.items()]
    qa.save("part_a_scores.csv", listed)
    qa.save("part_a_tests.csv", rows)
    qa.save("part_a_windows.csv", [{"window": i + 1, **{k: round(v[i], 6) for k, v in scores.items()}} for i in range(len(next(iter(scores.values()))))])
    for r in listed + rows:
        print({k: round(float(v), 4) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
