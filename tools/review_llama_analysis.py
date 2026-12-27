"""Tables for part 3 of the review task. Fixed in PLAN.md before the first run. Launches nothing."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reframe_analysis import PPL, SEED, TASKS, bootstrap, holm

OUT = Path(__file__).resolve().parents[1] / "runs/review_2026_12"
FILES = ("llama-q5_k_m", "llama-uniform-q5_k", "llama-exact-map", "llama-uniform-q4_k")
PREDICTED_OVERHEAD = 217.80


def values(done, name, task):
    """Windows or items of both halves of the expanded panel."""
    found = []
    for part in ("original", "added"):
        i = 0
        while f"score-{name}-{part}-{task}-{i}" in done:
            piece = done[f"score-{name}-{part}-{task}-{i}"]
            found += piece.get("nll") or piece["correct"]
            i += 1
    return np.array(found, float) if len(found) == (32 if task in PPL else 256) else None


def save(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


def main():
    done = json.loads((OUT / "part3.json").read_text(encoding="utf-8"))["done"]
    path = OUT / "visits-part3.json"
    visits = [v for v in json.loads(path.read_text(encoding="utf-8")) if v["status"] == "completed"] if path.is_file() else []
    start = done["profile q8_0"]["kl"]
    save("part3_kl.csv", [{"block": b, **{f: done[f"profile {b} {f}"]["kl"] - start for f in ("q4_k", "q5_k", "q6_k") if f"profile {b} {f}" in done}} for b in range(16)])
    table = []
    for name in FILES:
        if f"build {name}" not in done:
            continue
        mine, row = [v for v in visits if v["file"] == name], {"file": name, "file_mb": done[f"build {name}"]["total_file_bytes"] / 1e6}
        if mine:
            row |= {"visits": len(mine), "peak_mb": fmean(v["peak_mb"] for v in mine), "overhead_mb": fmean(v["overhead_mb"] for v in mine), "predicted_overhead_mb": PREDICTED_OVERHEAD,
                    "short_tok_s": fmean(v["short_tok_s"] for v in mine), "long_tok_s": fmean(v["long_tok_s"] for v in mine)}
        for task in TASKS:
            v = values(done, name, task)
            row[task] = None if v is None else math.exp(v.mean()) if task in PPL else 100 * v.mean()
        table.append(row)
    save("part3_files.csv", table)
    rng, tests = np.random.default_rng(SEED), []
    for family, tasks in (("main", PPL), ("accuracy", TASKS[2:])):
        rows = []
        for other in ("llama-q5_k_m", "llama-uniform-q5_k"):
            for task in tasks:
                a, b = values(done, "llama-exact-map", task), values(done, other, task)
                if a is not None and b is not None:
                    found = bootstrap(a[None], b[None], task, rng)
                    found["unit"] = "% perplexity (negative favours our map)" if task in PPL else "points (positive favours our map)"
                    rows.append({"family": family, "first": "llama-exact-map", "second": other, "endpoint": task, **found})
        holm(rows)
        tests += rows
    if tests:
        save("part3_tests.csv", tests)


if __name__ == "__main__":
    main()
