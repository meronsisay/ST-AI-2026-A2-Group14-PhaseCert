"""Tables for part 1 of the review task. Reads saved visits and predictions only."""

import csv
import json
from pathlib import Path
from statistics import fmean

OUT = Path(__file__).resolve().parents[1] / "runs/review_2026_12"
visits = json.loads((OUT / "visits-part1.json").read_text(encoding="utf-8"))
skip = ("log", "requests", "model_buffers_mib", "file_sha256")
rows = [{k: v for k, v in r.items() if k not in skip} for r in visits]
table = []
for p in csv.DictReader(open(OUT / "part1_predictions.csv", encoding="utf-8")):
    mine = [r for r in visits if r["status"] == "completed" and r["file"] == p["file"] and (r["mode"] == "mmap") == (p["test"] == "memory mapping")]
    peak, commit = fmean(r["peak_mb"] for r in mine), fmean(r["commit_mb"] for r in mine)
    row = {"test": p["test"], "file": p["file"], "visits": len(mine), "file_mb": mine[0]["file_bytes"] / 1e6, "normal_peak_mb": float(p["normal_peak_mb"]), "predicted_peak_mb": float(p["predicted_peak_mb"]),
           "peak_mb": peak, "peak_min_mb": min(r["peak_mb"] for r in mine), "peak_max_mb": max(r["peak_mb"] for r in mine), "error_mb": float(p["predicted_peak_mb"]) - peak,
           "holds": abs(float(p["predicted_peak_mb"]) - peak) <= float(p["within_mb"]), "commit_mb": commit}
    if p["predicted_commit_mb"]:
        row |= {"predicted_commit_mb": float(p["predicted_commit_mb"]), "commit_holds": abs(float(p["predicted_commit_mb"]) - commit) <= float(p["commit_within_mb"])}
    else:
        row |= {"increase_mb": peak - float(p["normal_peak_mb"]), "largest_allowed_peak_mb": float(p["most_mb"])}
    for k in ("short_tok_s", "long_tok_s", "filled_tok_s"):
        if k in mine[0]:
            row[k] = fmean(r[k] for r in mine)
    table.append(row)
for name, data in (("part1_visits.csv", rows), ("part1_results.csv", table)):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader()
        w.writerows(data)
for r in table:
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
