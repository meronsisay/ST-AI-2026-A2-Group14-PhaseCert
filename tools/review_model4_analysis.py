"""Tables for part 5 of the review task. Reads saved visits and predictions only. Written before the first visit."""

import csv
import json
from pathlib import Path
from statistics import fmean

OUT = Path(__file__).resolve().parents[1] / "runs/review_2026_12"
visits = json.loads((OUT / "visits-part5.json").read_text(encoding="utf-8"))
expected = {r["file"]: r for r in csv.DictReader(open(OUT / "part5_predictions.csv", encoding="utf-8"))}
good = [r for r in visits if r["status"] == "completed"]
first = next(r for r in good if r["file"] == "qwen3-q4_k")          # calibrates the base, not counted afterwards
start = first["peak_mb"] - first["file_bytes"] / 1e6
rows, table = [], []
for r in visits:
    row = {k: v for k, v in r.items() if k not in ("log", "requests", "model_buffers_mib", "file_sha256")}
    if r["status"] == "completed":
        p, size = expected[r["file"]], r["file_bytes"] / 1e6
        calibrated = size + start + float(p["calibrated_overhead_minus_first_q4_k_visit_mb"])
        row |= {"overhead_mb": r["peak_mb"] - size, "frozen_error_mb": float(p["frozen_peak_mb"]) - r["peak_mb"], "calibration_visit": r is first,
                "calibrated_error_mb": "" if r is first else calibrated - r["peak_mb"]}
    rows.append(row)
kept = [r for r in rows if r["status"] == "completed"]
for name in expected:
    mine = [r for r in kept if r["file"] == name]
    if mine:
        table.append({"file": name, "visits": len(mine), "file_mb": mine[0]["file_bytes"] / 1e6, "frozen_peak_mb": float(expected[name]["frozen_peak_mb"]), "peak_mb": fmean(r["peak_mb"] for r in mine),
                      "overhead_mb": fmean(r["overhead_mb"] for r in mine), "workspace_expected": expected[name]["workspace_expected"], "frozen_error_mb": fmean(r["frozen_error_mb"] for r in mine),
                      "calibrated_error_mb": fmean([r["calibrated_error_mb"] for r in mine if not r["calibration_visit"]] or [float("nan")])})
for label, key in (("frozen formula", "frozen_error_mb"), ("after one Q4_K visit", "calibrated_error_mb")):
    errors = [abs(r[key]) for r in kept if r[key] != ""]
    table.append({"file": f"ALL, {label}", "visits": len(errors), "mean_absolute_error_mb": fmean(errors), "largest_absolute_error_mb": max(errors), "passes": fmean(errors) <= 2 and max(errors) <= 5})
for name, data in (("part5_visits.csv", rows), ("part5_results.csv", table)):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader()
        w.writerows(data)
for r in table:
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
