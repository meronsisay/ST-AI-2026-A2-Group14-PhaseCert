"""Tables for runs/mapping_2026_12. Reads saved visits and predictions only. Written before the first visit."""

import csv
import json
import sys
from pathlib import Path
from statistics import fmean

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "runs/mapping_2026_12"
SIMPLE = 190.8                                    # MB: the earlier rule, peak = file size + 190.8
visits = json.loads((OUT / "visits-mapping.json").read_text(encoding="utf-8"))
expected = {r["file"]: r for r in csv.DictReader(open(OUT / "predictions.csv", encoding="utf-8"))}
number = lambda row, key: float(row[key])
table = []
for name, p in expected.items():
    mine = [r for r in visits if r["file"] == name and r["mode"] == "mmap" and r["status"] == "completed"]
    if not mine:
        continue
    peaks, limit = [r["peak_mb"] for r in mine], number(p, "limit_mb")
    peak, commit = fmean(peaks), fmean(r["commit_mb"] for r in mine)
    table.append({"group": name[0], "draw": name[2:], "q4_k_blocks": p["q4_k_blocks"], "q5_k_blocks": p["q5_k_blocks"], "q6_k_blocks": p["q6_k_blocks"], "q8_0_blocks": p["q8_0_blocks"], "file_mb": number(p, "file_mb"),
                  "limit_mb": limit, "normal_peak_mb": number(p, "normal_peak_mb"), "fits_without_mapping": number(p, "normal_max_peak_mb") <= limit, "predicted_peak_mb": number(p, "predicted_peak_mb"), "visits": len(mine),
                  "peak_mb": peak, "peak_min_mb": min(peaks), "peak_max_mb": max(peaks), "error_mb": number(p, "predicted_peak_mb") - peak, "peak_holds": abs(number(p, "predicted_peak_mb") - peak) <= 12,
                  "predicted_fits": p["predicted_fits"] == "True", "fits_with_mapping": max(peaks) <= limit, "predicted_commit_mb": number(p, "predicted_commit_mb"), "commit_mb": commit,
                  "commit_holds": abs(number(p, "predicted_commit_mb") - commit) <= 10, "short_tok_s": fmean(r["short_tok_s"] for r in mine), "long_tok_s": fmean(r["long_tok_s"] for r in mine),
                  "simple_rule_mb": number(p, "file_mb") + SIMPLE, "simple_rule_minus_peak_mb": number(p, "file_mb") + SIMPLE - peak})
rows = [{k: v for k, v in r.items() if k not in ("log", "requests", "model_buffers_mib")} for r in visits]
for name, data in (("visits.csv", rows), ("results.csv", table)):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
for r in table:
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
for g in "AB":
    mine = [r for r in table if r["group"] == g]
    if mine:
        gap = [r["simple_rule_minus_peak_mb"] for r in mine]
        print(g, "files", len(mine), "| fit off/on", sum(r["fits_without_mapping"] for r in mine), sum(r["fits_with_mapping"] for r in mine), "| peaks hold", sum(r["peak_holds"] for r in mine), "| fit predictions right",
              sum(r["fits_with_mapping"] == r["predicted_fits"] for r in mine), "| commits hold", sum(r["commit_holds"] for r in mine), "| largest error", round(max(abs(r["error_mb"]) for r in mine), 2),
              "| rule minus peak", round(min(gap), 1), round(fmean(gap), 1), round(max(gap), 1))
for r in visits:
    if r["mode"] == "none" or r["status"] != "completed":
        print(r["visit"], r["status"], r.get("reason", ""), {k: round(r[k], 2) for k in ("peak_mb", "commit_mb", "short_tok_s", "long_tok_s") if k in r}, "earlier peak", round(number(expected[r["file"]], "normal_peak_mb"), 2))
