"""Predictions and tables of part B.

    python -B tools/last_limit_analysis.py --predict   from the file headers and earlier Linux visits, before the first run
    python -B tools/last_limit_analysis.py             the real tables
"""

import csv
import json
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parents[1] / "runs/last_2026_12"
MB, NORMAL = 1_000_000, 0.90                   # normal speed: at least 90% of the run without a limit
# Measured on Linux with 8 processors in the predictor test, program memory minus file size with mapping off.
PLAIN, TILED = 164.59, 166.82                  # MB: Q4_K file, Q5_K file (8 threads use the extra workspace)
LIBRARIES = 19.5                               # MB: mapped program files in those visits


def save(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def predict():
    from gguf import GGUFReader
    import last_limit as ll
    needs, table = [], []
    for name, pack in ll.packs().items():
        size = {t.name: (t.tensor_type.name, int(t.n_bytes) / MB) for t in GGUFReader(pack["path"]).tensors}
        q4 = sum(n for k, (kind, n) in size.items() if k.startswith("blk.") and kind == "Q4_K")
        blocks = sum(n for k, (_, n) in size.items() if k.startswith("blk."))
        file, extra = pack["total_file_bytes"] / MB, PLAIN if blocks - q4 < 5 else TILED
        for mode in ll.MODES:
            fixed = file + extra if mode == "none" else q4 + extra                                  # cannot be dropped
            hot = LIBRARIES + (0 if mode == "none" else blocks - q4 + size["output.weight"][1])     # file pages used for every token
            normal = min((n for n in ll.LIMITS if n >= fixed + hot), default=None)
            needs.append({"file": name, "mode": mode, "file_mb": file, "program_memory_mb": fixed, "file_pages_in_use_mb": hot, "needed_mb": fixed + hot, "smallest_limit_at_normal_speed": normal})
            for n in ll.LIMITS:
                outcome = "killed" if n < fixed else "finished"
                speed = "" if outcome == "killed" else "normal" if n >= fixed + hot else "slower" if mode == "mmap" else "normal"
                table.append({"file": name, "mode": mode, "limit_mb": n, "predicted_outcome": outcome if speed != "slower" else "finished or too slow", "predicted_speed": speed})
    save("part_b_needs.csv", needs)
    save("part_b_predictions.csv", table)
    for r in needs:
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})


def main():
    runs = json.loads((OUT / "visits-part-b.json").read_text(encoding="utf-8"))
    expected = {(r["file"], r["mode"], int(r["limit_mb"])): r for r in csv.DictReader(open(OUT / "part_b_predictions.csv", encoding="utf-8"))}
    free = {(r["file"], r["mode"]): r for r in runs if r["status"] == "completed" and not r["limit_mb"]}
    rows = []
    for r in runs:
        row = {k: v for k, v in r.items() if k not in ("generated_tokens", "file_sha256")}
        if r["status"] == "completed":
            base, p = free[r["file"], r["mode"]], expected.get((r["file"], r["mode"], r["limit_mb"]))
            if "short_tok_s" in r and "long_tok_s" in r:
                row["speed_ratio"] = fmean([r["short_tok_s"] / base["short_tok_s"], r["long_tok_s"] / base["long_tok_s"]])
                row["normal_speed"] = row["speed_ratio"] >= NORMAL
            pairs = list(zip(r["generated_tokens"], base["generated_tokens"]))
            row["same_tokens"] = all(a == b[:len(a)] for a, b in pairs) if r["tokens_generated"] else ""
            if p:
                row |= {k: p[k] for k in ("predicted_outcome", "predicted_speed")}
                right = r["outcome"] == "killed" if p["predicted_outcome"] == "killed" else r["outcome"] in (("finished", "too slow") if p["predicted_speed"] == "slower" else ("finished",))
                if right and p["predicted_speed"]:
                    right = (r["outcome"] == "too slow" or not row["normal_speed"]) if p["predicted_speed"] == "slower" else row["normal_speed"]
                row["prediction_right"] = right
        rows.append(row)
    save("part_b_runs.csv", rows)
    grid = []
    for (name, mode), base in free.items():
        for n in (1700, 1600, 1500, 1400, 1300, 1200):
            mine = [r for r in rows if (r["file"], r["mode"], r["limit_mb"], r["status"]) == (name, mode, n, "completed")]
            if mine:
                ratios = [r["speed_ratio"] for r in mine if "speed_ratio" in r]
                grid.append({"file": name, "mode": mode, "limit_mb": n, "runs": len(mine), "outcomes": " / ".join(r["outcome"] for r in mine), "speed_ratio": fmean(ratios) if ratios else "", "major_faults": fmean(r["major_faults"] for r in mine),
                             "tokens_generated": fmean(r["tokens_generated"] for r in mine), "same_tokens": all(r["same_tokens"] in (True, "") for r in mine), "predicted_outcome": mine[0]["predicted_outcome"], "predicted_speed": mine[0]["predicted_speed"],
                             "predictions_right": sum(bool(r["prediction_right"]) for r in mine)})
    save("part_b_results.csv", grid)
    for r in free.values():
        print({k: round(r[k], 2) if isinstance(r[k], float) else r[k] for k in ("file", "mode", "outcome", "vm_hwm_mb", "anon_peak_mb", "cgroup_peak_mb", "short_tok_s", "long_tok_s", "major_faults", "ready_seconds")})
    for r in grid:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    print("predictions right", sum(r["predictions_right"] for r in grid), "of", sum(r["runs"] for r in grid), "| invalid", sum(r["status"] != "completed" for r in runs))


if __name__ == "__main__":
    predict() if "--predict" in sys.argv else main()
