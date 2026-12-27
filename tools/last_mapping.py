"""Part C: memory mapping on two more models.

    python -B tools/last_mapping.py --predict   from the file headers and saved visits, before the first visit
    python -B tools/last_mapping.py             16 visits, resumable
    python -B tools/last_mapping.py --rerun     the 8 Llama visits again, see the changes at the end of PLAN.md
    python -B tools/last_mapping.py --tables
"""

import csv
import json
import random
import sys
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import last_common as lc

rv, base, pr, OUT, MB = lc.rv, lc.base, lc.pr, lc.OUT, 1_000_000
FORMATS = ("q4_k", "q5_k", "q6_k", "q8_0")
FILES = [f"{m}-{f}" for m in ("llama", "3b") for f in FORMATS]
LLAMA_BASE = 100.41                 # MB, from the single calibration visit of the predictor test


def rows():
    rng, plan = random.Random(20261227), []
    for r in (1, 2):
        order = FILES[:]
        rng.shuffle(order)
        plan += [{"visit": f"mmap-{f}-{r}", "file": f, "round": r, "mode": "mmap", "context": 1280, "work": "normal"} for f in order]
    return plan


def save(name, data):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def predict():
    from gguf import GGUFReader
    table = []
    for name in FILES:
        pack = pr.pack_for(name)
        size = {t.name: (t.tensor_type.name, int(t.n_bytes) / MB) for t in GGUFReader(pack["path"]).tensors}
        shared = "output.weight" not in size
        embedding = size["token_embd.weight"][1]
        copied = sum(n for k, (kind, n) in size.items() if k.startswith("blk.") and kind == "Q4_K")
        normal = pr.pp.predict(pr.pp.features(pack["path"]), 1280, 8, 1, base=LLAMA_BASE if name.startswith("llama") else None)
        unread = 0.0 if shared else embedding
        table.append({"file": name, "file_mb": pack["total_file_bytes"] / MB, "embedding_shared_with_output": shared, "embedding_mb": embedding, "embedding_not_read_mb": unread, "repacked_copy_mb": copied,
                      "normal_peak_mb": normal, "predicted_peak_mb": normal - unread + copied, "within_mb": 12})
    save("part_c_predictions.csv", table)
    for r in table:
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})


def tables():
    runs = [r for n in ("part-c", "part-c-rerun") if (OUT / f"visits-{n}.json").is_file() for r in lc.read(OUT / f"visits-{n}.json")]
    result = []
    for p in csv.DictReader(open(OUT / "part_c_predictions.csv", encoding="utf-8")):
        mine = [r for r in runs if r["file"] == p["file"] and r["status"] == "completed"]
        if mine:
            peak = fmean(r["peak_mb"] for r in mine)
            result.append({**p, "visits": len(mine), "peak_mb": peak, "peak_min_mb": min(r["peak_mb"] for r in mine), "peak_max_mb": max(r["peak_mb"] for r in mine), "error_mb": float(p["predicted_peak_mb"]) - peak,
                           "holds": abs(float(p["predicted_peak_mb"]) - peak) <= 12, "commit_mb": fmean(r["commit_mb"] for r in mine), "short_tok_s": fmean(r["short_tok_s"] for r in mine), "long_tok_s": fmean(r["long_tok_s"] for r in mine)})
    for model in ("llama", "3b"):
        mine = [r for r in result if r["file"].startswith(model)]
        for r in mine:
            r["highest_peak_of_its_model"] = r["peak_mb"] == max(x["peak_mb"] for x in mine)
    save("part_c_visits.csv", [{k: v for k, v in r.items() if k not in ("log", "requests", "model_buffers_mib", "file_sha256")} for r in runs])
    save("part_c_results.csv", result)
    for r in result:
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})


def main():
    if "--predict" in sys.argv:
        predict()
        return 0
    if "--tables" in sys.argv:
        tables()
        return 0
    expected = {r["file"]: float(r["predicted_peak_mb"]) for r in csv.DictReader(open(OUT / "part_c_predictions.csv", encoding="utf-8"))}
    wait, frozen = base.Guard.admit, rv.frozen_prompts()
    packs = {f: pr.pack_for(f) for f in FILES}      # before the runner is pointed at this folder, which is where the first try failed
    part = "part-c-rerun" if "--rerun" in sys.argv else "part-c"
    todo = [r for r in rows() if part == "part-c" or r["file"].startswith("llama")]

    def one(guard, row, attempt):
        def admit(self):               # the usual rule asks for 1.6 file sizes, more than any file here needs
            self.floor = max(base.RAM_FLOOR, expected[row["file"]] * MB + 1_250_000_000)
            wait(self)

        with patch.object(base.Guard, "admit", admit):
            return rv.visit(guard, OUT / "raw" / part, row, attempt, packs[row["file"]], frozen if row["file"].startswith("3b") else None)

    code = lc.guarded(lambda guard: rv.run_rows(part, todo, lambda row, n: one(guard, row, n), rv.LAST_START), [OUT / "part_c_predictions.csv", lc.ROOT / "tools/last_mapping.py"], 12 * 60 + 11)      # part C still stops at 18:00
    print("--- part C finished" if code == 0 else f"--- part C stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
