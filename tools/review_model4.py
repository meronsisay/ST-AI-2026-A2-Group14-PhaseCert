"""Part 5 of the review task: memory of a fourth model, Qwen3-0.6B.

    python -B tools/review_model4.py --build      build the four uniform files
    python -B tools/review_model4.py --predict    write the predictions, launch no server
    python -B tools/review_model4.py              eight visits, resumable
"""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_llama as rl
import review_visits as rv

base, pr, pp, ROOT, OUT = rv.base, rv.pr, rv.pp, rv.ROOT, rv.OUT
read, write_json = base.read, base.write_json
MODELS = ROOT / "models/review_2026_12/qwen3-0.6b"
FP16 = {"path": str(MODELS / "Qwen3-0.6B-f16.gguf"), "sha256": "ab9004daf660cd6a6ba1c07556e74fcceb2b756063ccce3f9c69d3a637b361cc"}
BLOCKS, FILES = 28, tuple(f"qwen3-{f}" for f in rv.FORMATS)
ROWS = [{"visit": f"part5-{f}-{r}", "file": f, "round": r, "mode": "none", "context": 1280, "work": "normal"} for r, order in ((1, FILES), (2, FILES[::-1])) for f in order]


def build():
    if base.sha256(FP16["path"]) != FP16["sha256"]:
        raise ValueError("The FP16 file differs from its published hash")
    rl.RAW = OUT / "raw/part-5"
    rl.RAW.mkdir(parents=True, exist_ok=True)
    found = {}
    with patch.multiple(rl, FP16=FP16, BLOCKS=BLOCKS):
        for name in FILES:
            target = MODELS / f"{name}.gguf"
            tensors = rl.quantize(target, lambda: None, block_map=[name[6:]] * BLOCKS, embedding="q8_0")
            found[name] = {**rl.pack(target), "tensors": tensors}
            print("built", name, found[name]["total_file_bytes"], flush=True)
    write_json(OUT / "part5_files.json", found)


def predict():
    rows = []
    for name, pack in read(OUT / "part5_files.json").items():
        f = pp.features(pack["path"])
        peak = pp.predict(f, 1280, 8, 1)
        rows.append({"file": name, "file_mb": pack["total_file_bytes"] / 1e6, "workspace_expected": bool(f["tiled_tensors"]), "frozen_peak_mb": peak,
                     "frozen_overhead_mb": peak - pack["total_file_bytes"] / 1e6, "calibrated_overhead_minus_first_q4_k_visit_mb": 0.454 * 8 if f["tiled_tensors"] else 0.0})
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()})
    with patch.object(pr, "OUT", OUT):
        pr.save_csv("part5_predictions.csv", rows)


def main():
    if "--build" in sys.argv:
        build()
        return 0
    if "--predict" in sys.argv:
        predict()
        return 0
    packs = read(OUT / "part5_files.json")

    def one(guard, row, attempt):
        with rl.quiet():
            return rv.visit(guard, OUT / "raw/part-5", row, attempt, packs[row["file"]])

    code = rv.guarded(lambda guard: rv.run_rows("part5", ROWS, lambda row, n: one(guard, row, n)),
                      [OUT / "PLAN.md", OUT / "part5_files.json", OUT / "part5_predictions.csv", ROOT / "tools/review_model4.py", ROOT / "tools/review_llama.py"])
    print("--- part 5 finished" if code == 0 else f"--- part 5 stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
