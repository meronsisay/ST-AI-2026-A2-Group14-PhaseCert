"""Part D: build the item files. Reads no model output.

    ov-env python -B tools/last_items.py --tokens   count tokens with the Qwen2.5 tokenizer (needs the separate environment)
    python -B tools/last_items.py --write           write the item files, in pieces of at most 500 items
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, RAW = ROOT / "runs/last_2026_12", ROOT / "runs/last_2026_12/raw/part-d"
TASKS, SEED, PIECE, WINDOW = ("piqa", "arc_easy", "hellaswag"), 20261227, 500, 512


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    listed = RAW / "all-items.json"
    if "--list" in sys.argv:
        sys.path.insert(0, str(ROOT / "src"))
        import pyarrow.parquet as pq
        from phasecert.cpu_quality import item
        found = {}
        for task in TASKS:
            good, bad = [], []
            for i, row in enumerate(pq.read_table(ROOT / f"runs/raw/cpu-feasibility/heldout/{task}.parquet").to_pylist()):
                try:
                    good.append(item(task, i, row))
                except ValueError as error:
                    bad.append({"row": i, "reason": str(error)})
            found[task] = {"items": good, "unusable": bad}
            print(task, len(good), "usable", len(bad), "unusable")
        listed.write_text(json.dumps(found), encoding="utf-8")
    elif "--tokens" in sys.argv:
        import openvino_genai
        tok = openvino_genai.Tokenizer(str(ROOT / "models/review_2026_12/ov-int4"))
        encode = lambda text: tok.encode(text, add_special_tokens=False).input_ids.data[0].tolist()
        size = {}
        for task, data in json.loads(listed.read_text(encoding="utf-8")).items():
            for x in data["items"]:
                # The scorer needs the shared start once and the rest of every choice.
                ids = [encode(f"{x['prompt']} {c}") for c in x["choices"]]
                common = 0
                while all(len(s) > common and s[common] == ids[0][common] for s in ids):
                    common += 1
                size.setdefault(task, {})[x["row"]] = common + sum(len(s) - common for s in ids)
        (RAW / "tokens.json").write_text(json.dumps(size), encoding="utf-8")
        for task, s in size.items():
            v = sorted(s.values())
            print(task, len(v), "median", v[len(v) // 2], "largest", v[-1], "above 512:", sum(n > WINDOW for n in v))


if __name__ == "__main__":
    main()
