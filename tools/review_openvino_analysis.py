"""Tables for part 4 of the review task. Fixed in PLAN.md before the first run. Launches nothing."""

import json
import math
import sys
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_openvino as ro
from review_llama_analysis import save
from reframe_analysis import SEED, bootstrap, holm

CAPS = (1500, 1600, 1700)


def main():
    data = json.loads(ro.STATE.read_text(encoding="utf-8"))
    done, table, visits = data["done"], [], []
    for name in ("int4", "int4-no-mapping", "int4-own", "int8", "mixed-1", "mixed-2"):
        rows = [done[f"memory {name} {r}"] for r in (1, 2, 3) if f"memory {name} {r}" in done]
        if not rows:
            continue
        for i, r in enumerate(rows, 1):
            visits.append({"model": name, "process": i, **{k: v for k, v in r.items() if k not in ("requests", "versions")}})
        folder, score = ro.MODELS / f"ov-{name.replace('-no-mapping', '')}", done.get(f"score {name}")
        peaks = [r["peak_working_set_bytes"] / 1e6 for r in rows]
        table.append({"model": name, "processes": len(rows), "model_mb": ro.size_mb(folder), "peak_mb": fmean(peaks), "max_peak_mb": max(peaks), "peak_commit_mb": fmean(r["peak_commit_bytes"] for r in rows) / 1e6,
                      "end_working_set_mb": fmean(r["end_working_set"] for r in rows) / 1e6, "before_load_mb": fmean(r["before_load_working_set"] for r in rows) / 1e6,
                      **{f"fits_{c}": max(peaks) <= c for c in CAPS}, "short_tok_s": fmean(r["short_tok_s"] for r in rows), "long_tok_s": fmean(r["long_tok_s"] for r in rows),
                      **({k: math.exp(fmean(v)) for k, v in score["nll"].items()} if score else {})})
    save("part4_visits.csv", visits)
    save("part4_models.csv", table)
    last = max((t["attempt"] for t in data.get("mixed_tries", []) if f"score mixed-{t['attempt']}" in done), default=None)
    pairs = [("int4", "uniform q4_k"), ("int4-own", "uniform q4_k"), *([(f"mixed-{last}", "mixed 1500")] if last else [])]
    rng, tests = np.random.default_rng(SEED), []
    for first, second in pairs:
        if f"score {first}" in done:
            other = ro.saved(second)
            for corpus, values in done[f"score {first}"]["nll"].items():
                row = bootstrap(np.array([values]), other[corpus][None], corpus, rng)
                row["unit"] = "% perplexity (negative favours OpenVINO)"
                tests.append({"first": first, "second": second, "corpus": corpus, **row})
    holm(tests)
    if tests:
        save("part4_tests.csv", tests)


if __name__ == "__main__":
    main()
