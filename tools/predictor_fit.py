"""Fit and choose the predictor on visits that already existed on 26 December 2026. Launches nothing.

    python -B tools/predictor_fit.py     writes tools/peak_predictor.json and runs/predictor_2026_12/fit*.csv
"""

import csv
import json
from pathlib import Path

import numpy as np

import peak_predictor as pp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "predictor_2026_12"
SOURCES = ("reframe_2026_12", "final_2026_12")
SWITCHED_OFF = "switch"          # visits with GGML_CPU_TILED_MM=0: no workspace whatever the format


def conditions():
    """One row per file and setting, the mean of its visits. The model path comes from the receipt, or from the size and formats
    saved with the visit when the file itself was deleted."""
    found = {}
    for source in SOURCES:
        for r in csv.DictReader(open(ROOT / "runs" / source / "visits.csv", encoding="utf-8")):
            if not r["status"].startswith("completed"):
                continue
            argv = json.loads((ROOT / r["receipt"]).read_text(encoding="utf-8"))["argv"]
            at = lambda flag: int(argv[argv.index(flag) + 1])
            key = (source, r["group"], r["file"], at("-c"), at("-t"))
            found.setdefault(key, {"path": argv[argv.index("-m") + 1], "bytes": int(r["file_bytes"]), "peaks": []})["peaks"].append(
                int(r["peak_working_set_bytes"]) / pp.MB)
    small = pp.features(next((ROOT / "runs/raw/m1-foundation").glob("*/q5_k.gguf")))
    rows = []
    for (source, group, file, context, threads), v in found.items():
        # Files of the last task were deleted. All of them hold Q5_K or Q6_K matrices (exp1_maps.csv and tensor_formats.csv).
        f = pp.features(v["path"]) if Path(v["path"]).is_file() else {**small, "file_bytes": v["bytes"], "tiled_tensors": 1}
        if group == SWITCHED_OFF:
            f = {**f, "tiled_tensors": 0}
        p = pp.parts(f, context, threads, 1)
        rows.append({"source": source, "group": group, "file": file, "context": context, "threads": threads, "visits": len(v["peaks"]),
                     "model": f"{f['layers']} layers", "peak": float(np.mean(v["peaks"])), "layers": f["layers"], **p})
    return rows


VERSIONS = {
    "A: whole compute buffer": (lambda r: r["mask"], ["base", "workspace"]),
    "B: compute buffer without unused mask": (lambda r: 0, ["base", "workspace"]),
    "C: B, plus a cost per thread for every format": (lambda r: 0, ["base", "workspace", "thread"]),
    "D: B, with the workspace fixed at the reserved 512 KiB": (lambda r: 0.524288 * r["workspace_threads"], ["base"]),
    "E: B, without a workspace term": (lambda r: 0, ["base"]),
}
COLUMN = {"base": lambda r: 1.0, "workspace": lambda r: r["workspace_threads"], "thread": lambda r: r["threads"]}


def left_over(r, extra):
    return r["peak"] - r["file"] - r["kv"] - r["compute"] - r["output"] - extra(r)


def fit(rows, version):
    """Least squares. Each combination of model, context and threads has the same total weight."""
    extra, terms = VERSIONS[version]
    setting = [(r["model"], r["context"], r["threads"], bool(r["workspace_threads"])) for r in rows]
    w = np.sqrt([1 / setting.count(s) for s in setting])
    x = np.array([[COLUMN[t](r) for t in terms] for r in rows])
    y = np.array([left_over(r, extra) for r in rows])
    return dict(zip(terms, np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0].tolist()))


def error(r, version, k):
    extra, terms = VERSIONS[version]
    return sum(k[t] * COLUMN[t](r) for t in terms) - left_over(r, extra)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = conditions()
    settings = sorted({(r["model"], r["context"], r["threads"]) for r in rows})
    table = []
    for v in VERSIONS:
        k = fit(rows, v)
        cv = {s: np.mean([abs(error(r, v, fit([q for q in rows if (q["model"], q["context"], q["threads"]) != s], v)))
                          for r in rows if (r["model"], r["context"], r["threads"]) == s]) for s in settings}
        table.append({"version": v, "constants": len(k), **{f"{t}_mb": k.get(t) for t in COLUMN}, "cross_validated_mean_abs_error": float(np.mean(list(cv.values()))),
                      "cross_validated_worst_setting": max(cv.values()), "fitted_largest_error": max(abs(error(r, v, k)) for r in rows)})
        print({a: round(b, 3) if isinstance(b, float) else b for a, b in table[-1].items()})
        print("   ", {str(s): round(float(e), 2) for s, e in cv.items()})
    best = min(table, key=lambda t: t["cross_validated_mean_abs_error"])
    k = fit(rows, "B: compute buffer without unused mask")
    bare = fit(rows, "E: B, without a workspace term")
    print("lowest cross-validated error:", best["version"], "| conditions", len(rows), "| visits", sum(r["visits"] for r in rows))
    for name, data in (("fit_versions.csv", table), ("fit_data.csv", rows)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    (ROOT / "tools/peak_predictor.json").write_text(json.dumps({"base_mb": round(k["base"], 2), "workspace_mb_per_thread": round(k["workspace"], 3),
                                                               "base_without_workspace_term_mb": round(bare["base"], 2)}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
