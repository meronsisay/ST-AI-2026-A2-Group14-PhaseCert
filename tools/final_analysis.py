"""Tables for runs/final_2026_12/. Reads saved receipts only and launches nothing. Safe to run at any time.

    python -B tools/final_analysis.py
"""

import sys
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_runs as run
import reframe as base
import reframe_analysis as old

from phasecert.m2_protocol import read

MB, SEEDS, TASKS, PPL = 1_000_000, run.SEEDS, old.TASKS, old.PPL
ACCURACY = TASKS[2:]
SPAN = 4                                   # neighbouring windows in one span
THREAD_TOLERANCE, OVERHEAD, OVERHEAD_TOLERANCE = 0.8, 194.0, 1.5       # MB, fixed in PLAN.md
GAP = {4: 1.7, 8: 3.3, 16: 6.6}
RESERVED = {4: 2.1, 8: 4.2, 16: 8.4}
OTHER = 3.3


class Scores:
    """Per-window and per-item values for one model, by panel and task."""

    def __init__(self):
        self.saved, self.index = old.saved_scores()
        self.earlier = read(base.ROOT / "runs/reframe_2026_12/scores.json")
        self.new = {}
        for name in ("scores-exp1.json", "scores-exp3.json", "scores-optional.json"):
            path = base.OUT / name
            self.new |= read(path) if path.is_file() else {}
        self.names = {row["sha256"]: row["name"] for row in run.missing_files()}

    def pieces(self, name, part, task):
        if name in self.new:
            return [x and x["measurement"] for x in self.new[name].get(part, {}).get(task, [])]
        if name in self.earlier:
            return [x and x["measurement"] for x in self.earlier[name].get(part, {}).get(task, [])]
        if name.startswith("uniform-"):
            return self.saved(self.index.UNIFORM[name[8:]], part, task)
        if not name.startswith("mixed-"):
            return [None]                         # not scored yet
        _, cap, seed = name.split("-")            # "mixed-1500-2026121603", a saved file without a matrix
        sha = run.saved_case(int(cap), int(seed))["sha256"]
        if part == "option_a" and sha in self.names:
            return self.pieces(self.names[sha], part, task) if self.names[sha] in self.new else [None]
        return self.saved(sha, part, task)

    def matrix(self, group, panel, task):
        """One row per draw, so a map shared by two draws counts twice."""
        rows = [old.panel_vector(lambda part, t, n=name: self.pieces(n, part, t), panel, task) for name in group]
        return None if any(r is None for r in rows) else np.array(rows)


def groups():
    result = {"A": [run.file_for("a", s) for s in SEEDS], "B": [run.file_for("b", s) for s in SEEDS],
              "C": ["c-uniform-q5_k"], "Q5_K_M": [run.Q5_K_M], "optional 1600": [run.file_for("o", s) for s in SEEDS]}
    result |= {f"mixed {cap}": [f"mixed-{cap}-{s}" for s in SEEDS] for cap in old.CAPS}
    result |= {f"uniform {f}": [f"uniform-{f}"] for f in ("q4_k", "q5_k")}
    return result | {name: [name] for name in base.B_NEW if name != run.Q5_K_M}


def compare(scores, first, second, tasks, *, panel="expanded", spans=False, label=""):
    """Paired bootstrap of first minus second. Holm correction covers the rows returned by one call."""
    members, rng, rows = groups(), np.random.default_rng(old.SEED), []
    for task in tasks:
        a, b = (scores.matrix(members[g], panel, task) for g in (first, second))
        if a is None or b is None:
            continue
        if spans:
            a, b = (x.reshape(len(x), -1, SPAN).mean(axis=2) for x in (a, b))
        row = old.bootstrap(a, b, task, rng)
        row["unit"] = "% perplexity (negative favours the first)" if task in PPL else "points (positive favours the first)"
        rows.append({"comparison": label or f"{first} against {second}", "first": first, "second": second, "panel": panel,
                     "endpoint": task, "resampled": "spans of four windows" if spans else "windows or items", **row})
    old.holm(rows)
    return rows


# --- memory

def visit_table():
    rows = []
    for group in run.GROUPS:
        for row in old.visit_rows(group):
            if row.get("receipt"):
                if run.launched_threads(read(base.ROOT / row["receipt"])) != row.get("threads", 8):
                    raise ValueError(f"{row['visit']} ran with another thread count")
            rows.append(row)
    return rows


def threads(rows):
    result = []
    for count in run.THREADS:
        found = {f: old.summary([r for r in rows if r["group"] == "exp2" and r["threads"] == count], f) for f in ("q4_k", "q5_k")}
        if not all(found.values()):
            continue
        gap = found["q5_k"]["mean"] - found["q4_k"]["mean"]
        commit = found["q5_k"]["commit_overhead_mean"] - found["q4_k"]["commit_overhead_mean"]
        result.append({"threads": count, **{f"{f}_{k}": found[f][k] for f in found for k in ("visits", "mean", "min", "max")},
                       "gap_mb": gap, "predicted_gap_mb": GAP[count], "holds": abs(gap - GAP[count]) <= THREAD_TOLERANCE,
                       "other_cause_gap_mb": OTHER, "fits_other_cause": abs(gap - OTHER) <= THREAD_TOLERANCE,
                       "commit_gap_mb": commit, "predicted_commit_gap_mb": RESERVED[count],
                       "commit_holds": abs(commit - RESERVED[count]) <= THREAD_TOLERANCE})
    return result


def overheads(rows):
    result = []
    for name in dict.fromkeys(r["file"] for r in rows if r["group"] == "exp1"):
        row = old.summary([r for r in rows if r["group"] == "exp1"], name)
        if row:
            result.append({**row, "predicted": OVERHEAD, "holds": abs(row["mean"] - OVERHEAD) <= OVERHEAD_TOLERANCE})
    return result


# --- quality

def quality(scores, rows):
    """Means over draws. File size, peak and speed of A, B, C and Q5_K_M come from this session's visits."""
    fixed, table = scores.index.BUDGET["historical_fixed"], []
    earlier = {r["file"]: r for r in csv_rows(base.ROOT / "runs/reframe_2026_12/part_b.csv")}
    for group, names in groups().items():
        row = {"model": group, "draws": len(names), "distinct_files": len(set(names))}
        found = [[r for r in rows if r["group"] == "exp1" and r["file"] == n and r.get("overhead_mb") is not None] for n in names]
        if all(found):
            row |= {"visits": sum(len(f) for f in {n: f for n, f in zip(names, found)}.values()), "measured": "this session",
                    "file_mb": fmean(f[0]["file_bytes"] for f in found) / MB,
                    "peak_mb": fmean(fmean(r["peak_working_set_bytes"] for r in f) for f in found) / MB,
                    "max_peak_mb": max(r["peak_working_set_bytes"] for f in found for r in f) / MB,
                    **{f"{w}_tok_s": fmean(fmean(r[f"{w}_decode_tokens_per_second"] for r in f) for f in found) for w in ("short", "long")}}
        elif group in base.B_NEW or group == "Q5_K_M":
            row |= {k: float(earlier[names[0]][k]) for k in ("file_mb", "peak_mb", "max_peak_mb", "short_tok_s", "long_tok_s")}
            row["measured"] = "24 December"
        elif group.startswith(("mixed", "uniform")):
            cases = ([fixed[group[8:]]["1600000000"]] if group.startswith("uniform") else [run.saved_case(int(group[-4:]), s) for s in SEEDS])
            row |= {"measured": "earlier sessions", "file_mb": fmean(c["file_bytes"] for c in cases) / MB,
                    "peak_mb": fmean(c["metrics"]["peak_working_set_bytes"]["mean"] for c in cases) / MB,
                    "max_peak_mb": max(c["metrics"]["peak_working_set_bytes"]["range"][1] for c in cases) / MB,
                    **{f"{w}_tok_s": fmean(c["metrics"][f"{w}_decode_tokens_per_second"]["mean"] for c in cases) for w in ("short", "long")}}
        for panel in ("original", "expanded"):
            for task in TASKS:
                values = scores.matrix(names, panel, task)
                each = None if values is None else [old.headline(v, task) for v in values]
                row[f"{panel}_{task}"] = fmean(each) if each else None
                if len(names) > 1:
                    row[f"{panel}_{task}_sd"] = stdev(each) if each else None
        table.append(row)
    return table


def csv_rows(path):
    import csv

    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def by_draw(scores):
    rows = []
    for group in ("A", "B", "mixed 1500", "mixed 1700", "mixed 1600", "optional 1600"):
        for seed, name in zip(SEEDS, groups()[group]):
            values = {t: scores.matrix([name], "expanded", t) for t in TASKS}
            if all(v is not None for v in values.values()):
                rows.append({"model": group, "draw": seed, "file": name, **{t: old.headline(v[0], t) for t, v in values.items()}})
    return rows


def caps(table):
    """Which models fit each cap on every visit, ordered by expanded-panel perplexity."""
    result = []
    for cap in old.CAPS:
        options = [r for r in table if r.get("max_peak_mb") and r["max_peak_mb"] <= cap
                   and not (r["model"].startswith("mixed") and r["model"] != f"mixed {cap}")]
        for task in PPL:
            ranked = sorted((r[f"expanded_{task}"], r["model"]) for r in options if r[f"expanded_{task}"] is not None)
            result.append({"cap_mb": cap, "corpus": task, "lowest": ranked[0][1] if ranked else "",
                           "ranking": "; ".join(f"{m} ({v:.3f})" for v, m in ranked),
                           "fits_but_not_scored": "; ".join(r["model"] for r in options if r[f"expanded_{task}"] is None)})
    return result


def tests_1(scores):
    main = compare(scores, "B", "Q5_K_M", PPL, label="MAIN: B against Q5_K_M")
    main += compare(scores, "B", "Q5_K_M", PPL, spans=True, label="MAIN, by span: B against Q5_K_M")
    other = compare(scores, "B", "Q5_K_M", ACCURACY, label="B against Q5_K_M, accuracy")
    for first, second in (("A", "Q5_K_M"), ("B", "C"), ("Q5_K_M", "C"), ("A", "mixed 1500")):
        other += compare(scores, first, second, TASKS)
    for second in ("Q5_K_M", "mixed 1600", "uniform q5_k"):
        other += compare(scores, "optional 1600", second, TASKS)
    return main + other


def tests_3(scores):
    result = compare(scores, "mixed 1500", "uniform q4_k", TASKS) + compare(scores, "mixed 1700", "uniform q5_k", TASKS)
    result += compare(scores, "mixed 1500", "uniform q4_k", PPL, spans=True) + compare(scores, "mixed 1700", "uniform q5_k", PPL, spans=True)
    for cap in (1500, 1700):
        for name in base.B_NEW:
            result += compare(scores, f"mixed {cap}", "Q5_K_M" if name == run.Q5_K_M else name, TASKS)
    return result


def solver():
    data = run.MAPS
    return [{"draw": s, "file": run.file_for("b", s), "map_sha256": r["map_sha256"], **{f: r["block_counts"].get(f, 0) for f in base.UNIFORM},
             "tensor_and_header_bytes": r["file_bytes"], "bytes_below_limit": r["bytes_below_limit"],
             "surrogate_delta_kl": r["surrogate_delta_kl"], "uniform_q5_k_delta_kl": r["uniform_q5_k_delta_kl"],
             "de_exact_matches_of_30": r["de_exact_matches"], "map": " ".join(r["map"])} for s, r in data["draws"].items()]


def main():
    with run.configured():
        rows = visit_table()
        scores = Scores()
        table = quality(scores, rows)
        output = {"visits.csv": rows, "exp1_maps.csv": solver(), "exp1_overhead.csv": overheads(rows),
                  "exp1_tests.csv": tests_1(scores), "exp2_threads.csv": threads(rows), "exp3_tests.csv": tests_3(scores),
                  "quality_and_memory.csv": table, "quality_by_draw.csv": by_draw(scores), "caps_expanded.csv": caps(table),
                  "buffers.csv": old.logged_buffers([{**r, "group": f"{r['group']} threads {r.get('threads', 8)}"} for r in rows]),
                  "tensor_formats.csv": [{"file": f["name"], "tensor": t, "format": v[0], "bytes": v[1]}
                                         for f in map(read, sorted((base.OUT / "files").glob("*.json"))) for t, v in f["tensors"].items()]}
        for name, found in output.items():
            if found:
                old.save(name, found)
                print(name, len(found))
        for name in ("exp2_threads.csv", "exp1_overhead.csv"):
            old.show(output[name])
        old.show(output["quality_and_memory.csv"], ["model", "file_mb", "peak_mb", "max_peak_mb", "short_tok_s", "long_tok_s", *(f"expanded_{t}" for t in TASKS)])
        keys = ["comparison", "resampled", "endpoint", "difference", "ci_low", "ci_high", "p", "p_holm"]
        old.show(output["exp1_tests.csv"], keys)
        old.show(output["exp3_tests.csv"], keys)
        old.show(output["caps_expanded.csv"])


if __name__ == "__main__":
    main()
