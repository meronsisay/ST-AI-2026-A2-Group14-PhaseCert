"""Tables for runs/reframe_2026_12/. Reads saved receipts only and launches nothing. Safe to run after each batch."""

import math
import re
import sys
from pathlib import Path
from statistics import fmean, median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reframe as run

from phasecert import ram_pilot as pilot
from phasecert.cpu_corrective_report import native_visit
from phasecert.m2_protocol import read
from phasecert.m2_summary import write_csv
from phasecert.manifest import write_json

MB = 1_000_000
LOW, GAP, TOLERANCE = 190.4, 3.6, 1.5      # MB, fixed in PLAN.md before any visit
CAPS = (1500, 1600, 1700)
SEEDS = (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)
TASKS = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
PPL = TASKS[:2]
RESAMPLES, SEED = 10_000, 20261225
HIGH = {"q5_k", "q6_k"}


def save(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(run.OUT / name, [{k: row.get(k, "") for k in keys} for row in rows], keys)


def show(rows, keys=None):
    if rows:
        keys = keys or list(dict.fromkeys(k for r in rows for k in r))
        print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
        for r in rows:
            print("| " + " | ".join(f"{r.get(k):.3f}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys) + " |")
    print()


# --- visits

def visit_rows(group):
    """Every planned visit, including failed and missing ones."""
    path, rows = run.OUT / f"visits-{group}.json", []
    if not path.is_file():
        return rows
    data = read(path)
    with run.conditions(group):
        for plan in run.GROUPS[group]["rows"]:
            pack, source = run.pack_for(plan["file"]), data["visits"].get(plan["visit"])
            row = {"group": group, **plan}
            if source is None:
                rows.append({**row, "status": "not run" if pack else "file not built"})
                continue
            result = native_visit(data, plan["visit"], pack, archive=path, raw_root=run.RAW / f"visits-{group}")
            peak, ids = result.get("peak_working_set_bytes"), source["command_ids"]
            row.update(status=result["status"], reason=result.get("reason", ""), attempts=len(ids),
                       file_bytes=pack["total_file_bytes"], file_sha256=pack["sha256"], peak_working_set_bytes=peak,
                       peak_commit_bytes=result.get("peak_commit_bytes"),
                       overhead_mb=(peak - pack["total_file_bytes"]) / MB if peak else None,
                       available_ram_at_launch=data["launch_conditions"][plan["visit"]][-1]["available_physical_bytes"],
                       stderr=data["commands"][ids[-1]]["stderr"], receipt=result.get("receipt", ""))
            for work, values in result["workloads"].items():
                row.update({f"{work}_{k}": v for k, v in values.items()})
            rows.append(row)
    return rows


def valid(rows, name):
    return [r for r in rows if r["file"] == name and r.get("overhead_mb") is not None]


def summary(rows, name):
    found = valid(rows, name)
    if not found:
        return None
    values = [r["overhead_mb"] for r in found]
    return {"file": name, "file_mb": found[0]["file_bytes"] / MB, "visits": len(found), "mean": fmean(values),
            "median": median(values), "min": min(values), "max": max(values),
            "commit_overhead_mean": fmean((r["peak_commit_bytes"] - r["file_bytes"]) / MB for r in found)}


def formats(name):
    return {name} if name in run.UNIFORM else set(run.NEW[name]["map"])


def a1(rows):
    result = []
    for name in run.A1_FILES:
        row = summary(rows, name)
        if row:
            expected = LOW + (GAP if formats(name) & HIGH else 0)
            other = LOW + (0 if formats(name) & HIGH else GAP)
            close = abs(row["mean"] - expected)
            result.append({**row, "predicted": expected,
                           "holds": close <= TOLERANCE and close < abs(row["mean"] - other)})
    return result


def relative(rows, names, reference, gap_expected=GAP):
    """Gap to uniform Q4_K of the same model, against the predicted gap."""
    base, result = summary(rows, reference), []
    for name in names:
        row = summary(rows, name)
        if row and base:
            expected = gap_expected if formats(name) & HIGH else 0.0
            gap = row["mean"] - base["mean"]
            result.append({**row, "gap_to_q4_k": gap, "predicted_gap": expected, "holds": abs(gap - expected) <= TOLERANCE})
    return result


def calibration(rows, model, uniform, mixed):
    """Predict mixed peaks from the round-1 visit of each uniform file."""
    first = {fmt: next((r["overhead_mb"] for r in rows if r["file"] == name and r["round"] == 1
                        and r.get("overhead_mb") is not None), None) for fmt, name in uniform.items()}
    result = []
    for name in mixed:
        row, needed = summary(rows, name), [first[f] for f in formats(name)]
        if row and None not in needed and first["q4_k"] is not None:
            peak = row["file_mb"] + row["mean"]
            per_format, constant = row["file_mb"] + max(needed), row["file_mb"] + first["q4_k"]
            result.append({"model": model, "file": name, "measured_mean_peak_mb": peak,
                           "per_format_prediction_mb": per_format, "per_format_error_mb": per_format - peak,
                           "q4_k_constant_prediction_mb": constant, "q4_k_constant_error_mb": constant - peak,
                           "worst_visit_error_per_format_mb": per_format - row["file_mb"] - row["max"],
                           "worst_visit_error_q4_k_constant_mb": constant - row["file_mb"] - row["max"]})
    return result


def logged_buffers(rows):
    result = {}
    for row in rows:
        if row.get("stderr"):
            text = (run.ROOT / row["stderr"]).read_text(encoding="utf-8", errors="replace")
            sizes = dict((k.strip(), float(v)) for k, v in
                         re.findall(r"CPU\w*\s+(model|output|KV|compute) buffer size\s*=\s*([\d.]+) MiB", text))
            result.setdefault((row["group"], row["file"]), []).append(sizes)
    out = []
    for (group, name), values in result.items():
        out.append({"group": group, "file": name, **{f"{k}_mib": values[0].get(k) for k in ("model", "KV", "compute", "output")},
                    "same_in_every_visit": all(v == values[0] for v in values)})
    return out


# --- scores

def saved_scores():
    """Per-item and per-window values for files scored earlier, from the follow-up's read-only index."""
    folder = run.ROOT / "audit_2026_12/followup"
    sys.path.insert(0, str(folder))
    import scores as old

    supplement = read(run.ROOT / "runs/manifests/cpu-de-final-supplement-v1-results.json")
    added = {r["sha256"]: r["tasks"]["arc_easy"]["scores"][0] for r in supplement["expanded_native"]}
    for seed in SEEDS:
        arm = supplement["expanded_ablation"][str(seed)]["hard_verified"]
        added[arm["sha256"]] = arm["added_receipts"]["arc_easy"][0]

    def pieces(sha, part, task):
        if part == "option_a" and task == "arc_easy":
            return [read(run.ROOT / added[sha]["path"])["measurement"]] if sha in added else [None]
        return [x and x[1] for x in old.receipts(sha, part, task)]
    return pieces, old


def vector(pieces, task):
    if not pieces or any(x is None for x in pieces):
        return None
    values = []
    for m in pieces:
        if task in PPL:
            c = [x["cumulative_ppl"] for x in m["chunks"]]
            values += [(i + 1) * math.log(c[i]) - (i * math.log(c[i - 1]) if i else 0) for i in range(len(c))]
        else:
            values += [float(x["correct"]) for x in m["items"]]
    return np.array(values)


def panel_vector(getter, panel, task):
    parts = [vector(getter(part, task), task) for part in (("original",) if panel == "original" else ("original", "option_a"))]
    return None if any(p is None for p in parts) else np.concatenate(parts)


def headline(values, task):
    return math.exp(values.mean()) if task in PPL else 100 * values.mean()


def bootstrap(first, second, task, rng):
    """Paired resampling of windows or items. The seven mixed files are averaged within each item first."""
    d = (np.mean(first, axis=0) - np.mean(second, axis=0)).round(12)
    means = d[rng.integers(0, len(d), (RESAMPLES, len(d)))].mean(axis=1)
    p = min(1.0, 2 * min((means <= 1e-12).sum() + 1, (means >= -1e-12).sum() + 1) / (RESAMPLES + 1))
    change = (lambda x: 100 * (math.exp(x) - 1)) if task in PPL else (lambda x: 100 * x)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"n": len(d), "difference": change(d.mean()), "ci_low": change(low), "ci_high": change(high), "p": p,
            "unit": "% PPL (negative favours the llama.cpp file)" if task in PPL else "points (positive favours the llama.cpp file)"}


def holm(rows):
    top = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        top = max(top, min(1.0, (len(rows) - i) * row["p"]))
        row["p_holm"] = top


def part_b(visits, a1_rows):
    if not (run.OUT / "scores.json").is_file():
        return
    pieces, old = saved_scores()
    new = read(run.OUT / "scores.json")
    getters = {name: [lambda part, task, n=name: [x and x["measurement"] for x in new[n].get(part, {}).get(task, [])]] for name in new}
    shas = {f"uniform {f}": [old.UNIFORM[f]] for f in ("q4_k", "q5_k", "q8_0")}
    shas |= {f"our mixed {cap}": [old.hard(cap, s)["sha256"] for s in SEEDS] for cap in CAPS}
    shas["our matched DE"] = [old.matched(s, "phasecert_de")["pack"]["sha256"] for s in SEEDS]
    getters |= {name: [lambda part, task, h=sha: pieces(h, part, task) for sha in group] for name, group in shas.items()}

    def vectors(name, panel, task):
        found = [panel_vector(g, panel, task) for g in getters[name]]
        return None if any(v is None for v in found) else np.array(found)

    fixed = old.BUDGET["historical_fixed"]
    table = []
    for name in getters:
        row = {"file": name, "source": "this check" if name in new else "saved"}
        if name in new:
            found = valid(visits, name)
            if found:
                row |= {"file_mb": found[0]["file_bytes"] / MB, "peak_mb": fmean(r["peak_working_set_bytes"] for r in found) / MB,
                        "max_peak_mb": max(r["peak_working_set_bytes"] for r in found) / MB, "visits": len(found),
                        **{f"{w}_tok_s": fmean(r[f"{w}_decode_tokens_per_second"] for r in found) for w in ("short", "long")}}
        elif name == "our matched DE":
            cases = [old.matched(s, "phasecert_de") for s in SEEDS]
            row |= {"file_mb": fmean(c["pack"]["total_file_bytes"] for c in cases) / MB}
        else:
            cases = ([fixed[name[8:]]["1600000000"]] if name.startswith("uniform") else [old.hard(int(name[-4:]), s) for s in SEEDS])
            row |= {"file_mb": fmean(c["file_bytes"] for c in cases) / MB,
                    "peak_mb": fmean(c["metrics"]["peak_working_set_bytes"]["mean"] for c in cases) / MB,
                    "max_peak_mb": max(c["metrics"]["peak_working_set_bytes"]["range"][1] for c in cases) / MB,
                    "visits": 2 * len(cases),
                    **{f"{w}_tok_s": fmean(c["metrics"][f"{w}_decode_tokens_per_second"]["mean"] for c in cases) for w in ("short", "long")}}
        for panel in ("original", "expanded"):
            for task in TASKS:
                v = vectors(name, panel, task)
                row[f"{panel}_{task}"] = None if v is None else fmean(headline(x, task) for x in v)
        table.append(row)
    save("part_b.csv", table)
    show(table, ["file", "file_mb", "peak_mb", "max_peak_mb", "short_tok_s", "long_tok_s", *(f"expanded_{t}" for t in TASKS)])
    show(table, ["file", *(f"original_{t}" for t in TASKS)])

    fits = []
    for cap in CAPS:
        options = [r for r in table if (r.get("max_peak_mb") or math.inf) <= cap
                   and not (r["file"].startswith("our mixed") and r["file"] != f"our mixed {cap}")]
        for panel in ("original", "expanded"):
            for task in PPL:
                scored = sorted((r[f"{panel}_{task}"], r["file"]) for r in options if r[f"{panel}_{task}"] is not None)
                fits.append({"cap_mb": cap, "panel": panel, "corpus": task, "fits": "; ".join(f"{f} ({v:.3f})" for v, f in scored),
                             "lowest": scored[0][1] if scored else "", "fits_but_not_scored_on_panel":
                             "; ".join(r["file"] for r in options if r[f"{panel}_{task}"] is None)})
    save("part_b_caps.csv", fits)
    show(fits)

    rng, tests = np.random.default_rng(SEED), []
    for name in new:
        for other in [n for n in getters if n not in new and n != "uniform q8_0"]:
            for panel in ("original", "expanded"):
                family = []
                for task in TASKS:
                    a, b = vectors(name, panel, task), vectors(other, panel, task)
                    if a is not None and b is not None:
                        family.append({"file": name, "against": other, "panel": panel, "endpoint": task, **bootstrap(a, b, task, rng)})
                holm(family)
                tests += family
    save("part_b_bootstrap.csv", tests)
    show([t for t in tests if t["p_holm"] < 0.05])
    print(f"{len(tests)} paired tests; {sum(t['p_holm'] < 0.05 for t in tests)} below 0.05 after Holm within each family of up to five\n")


def main():
    rows = {g: visit_rows(g) for g in run.GROUPS}
    every = [r for group in rows.values() for r in group]
    if not every:
        print("No visits yet")
        return
    save("visits.csv", every)
    show([{"group": g, "planned": len(run.GROUPS[g]["rows"]), "valid": sum(r.get("overhead_mb") is not None for r in v)}
          for g, v in rows.items()])
    tables = {"a1_overhead.csv": a1(rows["a1"]),
              "a2_context.csv": relative(rows["a2"], ["q4_k", "q5_k"], "q4_k"),
              "a3_second_model.csv": relative(rows["a3"], list(run.A3_NEW), "3b-q4_k"),
              "a4_calibration.csv": calibration(rows["a1"], "Qwen2.5-1.5B", {f: f for f in run.UNIFORM}, list(run.A1_NEW))
              + calibration(rows["a3"], "Qwen2.5-3B", {f: f"3b-{f}" for f in run.UNIFORM}, ["3b-alt-q4_k-q5_k"]),
              "a5_logged_buffers.csv": logged_buffers(every),
              "a5_switch_off.csv": [{**r, "workspace": state} for state, g, gap in (("on", "a1", GAP), ("off", "switch", 0.0))
                                    for r in relative(rows[g], ["q4_k", "q5_k"], "q4_k", gap)],
              "part_b_overhead.csv": [s for s in (summary(rows["b"], n) for n in run.B_NEW) if s]}
    for name, table in tables.items():
        if table:
            save(name, table)
            print(name)
            show(table)
    recorded = [read(p) for p in sorted((run.OUT / "files").glob("*.json"))]
    if recorded:
        save("tensor_formats.csv", [{"file": f["name"], "tensor": t, "format": v[0], "bytes": v[1]}
                                    for f in recorded for t, v in f["tensors"].items()])
    part_b(rows["b"], rows["a1"])
    write_json(run.OUT / "summary.json", tables)


if __name__ == "__main__":
    main()
