"""Tables for runs/predictor_2026_12/. Reads saved results only and never refits. python -B tools/predictor_analysis.py"""

import csv
import json
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peak_predictor as pp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/predictor_2026_12"
PREDICTORS = {"p1_file_size": "File size alone", "p2_file_plus_190.8": "File size + 190.8 MB", "p3_no_workspace_term": "Our formula without the workspace term, base refitted",
              "p3b_term_removed_only": "Our formula, workspace term removed, same base", "p4_gguf_parser": "gguf-parser-go v0.32.0, UMA figure",
              "p4b_gguf_parser_nonuma": "gguf-parser-go v0.32.0, non-UMA figure", "p5_fit_params": "llama-fit-params b12900, full table", "p5b_fit_params_line": "llama-fit-params b12900, printed line", "p6_full_formula": "Our full formula"}
TARGET_MEAN, TARGET_MAX = 2.0, 5.0
LINUX_Q4_8_ON_4 = 184.715          # mean of 26 December, runs/final_2026_12/exp4_linux.csv
KNOWN = {("q4_k", 4, False): 190.60, ("q5_k", 4, False): 192.24, ("q4_k", 8, False): 190.70, ("q5_k", 8, False): 193.97, ("q5_k", 8, True): 190.68}


def load(name):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def save(name, rows):
    if rows:
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def scores(errors):
    """Error is predicted minus measured, so a negative error is an underestimate."""
    return {"visits": len(errors), "mean_abs_error": fmean(map(abs, errors)), "largest_abs_error": max(map(abs, errors)),
            "largest_underestimate": max(0.0, -min(errors)), "mean_error": fmean(errors)}


def compare(rows, columns):
    table = []
    for part, chosen in (("all", rows), ("with workspace", [r for r in rows if r["workspace_expected"] == "True"]),
                         ("without workspace", [r for r in rows if r["workspace_expected"] != "True"])):
        if chosen:
            table += [{"setups": part, "predictor": name, **scores([r[f"error_{key}"] for r in chosen])} for key, name in columns.items()]
    return table


def windows(part, letter):
    predicted = {r["name"]: r for r in csv.DictReader(open(OUT / "predictions.csv", encoding="utf-8")) if r["part"] == letter}
    rows = []
    for v in load(f"visits-{part}.json"):
        p = predicted[v["name"]]
        row = {k: v[k] for k in ("visit", "group", "file", "context", "threads", "slots", "round", "attempt", "status")}
        row.update(reason=v.get("reason", ""), workspace_expected=p["workspace_expected"], file_mb=int(p["file_bytes"]) / pp.MB)
        if v["status"] == "completed":
            row.update(peak_mb=v["peak_mb"], overhead_mb=v["overhead_mb"], commit_mb=v["commit_bytes"] / pp.MB, short_tok_s=v["short_tok_s"], long_tok_s=v["long_tok_s"])
            row.update({k: float(p[k]) for k in PREDICTORS})
            row.update({f"error_{k}": float(p[k]) - v["peak_mb"] for k in PREDICTORS})
        rows.append(row)
    return rows


def part_a():
    rows = windows("a", "A")
    good = [r for r in rows if r["status"] == "completed"]
    save("a_visits.csv", rows)
    if not good:
        return
    table = compare(good, PREDICTORS)
    save("a_predictors.csv", table)
    names = list(dict.fromkeys(r["visit"].rsplit("-", 1)[0] for r in good))
    save("a_setups.csv", [{**{k: s[0][k] for k in ("group", "file", "context", "threads", "slots", "workspace_expected")}, "visits": len(s),
                           "measured_mb": fmean(r["peak_mb"] for r in s), "spread_mb": max(r["peak_mb"] for r in s) - min(r["peak_mb"] for r in s),
                           "predicted_mb": s[0]["p6_full_formula"], **{f"error_{k[:3].strip('_')}": fmean(r[f"error_{k}"] for r in s) for k in PREDICTORS}}
                          for n in names for s in [[r for r in good if r["visit"].rsplit("-", 1)[0] == n]]])
    for r in table:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
    full = next(r for r in table if r["setups"] == "all" and r["predictor"] == PREDICTORS["p6_full_formula"])
    print("TARGET MET" if full["mean_abs_error"] <= TARGET_MEAN and full["largest_abs_error"] <= TARGET_MAX else "TARGET MISSED")


def part_b():
    rows = load("visits-b.json")
    save("b_visits.csv", [{k: v for k, v in r.items() if k != "system_info"} for r in rows])
    good = [r for r in rows if r["status"] == "completed"]
    table = []
    for g in dict.fromkeys(r["group"] for r in good):
        of = {f: [r["overhead_mb"] for r in good if r["group"] == g and r["file"] == f] for f in ("q4_k", "q5_k")}
        q4 = fmean(of["q4_k"]) if of["q4_k"] else LINUX_Q4_8_ON_4
        table.append({"group": g, **{f"{f}_{k}": (fn(v) if v else None) for f, v in of.items() for k, fn in (("visits", len), ("mean", fmean), ("min", min), ("max", max))},
                      "q4_k_source": "this part" if of["q4_k"] else "26 December, 8 threads on 4 processors", "gap_mb": fmean(of["q5_k"]) - q4 if of["q5_k"] else None})
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in table[-1].items()})
    save("b_gaps.csv", table)


def part_c():
    rows = windows("c", "C")
    save("c_visits.csv", rows)
    good = [r for r in rows if r["status"] == "completed"]
    first = next((r for r in good if r["visit"] == "llama-q4_k-c1280-t8-s1-1"), None)
    if not first:
        return
    base = json.loads(pp.COEFFICIENTS.read_text(encoding="utf-8"))["base_mb"]
    shift = first["peak_mb"] - first["p6_full_formula"]
    rest = [r for r in good if r is not first]
    for r in rest:
        r["error_calibrated"] = r["error_p6_full_formula"] + shift
        r["error_calibrated_no_workspace"] = r["error_p3b_term_removed_only"] + shift
    save("c_visits.csv", [{**r, "calibration_visit": r is first} for r in rows])
    table = compare(good, PREDICTORS)
    table += [{**t, "setups": t["setups"] + ", calibrated"} for t in compare(rest, {"calibrated": "Our full formula, base from one Q4_K visit",
                                                                                   "calibrated_no_workspace": "The same without the workspace term"})]
    save("c_predictors.csv", table)
    print("Llama base from the first visit:", round(base + shift, 2), "against", base)
    for r in table:
        if "Our" in r["predictor"] or "same" in r["predictor"]:
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


def part_d():
    rows = []
    for path in sorted((OUT / "kit_results").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for v in data["visits"]:
            rows.append({"result": path.stem, **data["machine"], **v})
    save("d_visits.csv", rows)
    table = []
    for result in dict.fromkeys(r["result"] for r in rows):
        mine = [r for r in rows if r["result"] == result and r["status"] == "completed"]
        mean = {}
        for r in mine:
            mean.setdefault((r["file"], r["threads"], r["tiled_path_off"]), []).append(r["overhead_mb"])
        mean = {k: fmean(v) for k, v in mean.items()}
        for (file, threads, off), value in sorted(mean.items()):
            known = KNOWN.get((file, threads, off))
            table.append({"result": result, "processor": mine[0]["processor"], "cpu_library": mine[0]["cpu_library"], "file": file, "threads": threads,
                          "tiled_path_off": off, "overhead_mb": value, "gap_to_q4_k_mb": value - mean[("q4_k", threads, False)] if ("q4_k", threads, False) in mean else None,
                          "this_laptop_known_mb": known, "difference_mb": value - known if known else None})
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in table[-1].items()})
    save("d_summary.csv", table)


if __name__ == "__main__":
    for step in (part_a, part_b, part_c, part_d):
        print("---", step.__name__)
        step()
