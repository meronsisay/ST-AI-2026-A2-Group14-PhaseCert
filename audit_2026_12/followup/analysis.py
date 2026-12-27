"""Parts 1 and 2: mixed v best-fitting uniform, and item-level tests. Reads saved data only."""
import csv, math
import numpy as np
from statistics import fmean, stdev
from scipy.stats import binomtest, ttest_1samp
from scores import *
from common import table

SEED, B = 20261224, 10_000
def out(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / name, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

SUPP = read(M / "cpu-de-final-supplement-v1-results.json")
ARC = {r["sha256"]: r["tasks"]["arc_easy"]["scores"][0] for r in SUPP["expanded_native"]}
for s in SEEDS:
    a = SUPP["expanded_ablation"][str(s)]["hard_verified"]; ARC[a["sha256"]] = a["added_receipts"]["arc_easy"][0]

def block(sha, part, task):
    if part == "option_a" and task == "arc_easy":          # rescored with five answer slots, so a different key
        ref = ARC.get(sha)
        if ref is None: return [None]
        saved = read(ROOT / ref["path"])
        assert saved["measurement"] == ref["measurement"] and saved.get("artifact_sha256", sha) == sha
        rows = [(ref["path"], ref["measurement"])]
    else: rows = receipts(sha, part, task)
    if None not in rows and task in ACC_TASKS:
        assert [i["row"] for i in rows[0][1]["items"]] == [i["row"] for i in PANELS[part][task]["items"]]
    return rows

SOURCES = []
def vector(sha, panel, task):
    """Per-item correctness, or per-window mean NLL with a bound on its rounding error."""
    values, bounds = [], []
    for part in (("original",) if panel == "original" else ("original", "option_a")):
        for path, m in block(sha, part, task):
            SOURCES.append({"file_sha256": sha, "panel_part": part, "task": task, "receipt": path})
            if task in ACC_TASKS: values += [i["correct"] for i in m["items"]]; continue
            c = [x["cumulative_ppl"] for x in m["chunks"]]; assert len(c) == 4 and abs(c[-1] - m["ppl"]) < 1e-9
            for i in range(4):
                values.append((i + 1) * math.log(c[i]) - (i * math.log(c[i - 1]) if i else 0))
                bounds.append((i + 1) * 5e-5 / c[i] + (i * 5e-5 / c[i - 1] if i else 0))
    return np.array(values, float), (max(bounds) if bounds else 0.0)

FIXED = BUDGET["historical_fixed"]
q4, q5 = UNIFORM["q4_k"], UNIFORM["q5_k"]
COMP = {"1500: hard mixed v Q4_K": ([hard(1500, s)["sha256"] for s in SEEDS], [q4] * 7, ("original",)),
        "1600: hard mixed v Q5_K": ([hard(1600, s)["sha256"] for s in SEEDS], [q5] * 7, ("original", "expanded")),
        "1700: hard mixed v Q5_K": ([hard(1700, s)["sha256"] for s in SEEDS], [q5] * 7, ("original",)),
        "matched: DE v activation": ([matched(s, "phasecert_de")["pack"]["sha256"] for s in SEEDS],
                                     [matched(s, "activation")["pack"]["sha256"] for s in SEEDS], ("original", "expanded"))}

# --- choice of uniform model
rows = []
for name in ("q4_k", "q5_k", "q8_0", "fp16"):
    r = FIXED[name]["1600000000"]; p = [v["peak_working_set_bytes"] for v in r["visits"]]
    rows.append({"uniform": name, "file_bytes": r["file_bytes"], "peak_visits_bytes": " ".join(map(str, p)),
                 **{f"fits_{c}": max(p) <= c * 10**6 for c in (1500, 1600, 1700)},
                 "source": "cpu-de-budget-v1-results.json: historical_fixed." + name + ".1600000000.visits (" + ", ".join(v["receipt"] for v in r["visits"]) + ")"})
bench = [(i, c["peak_working_set_bytes"]) for i, c in enumerate(read(M / "m2.json")["commands"])
         if any(str(a).endswith("q6_k.gguf") for a in c["argv"]) and "llama-bench" in c["argv"][0] and c.get("peak_working_set_bytes")]
rows.append({"uniform": "q6_k", "file_bytes": read(M / "p1-p5-blocks.json")["uniform_packs"]["q6_k"]["total_file_bytes"],
             "peak_visits_bytes": "no server visit; llama-bench: " + " ".join(str(p) for _, p in bench), "fits_1500": False, "fits_1600": False,
             "fits_1700": False, "source": f"m2.json: commands {[i for i, _ in bench]} (different workload)"})
out("p1_uniform_choice.csv", rows); table(rows, ["uniform", "file_bytes", "peak_visits_bytes", "fits_1500", "fits_1600", "fits_1700"])

# --- part 1
P1, D1 = [], []
def quality(sha, panel, task):
    v, _ = vector(sha, panel, task); return math.exp(v.mean()) if task in PPL_TASKS else 100 * v.mean()
for comp, (A, U, panels) in list(COMP.items())[:3]:
    cap = int(comp[:4]); uname = comp[-4:].lower(); u = FIXED[uname][str(cap * 10**6)]
    H = [hard(cap, s) for s in SEEDS]
    def add(metric, panel, a, b, lower, src):
        d = [x - b for x in a]
        P1.append({"cap_mb": cap, "uniform": uname, "panel": panel, "metric": metric, "mixed_mean": fmean(a), "mixed_sd": stdev(a), "uniform_value": b,
                   "mean_difference": round(fmean(d), 12), "sd_difference": stdev(d), "favour_mixed": sum((x < 0) if lower else (x > 0) for x in d),
                   "tie": sum(x == 0 for x in d), "favour_uniform": sum((x > 0) if lower else (x < 0) for x in d), "distinct_mixed_files": len(set(A)), "source": src})
        for s, sha, x in zip(SEEDS, A, a): D1.append({"cap_mb": cap, "panel": panel, "metric": metric, "draw": s, "mixed_sha256": sha, "mixed": x, "uniform": b, "difference": x - b})
    for panel in panels:
        for t in TASKS:
            a = [quality(x, panel, t) for x in A]; b = quality(U[0], panel, t)
            if panel == "original":
                scale = 1 if t in PPL_TASKS else 100
                assert all(abs(x - scale * h["quality"][t]) < 1e-9 for x, h in zip(a, H)) and abs(b - scale * u["quality"][t]) < 1e-9
            add(t, panel, a, b, t in PPL_TASKS, f"score receipts in p2_sources.csv; equals cpu-de-budget-v1-results.json: cases.{cap}000000.<draw>.arms.hard_verified.quality.{t}" if panel == "original" else "score receipts in p2_sources.csv")
    for key, lower, f in (("peak_working_set_bytes", True, 1e6), ("short_decode_tokens_per_second", False, 1), ("long_decode_tokens_per_second", False, 1)):
        add(key.replace("_bytes", "_mb"), "deployment visits", [h["metrics"][key]["mean"] / f for h in H], u["metrics"][key]["mean"] / f, lower,
            f"cpu-de-budget-v1-results.json: cases.{cap}000000.<draw>.arms.hard_verified.metrics.{key}.mean; historical_fixed.{uname}")
out("p1_mixed_v_uniform.csv", P1); out("p1_by_draw.csv", D1)
table([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items() if k != "source"} for r in P1])

# --- part 2
def holm(ps):
    order = sorted(range(len(ps)), key=ps.__getitem__); adj = [0] * len(ps); top = 0
    for i, k in enumerate(order): top = max(top, min(1, (len(ps) - i) * ps[k])); adj[k] = top
    return adj
rng = np.random.default_rng(SEED); T, MC, R = [], [], []
for comp, (A, U, panels) in COMP.items():
    for panel in panels:
        fam, mc = [], []
        for t in TASKS:
            a = [vector(x, panel, t) for x in A]; b = [vector(x, panel, t) for x in U]
            d = np.mean([x[0] - y[0] for x, y in zip(a, b)], axis=0).round(12); n = len(d); unit = 1 if t in PPL_TASKS else 100
            boot = d[rng.integers(0, n, (B, n))].mean(axis=1).round(12) * unit
            p = min(1.0, 2 * min((1 + (boot <= 0).sum()), (1 + (boot >= 0).sum())) / (B + 1))
            est, se = round(d.mean(), 12) * unit, boot.std(ddof=1); lo, hi = np.percentile(boot, [2.5, 97.5])
            r = {"comparison": comp, "panel": panel, "endpoint": t, "unit": "mean NLL (nats/token)" if unit == 1 else "percentage points", "n_items_or_windows": n,
                 "draws": 7, "distinct_first_files": len(set(A)), "difference": est, "ci_low": lo, "ci_high": hi, "boot_se": se, "p_boot": p,
                 "favours": "neither" if est == 0 else ("first" if (est < 0) == (unit == 1) else "second")}
            if unit == 1:
                spans = d.reshape(-1, 4).mean(axis=1)
                r |= {"p_t_test_check": ttest_1samp(d, 0).pvalue, "spans_same_sign": f"{int((np.sign(spans) == np.sign(est)).sum())}/{len(spans)}",
                      "ppl_change_pct": 100 * (math.exp(est) - 1), "ppl_ci_low_pct": 100 * (math.exp(lo) - 1), "ppl_ci_high_pct": 100 * (math.exp(hi) - 1)}
                R.append({"comparison": comp, "panel": panel, "endpoint": t, "max_error_one_window_nats": max(x[1] for x in a + b),
                          "max_error_window_difference_nats": max(x[1] for x in a) + max(x[1] for x in b),
                          "max_error_mean_difference_nats": 2 * 5e-5 / min(math.exp(x[0][i:i+4].mean()) for x in a + b for i in range(0, n, 4)), "boot_se_nats": se})
            else:
                r["items_that_ever_differ"] = int((np.abs(np.array([x[0] - y[0] for x, y in zip(a, b)])).max(axis=0) > 0).sum())
                for s, x, y in zip(SEEDS, a, b):
                    f, g = int(((x[0] == 1) & (y[0] == 0)).sum()), int(((x[0] == 0) & (y[0] == 1)).sum())
                    mc.append({"comparison": comp, "panel": panel, "endpoint": t, "draw": s, "only_first_correct": f, "only_second_correct": g,
                               "p_exact": binomtest(f, f + g).pvalue if f + g else 1.0})
            for lab, z in (("mde80_raw05", 1.959964 + .841621), ("mde80_holm_first_step", 2.575829 + .841621)):
                r[lab] = z * se
                if unit == 1: r[lab + "_ppl_pct"] = 100 * (math.exp(z * se) - 1)
            fam.append(r)
        for r, h in zip(fam, holm([r["p_boot"] for r in fam])): r["p_holm"] = h
        for r, h in zip(mc, holm([r["p_exact"] for r in mc])): r["p_holm_21"] = h
        T += fam; MC += mc
out("p2_bootstrap.csv", T); out("p2_mcnemar.csv", MC); out("p2_rounding.csv", R)
out("p2_sources.csv", list({tuple(r.values()): r for r in SOURCES}.values()))
table([{k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items() if k not in ("unit", "draws")} for r in T])
print("McNemar tests", len(MC), "raw<.05", [(r["comparison"], r["panel"], r["endpoint"], r["draw"], r["only_first_correct"], r["only_second_correct"], round(r["p_exact"], 4), round(r["p_holm_21"], 3)) for r in MC if r["p_exact"] < .05], "min holm", min(r["p_holm_21"] for r in MC))
table([{k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items()} for r in R])
