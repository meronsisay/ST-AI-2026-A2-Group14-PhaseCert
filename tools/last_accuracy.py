"""Part D: PIQA, ARC-Easy and HellaSwag accuracy on more items, for five Qwen2.5-1.5B files.

    python -B tools/last_accuracy.py --items   write the item files, no model is started
    python -B tools/last_accuracy.py           score file after file, resumable, stops only between files
    python -B tools/last_accuracy.py --tables
"""

import csv
import json
import random
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import last_common as lc
import review_llama as rl
import review_quality as rq

from phasecert.cpu_quality import choice_binary, parse_choice

OUT, RAW, MODELS = lc.OUT, lc.OUT / "raw/part-d", lc.MODELS
TASKS, SEED, HELLASWAG, PIECE = ("piqa", "arc_easy", "hellaswag"), 20261227, 1500, 500
ORDER = ("q5_k_m-imatrix", "b-2026121603", "c-uniform-q5_k", "uniform-q4_k", "mixed-1500-2026121603")
PAIRS = (("b-2026121603", "q5_k_m-imatrix"), ("b-2026121603", "c-uniform-q5_k"), ("mixed-1500-2026121603", "uniform-q4_k"))


def earlier():
    """Rows of the 256 items per task that were used before."""
    found = {t: set() for t in TASKS}
    for _, task, _, spec in rl.panel():
        if "items" in spec:
            found[task] |= {x["row"] for x in spec["items"]}
    return found


def items():
    listed, used, spec = json.loads((RAW / "all-items.json").read_text(encoding="utf-8")), earlier(), {}
    for task in TASKS:
        every = {x["row"]: x for x in listed[task]["items"]}
        rows = sorted(every)
        if task == "hellaswag":
            others = [r for r in rows if r not in used[task]]
            rows = sorted(used[task] | set(random.Random(SEED).sample(others, HELLASWAG - len(used[task]))))
        if not used[task] <= set(rows):
            raise ValueError("An earlier item is missing")
        spec[task] = []
        for i in range(0, len(rows), PIECE):
            part = [every[r] for r in rows[i:i + PIECE]]
            path = RAW / f"{task}-{i // PIECE}.bin"
            path.write_bytes(choice_binary(part))
            spec[task].append({"path": path.relative_to(lc.ROOT).as_posix(), "sha256": lc.sha256(path), "items": [{"row": x["row"], "source_id": x["source_id"], "earlier": x["row"] in used[task]} for x in part]})
        print(task, len(rows), "items,", len(used[task]), "used before,", len(spec[task]), "pieces")
    lc.write_json(OUT / "part_d_items.json", spec)


def run(guard):
    spec, path = lc.read(OUT / "part_d_items.json"), OUT / "part_d_scores.json"
    saved, longest = lc.read(path) if path.is_file() else {}, timedelta(minutes=45)
    rl.RAW = rq.RAW = RAW
    rq.MODELS = MODELS
    for name in ORDER:
        mine = saved.setdefault(name, {"pieces": {}, "failures": []})
        if mine.get("complete"):
            continue
        if lc.left() < longest:
            raise TimeoutError(f"Not enough time for {name}")
        began = lc.clock()
        model, digest, _ = rq.obtain(name)
        guard.admit()
        for task in TASKS:
            for i, piece in enumerate(spec[task]):
                key = f"{task}-{i}"
                while key not in mine["pieces"]:
                    try:
                        payload = lc.ROOT / piece["path"]
                        if lc.sha256(payload) != piece["sha256"]:
                            raise ValueError("The item file differs from its record")
                        body = payload.read_bytes()
                        args = ["-m", model, "--binary-file" if b"\x1a" in body or b"\r\n" in body else "-f", payload, "-c", 512, "-b", 512, "-ub", 512, *rl.CPU, "--no-warmup",
                                "--multiple-choice", "--multiple-choice-tasks", 0, *(["--parallel", 5] if task == "arc_easy" else [])]
                        text, seconds = rl.tool("llama-perplexity", args, f"{name}-{key}", guard.check)
                        mine["pieces"][key] = {"correct": [x["correct"] for x in parse_choice(text, piece["items"])["items"]], "seconds": seconds}
                    except (lc.fr.PowerBlocked, lc.fr.SessionPause, TimeoutError):
                        raise
                    except Exception as error:
                        mine["failures"].append({"piece": key, "error": f"{type(error).__name__}: {error}"})
                        if sum(f["piece"] == key for f in mine["failures"]) >= 2:
                            raise RuntimeError(f"{name} {key} failed twice") from error
                    lc.write_json(path, saved)
        mine.update(complete=True, file_sha256=digest, minutes=(lc.clock() - began).total_seconds() / 60)
        lc.write_json(path, saved)
        longest = max(timedelta(minutes=1.15 * v["minutes"]) for v in saved.values() if v.get("complete"))
        print(name, "finished", f"{mine['minutes']:.1f} min", lc.clock().strftime("%H:%M"), flush=True)


def save(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tables():
    from reframe_analysis import bootstrap, holm
    spec, saved = lc.read(OUT / "part_d_items.json"), lc.read(OUT / "part_d_scores.json")
    done = [n for n in ORDER if saved.get(n, {}).get("complete")]
    right = {n: {t: np.array([c for i in range(len(spec[t])) for c in saved[n]["pieces"][f"{t}-{i}"]["correct"]], dtype=float) for t in TASKS} for n in done}
    info = {t: [x for piece in spec[t] for x in piece["items"]] for t in TASKS}
    old = {t: np.array([x["earlier"] for x in info[t]]) for t in TASKS}
    save("part_d_items.csv", [{"task": t, "row": x["row"], "used_before": x["earlier"], **{n: int(right[n][t][i]) for n in done}} for t in TASKS for i, x in enumerate(info[t])])
    save("part_d_scores.csv", [{"file": n, "task": t, "items": len(v), "accuracy": 100 * v.mean(), "accuracy_on_earlier_256": 100 * v[old[t]].mean(), "accuracy_on_new_items": 100 * v[~old[t]].mean() if (~old[t]).any() else ""} for n in done for t, v in right[n].items()])
    rng, tests = np.random.default_rng(SEED), []
    for a, b in PAIRS:
        for t in TASKS:
            if a in done and b in done:
                x, y = right[a][t], right[b][t]
                r = bootstrap(x[None], y[None], t, rng)
                error = 100 * (x - y).std(ddof=1) / len(x) ** 0.5
                # 80% power, two-sided 5%: 1.960 + 0.842 standard errors; with Holm's first step over nine tests: 2.773 + 0.842.
                tests.append({"first": a, "second": b, "task": t, **r, "unit": "points (positive favours the first file)", "only_first_right": int((x > y).sum()), "only_second_right": int((x < y).sum()),
                              "smallest_detectable_points": 2.802 * error, "smallest_detectable_after_holm_points": 3.615 * error})
    holm(tests)
    save("part_d_tests.csv", tests)
    for n in done:
        print(n, {t: round(100 * v.mean(), 2) for t, v in right[n].items()}, "failures", len(saved[n]["failures"]))
    for r in tests:
        print({k: round(float(v), 3) if isinstance(v, float) else v for k, v in r.items()})


def main():
    if "--items" in sys.argv:
        items()
        return 0
    if "--tables" in sys.argv:
        tables()
        return 0
    code = lc.guarded(run, [OUT / "part_d_items.json", *(lc.ROOT / "tools" / n for n in ("last_accuracy.py", "review_llama.py", "review_quality.py", "reframe_analysis.py"))], 20)
    print("--- part D finished" if code == 0 else f"--- part D stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
