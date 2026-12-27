"""Part 4 of the review task: OpenVINO and NNCF against the llama.cpp files, at the memory they really use.

    python -B tools/review_openvino.py --rehearse   one memory job and one window, no memory is read or shown
    python -B tools/review_openvino.py              all steps, resumable
"""

import json
import math
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_visits as rv

from phasecert.cpu_extension_validation import tokens_for

base, fr, fl, ROOT, OUT = rv.base, rv.fr, rv.fl, rv.ROOT, rv.OUT
read, write_json, now, sha256 = base.read, base.write_json, base.now, base.sha256
RAW, MODELS, STATE = OUT / "raw/part-4", ROOT / "models/review_2026_12", OUT / "part4.json"
PYTHON = MODELS / "ov-env/Scripts/python.exe"
TARGET, CLOSE = 1490, 25                    # MB: aim for the mixed model, and how near is near enough
CHECK = 1.0                                 # percent: allowed difference from the known 8-bit perplexity
DEFAULT, NO_MAP, EXACT = {"INFERENCE_NUM_THREADS": 8}, {"INFERENCE_NUM_THREADS": 8, "ENABLE_MMAP": False}, {"INFERENCE_NUM_THREADS": 8, "INFERENCE_PRECISION_HINT": "f32"}


def child(kind, stem, guard, limit=2400, **job):
    RAW.mkdir(parents=True, exist_ok=True)
    files = {k: RAW / f"{stem}.{k}" for k in ("job.json", "result.json", "log.txt")}
    files["result.json"].unlink(missing_ok=True)
    files["job.json"].write_text(json.dumps({"kind": kind, "result": str(files["result.json"]), **job}), encoding="utf-8")
    with files["log.txt"].open("wb") as log, subprocess.Popen([str(PYTHON), "-B", str(ROOT / "tools/review_openvino_child.py"), str(files["job.json"])], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT) as process:
        try:
            for _ in range(limit // 10):
                try:
                    process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    guard.check()
            else:
                raise RuntimeError("The job took too long")
        except BaseException:
            process.kill()
            raise
    if process.returncode or not files["result.json"].is_file():
        raise RuntimeError(f"{stem} failed: {files['log.txt'].read_text('utf-8', 'replace')[-500:]}")
    return read(files["result.json"])


def windows():
    """The 32 windows per corpus of the expanded panel, with the token IDs saved for the llama.cpp scores."""
    found = {"wikitext2": [], "c4": []}
    for part, (sets, journal) in base.panels().items():
        for corpus in found:
            for spec in sets[corpus]["spans"]:
                ids = tokens_for(spec, journal)
                found[corpus] += [ids[i * 512:(i + 1) * 512] for i in range(4)]
    return found


def memory_job(guard, name, folder, options, round_, read_memory=True):
    import review_llama as rl
    with rl.quiet():
        result = child("memory", f"memory-{name}-{round_}", guard, model=str(folder), options=options, prompts=rv.frozen_prompts(), order=fl.REQUESTS, read_memory=read_memory)
    keep = [r for r in result["requests"] if not r["warmup"]]
    for kind in ("short", "long"):
        result[f"{kind}_tok_s"] = fmean(1000 / r["tpot_ms"] for r in keep if f"-{kind}-" in r["prompt"])
    return result


def size_mb(folder):
    return (folder / "openvino_model.bin").stat().st_size / 1e6


def steps_for(guard):
    import review_llama as rl
    rl.STATE = STATE
    return rl.Steps(guard)


def run(guard):
    steps = steps_for(guard)
    done = steps.data.setdefault("done", {})

    def measure(name, folder, options, rounds=3):
        rows = [steps.do(f"memory {name} {r}", lambda: memory_job(guard, name, folder, options, r)) for r in range(1, rounds + 1)]
        peak = fmean(r["peak_working_set_bytes"] for r in rows) / 1e6
        print(name, f"peak {peak:.1f} MB", datetime.now(fr.LOCAL).strftime("%H:%M"), flush=True)
        return peak

    def score(name, folder, options, panel):
        got = steps.do(f"score {name}", lambda: child("score", f"score-{name}", guard, model=str(folder), options=options, windows=panel), 15)
        print("score", name, {k: round(math.exp(fmean(v)), 4) for k, v in got["nll"].items()}, got["settings"], flush=True)
        return got

    def compress(name, **settings):
        return steps.do(f"compress {name}", lambda: child("compress", f"compress-{name}", guard, source=str(MODELS / "ov-gguf"), target=str(MODELS / f"ov-{name}"), **settings), 20)

    int4, int8 = MODELS / "ov-int4", MODELS / "ov-int8"
    four = measure("int4", int4, DEFAULT)
    measure("int4-no-mapping", int4, NO_MAP)
    compress("int8", mode="INT8_ASYM")
    eight = measure("int8", int8, DEFAULT)
    compress("int4-own", mode="INT4_SYM", ratio=1.0, group_size=128)
    measure("int4-own", MODELS / "ov-int4-own", DEFAULT)
    panel = windows()
    known = {k: math.exp(np.mean(v)) for k, v in saved("uniform q8_0").items()}
    exact = score("int8-f32", int8, EXACT, panel)
    gaps = {k: 100 * (math.exp(fmean(exact["nll"][k])) / known[k] - 1) for k in known}
    steps.data["scoring_check"] = {"known_q8_0": known, "difference_percent": gaps, "passed": all(abs(g) <= CHECK for g in gaps.values())}
    write_json(STATE, steps.data)
    print("scoring check", steps.data["scoring_check"], flush=True)
    passed = steps.data["scoring_check"]["passed"]
    if passed:
        score("int4", int4, DEFAULT, panel)
        score("int4-own", MODELS / "ov-int4-own", DEFAULT, panel)
        score("int8", int8, DEFAULT, panel)
    if four >= TARGET:
        steps.data["mixed"] = {"built": False, "reason": f"the all-4-bit model already peaks at {four:.1f} MB"}
        write_json(STATE, steps.data)
        return
    ratio, tries = round(min(1.0, max(0.0, 1 - (TARGET - four) / (eight - four))), 2), steps.data.setdefault("mixed_tries", [])
    for attempt in (1, 2):
        if len(tries) >= attempt:
            ratio, peak = tries[attempt - 1]["ratio"], tries[attempt - 1]["peak_mb"]
        else:
            compress(f"mixed-{attempt}", mode="INT4_SYM", ratio=ratio, group_size=128)
            peak = measure(f"mixed-{attempt}", MODELS / f"ov-mixed-{attempt}", DEFAULT)
            tries.append({"attempt": attempt, "ratio": ratio, "peak_mb": peak, "model_mb": size_mb(MODELS / f"ov-mixed-{attempt}")})
            write_json(STATE, steps.data)
        if passed:
            score(f"mixed-{attempt}", MODELS / f"ov-mixed-{attempt}", DEFAULT, panel)
        if abs(peak - TARGET) <= CLOSE:
            break
        ratio = round(min(1.0, max(0.0, ratio + (peak - TARGET) / (eight - four))), 2)


def saved(group):
    """Mean NLL of the 32 windows per corpus for a llama.cpp model scored earlier. Averages the draws."""
    import final_analysis as fa
    import reframe_analysis as old
    with fr.configured():
        scores = fa.Scores()
        if group == "uniform q8_0":
            return {t: old.panel_vector(lambda part, task: scores.pieces("uniform-q8_0", part, task), "expanded", t) for t in ("wikitext2", "c4")}
        return {t: scores.matrix(fa.groups()[group], "expanded", t).mean(axis=0) for t in ("wikitext2", "c4")}


def main():
    if "--rehearse" in sys.argv:
        guard = base.Guard(rv.DEADLINE.astimezone(rv.timezone.utc))
        with guard:
            print(child("compress", "rehearsal-compress", guard, source=str(MODELS / "ov-gguf"), target=str(MODELS / "ov-rehearsal"), mode="INT4_SYM", ratio=1.0, group_size=128))
            got = memory_job(guard, "rehearsal", MODELS / "ov-rehearsal", DEFAULT, 0, read_memory=False)
            print({k: v for k, v in got.items() if k != "requests"}, got["requests"][-1])
            one = {k: v[:1] for k, v in windows().items()}
            print(child("score", "rehearsal-score", guard, model=str(MODELS / "ov-rehearsal"), options=DEFAULT, windows=one), {k: v[0] for k, v in saved("uniform q8_0").items()})
        return 0
    code = rv.guarded(run, [OUT / "PLAN.md", OUT / "part4_source.json", *(ROOT / "tools" / n for n in ("review_openvino.py", "review_openvino_child.py", "review_openvino_analysis.py", "review_llama.py"))])
    print("--- part 4 finished" if code == 0 else f"--- part 4 stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
