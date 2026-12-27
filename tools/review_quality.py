"""Part 2 of the review task: score whole models on every complete window of the WikiText-2 test split.

    python -B tools/review_quality.py --rehearse    four validation windows, compared with a saved score
    python -B tools/review_quality.py --count       count the test windows, launch no model
    python -B tools/review_quality.py               score the planned files in order, resumable

Files deleted earlier are rebuilt from their recorded command, checked by SHA-256, scored once and deleted again.
"""

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_visits as rv

base, fr, pr, ROOT, OUT = rv.base, rv.fr, rv.pr, rv.ROOT, rv.OUT
read, write_json, now, sha256 = base.read, base.write_json, base.now, base.sha256
TOOLS, RAW, MODELS = pr.TOOLS, OUT / "raw/part-2", ROOT / "models/review_2026_12"
TEST = ROOT / "data/wiki.test.raw"
TEST_SHA = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"
FP16 = ROOT / "models/qwen2.5-1.5b-instruct-fp16.gguf"
SEEDS = fr.SEEDS
ORDER = ["q5_k_m-imatrix", "c-uniform-q5_k", *(f"b-{s}" for s in SEEDS[:3]), "uniform-q4_k", f"mixed-1500-{SEEDS[0]}", *(f"b-{s}" for s in SEEDS[3:])]
PER_FILE = timedelta(minutes=35)


def mixed_1500():
    """The saved 1,500 MB file of the first draw, found in the caches by size and hash."""
    want = fr.saved_case(1500, SEEDS[0])
    folders = [ROOT / "runs/raw/cpu-de-memory-robustness-v1/environment/gguf-cache", ROOT / "models/.phasecert-cache"]
    for path in (p for f in folders for p in sorted(f.glob("*.gguf"))):
        if path.stat().st_size == want["file_bytes"] and sha256(path) == want["sha256"]:
            return path, want["sha256"]
    raise ValueError("The 1,500 MB file is not on disk")


def obtain(name):
    """Path, hash and whether this script built the file."""
    if name == "uniform-q4_k":
        pack = pr.pack_for("q4_k")
    elif name == "q5_k_m-imatrix":
        pack = read(ROOT / "runs/reframe_2026_12/files/q5_k_m-imatrix.json")["pack"]
    elif name.startswith("mixed-1500"):
        path, digest = mixed_1500()
        return path, digest, False
    else:
        record = read(ROOT / f"runs/final_2026_12/files/{name}.json")
        target, args = MODELS / f"{name}.gguf", list(record["arguments"])
        if not target.is_file():
            at = next(i for i, a in enumerate(args) if a.endswith(".building"))
            args[at] = str(target.with_suffix(".building"))
            with (RAW / f"quantize-{name}.txt").open("wb") as log:
                subprocess.run([str(TOOLS / "llama-quantize.exe"), *args], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
            target.with_suffix(".building").replace(target)
        if sha256(target) != record["pack"]["sha256"]:
            raise ValueError(f"The rebuilt {name} differs from its recorded hash")
        return target, record["pack"]["sha256"], True
    if sha256(pack["path"]) != pack["sha256"]:
        raise ValueError(f"{name} differs from its recorded hash")
    return Path(pack["path"]), pack["sha256"], False


def parse(text, windows):
    """Cumulative mean NLL with six decimals after each window."""
    rows = re.findall(r"(?m)^\s*(\d+)\s+(\d+\.\d{4})\s+(\d+\.\d+)\s+-?\d+\.\d+\s*$", text)
    final = re.findall(r"Final estimate: PPL = (\d+\.\d+) \+/- (\d+\.\d+)", text)
    if [int(r[0]) for r in rows] != [i * 512 for i in range(windows)] or len(final) != 1 or abs(float(rows[-1][1]) - float(final[0][0])) > 1e-3:
        raise ValueError(f"The scorer output is incomplete: {len(rows)} of {windows} windows")
    return {"ppl": float(final[0][0]), "ppl_error": float(final[0][1]), "cumulative_nll": [float(r[2]) for r in rows]}


def score(model, text, windows, stem, check=lambda: None):
    args = [str(TOOLS / "llama-perplexity.exe"), "-m", str(model), "-f", str(text), "-c", "512", "-b", "512", "-ub", "512", "-t", "8", "-tb", "8", "-ngl", "0",
            "--load-mode", "none", "--offline", "--no-warmup", "--ppl-output-type", "1", "--chunks", str(windows)]
    out, err, clock = Path(f"{stem}.stdout.txt"), Path(f"{stem}.stderr.txt"), perf_counter()
    with out.open("wb") as o, err.open("wb") as e, subprocess.Popen(args, cwd=ROOT, stdout=o, stderr=e) as process:
        try:
            while True:
                try:
                    process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    check()
        except BaseException:
            process.terminate()
            raise
    if process.returncode:
        raise RuntimeError(f"llama-perplexity ended with code {process.returncode}")
    return {**parse(out.read_text("utf-8", "replace") + "\n" + err.read_text("utf-8", "replace"), windows), "windows": windows, "seconds": perf_counter() - clock, "arguments": args[1:]}


def count():
    if sha256(TEST) != TEST_SHA:
        raise ValueError("The test text differs from its recorded hash")
    done = subprocess.run([str(TOOLS / "llama-tokenize.exe"), "-m", str(FP16), "-f", str(TEST), "--ids", "--no-parse-special", "--offline"], capture_output=True, check=True, timeout=300)
    tokens = json.loads(done.stdout)
    write_json(OUT / "test_windows.json", {"text": TEST.relative_to(ROOT).as_posix(), "sha256": TEST_SHA, "tokens": len(tokens), "windows": len(tokens) // 512,
                                           "tokens_sha256": base.fingerprint(tokens), "unused_tail_tokens": len(tokens) % 512})
    print(len(tokens), "tokens,", len(tokens) // 512, "complete windows")


def run(guard):
    windows, path = read(OUT / "test_windows.json")["windows"], OUT / "part2_scores.json"
    saved = read(path) if path.is_file() else {}
    for name in ORDER:
        tries = saved.setdefault(name, [])
        while not any(t["status"] == "completed" for t in tries) and len(tries) < 2:
            if datetime.now(fr.LOCAL) + PER_FILE > rv.DEADLINE:
                raise TimeoutError("Not enough time for another file")
            model = built = None
            try:
                guard.check()
                model, digest, built = obtain(name)
                guard.admit()
                found = {"status": "completed", "file_sha256": digest, "started_at": now(), **score(model, TEST, windows, RAW / f"{name}-attempt{len(tries) + 1}", guard.check)}
            except (fr.PowerBlocked, fr.SessionPause):
                raise
            except Exception as error:
                found = {"status": "invalid", "reason": f"{type(error).__name__}: {error}"}
            tries.append(found)
            write_json(path, saved)
            print(name, found["status"], found.get("reason", ""), found.get("ppl", ""), f"{found.get('seconds', 0) / 60:.1f} min", datetime.now(fr.LOCAL).strftime("%H:%M"), flush=True)
            if built and model and found["status"] == "completed":
                model.unlink()                                                 # built here, scored and rebuildable


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if "--count" in sys.argv:
        count()
        return 0
    if "--rehearse" in sys.argv:
        spec = read(base.SPEC)["datasets"]["wikitext2"]["spans"][0]
        old = read(ROOT / "runs/reframe_2026_12/scores.json")["q5_k_m-imatrix"]["original"]["wikitext2"][0]["measurement"]
        got = score(obtain("q5_k_m-imatrix")[0], ROOT / spec["path"], 4, OUT / "raw/rehearsal/perplexity")
        print("new", got["ppl"], "saved", old["ppl"], "equal", got["ppl"] == old["ppl"], got["cumulative_nll"], f"{got['seconds']:.1f} s")
        path, digest = mixed_1500()
        print("1,500 MB file found", path.name[:12], digest[:12])
        return 0
    code = rv.guarded(run, [OUT / "PLAN.md", OUT / "test_windows.json", ROOT / "tools/review_quality.py", ROOT / "tools/review_quality_analysis.py"])
    print("--- part 2 finished" if code == 0 else f"--- part 2 stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
