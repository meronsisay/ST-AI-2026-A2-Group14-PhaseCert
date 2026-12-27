"""One llama-server visit with a chosen loading mode, context and workload. Used by parts 1, 3 and 5 of the review task.

    python -B tools/review_visits.py --predict    write the part 1 predictions, launch no server
    python -B tools/review_visits.py --rehearse   one run of each kind, no peak is read
    python -B tools/review_visits.py              part 1, resumable

The visit follows tools/predictor_runs.py. Only the loading mode and the filled-context request are new.
"""

import http.client
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import psutil
from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor_runs as pr

from phasecert.m2_windows import peak_memory, sleep_events

fr, fl, pp, base, stream, ROOT = pr.fr, pr.fl, pr.pp, pr.base, pr.stream, pr.ROOT
read, write_json, now, MB = base.read, base.write_json, base.now, pp.MB
OUT = ROOT / "runs/review_2026_12"
DEADLINE = datetime(2026, 12, 27, 9, 0, tzinfo=fr.LOCAL)
LAST_START = DEADLINE - timedelta(minutes=11)
FORMATS = ("q4_k", "q5_k", "q6_k", "q8_0")
FILLED = 7900

PART_1 = [{**r, "visit": f"mmap-{r['visit']}", "mode": "mmap", "context": 1280, "work": "normal"} for r in base.rounds(list(FORMATS), 3)]
PART_1 += [{"visit": f"filled-{f}-{r}", "file": f, "round": r, "mode": "none", "context": 8192, "work": "filled"}
           for r, f in ((1, "q4_k"), (1, "q5_k"), (2, "q5_k"), (2, "q4_k"))]


def filled_prompt(port):
    """The text of the long inventory prompt, repeated up to 7,900 tokens, with the usual ending."""
    ask = lambda text: stream.api(port, "/tokenize", {"content": text, "add_special": False, "parse_special": False})["tokens"]
    body, end = ask(stream.PROMPTS["dev-long-inventory"][2] * 700), ask(stream.PROMPT_SUFFIX)
    if len(body) < FILLED:
        raise ValueError("The repeated text is too short")
    return body[:FILLED - len(end)] + end


def visit(guard, folder, row, attempt, pack, frozen=None, read_peak=True):
    """row: file, visit, mode, context, work, and optionally threads. frozen: prompt tokens that must be reproduced."""
    threads = row.get("threads", 8)
    if base.sha256(pack["path"]) != pack["sha256"]:
        raise ValueError("The file differs from its recorded hash")
    slots = folder / "slots"
    slots.mkdir(parents=True, exist_ok=True)
    guard.floor = max(base.RAM_FLOOR, pack["total_file_bytes"] * (1.6 if row["mode"] == "mmap" else 1) + 1_250_000_000)
    try:
        guard.admit()
    finally:
        guard.floor = base.RAM_FLOOR
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    stem = folder / f"{row['visit']}-attempt{attempt}"
    out, err, trace = (Path(f"{stem}{x}") for x in (".stdout.txt", ".stderr.txt", ".requests.json"))
    argv = pr.server_argv(pack["path"], {"threads": threads, "slots": 1, "context": row["context"]}, port, slots)
    argv[argv.index("--load-mode") + 1] = row["mode"]
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_"))}
    began, clock, free = now(), perf_counter(), psutil.virtual_memory().available
    requests, speeds, first = [], {}, {}
    with out.open("wb") as o, err.open("wb") as e, subprocess.Popen(argv, cwd=ROOT, stdout=o, stderr=e, env=environment) as process:
        try:
            while True:
                if process.poll() is not None or perf_counter() - clock > 120:
                    raise RuntimeError("llama-server did not become ready")
                try:
                    if stream.api(port, "/health", timeout=2).get("status") == "ok":
                        break
                except Exception:
                    sleep(0.25)
            props = stream.api(port, "/props")
            if row["work"] == "filled":
                prompts, order = {"filled": filled_prompt(port)}, [("filled", False)]
            else:
                prompts, order = stream.tokenize(port), fl.REQUESTS
                if frozen is not None and prompts != frozen:
                    raise ValueError("The prompt tokens differ from the frozen ones")
            # The original client gives up after 60 seconds. A filled prompt needs longer.
            slow = SimpleNamespace(client=SimpleNamespace(HTTPConnection=lambda host, p, timeout: http.client.HTTPConnection(host, p, timeout=900)))
            with patch.object(stream, "http", slow):
                for name, warmup in order:
                    guard.check()
                    record = {"prompt_id": name, "warmup": warmup, "frames": []}
                    requests.append(record)
                    stream.request(port, record, prompts[name])
                    parsed = stream.parse_request(record, len(prompts[name]))
                    if not warmup:
                        kind = "filled" if name == "filled" else stream.PROMPTS[name][0]
                        speeds.setdefault(kind, []).append(1000 / parsed["tpot_ms"])
                        first.setdefault(kind, []).append(parsed["ttft_ms"])
            if read_peak:
                live = peak_memory(process._handle)
                info = psutil.Process(process.pid).memory_info()
        finally:
            stopped = process.poll() is None
            if stopped:
                process.terminate()
            process.wait(timeout=20)
            write_json(trace, {"argv": argv, "prompt_tokens": {k: len(v) for k, v in prompts.items()} if requests else {}, "requests": requests})
        if read_peak:
            peak = peak_memory(process._handle)
            if abs(peak["peak_working_set_bytes"] - live["peak_working_set_bytes"]) > 1_000_000:
                raise ValueError("The peak changed after the last response")
    log = err.read_text("utf-8", "replace") + out.read_text("utf-8", "replace")
    guard.check()
    for text in (f"load_mode = {row['mode']}", f"n_threads = {threads} (n_threads_batch = {threads})", "offloaded 0/", "prompt cache is disabled"):
        if text not in log:
            raise ValueError(f"The log lacks: {text}")
    if not re.search(rf"n_ctx_seq\s+= {row['context']}\b", log) or props["total_slots"] != 1 or props["build_info"] != "b12900-441d04598":
        raise ValueError("Context, slots or build differ from the plan")
    if not stopped or sleep_events(began, now()):
        raise ValueError("The server stopped early or the computer slept")
    models = {}                                    # with mapping, one buffer is listed for each separate range of the file
    for k, v in re.findall(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", log):
        models[k] = round(models.get(k, 0) + float(v), 2)
    result = {"wall_seconds": perf_counter() - clock, "started_at": began, "free_ram_at_launch": free, "file_sha256": pack["sha256"],
              "file_bytes": pack["total_file_bytes"], "model_buffers_mib": models, **pr.buffers(log), **{f"{k}_tok_s": fmean(v) for k, v in speeds.items()},
              **{f"{k}_ttft_ms": fmean(v) for k, v in first.items()}, "log": err.relative_to(ROOT).as_posix(), "requests": trace.relative_to(ROOT).as_posix()}
    if read_peak:
        ws, commit = peak["peak_working_set_bytes"] / MB, peak["peak_commit_bytes"] / MB
        result.update(peak_mb=ws, commit_mb=commit, overhead_mb=ws - pack["total_file_bytes"] / MB, end_working_set_mb=info.rss / MB, end_private_mb=info.private / MB)
    return result


def run_rows(part, rows, action, last_start=LAST_START):
    """The retry rule of tools/predictor_runs.py, pointed at this folder."""
    with patch.multiple(pr, OUT=OUT, LAST_START=last_start):
        pr.run_rows(part, rows, action)


def frozen_prompts():
    return read(ROOT / "runs/final_2026_12/visits-exp2.json")["frozen_prompt_token_ids"]


def predictions():
    """Every value comes from saved visits, the file headers and the frozen formula."""
    from gguf import GGUFReader
    rows = []
    for f in FORMATS:
        pack = pr.pack_for(f)
        reader = GGUFReader(pack["path"])
        size = {t.name: int(t.n_bytes) for t in reader.tensors}
        del reader
        normal = pp.predict(pp.features(pack["path"]), 1280, 8, 1)
        embedding = size["token_embd.weight"] / MB
        repacked = sum(n for k, n in size.items() if k.startswith("blk.") and "norm" not in k and k.endswith(".weight")) / MB if f == "q4_k" else 0.0
        mapped = sum(size.values()) / MB - repacked
        rows.append({"test": "memory mapping", "file": f, "normal_peak_mb": normal, "embedding_mb": embedding, "repacked_copy_mb": repacked, "mapped_buffer_mb": mapped,
                     "predicted_peak_mb": normal - embedding + repacked + 1, "within_mb": 12, "peak_if_prefetch_counts_mb": normal + repacked,
                     "predicted_commit_mb": normal + 57.5 - mapped, "commit_within_mb": 10})
    for f, measured in (("q4_k", 1628.80), ("q5_k", 1795.92)):
        rows.append({"test": "filled context", "file": f, "normal_peak_mb": measured, "predicted_peak_mb": measured + 512 * 2 * (FILLED + 64 - 1088) / MB,
                     "within_mb": 2, "most_mb": measured + 512 * 2 * 8192 / MB})
    pr_out = pr.OUT
    try:
        pr.OUT = OUT
        pr.save_csv("part1_predictions.csv", rows)
    finally:
        pr.OUT = pr_out
    for r in rows:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


CODE = [ROOT / "tools" / n for n in ("review_visits.py", "predictor_runs.py", "peak_predictor.py", "peak_predictor.json", "final_linux.py", "final_runs.py", "reframe.py")]


def guarded(action, committed):
    """Refuse uncommitted plans, wait out power or RAM trouble, and stop at the last start time."""
    with FileLock(str(OUT / "runner.lock"), timeout=0):
        base.require_committed(*committed, *CODE)
        while True:
            try:
                guard = base.Guard(DEADLINE.astimezone(timezone.utc))
                with guard:
                    if any((p.info["name"] or "").lower().startswith("llama-") for p in psutil.process_iter(("name",))):
                        raise fr.SessionPause("A llama.cpp process is already active")
                    action(guard)
                return 0
            except TimeoutError as error:
                print(f"Stopped: {error}. Unfinished steps are not run.", flush=True)
                return 2
            except (fr.PowerBlocked, fr.SessionPause) as error:
                print(f"Paused {now()}: {error}", flush=True)
            if not fr.wait_for_power(LAST_START):
                return 2


def main():
    if "--predict" in sys.argv:
        predictions()
        return 0
    folder = OUT / "raw/part-1"
    if "--rehearse" in sys.argv:
        guard = base.Guard(DEADLINE.astimezone(timezone.utc))
        with guard:
            for row in (PART_1[0], PART_1[-4]):
                got = visit(guard, OUT / "raw/rehearsal", {**row, "visit": f"rehearsal-{row['work']}"}, 0, pr.pack_for(row["file"]), read_peak=False)
                print({k: v for k, v in got.items() if k not in ("log", "requests", "file_sha256")}, flush=True)
        return 0
    frozen = frozen_prompts()
    code = guarded(lambda guard: run_rows("part1", PART_1, lambda row, n: visit(guard, folder, row, n, pr.pack_for(row["file"]), frozen)),
                   [OUT / "PLAN.md", OUT / "part1_predictions.csv"])
    print("--- part 1 finished" if code == 0 else f"--- part 1 stopped {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
