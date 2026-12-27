"""Test the frozen memory predictor on new setups. See runs/predictor_2026_12/PLAN.md.

    python -B tools/predictor_runs.py --predict      write every prediction, launch no server
    python -B tools/predictor_runs.py --build-llama  build the five Llama files (part C)
    python -B tools/predictor_runs.py                parts A, B and C in order, resumable

Saves after every visit, waits when mains power or RAM is missing, continues by itself, and starts nothing after 17:49.
"""

import csv
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter, sleep
from unittest.mock import patch

import psutil
from filelock import FileLock

import final_linux as fl
import final_runs as fr
import peak_predictor as pp

from phasecert.m2_windows import peak_memory, sleep_events

base, stream, ROOT = fr.base, fr.stream, fr.ROOT
read, write_json, now = base.read, base.write_json, base.now
OUT = ROOT / "runs/predictor_2026_12"
RAW = OUT / "raw"
PLAN = OUT / "PLAN.md"
MODELS = ROOT / "models/predictor_2026_12"
TOOLS = ROOT / "tools/llama.cpp/b12900"
DEADLINE = datetime(2026, 12, 26, 18, 0, tzinfo=fr.LOCAL)
LAST_START = DEADLINE - timedelta(minutes=11)
CACHE = ROOT / "runs/raw/cpu-de-memory-robustness-v1/environment/gguf-cache"
MIXED = "7945fc303368170aa1ab666ce89e8d6b20345c16ba633f7666ca146c80bfc5a2.gguf"
LLAMA = {"path": str(ROOT / "models/llama-3.2-1b-instruct-fp16/Llama-3.2-1B-Instruct-f16.gguf"),
         "sha256": "1f33ad43d2b85b908ff06fe7002b69806a57359b9b2617ca27d7bdea428ae146"}
LLAMA_FILES = {"llama-q4_k": ["q4_k"] * 16, "llama-q5_k": ["q5_k"] * 16, "llama-q6_k": ["q6_k"] * 16, "llama-q8_0": ["q8_0"] * 16,
               "llama-one-q5_k-in-q4_k": base.single("q4_k", "q5_k", 16, 8)}


# --- setups

def setup(group, file, context=1280, threads=8, slots=1):
    return {"group": group, "file": file, "context": context, "threads": threads, "slots": slots,
            "name": f"{file}-c{context}-t{threads}-s{slots}"}


PART_A = [setup("context", f, context=c) for c in (2048, 8192) for f in ("q4_k", "q5_k")]
PART_A += [setup("threads", "q5_k", threads=t) for t in (2, 6, 12)] + [setup("threads", f, threads=16) for f in ("q6_k", "q8_0")]
PART_A += [setup("slots", f, context=1280 * s, slots=s) for s in (2, 4) for f in ("q4_k", "q5_k")]
PART_A += [setup("larger model", f, context=4096) for f in ("3b-q4_k", "3b-q5_k")] + [setup("larger model", "3b-q5_k", threads=t) for t in (4, 16)]
PART_A += [setup("several changes", "mixed-1600", context=2048, threads=12), setup("several changes", "q4_k", context=8192, threads=4, slots=2),
           setup("several changes", "3b-q5_k", context=8192, threads=12, slots=2)]
PART_C = [setup("llama", f) for f in LLAMA_FILES] + [setup("llama", "llama-q5_k", threads=t) for t in (4, 16)]


def interleaved(setups):
    """Round 1 takes every second setup and then the rest, so neighbours differ. Round 2 runs in reverse."""
    first = setups[::2] + setups[1::2]
    return [{**s, "round": r, "visit": f"{s['name']}-{r}"} for r, rows in ((1, first), (2, first[::-1])) for s in rows]


def part_c_order():
    """The Q4_K visit comes first, because it is the calibration run."""
    rows = interleaved(PART_C)
    return sorted(rows, key=lambda r: r["visit"] != "llama-q4_k-c1280-t8-s1-1")


def pack_for(file):
    """Path, hash and size of a file, all from saved records."""
    if file == "mixed-1600":
        item = fr.saved_files(1600)[0]          # draw 2026121603. The cache names files by key, so the hash check is the proof.
        return {"path": str(CACHE / MIXED), "sha256": item["sha256"], "total_file_bytes": item["file_bytes"]}
    if file.startswith("llama-"):
        path = OUT / "files" / f"{file}.json"
        return read(path)["pack"] if path.is_file() else None
    if file.startswith("3b-"):
        return read(ROOT / f"runs/reframe_2026_12/files/{file}.json")["pack"]
    pack = base.existing(file)
    return {**pack, "path": str(ROOT / pack["path"])}


# --- predictions, all written before the first visit

def parser_estimate(path, s):
    done = subprocess.run([str(ROOT / "tools/llama.cpp/gguf-parser-go-v0.32.0/gguf-parser.exe"), "--path", str(path), "--ctx-size", str(s["context"]),
                           "--parallel", str(s["slots"]), "--ngl", "0", "--no-mmap", "--flash-attention", "--batch-size", "2048", "--ubatch-size", "512",
                           "--estimate", "--json"], capture_output=True, text=True, timeout=120, check=True)
    ram = json.loads(done.stdout)["estimate"]["items"][0]["ram"]
    return ram["uma"] / pp.MB, ram["nonuma"] / pp.MB


def fit_params_estimate(path, s):
    done = subprocess.run([str(TOOLS / "llama-fit-params.exe"), "-m", str(path), "-c", str(s["context"]), "-np", str(s["slots"]), "-t", str(s["threads"]),
                           "-tb", str(s["threads"]), "-ngl", "0", "--load-mode", "none", "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16",
                           "-fitp", "on", "-lv", "4"], capture_output=True, text=True, timeout=120, check=True)
    line = next(x.split()[1:] for x in done.stdout.splitlines() if x.startswith("Host "))
    # The printed line leaves out the CPU_REPACK buffer. The breakdown table in the log has every host buffer.
    table = re.findall(r"\|\s+- (?:Host|CPU\S*)[^|]*\|\s*(\d+) =", done.stderr + done.stdout)
    return sum(map(int, table)) * 1.048576, sum(int(x) for x in line) * 1.048576


def predictions(setups):
    c = read(pp.COEFFICIENTS)
    rows = []
    for s in setups:
        pack = pack_for(s["file"])
        f = pp.features(pack["path"])
        p = pp.parts(f, s["context"], s["threads"], s["slots"])
        full = pp.predict(f, s["context"], s["threads"], s["slots"])
        plain = full - c["workspace_mb_per_thread"] * p["workspace_threads"]
        table, line = fit_params_estimate(pack["path"], s)
        uma, nonuma = parser_estimate(pack["path"], s)
        rows.append({**s, "file_bytes": f["file_bytes"], "tiled_tensors": f["tiled_tensors"], "workspace_expected": bool(p["workspace_threads"]),
                     "p1_file_size": p["file"], "p2_file_plus_190.8": p["file"] + 190.8,
                     "p3_no_workspace_term": plain - c["base_mb"] + c["base_without_workspace_term_mb"], "p3b_term_removed_only": plain,
                     "p4_gguf_parser": uma, "p4b_gguf_parser_nonuma": nonuma, "p5_fit_params": table, "p5b_fit_params_line": line, "p6_full_formula": full,
                     "not_counted_mask_mb": p["mask"]})
    return rows


def save_csv(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


# --- part C files

def build_llama():
    """The build step of tools/reframe.py, with the Llama source and this folder."""
    new = {name: {"map": m} for name, m in LLAMA_FILES.items()}
    with (patch.multiple(base, OUT=OUT, RAW=RAW, MODELS=MODELS, PLAN=Path(__file__), FOLDER=OUT.name, NEW=new, SMALL=16),
          patch.object(base, "source", lambda spec: [LLAMA])):
        guard = base.Guard(DEADLINE.astimezone(timezone.utc))
        with guard:
            env = fr.BatchRuntime(fr.load_config(), base.journal_for("environment", {}, guard, fr.load_config()))
            fr.verify_inputs(env)
            session = base.Session(guard, env)
            base.run_builds(session, new)


# --- one Windows visit

def send(port, slot, name, warmup, tokens):
    """The request of m3_stream.py for any slot."""
    record = {"prompt_id": name, "warmup": warmup, "slot": slot, "frames": []}
    real = stream.api
    def erase(p, path, payload=None, **k):
        return real(p, path.replace("/slots/0?", f"/slots/{slot}?"), payload, **k)
    class Dumps:
        """m3_stream.request writes id_slot 0 into its JSON. Everything else stays as it is."""
        dumps = staticmethod(lambda body: json.dumps({**body, "id_slot": slot}))
        loads = staticmethod(json.loads)
    request = type(stream.request)(stream.request.__code__, {**stream.request.__globals__, "api": erase, "json": Dumps})
    request(port, record, tokens)
    if record["reset"]["id_slot"] != slot or json.loads(record["frames"][-1][1][6:])["id_slot"] != slot:
        raise ValueError("A request ran in another slot")
    parsed = stream.parse_request({**record, "reset": {**record["reset"], "id_slot": 0}}, len(tokens))
    return record, parsed


def server_argv(model, s, port, slots_folder):
    return [str(TOOLS / "llama-server.exe"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "--load-mode", "none", "-t", str(s["threads"]),
            "-tb", str(s["threads"]), "-ngl", "0", "-np", str(s["slots"]), "-c", str(s["context"]), "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16",
            "--cache-ram", "0", "--cache-reuse", "0", "--no-context-shift", "--no-warmup", "--spec-type", "none", "--no-ui", "--slots",
            "--slot-save-path", str(slots_folder), "--offline", "-fit", "off", "-lv", "4"]


def buffers(log):
    got = lambda kind: round(sum(float(x) for x in re.findall(rf"CPU\S*\s+{kind} buffer size =\s+([\d.]+)", log)), 2)
    return {f"logged_{k.lower()}_mib": got(k) for k in ("KV", "compute", "output")}


def windows_visit(guard, folder, row, attempt, read_peak=True):
    s, pack = row, pack_for(row["file"])
    if base.sha256(pack["path"]) != pack["sha256"]:
        raise ValueError("The file differs from its recorded hash")
    folder.mkdir(parents=True, exist_ok=True)
    slots_folder = folder / "slots"
    slots_folder.mkdir(exist_ok=True)
    guard.floor = max(base.RAM_FLOOR, pp.predict(pp.features(pack["path"]), s["context"], s["threads"], s["slots"]) * pp.MB + 1_000_000_000)
    try:
        guard.admit()
    finally:
        guard.floor = base.RAM_FLOOR
    free = psutil.virtual_memory().available
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    stem = folder / f"{row['visit']}-attempt{attempt}"
    out, err, trace = (Path(f"{stem}{x}") for x in (".stdout.txt", ".stderr.txt", ".requests.json"))
    argv = server_argv(pack["path"], s, port, slots_folder)
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_"))}
    began, clock, requests, speeds, peak = now(), perf_counter(), [], {"short": [], "long": []}, {}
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
            prompts = stream.tokenize(port)
            if not row["file"].startswith("llama-") and prompts != read(ROOT / "runs/final_2026_12/visits-exp2.json")["frozen_prompt_token_ids"]:
                raise ValueError("The prompt tokens differ from the frozen ones")
            with ThreadPoolExecutor(s["slots"]) as pool:
                for name, warmup in fl.REQUESTS:
                    guard.check()
                    jobs = [pool.submit(send, port, i, name, warmup, prompts[name]) for i in range(s["slots"])]
                    for record, parsed in [j.result() for j in jobs]:
                        requests.append(record)
                        if not warmup:
                            speeds[stream.PROMPTS[name][0]].append(1000 / parsed["tpot_ms"])
            if read_peak:
                peak = peak_memory(process._handle)
        finally:
            stopped = process.poll() is None
            process.terminate() if stopped else None
            process.wait(timeout=20)
            write_json(trace, {"argv": argv, "requests": requests})
        if read_peak:
            after = peak_memory(process._handle)
            if abs(after["peak_working_set_bytes"] - peak["peak_working_set_bytes"]) > 1_000_000:
                raise ValueError("The peak changed after the last response")
            peak = after
    log = err.read_text("utf-8", "replace") + out.read_text("utf-8", "replace")
    guard.check()
    for text in ("load_mode = none", f"n_threads = {s['threads']} (n_threads_batch = {s['threads']})", "offloaded 0/", "prompt cache is disabled"):
        if text not in log:
            raise ValueError(f"The log lacks: {text}")
    if not re.search(rf"n_ctx_seq\s+= {s['context'] // s['slots']}\b", log) or props["total_slots"] != s["slots"] or props["build_info"] != "b12900-441d04598":
        raise ValueError("Context, slots or build differ from the plan")
    if not stopped or sleep_events(began, now()):
        raise ValueError("The server stopped early or the computer slept")
    result = {"wall_seconds": perf_counter() - clock, "started_at": began, "free_ram_at_launch": free, "file_sha256": pack["sha256"],
              "file_bytes": pack["total_file_bytes"], "short_tok_s": fmean(speeds["short"]), "long_tok_s": fmean(speeds["long"]), **buffers(log),
              "log": err.relative_to(ROOT).as_posix(), "requests": trace.relative_to(ROOT).as_posix()}
    if read_peak:
        result.update(peak_bytes=peak["peak_working_set_bytes"], commit_bytes=peak["peak_commit_bytes"],
                      peak_mb=peak["peak_working_set_bytes"] / pp.MB, overhead_mb=(peak["peak_working_set_bytes"] - pack["total_file_bytes"]) / pp.MB)
    return result


def run_rows(part, rows, visit):
    """Every attempt is kept. An invalid visit is retried once."""
    path = OUT / f"visits-{part}.json"
    saved = read(path) if path.is_file() else []
    for row in rows:
        while True:
            past = [r for r in saved if r["visit"] == row["visit"]]
            if len(past) >= 2 or any(r["status"] == "completed" for r in past):
                break
            if datetime.now(fr.LOCAL) > LAST_START:
                raise TimeoutError("The last start time has passed")
            attempt = len(past) + 1
            try:
                found = {"status": "completed", **visit(row, attempt)}
            except (fr.PowerBlocked, fr.SessionPause, TimeoutError):
                raise
            except Exception as error:
                found = {"status": "invalid", "reason": f"{type(error).__name__}: {error}"}
            saved.append({**row, "attempt": attempt, **found})
            write_json(path, saved)
            print(part, row["visit"], found["status"], found.get("reason", ""), f"{found.get('wall_seconds', 0):.0f} s", flush=True)


# --- part B, Linux

WSLCONFIG = Path.home() / ".wslconfig"
B_GROUPS = [("4 threads on 4 processors", 4, 4, {}, ("q4_k", "q5_k")), ("8 threads on 4 processors, tiled path off", 8, 4, {"GGML_CPU_TILED_MM": "0"}, ("q5_k",)),
            ("8 threads on 4 processors, fixed malloc threshold", 8, 4, {"MALLOC_MMAP_THRESHOLD_": "131072"}, ("q4_k", "q5_k")),
            ("8 threads on 8 processors", 8, 8, {}, ("q4_k", "q5_k"))]


def part_b_rows(cpus):
    """Five rounds. Within a round every setup of this processor count runs once, and the order turns round each time."""
    rows = []
    for r in range(1, 6):
        block = [{"group": g, "file": f, "threads": t, "processors": n, "environment": env, "round": r, "visit": f"{f}-t{t}-p{n}{'-' + next(iter(env)).split('_')[1].lower() if env else ''}-{r}"}
                 for g, t, n, env, files in B_GROUPS if n == cpus for f in files]
        rows += block if r % 2 else block[::-1]
    return rows


def linux_visit(guard, row, attempt, read_peak=True):
    pack = pack_for(row["file"])
    if base.sha256(pack["path"]) != pack["sha256"]:
        raise ValueError("The file differs from its recorded hash")
    guard.floor = max(base.RAM_FLOOR, pack["total_file_bytes"] + base.RAM_MARGIN)
    try:
        guard.admit()
    finally:
        guard.floor = base.RAM_FLOOR
    home = fl.linux("printenv", "HOME")
    folder = RAW / "part-b"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{row['visit']}-attempt{attempt}"
    files = {k: Path(f"{stem}.{k}") for k in ("stdout.txt", "stderr.txt", "json", "job.json")}
    binary = f"{home}/{fl.BIN}"
    server = server_argv(fl.inside(pack["path"]), {"threads": row["threads"], "slots": 1, "context": stream.CONTEXT}, "{port}", "/tmp/phasecert-slots")
    server[0] = f"{binary}/llama-server"
    # The committed client clears GGML_ variables, so they are set here by env, which then becomes the server itself.
    argv = ["/usr/bin/env", f"LD_LIBRARY_PATH={binary}", *(f"{k}={v}" for k, v in row["environment"].items()), *server]
    job = {"argv": argv, "slots": "/tmp/phasecert-slots", "stdout": fl.inside(files["stdout.txt"]), "stderr": fl.inside(files["stderr.txt"]),
           "result": fl.inside(files["json"]), "order": fl.REQUESTS, "prompts": read(ROOT / "runs/final_2026_12/visits-exp2.json")["frozen_prompt_token_ids"],
           "generate": stream.GEN, "seed": stream.SEEDS, "read_memory": read_peak}
    files["job.json"].write_text(json.dumps(job), encoding="utf-8")
    fl.linux("python3", fl.inside(ROOT / "tools/final_linux_client.py"), fl.inside(files["job.json"]))
    guard.check()
    # final_linux.check() expects eight threads in the log. Confirm the real count first, then let it do its other checks.
    line = "n_threads = {0} (n_threads_batch = {0})"
    text = files["stderr.txt"].read_text("utf-8", "replace")
    if line.format(row["threads"]) not in text:
        raise ValueError("The log shows another thread count")
    shown = Path(f"{stem}.shown.txt")
    shown.write_text(text.replace(line.format(row["threads"]), line.format(8)), encoding="utf-8")
    try:
        found = fl.check({**files, "stderr.txt": shown}, job, fr.on_ac())
    finally:
        shown.unlink()
    if found["linux_cpus"] != row["processors"]:
        raise ValueError(f"Linux sees {found['linux_cpus']} processors")
    if not read_peak:
        return found
    return {**found, "file_bytes": pack["total_file_bytes"], "overhead_mb": (found["vm_hwm"] - pack["total_file_bytes"]) / pp.MB,
            "receipt": files["json"].relative_to(ROOT).as_posix()}


@contextmanager
def eight_processors():
    """Change one line of .wslconfig, restart WSL, and always put the original bytes back."""
    original = WSLCONFIG.read_bytes()
    backup = OUT / "wslconfig.backup"
    if not backup.is_file():
        backup.write_bytes(original)
    if original != backup.read_bytes() or original.count(b"processors=4") != 1:
        raise ValueError(".wslconfig is not in its expected state")
    try:
        WSLCONFIG.write_bytes(original.replace(b"processors=4", b"processors=8"))
        subprocess.run(["wsl.exe", "--shutdown"], check=True, timeout=120)
        sleep(10)
        yield
    finally:
        WSLCONFIG.write_bytes(backup.read_bytes())
        subprocess.run(["wsl.exe", "--shutdown"], check=True, timeout=120)
        print(".wslconfig restored:", hashlib.sha256(WSLCONFIG.read_bytes()).hexdigest() == hashlib.sha256(backup.read_bytes()).hexdigest(), flush=True)


def restore_wsl():
    """After a crash or power cut inside part B, put the original file back before anything else."""
    backup = OUT / "wslconfig.backup"
    if backup.is_file() and WSLCONFIG.read_bytes() != backup.read_bytes():
        WSLCONFIG.write_bytes(backup.read_bytes())
        subprocess.run(["wsl.exe", "--shutdown"], check=True, timeout=120)


# --- session

def done(part, rows):
    path = OUT / f"visits-{part}.json"
    saved = read(path) if path.is_file() else []
    return all(any(r["visit"] == row["visit"] and r["status"] == "completed" for r in saved)
               or sum(r["visit"] == row["visit"] for r in saved) >= 2 for row in rows)


def session():
    guard = base.Guard(DEADLINE.astimezone(timezone.utc))
    with guard:
        if any((p.info["name"] or "").lower().startswith("llama-") for p in psutil.process_iter(("name",))):
            raise fr.SessionPause("A llama.cpp process is already active")
        run_rows("a", interleaved(PART_A), lambda row, n: windows_visit(guard, RAW / "part-a", row, n))
        print("--- part a finished", flush=True)
        run_rows("b", part_b_rows(4), lambda row, n: linux_visit(guard, row, n))
        if not done("b", part_b_rows(8)):
            with eight_processors():
                run_rows("b", part_b_rows(8), lambda row, n: linux_visit(guard, row, n))
        subprocess.run(["wsl.exe", "--shutdown"], check=True, timeout=120)
        print("--- part b finished", flush=True)
        run_rows("c", part_c_order(), lambda row, n: windows_visit(guard, RAW / "part-c", row, n))
        print("--- part c finished", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--predict" in sys.argv:
        save_csv("predictions.csv", [{"part": part, **r} for part, rows in (("A", PART_A), ("C", PART_C)) for r in predictions(rows)])
        return 0
    if "--build-llama" in sys.argv:
        build_llama()
        return 0
    if "--rehearse" in sys.argv:
        """One run of each kind with a known or planned setting. No peak is read or printed."""
        guard = base.Guard(DEADLINE.astimezone(timezone.utc))
        with guard:
            w = windows_visit(guard, RAW / "rehearsal", {**setup("rehearsal", "q4_k", context=2560, slots=2), "visit": "windows-2-slots"}, 0, read_peak=False)
            print("windows", {k: w[k] for k in ("wall_seconds", "short_tok_s", "long_tok_s", "logged_kv_mib", "logged_compute_mib", "logged_output_mib")}, flush=True)
            row = {"file": "q5_k", "threads": 8, "processors": 4, "environment": {"MALLOC_MMAP_THRESHOLD_": "131072"}, "visit": "linux-environment"}
            x = linux_visit(guard, row, 0, read_peak=False)
            print("linux", {k: x[k] for k in ("wall_seconds", "short_tok_s", "linux_cpus", "cpu_library")}, flush=True)
        return 0
    code = [ROOT / "tools" / n for n in ("predictor_runs.py", "peak_predictor.py", "peak_predictor.json", "predictor_fit.py", "final_linux.py",
                                         "final_linux_client.py", "final_runs.py", "reframe.py")]
    with FileLock(str(OUT / "runner.lock"), timeout=0):
        base.require_committed(PLAN, OUT / "predictions.csv", *code)
        while True:
            restore_wsl()
            try:
                session()
                print("All steps finished", flush=True)
                return 0
            except TimeoutError as error:
                print(f"Stopped: {error}. Unfinished visits are not run.", flush=True)
                return 2
            except (fr.PowerBlocked, fr.SessionPause) as error:
                print(f"Paused {now()}: {error}", flush=True)
            if not fr.wait_for_power(LAST_START):
                return 2


if __name__ == "__main__":
    raise SystemExit(main())
