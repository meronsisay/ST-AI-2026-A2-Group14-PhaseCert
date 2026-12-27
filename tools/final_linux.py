"""Experiment 4: does the extra memory of Q5_K and Q6_K also appear in Linux? See runs/final_2026_12/PLAN_LINUX.md.

    python -B tools/final_linux.py             12 visits, resumable
    python -B tools/final_linux.py --rehearse  one Q4_K run that reads no memory, to test the code and time it
"""

import csv
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from statistics import fmean
from time import sleep

import psutil

import final_runs as run

base, stream, ROOT, OUT = run.base, run.stream, run.ROOT, run.OUT
PLAN = OUT / "PLAN_LINUX.md"
RAW = OUT / "raw" / "visits-linux"
BIN = "phasecert-b12900/llama-b12900"          # inside the Linux home folder
FILES = ("q4_k", "q5_k", "q6_k", "q8_0")
ORDER = [f"{name}-{r + 1}" for r in range(3) for name in FILES[r:] + FILES[:r]]
REQUESTS = [(n, True) for n in ("dev-short-ledger", "dev-long-inventory")]
REQUESTS += [(n, False) for _ in range(stream.REPETITIONS) for n in stream.PROMPTS]
PREDICTED = {"q8_0": 0.0, "q5_k": 3.3, "q6_k": 3.3}
TOLERANCE, MB = 1.5, 1e6
LAST_START = run.DEADLINE - timedelta(minutes=11)


def linux(*argv, timeout=900):
    done = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", *argv], capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"Linux command failed: {done.stderr[-400:]}")
    return done.stdout.strip()


def inside(path):
    path = str(path).replace("\\", "/")
    return f"/mnt/{path[0].lower()}{path[2:]}"


def ready(floor):
    """Wait for mains power and enough free RAM (the rule of the Windows visits). Return the free RAM."""
    while True:
        ram = psutil.virtual_memory().available
        if run.on_ac() and ram >= floor:
            return ram
        if datetime.now(run.LOCAL) > LAST_START:
            raise run.SessionPause("Conditions were not met before the deadline")
        print(f"Waiting: mains power {run.on_ac()}, free RAM {ram / 1e9:.1f} of {floor / 1e9:.1f} GB", flush=True)
        sleep(60)


def visit(label, attempt, read_memory=True):
    name = label.rsplit("-", 1)[0]
    pack = base.pack_for(name)
    model = ROOT / pack["path"]
    if model.stat().st_size != pack["total_file_bytes"] or base.sha256(model) != pack["sha256"]:
        raise ValueError(f"{name} differs from its recorded hash")
    home = linux("printenv", "HOME")
    stem = RAW / f"{label}-attempt{attempt}"
    server = [f"{home}/{BIN}/llama-server", "-m", inside(model), "--host", "127.0.0.1", "--port", "{port}",
              "--load-mode", "none", "-t", "8", "-tb", "8", "-ngl", "0", "-np", "1", "-c", str(stream.CONTEXT), "-b", "2048",
              "-ub", "512", "-ctk", "f16", "-ctv", "f16", "--cache-ram", "0", "--cache-reuse", "0", "--no-context-shift",
              "--no-warmup", "--spec-type", "none", "--no-ui", "--slots", "--slot-save-path", "/tmp/phasecert-slots",
              "--offline", "-fit", "off", "-lv", "4"]
    prompts = base.read(OUT / "visits-exp2.json")["frozen_prompt_token_ids"]
    files = {k: stem.with_name(f"{stem.name}.{k}") for k in ("stdout.txt", "stderr.txt", "json", "job.json")}
    job = {"argv": server, "slots": "/tmp/phasecert-slots", "stdout": inside(files["stdout.txt"]),
           "stderr": inside(files["stderr.txt"]), "result": inside(files["json"]), "order": REQUESTS, "prompts": prompts,
           "generate": stream.GEN, "seed": stream.SEEDS, "read_memory": read_memory}
    files["job.json"].write_text(json.dumps(job), encoding="utf-8")
    ram = ready(max(base.RAM_FLOOR, pack["total_file_bytes"] + base.RAM_MARGIN))
    linux("python3", inside(ROOT / "tools/final_linux_client.py"), inside(files["json"]).replace(".json", ".job.json"))
    row = {"visit": label, "file": name, "attempt": attempt, "file_bytes": pack["total_file_bytes"], "file_sha256": pack["sha256"],
           "receipt": files["json"].relative_to(ROOT).as_posix(), "windows_ram_at_launch": ram}
    return row, check(files, job, run.on_ac())


def check(files, job, ac_after):
    """Everything the Windows visits check that also exists here. Returns the measured values or raises."""
    seen, log = base.read(files["json"]), files["stderr.txt"].read_text("utf-8", "replace") + files["stdout.txt"].read_text("utf-8", "replace")
    if seen.get("error") or not seen["stopped_by_client"] or not ac_after:
        raise ValueError(seen.get("error") or "The server stopped early or mains power was lost")
    for text in ("load_mode = none", "CPU model buffer", "offloaded 0/", "n_threads = 8 (n_threads_batch = 8)", "prompt cache is disabled"):
        if text not in log:
            raise ValueError(f"The log lacks: {text}")
    if not seen["props"]["build_info"].startswith("b12900-") or seen["props"]["default_generation_settings"]["n_ctx"] != stream.CONTEXT:
        raise ValueError("Build or context differs")
    if [(r["prompt_id"], r["warmup"]) for r in seen["requests"]] != REQUESTS:
        raise ValueError("Requests differ")
    parsed = [stream.parse_request(r, stream.PROMPTS[r["prompt_id"]][1]) for r in seen["requests"]]
    speed = {w: fmean(1000 / p["tpot_ms"] for r, p in zip(seen["requests"], parsed)
                      if not r["warmup"] and stream.PROMPTS[r["prompt_id"]][0] == w) for w in ("short", "long")}
    info = re.search(r"system_info:.*", log)
    result = {"build": seen["props"]["build_info"], "cpu_library": " ".join(seen["cpu_libraries"]), "linux_cpus": seen["cpus"],
              "kernel": seen["kernel"], "short_tok_s": speed["short"], "long_tok_s": speed["long"], "wall_seconds": seen["wall_seconds"],
              "system_info": info.group(0).strip() if info else ""}
    if job["read_memory"]:
        m = seen["memory"]
        if m["VmHWM"] <= 0 or abs(m["VmHWM"] - seen["ru_maxrss"]) > 2e6:
            raise ValueError(f"The two peak readings differ: {m['VmHWM']} and {seen['ru_maxrss']}")
        result.update(vm_hwm=m["VmHWM"], ru_maxrss=seen["ru_maxrss"], rss_anon=m["RssAnon"], rss_file=m["RssFile"])
    return result


def summarise(rows):
    good = [r for r in rows if r["status"] == "completed"]
    for r in good:
        r["overhead_mb"] = (r["vm_hwm"] - r["file_bytes"]) / MB
    means = {n: [r["overhead_mb"] for r in good if r["file"] == n] for n in FILES}
    table = []
    for n, v in means.items():
        gap = fmean(v) - fmean(means["q4_k"]) if v and means["q4_k"] else None
        table.append({"file": n, "visits": len(v), "overhead_mean": fmean(v) if v else None, "overhead_min": min(v, default=None),
                      "overhead_max": max(v, default=None), "gap_to_q4_k": gap, "predicted_gap": PREDICTED.get(n),
                      "holds": None if n == "q4_k" or gap is None else abs(gap - PREDICTED[n]) <= TOLERANCE})
    for name, data in (("exp4_linux.csv", table), ("exp4_linux_visits.csv", rows)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader()
            w.writerows(data)
    return table


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if "--rehearse" in sys.argv:
        print(visit("q4_k-0", 0, read_memory=False))
        return
    base.require_committed(PLAN, *(ROOT / "tools" / n for n in ("final_linux.py", "final_linux_client.py")))
    saved = OUT / "visits-linux.json"
    rows = base.read(saved) if saved.is_file() else []
    for label in ORDER:
        for attempt in (1, 2):
            past = [r for r in rows if r["visit"] == label]
            if any(r["status"] == "completed" for r in past) or len(past) >= attempt:
                continue
            if datetime.now(run.LOCAL) > LAST_START:
                print("Deadline: the remaining visits are not run")
                return
            try:
                row, found = visit(label, attempt)
                rows.append({**row, "status": "completed", **found})
            except run.SessionPause:
                raise
            except Exception as error:
                rows.append({"visit": label, "file": label.rsplit("-", 1)[0], "attempt": attempt, "status": "invalid",
                             "reason": f"{type(error).__name__}: {error}"})
            base.write_json(saved, rows)
            print(label, rows[-1]["status"], rows[-1].get("reason", ""), f"{rows[-1].get('wall_seconds', 0):.0f} s", flush=True)
    for row in summarise(rows):
        print(row)


if __name__ == "__main__":
    main()
