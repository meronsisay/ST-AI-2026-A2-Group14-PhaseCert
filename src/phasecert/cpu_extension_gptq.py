"""Run resource-gated fresh OpenVINO GPTQ stages with separate raw receipts."""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from time import perf_counter, sleep
from uuid import uuid4

import psutil

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_extension import GPTQ_RAM, JOURNAL, RAW
from .cpu_extension_validation import relative, tokens_for
from .cpu_prospective import SessionPause
from .cpu_prospective_plan import manifest
from .m2_protocol import read
from .m2_windows import PowerBlocked, peak_memory, sleep_events
from .manifest import now, sha256, write_json

WORKER = ROOT/"tools/cpu_extension_gptq_worker.py"
VENDOR_RAW = ROOT/"runs/raw/cpu-feasibility/quant-backend"
GPTQ_EVIDENCE = manifest("cpu-gptq-packed-ov")


def vendor_identity():
    vendor = read(manifest("cpu-gptq-validation"))["identity"]
    archived = read(GPTQ_EVIDENCE)
    identity = archived["identity"]
    stage = archived["stages"]["parity"]
    snapshot = VENDOR_RAW/"recovery"/vendor["revision"]
    sources = {"model.safetensors": vendor["weights_sha256"], **vendor["other_hashes"]}
    if any(sha256(snapshot/name) != expected for name, expected in sources.items()):
        raise ValueError("Vendor checkpoint differs from archived GPTQ")
    files = {"packed_loader_sha256": "packed_cpu_gptq.py", "openvino_projection_sha256": "openvino_cpu_gptq.py",
             "evaluator_sha256": "evaluate_cpu_gptq_packed.py"}
    if (sha256(VENDOR_RAW/"validation/workloads.json") != vendor["workloads_sha256"]
            or any(sha256(ROOT/"tools"/name) != identity[key] for key, name in files.items())
            or any(sha256(ROOT/stage[name]) != stage["sha256"][name] for name in ("stdout", "stderr"))
            or sha256(ROOT/stage["process_receipt"]) != stage["sha256"]["process"]):
        raise ValueError("Vendor comparison protocol or compressed-kernel evidence changed")
    return snapshot, vendor


def stage_dir():
    return RAW/"gptq"


def verify_receipt(record):
    if record["status"] != "complete":
        raise ValueError("GPTQ attempt was incomplete")
    for name in ("stdout", "stderr", "input"):
        if sha256(ROOT/record[name]) != record["sha256"][name]:
            raise ValueError(f"GPTQ raw {name} changed")
    lines = [json.loads(line) for line in (ROOT/record["stdout"]).read_text(encoding="utf-8").splitlines()]
    if (lines[0]["pid"] != record["pid"] or lines[0]["threads"] != 8 or lines[0]["backend"] != "openvino"
            or lines[0]["compiled_u4_projections"] != 196 or record["exit_code"] != 0 or record["sleep_events"]):
        raise ValueError("GPTQ CPU worker receipt differs from the frozen execution")
    phases = [json.loads(line) for line in (ROOT/record["stderr"]).read_text(encoding="utf-8").splitlines()
              if line.startswith('{"phase":')]
    if (phases[-1]["phase"] != "before_exit" or len([p for p in phases if p["phase"] == "projection_compiled"]) != 196
            or any(p["pid"] != record["pid"] or not 0 < p["working_set_bytes"] <= p["peak_working_set_bytes"]
                   <= record["peak_working_set_bytes"] for p in phases)):
        raise ValueError("GPTQ memory or compilation observations are incomplete")
    plan = read(ROOT/record["input"])
    if record["stage"] == "deployment":
        from statistics import fmean

        requests = [row["request"] for row in lines[1:-1]]
        expected = [("dev-short-ledger", True), ("dev-long-inventory", True)]
        expected += [(key, False) for _ in range(plan["repetitions"]) for key in plan["prompt_order"]]
        if [(r["prompt"], r["warmup"]) for r in requests] != expected:
            raise ValueError("Unexpected GPTQ workload or warm-up")
        n = plan["generated_tokens"]
        for r in requests:
            if (len(r["token_ids"]) != n or len(r["arrivals_ns"]) != n
                    or not all(a < b for a, b in zip([r["start_ns"], *r["arrivals_ns"]], r["arrivals_ns"]))):
                raise ValueError("Invalid GPTQ token timeline")
        workloads = {}
        for key in ("short", "long"):
            rows = [r for r in requests if not r["warmup"] and plan["prompts"][r["prompt"]]["workload"] == key]
            durations = [r["arrivals_ns"][-1]-r["arrivals_ns"][0] for r in rows]
            workloads[key] = {"ttft_ms": fmean((r["arrivals_ns"][0]-r["start_ns"])/1e6 for r in rows),
                              "tpot_ms": fmean(d/(n-1)/1e6 for d in durations),
                              "decode_tokens_per_second": fmean((n-1)*1e9/d for d in durations)}
        if {"requests": len(requests), "workloads": workloads} != lines[-1]["result"]:
            raise ValueError("GPTQ timing aggregate differs from token arrivals")
    else:
        task = plan["datasets"][record["stage"]]
        rows = [row["score"] for row in lines[1:-1]]
        if "spans" in task:
            from math import exp

            keys = [(span["path"], i) for span in task["spans"] for i in range(4)]
            if [(r["span"], r["window"]) for r in rows] != keys or any(r["tokens"] != 255 for r in rows):
                raise ValueError("GPTQ additional perplexity panel differs")
            result = {"ppl": exp(sum(r["nll"] for r in rows)/sum(r["tokens"] for r in rows)), "windows": len(rows)}
        else:
            if len(rows) != 128:
                raise ValueError("GPTQ additional item panel is incomplete")
            for row, item in zip(rows, task["items"], strict=True):
                scores = row["option_mean_logprobs"]
                if len(scores) != len(item["choices"]):
                    raise ValueError("GPTQ option counts differ")
                winner = max(range(len(scores)), key=scores.__getitem__)
                if (row["source_id"], row["predicted"], row["correct"]) != (item["source_id"], winner, int(winner == item["answer"])):
                    raise ValueError("GPTQ additional item or response differs")
            correct = sum(r["correct"] for r in rows)
            result = {"accuracy": correct/len(rows), "correct": correct, "items": len(rows)}
        if lines[-1]["result"] != result:
            raise ValueError("GPTQ quality aggregate differs from raw scores")
    return lines, phases


def gptq_stage(guard, label, supplement):
    directory = stage_dir()
    directory.mkdir(exist_ok=True)
    target = directory/f"{label}.json"
    if target.is_file():
        verify_receipt(read(target))
        return
    attempts = sorted(directory.glob(f"attempt-{label}-*.json"))
    for receipt in attempts:
        previous = read(receipt)
        if previous["status"] == "complete":
            verify_receipt(previous)
            write_json(target, previous)
            return
    if len(attempts) >= 2:
        return
    guard.admit()
    available = psutil.virtual_memory().available
    if available < GPTQ_RAM:
        write_json(directory/f"blocked-{label}.json", {"stage": label, "at": now(),
                   "available_ram_bytes": available, "required_ram_bytes": GPTQ_RAM})
        print(f"GPTQ {label} blocked: {available} B available, {GPTQ_RAM} B required", flush=True)
        return
    stage = "deployment" if label.startswith("deployment-") else label
    need = 1050 if label == "hellaswag" else 550
    if datetime.now(timezone.utc)+timedelta(seconds=need) >= guard.deadline:
        write_json(directory/f"blocked-{label}.json", {"stage": label, "at": now(), "reason": "insufficient time"})
        return
    snapshot, vendor = vendor_identity()
    original = VENDOR_RAW/"validation/workloads.json"
    input_path = original
    if stage != "deployment":
        data = read(original)
        entry = supplement["datasets"][stage]
        if "spans" in entry:
            data["datasets"][stage] = {"spans": [{**span, "path": str(ROOT/span["path"]),
                "token_ids": tokens_for(span, read(JOURNAL))[:2048]} for span in entry["spans"]]}
        else:
            data["datasets"][stage] = {"items": entry["items"]}
        input_path = directory/f"{label}-inputs.json"
        write_json(input_path, data)
    site = ROOT/".venv/cpu-gptq/Lib/site-packages"
    support = ROOT/".venv/Lib/site-packages"
    search = (ROOT/"runs/raw/cpu-gptq-packed/openvino-deps", ROOT/"src", site, support)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8",
               MKL_NUM_THREADS="8", OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0",
               PYTHONNOUSERSITE="1", USE_TF="0", PYTHONPATH=os.pathsep.join(map(str, search)))
    nonce = uuid4().hex[:12]
    prefix = directory/f"attempt-{label}-{nonce}"
    stdout, stderr, receipt = (prefix.with_suffix(ext) for ext in (".stdout", ".stderr", ".json"))
    args = [sys._base_executable, "-B", str(WORKER), str(snapshot), str(input_path), stage]
    record = {"status": "running", "label": label, "stage": stage, "started_at": now(), "command": args,
              "stdout": relative(stdout), "stderr": relative(stderr), "input": relative(input_path),
              "snapshot_sha256": vendor["weights_sha256"], "available_ram_bytes": available}
    write_json(receipt, record)
    start = perf_counter()
    samples = []
    try:
        with stdout.open("wb") as out, stderr.open("wb") as err, subprocess.Popen(args, cwd=ROOT, env=env,
                                                                                stdout=out, stderr=err) as proc:
            record["pid"] = proc.pid
            monitor = psutil.Process(proc.pid)
            try:
                while proc.poll() is None:
                    guard.check()
                    try:
                        samples.append([now(), monitor.memory_info().wset])
                    except psutil.NoSuchProcess:
                        break
                    sleep(.5)
            finally:
                if proc.poll() is None:
                    if sys.exc_info()[0]:
                        proc.terminate()
                    proc.wait()
            record["exit_code"] = proc.returncode
            record.update(peak_memory(proc._handle))
        record.update(finished_at=now(), duration_seconds=perf_counter()-start, resident_samples=samples)
        record["sleep_events"] = sleep_events(record["started_at"], record["finished_at"])
        record["sha256"] = {name: sha256(ROOT/record[name]) for name in ("stdout", "stderr", "input")}
        record.update(pilot.cap_result(record["peak_working_set_bytes"]))
        record["cap_status"] = record["status"]
        record["status"] = "complete"
        verify_receipt(record)
        write_json(receipt, record)
        write_json(target, record)
    except (PowerBlocked, ValueError, OSError, RuntimeError, SessionPause) as error:
        record.update(status="invalid", reason=str(error), finished_at=now(), duration_seconds=perf_counter()-start)
        write_json(receipt, record)
        if isinstance(error, (PowerBlocked, SessionPause)):
            raise
        print(f"Invalid GPTQ {label} attempt: {error}", flush=True)
        gptq_stage(guard, label, supplement)
