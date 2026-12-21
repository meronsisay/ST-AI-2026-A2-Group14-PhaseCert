"""Complete the approved CPU GPTQ repeats and frozen Option A additions."""

import argparse
import ctypes
from collections import defaultdict
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import psutil
from filelock import FileLock

from . import cpu_extension_gptq as gptq
from .config import ROOT
from .cpu_extension import RAW as NIGHT1_RAW, active_workers
from .cpu_extension_validation import check_payload, relative, tokens_for
from .cpu_final_extension import (DEPLOYMENTS, EVIDENCE as NIGHT3_REPORT, GPTQ as NIGHT3_GPTQ, INPUTS,
                                  NIGHT1, RESULTS as NIGHT3_RESULTS, SPEC, TASKS, machine, readiness)
from .cpu_prospective import NightGuard, SessionPause
from .cpu_prospective_plan import DISK_FLOOR, manifest
from .m2_protocol import read
from .m2_windows import PowerBlocked
from .manifest import now, sha256, write_json

NAME = "cpu-gptq-completion-v1"
RAW = ROOT/"runs/raw"/NAME
STAGES = RAW/"gptq"
PLAN = manifest(f"{NAME}-plan")
RESULTS = manifest(f"{NAME}-results")
SESSION = RAW/"session.json"
EVIDENCE = ROOT/"runs/evidence"/f"{NAME}.md"
ROOTS = (STAGES, NIGHT3_GPTQ, NIGHT1_RAW/"gptq")
LABELS = DEPLOYMENTS + TASKS
HOURS = 4
BLOCKED_EXIT = 2
OOM_CODES = (0xC0000017, 0xC000012D)


def resources():
    class PerformanceInfo(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
            "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [
                (name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]

    counters = PerformanceInfo()
    counters.cb = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    groups = defaultdict(lambda: {"processes": 0, "working_set_sum_bytes": 0, "private_sum_bytes": 0})
    for process in psutil.process_iter(("name", "memory_info")):
        info = process.info["memory_info"]
        if info:
            row = groups[process.info["name"]]
            row["processes"] += 1
            row["working_set_sum_bytes"] += info.rss
            row["private_sum_bytes"] += info.private
    return {**machine(), "commit_bytes": counters.CommitTotal*counters.PageSize,
            "commit_limit_bytes": counters.CommitLimit*counters.PageSize, "workers": active_workers(),
            "largest_process_groups": dict(sorted(groups.items(), key=lambda item: item[1]["working_set_sum_bytes"],
                                                 reverse=True)[:18])}


def admission(record):
    if record["workers"]:
        return "existing experiment worker"
    if not record["ac"]:
        return "AC power is required"
    if record["free_disk_bytes"] < DISK_FLOOR:
        return "disk reserve is below 4 GB"
    if record["available_ram_bytes"] < gptq.GPTQ_RAM:
        return "below frozen 8.50 GB physical RAM floor"
    return None


def freeze():
    paths = (
        Path(__file__), Path(gptq.__file__), gptq.WORKER, gptq.GPTQ_EVIDENCE, gptq.VENDOR_RAW/"validation/workloads.json",
        INPUTS, SPEC, NIGHT1, NIGHT3_RESULTS, NIGHT3_REPORT, manifest("cpu-gptq-validation"),
        manifest("cpu-de-corrective-results"), manifest("cpu-de-prospective-analysis"),
        manifest("cpu-de-extension-v1-results"), manifest("cpu-de-budget-v1-results"),
        ROOT/"paper/draft.md", ROOT/"tools/openvino_cpu_gptq.py", ROOT/"tools/packed_cpu_gptq.py",
        ROOT/"tools/evaluate_cpu_gptq.py", ROOT/"tools/run_cpu_gptq_completion.cmd",
        ROOT/"tools/run_cpu_gptq_completion.ps1",
    )
    definition = {"schema": 1, "sources": {relative(p): sha256(p) for p in paths}, "ordered_stages": list(LABELS),
                  "minimum_ram_bytes": gptq.GPTQ_RAM, "minimum_disk_bytes": DISK_FLOOR, "hours": HOURS,
                  "scope": "two fresh-process optimized GPTQ deployments followed by original Option A task additions"}
    if PLAN.is_file():
        if definition != read(PLAN):
            raise ValueError("Protected GPTQ or historical source changed")
    else:
        write_json(PLAN, definition)
    supplement = read(INPUTS)
    if supplement["original_sha256"] != sha256(SPEC):
        raise ValueError("Expanded validation identity differs from its original panel")
    tokenizer = read(NIGHT1)
    for task, dataset in supplement["datasets"].items():
        if "spans" in dataset:
            for span in dataset["spans"]:
                check_payload(span)
                tokens_for(span, tokenizer)
        else:
            check_payload(dataset)
            if len(dataset["items"]) != 128:
                raise ValueError(f"Frozen added item count differs for {task}")
    arc = supplement["datasets"]["arc_easy"]["items"]
    if sum(len(item["choices"]) == 5 for item in arc) != 1 or max(len(item["choices"]) for item in arc) != 5:
        raise ValueError("Frozen five-choice ARC-Easy item differs")
    return supplement


def completed_stage(label):
    for directory in ROOTS:
        path = directory/f"{label}.json"
        if path.is_file():
            record = read(path)
            gptq.verify_receipt(record)
            if record["label"] != label:
                raise ValueError("GPTQ checkpoint belongs to another planned stage")
            return relative(path)
    return None


def verify_worker(record):
    try:
        return WORKER_VERIFIER(record)
    except (IndexError, KeyError) as error:
        raise ValueError("Worker did not emit a complete deployment or validation receipt") from error


WORKER_VERIFIER = gptq.verify_receipt


def execute(*, preflight_only=False):
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"runner.lock"), timeout=0):
        state = read(SESSION) if SESSION.is_file() else {"attempts": []}
        snapshot = resources()
        attempt = {"started_at": now(), "preflight": snapshot, "preflight_only": preflight_only, "validated_stages": {}}
        state["attempts"].append(attempt)
        write_json(SESSION, state)
        guard = None
        try:
            reason = admission(snapshot)
            print(f"Available physical RAM {snapshot['available_ram_bytes']/1e9:.3f} GB, "
                  f"commit {snapshot['commit_bytes']/1e9:.3f}/{snapshot['commit_limit_bytes']/1e9:.3f} GB, "
                  f"disk free {snapshot['free_disk_bytes']/1e9:.3f} GB.", flush=True)
            if reason:
                raise SessionPause(reason)
            if preflight_only:
                attempt["status"] = "preflight passed"
                print("Admission passed. The preflight-only check launched no inference.", flush=True)
                return 0
            deadline = datetime.now(timezone.utc)+timedelta(hours=HOURS)
            attempt["deadline"] = deadline.isoformat()
            guard = NightGuard(deadline)
            with guard:
                guard.admit()
                supplement = freeze()
                probe = readiness()
                proof = RAW/"readiness"/f"{len(state['attempts']):03d}.json"
                write_json(proof, probe)
                attempt["backend_readiness"] = relative(proof)
                if not probe["backend"] or not probe["backend"]["synthetic_exact"]:
                    raise SessionPause("Pinned OpenVINO compressed-kernel readiness failed")
                STAGES.mkdir(exist_ok=True)
                with patch.object(gptq, "stage_dir", lambda: STAGES), patch.object(gptq, "verify_receipt", verify_worker):
                    for label in LABELS:
                        path = completed_stage(label)
                        if not path:
                            before = machine()
                            if before["available_ram_bytes"] < gptq.GPTQ_RAM:
                                raise SessionPause(f"Physical RAM dropped before {label} to {before['available_ram_bytes']} bytes")
                            gptq.gptq_stage(guard, label, supplement)
                            path = completed_stage(label)
                        if not path:
                            raise SessionPause(f"No verified completion for {label}. The stage receipts remain resumable.")
                        attempt["validated_stages"][label] = path
                        write_json(SESSION, state)
                attempt["status"] = "complete"
                return 0
        except (PowerBlocked, SessionPause) as error:
            attempt.update(status="blocked", reason=str(error))
            print(f"GPTQ paused. {error}.", flush=True)
            return BLOCKED_EXIT
        except Exception as error:
            attempt.update(status="interrupted", reason=str(error))
            raise
        finally:
            attempt.update(finished_at=now(), guard=guard.record if guard else None, final_resources=machine())
            write_json(SESSION, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "preflight", "report", "verify"))
    args = parser.parse_args()
    if args.mode in ("run", "preflight"):
        raise SystemExit(execute(preflight_only=args.mode == "preflight"))
    from .cpu_gptq_completion_report import publish

    publish(verify_only=args.mode == "verify")


if __name__ == "__main__":
    main()
