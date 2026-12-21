"""Check a Windows hard pageable working-set ceiling on a bounded process."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
from ctypes import wintypes

import psutil

from phasecert.config import ROOT
from phasecert.m2_windows import peak_memory
from phasecert.manifest import now, write_json
from phasecert.ram_pilot import CAP

HARD_MAX = 0x4
CREATE_SUSPENDED = 0x4
PAGE_TEST_BYTES = 384 * 1024**2
SMALL_CAP_BYTES = 256 * 1024**2


def set_limit(handle, cap):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get = kernel.GetProcessWorkingSetSizeEx
    get.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(wintypes.DWORD))
    get.restype = wintypes.BOOL
    minimum, maximum, flags = ctypes.c_size_t(), ctypes.c_size_t(), wintypes.DWORD()
    values = (ctypes.byref(minimum), ctypes.byref(maximum), ctypes.byref(flags))
    if not get(handle, *values):
        raise ctypes.WinError(ctypes.get_last_error())
    set_size = kernel.SetProcessWorkingSetSizeEx
    set_size.argtypes = (wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD)
    set_size.restype = wintypes.BOOL
    if not set_size(handle, minimum.value, cap, (flags.value & ~0x8) | HARD_MAX):
        raise ctypes.WinError(ctypes.get_last_error())
    if not get(handle, *values):
        raise ctypes.WinError(ctypes.get_last_error())
    if not (flags.value & HARD_MAX) or maximum.value != cap:
        raise ValueError("Windows did not confirm the exact hard working-set ceiling")
    return {"minimum_bytes": minimum.value, "maximum_bytes": maximum.value, "flags": flags.value}


def resume_primary(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_thread = kernel.OpenThread
    open_thread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    open_thread.restype = wintypes.HANDLE
    threads = psutil.Process(pid).threads()
    thread, = threads
    handle = open_thread(0x0002, False, thread.id)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        kernel.ResumeThread.argtypes = (wintypes.HANDLE,)
        kernel.ResumeThread.restype = wintypes.DWORD
        if kernel.ResumeThread(handle) != 1:
            raise ValueError("Unexpected suspended thread count")
    finally:
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle(handle)


def popen_with_ceiling(command, cap, **options):
    process = subprocess.Popen(command, creationflags=CREATE_SUSPENDED, **options)
    try:
        process.ceiling = set_limit(process._handle, cap)
        resume_primary(process.pid)
    except BaseException:
        process.kill()
        process.wait()
        raise
    return process


def worker():
    # Bounded commitment and one write per page. This is a counter probe, not an OOM test.
    data = bytearray(PAGE_TEST_BYTES)
    for i in range(0, len(data), 4096):
        data[i] = 1
    print(json.dumps({"pid": os.getpid(), "touched_bytes": len(data)}), flush=True)


def run():
    if psutil.virtual_memory().available < 2_000_000_000:
        raise RuntimeError("Insufficient available RAM for the bounded counter probe")
    options = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True, "cwd": ROOT,
               "env": dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT / ".venv/Lib/site-packages"))))}
    argv = [sys._base_executable, "-B", __file__, "--worker"]
    results = []
    for cap in (None, SMALL_CAP_BYTES, CAP):
        with (subprocess.Popen(argv, **options) if cap is None else popen_with_ceiling(argv, cap, **options)) as child:
            try:
                stdout, stderr = child.communicate(timeout=90)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
            if child.returncode:
                raise RuntimeError(stderr)
            row = json.loads(stdout)
            if row["pid"] != child.pid or row["touched_bytes"] != PAGE_TEST_BYTES:
                raise ValueError("Counter probe did not observe the real child or finish touching pages")
            results.append({**row, **peak_memory(child._handle), "cap_bytes": cap,
                            "accepted_settings": getattr(child, "ceiling", None), "command": argv})
    checks = {
        "uncapped_peak_exceeds_small_ceiling": results[0]["peak_working_set_bytes"] > SMALL_CAP_BYTES,
        "bounded_resident_peak_within_small_ceiling": 0 < results[1]["peak_working_set_bytes"] <= SMALL_CAP_BYTES,
        "bounded_commit_exceeds_small_ceiling": results[1]["peak_commit_bytes"] > SMALL_CAP_BYTES,
        "frozen_ceiling_accepted": results[2]["accepted_settings"]["maximum_bytes"] == CAP,
        "bounded_peak_within_frozen_ceiling": 0 < results[2]["peak_working_set_bytes"] <= CAP,
    }
    stamp = now()
    dest = ROOT / "runs/manifests/cpu-resident-ceiling.json"
    attempts = ROOT / "runs/raw/cpu-resident-ceiling"
    attempts.mkdir(parents=True, exist_ok=True)
    receipt = {"at": stamp, "scope": "bounded process capability probe; primary model comparisons use post-measurement gating",
               "status": "verified" if all(checks.values()) else "ceiling unconfirmed", "checks": checks, "results": results}
    write_json(attempts / f"{stamp.replace(':', '-')}.json", receipt)
    write_json(dest, receipt)
    print(f"{receipt['status']}. Receipt: {dest}", flush=True)
    if not all(checks.values()):
        raise ValueError(f"Observed working-set peaks did not substantiate the hard ceiling: {checks}")


def run_native():
    from filelock import FileLock

    from phasecert import ram_pilot as pilot
    from phasecert.config import load_config
    from phasecert.cpu_feasibility import measure
    from phasecert.m2_protocol import read, verify_inputs
    from phasecert.m2_windows import Awake
    from phasecert.m3_stream import RequestRuntime
    from phasecert.manifest import sha256
    from phasecert.runtime import Runtime

    class CeilingRuntime(RequestRuntime):
        def open_server(self, argv, **options):
            process = popen_with_ceiling(argv, CAP, **options)
            self.manifest.data["commands"][-1]["resident_ceiling"] = process.ceiling
            return process

    name = "cpu-resident-ceiling-native"
    raw = ROOT / "runs/raw" / name
    raw.mkdir(parents=True, exist_ok=True)
    source = ROOT / "runs/manifests/cpu-resident-ceiling.json"
    if read(source)["results"][-1]["accepted_settings"]["maximum_bytes"] != CAP:
        raise ValueError("The working-set capability probe did not establish the frozen ceiling")
    signed = read(pilot.SIGNOFF)
    baseline = read(pilot.PATH)
    with FileLock(str(raw / "runner.lock"), timeout=0), Awake() as guard:
        config = load_config(ROOT / "configs/phasecert.blocks.json")
        journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                     name=name, raw=raw, path=ROOT / f"runs/manifests/{name}.json",
                                     plan={"cap_bytes": CAP, "cap_enforced": "before process execution, pageable working set",
                                           "cap_probe_sha256": sha256(source), "artifact": "uniform q8_0 only"})
        journal.guard = guard
        original = Runtime(load_config(), journal)
        verify_inputs(original)
        runtime = CeilingRuntime(config, journal)
        runtime.capabilities = original.capabilities
        result = measure(runtime, "capped-q8_0", baseline["artifacts"]["q8_0"])
        if result["status"] in pilot.DONE:
            command = journal.data["commands"][result["receipt"]["command_id"]]
            if command.get("resident_ceiling", {}).get("maximum_bytes") != CAP or result["peak_working_set_bytes"] > CAP:
                raise ValueError("Observed capped process does not establish the live ceiling")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker()
    elif args.native:
        run_native()
    else:
        run()
