"""Record the Windows lifetime counters of an already-running GPTQ worker."""

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

import psutil

from phasecert.manifest import now, sha256, write_json
from phasecert.m2_windows import peak_memory


def capture(pid, launcher_pid, stdout):
    process = psutil.Process(pid)
    launcher = psutil.Process(launcher_pid)
    argv, launcher_argv = process.cmdline(), launcher.cmdline()
    if (process.ppid() != launcher_pid or argv[1:] != launcher_argv[1:]
            or "--worker" not in argv or process.children()):
        raise ValueError("Expected a leaf GPTQ worker with the same arguments as its launcher")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x00100000 | 0x0400 | 0x0010, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    path = stdout.with_suffix(".process.json")
    identity = {"worker_pid": pid, "launcher_pid": launcher_pid, "worker_argv": argv,
                "launcher_argv": launcher_argv, "worker_executable": process.exe(),
                "worker_started_at": datetime.fromtimestamp(process.create_time(), timezone.utc).isoformat(),
                "attached_at": now()}
    try:
        sampled = peak_memory(handle)
        write_json(path, {**identity, "status": "observing", "peak_live_sample": sampled})
        print(f"Attached to GPTQ worker {pid}, observed working-set peak {sampled['peak_working_set_bytes']:,} bytes", flush=True)
        while (wait := kernel.WaitForSingleObject(handle, 30_000)) == 258:
            sample = peak_memory(handle)
            sampled = {key: max(value, sample[key]) for key, value in sampled.items()}
        if wait != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        post_exit = peak_memory(handle)
        if any(post_exit[key] < value for key, value in sampled.items()):
            raise ValueError("Worker lifetime peak decreased after exit")
        exit_code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            raise ctypes.WinError(ctypes.get_last_error())
        write_json(path, {**identity, "status": "complete", "observed_exit_at": now(), "worker_exit_code": exit_code.value,
                          "stdout_sha256": sha256(stdout), "peak_live_sample": sampled, **post_exit})
        print(f"GPTQ worker {pid} lifetime peak working set {post_exit['peak_working_set_bytes']:,} bytes", flush=True)
    finally:
        kernel.CloseHandle(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("launcher_pid", type=int)
    parser.add_argument("stdout", type=Path)
    args = parser.parse_args()
    capture(args.pid, args.launcher_pid, args.stdout.resolve(strict=True))
