"""Resolve and invoke llama.cpp executables from the configured release."""

import ctypes
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .config import ROOT, load_config
from .manifest import Manifest, now, sha256


@dataclass
class Output:
    stdout: str
    stderr: str
    returncode: int
    peak_bytes: int | None


def _peak_working_set(handle):
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    get_counters = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_counters.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get_counters.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not get_counters(int(handle), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    if not counters.PeakWorkingSetSize:
        raise RuntimeError("Windows returned a zero peak working set after process exit")
    return counters.PeakWorkingSetSize


class Runtime:
    def __init__(self, config=None, manifest=None):
        self.config = load_config() if config is None else config
        self.manifest = manifest or Manifest(f"run-{uuid4().hex}", self.config)
        self.directory = (ROOT / self.config["runtime"]["path"]).resolve()
        self.capabilities = None
        self._verified_inputs = {}

    def verify_input(self, artifact):
        path = (ROOT / artifact["path"]).resolve()
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns, artifact["sha256"])
        if self._verified_inputs.get(path) != signature:
            if sha256(path) != artifact["sha256"]:
                raise ValueError(f"Input SHA256 mismatch for {path}")
            self._verified_inputs[path] = signature
        return path

    def run(self, tool, args, *, label=None, peak=False, check=True, observe_stdout=None):
        if tool not in ("quantize", "bench", "perplexity", "imatrix", "tokenize"):
            raise ValueError(f"Unsupported llama.cpp tool: {tool}")
        if peak and os.name != "nt":
            raise OSError("Peak working set measurement requires Windows")
        executable = self.directory / f"llama-{tool}.exe"
        argv = [str(executable), *map(str, args)]
        commands = self.manifest.data["commands"]
        prefix = self.manifest.raw / f"{len(commands):03d}-{label or tool}"
        stdout_path = prefix.with_suffix(".stdout.txt")
        stderr_path = prefix.with_suffix(".stderr.txt")
        entry = {"argv": argv, "cwd": str(ROOT), "started_at": now(),
                 "stdout": str(stdout_path.relative_to(ROOT)), "stderr": str(stderr_path.relative_to(ROOT))}
        commands.append(entry)
        self.manifest.save()
        start = perf_counter()
        try:
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                with subprocess.Popen(argv, cwd=ROOT, stdout=stdout, stderr=stderr) as process:
                    entry["pid"] = process.pid
                    if observe_stdout is not None:
                        entry["stdout_observations"] = observe_stdout(process, stdout_path, start)
                    code = process.wait()
                    entry["exit_code"] = code
                    memory = _peak_working_set(process._handle) if peak and code == 0 else None
            result = Output(stdout_path.read_text(encoding="utf-8", errors="replace"),
                            stderr_path.read_text(encoding="utf-8", errors="replace"), code, memory)
            entry["peak_working_set_bytes"] = memory
            if check and code:
                raise RuntimeError(f"{executable.name} exited {code}. See {stderr_path} and {stdout_path}")
            return result
        except Exception as error:
            entry["error"] = str(error)
            raise
        finally:
            entry.update(finished_at=now(), wall_seconds=perf_counter() - start)
            self.manifest.save()

    def probe(self):
        if self.capabilities is not None:
            return self.capabilities
        help_text = {}
        for tool in ("quantize", "perplexity", "bench"):
            result = self.run(tool, ["--help"], label=f"help-{tool}", check=False)
            help_text[tool] = result.stdout + "\n" + result.stderr

        def flag(tool, name):
            return bool(re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", help_text[tool]))

        capability = {"tensor_type": flag("quantize", "--tensor-type"),
                      "kl_divergence_base": flag("perplexity", "--kl-divergence-base"),
                      "kl_divergence": flag("perplexity", "--kl-divergence"),
                      "depth_option": next((arg for arg in ("--n-depth", "-d") if flag("bench", arg)), None),
                      "no_warmup": flag("bench", "--no-warmup")}
        self.manifest.data["runtime_capabilities"] = capability
        self.manifest.save()
        if not all(capability[key] for key in ("tensor_type", "kl_divergence_base", "kl_divergence")):
            raise RuntimeError(f"Runtime gate failed: {capability}")
        self.capabilities = capability
        return capability
