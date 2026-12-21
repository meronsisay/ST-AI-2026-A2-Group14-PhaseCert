"""Verified M2 inputs, durable command receipts, and phase benchmarks."""

import hashlib
import json
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from gguf import GGUFReader

from .bench import summarize
from .config import ROOT
from .manifest import Manifest, machine_info, now, sha256, write_json
from .m2_windows import PowerBlocked, on_ac, peak_memory, sleep_events
from .quality import _validate_ref
from .runtime import Runtime

RAW = ROOT / "runs/raw/m2"
MANIFEST = ROOT / "runs/manifests/m2.json"
M1_MANIFEST = ROOT / "runs/manifests/m1-foundation.json"
M1_EVIDENCE = ROOT / "runs/evidence/m1-foundation.md"
PHASES = ("prefill_ms", "decode_ms_per_token")
PROMPTS = (128, 1024)
PROTOCOL = {"build": 12900, "threads": 8, "prompts": list(PROMPTS), "generated": 64,
            "warmups": 2, "repetitions": 10, "load_mode": "none", "gpu_layers": 0,
            "depth": "prompt length for decode, zero for prefill", "processes": "fresh per phase and workload",
            "retry": "One repeat of an invalid phase or KL command. Retain all raw attempts and all valid samples."}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Journal(Manifest):
    """Write raw command receipts before the mutable manifest snapshot."""

    def __init__(self, config):
        self.receipts = RAW / "commands"
        self.results = RAW / "records"
        self.job_key = None
        self.guard = None
        self.receipts.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)
        previous = read(MANIFEST) if MANIFEST.exists() else None
        if previous is not None:
            if previous["config"] != config:
                raise ValueError("M2 checkpoint configuration differs from the current config")
            previous["commands"] = [read(p) for p in sorted(self.receipts.glob("*.json"))]
        super().__init__("m2", config, raw_root=RAW, previous=previous)

    @contextmanager
    def job(self, key):
        previous = self.job_key
        self.job_key = key
        try:
            yield
        finally:
            self.job_key = previous

    def save(self):
        commands = self.data["commands"]
        if commands:
            command = commands[-1]
            if "command_id" not in command:
                start = {"command_id": len(commands)-1, "job_key": self.job_key, "ac_at_start": on_ac()}
                write_json(self.receipts / f"{start['command_id']:06}.json", {**command, **start})
                command.update(start)
            if "finished_at" in command and "raw_sha256" not in command:
                losses = [stamp for stamp in self.guard.record["ac_losses"]
                          if command["started_at"] <= stamp <= command["finished_at"]] if self.guard else []
                hashes = {field: sha256(ROOT / command[field]) for field in ("stdout", "stderr")
                          if (ROOT / command[field]).is_file()}
                finish = {"ac_at_end": on_ac(), "ac_losses": losses, "raw_sha256": hashes}
                write_json(self.receipts / f"{command['command_id']:06}.json", {**command, **finish})
                command.update(finish)
        super().save()

    def prior(self, key):
        return [item for item in self.data["commands"] if item.get("job_key") == key]

    def checkpoint(self, key, record):
        write_json(self.results / f"{key}.json", {"key": key, **record})

    def saved(self, key):
        path = self.results / f"{key}.json"
        return read(path) if path.exists() else None


def raw_text(command):
    if set(command.get("raw_sha256", {})) != {"stdout", "stderr"}:
        raise ValueError("Command has no complete raw-output receipt")
    logs = []
    for field in ("stdout", "stderr"):
        path = ROOT / command[field]
        if sha256(path) != command["raw_sha256"][field]:
            raise ValueError(f"Raw {field} checksum differs from its receipt")
        logs.append(path.read_text(encoding="utf-8", errors="replace"))
    return logs


class M2Runtime(Runtime):
    def recheck_memory(self):
        """Verify both post-exit counters with a known private, touched allocation."""
        self.manifest.guard.check()
        allocation = 128 * 1024**2
        script = f"import ctypes; x=(ctypes.c_ubyte*{allocation})(); ctypes.memset(x, 1, len(x))"
        argv = [sys._base_executable, "-c", script]
        with subprocess.Popen(argv, cwd=ROOT) as process:
            code = process.wait()
            values = peak_memory(process._handle) if code == 0 else {}
        result = {"argv": argv, "at": now(), "exit_code": code, "private_bytes": allocation, **values}
        self.manifest.data.setdefault("memory_instrumentation_checks", []).append(result)
        self.manifest.save()
        if min(values.values(), default=0) < allocation:
            raise RuntimeError("Post-exit memory counter recheck did not capture the private allocation")

    def run_benchmark(self, args, label):
        """Extend the M1 runner with both lifetime counters and durable receipts."""
        journal = self.manifest
        journal.guard.check()
        index = len(journal.data["commands"])
        executable = self.directory / "llama-bench.exe"
        argv = [str(executable), *map(str, args)]
        stdout = journal.raw / f"{index:03}-{label}.stdout.txt"
        stderr = journal.raw / f"{index:03}-{label}.stderr.txt"
        command = {"argv": argv, "cwd": str(ROOT), "started_at": now(),
                   "stdout": stdout.relative_to(ROOT).as_posix(), "stderr": stderr.relative_to(ROOT).as_posix()}
        journal.data["commands"].append(command)
        journal.save()
        start = perf_counter()
        try:
            with stdout.open("wb") as out, stderr.open("wb") as err:
                with subprocess.Popen(argv, cwd=ROOT, stdout=out, stderr=err) as process:
                    command["pid"] = process.pid
                    command["exit_code"] = process.wait()
                    if command["exit_code"] == 0:
                        command.update(peak_memory(process._handle))
        except (OSError, RuntimeError) as error:
            command["error"] = str(error)
        finally:
            command.update(finished_at=now(), wall_seconds=perf_counter()-start)
            journal.save()
        return command


def verify_inputs(runtime):
    config = runtime.config
    if not (M1_EVIDENCE.is_file() and M1_MANIFEST.is_file() and (ROOT / "src/phasecert").is_dir()):
        raise ValueError("This checkout does not contain the required M1 artifacts")
    m1 = read(M1_MANIFEST)
    if m1["status"] != "complete":
        raise ValueError("M1 manifest is incomplete")
    old = m1["config"]
    for key in ("model", "runtime", "threads", "formats", "units", "packing", "workloads"):
        if config[key] != old[key]:
            raise ValueError(f"M1 and M2 differ for {key}")
    machine = machine_info()
    for key in ("processor", "physical_cores", "logical_cores", "ram_bytes", "platform"):
        if machine[key] != m1["machine"][key]:
            raise ValueError(f"Machine differs from M1 for {key}")
    if config["threads"] != 8 or config["runtime"]["build"] != "b12900":
        raise ValueError("M2 requires eight threads and the pinned b12900 runtime")
    archive = ROOT / m1["setup"]["release"]["archive"]
    if sha256(archive) != config["runtime"]["sha256"]:
        raise ValueError("Runtime ZIP SHA256 differs from M1")
    binaries = {}
    with ZipFile(archive) as zip_file:
        for entry in zip_file.infolist():
            name = Path(entry.filename).name
            if Path(name).suffix.lower() in (".exe", ".dll"):
                installed = runtime.directory / name
                digest = sha256(installed)
                if digest != hashlib.sha256(zip_file.read(entry)).hexdigest():
                    raise ValueError(f"Installed llama.cpp file differs from pinned ZIP: {name}")
                binaries[name] = digest
    if not {"llama-bench.exe", "llama-quantize.exe", "llama-perplexity.exe"} <= binaries.keys():
        raise ValueError("Runtime ZIP is missing a required executable")
    if set(p.name for p in runtime.directory.glob("*.dll")) - binaries.keys():
        raise ValueError("Runtime directory contains DLLs outside the pinned ZIP")
    model = runtime.verify_input(config["model"])
    reference = m1["references"]["train"]
    quality = config["quality"]
    for key in ("context", "train_chunks", "train", "revision", "repo", "subset"):
        if quality[key] != old["quality"][key]:
            raise ValueError(f"TRAIN settings differ from M1 for {key}")
    runtime.verify_input(quality["train"])
    expected = {"model_sha256": config["model"]["sha256"], "runtime_sha256": config["runtime"]["sha256"],
                "raw_sha256": quality["train"]["sha256"], "chunks": quality["train_chunks"],
                "context": quality["context"], "threads": 8, "split": "train",
                "path": "data/ref_train.kld", "vocab": len(GGUFReader(model).fields["tokenizer.ggml.tokens"].data)}
    if any(reference[key] != value for key, value in expected.items()):
        raise ValueError("M1 TRAIN reference provenance is incompatible")
    ref_path = runtime.verify_input(reference)
    _validate_ref(ref_path, reference["context"], reference["vocab"], reference["chunks"])
    if ref_path.stat().st_size != reference["bytes"]:
        raise ValueError("TRAIN reference size differs from M1")
    capabilities = runtime.probe()
    help_logs = next(c for c in reversed(runtime.manifest.data["commands"]) if Path(c["argv"][0]).name == "llama-bench.exe")
    help_text = "\n".join(raw_text(help_logs))
    if not (capabilities["depth_option"] and capabilities["no_warmup"] and "--progress" in help_text
            and "--load-mode" in help_text and "auto|none|mmap" in help_text):
        raise ValueError("Pinned llama-bench does not expose the verified M2 options")
    provenance = {"m1_evidence_sha256": sha256(M1_EVIDENCE), "m1_manifest_sha256": sha256(M1_MANIFEST),
                  "model_sha256": config["model"]["sha256"], "train_sha256": quality["train"]["sha256"],
                  "train_reference_sha256": reference["sha256"], "runtime_archive_sha256": config["runtime"]["sha256"],
                  "runtime_commit": m1["setup"]["release"]["commit"], "runtime_binaries": binaries,
                  "machine": machine, "mmap_option": "--load-mode none",
                  "legacy_mmp_listed": bool(re.search(r"(?<![\w-])-mmp(?![\w-])", help_text))}
    data = runtime.manifest.data
    if "inputs" in data and data["inputs"] != provenance:
        raise ValueError("Verified M2 input provenance changed since the checkpoint")
    data.update(inputs=provenance, references={"train": reference}, protocol=PROTOCOL)
    runtime.manifest.save()
    return m1, model


def check_command(command):
    if "finished_at" not in command:
        raise ValueError("Incomplete command receipt")
    if command.get("error") or command.get("exit_code") != 0:
        raise ValueError(command.get("error", f"Nonzero command exit {command.get('exit_code')}"))
    if not command.get("ac_at_start") or not command.get("ac_at_end") or command.get("ac_losses"):
        raise ValueError("AC power was absent during the command")
    return raw_text(command)


def bench_args(model, prompt, phase):
    prefill = phase == PHASES[0]
    return ["-m", model, "-p", prompt if prefill else 0, "-n", 0 if prefill else 64,
            "--n-depth", 0 if prefill else prompt, "-t", 8, "-ngl", 0,
            "--load-mode", "none", "--no-warmup", "--progress", "-r", 12, "-o", "json"]


def parse_bench(command, prompt, phase, packed, commit):
    stdout, stderr = check_command(command)
    row, = json.loads(stdout)
    prefill = phase == PHASES[0]
    expected = {"build_number": 12900, "n_threads": 8, "n_gpu_layers": 0, "backends": "CPU",
                "n_batch": 2048, "n_ubatch": 512, "type_k": "f16", "type_v": "f16", "repack": True,
                "load_mode": "none", "n_prompt": prompt if prefill else 0,
                "n_gen": 0 if prefill else 64, "n_depth": 0 if prefill else prompt,
                "model_size": packed["tensor_bytes"]}
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("Benchmark JSON settings differ from the requested phase")
    if not (len(row["build_commit"]) >= 7 and commit.startswith(row["build_commit"])):
        raise ValueError("Benchmark JSON build commit differs from the pinned ZIP")
    if Path(row["model_filename"]).resolve() != Path(packed["path"]).resolve():
        raise ValueError("Benchmark JSON identifies an unexpected GGUF")
    sample_ns = row["samples_ns"]
    if len(sample_ns) != 12 or any(type(value) is not int or value <= 0 for value in sample_ns):
        raise ValueError("Benchmark JSON lacks twelve positive raw durations")
    phase_label = "prompt" if prefill else "generation"
    if (re.findall(rf": {phase_label} run (\d+)/12\b", stderr) != list(map(str, range(1, 13)))
            or re.search(r"warmup (?:prompt|generation) run", stderr)):
        raise ValueError("Progress trace does not verify the twelve runs and disabled built-in warmup")
    if not prefill and re.findall(r": depth run (\d+)/12\b", stderr) != list(map(str, range(1, 13))):
        raise ValueError("Progress trace does not verify decode context setup for each repetition")
    div = 1e6 * (1 if prefill else 64)
    stats = summarize(value / div for value in sample_ns[2:])
    commit_bytes = command["peak_commit_bytes"]
    working = command["peak_working_set_bytes"]
    if min(commit_bytes, working) <= 0:
        raise ValueError("Windows reported invalid process peaks")
    ignored = {"model_filename", "model_type", "model_size", "model_n_params", "test_time",
               "avg_ns", "stddev_ns", "avg_ts", "stddev_ts", "samples_ns", "samples_ts"}
    return {"phase": phase, "prompt_tokens": prompt, "settings": {k: v for k, v in row.items() if k not in ignored},
            "raw_ns": sample_ns, "warmup_samples": [value/div for value in sample_ns[:2]],
            "samples": stats["samples_ms"], "mean": stats["mean_ms"], "run_sd": stats["sd_ms"],
            "run_cv": stats["cv"], "mean_se": stats["sd_ms"] / 10**0.5,
            "mean_upper95": stats["upper95_ms"], "file_bytes": packed["total_file_bytes"],
            "peak_working_set_bytes": working, "peak_commit_bytes": commit_bytes,
            "peak_commit_minus_file_bytes": commit_bytes-packed["total_file_bytes"]}


def verified_command(runtime, key, execute, parse, *, timing=False):
    """Recover finished raw attempts first. Retry one rejected attempt per logical slot."""
    journal = runtime.manifest
    cached = journal.saved(key)
    if cached is not None:
        command = journal.data["commands"][cached["command_id"]]
        if command["job_key"] != key or parse(command) != cached["measurement"]:
            raise ValueError("Completed checkpoint differs from its raw command")
        return cached
    attempts = journal.prior(key)
    if not attempts:
        with journal.job(key):
            execute()
        attempts = journal.prior(key)
    while True:
        rejected = []
        for command in attempts:
            try:
                measurement = parse(command)
                events = sleep_events(command["started_at"], command["finished_at"])
                if events:
                    raise ValueError(f"Windows sleep/resume during command: {events}")
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                rejected.append({"command_id": command["command_id"], "reason": str(error)})
                write_json(journal.results / f"{key}-invalid-{command['command_id']}.json", rejected[-1])
            else:
                item = {"command_id": command["command_id"], "timing": timing,
                        "measurement": measurement, "invalid_attempts": rejected, "sleep_events": events}
                journal.checkpoint(key, item)
                return {"key": key, **item}
        journal.guard.check()
        if len(attempts) >= 2:
            raise RuntimeError(f"Two invalid attempts for {key}: {rejected}")
        print(f"Retrying invalid M2 measurement: {rejected[-1]['reason']}", flush=True)
        with journal.job(key):
            execute()
        attempts = journal.prior(key)
