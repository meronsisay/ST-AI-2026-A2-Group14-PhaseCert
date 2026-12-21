"""Phase-specific latency sampling with a one-sided Student t upper bound."""

import json
import math
import statistics
from pathlib import Path

from scipy.stats import t

from .runtime import Runtime


def summarize(samples):
    samples = list(samples)
    if len(samples) < 2 or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("At least two finite positive samples are required")
    mean = statistics.mean(samples)
    sd = statistics.stdev(samples)
    size = len(samples)
    upper = mean + float(t.ppf(0.95, size - 1)) * sd / math.sqrt(size)
    return {"samples_ms": samples, "mean_ms": mean, "sd_ms": sd, "cv": sd / mean, "upper95_ms": upper}


def _phase(runtime, model, prompt, gen, depth, reps, warmup, threads, label, capabilities):
    args = ["-m", model, "-p", prompt, "-n", gen, "-t", threads, "-ngl", 0, "-o", "json"]
    if capabilities["depth_option"]:
        args.extend((capabilities["depth_option"], depth))
    if capabilities["no_warmup"]:
        args.append("--no-warmup")

    def measure(count, run_label):
        output = runtime.run("bench", [*args, "-r", count], label=run_label, peak=True)
        rows = json.loads(output.stdout)
        if len(rows) != 1 or any(rows[0][key] != value for key, value in (("n_prompt", prompt), ("n_gen", gen))):
            raise RuntimeError(f"Unexpected llama-bench output for {run_label}")
        if capabilities["depth_option"] and rows[0]["n_depth"] != depth:
            raise RuntimeError(f"Unexpected llama-bench depth for {run_label}")
        return rows[0], output.peak_bytes

    count = warmup + reps
    row, peak = measure(count, label)
    samples = row.get("samples_ns")
    if samples is None and "samples_ts" in row:
        samples = [1e9 * (prompt or gen) / rate for rate in row["samples_ts"]]
    if samples is None:
        samples, peaks = [], []
        for index in range(count):
            single, memory = measure(1, f"{label}-{index + 1}")
            samples.append(single["avg_ns"] if "avg_ns" in single else 1e9 * (prompt or gen) / single["avg_ts"])
            peaks.append(memory)
        peak = max(peaks)
    if len(samples) != count:
        raise RuntimeError(f"{label}: expected {count} samples, got {len(samples)}")
    divisor = 1e6 * (gen or 1)
    stats = summarize(value / divisor for value in samples[warmup:])
    stats.update(warmup_samples_ms=[value / divisor for value in samples[:warmup]], peak_bytes=peak)
    version = {key: row[key] for key in ("build_commit", "build_number") if key in row}
    return stats, version


def bench(gguf_path, prompts=(128, 1024), n_gen=64, reps=10, warmup=2, threads=8, *, runtime=None):
    prompts = tuple(prompts)
    if not prompts or any(type(prompt) is not int or prompt <= 0 for prompt in prompts) or len(set(prompts)) != len(prompts):
        raise ValueError("prompts must contain unique positive integers")
    for value, minimum in ((n_gen, 1), (reps, 2), (warmup, 0), (threads, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError("Invalid n_gen, reps, warmup or threads")
    runtime = runtime or Runtime()
    caps = runtime.probe()
    model = Path(gguf_path).resolve()
    result = {"path": str(model), "reps": reps, "warmup": warmup, "threads": threads,
              "n_gen": n_gen, "depth_option": caps["depth_option"], "workloads": {}}
    if not caps["depth_option"]:
        result["limitation"] = "llama-bench lacks a depth option. TPOT uses depth zero for every prompt length."
    tpot = None
    for prompt in prompts:
        ttft, version = _phase(runtime, model, prompt, 0, 0, reps, warmup, threads,
                               f"{model.stem}-pp{prompt}", caps)
        depth = prompt if caps["depth_option"] else 0
        if tpot is None or depth:
            tpot, _ = _phase(runtime, model, 0, n_gen, depth, reps, warmup, threads,
                             f"{model.stem}-tg{n_gen}-d{depth}", caps)
        result["workloads"][str(prompt)] = {"depth": depth, "ttft": ttft, "tpot": tpot,
                                             "peak_bytes": max(ttft["peak_bytes"], tpot["peak_bytes"])}
        result["runtime_version"] = version
    result["peak_bytes"] = max(workload["peak_bytes"] for workload in result["workloads"].values())
    runtime.manifest.data.setdefault("benchmarks", []).append(result)
    runtime.manifest.save()
    return result
