"""Run the M1 checks in order and write the manifest, evidence and draft protocol."""

import argparse
import json
import os
import random
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter

import psutil

from .bench import bench
from .config import ROOT, load_config
from .manifest import Manifest, now
from .pack import TensorMismatch, pack
from .quality import build_reference, kl
from .runtime import Runtime

_NAME = "m1-foundation"
_GATES = {"runtime_flags": "Required llama.cpp flags", "tensor_types": "Zero tensor mismatches",
          "q4_latency_cv": "Uniform Q4_K latency CV < 5% for every phase and prompt",
          "train_kl_order": "Strictly decreasing TRAIN mean KL"}


class GateFailure(RuntimeError):
    pass


@contextmanager
def _timed(manifest, label):
    start = perf_counter()
    print(f"[{now()}] {label}", flush=True)
    step = {"started_at": now(), "status": "running"}
    manifest.data["steps"][label] = step
    manifest.save()
    try:
        yield
        step["status"] = "complete"
    except Exception as error:
        step.update(status="failed", error=str(error))
        raise
    finally:
        step.update(finished_at=now(), wall_seconds=perf_counter() - start)
        manifest.save()


def _gate(manifest, key, passed, detail):
    manifest.data["gates"][key] = {"status": "pass" if passed else "fail", "detail": detail}
    manifest.save()
    if not passed:
        raise GateFailure(f"{_GATES[key]}: {detail}")


def _evidence(data):
    lines = ["# M1 foundation evidence", "", f"Run status **{data['status']}**.", ""]
    if data.get("error"):
        lines.extend((f"Stop reason · {data['error']}", ""))
    lines.extend(("## Gates", "", "| Gate | Outcome | Evidence |", "| --- | --- | --- |"))
    for key, label in _GATES.items():
        gate = data["gates"].get(key, {"status": "not run", "detail": "—"})
        lines.append(f"| {label} | {gate['status']} | {gate['detail']} |")
    lines.extend(("", "## Packing", "", "| Map | File bytes | Tensor payload bytes | Type counts (all tensors) | Mismatches |",
                  "| --- | ---: | ---: | --- | ---: |"))
    for label, result in data["foundation"]["packing"].items():
        counts = ", ".join(f"{fmt} {count}" for fmt, count in result["tensor_type_counts"].items())
        lines.append(f"| {label} | {result['total_file_bytes']:,} | {result['tensor_bytes']:,} | {counts} | {len(result['mismatches'])} |")
    lines.extend(("", "## Latency and peak working set", "",
                  "| Map | Attempt | Prompt | Decode depth | Metric | Mean (ms) | SD (ms) | CV (%) | Upper 95% (ms) | Phase peak (MiB) | Workload peak (MiB) |",
                  "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"))
    for run in data["foundation"]["benchmarks"]:
        for prompt, workload in run["workloads"].items():
            for phase in ("ttft", "tpot"):
                stats = workload[phase]
                depth = workload["depth"] if phase == "tpot" else 0
                lines.append(f"| {run['label']} | {run['attempt']} | {prompt} | {depth} | {phase.upper()} | "
                             f"{stats['mean_ms']:.3f} | {stats['sd_ms']:.3f} | {100 * stats['cv']:.2f} | "
                             f"{stats['upper95_ms']:.3f} | {stats['peak_bytes'] / 2**20:.2f} | {workload['peak_bytes'] / 2**20:.2f} |")
    if any(run.get("limitation") for run in data["foundation"]["benchmarks"]):
        lines.extend(("", "This build measured generation at depth zero for every workload."))
    if data["foundation"]["benchmarks"]:
        lines.extend(("", "CV and upper bounds use the retained latency samples. The workload peak is the larger "
                      "of the two phase process peaks. Windows reported that peak through the process handle after exit."))
    lines.extend(("", "## Reference files", "", "| Split | Context | Chunks | Bytes | SHA256 |",
                  "| --- | ---: | ---: | ---: | --- |"))
    for split, ref in data.get("references", {}).items():
        lines.append(f"| {split} | {ref['context']} | {ref['chunks']} | {ref['bytes']:,} | `{ref['sha256']}` |")
    lines.extend(("", "## TRAIN KL", "", "| Map | Mean KL ± error | PPL(Q) ± error | Same top p ± error (%) |",
                  "| --- | ---: | ---: | ---: |"))
    for label, result in data["foundation"]["quality"].items():
        pairs = [f"{result[key]['mean']:.6f} ± {result[key]['error']:.6f}"
                 for key in ("mean_kl", "ppl_q", "same_top_p_percent")]
        lines.append(f"| {label} | {' | '.join(pairs)} |")
    lines.extend(("", "## Wall-clock times", "", "| Step | Status | Seconds |", "| --- | --- | ---: |"))
    setup = data.get("setup", {})
    for label, seconds in setup.get("steps", {}).items():
        lines.append(f"| {label} | setup | {seconds:.2f} |")
    for label, record in data.get("preparation_times", {}).items():
        lines.append(f"| {label} | {record['status']} | {record['wall_seconds']:.2f} |")
    recovery = setup.get("model_transport_recovery", {})
    if recovery:
        lines.append(f"| Model HTTP range recovery | {recovery['status']} | {recovery['wall_seconds']:.2f} |")
    for label, step in data["steps"].items():
        lines.append(f"| {label} | {step['status']} | {step['wall_seconds']:.2f} |")
    lines.append(f"| M1 foundation total | {data['status']} | {data['wall_seconds']:.2f} |")
    lines.extend(("", "## Provenance", "", "| Input | Identifier | SHA256 |", "| --- | --- | --- |"))
    config = data["config"]
    for label, artifact, version in (("Runtime", config["runtime"], "build"),
                                     ("FP16 model", config["model"], "revision"),
                                     ("WikiText TRAIN", config["quality"]["train"], "path"),
                                     ("WikiText TEST", config["quality"]["test"], "path")):
        lines.append(f"| {label} | `{artifact[version]}` | `{artifact['sha256']}` |")
    source_commit = setup.get("release", {}).get("commit")
    if source_commit:
        lines.extend(("", "The packer anchors the whole tensor name and verifies the GGUF readback. "
                      f"[Source for the build's first matching regex search](https://github.com/ggml-org/llama.cpp/blob/{source_commit}/src/llama-quant.cpp#L208-L216)."))
    lines.extend(("", f"[Run manifest](../manifests/{_NAME}.json) records command lines, per-repetition samples, "
                  "per-unit bytes, machine and package versions. Raw output paths are relative to the project root.", ""))
    return "\n".join(lines)


def _paper(data):
    config = data["config"]
    machine = data["machine"]
    workload = config["workloads"]
    quality = config["quality"]
    metadata = config["model"]["metadata"]
    layers = [len(config["units"][f"attn_q@g{i}"]["layers"]) for i in range(config["depth_groups"])]
    prompts = ", ".join(map(str, workload["prompts"]))
    ac = "Windows reported AC power before the run." if machine["ac_power"] else "AC power was not established in the run record."
    relevant = data["foundation"]["benchmarks"]
    if relevant:
        depth = ("Generation was timed at each workload's prompt depth, with context setup outside the timed interval."
                 if relevant[0]["depth_option"] else "Generation was timed from context depth zero for every workload.")
        measured = f"M1 recorded {len(relevant)} benchmark attempt(s). {depth}"
    else:
        measured = "M1 recorded zero completed benchmark attempts."
    if data.get("references"):
        refs = ", ".join(f"{split.upper()} ({ref['chunks']} chunks)" for split, ref in data["references"].items())
        reference = f"M1 produced validated FP16 reference files for {refs}."
    else:
        reference = "M1 recorded zero completed FP16 reference files."
    return f"""# PhaseCert

## Abstract

## 1. Introduction

## 2. Related Work

## 3. Proposed Method

## 4. Experimental Evaluation

### 4.1.x Hardware, Software and Measurement Protocol (draft)

M1 used a Windows laptop with an {machine['processor']}, {machine['physical_cores']} physical cores,
{machine['logical_cores']} logical processors and llama.cpp {config['runtime']['build']} (Windows CPU x64).
{ac} The pack and measurement commands used {config['threads']} threads. The FP16 input was
`{Path(config['model']['path']).name}` at revision `{config['model']['revision']}`, with SHA256
`{config['model']['sha256']}`. The GGUF metadata reported {metadata['block_count']} blocks,
embedding width {metadata['embedding_length']}, feed-forward width {metadata['feed_forward_length']},
and {metadata['attention_head_count']} query heads with {metadata['attention_head_count_kv']} key/value heads.
Packing used pure Q4_K_M with Q8_0 for the token embedding and any separate output tensor.
Each of the seven matrix types was split into four contiguous depth groups of sizes {', '.join(map(str, layers))}.
The {len(config['units'])} units could use Q4_K, Q5_K, Q6_K or Q8_0.

The benchmark protocol uses prompt lengths {prompts} and {workload['n_gen']} generated tokens.
For each phase and workload, it discards {workload['warmup']} warmup repetitions and retains
{workload['reps']} measured repetitions. The TTFT proxy is `1000 × prompt tokens / prefill tokens per second`
and TPOT is `1000 / generation tokens per second`, both in milliseconds. The one-sided 95% upper bound
is `mean + t(0.95, r - 1) × sample SD / sqrt(r)` for `r` retained samples. The per-workload memory
metric is the larger of the two phase processes' Windows peak working sets, queried from the process
handles after exit. {measured}

The dataset was Salesforce WikiText-2 raw v1 at `{quality['revision']}`. Text rows were concatenated
in Parquet order. Calibration uses the first {quality['train_chunks']} TRAIN chunks of {quality['context']} tokens.
The held-out protocol uses the first {quality['test_chunks']} TEST chunks of the same length.
{reference} See the [M1 evidence](../runs/evidence/{_NAME}.md) for the recorded gate results.

## 5. Conclusion

## 6. Open Science
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--pack-only", action="store_true", help="checkpoint after the untimed tensor checks")
    stages.add_argument("--resume-after-packing", "--resume", dest="resume", action="store_true",
                        help="continue an interrupted run from its verified packing checkpoint")
    args = parser.parse_args()
    config = load_config()
    previous = None
    previous_seconds = 0.0
    if args.resume:
        path = ROOT / "runs/manifests" / f"{_NAME}.json"
        previous = json.loads(path.read_text(encoding="utf-8"))
        if (previous["config"] != config or previous["status"] not in (
                "packing complete; benchmarks pending", "running", "failed")
                or previous["gates"].get("tensor_types", {}).get("status") != "pass"):
            parser.error("the manifest must contain a completed packing checkpoint for this config")
        if previous["status"] == "running" and previous.get("runner_pid") and psutil.pid_exists(previous["runner_pid"]):
            parser.error("the existing M1 process is still running")
        raw = Path(previous["foundation"]["packing"]["q4_k"]["path"]).parent
        # The KL parser saves its result before the enclosing timing step is saved.
        for result in previous.get("kl", []):
            label = Path(result["path"]).stem
            step = previous["steps"].get(f"TRAIN KL {label}")
            if result["split"] == "train" and step and step["status"] == "running":
                command = next(entry for entry in reversed(previous["commands"])
                               if entry.get("exit_code") == 0 and entry["stdout"].endswith(f"kl-train-{label}.stdout.txt"))
                seconds = (datetime.fromisoformat(command["finished_at"]) - datetime.fromisoformat(step["started_at"])).total_seconds()
                step.update(status="complete", finished_at=command["finished_at"], wall_seconds=seconds,
                            recovered_from="successful command and saved KL parser result")
                previous["foundation"]["quality"][label] = result
        previous_seconds = max(previous.get("wall_seconds", 0.0),
                               sum(step.get("wall_seconds", 0.0) for step in previous["steps"].values()))
    else:
        raw = ROOT / "runs/raw" / _NAME / now().replace(":", "-")
    manifest = Manifest(_NAME, config, raw_root=raw, previous=previous)
    data = manifest.data
    data.update(status="running", runner_pid=os.getpid())
    if previous is None:
        data.update(gates={}, foundation={"packing": {}, "benchmarks": [], "quality": {}})
    else:
        data.pop("finished_at", None)
        data.pop("error", None)
    setup_file = ROOT / "runs/manifests/m1-setup.json"
    if setup_file.exists():
        setup = json.loads(setup_file.read_text(encoding="utf-8"))
        if setup["config"] == config:
            data["setup"] = setup
    preparation = ROOT / "runs/raw/m1-setup/preparation-times.json"
    if preparation.exists():
        data["preparation_times"] = json.loads(preparation.read_text(encoding="utf-8"))
    start = perf_counter()
    runtime = Runtime(config, manifest)
    formats = config["formats"]
    units = list(config["units"])
    maps = {fmt: dict.fromkeys(units, fmt) for fmt in formats}
    for seed in (0, 1):
        rng = random.Random(seed)
        maps[f"mixed-seed-{seed}"] = {unit: rng.choice(formats) for unit in units}
    data["unit_maps"] = maps

    def run_bench(label, attempt=1):
        result = bench(raw / f"{label}.gguf", **config["workloads"], threads=config["threads"], runtime=runtime)
        data["foundation"]["benchmarks"].append({"label": label, "attempt": attempt, **result})
        return result

    try:
        label = (f"Recheck runtime, input and pack hashes (continuation {len(data['continuations'])})"
                 if previous is not None else "Runtime help and input hashes")
        with _timed(manifest, label):
            try:
                caps = runtime.probe()
            except RuntimeError as error:
                _gate(manifest, "runtime_flags", False, str(error))
            _gate(manifest, "runtime_flags", True, "3/3 required flags. Depth option " + str(caps["depth_option"]))
            data["start_cpu_busy_percent"] = psutil.cpu_percent(interval=1)
            active_machine = data["machine"] if previous is None else data["continuations"][-1]["machine"]
            if active_machine["ac_power"] is False:
                raise RuntimeError("AC power is required for foundation measurements")
            for artifact in (config["model"], config["quality"]["train"], config["quality"]["test"]):
                runtime.verify_input(artifact)
            if previous is not None:
                for result in data["foundation"]["packing"].values():
                    runtime.verify_input(result)
        if previous is None:
            for label, unit_map in maps.items():
                with _timed(manifest, f"Pack {label}"):
                    try:
                        result = pack(unit_map, raw / f"{label}.gguf", runtime=runtime)
                    except TensorMismatch as error:
                        data["foundation"]["packing"][label] = error.result
                        _gate(manifest, "tensor_types", False, f"{label} has {len(error.result['mismatches'])} mismatches")
                    data["foundation"]["packing"][label] = result
            _gate(manifest, "tensor_types", True, "0 mismatches in 6 packs")
        if args.pack_only:
            data["status"] = "packing complete; benchmarks pending"
            return 0

        def max_cv(run):
            return max(row[phase]["cv"] for row in run["workloads"].values() for phase in ("ttft", "tpot"))

        cvs = [max_cv(run) for run in data["foundation"]["benchmarks"] if run["label"] == "q4_k"]
        while len(cvs) < 2 and (not cvs or cvs[-1] >= 0.05):
            attempt = len(cvs) + 1
            with _timed(manifest, f"Benchmark q4_k attempt {attempt}"):
                cvs.append(max_cv(run_bench("q4_k", attempt)))
        _gate(manifest, "q4_latency_cv", cvs[-1] < 0.05,
              ", ".join(f"attempt {index} max CV {100 * value:.3f}%" for index, value in enumerate(cvs, 1)))

        for split in ("train", "test"):
            reference = data.get("references", {}).get(split)
            if reference:
                runtime.verify_input(reference)
            else:
                with _timed(manifest, f"Build {split} reference"):
                    build_reference(split, runtime=runtime)
        for label in formats:
            if label not in data["foundation"]["quality"]:
                with _timed(manifest, f"TRAIN KL {label}"):
                    data["foundation"]["quality"][label] = kl(raw / f"{label}.gguf", "train", runtime=runtime)
        means = [data["foundation"]["quality"][label]["mean_kl"]["mean"] for label in formats]
        _gate(manifest, "train_kl_order", all(a > b for a, b in zip(means, means[1:])),
              ", ".join(f"{label} {value:.6f}" for label, value in zip(formats, means)))

        completed_benchmarks = {run["label"] for run in data["foundation"]["benchmarks"]}
        for label in ("mixed-seed-0", "mixed-seed-1", "q8_0"):
            if label not in completed_benchmarks:
                with _timed(manifest, f"Benchmark {label}"):
                    run_bench(label)
        data["status"] = "complete"
    except GateFailure as error:
        data.update(status="stopped at gate", error=str(error))
    except Exception as error:
        data.update(status="failed", error=str(error))
        raise
    finally:
        data.update(finished_at=now(), wall_seconds=previous_seconds + perf_counter() - start)
        manifest.save()
        evidence = ROOT / "runs/evidence" / f"{_NAME}.md"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(_evidence(data), encoding="utf-8")
        paper = ROOT / "paper/draft.md"
        paper.parent.mkdir(parents=True, exist_ok=True)
        paper.write_text(_paper(data), encoding="utf-8")
    if data["status"] != "complete":
        print(data["error"], flush=True)
        return 2
    print(f"M1 complete. Evidence at {evidence}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
