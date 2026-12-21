"""Finish an interrupted frozen GPTQ multiple-choice stage from its scored prefix."""

import argparse
import json
from pathlib import Path

import evaluate_cpu_gptq as evaluator


def worker(snapshot, workloads, stage, recovery_plan):
    recovery = json.loads(recovery_plan.read_text(encoding="utf-8"))
    full_task = json.loads(workloads.read_text(encoding="utf-8"))["datasets"][stage]
    original_metrics = evaluator.quality_metrics
    evaluator.quality_metrics = lambda rows, _: original_metrics(recovery["prefix"] + rows, full_task)
    evaluator.worker(snapshot, recovery_plan, stage)


def resume(stage):
    import os
    import subprocess
    from datetime import datetime
    from math import isfinite
    from time import perf_counter, sleep

    import psutil
    from filelock import FileLock

    from phasecert.config import ROOT
    from phasecert.m2_protocol import read
    from phasecert.m2_summary import atomic_text
    from phasecert.m2_windows import Awake, sleep_events
    from phasecert.manifest import now, sha256, write_json

    manifest = ROOT / "runs/manifests/cpu-gptq-validation.json"
    first = read(manifest)["stages"][stage]
    out = ROOT / first["stdout"]
    with FileLock(str(out.parent / "runner.lock"), timeout=0):
        result = read(manifest)
        first = result["stages"][stage]
        if first["status"] == "complete":
            return
        if first.get("interruption") != f"Vendor {stage} exceeded the one-hour stage limit":
            raise ValueError("Recovery applies to an interrupted stage with the recorded stage timeout")
        command = first["command"]
        for process in psutil.process_iter(("cmdline",)):
            if (process.info["cmdline"] or [])[1:] == command[1:]:
                raise RuntimeError("The original GPTQ worker is still running")
        snapshot, workloads = map(Path, command[-3:-1])
        identity = result["identity"]
        if (sha256(Path(evaluator.__file__)) != identity["worker_sha256"]
                or sha256(Path(evaluator.__file__).with_name("cpu_quant_smoke.py")) != identity["loader_sha256"]
                or sha256(workloads) != identity["workloads_sha256"]
                or sha256(snapshot / "model.safetensors") != identity["weights_sha256"]
                or any(sha256(snapshot / name) != digest for name, digest in identity["other_hashes"].items())):
            raise ValueError("The frozen scorer, workload or vendor checkpoint changed")
        plan = read(workloads)
        task = plan["datasets"][stage]
        if len(task["items"]) != 128:
            raise ValueError("Expected the frozen 128-item task")
        witness_path = out.with_suffix(".process.json")
        witness = read(witness_path) if witness_path.exists() else None
        witnessed = (witness and witness["status"] == "complete"
                     and witness["worker_argv"][1:] == command[1:]
                     and witness["launcher_argv"][1:] == command[1:]
                     and witness["stdout_sha256"] == sha256(out))
        if not witnessed and sha256(out) != first["sha256"]["stdout"]:
            raise ValueError("The interrupted task's raw output differs from its receipt")
        if sha256(ROOT / first["stderr"]) != first["sha256"]["stderr"]:
            raise ValueError("The interrupted task's stderr differs from its receipt")
        lines = [json.loads(line) for line in out.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
        if not lines or not lines[0].get("loaded") or lines[0]["threads"] != 8:
            raise ValueError("The interrupted task lacks verified CPU setup evidence")
        prefix = [row["score"] for row in lines[1:] if "score" in row]
        if not 0 < len(prefix) <= len(task["items"]):
            raise ValueError("There is no valid scored prefix to resume")
        for row, item in zip(prefix, task["items"]):
            scores = row["option_mean_logprobs"]
            if (row["source_id"] != item["source_id"] or len(scores) != len(item["choices"])
                    or any(not isfinite(score) for score in scores)):
                raise ValueError("A saved score differs from the frozen item order or option count")
            predicted = max(range(len(scores)), key=scores.__getitem__)
            if row["predicted"] != predicted or row["correct"] != int(predicted == item["answer"]):
                raise ValueError("A saved score differs from its recorded prediction")
        old_start = datetime.fromisoformat(first["start"])
        old_end = first["end"]
        if witnessed:
            old_end = witness["observed_exit_at"]
        if sleep_events(first["start"], old_end):
            raise ValueError("Windows standby interrupted the scored prefix")
        if len(prefix) == 128 and (not witnessed or witness["worker_exit_code"] != 0):
            raise ValueError("A complete recovered stage needs the worker's successful exit receipt")

        nonce = now().replace(":", "-")
        if len(prefix) < 128:
            params = out.parent / f"{stage}-{nonce}.remaining.json"
            write_json(params, {"prefix": prefix, "datasets": {stage: {"items": task["items"][len(prefix):]}}})
            suffix = out.parent / f"{stage}-{nonce}.suffix.stdout"
            stderr = out.parent / f"{stage}-{nonce}.suffix.stderr"
            argv = [command[0], "-B", str(Path(__file__).resolve()), "--worker", str(snapshot), str(workloads), stage, str(params)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TOKENIZERS_PARALLELISM="false",
                       OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
            started = now()
            timer = perf_counter()
            with Awake() as guard, suffix.open("wb") as stream, stderr.open("wb") as errors, subprocess.Popen(
                    argv, stdout=stream, stderr=errors, env=env, cwd=ROOT) as child:
                try:
                    while child.poll() is None:
                        guard.check()
                        if perf_counter()-timer > 3600:
                            raise TimeoutError("GPTQ recovery exceeded one hour")
                        sleep(1)
                    guard.check()
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait()
            finished = now()
            if child.returncode or sleep_events(started, finished):
                raise RuntimeError(f"GPTQ continuation failed. See {stderr}")
            suffix_lines = [json.loads(line) for line in suffix.read_text(encoding="utf-8").splitlines() if line]
            if not suffix_lines[0].get("loaded") or suffix_lines[0]["threads"] != 8:
                raise ValueError("Continuation did not report the same CPU setup")
            lines = [lines[0], *({"score": row} for row in prefix), *suffix_lines[1:]]
            elapsed = (datetime.fromisoformat(old_end) - old_start).total_seconds() + perf_counter()-timer
            recovery = {"prefix_stdout": out.relative_to(ROOT).as_posix(), "prefix_items": len(prefix),
                        "suffix_stdout": suffix.relative_to(ROOT).as_posix(), "suffix_sha256": sha256(suffix),
                        "continuation_command": argv}
        else:
            stderr = ROOT / first["stderr"]
            finished = old_end
            elapsed = (datetime.fromisoformat(finished) - old_start).total_seconds()
            recovery = {"prefix_stdout": out.relative_to(ROOT).as_posix(), "prefix_items": len(prefix),
                        "worker_exit_receipt": witness_path.relative_to(ROOT).as_posix()}
        merged = out.parent / f"{stage}-{nonce}.recovered.stdout"
        atomic_text(merged, "".join(json.dumps(line) + "\n" for line in lines))
        record = {**first, "status": "complete", "exit_code": 0, "end": finished, "wall_seconds": elapsed,
                  "stdout": merged.relative_to(ROOT).as_posix(), "stderr": stderr.relative_to(ROOT).as_posix(),
                  "sha256": {"stdout": sha256(merged), "stderr": sha256(stderr)},
                  "recovery": {**recovery, "prefix_sha256": sha256(out)},
                  "measurement": evaluator.parse_output(merged, stage, plan)}
        record.pop("interruption", None)
        result["stages"][stage] = record
        result["attempts"][stage].append(record)
        write_json(manifest, result)
        print(f"Recovered {stage} from {len(prefix)} saved scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4)
    parser.add_argument("--stage", choices=("piqa", "hellaswag", "arc_easy"))
    args = parser.parse_args()
    if args.worker:
        snapshot, workloads, stage, recovery = args.worker
        worker(Path(snapshot), Path(workloads), stage, Path(recovery))
    elif args.stage:
        resume(args.stage)
    else:
        parser.error("specify a multiple-choice stage")
