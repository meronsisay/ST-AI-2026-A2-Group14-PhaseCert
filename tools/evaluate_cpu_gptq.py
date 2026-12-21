"""Evaluate pinned vendor GPTQ tensors using the verified CPU Torch reference loader."""

import argparse
import json
from contextlib import ExitStack
from math import exp
from pathlib import Path
from statistics import fmean
from time import perf_counter, perf_counter_ns

from cpu_quant_smoke import CHECKPOINTS, torch_reference


def longest_common_prefix(sequences):
    for index, column in enumerate(zip(*sequences)):
        if len(set(column)) != 1:
            return index
    return min(map(len, sequences))


def logprobs(model, torch, tokens, first):
    if not 0 < first < len(tokens) <= 512:
        raise ValueError("Validation scoring requires a nonempty suffix within 512 tokens")
    tensor = torch.tensor([tokens], dtype=torch.long)
    count = len(tokens)-first
    logits = model(input_ids=tensor[:, :-1], use_cache=False, logits_to_keep=count).logits[0].float()
    return (logits.gather(-1, tensor[0, first:, None]).squeeze(-1) - logits.logsumexp(-1)).tolist()


def request_order(plan):
    order = [("dev-short-ledger", True), ("dev-long-inventory", True)]
    order.extend((key, False) for _ in range(plan["repetitions"]) for key in plan["prompt_order"])
    return order


def deployment_metrics(results, plan):
    prompts = plan["prompts"]
    count = plan["generated_tokens"]
    if [(row["prompt"], row["warmup"]) for row in results] != request_order(plan):
        raise ValueError("Vendor requests differ from the frozen sequence or warmups")
    for row in results:
        arrivals = row["arrivals_ns"]
        if (len(row["token_ids"]) != count or len(arrivals) != count or
                any(a >= b for a, b in zip([row["start_ns"], *arrivals], arrivals))):
            raise ValueError("Vendor request has invalid token or timestamp evidence")
    measurements = {}
    for workload in ("short", "long"):
        requests = [row for row in results if not row["warmup"] and prompts[row["prompt"]]["workload"] == workload]
        total_ns = [row["arrivals_ns"][-1]-row["arrivals_ns"][0] for row in requests]
        intervals = count-1
        measurements[workload] = {"ttft_ms": fmean((row["arrivals_ns"][0]-row["start_ns"])/1e6 for row in requests),
                                  "tpot_ms": fmean(n/intervals/1e6 for n in total_ns),
                                  "decode_tokens_per_second": fmean(intervals*1e9/n for n in total_ns)}
    return {"requests": len(results), "workloads": measurements}


def deploy(model, torch, plan):
    results = []
    for key, warmup in request_order(plan):
        ids = plan["prompts"][key]["token_ids"]
        start = perf_counter_ns()
        current = torch.tensor([ids], dtype=torch.long)
        cache = None
        arrivals, tokens = [], []
        for _ in range(plan["generated_tokens"]):
            out = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            current = out.logits[:, -1].argmax(dim=-1).reshape(1, 1)
            tokens.append(current.item())
            arrivals.append(perf_counter_ns())
        row = {"prompt": key, "warmup": warmup, "start_ns": start, "arrivals_ns": arrivals, "token_ids": tokens}
        results.append(row)
        print(json.dumps({"request": row}), flush=True)
    return deployment_metrics(results, plan)


def quality_metrics(rows, task):
    if "spans" in task:
        order = [(span["path"], i) for span in task["spans"] for i in range(4)]
        if ([(row["span"], row["window"]) for row in rows] != order or len(rows) != 16
                or any(row["tokens"] != 255 for row in rows)):
            raise ValueError("Incomplete validation perplexity protocol")
        return {"ppl": exp(sum(row["nll"] for row in rows)/sum(row["tokens"] for row in rows)), "windows": len(rows)}
    if len(rows) != 128 or len(task["items"]) != 128:
        raise ValueError("Incomplete zero-shot validation protocol")
    for row, item in zip(rows, task["items"]):
        scores = row["option_mean_logprobs"]
        choice = max(range(len(scores)), key=scores.__getitem__)
        if (row["source_id"] != item["source_id"] or len(scores) != len(item["choices"])
                or row["predicted"] != choice or row["correct"] != int(choice == item["answer"])):
            raise ValueError("Vendor choice scores do not match their frozen item or prediction")
    return {"correct": sum(row["correct"] for row in rows), "accuracy": fmean(row["correct"] for row in rows),
            "items": len(rows)}


def evaluate(model, torch, tokenizer, task):
    rows = []
    if "spans" in task:
        for span in task["spans"]:
            if tokenizer.encode(Path(span["path"]).read_text(encoding="utf-8"), add_special_tokens=False)[:2048] != span["token_ids"]:
                raise ValueError("Vendor tokenizer differs from the 2,048 scoring token IDs in the native protocol")
            for start in range(0, len(span["token_ids"]), 512):
                values = logprobs(model, torch, span["token_ids"][start:start+512], 257)
                row = {"span": span["path"], "window": start//512, "tokens": len(values), "nll": -sum(values)}
                rows.append(row)
                print(json.dumps({"score": row}), flush=True)
        return quality_metrics(rows, task)
    for item in task["items"]:
        ids = [tokenizer.encode(item["prompt"]+" "+choice, add_special_tokens=False) for choice in item["choices"]]
        first = longest_common_prefix(ids)
        scores = [fmean(logprobs(model, torch, tokens, first)) for tokens in ids]
        winner = max(range(len(scores)), key=scores.__getitem__)
        row = {"source_id": item["source_id"], "option_mean_logprobs": scores, "predicted": winner,
               "correct": int(winner == item["answer"])}
        rows.append(row)
        print(json.dumps({"score": row}), flush=True)
    return quality_metrics(rows, task)


def parse_output(path, stage, plan):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records or not records[0].get("loaded") or records[0]["threads"] != 8:
        raise ValueError("Vendor raw output does not verify the CPU load and thread count")
    result = (deployment_metrics([row["request"] for row in records[1:-1]], plan) if stage == "deployment"
              else quality_metrics([row["score"] for row in records[1:-1]], plan["datasets"][stage]))
    if records[-1]["result"] != result:
        raise ValueError(f"Vendor raw records do not reproduce the saved {stage} result")
    return result


def worker(snapshot, path, stage):
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    if torch.version.cuda is not None or torch.cuda.is_available():
        raise ValueError("Vendor evaluation requires CPU-only Torch")
    start = perf_counter()
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    model = torch_reference(snapshot, config)
    if {tensor.device.type for tensor in (*model.parameters(), *model.buffers())} != {"cpu"}:
        raise ValueError("Vendor checkpoint did not load entirely on CPU")
    print(json.dumps({"loaded": True, "seconds": perf_counter()-start, "torch": torch.__version__,
                      "threads": torch.get_num_threads(), "quantization": config["quantization_config"]}), flush=True)
    plan = json.loads(path.read_text(encoding="utf-8"))
    with torch.inference_mode():
        result = deploy(model, torch, plan) if stage == "deployment" else evaluate(model, torch, tokenizer, plan["datasets"][stage])
    print(json.dumps({"result": result}), flush=True)


def coordinate(verify_only):
    import os
    import subprocess
    from time import sleep

    import psutil
    from filelock import FileLock

    from phasecert import ram_pilot
    from phasecert.config import ROOT
    from phasecert.cpu_study_validation import NAME, SPEC
    from phasecert.m2_protocol import check_command, read
    from phasecert.m2_windows import Awake, peak_memory, sleep_events
    from phasecert.m3_stream import GEN, PROMPTS, REPETITIONS
    from phasecert.manifest import now, sha256, write_json

    source = CHECKPOINTS["gptq"]
    raw = ROOT / "runs/raw/cpu-feasibility/quant-backend"
    snapshot = raw / "recovery" / source["revision"]
    weights = snapshot / "model.safetensors"
    expected = "8917a0c73051fd3d1c41d4e1584a6283d0bf1282bf6bbbff1f1ebf01f4cf216b"
    if not weights.is_file() or weights.stat().st_size != 1149862960 or sha256(weights) != expected:
        raise ValueError("The pinned vendor GPTQ weight file is missing or failed verification")
    files = {name: sha256(snapshot / name) for name in ("config.json", "generation_config.json", "merges.txt",
                                                           "vocab.json", "tokenizer.json", "tokenizer_config.json")}
    validation = read(SPEC)
    saved = read(ROOT / "runs/manifests" / f"{NAME}.json")
    signed = read(ram_pilot.SIGNOFF)
    plan = {"prompts": {name: {"workload": PROMPTS[name][0], "token_ids": ids}
                         for name, ids in signed["frozen_prompt_token_ids"].items()},
            "prompt_order": list(PROMPTS), "generated_tokens": GEN, "repetitions": REPETITIONS, "datasets": {}}
    from phasecert.m2_protocol import fingerprint

    for key, dataset in validation["datasets"].items():
        pieces = dataset.get("spans", [dataset])
        if any(sha256(ROOT / part["path"]) != part["sha256"] for part in pieces):
            raise ValueError(f"Frozen validation input differs for {key}")
        if "spans" not in dataset:
            plan["datasets"][key] = {"items": dataset["items"]}
            continue
        spans = []
        for part in pieces:
            out, _ = check_command(saved["commands"][part["token_command_id"]])
            ids = json.loads(out)[:2048]
            if [fingerprint(ids[i:i+512]) for i in range(0, 2048, 512)] != part["window_sha256"]:
                raise ValueError(f"Frozen token identities differ for {key}")
            spans.append({"path": part["path"], "token_ids": ids})
        plan["datasets"][key] = {"spans": spans}
    output = raw / "validation"
    output.mkdir(exist_ok=True)
    inputs = output / "workloads.json"
    if inputs.exists() and read(inputs) != plan:
        raise ValueError("Vendor workload differs from the frozen checkpoint")
    if not inputs.exists():
        write_json(inputs, plan)
    interpreter = ROOT / ".venv/cpu-gptq/Scripts/python.exe"
    manifest = ROOT / "runs/manifests/cpu-gptq-validation.json"
    identity = {**source, "weights_sha256": expected, "other_hashes": files, "validation_sha256": sha256(SPEC),
                "workloads_sha256": sha256(inputs), "worker_sha256": sha256(Path(__file__)),
                "loader_sha256": sha256(Path(__file__).with_name("cpu_quant_smoke.py")), "cap_bytes": ram_pilot.CAP}
    result = read(manifest) if manifest.exists() else {"identity": identity, "stages": {}, "status": "running"}
    if result["identity"] != identity:
        raise ValueError("Vendor checkpoint, workload or scorer changed since a saved run")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    with FileLock(str(output / "runner.lock"), timeout=0), ExitStack() as stack:
        awake = stack.enter_context(Awake()) if not verify_only else None
        for stage in ("deployment", *plan["datasets"]):
            old = result["stages"].get(stage)
            if old and old["status"] == "complete":
                stdout, stderr = ROOT / old["stdout"], ROOT / old["stderr"]
                if any(sha256(path) != old["sha256"][name] for name, path in (("stdout", stdout), ("stderr", stderr))):
                    raise ValueError(f"Vendor raw logs changed for {stage}")
                if parse_output(stdout, stage, plan) != old["measurement"]:
                    raise ValueError(f"Vendor measured result no longer matches {stage} raw receipt")
                continue
            if verify_only:
                raise ValueError(f"Absent completed vendor stage {stage}")
            awake.check()
            nonce = now().replace(":", "-")
            stdout, stderr = (output / f"{stage}-{nonce}.{suffix}" for suffix in ("stdout", "stderr"))
            argv = [str(interpreter), "-B", str(Path(__file__).resolve()), "--worker", str(snapshot), str(inputs), stage]
            started = now()
            wall = perf_counter()
            available = psutil.virtual_memory().available
            interruption = None
            with stdout.open("wb") as out, stderr.open("wb") as err, subprocess.Popen(
                    argv, stdout=out, stderr=err, cwd=ROOT, env=env) as process:
                try:
                    while process.poll() is None:
                        awake.check()
                        if perf_counter()-wall > 3600:
                            raise TimeoutError(f"Vendor {stage} exceeded the one-hour stage limit")
                        sleep(1)
                    awake.check()
                except (KeyboardInterrupt, TimeoutError, RuntimeError) as error:
                    interruption = error
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                try:
                    memory = peak_memory(process._handle)
                except (OSError, RuntimeError) as error:
                    memory = {}
                    interruption = interruption or error
            end = now()
            events = sleep_events(started, end) if stage == "deployment" else []
            complete = process.returncode == 0 and not events and interruption is None
            evidence = {"status": "complete" if complete else "failed", "command": argv, "start": started, "end": end,
                        "wall_seconds": perf_counter()-wall, "exit_code": process.returncode, "sleep_events": events,
                        "available_ram_at_start_bytes": available,
                        "stdout": stdout.relative_to(ROOT).as_posix(), "stderr": stderr.relative_to(ROOT).as_posix(),
                        "sha256": {"stdout": sha256(stdout), "stderr": sha256(stderr)}, **memory}
            if interruption is not None:
                evidence["interruption"] = str(interruption) or type(interruption).__name__
            if complete:
                evidence["measurement"] = parse_output(stdout, stage, plan)
            if stage == "deployment":
                failure = (process.returncode & 0xFFFFFFFF) in ram_pilot.WINDOWS_OOM_STATUS or ram_pilot.MEMORY_TEXT.search(
                    stderr.read_text(encoding="utf-8", errors="replace"))
                evidence["cap_status"] = (ram_pilot.cap_result(memory["peak_working_set_bytes"])["status"] if complete
                                          else "confirmed OOM" if failure and not events and interruption is None else "deployment failure")
            result["stages"][stage] = evidence
            result.setdefault("attempts", {}).setdefault(stage, []).append(evidence)
            write_json(manifest, result)
            if not complete:
                raise RuntimeError(f"Vendor {stage} failed. See {evidence['stderr']}")
    if verify_only:
        if result["status"] != "complete":
            raise ValueError("Vendor manifest was never finalized")
        return
    result["status"] = "complete"
    result["summary"] = ("The pinned Qwen GPTQ v1 checkpoint used CPU Torch bit unpacking and FP32 aten::linear. "
                         "It used the same development token IDs, greedy token count, threads, scoring subsets and cap. "
                         "Request latency starts before in-process tensor construction and has no HTTP/SSE transport. "
                         "The safetensors loading policy differs from llama-server's explicit no-mmap setting. "
                         "Vendor calibration samples and exact dense revision were not attested.")
    write_json(manifest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, metavar=("SNAPSHOT", "PLAN", "STAGE"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        snapshot, plan, stage = args.worker
        worker(Path(snapshot), Path(plan), stage)
    else:
        coordinate(args.verify_only)
