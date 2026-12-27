"""Validate and measure packed CPU GPTQ separately from the historical FP32 reference."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import evaluate_cpu_gptq as reference
from packed_cpu_gptq import load_packed

STAGES = ("parity", "deployment", "wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
PARITY = {"layer_relative_rms": 2e-5, "layer_max_abs": 0.005, "logit_rms": 0.03,
          "logit_max_abs": 0.25, "logit_cosine": 0.9999, "greedy_steps": 8}


def parity(snapshot, config, plan, torch, backend):
    import gc
    from math import sqrt
    from statistics import fmean

    names = ("model.layers.0.self_attn.q_proj", "model.layers.8.self_attn.k_proj",
             "model.layers.15.mlp.up_proj", "model.layers.27.mlp.down_proj")
    layer_rows = {}

    def compare_layer(name, layer, tensors):
        qweight, _, scales, _, bias = tensors
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        q = ((qweight[:, None, :] >> shifts[None, :, None]) & 15).flatten(0, 1)
        dense = ((q - 8) * scales.float().repeat_interleave(128, dim=0)).T.contiguous()
        gen = torch.Generator().manual_seed(414)
        rows = []
        for batch in (1, 17):
            values = torch.randn(batch, layer.in_features, generator=gen)
            expected = torch.nn.functional.linear(values, dense, None if bias is None else bias.float())
            delta = layer(values) - expected
            rows.append({"rows": batch, "relative_rms": float(delta.norm() / expected.norm()),
                         "max_abs": float(delta.abs().max())})
        layer_rows[name] = rows

    captured = {name: (lambda layer, tensors, name=name: compare_layer(name, layer, tensors)) for name in names}

    def measure(model, ids):
        tensor = torch.tensor([ids])
        past = None
        all_logits, generated = [], []
        for _ in range(PARITY["greedy_steps"]):
            result = model(input_ids=tensor, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = result.past_key_values
            logits = result.logits[0, -1].float().detach().clone()
            all_logits.append(logits)
            tensor = logits.argmax().reshape(1, 1)
            generated.append(tensor.item())
        return all_logits, generated

    prompts = {label: plan["prompts"][label]["token_ids"]
               for label in ("dev-short-ledger", "dev-long-inventory")}
    expected_model = reference.torch_reference(snapshot, config)
    expected = {label: measure(expected_model, ids) for label, ids in prompts.items()}
    del expected_model
    gc.collect()
    model = load_packed(snapshot, config, captured=captured, backend=backend, profile=True)
    measurements = {}
    for label, ids in prompts.items():
        actual, generated = measure(model, ids)
        logits, expected_tokens = expected[label]
        if generated != expected_tokens:
            raise ValueError(f"Greedy generation diverged from the reference for {label}: {generated} != {expected_tokens}")
        differences = [q - p for p, q in zip(logits, actual)]
        measurements[label] = {"prompt_tokens": len(ids), "generation_matches": generated == expected_tokens,
                               "greedy_tokens": generated,
                               "rms": sqrt(fmean(float(d.square().mean()) for d in differences)),
                               "max_abs": max(float(d.abs().max()) for d in differences),
                               "cosine": min(float(torch.nn.functional.cosine_similarity(p, q, dim=0))
                                             for p, q in zip(logits, actual))}
    prompt = torch.tensor([prompts["dev-short-ledger"][:32]])
    projections = [layer.project for layer in model.modules() if hasattr(layer, "project")] if backend == "openvino" else []
    for layer in projections:
        layer.calls = 0
        layer.kernels.clear()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        model(input_ids=prefill.logits[:, -1, :].argmax(-1).reshape(1, 1),
              past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1)
    ops = {event.key: event.count for event in profile.key_averages()
           if event.key in {"aten::_weight_int4pack_mm_for_cpu", "aten::linear"}}
    rows = {"thresholds": PARITY, "layers": layer_rows, "logits": measurements, "operator_counts": ops,
            "fallback": "embedding, attention, normalization and tied LM head use their standard native operations",
            "activation_dtype_at_operator": "torch.float32", "packed_weight_dtype": "U4 in packed bytes",
            "backend": backend}
    if projections:
        rows["compressed_cpu_projections"] = len(projections)
        rows["compressed_cpu_calls"] = sum(layer.calls for layer in projections)
        rows["compressed_cpu_primitives"] = sorted(set.union(*(layer.kernels for layer in projections)))
    verify_parity(rows)
    return rows


def verify_parity(rows):
    from math import isfinite

    optimized = rows.get("backend") == "openvino"
    valid = (rows.get("compressed_cpu_projections") == 196 and rows.get("compressed_cpu_calls") == 392
             and bool(rows.get("compressed_cpu_primitives"))
             if optimized else rows["operator_counts"].get("aten::_weight_int4pack_mm_for_cpu") == 392)
    if (rows["thresholds"] != PARITY or len(rows["layers"]) != 4 or len(rows["logits"]) != 2
            or not valid or rows["operator_counts"].get("aten::linear") != 2):
        raise ValueError("Packed CPU dispatch or parity coverage differs")
    for layer in rows["layers"].values():
        if [row["rows"] for row in layer] != [1, 17] or any(
                not isfinite(row["relative_rms"]) or row["relative_rms"] > PARITY["layer_relative_rms"]
                or not isfinite(row["max_abs"]) or row["max_abs"] > PARITY["layer_max_abs"] for row in layer):
            raise ValueError("Packed layer parity exceeds the frozen tolerance")
    for result in rows["logits"].values():
        if (not result["generation_matches"] or len(result["greedy_tokens"]) != PARITY["greedy_steps"]
                or not all(isfinite(result[key]) for key in ("rms", "max_abs", "cosine"))
                or result["cosine"] < PARITY["logit_cosine"] or result["rms"] > PARITY["logit_rms"]
                or result["max_abs"] > PARITY["logit_max_abs"]):
            raise ValueError("End-to-end packed parity exceeds the frozen tolerance")


def worker(snapshot, inputs, stage, backend):
    import ctypes
    import os
    import sys
    from ctypes import wintypes

    import torch
    from transformers import AutoTokenizer

    from phasecert.m2_windows import peak_memory

    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    plan = json.loads(inputs.read_text(encoding="utf-8"))
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    if torch.__version__ != "2.6.0+cpu" or torch.version.cuda is not None:
        raise ValueError("Packed worker requires pinned Torch CPU")
    start = perf_counter()
    with torch.inference_mode():
        if stage == "parity":
            print(json.dumps({"pid": os.getpid(), "torch": torch.__version__, "threads": 8}), flush=True)
            result = parity(snapshot, config, plan, torch, backend)
        else:
            tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
            model = load_packed(snapshot, config, backend=backend)
            print(json.dumps({"loaded": True, "pid": os.getpid(), "seconds": perf_counter()-start,
                              "torch": torch.__version__, "threads": torch.get_num_threads(),
                              "quantization": config["quantization_config"], "cpu_isa": torch.backends.cpu.get_cpu_capability(),
                              "backend": backend}),
                  flush=True)
            result = reference.deploy(model, torch, plan) if stage == "deployment" else reference.evaluate(
                model, torch, tokenizer, plan["datasets"][stage])
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    print("PHASECERT_WORKER_PEAK " + json.dumps(peak_memory(kernel.GetCurrentProcess())), file=sys.stderr, flush=True)
    print(json.dumps({"result": result}), flush=True)


def checked_result(root, receipt, plan, stage):
    from phasecert.manifest import sha256

    stdout, stderr = (root / receipt[key] for key in ("stdout", "stderr"))
    if sha256(stdout) != receipt["sha256"]["stdout"] or sha256(stderr) != receipt["sha256"]["stderr"]:
        raise ValueError(f"Packed GPTQ raw output changed for {stage}")
    records = [json.loads(line) for line in stdout.read_text(encoding="utf-8").splitlines()]
    if not records or records[0]["pid"] != receipt["pid"] or records[0]["threads"] != 8:
        raise ValueError("Packed GPTQ receipt does not belong to the CPU worker")
    markers = [json.loads(line.removeprefix("PHASECERT_WORKER_PEAK "))
               for line in stderr.read_text(encoding="utf-8", errors="replace").splitlines()
               if line.startswith("PHASECERT_WORKER_PEAK ")]
    if len(markers) != 1 or any(not 0 < markers[0][key] <= receipt[key] for key in
                                ("peak_working_set_bytes", "peak_commit_bytes")):
        raise ValueError("Worker and post-exit lifetime peaks disagree")
    if receipt.get("backend") == "openvino":
        checked_process_receipt(root, receipt)
    if stage == "parity":
        result = records[-1]["result"]
        verify_parity(result)
        return result
    return reference.parse_output(stdout, stage, plan)


def checked_process_receipt(root, receipt):
    from phasecert.manifest import sha256

    path = root / receipt["process_receipt"]
    if sha256(path) != receipt["sha256"]["process"]:
        raise ValueError("Packed GPTQ post-exit process receipt changed")
    post_exit = json.loads(path.read_text(encoding="utf-8"))
    peak_fields = ("peak_working_set_bytes", "peak_commit_bytes")
    fields = ("backend", "stage", "pid", "command", "exit_code", "snapshot_sha256",
              "workloads_sha256", *peak_fields)
    if post_exit != {key: receipt[key] for key in fields}:
        raise ValueError("Packed GPTQ summary differs from its post-exit process receipt")
    if any(type(post_exit[key]) is not int or post_exit[key] <= 0 for key in peak_fields):
        raise ValueError("Packed GPTQ post-exit peaks must be positive integer bytes")
    return post_exit


def coordinate(stages, verify_only, deadline, backend):
    import os
    import subprocess
    import sys
    from datetime import datetime, timezone
    from time import sleep

    import psutil
    from filelock import FileLock

    from phasecert import ram_pilot
    from phasecert.config import ROOT
    from phasecert.m2_protocol import read
    from phasecert.m2_windows import Awake, peak_memory, sleep_events
    from phasecert.manifest import now, sha256, write_json

    old_path = ROOT / "runs/manifests/cpu-gptq-validation.json"
    original = read(old_path)["identity"]
    run_name = "cpu-gptq-packed-ov" if backend == "openvino" else "cpu-gptq-packed"
    raw = ROOT / "runs/raw" / run_name
    original_raw = ROOT / "runs/raw/cpu-feasibility/quant-backend"
    inputs = original_raw / "validation/workloads.json"
    snapshot = original_raw / "recovery" / original["revision"]
    if (sha256(snapshot / "model.safetensors") != original["weights_sha256"]
            or sha256(inputs) != original["workloads_sha256"]
            or any(sha256(snapshot / name) != digest for name, digest in original["other_hashes"].items())
            or sha256(Path(reference.__file__)) != original["worker_sha256"]):
        raise ValueError("Vendor checkpoint, scorer or frozen validation inputs differ")
    plan = read(inputs)
    source = Path(__file__).resolve()
    identity = {"historical_manifest_sha256": sha256(old_path), "cap_bytes": ram_pilot.CAP, "parity": PARITY,
                "packed_loader_sha256": sha256(source.with_name("packed_cpu_gptq.py")),
                "evaluator_sha256": sha256(source), "workloads_sha256": original["workloads_sha256"],
                "preset": "FP32 activations, FP32 scales and zero offsets, native CPU packed INT4"}
    dest = ROOT / "runs/manifests" / f"{run_name}.json"
    if backend == "openvino":
        identity.update(backend=backend, openvino_projection_sha256=sha256(source.with_name("openvino_cpu_gptq.py")),
                        openvino_version="2025.4.1", dynamic_quantization_group_size=0)
    if not verify_only:
        raw.mkdir(exist_ok=True, parents=True)
    site = ROOT / ".venv/cpu-gptq/Lib/site-packages"
    support = ROOT / ".venv/Lib/site-packages"
    search = [ROOT / "src", site, support]
    if backend == "openvino":
        search.insert(0, ROOT / "runs/raw/cpu-gptq-packed/openvino-deps")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8",
               MKL_NUM_THREADS="8", OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0",
               PYTHONNOUSERSITE="1", USE_TF="0", PYTHONPATH=os.pathsep.join(map(str, search)))
    from_checkpoint = ("parity", *[stage for stage in stages if stage != "parity"])
    with FileLock(str(raw / "runner.lock"), timeout=0), ExitStack() as stack:
        result = read(dest) if dest.exists() else {"identity": identity, "status": "pending", "stages": {}, "attempts": {}}
        if backend == "aten" and verify_only and result["identity"] != identity:
            archive = raw / "implementation-at-parity"
            files = {"packed_loader_sha256": "packed_cpu_gptq.py", "evaluator_sha256": "evaluate_cpu_gptq_packed.py"}
            if (all((archive / filename).is_file() and sha256(archive / filename) == result["identity"].get(key)
                    for key, filename in files.items())
                    and all(result["identity"].get(key) == value for key, value in identity.items() if key not in files)):
                identity = result["identity"]
        if result["identity"] != identity:
            code = {"packed_loader_sha256", "evaluator_sha256", "openvino_projection_sha256"}
            if (verify_only or any(row["status"] == "complete" for row in result["stages"].values())
                    or any(result["identity"].get(key) != value for key, value in identity.items() if key not in code)):
                raise ValueError("Current packed GPTQ code or protocol differs from its saved run")
            result.setdefault("prior_identities", []).append(result["identity"])
            result["identity"] = identity
        guard = stack.enter_context(Awake()) if not verify_only else None
        for stage in from_checkpoint:
            old = result["stages"].get(stage)
            if old and old["status"] == "complete":
                if backend == "openvino" and (old.get("backend") != backend
                        or old.get("stage") != stage or old.get("snapshot_sha256") != original["weights_sha256"]
                        or old.get("workloads_sha256") != original["workloads_sha256"]
                        or old.get("exit_code") != 0 or old.get("sleep_events") != []):
                    raise ValueError(f"Packed GPTQ process provenance differs for {stage}")
                if checked_result(ROOT, old, plan, stage) != old["measurement"]:
                    raise ValueError(f"Packed GPTQ aggregate differs from saved {stage} receipt")
                if stage == "deployment":
                    derived = ram_pilot.cap_result(old["peak_working_set_bytes"])
                    if (old["cap_status"] != derived["status"]
                            or old["working_set_headroom_bytes"] != derived["working_set_headroom_bytes"]):
                        raise ValueError("Packed GPTQ acceptance differs from the frozen cap")
                continue
            if verify_only:
                raise ValueError(f"Missing validated packed GPTQ stage {stage}")
            if deadline and datetime.now(timezone.utc) >= deadline:
                raise TimeoutError("The corrective study deadline has been reached")
            guard.check()
            started = now()
            nonce = started.replace(":", "-")
            stdout, stderr = (raw / f"{stage}-{nonce}.{suffix}" for suffix in ("stdout", "stderr"))
            args = [sys._base_executable, "-B", str(source), "--worker", str(snapshot), str(inputs), stage, "--backend", backend]
            allocation = psutil.virtual_memory().available
            timer = perf_counter()
            interrupted = None
            with stdout.open("wb") as out, stderr.open("wb") as err, subprocess.Popen(
                    args, cwd=ROOT, env=env, stdout=out, stderr=err) as worker_process:
                try:
                    while worker_process.poll() is None:
                        guard.check()
                        if deadline and datetime.now(timezone.utc) >= deadline:
                            raise TimeoutError("The corrective study deadline has been reached")
                        sleep(1)
                    guard.check()
                except (KeyboardInterrupt, RuntimeError, TimeoutError) as error:
                    interrupted = str(error) or type(error).__name__
                finally:
                    if worker_process.poll() is None:
                        worker_process.kill()
                        worker_process.wait()
                memory = peak_memory(worker_process._handle) if worker_process.returncode == 0 else {}
            finished = now()
            events = sleep_events(started, finished)
            row = {"status": "failed", "start": started, "end": finished, "stage": stage,
                   "evaluator_sha256": identity["evaluator_sha256"], "packed_loader_sha256": identity["packed_loader_sha256"],
                   "wall_seconds": perf_counter()-timer, "available_ram_at_start_bytes": allocation,
                   "command": args, "pid": worker_process.pid, "exit_code": worker_process.returncode,
                   "sleep_events": events, "interruption": interrupted,
                   "stdout": stdout.relative_to(ROOT).as_posix(), "stderr": stderr.relative_to(ROOT).as_posix(),
                   "sha256": {"stdout": sha256(stdout), "stderr": sha256(stderr)}, **memory}
            if backend == "openvino" and memory:
                process_path = raw / f"{stage}-{nonce}.process.json"
                process_row = {"backend": backend, "stage": stage, "pid": row["pid"], "command": args,
                               "exit_code": row["exit_code"], "snapshot_sha256": original["weights_sha256"],
                               "workloads_sha256": original["workloads_sha256"], **memory}
                write_json(process_path, process_row)
                row.update(process_row, process_receipt=process_path.relative_to(ROOT).as_posix())
                row["sha256"]["process"] = sha256(process_path)
            try:
                if worker_process.returncode or events or interrupted:
                    raise ValueError("Packed worker failed or was interrupted")
                row["measurement"] = checked_result(ROOT, row, plan, stage)
                if stage == "deployment":
                    row.update(ram_pilot.cap_result(row["peak_working_set_bytes"]))
                    row["cap_status"] = row.pop("status")
                row["status"] = "complete"
            except ValueError as error:
                row["reason"] = str(error)
            result["stages"][stage] = row
            result["attempts"].setdefault(stage, []).append(row)
            result["status"] = "complete" if all(result["stages"].get(key, {}).get("status") == "complete"
                                                for key in STAGES) else "partial"
            write_json(dest, result)
            if row["status"] != "complete":
                raise RuntimeError(f"Packed GPTQ {stage} failed: {row['reason']}. See {stderr}")
            print(f"Verified {stage} ({row['wall_seconds']:.2f} s)", flush=True)


if __name__ == "__main__":
    from datetime import datetime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3)
    parser.add_argument("--stage", choices=STAGES, action="append")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    parser.add_argument("--backend", choices=("aten", "openvino"), default="aten")
    args = parser.parse_args()
    if args.worker:
        snapshot, plan, stage = args.worker
        worker(Path(snapshot), Path(plan), stage, args.backend)
    else:
        coordinate(args.stage or STAGES, args.verify_only, args.deadline, args.backend)
