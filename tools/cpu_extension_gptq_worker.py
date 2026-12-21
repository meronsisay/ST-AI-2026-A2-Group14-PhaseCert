"""Collect supplemental process-memory diagnostics around the pinned GPTQ worker."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import psutil

import evaluate_cpu_gptq as reference
from packed_cpu_gptq import load_packed


def observation(phase, **fields):
    counters = psutil.Process().memory_info()
    print(json.dumps({"phase": phase, "pid": os.getpid(),
                      "working_set_bytes": counters.wset, "peak_working_set_bytes": counters.peak_wset,
                      "peak_commit_bytes": counters.peak_pagefile, **fields}), file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("stage")
    args = parser.parse_args()
    observation("before_torch_import")
    import torch
    from transformers import AutoTokenizer

    observation("after_torch_import")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    if torch.__version__ != "2.6.0+cpu" or torch.version.cuda is not None:
        raise ValueError("Expected pinned CPU Torch")
    config = json.loads((args.snapshot/"config.json").read_text(encoding="utf-8"))
    plan = json.loads(args.input.read_text(encoding="utf-8"))
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, trust_remote_code=False, local_files_only=True)
    observation("before_model_load")
    kernels = {}

    def compiled(name):
        def capture(layer, unused):
            nodes = [n for n in layer.project.model.get_runtime_model().get_ordered_ops()
                     if "layerType" in n.get_rt_info() and n.get_rt_info()["layerType"].value == "FullyConnected"]
            if len(nodes) != 1:
                raise ValueError("Compressed OpenVINO projection is missing")
            metadata = nodes[0].get_rt_info()
            if metadata["runtimePrecision"].value != "u4":
                raise ValueError("Compiled OpenVINO projection lost the U4 runtime precision")
            impl = metadata["primitiveType"].value if "primitiveType" in metadata else None
            kernels[name] = impl
            observation("projection_compiled", layer=name, primitive=impl)
        return capture

    layers = {f"model.layers.{i}.{name}": compiled(f"model.layers.{i}.{name}")
              for i in range(config["num_hidden_layers"])
              for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}
    with torch.inference_mode():
        model = load_packed(args.snapshot, config, captured=layers, backend="openvino")
        if len(kernels) != 196:
            raise ValueError("Expected 196 compiled U4 projections")
        observation("after_load_and_compilation")
        print(json.dumps({"loaded": True, "pid": os.getpid(), "threads": torch.get_num_threads(),
                          "torch": torch.__version__, "backend": "openvino", "seconds": perf_counter()-start,
                          "compiled_u4_projections": len(kernels)}), flush=True)
        if args.stage == "deployment":
            def print_request(message, **options):
                print(message, **options)
                request = json.loads(message)["request"]
                observation("warmup_end" if request["warmup"] else "request_end", prompt=request["prompt"])

            reference.print = print_request
            result = reference.deploy(model, torch, plan)
        else:
            result = reference.evaluate(model, torch, tokenizer, plan["datasets"][args.stage])
    observation("before_exit")
    print(json.dumps({"result": result}), flush=True)


if __name__ == "__main__":
    main()
