"""Project paths and PhaseCert configuration validation."""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "phasecert.json"
FORMATS = ("q4_k", "q5_k", "q6_k", "q8_0")
MATRICES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def groups(block_count, count=4):
    if type(count) is not int or type(block_count) is not int or not 1 <= count <= block_count:
        raise ValueError("depth groups require at least one block each")
    size, extra = divmod(block_count, count)
    start = 0
    result = []
    for index in range(count):
        end = start + size + (index < extra)
        result.append(list(range(start, end)))
        start = end
    return result


def units(block_count):
    return {f"{matrix}@g{i}": {"matrix": matrix, "layers": layers}
            for i, layers in enumerate(groups(block_count)) for matrix in MATRICES}


def block_units(block_count):
    return {f"blk.{index}": {"matrices": list(MATRICES), "layers": [index]} for index in range(block_count)}


def validate(config):
    def object_at(obj, fields, label):
        if not isinstance(obj, dict) or set(obj) != set(fields.split()):
            raise ValueError(f"{label} requires fields {fields}")

    def positive(value, label, minimum=1):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{label} must be an integer >= {minimum}")

    def number(value, label):
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a finite positive number")

    def string(value, label):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a nonempty string")

    def digest(value, label):
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"{label} must be a lowercase SHA256 digest")

    mode = config.get("allocation_mode", "depth_groups") if isinstance(config, dict) else None
    if mode not in ("depth_groups", "blocks"):
        raise ValueError("Unknown allocation mode")
    fields = " allocation_mode" if "allocation_mode" in config else ""
    object_at(config, "model runtime threads formats packing matrix_types depth_groups "
              "units workloads quality limits" + fields, "config")
    positive(config["threads"], "threads")
    if config["formats"] != list(FORMATS) or config["matrix_types"] != list(MATRICES):
        raise ValueError("formats or matrix_types differ from the PhaseCert design")
    if type(config["depth_groups"]) is not int or config["depth_groups"] != 4:
        raise ValueError("depth_groups must be 4")
    expected_packing = {"base_type": "Q4_K_M", "base_format": "q4_k", "pure": True,
                        "token_embedding_type": "q8_0", "output_tensor_type": "q8_0"}
    if config["packing"] != expected_packing or config["packing"]["pure"] is not True:
        raise ValueError("packing must use pure Q4_K_M and Q8_0 embedding/output")

    model = config["model"]
    object_at(model, "path sha256 repo revision metadata", "model")
    for key in ("path", "repo", "revision"):
        string(model[key], f"model.{key}")
    digest(model["sha256"], "model.sha256")
    metadata = model["metadata"]
    object_at(metadata, "architecture block_count context_length embedding_length "
              "feed_forward_length attention_head_count attention_head_count_kv", "model.metadata")
    string(metadata["architecture"], "model.metadata.architecture")
    for key in metadata.keys() - {"architecture"}:
        positive(metadata[key], f"model.metadata.{key}")
    layout = block_units if mode == "blocks" else units
    if config["units"] != layout(metadata["block_count"]):
        raise ValueError(f"units must match the configured {mode} allocation layout")

    runtime = config["runtime"]
    object_at(runtime, "path build asset_url sha256", "runtime")
    for key in ("path", "build", "asset_url"):
        string(runtime[key], f"runtime.{key}")
    digest(runtime["sha256"], "runtime.sha256")

    workload = config["workloads"]
    object_at(workload, "prompts n_gen reps warmup", "workloads")
    prompts = workload["prompts"]
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("workloads.prompts must be a nonempty list")
    for prompt in prompts:
        positive(prompt, "prompt length")
    if len(prompts) != len(set(prompts)):
        raise ValueError("prompt lengths must be unique")
    positive(workload["n_gen"], "n_gen")
    positive(workload["reps"], "reps", 2)
    positive(workload["warmup"], "warmup")

    quality = config["quality"]
    object_at(quality, "context train_chunks test_chunks repo revision subset train test", "quality")
    for key in ("context", "train_chunks", "test_chunks"):
        positive(quality[key], f"quality.{key}")
    for key in ("repo", "revision", "subset"):
        string(quality[key], f"quality.{key}")
    for split in ("train", "test"):
        source = quality[split]
        object_at(source, "path sha256 parquet", f"quality.{split}")
        string(source["path"], f"quality.{split}.path")
        string(source["parquet"], f"quality.{split}.parquet")
        digest(source["sha256"], f"quality.{split}.sha256")

    limits = config["limits"]
    object_at(limits, "memory_bytes ttft_ms tpot_ms", "limits")
    if limits["memory_bytes"] is not None:
        positive(limits["memory_bytes"], "limits.memory_bytes")
    for metric in ("ttft_ms", "tpot_ms"):
        values = limits[metric]
        if isinstance(values, dict):
            if set(values) != {str(prompt) for prompt in prompts}:
                raise ValueError(f"limits.{metric} must cover every prompt length")
            for prompt, value in values.items():
                number(value, f"limits.{metric}.{prompt}")
        elif values is not None:
            number(values, f"limits.{metric}")
    return config


def load_config(path=CONFIG):
    return validate(json.loads(Path(path).read_text(encoding="utf-8-sig")))
