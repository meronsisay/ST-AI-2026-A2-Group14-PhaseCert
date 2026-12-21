"""Pack the configured FP16 model and check the resulting tensor inventory."""

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from uuid import uuid4

from gguf import GGUFReader

from .config import ROOT
from .manifest import sha256
from .runtime import Runtime


class TensorMismatch(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f"{len(result['mismatches'])} tensor mismatch(es): "
                         + "; ".join(result["mismatches"][:5]))


def tensor_regex(matrix, layers):
    return rf"^blk\.({'|'.join(map(str, layers))})\.{re.escape(matrix)}\.weight$"


def unit_matrices(unit):
    return unit["matrices"] if "matrices" in unit else [unit["matrix"]]


def unit_regex(unit):
    matrices = unit_matrices(unit)
    if len(matrices) == 1:
        return tensor_regex(matrices[0], unit["layers"])
    matrix_pattern = "|".join(map(re.escape, matrices))
    layer_pattern = "|".join(map(str, unit["layers"]))
    return rf"^blk\.({layer_pattern})\.({matrix_pattern})\.weight$"


def tensor_units(config):
    return {f"blk.{layer}.{matrix}.weight": name for name, unit in config["units"].items()
            for layer in unit["layers"] for matrix in unit_matrices(unit)}


def _inventory(path):
    tensors = GGUFReader(path).tensors
    result = {tensor.name: (tensor.tensor_type.name, int(tensor.n_bytes), tuple(map(int, tensor.shape)))
              for tensor in tensors}
    if len(tensors) != len(result):
        raise ValueError(f"Duplicate tensor names in {path}")
    return result


def verify(path, model, unit_map, config):
    original = _inventory(model)
    packed = _inventory(path)
    unit_names = tensor_units(config)
    required = set(unit_names) | {"token_embd.weight"}
    mismatches = [f"{name}: required tensor missing from FP16 input" for name in sorted(required - original.keys())]
    mismatches.extend(f"{name}: missing from packed file" for name in sorted(original.keys() - packed.keys()))
    mismatches.extend(f"{name}: extra tensor in packed file" for name in sorted(packed.keys() - original.keys()))
    unit_bytes = dict.fromkeys(unit_map, 0)
    for name in sorted(original.keys() & packed.keys()):
        tensor_type, size, shape = packed[name]
        original_type, _, original_shape = original[name]
        if shape != original_shape:
            mismatches.append(f"{name}: shape {shape}, expected {original_shape}")
        if name in unit_names:
            unit = unit_names[name]
            expected = {unit_map[unit].upper()}
            unit_bytes[unit] += size
        elif name in ("token_embd.weight", "output.weight"):
            expected = {"Q8_0"}
        elif re.fullmatch(r"(?:blk\.\d+\.(?:attn|ffn)_norm|output_norm)\.weight", name):
            expected = {"F32", "F16"}
        elif name.endswith(".weight"):
            mismatches.append(f"{name}: unrecognized weight tensor")
            continue
        else:
            expected = {original_type}
        if tensor_type not in expected:
            mismatches.append(f"{name}: {tensor_type}, expected {' or '.join(sorted(expected))}")
    result = {"unit_bytes": unit_bytes, "total_file_bytes": path.stat().st_size,
              "tensor_bytes": sum(size for _, size, _ in packed.values()),
              "weight_type_counts": dict(sorted(Counter(t[0] for n, t in packed.items() if n.endswith(".weight")).items())),
              "tensor_type_counts": dict(sorted(Counter(t[0] for t in packed.values()).items())),
              "output_weight_present": "output.weight" in packed, "mismatches": mismatches}
    if mismatches:
        raise TensorMismatch(result)
    return result


def pack(unit_map, out_path, *, runtime=None, cache_enabled=True):
    runtime = runtime or Runtime()
    config = runtime.config
    if set(unit_map) != set(config["units"]) or any(fmt not in config["formats"] for fmt in unit_map.values()):
        raise ValueError("unit_map must assign one allowed format to every configured unit")
    runtime.probe()
    model = runtime.verify_input(config["model"])
    packing = config["packing"]
    identity = {"unit_map": unit_map, "units": config["units"], "packing": packing,
                "model": config["model"]["sha256"], "runtime": config["runtime"]["sha256"],
                "threads": config["threads"]}
    map_hash = hashlib.sha256(json.dumps(unit_map, sort_keys=True).encode()).hexdigest()
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out_path = Path(out_path).resolve()
    cache = ROOT / "models/.phasecert-cache" / f"{cache_key}.gguf" if cache_enabled else out_path
    if out_path == model:
        raise ValueError("out_path must differ from the FP16 source")
    cache.parent.mkdir(parents=True, exist_ok=True)
    hit = cache_enabled and cache.exists()
    if not hit:
        temporary = cache.with_name(f"{uuid4().hex}.gguf")
        args = ["--pure", "--token-embedding-type", packing["token_embedding_type"],
                "--output-tensor-type", packing["output_tensor_type"]]
        for name, fmt in sorted(unit_map.items()):
            if fmt != packing["base_format"]:
                unit = config["units"][name]
                args.extend(("--tensor-type", f"{unit_regex(unit)}={fmt}"))
        try:
            runtime.run("quantize", [*args, model, temporary, packing["base_type"], config["threads"]],
                        label=f"quantize-{map_hash[:12]}")
            result = verify(temporary, model, unit_map, config)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        result = verify(cache, model, unit_map, config)
    if cache != out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = out_path.with_name(f"{uuid4().hex}.gguf")
        try:
            shutil.copyfile(cache, temporary)
            temporary.replace(out_path)
        finally:
            temporary.unlink(missing_ok=True)
    result.update(path=str(out_path), sha256=sha256(out_path), map_sha256=map_hash, cache_hit=hit)
    runtime.manifest.data.setdefault("packs", []).append(result)
    runtime.manifest.save()
    return result
