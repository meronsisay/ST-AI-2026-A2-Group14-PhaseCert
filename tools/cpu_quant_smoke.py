"""Generate with an explicitly selected CPU-only backend on pinned vendor weights."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

CHECKPOINTS = {
    "gptq": {"repo": "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4", "revision": "4f5a0e31008e2966e8f787964bcc4e1105e03dc3"},
    "awq": {"repo": "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "revision": "3ecffa0ceb27851800f45519bab9c457a04405e1"},
}


def torch_reference(local, config):
    """Load the pinned symmetric GPTQ v1 layout and run CPU dense matmul after unpacking."""
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    quant = config["quantization_config"]
    expected = {"bits": 4, "group_size": 128, "sym": True, "desc_act": False, "quant_method": "gptq"}
    if any(quant.get(key) != value for key, value in expected.items()) or quant.get("checkpoint_format", "gptq") != "gptq":
        raise ValueError("The CPU reference expects the pinned symmetric 4-bit GPTQ v1 layout")

    class GPTQv1CPULinear(nn.Module):
        def __init__(self, qweight, qzeros, scales, groups, bias):
            super().__init__()
            ni, no = groups.numel(), scales.shape[1]
            if (qweight.shape != (ni//8, no) or qzeros.shape != (scales.shape[0], no//8) or
                    not torch.equal(groups, torch.arange(ni, dtype=groups.dtype) // 128)):
                raise ValueError("Unexpected group or packed dimensions")
            shifts = torch.arange(0, 32, 4, dtype=torch.int32)
            zeros = (((qzeros[..., None] >> shifts) & 15) + 1).reshape(scales.shape)
            if not torch.all(zeros == 8):
                raise ValueError("Packed GPTQ v1 zero points disagree with symmetric metadata")
            for name, tensor in (("qweight", qweight), ("zeros", zeros), ("scales", scales.float()),
                                 ("groups", groups.long()), ("shifts", shifts), ("bias", None if bias is None else bias.float())):
                self.register_buffer(name, tensor)

        def forward(self, inputs):
            packed = ((self.qweight[:, None, :] >> self.shifts[None, :, None]) & 15).flatten(0, 1)
            dense = (packed - self.zeros[self.groups]) * self.scales[self.groups]
            return nn.functional.linear(inputs.float(), dense.T.contiguous(), self.bias).to(inputs.dtype)

    dense_config = {key: value for key, value in config.items() if key != "quantization_config"}
    model_config = Qwen2Config(**dense_config)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(model_config)
    weights = load_file(local / "model.safetensors", device="cpu")
    names = sorted(name.removesuffix(".qweight") for name in weights if name.endswith(".qweight"))
    if len(names) != model_config.num_hidden_layers * 7:
        raise ValueError("Expected all seven projections across every layer")
    for name in names:
        args = [weights.pop(f"{name}.{field}") for field in ("qweight", "qzeros", "scales", "g_idx")]
        layer = GPTQv1CPULinear(*args, weights.pop(f"{name}.bias", None))
        parent, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), attr, layer)
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=model_config, device="cpu")
    missing, extra = model.load_state_dict(weights, assign=True, strict=False)
    if extra or any(name != "lm_head.weight" and name.rsplit(".", 1)[0] not in names for name in missing):
        raise ValueError(f"Unexpected remaining model parameters: {missing}, {extra}")
    model.tie_weights()
    return model.eval()


def run(method, cache, reference=False, local_checkpoint=None):
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    import torch
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
    from transformers import AutoTokenizer

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError("Smoke test requires a CPU-only Torch build")
    if reference and method != "gptq":
        raise ValueError("The fallback only supports symmetric GPTQ v1")
    source = CHECKPOINTS[method]
    start = perf_counter()
    local = Path(local_checkpoint) if local_checkpoint else Path(snapshot_download(
        source["repo"], revision=source["revision"], cache_dir=cache,
        allow_patterns=["*.json", "*.safetensors", "vocab.json", "merges.txt", "*.model"]))
    if local.name != source["revision"]:
        raise ValueError("Resolved checkpoint differs from the pinned revision")
    fetch_seconds = perf_counter()-start
    config = json.loads((local / "config.json").read_text(encoding="utf-8"))
    weights = sorted(local.glob("*.safetensors"))
    if not weights:
        raise ValueError("Pinned checkpoint is missing safetensors")
    verified_weights = {}
    for path in weights:
        meta = get_hf_file_metadata(hf_hub_url(source["repo"], path.name, revision=source["revision"]), token=False)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for segment in iter(lambda: stream.read(8*1024**2), b""):
                digest.update(segment)
        if (meta.commit_hash, meta.size, meta.etag) != (source["revision"], path.stat().st_size, digest.hexdigest()):
            raise ValueError(f"Local weights do not match Hugging Face SHA256 and size for {path.name}")
        verified_weights[path.name] = {"bytes": meta.size, "sha256": digest.hexdigest()}
    print(json.dumps({"stage": "checkpoint", **source, "path": str(local), "download_or_cache_seconds": fetch_seconds,
                      "weights": verified_weights,
                      "quantization_config": config["quantization_config"],
                      "calibration_provenance": "vendor preset; exact dense revision and sample IDs unverified"}), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(local, trust_remote_code=False, local_files_only=True)
    start = perf_counter()
    if reference:
        model = live_model = torch_reference(local, config)
        backend_name = "GPTQ v1 reference: Torch CPU bit-unpack, FP32 aten::linear"
    else:
        from gptqmodel import BACKEND, GPTQModel

        backend = BACKEND.TORCH if method == "gptq" else BACKEND.AWQ_TORCH
        model = GPTQModel.load(str(local), device="cpu", backend=backend, trust_remote_code=False)
        live_model = model.model
        backend_name = backend.name
    load_seconds = perf_counter()-start
    tensors = list(live_model.parameters()) + list(live_model.buffers())
    devices = sorted({str(t.device) for t in tensors})
    kernels = sorted({f"{type(m).__module__}.{type(m).__name__}" for m in live_model.modules() if hasattr(m, "qweight")})
    if not tensors or devices != ["cpu"] or not kernels or (not reference and not all("torch" in k.lower() for k in kernels)):
        raise ValueError(f"CPU-only Torch quantized load not verified: {devices}, {kernels}")
    prompt = "The morning route visits the depot, the market, and the train station. Report:"
    sample = tokenizer(prompt, return_tensors="pt")
    count = sample["input_ids"].shape[-1]
    start = perf_counter()
    with torch.inference_mode():
        generated = model.generate(**sample, min_new_tokens=8, max_new_tokens=8, do_sample=False,
                                   pad_token_id=tokenizer.eos_token_id)
    ids = generated[0, count:].tolist()
    if generated.device.type != "cpu" or len(ids) != 8:
        raise ValueError("CPU-only generation with eight new tokens did not complete")
    packages = ("torch", "transformers", "safetensors") if reference else ("torch", "transformers", "gptqmodel", "safetensors")
    return {"status": "completed", **source, "backend": backend_name, "kernel_classes": kernels,
            "tensor_devices": devices, "cpu_threads": torch.get_num_threads(), "argv": sys.argv,
            "platform": platform.platform(), "system_release": platform.processor(), "load_seconds": load_seconds,
            "generate_seconds": perf_counter()-start, "prompt_tokens": count, "prompt_token_ids": sample["input_ids"][0].tolist(),
            "generated_tokens": ids, "versions": {p: importlib.metadata.version(p) for p in packages},
            "protocol": "one offline-generation smoke, eight greedy tokens, no llama-server/TTFT/TPOT or matched RAM classification"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=CHECKPOINTS)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--local-checkpoint")
    args = parser.parse_args()
    print(json.dumps(run(args.method, args.cache, args.reference, args.local_checkpoint), indent=2), flush=True)
