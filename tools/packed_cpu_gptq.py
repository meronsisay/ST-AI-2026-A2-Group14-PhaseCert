"""Run the pinned symmetric vendor GPTQ v1 matrices with the ATen CPU INT4 operator."""

import json
import struct
from math import prod


class TensorFile:
    """Read the pinned safetensors payload without mapping weight pages to the worker."""

    def __init__(self, stream, torch):
        self.stream = stream
        self.dtypes = {"I32": (torch.int32, 4), "F16": (torch.float16, 2),
                       "BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4)}
        self.torch = torch
        length, = struct.unpack("<Q", stream.read(8))
        if not 0 < length <= 1024 * 1024:
            raise ValueError("Unexpected pinned safetensors header size")
        self.header = json.loads(stream.read(length))
        self.header.pop("__metadata__", None)
        self.data = 8 + length

    def take(self, key):
        dtype, width = self.dtypes[self.header[key]["dtype"]]
        item = self.header[key]
        start, end = item["data_offsets"]
        if start < 0 or end - start != prod(item["shape"]) * width:
            raise ValueError(f"Invalid packed tensor extent: {key}")
        self.stream.seek(self.data + start)
        raw = bytearray(end - start)
        if self.stream.readinto(raw) != len(raw):
            raise ValueError(f"Truncated tensor: {key}")
        return self.torch.frombuffer(raw, dtype=dtype).reshape(item["shape"])


def load_packed(snapshot, config, *, captured=None, backend="aten", profile=False):
    import torch
    from torch import nn
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

    quant = config["quantization_config"]
    required = {"bits": 4, "group_size": 128, "sym": True, "desc_act": False, "quant_method": "gptq"}
    if any(quant.get(key) != value for key, value in required.items()) or quant.get("checkpoint_format", "gptq") != "gptq":
        raise ValueError("Expected the pinned GPTQ v1 quantization configuration")
    dispatch = ("_convert_weight_to_int4pack_for_cpu", "_weight_int4pack_mm_for_cpu")
    if backend == "aten" and not all(torch._C._dispatch_has_kernel_for_dispatch_key(f"aten::{op}", "CPU") for op in dispatch):
        raise ValueError("The CPU Torch build lacks native packed INT4 dispatch")
    convert = torch.ops.aten._convert_weight_to_int4pack_for_cpu.default
    mm = torch.ops.aten._weight_int4pack_mm_for_cpu.default
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    group_size = 128
    if backend == "openvino":
        from openvino_cpu_gptq import layer_factory

        ov_projection = layer_factory(profile)
    else:
        ov_projection = None

    class PackedLinear(nn.Module):
        def __init__(self, qweight, qzeros, scales, groups, bias):
            super().__init__()
            n_in, n_out = groups.numel(), scales.shape[1]
            if (n_in % group_size or n_out % 16 or qweight.dtype != torch.int32 or qzeros.dtype != torch.int32
                    or qweight.shape != (n_in // 8, n_out) or qzeros.shape != (n_in // group_size, n_out // 8)
                    or scales.shape != (n_in // group_size, n_out)
                    or not torch.equal(groups, torch.arange(n_in, dtype=groups.dtype) // group_size)):
                raise ValueError("Unsupported GPTQ tensor shape, layout or permutation")
            if not torch.all(qzeros == 0x77777777) or not torch.isfinite(scales).all() or not torch.all(scales > 0):
                raise ValueError("Expected symmetric GPTQ v1 stored zero point 7 and finite positive scales")
            # Reorder the original nibble codes once. ATen computes (q - 8) * scale + offset.
            codes = ((qweight[:, None, :] >> shifts[None, :, None]) & 15).reshape(n_in, n_out)
            codes = codes.T.contiguous()
            scale = scales.float()
            if ov_projection is not None:
                self.project = ov_projection(codes, scale, n_in, n_out)
            else:
                packed = convert(codes, 2)
                if packed.dtype != torch.uint8 or packed.nbytes * 2 != n_in * n_out:
                    raise ValueError("ATen did not produce a two-codes-per-byte packed matrix")
                self.register_buffer("packed", packed)
                self.register_buffer("scale_offset", torch.stack((scale, torch.zeros_like(scale)), dim=-1))
            self.register_buffer("bias", None if bias is None else bias.float())
            self.in_features, self.out_features = n_in, n_out

        def forward(self, inputs):
            flat = inputs.reshape(-1, self.in_features).to(torch.float32).contiguous()
            result = (self.project(flat) if ov_projection is not None else
                      mm(flat, self.packed, group_size, self.scale_offset))
            if self.bias is not None:
                result = result + self.bias
            return result.reshape(*inputs.shape[:-1], self.out_features).to(inputs.dtype)

    dense_config = Qwen2Config(**{key: value for key, value in config.items() if key != "quantization_config"})
    with torch.device("meta"):
        model = Qwen2ForCausalLM(dense_config)
    with (snapshot / "model.safetensors").open("rb") as stream:
        source = TensorFile(stream, torch)
        names = sorted(name.removesuffix(".qweight") for name in source.header if name.endswith(".qweight"))
        expected = {f"model.layers.{i}.{name}" for i in range(dense_config.num_hidden_layers) for name in
                    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}
        if set(names) != expected or len(names) != 196:
            raise ValueError("The vendor checkpoint does not cover the expected 196 packed projections")
        consumed = set()
        for name in names:
            keys = [f"{name}.{part}" for part in ("qweight", "qzeros", "scales", "g_idx")]
            args = [source.take(key) for key in keys]
            consumed.update(keys)
            bias = f"{name}.bias"
            if bias in source.header:
                args.append(source.take(bias))
                consumed.add(bias)
            else:
                args.append(None)
            parent, attr = name.rsplit(".", 1)
            layer = PackedLinear(*args)
            reference_layer = captured.get(name) if captured is not None else None
            if reference_layer is not None:
                reference_layer(layer, args)
            setattr(model.get_submodule(parent), attr, layer)
            del args
        remaining = {key: source.take(key) for key in source.header.keys() - consumed}
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=dense_config, device="cpu")
    missing, extra = model.load_state_dict(remaining, assign=True, strict=False)
    if extra or any(name != "lm_head.weight" and name.rsplit(".", 1)[0] not in names for name in missing):
        raise ValueError(f"Unexpected remaining model parameters: {missing}, {extra}")
    model.tie_weights()
    if {tensor.device.type for tensor in (*model.parameters(), *model.buffers())} != {"cpu"}:
        raise ValueError("The packed model did not load entirely on CPU")
    return model.eval()
