"""Predict the peak working set of a CPU-only llama-server before it runs.

    python tools/peak_predictor.py model.gguf --context 1280 --threads 8 --slots 1

Reads only the header of the GGUF file. Written for llama.cpp b12900 on Windows with an AVX2 processor and these settings:
no memory mapping, F16 cache, micro-batch 512, flash attention on, one KV stream for each slot. See runs/predictor_2026_12/.
"""

import argparse
import json
import mmap
import struct
from pathlib import Path

MB = 1_000_000
COEFFICIENTS = Path(__file__).with_name("peak_predictor.json")
UBATCH = 512
# tiled.cpp, ggml_tiled_supported(): weight formats that use the tiled path unless the tensor was repacked
TILED = {"Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M"}


# ggml type numbers in b12900 (ggml.h), only those the rule or the messages need
TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M"}
PLAIN = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}     # GGUF value types


def header(path):
    """Metadata (arrays are skipped) and the name, shape and format of every tensor."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        at = 0

        def number(code):
            nonlocal at
            value = struct.unpack_from("<" + code, m, at)[0]
            at += struct.calcsize("<" + code)
            return value

        def text():
            nonlocal at
            size = number("Q")
            at += size
            return m[at - size:at].decode("utf-8", "replace")

        def value(kind):
            nonlocal at
            if kind in PLAIN:
                return number(PLAIN[kind])
            if kind == 8:
                return text()
            item, count = number("I"), number("Q")          # an array
            if item in PLAIN:
                at += count * struct.calcsize("<" + PLAIN[item])
            else:
                for _ in range(count):
                    if item == 8:
                        size = number("Q")
                        at += size
                    else:
                        value(item)
            return None

        if m[:4] != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        at = 4
        number("I")
        tensors, fields = number("Q"), number("Q")
        meta = {}
        for _ in range(fields):
            name = text()
            meta[name] = value(number("I"))
        found = []
        for _ in range(tensors):
            name = text()
            shape = [number("Q") for _ in range(number("I"))]
            kind = number("I")
            number("Q")
            found.append((name, shape, TYPES.get(kind, f"type {kind}")))
        return meta, found


def features(paths):
    """What the formula needs from the file: sizes, dimensions and whether any matrix takes the tiled path."""
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    headers = [header(p) for p in paths]
    meta, tensors = headers[0][0], [t for h in headers for t in h[1]]
    arch = meta["general.architecture"]
    get = lambda name: meta.get(f"{arch}.{name}")
    names = {name for name, _, _ in tensors}
    embd, heads = get("embedding_length"), get("attention.head_count")
    head = get("attention.key_length") or embd // heads
    vocab = next(shape[1] for name, shape, _ in tensors if name == "token_embd.weight")
    tiled = []
    for name, shape, kind in tensors:
        multiplied = name != "token_embd.weight" or "output.weight" not in names     # a shared embedding is also multiplied
        if len(shape) != 2 or kind not in TILED or not multiplied:
            continue
        # repack.cpp: Q4_K matrices with a row count divisible by 8 are repacked on AVX2 and never reach the tiled path.
        # The token embedding is loaded as an input tensor and is not repacked.
        if kind == "Q4_K" and shape[1] % 8 == 0 and name != "token_embd.weight":
            continue
        tiled.append(name)
    return {"file_bytes": sum(p.stat().st_size for p in paths), "architecture": arch, "layers": get("block_count"), "embedding": embd,
            "ffn": get("feed_forward_length"), "kv_width": head * (get("attention.head_count_kv") or heads), "vocabulary": vocab,
            "tiled_tensors": len(tiled)}


def parts(f, context, threads, slots):
    """Every term in MB, except the two fitted constants."""
    per_slot = context // slots
    return {"file": f["file_bytes"] / MB,
            "kv": f["layers"] * context * f["kv_width"] * 2 * 2 / MB,                         # keys and values, two bytes each
            "compute": UBATCH * 4 * (3 * f["ffn"] + 5 * f["embedding"]) / MB,                 # without the attention mask
            "mask": UBATCH * per_slot * 2 / MB,                                               # reserved, touched only as context fills
            "output": slots * f["vocabulary"] * 4 / MB,
            "samplers": (slots - 1) * f["vocabulary"] * 12 / MB,                              # sampling.cpp: one table per extra active slot
            "workspace_threads": threads if f["tiled_tensors"] else 0}


def predict(f, context, threads=8, slots=1, constants=None, base=None):
    c = constants or json.loads(COEFFICIENTS.read_text(encoding="utf-8"))
    p = parts(f, context, threads, slots)
    base = c["base_mb"] if base is None else base
    return p["file"] + p["kv"] + p["compute"] + p["output"] + p["samplers"] + base + c["workspace_mb_per_thread"] * p["workspace_threads"]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("gguf", nargs="+", help="the GGUF file, or all parts of a split file")
    a.add_argument("--context", type=int, default=1280, help="total context (-c), shared by all slots")
    a.add_argument("--threads", type=int, default=8)
    a.add_argument("--slots", type=int, default=1)
    o = a.parse_args()
    f = features(o.gguf)
    p, c = parts(f, o.context, o.threads, o.slots), json.loads(COEFFICIENTS.read_text(encoding="utf-8"))
    for name, value in (("File", p["file"]), ("KV cache", p["kv"]), ("Compute buffer", p["compute"]), ("Output buffer", p["output"]), ("Extra samplers", p["samplers"]),
                        ("Base", c["base_mb"]), ("Workspace", c["workspace_mb_per_thread"] * p["workspace_threads"])):
        print(f"{name:<16}{value:>10.2f} MB")
    print(f"{'Predicted peak':<16}{predict(f, o.context, o.threads, o.slots):>10.2f} MB")
    print(f"A context filled past 1,280 tokens per slot can add up to {max(0, p['mask'] - UBATCH * 1280 * 2 / MB):.2f} MB more.")


if __name__ == "__main__":
    main()
