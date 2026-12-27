"""Make the FP16 OpenVINO source model for Part 4 from our own FP16 GGUF file.

    python -B tools/review_openvino_source.py

1. Try to rebuild the published weight file: large matrices from our GGUF, the small constants between them downloaded
   as byte ranges of the published file. The SHA-256 decides whether the two files hold the same weights.
2. They do not. So compare the two sets of weights (part4_weights.csv), and
3. put all our weights, biases and norms into the published graph (models/review_2026_12/ov-gguf).
"""

import collections
import csv
import hashlib
import json
import re
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import numpy as np
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
FOLDER, OUT = ROOT / "models/review_2026_12", ROOT / "runs/review_2026_12"
PUBLISHED, OURS, PART = FOLDER / "ov-fp16", FOLDER / "ov-gguf", FOLDER / "ov-fp16/rebuilt.part"
NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm"}


def constants():
    """GGUF tensor name -> (offset, bytes, constant type), found by following each constant to the operation that uses it."""
    root = ET.parse(PUBLISHED / "openvino_model.xml").getroot()
    layers, uses, found = {x.get("id"): x for x in root.find("layers")}, collections.defaultdict(list), {}
    for edge in root.find("edges"):
        uses[edge.get("from-layer")].append(edge.get("to-layer"))
    for key, layer in layers.items():
        if layer.get("type") != "Const" or int(layer.find("data").get("size")) < 512 or not uses[key]:
            continue
        data = layer.find("data").attrib
        after = [layers[n].get("name") for n in uses[uses[key][0]]]
        kind = "bias" if layer.get("name").endswith(".bias") else "weight"
        for name in after:
            if match := re.match(r"__module\.model\.layers\.(\d+)\.([a-z_.]+?)/", name):
                target = f"blk.{match[1]}.{NAMES[match[2]]}.{kind}"
            elif "model.norm/" in name:
                target = "output_norm.weight"
            elif "lm_head" in name or "embed_tokens" in name:
                target = "token_embd.weight"
            else:
                continue
            found[target] = (int(data["offset"]), int(data["size"]), data["element_type"])
    return found


def fetch(url, offset, count):
    for attempt in range(8):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{offset + count - 1}", "User-Agent": "python"})
            with urllib.request.urlopen(request, timeout=60) as reply:
                if reply.status == 206 and len(data := reply.read()) == count:
                    return data
        except OSError:
            pass
        sleep(2 + attempt)
    raise RuntimeError(f"Could not fetch bytes from {offset}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def main():
    url, _, size, expected = [r for r in csv.reader((FOLDER / "downloads.tsv").open(encoding="utf-8"), delimiter="\t") if r[1] == "ov-fp16/openvino_model.bin"][0]
    size, places = int(size), constants()
    tensors = {t.name: t.data for t in GGUFReader(ROOT / "models/qwen2.5-1.5b-instruct-fp16.gguf").tensors}
    if set(places) != set(tensors) - {"output.weight"} or not np.array_equal(tensors["output.weight"], tensors["token_embd.weight"]):
        raise ValueError(f"The tensors do not match: {set(places) ^ set(tensors)}")
    big, gaps, end = sorted((o, n, k) for k, (o, n, _) in places.items() if n > 100_000), [], 0
    for offset, count, _ in big + [(size, 0, "")]:
        if offset > end:
            gaps.append((end, offset - end))
        end = max(end, offset + count)
    if not PART.is_file() or PART.stat().st_size != size:
        with ThreadPoolExecutor(6) as pool, PART.open("wb") as out:
            small = list(pool.map(lambda g: (g[0], fetch(url, *g)), gaps))
            for offset, data in [(o, tensors[k].tobytes()) for o, _, k in big] + small:
                out.seek(offset)
                out.write(data)
    rebuilt = sha256(PART)
    published = np.memmap(PART, mode="r", dtype=np.uint8)     # real published bytes only outside the large matrices

    def compare(name):
        offset, count, kind = places[name]
        ours = tensors[name].astype(np.float32)
        if count > 100_000:
            rows, width = 8, ours.shape[-1]
            theirs = np.frombuffer(fetch(url, offset, rows * width * 2), np.float16).reshape(rows, width).astype(np.float32)
            ours = ours[:rows]
        else:
            theirs = np.array(published[offset:offset + count]).view({"f16": np.float16, "f32": np.float32}[kind]).astype(np.float32)
        use = np.abs(theirs) > 1e-3
        ratio = np.where(use, ours / np.where(use, theirs, 1), np.nan)
        columns = np.nanmedian(ratio, axis=0) if ratio.ndim == 2 else ratio
        return {"tensor": name, "values_compared": int(ours.size), "identical_percent": float(100 * (ours == theirs).mean()), "ratio_min": float(np.nanmin(columns)), "ratio_median": float(np.nanmedian(columns)),
                "ratio_max": float(np.nanmax(columns)), "smaller_in_ours_percent": float(100 * (np.abs(ours) < np.abs(theirs)).mean())}, columns

    small_names = [k for k, (_, n, _) in places.items() if n <= 100_000]
    sampled = [f"blk.{b}.{k}.weight" for b in (0, 27) for k in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")] + ["token_embd.weight"]
    with ThreadPoolExecutor(4) as pool:
        got = dict(zip(small_names + sampled, pool.map(compare, small_names + sampled)))
    undone = {f"block {b} {norm} x {matrix}": float(np.nanmedian(np.abs(got[f"blk.{b}.{norm}.weight"][1] * got[f"blk.{b}.{matrix}.weight"][1] - 1)))
              for b in (0, 27) for norm, matrix in (("attn_norm", "attn_q"), ("attn_norm", "attn_k"), ("attn_norm", "attn_v"), ("ffn_norm", "ffn_gate"), ("ffn_norm", "ffn_up"))}
    with (OUT / "part4_weights.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(got[sampled[0]][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for row, _ in got.values())

    OURS.mkdir(exist_ok=True)
    for path in PUBLISHED.iterdir():
        if path.is_file() and not path.name.startswith((".git", "README", "openvino_model.bin", "rebuilt")):
            shutil.copy2(path, OURS / path.name)
    shutil.copyfile(PART, OURS / "openvino_model.bin")
    with (OURS / "openvino_model.bin").open("r+b") as out:
        for name, (offset, count, kind) in places.items():
            data = tensors[name].astype({"f16": np.float16, "f32": np.float32}[kind]).tobytes()
            if len(data) != count:
                raise ValueError(f"{name} differs in size")
            out.seek(offset)
            out.write(data)
    report = {"published_sha256": expected, "rebuilt_sha256": rebuilt, "same_weights": rebuilt == expected, "downloaded_pieces": len(gaps), "downloaded_bytes": sum(g[1] for g in gaps),
              "scale_undone_by_norm_median_error": undone, "our_openvino_file_sha256": sha256(OURS / "openvino_model.bin"), "our_weights_written": len(places)}
    (OUT / "part4_source.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
