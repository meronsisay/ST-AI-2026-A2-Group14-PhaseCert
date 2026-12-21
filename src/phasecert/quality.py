"""Build FP16 reference log probabilities and evaluate llama.cpp KL statistics."""

import json
import re
import struct
import warnings
from pathlib import Path
from uuid import uuid4

from gguf import GGUFReader

from .config import ROOT
from .manifest import sha256, write_json
from .runtime import Runtime

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_WARNING_BYTES = 6_000_000_000


def _output_pair(text, label, percent=False):
    unit = r"[ \t]*%" if percent else ""
    pattern = rf"{label}[ \t]*:[ \t]*({_NUMBER})[ \t]*(?:±|\+/-)[ \t]*({_NUMBER}){unit}[ \t]*$"
    matches = re.findall(pattern, text, re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one llama-perplexity summary for {label}")
    return {"mean": float(matches[0][0]), "error": float(matches[0][1])}


def _ref_size(context, vocab, chunks):
    stride = 2 * ((vocab + 1) // 2) + 4
    return 20 + chunks * (4 * context + 2 * stride * (context - context // 2 - 1))


def _validate_ref(path, context, vocab, chunks):
    with path.open("rb") as stream:
        header = stream.read(20)
    if len(header) != 20 or struct.unpack("<8sIii", header) != (b"_logits_", context, vocab, chunks):
        raise RuntimeError(f"Unexpected llama-perplexity reference header in {path}")
    if path.stat().st_size != _ref_size(context, vocab, chunks):
        raise RuntimeError(f"Incomplete or oversized llama-perplexity reference: {path}")


def build_reference(split, *, runtime=None):
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    runtime = runtime or Runtime()
    runtime.probe()
    config = runtime.config
    quality = config["quality"]
    source = quality[split]
    model = runtime.verify_input(config["model"])
    raw = runtime.verify_input(source)
    ref = ROOT / f"data/ref_{split}.kld"
    sidecar = ROOT / "runs/raw/reference-cache" / f"ref_{split}.json"
    context, chunks = quality["context"], quality[f"{split}_chunks"]
    vocab = len(GGUFReader(model).fields["tokenizer.ggml.tokens"].data)
    identity = {"model_sha256": config["model"]["sha256"], "runtime_sha256": config["runtime"]["sha256"],
                "raw_sha256": source["sha256"], "chunks": chunks, "context": context,
                "threads": config["threads"], "vocab": vocab}
    if _ref_size(context, vocab, chunks) > _WARNING_BYTES:
        warnings.warn(f"The {split} reference is expected to exceed 6 GB", stacklevel=2)

    cached = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() and ref.exists() else {}
    hit = cached.get("identity") == identity and cached["sha256"] == sha256(ref)
    if not hit:
        temporary = ref.with_name(f"{ref.stem}-{uuid4().hex}.kld")
        try:
            runtime.run("perplexity", ["-m", model, "-f", raw, "-c", context, "--chunks", chunks,
                                       "-t", config["threads"], "-ngl", 0,
                                       "--kl-divergence-base", temporary], label=f"reference-{split}")
            _validate_ref(temporary, context, vocab, chunks)
            digest = sha256(temporary)
            temporary.replace(ref)
            write_json(sidecar, {"identity": identity, "sha256": digest})
        finally:
            temporary.unlink(missing_ok=True)
    else:
        _validate_ref(ref, context, vocab, chunks)
        digest = cached["sha256"]
    result = {"path": ref.relative_to(ROOT).as_posix(), "split": split, "bytes": ref.stat().st_size,
              "sha256": digest, "cache_hit": hit, **identity}
    runtime.manifest.data.setdefault("references", {})[split] = result
    runtime.manifest.save()
    return result


def kl(gguf_path, split, *, runtime=None):
    runtime = runtime or Runtime()
    reference = runtime.manifest.data.get("references", {}).get(split) or build_reference(split, runtime=runtime)
    model = Path(gguf_path).resolve()
    quality = runtime.config["quality"]
    output = runtime.run("perplexity", ["-m", model, "-f", ROOT / quality[split]["path"],
                                       "-c", quality["context"], "--chunks", reference["chunks"],
                                       "-t", runtime.config["threads"], "-ngl", 0,
                                       "--kl-divergence-base", ROOT / reference["path"], "--kl-divergence"],
                         label=f"kl-{split}-{model.stem}")
    text = output.stdout + "\n" + output.stderr
    result = {"path": str(model), "split": split, "reference_sha256": reference["sha256"],
              "mean_kl": _output_pair(text, r"Mean\s+KLD"), "ppl_q": _output_pair(text, r"Mean PPL\(Q\)"),
              "same_top_p_percent": _output_pair(text, r"Same top p", percent=True)}
    runtime.manifest.data.setdefault("kl", []).append(result)
    runtime.manifest.save()
    return result
