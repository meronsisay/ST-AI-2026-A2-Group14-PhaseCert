"""Build one count-matched control from diagonal activation sensitivity."""

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
from gguf import GGUFReader, dequantize

from .config import ROOT
from .cpu_feasibility import measure
from .m2_protocol import fingerprint, verified_command
from .manifest import sha256
from .pack import pack, tensor_units, verify

CHUNKS = 20
CONTEXT = 512
ROWS = 128


def tensors(path):
    return {t.name: t for t in GGUFReader(path).tensors}


def tokenize(runtime, model, text, label):
    args = ["-m", str(model), "-f", str(text), "--ids", "--no-parse-special", "--offline"]
    key = fingerprint({"tool": "tokenize", "args": args, "text_sha256": sha256(text)})

    def parse(command):
        from .m2_protocol import check_command
        out, _ = check_command(command)
        ids = json.loads(out.strip())
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError("Native tokenize did not return a nonempty token ID list")
        return ids

    return verified_command(runtime, key, lambda: runtime.run("tokenize", args, label=label, check=False), parse)


def activation_error(dense, quantized, mean_square):
    if (dense.ndim != 2 or mean_square.shape != (dense.shape[1],) or
            not np.isfinite(mean_square).all() or (mean_square < 0).any()):
        raise ValueError("Invalid per-input-channel activation weights")
    total = 0.0
    for row in range(0, dense.shape[0], ROWS):
        quant = dequantize(quantized.data[row:row+ROWS], quantized.tensor_type)
        delta = dense[row:row+ROWS].astype(np.float32) - quant
        total += float(np.einsum("ij,j->", delta*delta, mean_square, dtype=np.float64))
    return total


def choose(scores, count):
    order = sorted(scores, key=lambda block: (scores[block]["q4_k"] - scores[block]["q5_k"],
                                               int(block.split(".")[-1])))
    low = set(order[:count])
    return {block: "q4_k" if block in low else "q5_k" for block in order}


def profile(model, uniform, target, config):
    original = tensors(model)
    variants = {fmt: tensors(path) for fmt, path in uniform.items()}
    stats = tensors(target)
    scores = {block: dict.fromkeys(variants, 0.0) for block in config["units"]}
    for name, block in tensor_units(config).items():
        summed = stats[f"{name}.in_sum2"].data.ravel()
        count, = stats[f"{name}.counts"].data.ravel()
        if count != CHUNKS*CONTEXT:
            raise ValueError(f"Incomplete calibration rows for {name}: {count}")
        for fmt, variant in variants.items():
            scores[block][fmt] += activation_error(original[name].data, variant[name], summed / count)
    return scores


def collect_activations(runtime, model, train, target):
    args = ["-m", str(model), "-f", str(train), "-o", str(target), "--output-format", "gguf",
            "-c", str(CONTEXT), "-b", str(CONTEXT), "-ub", str(CONTEXT), "--chunks", str(CHUNKS),
            "--no-ppl", "--output-frequency", "21", "-t", "8", "-tb", "8", "-ngl", "0",
            "--load-mode", "none", "--offline", "-lv", "4"]
    key = fingerprint({"kind": "activation statistics", "args": args, "inputs": runtime.manifest.data["inputs"]})

    def parse(command):
        from .m2_protocol import check_command
        logs = "\n".join(check_command(command))
        written = target.stat().st_mtime
        if (command["argv"][1:] != args or not re.search(r"computing over 20 chunks, n_ctx=512, batch_size=512, n_seq=1", logs)
                or not datetime.fromisoformat(command["started_at"]).timestamp() <= written <= datetime.fromisoformat(command["finished_at"]).timestamp()):
            raise ValueError("Activation collector did not confirm the exact chunk protocol")
        fields = GGUFReader(target).fields
        chunks = int(fields["imatrix.chunk_count"].contents())
        context = int(fields["imatrix.chunk_size"].contents())
        if (chunks, context) != (CHUNKS, CONTEXT):
            raise ValueError(f"Activation file records unexpected chunk metadata: {(chunks, context)}")
        return {"path": target.relative_to(ROOT).as_posix(), "sha256": sha256(target), "chunks": chunks, "context": context}

    def launch():
        runtime.manifest.guard.check()
        target.unlink(missing_ok=True)
        runtime.run("imatrix", args, label="train-activation", check=False)

    return verified_command(runtime, key, launch, parse)


def run(runtime, signed):
    journal, config = runtime.manifest, runtime.config
    data = journal.data
    model = runtime.verify_input(config["model"])
    train = runtime.verify_input(config["quality"]["train"])
    ref = runtime.verify_input(signed["references"]["train"])
    if (signed["references"]["train"]["chunks"], signed["references"]["train"]["context"]) != (CHUNKS, CONTEXT):
        raise ValueError("Signed-off calibration schedule differs")
    token_receipt = tokenize(runtime, model, train, "train-token-identity")
    with ref.open("rb") as stream:
        stream.seek(20)
        reference_ids = np.frombuffer(stream.read(4*CHUNKS*CONTEXT), dtype="<i4")
    if token_receipt["measurement"][:CHUNKS*CONTEXT] != reference_ids.tolist():
        raise ValueError("Activation tokenizer's first 20 chunks differ from the signed-off TRAIN reference IDs")
    data["activation_calibration"] = {"token_command_id": token_receipt["command_id"], "chunk_ids": list(range(CHUNKS)),
                                      "verified_token_ids_sha256": fingerprint(reference_ids.tolist())}
    target = journal.raw / "train-activation.gguf"
    receipt = collect_activations(runtime, model, train, target)
    data["activation_calibration"]["imatrix"] = receipt
    journal.save()

    phase_map = signed["verified_maps"][signed["final_selection"]["map_id"]]
    if Counter(phase_map["unit_map"].values()) != {"q4_k": 6, "q5_k": 22}:
        raise ValueError("Signed-off map no longer has the frozen format counts")
    if "activation_scores" not in data:
        start = perf_counter()
        uniform = {fmt: runtime.verify_input(data["pilot_artifacts"][fmt]) for fmt in ("q4_k", "q5_k")}
        scores = profile(model, uniform, target, config)
        data.update(activation_scores=scores, activation_score_seconds=perf_counter()-start)
        journal.save()

    assigned = choose(data["activation_scores"], 6)
    path = journal.raw / "models" / f"activation-{fingerprint(assigned)[:12]}.gguf"
    if "activation_pack" not in data:
        if disk_usage(journal.raw).free < 2 * phase_map["total_file_bytes"]:
            raise RuntimeError("Insufficient free workspace disk for activation control packing")
        with journal.job(f"pack-activation-{fingerprint(assigned)}"):
            packed = pack(assigned, path, runtime=runtime, cache_enabled=False)
        data["activation_pack"] = {**packed, "unit_map": assigned,
                                   "size_delta_bytes": packed["total_file_bytes"] - phase_map["total_file_bytes"],
                                   "blocks_changed": sum(fmt != phase_map["unit_map"][block] for block, fmt in assigned.items())}
        journal.save()
    packed = data["activation_pack"]
    if packed["unit_map"] != assigned or any(packed[key] != val for key, val in
            verify(runtime.verify_input(packed), model, assigned, config).items()):
        raise ValueError("Activation control readback differs from saved assignment")
    measure(runtime, "activation-control", packed)
