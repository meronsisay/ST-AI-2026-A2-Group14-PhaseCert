"""One OpenVINO job in a fresh process. Run by tools/review_openvino.py with the Python of the separate environment.

    memory    load a model with the normal GenAI text pipeline, send the usual requests, save peak memory and speed
    score     mean NLL of every 512-token window, second half scored, as llama-perplexity does
    compress  NNCF weight compression of the FP16 model
"""

import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

import psutil


def memory(job):
    import numpy as np
    import openvino as ov
    import openvino_genai as genai

    me = psutil.Process()
    before, clock = me.memory_info(), perf_counter()
    pipe = genai.LLMPipeline(job["model"], "CPU", **job["options"])
    loaded, load_seconds = me.memory_info(), perf_counter() - clock
    config = genai.GenerationConfig()
    config.max_new_tokens, config.ignore_eos, config.do_sample = 64, True, False
    rows = []
    for name, warmup in job["order"]:
        ids = np.array([job["prompts"][name]], dtype=np.int64)
        got = pipe.generate(genai.TokenizedInputs(ov.Tensor(ids), ov.Tensor(np.ones_like(ids))), config)
        m = got.perf_metrics
        rows.append({"prompt": name, "warmup": warmup, "generated": len(got.tokens[0]), "input_tokens": m.get_num_input_tokens(), "ttft_ms": m.get_ttft().mean, "tpot_ms": m.get_tpot().mean})
        if rows[-1]["generated"] != 64 or rows[-1]["input_tokens"] != ids.size:
            raise ValueError(f"Unexpected token counts: {rows[-1]}")
    result = {"load_seconds": load_seconds, "requests": rows, "versions": {"openvino": ov.get_version(), "genai": genai.get_version()}}
    if job["read_memory"]:
        end = me.memory_info()
        result.update(before_load_working_set=before.wset, before_load_commit=before.pagefile, after_load_working_set=loaded.wset, after_load_peak=loaded.peak_wset,
                      end_working_set=end.wset, end_commit=end.pagefile, peak_working_set_bytes=end.peak_wset, peak_commit_bytes=end.peak_pagefile)
    return result


def score(job):
    import numpy as np
    import openvino as ov

    compiled = ov.Core().compile_model(str(Path(job["model"]) / "openvino_model.xml"), "CPU", job["options"])
    names = {name for port in compiled.inputs for name in port.get_names()}
    request, result = compiled.create_infer_request(), {}
    for corpus, windows in job["windows"].items():
        result[corpus] = []
        for ids in windows:
            request.reset_state()
            ids = np.array([ids], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "position_ids": np.arange(ids.size, dtype=np.int64)[None], "beam_idx": np.zeros(1, dtype=np.int32)}
            request.infer({k: v for k, v in feed.items() if k in names})
            logits = request.get_output_tensor(0).data
            if logits.shape[:2] != ids.shape:
                raise ValueError(f"The model returned logits of shape {logits.shape}")
            half = ids.size // 2
            rows = np.asarray(logits[0, half:-1], dtype=np.float64)
            top = rows.max(axis=1)
            nll = top + np.log(np.exp(rows - top[:, None]).sum(axis=1)) - rows[np.arange(len(rows)), ids[0, half + 1:]]
            result[corpus].append(float(nll.mean()))
    precision = {k: str(compiled.get_property(k)) for k in ("INFERENCE_PRECISION_HINT", "KV_CACHE_PRECISION", "INFERENCE_NUM_THREADS")}
    return {"nll": result, "settings": precision}


def compress(job):
    import importlib.util
    import os

    os.environ["NNCF_CI"] = "1"             # NNCF's own switch for no usage reports
    import nncf
    import openvino as ov

    from nncf.telemetry.wrapper import NNCFTelemetryStub, telemetry
    if not isinstance(telemetry, NNCFTelemetryStub) or importlib.util.find_spec("openvino_telemetry"):
        raise RuntimeError("NNCF telemetry is active")
    source, target = Path(job["source"]), Path(job["target"])
    model = ov.Core().read_model(str(source / "openvino_model.xml"))
    if job["mode"] == "INT8_ASYM":
        model = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_ASYM)
    else:
        model = nncf.compress_weights(model, mode=nncf.CompressWeightsMode[job["mode"]], ratio=job["ratio"], group_size=job["group_size"])
    target.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(target / "openvino_model.xml"), compress_to_fp16=False)
    for path in source.iterdir():
        if path.is_file() and not path.name.startswith(("openvino_model.", ".git", "README")):
            shutil.copy2(path, target / path.name)
    return {"bytes": (target / "openvino_model.bin").stat().st_size}


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    clock = perf_counter()
    found = {"memory": memory, "score": score, "compress": compress}[job["kind"]](job)
    Path(job["result"]).write_text(json.dumps({**found, "seconds": perf_counter() - clock}), encoding="utf-8")
