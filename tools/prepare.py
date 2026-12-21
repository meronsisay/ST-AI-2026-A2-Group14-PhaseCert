"""Verify the runtime, acquire the named Hugging Face inputs, and write the config."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from phasecert.config import CONFIG, ROOT, units, validate
from phasecert.manifest import Manifest, now, sha256, write_json
from phasecert.runtime import Runtime

MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_NAME = "qwen2.5-1.5b-instruct-fp16.gguf"
DATA_REPO = "Salesforce/wikitext"
SUBSET = "wikitext-2-raw-v1"


def model_metadata(path):
    from gguf import GGUFReader

    reader = GGUFReader(path)
    architecture = reader.fields["general.architecture"].contents()
    fields = {"block_count": "block_count", "context_length": "context_length",
              "embedding_length": "embedding_length", "feed_forward_length": "feed_forward_length",
              "attention_head_count": "attention.head_count",
              "attention_head_count_kv": "attention.head_count_kv"}
    return {"architecture": architecture, **{
        key: int(reader.fields[f"{architecture}.{field}"].contents()) for key, field in fields.items()
    }}


def download_model(api, old_config, manifest):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    revision = old_config.get("model", {}).get("revision", "main")
    info = api.model_info(MODEL_REPO, revision=revision, token=False)
    files = sorted(item.rfilename for item in info.siblings)
    if MODEL_NAME not in files:
        manifest.data["model_repo_files"] = files
        raise RuntimeError(f"Missing {MODEL_NAME} in {MODEL_REPO} at {info.sha}: {', '.join(files)}")
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    model_path = folder / MODEL_NAME
    upstream = get_hf_file_metadata(hf_hub_url(MODEL_REPO, MODEL_NAME, revision=info.sha), token=False)
    command = [str(Path(sys.executable).with_name("hf.exe")), "download", MODEL_REPO, MODEL_NAME,
               "--revision", info.sha, "--local-dir", str(folder)]
    digest = sha256(model_path) if model_path.exists() and model_path.stat().st_size == upstream.size else None
    recovery = ROOT / "runs/raw" / f"download-{upstream.etag[:12]}" / "download.json"
    if digest == upstream.etag and recovery.exists():
        manifest.data["model_transport_recovery"] = json.loads(recovery.read_text(encoding="utf-8"))
    if digest != upstream.etag:
        raw = manifest.raw / "model-download.txt"
        entry = {"argv": command, "cwd": str(ROOT), "started_at": now(), "output": str(raw.relative_to(ROOT))}
        manifest.data["commands"].append(entry)
        manifest.save()
        start = perf_counter()
        try:
            with raw.open("wb") as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
            entry["exit_code"] = completed.returncode
            if completed.returncode:
                raise RuntimeError(f"Hugging Face CLI download failed. See {raw}")
        finally:
            entry.update(finished_at=now(), wall_seconds=perf_counter() - start)
            manifest.save()
        digest = sha256(model_path)
    if upstream.size != model_path.stat().st_size or upstream.etag != digest:
        raise RuntimeError("Downloaded model differs from the Hugging Face size or SHA256")
    return {"path": model_path.relative_to(ROOT).as_posix(), "repo": MODEL_REPO,
            "revision": info.sha, "sha256": digest, "metadata": model_metadata(model_path)}


def download_data(api, old_config):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    revision = old_config.get("quality", {}).get("revision", "main")
    info = api.dataset_info(DATA_REPO, revision=revision, token=False)
    result = {"repo": DATA_REPO, "revision": info.sha, "subset": SUBSET}
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    for split in ("train", "test"):
        parquet = f"{SUBSET}/{split}-00000-of-00001.parquet"
        local = hf_hub_download(DATA_REPO, parquet, repo_type="dataset", revision=info.sha,
                                local_dir=folder / "wikitext", token=False)
        path = folder / f"wiki.{split}.raw"
        temporary = path.with_name(f"{split}-{uuid4().hex}.raw")
        try:
            # Each row already carries its original line breaks where applicable.
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                for batch in pq.ParquetFile(local).iter_batches(columns=["text"]):
                    stream.writelines(batch.column(0).to_pylist())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        result[split] = {"parquet": parquet, "path": path.relative_to(ROOT).as_posix(),
                         "sha256": sha256(path)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="release.json from the runtime installer")
    args = parser.parse_args()
    release = json.loads(args.release.read_text(encoding="utf-8-sig"))
    runtime = {key: release[key] for key in ("path", "build", "asset_url", "sha256")}
    runtime["path"] = Path(runtime["path"]).as_posix()
    config = json.loads(CONFIG.with_suffix(".template.json").read_text(encoding="utf-8"))
    config["runtime"] = runtime
    manifest = Manifest("m1-setup", config)
    manifest.data["release"] = release
    interrupted = manifest.raw / "interrupted-model-cli.json"
    if interrupted.exists():
        previous_attempt = json.loads(interrupted.read_text(encoding="utf-8"))
        manifest.data["interrupted_model_cli"] = {"started_at": previous_attempt["started_at"],
                                                  "commands": previous_attempt["commands"]}
    start = perf_counter()
    try:
        gate_start = perf_counter()
        Runtime(config, manifest).probe()
        manifest.data["steps"]["runtime_help_gate"] = perf_counter() - gate_start
        manifest.save()
        os.environ.setdefault("HF_HOME", str(ROOT / "models/.cache/huggingface"))
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        from huggingface_hub import HfApi

        api = HfApi()
        previous = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
        model_start = perf_counter()
        config["model"] = download_model(api, previous, manifest)
        config["units"] = units(config["model"]["metadata"]["block_count"])
        manifest.data["steps"]["model_download_and_metadata"] = perf_counter() - model_start
        manifest.save()
        data_start = perf_counter()
        config["quality"].update(download_data(api, previous))
        manifest.data["steps"]["dataset_download_and_materialization"] = perf_counter() - data_start
        if "limits" in previous:
            config["limits"] = previous["limits"]
        write_json(CONFIG, validate(config))
        manifest.data["status"] = "complete"
        print(f"Prepared {CONFIG}", flush=True)
    except Exception as error:
        manifest.data.update(status="failed", error=str(error))
        raise
    finally:
        manifest.data.update(finished_at=now(), wall_seconds=perf_counter() - start)
        manifest.save()


if __name__ == "__main__":
    main()
