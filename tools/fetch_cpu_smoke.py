"""Recover the two large CPU smoke inputs with verified ranged downloads."""

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from uuid import uuid4

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

from phasecert.config import ROOT
from phasecert.cpu_feasibility import RAW
from phasecert.manifest import sha256, write_json

from cpu_quant_smoke import CHECKPOINTS

BASE = RAW / "quant-backend/recovery"
WHEEL = "torch-2.6.0+cpu-cp310-cp310-win_amd64.whl"
WHEEL_BYTES = 206536400
WHEEL_SHA = "6e22f0b13db8d53e55bcb3b46c9dd4b6676d1c44051b56753e745cec3075b333"
STEP = 8 * 1024**2


def download(url, target, size, digest, *, workers=16, partial=None, timeout=55):
    start = perf_counter()
    if target.is_file() and target.stat().st_size == size and sha256(target) == digest:
        return {"url": url, "path": str(target), "bytes": size, "sha256": digest, "seconds": perf_counter()-start, "reused": True}
    partial = partial or target.parent / f"{target.name}.ranges"
    partial.mkdir(parents=True, exist_ok=True)

    def fetch(first):
        last = min(size, first + STEP) - 1
        path = partial / f"{first:012}.part"
        headers = path.with_suffix(".headers")
        temp = path.with_suffix(".tmp")
        expected = f"content-range: bytes {first}-{last}/{size}"
        if path.is_file() and path.stat().st_size == last-first+1 and headers.is_file():
            if expected in headers.read_text(encoding="iso-8859-1").lower().splitlines():
                return path
        for attempt in range(2):
            argv = ["curl.exe", "--fail", "--silent", "--show-error", "--location", "--connect-timeout", "15",
                    "--max-time", str(timeout), "--range", f"{first}-{last}", "--dump-header", str(headers),
                    "--output", str(temp), "--write-out", "%{http_code}", f"{url}?phasecert_range={first}-{uuid4().hex[:8]}"]
            result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout+10)
            write_json(path.with_suffix(f".attempt{attempt}.json"), {"argv": argv, "returncode": result.returncode,
                       "http_status": result.stdout, "stderr": result.stderr})
            if (result.returncode == 0 and result.stdout == "206" and temp.stat().st_size == last-first+1
                    and expected in headers.read_text(encoding="iso-8859-1").lower().splitlines()):
                temp.replace(path)
                return path
        raise RuntimeError(f"Could not verify HTTP range {first}-{last} for {target.name}")

    if shutil.disk_usage(target.parent).free < 2 * size:
        raise RuntimeError("Insufficient disk space for HTTP parts and verified assembly")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            parts = list(pool.map(fetch, range(0, size, STEP)))
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    temp = target.with_name(f"{target.name}.assembling")
    with temp.open("wb") as output:
        for path in parts:
            with path.open("rb") as chunk:
                shutil.copyfileobj(chunk, output, length=STEP)
    if temp.stat().st_size != size or sha256(temp) != digest:
        raise ValueError(f"Assembled artifact differs from the published SHA256 for {target.name}")
    temp.replace(target)
    return {"url": url, "path": str(target), "bytes": size, "sha256": digest, "seconds": perf_counter()-start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-only", action="store_true", help="leave the existing CPU Torch environment alone")
    parser.add_argument("--workers", choices=range(1, 17), type=int, default=16)
    parser.add_argument("--range-timeout", type=int, default=55, help="seconds allowed per 8 MiB HTTP request")
    args = parser.parse_args()
    if args.range_timeout < 20:
        parser.error("--range-timeout must allow at least 20 seconds")
    BASE.mkdir(parents=True, exist_ok=True)
    receipt = BASE / ("fetch-checkpoint.json" if args.checkpoint_only else "fetch.json")
    result = {"status": "running"}
    write_json(receipt, result)
    try:
        if not args.checkpoint_only:
            wheel_url = f"https://download-r2.pytorch.org/whl/cpu/{WHEEL.replace('+', '%2B')}"
            result["wheel"] = download(wheel_url, BASE / WHEEL, WHEEL_BYTES, WHEEL_SHA,
                                       workers=args.workers, timeout=args.range_timeout)
            write_json(receipt, result)
            print(f"Verified CPU wheel in {result['wheel']['seconds']:.2f} s", flush=True)
        source = CHECKPOINTS["gptq"]
        local = BASE / source["revision"]
        local.mkdir(exist_ok=True)
        url = hf_hub_url(source["repo"], "model.safetensors", revision=source["revision"])
        meta = get_hf_file_metadata(url, token=False)
        expected = "8917a0c73051fd3d1c41d4e1584a6283d0bf1282bf6bbbff1f1ebf01f4cf216b"
        if meta.commit_hash != source["revision"] or meta.size != 1149862960 or meta.etag != expected:
            raise ValueError("Pinned GPTQ Hub metadata differs from the inspected artifact")
        # Keep atomic range receipts short enough for Windows paths.
        parts = ROOT / ".venv" / "cpu-gptq" / f"ranges-{expected[:12]}"
        result["checkpoint"] = download(url, local / "model.safetensors", meta.size, meta.etag,
                                        workers=args.workers, partial=parts, timeout=args.range_timeout)
        for name in ("config.json", "generation_config.json", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json"):
            hf_hub_download(source["repo"], name, revision=source["revision"], local_dir=local, token=False)
        result["status"] = "complete"
        print(f"Verified vendor weights in {result['checkpoint']['seconds']:.2f} s", flush=True)
    except Exception as exc:
        result.update(status="blocked", reason=str(exc))
        print(result["reason"], flush=True)
        return 2
    finally:
        write_json(receipt, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
