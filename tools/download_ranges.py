"""Resume an official Hugging Face download in individually verified HTTP ranges."""

import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from phasecert.config import ROOT
from phasecert.manifest import now, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("filename")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--request-mib", type=int, choices=(8, 16, 32, 64), default=16)
    parser.add_argument("--reuse-prefixes", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    url = hf_hub_url(args.repo, args.filename, revision=args.revision)
    metadata = get_hf_file_metadata(url, token=False)
    if not re.fullmatch(r"[0-9a-f]{64}", metadata.etag) or metadata.size is None:
        raise ValueError("Range acquisition requires the upstream file size and SHA256")
    directory = ROOT / "runs/raw" / f"download-{metadata.etag[:12]}"
    directory.mkdir(parents=True, exist_ok=True)
    target = ROOT / "models" / args.filename
    target.parent.mkdir(exist_ok=True)
    start = perf_counter()
    report = {"started_at": now(), "url": url, "revision": metadata.commit_hash,
              "bytes": metadata.size, "sha256": metadata.etag, "workers": args.workers,
              "request_mib": args.request_mib, "invocation": args.__dict__}
    print(json.dumps(report), flush=True)
    range_bytes = 64 * 1024**2

    def request(first, last):
        name = f"{first:012d}-{last:012d}"
        dest = directory / f"{name}.range"
        if dest.exists() and dest.stat().st_size == last - first + 1:
            return dest
        temp = dest.with_suffix(".tmp")
        headers = dest.with_suffix(".headers")
        expected_header = f"content-range: bytes {first}-{last}/{metadata.size}"
        for attempt in range(4):
            cache_key = uuid4().hex[:12]
            command = ["curl.exe", "--fail", "--silent", "--show-error", "--location",
                       "--connect-timeout", "20", "--max-time", "100", "--speed-time", "20", "--speed-limit", "16384",
                       "--range", f"{first}-{last}", "--dump-header", str(headers), "--write-out", "%{http_code}",
                       "--output", str(temp), f"{url}?download=true&range_start={first}&transfer={cache_key}"]
            result = subprocess.run(command, capture_output=True, text=True)
            if (result.returncode == 0 and result.stdout == "206" and temp.stat().st_size == last - first + 1
                    and expected_header in headers.read_text(encoding="iso-8859-1").lower().splitlines()):
                temp.replace(dest)
                headers.unlink(missing_ok=True)
                return dest
            print(f"Range {first}-{last} retry {attempt + 1}: {result.stderr.strip() or result.stdout}", flush=True)
        raise RuntimeError(f"Could not verify HTTP range {first}-{last}")

    def fetch(offset):
        end = min(offset + range_bytes, metadata.size) - 1
        part = directory / f"{offset:012d}.part"
        if part.exists() and part.stat().st_size == end - offset + 1:
            return part
        prefix = part.with_suffix(".incomplete")
        prefix_size = prefix.stat().st_size if args.reuse_prefixes and prefix.exists() else 0
        if prefix_size > end - offset + 1:
            prefix_size = 0
        step = args.request_mib * 1024**2
        segments = [request(first, min(end, first + step - 1))
                    for first in range(offset + prefix_size, end + 1, step)]
        temp = part.with_suffix(".building")
        with temp.open("wb") as stream:
            if prefix_size:
                with prefix.open("rb") as source:
                    shutil.copyfileobj(source, stream, length=8 * 1024**2)
            for segment in segments:
                with segment.open("rb") as source:
                    shutil.copyfileobj(source, stream, length=8 * 1024**2)
        temp.replace(part)
        for segment in segments:
            segment.unlink()
        print(f"Received bytes {offset}-{end} at {perf_counter() - start:.1f}s", flush=True)
        return part

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            parts = list(pool.map(fetch, range(0, metadata.size, range_bytes)))
        temporary = directory / "combined.incomplete"
        with temporary.open("wb") as destination:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, destination, length=8 * 1024**2)
        if sha256(temporary) != metadata.etag:
            raise RuntimeError("Combined model SHA256 differs from Hugging Face. Inspect the cached ranges before reusing them.")
        temporary.replace(target)
        report["status"] = "complete"
        print(f"Verified {target}", flush=True)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report.update(finished_at=now(), wall_seconds=perf_counter() - start)
        write_json(directory / "download.json", report)


if __name__ == "__main__":
    main()
