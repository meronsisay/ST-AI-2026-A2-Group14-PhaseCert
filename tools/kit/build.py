"""Put the memory-test kit together: python -B tools/kit/build.py. Copies files that are already on this computer."""
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KIT = ROOT / "models/memory-test-kit"
BIN = ROOT / "tools/llama.cpp/b12900"
MODELS = next((ROOT / "runs/raw/m1-foundation").glob("*/q4_k.gguf")).parent


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


for folder in ("llama", "models", "licences"):
    (KIT / folder).mkdir(parents=True, exist_ok=True)
names = ["llama-server.exe", "llama-server-impl.dll", "llama.dll", "llama-common.dll", "mtmd.dll", "libomp.dll", *(p.name for p in BIN.glob("ggml*.dll"))]
for name in names:
    shutil.copy2(BIN / name, KIT / "llama" / name)
for name in ("q4_k", "q5_k"):
    if not (KIT / "models" / f"{name}.gguf").is_file():
        shutil.copy2(MODELS / f"{name}.gguf", KIT / "models" / f"{name}.gguf")
for path in (HERE / "licences").iterdir():
    shutil.copy2(path, KIT / "licences" / path.name)
for name in ("run.ps1", "START.bat", "README.txt"):
    text = (HERE / name).read_text(encoding="ascii")
    (KIT / name).write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))
prompts = json.loads((ROOT / "runs/final_2026_12/visits-exp2.json").read_text(encoding="utf-8"))["frozen_prompt_token_ids"]
(KIT / "prompts.json").write_text(json.dumps(prompts), encoding="ascii")
files = sorted(p for p in KIT.rglob("*") if p.is_file() and p.name != "SHA256.txt" and "results" not in p.parts and "work" not in p.parts)
listing = "".join(f"{sha(p)}  {p.relative_to(KIT).as_posix()}\r\n" for p in files)
(KIT / "SHA256.txt").write_bytes(listing.encode("ascii"))
(ROOT / "runs/predictor_2026_12/kit_sha256.txt").write_bytes(listing.encode("ascii"))
print(len(files), "files", round(sum(p.stat().st_size for p in files) / 1e9, 2), "GB in", KIT.relative_to(ROOT))
