"""Run provenance and artifact hashes."""

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
from uuid import uuid4

import psutil

from .config import ROOT


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Long receipt names must leave room for an atomic temporary file on Windows.
    temporary = path.with_name(f".pc-{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for attempt in range(10):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.025 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def machine_info():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    battery = psutil.sensors_battery()
    return {"platform": platform.platform(), "processor": cpu,
            "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "ac_power": battery.power_plugged if battery else None}


class Manifest:
    def __init__(self, name, config, *, raw_root=None, previous=None):
        self.raw = raw_root or ROOT / "runs/raw" / name
        self.raw.mkdir(parents=True, exist_ok=True)
        self.path = ROOT / "runs/manifests" / f"{name}.json"
        packages = ("gguf", "numpy", "scipy", "psutil", "pandas", "pyarrow", "huggingface_hub")
        versions = {}
        for key in packages:
            try:
                versions[key] = importlib.metadata.version(key)
            except importlib.metadata.PackageNotFoundError:
                continue
        sources = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tools").glob("*.py"))
        requirements = ROOT / "requirements.txt"
        if requirements.exists():
            sources.append(requirements)
        provenance = {"started_at": now(), "invocation": [sys.executable, *sys.argv],
                      "versions": {"python": platform.python_version(), **versions},
                      "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
                      "machine": machine_info()}
        if previous is None:
            self.data = {**provenance, "config": config, "commands": [], "steps": {}}
        else:
            self.data = previous
            self.data.setdefault("continuations", []).append(provenance)
        self.save()

    def save(self):
        self.data["updated_at"] = now()
        write_json(self.path, self.data)
