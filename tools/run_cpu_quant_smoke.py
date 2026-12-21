"""Install a bounded CPU-only smoke environment and persist setup or inference failures."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from filelock import FileLock

from phasecert.config import ROOT
from phasecert.cpu_feasibility import RAW
from phasecert.manifest import now, sha256, write_json


def execute(reference_recovery=False, manual_wheel=None, dependency_wheelhouse=None):
    base = RAW / "quant-backend"
    dependency_wheels = []
    if dependency_wheelhouse is not None:
        dependency_wheels = sorted(dependency_wheelhouse.resolve().glob("*.whl"))
        if manual_wheel is None or not dependency_wheels:
            raise ValueError("A dependency wheelhouse requires a manual Torch wheel and complete dependency wheels")
    if manual_wheel is not None:
        from fetch_cpu_smoke import WHEEL, WHEEL_BYTES, WHEEL_SHA

        manual_wheel = manual_wheel.resolve()
        if (manual_wheel.name != WHEEL or not manual_wheel.is_file()
                or manual_wheel.stat().st_size != WHEEL_BYTES or sha256(manual_wheel) != WHEEL_SHA):
            raise ValueError("Manual wheel must match the pinned official Windows Python 3.10 CPU Torch 2.6 asset")
        base /= "manual"
    base.mkdir(parents=True, exist_ok=True)
    path = base / "receipt.json"
    attempt = base / now().replace(":", "-").replace("+", "_")
    attempt.mkdir()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(BUILD_CUDA_EXT="0", CUDA_VISIBLE_DEVICES="-1", PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               HF_HOME=str(base / "hf-home"), HF_TOKEN_PATH=str(base / "hf-token-unused"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    env.pop("HF_TOKEN", None)
    data = {"status": "running", "started_at": now(), "steps": []}

    def persist():
        write_json(attempt / "receipt.json", data)
        write_json(path, data)

    def step(label, argv, limit):
        out = attempt / f"{label}.stdout.txt"
        err = attempt / f"{label}.stderr.txt"
        info = {"label": label, "argv": list(map(str, argv)), "timeout_seconds": limit, "started_at": now()}
        start = perf_counter()
        with out.open("wb") as stdout, err.open("wb") as stderr:
            try:
                result = subprocess.run(info["argv"], cwd=ROOT, env=env, timeout=limit, stdout=stdout, stderr=stderr)
                info["exit_code"] = result.returncode
            except (subprocess.TimeoutExpired, OSError) as exc:
                info["error"] = str(exc)
        info.update(finished_at=now(), seconds=perf_counter()-start, stdout=out.relative_to(ROOT).as_posix(), stderr=err.relative_to(ROOT).as_posix(),
                    stdout_sha256=sha256(out), stderr_sha256=sha256(err))
        data["steps"].append(info)
        persist()
        print(f"{label}: {info.get('exit_code', info.get('error'))}, {info['seconds']:.2f} s", flush=True)
        return info.get("exit_code") == 0

    # Keep Torch's longest include paths within the Windows path-length limit.
    venv = ROOT / ".venv" / "cpu-gptq" if manual_wheel is not None else base / "venv"
    py = venv / "Scripts/python.exe"
    reference_args = []
    if manual_wheel is not None:
        torch_source = [str(manual_wheel)]
        data["verified_manual_wheel_sha256"] = WHEEL_SHA
    elif reference_recovery:
        from fetch_cpu_smoke import BASE, WHEEL
        from cpu_quant_smoke import CHECKPOINTS

        wheel = BASE / WHEEL
        torch_source = [str(wheel)]
        reference_args = ["--local-checkpoint", str(BASE / CHECKPOINTS["gptq"]["revision"])]
    else:
        torch_source = ["torch==2.8.0+cpu", "--index-url", "https://download.pytorch.org/whl/cpu",
                        "--extra-index-url", "https://pypi.org/simple"]
    setup = [
        ("environment", [sys.executable, "-B", "-m", "venv", venv], 90),
        ("torch-cpu", [py, "-m", "pip", "install", "--timeout", "25", "--retries", "1", *torch_source], 360),
        ("reference-deps", [py, "-m", "pip", "install", "--timeout", "25", "--retries", "1",
                            "transformers==4.57.6", "safetensors==0.6.2"], 180),
    ]
    if dependency_wheels:
        data["local_dependency_wheels_sha256"] = {wheel.name: sha256(wheel) for wheel in dependency_wheels}
        setup.insert(1, ("local-dependencies", [py, "-m", "pip", "install", "--no-index", "--no-deps",
                                               *dependency_wheels], 90))
    supported_setup = [
        ("build-tools", [py, "-m", "pip", "install", "--timeout", "25", "--retries", "1", "setuptools>=77", "wheel"], 120),
        ("gptqmodel", [py, "-m", "pip", "install", "--no-build-isolation", "--timeout", "25", "--retries", "1",
                       "gptqmodel==5.6.12", "transformers==4.57.6", "torchao==0.14.1"], 420),
    ]
    for label, argv, limit in setup:
        if not step(label, argv, limit):
            data.update(status="blocked", blocker=f"{label} setup failed; GPTQ and AWQ use this shared environment")
            persist()
            return 2
    supported = manual_wheel is None and not reference_recovery and all(step(label, argv, limit) for label, argv, limit in supported_setup)
    step("freeze", [py, "-m", "pip", "freeze"], 30)
    for method in (("gptq", "awq") if supported else ()):
        if step(method, [py, "-B", ROOT / "tools/cpu_quant_smoke.py", method, "--cache", base / "models"], 420):
            data.update(status="complete", method=method)
            persist()
            return 0
    if step("gptq-reference", [py, "-B", ROOT / "tools/cpu_quant_smoke.py", "gptq",
                               "--cache", base / "models", "--reference", *reference_args], 420):
        data.update(status="complete", method="gptq-reference")
        persist()
        return 0
    data.update(status="blocked", blocker="No CPU GPTQ or AWQ backend completed load and generation")
    persist()
    return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-recovery", action="store_true")
    mode.add_argument("--manual-wheel", type=Path, help="use the official CPU Torch 2.6 wheel from disk")
    parser.add_argument("--dependency-wheelhouse", type=Path, help="preinstall the supplied offline dependency wheels")
    args = parser.parse_args()
    (RAW / "quant-backend").mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        raise SystemExit(execute(args.reference_recovery, args.manual_wheel, args.dependency_wheelhouse))
