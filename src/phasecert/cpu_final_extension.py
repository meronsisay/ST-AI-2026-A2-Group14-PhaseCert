"""Run the PhaseCert-DE final supplementary validation session."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import disk_usage
from unittest.mock import patch

import psutil
from filelock import FileLock

from . import cpu_extension_gptq as gptq
from . import cpu_night1_arc as arc
from . import ram_pilot as pilot
from .calibration_cache import PackCache
from .config import ROOT, load_config
from .cpu_budget_study import PLAN as BUDGET_PLAN, RESULTS as BUDGET_RESULTS
from .cpu_extension import (JOURNAL as NIGHT1, PROTOCOL as NIGHT1_PLAN, RAW as NIGHT1_RAW,
                            RESULTS as NIGHT1_RESULTS, active_workers, evict, materialize, preflight)
from .cpu_extension_validation import check_payload, native_piece, relative, tokens_for
from .cpu_prospective import BatchRuntime, NightGuard, SessionPause
from .cpu_prospective_plan import NIGHT_SECONDS, manifest
from .cpu_study_validation import SPEC
from .m2_protocol import read, verify_inputs
from .m2_windows import PowerBlocked
from .manifest import now, sha256, write_json

NAME = "cpu-de-final-supplement-v1"
RAW = ROOT/"runs/raw"/NAME
PLAN = manifest(f"{NAME}-plan")
JOURNAL = manifest(NAME)
RESULTS = manifest(f"{NAME}-results")
SESSION = RAW/"session.json"
EVIDENCE = ROOT/"runs/evidence"/f"{NAME}.md"
GPTQ = RAW/"gptq"
TASKS = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
DEPLOYMENTS = ("deployment-1", "deployment-2")
INPUTS = NIGHT1_RAW/"validation"/"inputs.json"
PROTECTED = (NIGHT1, NIGHT1_PLAN, NIGHT1_RESULTS, INPUTS, BUDGET_PLAN, BUDGET_RESULTS,
             arc.AMENDMENT, arc.PROBE,
             ROOT/"runs/evidence/cpu-de-extension-v1.md", ROOT/"runs/evidence/cpu-de-budget-v1.md",
             *sorted((ROOT/"runs/evidence").glob("cpu-de-budget-v1-*.svg")))


def protocol(state, answers):
    signed, catalog, ablation, _, _, sources = answers
    night1_plan = read(NIGHT1_PLAN)
    if (read(NIGHT1_RESULTS)["protocol_sha256"] != sha256(NIGHT1_PLAN)
            or read(BUDGET_RESULTS)["protocol_sha256"] != sha256(BUDGET_PLAN)
            or sha256(INPUTS) != night1_plan["expanded_inputs_sha256"]
            or not read(arc.PROBE)["accepted"]):
        raise ValueError("The verified Night 1 or Night 2 inputs differ")
    supplement = read(INPUTS)
    tokenizer = read(NIGHT1)
    if supplement != night1_plan["expanded_validation"] or supplement["original_sha256"] != sha256(SPEC):
        raise ValueError("The frozen Option A panel differs")
    for task, entry in supplement["datasets"].items():
        for spec in entry.get("spans", [entry]):
            check_payload(spec)
            if "spans" in entry:
                tokens_for(spec, tokenizer)
    artifacts = {seed: {arm: r["sha256"] for arm, r in pair.items()} for seed, pair in ablation.items()}
    sources.update({relative(p): sha256(p) for p in (*PROTECTED, Path(__file__))})
    definition = {"schema": 1, "deadline_utc": state["deadline"], "sources": sources,
                  "gptq_floor_bytes": gptq.GPTQ_RAM, "panel": relative(INPUTS), "artifacts": artifacts,
                  "prediction": {"ppl": "total negative log-likelihood divided by scored-token count, then exponentiate",
                                 "accuracy": "total correct divided by item count",
                                 "arc_easy": "frozen capacity of five with previously verified scoring parity"},
                  "supplementary_family": {"contrasts": "hard minus penalty across the same seven frozen draws",
                                           "holm": list(TASKS), "alpha": 0.05,
                                           "uncertainty": "paired t intervals and exact paired signed ranks",
                                           "missing": "descriptive available pairs with exact tests only at full coverage"}}
    if PLAN.is_file():
        if read(PLAN) != definition:
            raise ValueError("Final-session experimental definition or protected input changed")
    else:
        write_json(PLAN, definition)
    return signed, catalog, definition, supplement, tokenizer


def machine():
    from .m2_windows import on_ac

    return {"at": now(), "available_ram_bytes": psutil.virtual_memory().available,
            "free_disk_bytes": disk_usage(ROOT).free, "ac": on_ac()}


def readiness():
    snapshot, vendor = gptq.vendor_identity()
    search = [ROOT/"runs/raw/cpu-gptq-packed/openvino-deps", ROOT/"tools",
              ROOT/".venv/cpu-gptq/Lib/site-packages", ROOT/".venv/Lib/site-packages"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, search)), PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="8", CUDA_VISIBLE_DEVICES="-1")
    smoke = (
        "import json, openvino, torch; from openvino_cpu_gptq import layer_factory; "
        "torch.set_num_threads(8); "
        "project=layer_factory(True)((torch.arange(256*128)%16).reshape(256,128),torch.ones((1,256)),128,256); "
        "x=torch.ones((8,128)); out=project(x); "
        "assert torch.equal(out, torch.full((8,256),-64.0)); "
        "print(json.dumps({'openvino':openvino.__version__,'torch':torch.__version__,"
        "'device':openvino.Core().available_devices,'kernels':sorted(project.kernels),'synthetic_exact':True}))"
    )
    execution = subprocess.run([sys._base_executable, "-B", "-c", smoke], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=45, check=False)
    backend = json.loads(execution.stdout.strip().splitlines()[-1]) if execution.returncode == 0 else None
    return {"checkpoint": relative(snapshot/"model.safetensors"), "sha256": vendor["weights_sha256"],
            "checkpoint_verified": True, "exit_code": execution.returncode, "backend": backend,
            "stdout": execution.stdout, "stderr": execution.stderr, "machine": machine()}


def run_gptq(guard, supplement, check, state):
    available = machine()
    available["required_ram_bytes"] = gptq.GPTQ_RAM
    if not check["backend"]:
        available["status"] = "backend preflight failed"
    elif available["available_ram_bytes"] < gptq.GPTQ_RAM:
        available["status"] = "below RAM admission floor"
    else:
        available["status"] = "admitted"
    state.setdefault("gptq_checks", []).append(available)
    write_json(SESSION, state)
    if available["status"] != "admitted":
        print(f"GPTQ {available['status']}, {available['available_ram_bytes']} B available", flush=True)
        return
    GPTQ.mkdir(exist_ok=True)
    with patch.object(gptq, "stage_dir", lambda: GPTQ):
        for label in (*DEPLOYMENTS, *TASKS):
            old = NIGHT1_RAW/"gptq"/f"{label}.json"
            if old.is_file():
                gptq.verify_receipt(read(old))
                continue
            gptq.gptq_stage(guard, label, supplement)


def added_piece(runtime, artifact, task, spec, tokenizer, *, verify_only=False):
    if task == "arc_easy":
        if not arc.extended_arc(spec, read(INPUTS)["datasets"][task]):
            raise ValueError("ARC-Easy scorer capacity applies only to the frozen added panel")
        with patch.object(arc, "RAW", RAW):
            return arc.checked_score(runtime, artifact, spec, "arc_easy-added", verify_only=verify_only)
    return native_piece(runtime, artifact, task, spec, tokenizer, verify_only=verify_only)


def added_panel(runtime, artifact, supplement, tokenizer, *, verify_only=False):
    return {task: [added_piece(runtime, artifact, task, spec, tokenizer, verify_only=verify_only)
                   for spec in dataset.get("spans", [dataset])]
            for task, dataset in supplement["datasets"].items()}


def runtime_for(signed, guard):
    config = load_config()
    journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                 name=NAME, raw=RAW, path=JOURNAL, plan={"protocol_sha256": sha256(PLAN)})
    journal.guard = guard
    runtime = BatchRuntime(config, journal)
    verify_inputs(runtime)
    if journal.data["inputs"] != signed["inputs"]:
        raise ValueError("Live input hashes or CPU runtime differ from the signed study")
    blocks = BatchRuntime(signed["config"], journal)
    blocks.capabilities = runtime.capabilities
    blocks._verified_inputs = runtime._verified_inputs
    return blocks


def run():
    if workers := active_workers():
        raise SessionPause(f"Existing experimental workers: {workers}")
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"night.lock"), timeout=0):
        opened = datetime.now(timezone.utc)
        state = read(SESSION) if SESSION.is_file() else {
            "opened_at": opened.isoformat(), "deadline": (opened+timedelta(seconds=NIGHT_SECONDS)).isoformat(),
            "attempts": []}
        current = {"started_at": now(), "preflight": machine()}
        state["attempts"].append(current)
        write_json(SESSION, state)
        guard = NightGuard(datetime.fromisoformat(state["deadline"]))
        try:
            with guard:
                guard.admit()
                signed, catalog, definition, supplement, tokenizer = protocol(state, preflight())
                report = RAW/"backend-readiness.json"
                if not report.is_file():
                    try:
                        checked = readiness()
                    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                        checked = {"checkpoint_verified": False, "backend": None, "error": str(error),
                                   "machine": machine()}
                    write_json(report, checked)
                check = read(report)
                run_gptq(guard, supplement, check, state)
                runtime = runtime_for(signed, guard)
                cache = PackCache(runtime, signed)
                for seed, pair in definition["artifacts"].items():
                    for arm, digest in pair.items():
                        row = catalog[digest]
                        scores = added_panel(runtime, row["pack"], supplement, tokenizer, verify_only=True)
                        if not all(all(pieces) for pieces in scores.values()):
                            packed = materialize(runtime, cache, row)
                            print(f"Scoring Option A additions for {seed} {arm} {digest[:12]}", flush=True)
                            added_panel(runtime, packed, supplement, tokenizer)
                            evict(cache, row, packed)
                if not all((GPTQ/f"{label}.json").is_file() or (NIGHT1_RAW/"gptq"/f"{label}.json").is_file()
                           for label in (*DEPLOYMENTS, *TASKS)):
                    run_gptq(guard, supplement, check, state)
                current["status"] = "complete"
        except (PowerBlocked, SessionPause) as error:
            current.update(status="paused", reason=str(error))
            print(f"Paused: {error}", flush=True)
        except Exception as error:
            current.update(status="interrupted", reason=str(error))
            raise
        finally:
            current.update(finished_at=now(), guard=guard.record, final_resources=machine())
            write_json(SESSION, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "report", "verify"))
    options = parser.parse_args()
    if options.mode == "run":
        run()
    else:
        from .cpu_final_extension_report import publish

        publish(verify_only=options.mode == "verify")


if __name__ == "__main__":
    main()
