"""Run separately checkpointed CPU feasibility stages after the matched RAM pilot."""

import argparse
from pathlib import Path
from time import perf_counter

from filelock import FileLock

from . import ram_pilot as pilot
from .config import ROOT, load_config
from .m2_protocol import read, verify_inputs
from .m2_windows import Awake
from .m3_stream import RequestRuntime
from .manifest import now, sha256
from .runtime import Runtime

NAME = "cpu-feasibility"
RAW = ROOT / "runs/raw" / NAME
PATH = ROOT / "runs/manifests" / f"{NAME}.json"
REPEATS = (("q5-repeat-1", "q5_k"), ("phasecert-repeat-1", "phasecert"),
           ("phasecert-repeat-2", "phasecert"), ("q5-repeat-2", "q5_k"))
PLAN = {"working_set_cap_bytes": pilot.CAP, "cap_kind": "exploratory peak working set, post-exit classification",
        "repeat_order": [list(pair) for pair in REPEATS], "retry": pilot.PLAN["retry"],
        "activation_counts": {"q4_k": 6, "q5_k": 22},
        "ablation_search_allowance": 2, "ablation_penalty_kl_per_cap_fraction": 0.01}


def measure(runtime, label, packed):
    data = runtime.manifest.data
    path = runtime.verify_input(packed)
    if path.stat().st_size != packed["total_file_bytes"]:
        raise ValueError(f"Packed file size differs for {label}")
    runtime.manifest.guard.check()
    row = pilot.collect(runtime, label, packed, data["frozen_prompt_token_ids"])
    data["visits"][label] = {"gguf_path": packed["path"], "gguf_sha256": packed["sha256"], **row}
    runtime.manifest.save()
    print(f"{label}: {row['status']}", flush=True)
    return row


def repeat(runtime, pilot_data):
    for label, model in REPEATS:
        measure(runtime, label, pilot_data["artifacts"][model])


def optional_stage(stage, runtime, signed):
    if stage == "activation":
        from .cpu_activation import run
    elif stage == "quality":
        from .cpu_quality import run
    elif stage == "repair":
        from .cpu_repair_smoke import run
    else:
        raise ValueError(f"Unknown stage {stage}")
    return run(runtime, signed)


def execute(stage):
    signed = read(pilot.SIGNOFF)
    prior = read(pilot.PATH)
    pilot_paths = (pilot.PATH, pilot.REPORT, pilot.CSV)
    prior_hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in pilot_paths}
    config = load_config(ROOT / "configs/phasecert.blocks.json")
    journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                 name=NAME, raw=RAW, path=PATH, plan={**PLAN, "pilot_sha256": prior_hashes})
    data = journal.data
    data.setdefault("stages", {})
    state = {"started_at": now(), "status": "running"}
    data["stages"].setdefault(stage, []).append(state)
    awake = journal.guard = Awake()
    state["wakefulness"] = awake.record
    journal.save()
    start = perf_counter()
    try:
        with awake:
            original = Runtime(load_config(), journal)
            m1, _ = verify_inputs(original)
            if (prior["status"] != "complete" or prior["archived_signoff_sha256"] != sha256(pilot.SIGNOFF)
                    or prior["plan"]["cap_bytes"] != pilot.CAP or prior["request_protocol"] != data["request_protocol"]
                    or data["inputs"] != signed["inputs"] or data["inputs"] != prior["inputs"]
                    or prior["artifacts"] != pilot.artifacts(signed, m1)):
                raise ValueError("The pinned host, artifacts, threshold or request protocol differ from the saved pilot")
            data["pilot_artifacts"] = prior["artifacts"]
            runtime = RequestRuntime(config, journal)
            runtime.capabilities = original.capabilities
            if stage == "repeat":
                repeat(runtime, prior)
            else:
                optional_stage(stage, runtime, signed)
        state.update(status="complete")
        return 0
    except (Exception, KeyboardInterrupt) as error:
        state.update(status="blocked", reason=str(error) or type(error).__name__)
        print(f"{stage} blocked: {state['reason']}", flush=True)
        return 2
    finally:
        state.update(finished_at=now(), wall_seconds=perf_counter()-start)
        journal.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("repeat", "activation", "quality", "repair"))
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return execute(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
