"""Replay PhaseCert provenance and run one additional, paired TRAIN calibration draw."""

import argparse
import random
import struct
from datetime import datetime
from time import perf_counter

import pyarrow.parquet as pq
from filelock import FileLock

from . import ram_pilot as pilot
from .config import ROOT, load_config
from .cpu_activation import CHUNKS, CONTEXT, tokenize
from .cpu_feasibility import PATH as FEASIBILITY
from .m2_protocol import check_command, fingerprint, read, verified_command, verify_inputs
from .m2_windows import Awake
from .m3_stream import RequestRuntime
from .manifest import now, sha256
from .quality import _validate_ref
from .runtime import Runtime

NAME = "cpu-calibration-draw"
RAW = ROOT / "runs/raw" / NAME
PATH = ROOT / "runs/manifests" / f"{NAME}.json"
SEED = 2026121201
TEXT_BYTES = 131072
PLAN = {"seed": SEED, "calibration_split": "WikiText-2 raw v1 TRAIN", "chunks": CHUNKS, "context": CONTEXT,
        "sampling": "uniform eligible TRAIN row start by Python random.Random(seed), contiguous 20 token windows",
        "minimum_byte_start": TEXT_BYTES, "sample_byte_limit": TEXT_BYTES, "working_set_cap_bytes": pilot.CAP,
        "activation_counts": {"q4_k": 6, "q5_k": 22}, "original_replay_profiles": ["blk.0-q4_k", "blk.13-q5_k", "blk.27-q6_k"],
        "tolerance": {"mean_kl": 0.000002, "ppl_q": 0.0001, "same_top_p_percent": 0.001},
        "cap_rules": "exploratory working-set cap at 1600 MB inclusive; peak process commit is diagnostic",
        "candidate_visits": 1, "ablation_candidate_allowance": 2, "ablation_penalty": 0.01}


def draw_source(rows, seed=SEED):
    raw = "".join(rows).encode("utf-8")
    offsets, offset = [], 0
    for i, text in enumerate(rows):
        if text.strip() and TEXT_BYTES <= offset <= len(raw)-TEXT_BYTES:
            offsets.append((i, offset))
        offset += len(text.encode("utf-8"))
    if not offsets:
        raise ValueError("No eligible non-original TRAIN draw starts")
    row, start = random.Random(seed).choice(offsets)
    text = raw[start:start+TEXT_BYTES].decode("utf-8", errors="ignore").encode("utf-8")
    return raw, text, row, start, len(offsets)


def reference_ids(path, count=CHUNKS*CONTEXT):
    with path.open("rb") as stream:
        stream.seek(20)
        return struct.unpack(f"<{count}i", stream.read(4*count))


def prepare_sample(runtime, signed, *, seed=SEED):
    journal, config = runtime.manifest, runtime.config
    data = journal.data
    base = ROOT / config["quality"]["train"]["path"]
    parquet = ROOT / "data/wikitext" / config["quality"]["train"]["parquet"]
    rows = pq.read_table(parquet, columns=["text"])["text"].to_pylist()
    raw, text, row, offset, n = draw_source(rows, seed)
    if raw != base.read_bytes():
        raise ValueError("Parquet does not produce the pinned TRAIN corpus bytes")
    sample = journal.raw / "calibration-train.raw"
    if not sample.exists():
        sample.write_bytes(text)
    if sample.read_bytes() != text:
        raise ValueError("Saved draw text differs from the predeclared row draw")
    model = runtime.verify_input(config["model"])
    tokens = tokenize(runtime, model, sample, "calibration-tokenize")
    ids = tuple(tokens["measurement"][:CHUNKS*CONTEXT])
    old = reference_ids(runtime.verify_input(signed["references"]["train"]))
    windows = [ids[i:i+CONTEXT] for i in range(0, len(ids), CONTEXT)]
    old_windows = {old[i:i+CONTEXT] for i in range(0, len(old), CONTEXT)}
    if len(ids) != CHUNKS*CONTEXT or old_windows.intersection(windows) or len(set(windows)) != CHUNKS:
        raise ValueError("Insufficient independent TRAIN windows or exact chunk overlap")
    record = {"path": sample.relative_to(ROOT).as_posix(), "sha256": sha256(sample), "parquet_sha256": sha256(parquet),
              "source_row": row, "source_start_byte": offset, "eligible_row_starts": n, "seed": seed,
              "token_command_id": tokens["command_id"], "windows": [fingerprint(x) for x in windows],
              "old_windows": [fingerprint(old[i:i+CONTEXT]) for i in range(0, len(old), CONTEXT)]}
    if data.setdefault("draw", record) != record:
        raise ValueError("Saved draw identity differs")
    journal.save()
    return record, ids, sample, model


def prepare(runtime, signed, prior, *, seed=SEED, frozen_sample=None):
    journal, data = runtime.manifest, runtime.manifest.data
    record, ids, sample, model = prepare_sample(runtime, signed, seed=seed)
    if frozen_sample is not None and any(record[key] != value for key, value in frozen_sample.items()):
        raise ValueError("Calibration sample or token windows differ from prospective preflight")
    row = record["source_row"]
    path = journal.raw / "ref_calibration.kld"
    args = ["-m", str(model), "-f", str(sample), "-c", str(CONTEXT), "--chunks", str(CHUNKS), "-t", "8",
            "-ngl", "0", "--kl-divergence-base", str(path), "-lv", "4"]
    key = fingerprint({"tool": "FP16 reference", "args": args, "draw": record["sha256"], "inputs": data["inputs"]})

    def parse(command):
        check_command(command)
        if command["argv"][1:] != args:
            raise ValueError("Reference command differs from the frozen protocol")
        written = path.stat().st_mtime
        if not datetime.fromisoformat(command["started_at"]).timestamp() <= written <= datetime.fromisoformat(command["finished_at"]).timestamp():
            raise ValueError("Reference output does not belong to this command")
        vocab = signed["references"]["train"]["vocab"]
        _validate_ref(path, CONTEXT, vocab, CHUNKS)
        if reference_ids(path) != ids:
            raise ValueError("Reference record does not contain the exact sampled token windows")
        return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "vocab": vocab,
                "context": CONTEXT, "chunks": CHUNKS, "raw_sha256": record["sha256"]}

    def launch():
        journal.guard.check()
        runtime.run("perplexity", args, label="reference-draw", check=False)

    data["draw_reference"] = verified_command(runtime, key, launch, parse)
    journal.save()
    print(f"Calibration row {row}, reference command {data['draw_reference']['command_id']}", flush=True)


def execute(stage):
    signed, prior = read(pilot.SIGNOFF), read(FEASIBILITY)
    config = load_config(ROOT / "configs/phasecert.blocks.json")
    plan = {**PLAN, "source_feasibility_sha256": sha256(FEASIBILITY),
            "packed_cap_bytes": signed["frozen_targets"]["packed_file_bytes_cap"],
            "budget_reductions_bytes": signed["plan"]["packed_budget_reductions_bytes"]}
    name, raw, path = NAME, RAW, PATH
    if stage == "deploy-de":
        from .cpu_de_study import INITIAL_BUDGET_INDEX, MANIFEST, inputs, problem_for, verify_row

        _, draw, loss, optimizer_plan, sources = inputs()
        study = read(MANIFEST)
        if (study["status"] != "complete" or study["identity"]["plan"] != optimizer_plan
                or study["identity"]["source_sha256"] != sources or draw["inputs"] != signed["inputs"]):
            raise ValueError("The DE optimizer study does not match the frozen deployment inputs")
        seed = optimizer_plan["fixed_deployment_seed"]
        proposal = study["runs"][str(seed)]["phasecert_de"]
        verify_row(proposal, problem_for(signed, loss, optimizer_plan["packed_cap_bytes"]), study["milp"], "phasecert_de", seed)
        name = "cpu-de-deployment"
        raw, path = ROOT / "runs/raw" / name, ROOT / "runs/manifests" / f"{name}.json"
        plan.update(de_seed=seed, budget_reductions_bytes=plan["budget_reductions_bytes"][INITIAL_BUDGET_INDEX:],
                    optimizer_manifest_sha256=sha256(MANIFEST), source_draw_manifest=PATH.relative_to(ROOT).as_posix(),
                    source_draw_manifest_sha256=sha256(PATH))
    journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                 name=name, raw=raw, path=path, plan=plan,
                                 pending_fields=("phase_selection", "ablation") if stage in {"draw", "deploy-de"} else ())
    data = journal.data
    state = {"started_at": now(), "status": "running"}
    data.setdefault("stages", {}).setdefault(stage, []).append(state)
    awake = journal.guard = Awake()
    state["wakefulness"] = awake.record
    journal.save()
    start = perf_counter()
    try:
        with awake:
            original = Runtime(load_config(), journal)
            m1, _ = verify_inputs(original)
            artifacts = pilot.artifacts(signed, m1)
            if (data["inputs"] != signed["inputs"] or prior["inputs"] != data["inputs"]
                    or artifacts != prior["pilot_artifacts"] or prior["plan"]["working_set_cap_bytes"] != pilot.CAP):
                raise ValueError("Pinned calibration or request inputs differ from the verified feasibility run")
            data["pilot_artifacts"] = artifacts
            runtime = RequestRuntime(config, journal)
            runtime.capabilities = original.capabilities
            if stage == "prepare":
                prepare(runtime, signed, prior)
            elif stage == "heldout":
                from .cpu_calibration_eval import evaluate_activation
                evaluate_activation(runtime, signed, prior)
            elif stage == "deploy-de":
                from .calibration_cache import PackCache
                from .cpu_calibration_finish import ablation, select_phase, step

                reference = draw["draw_reference"]["measurement"]
                text = runtime.verify_input(draw["draw"])
                runtime.verify_input(reference)
                if reference["raw_sha256"] != draw["draw"]["sha256"]:
                    raise ValueError("DE reference and calibration text do not match")
                data.update(draw=draw["draw"], draw_baseline=draw["draw_baseline"], draw_losses=loss)
                archived = {row["map_sha256"]: row["pack"] for row in draw["phase_attempts"].values() if "pack" in row}
                with step(journal, "phasecert_de_allocation_and_deployment"):
                    select_phase(runtime, signed, PackCache(runtime, signed), str(text), reference,
                                 first_proposal=proposal, archived_packs=archived)
                    first = next((row for row in data["phase_attempts"].values() if "quality" in row), None)
                with step(journal, "paired_memory_ablation"):
                    ablation(runtime, signed, first["pack"] if first else None, first["quality"] if first else None)
            else:
                from .cpu_calibration_eval import run_draw
                run_draw(runtime, signed, prior)
        state["status"] = "complete"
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
    parser.add_argument("stage", choices=("prepare", "draw", "heldout", "deploy-de"))
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return execute(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
