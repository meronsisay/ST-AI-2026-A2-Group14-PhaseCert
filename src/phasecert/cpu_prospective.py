"""Preflight, resume and archive the fixed prospective PhaseCert-DE experiment."""

import argparse
import hashlib
from datetime import datetime, timedelta, timezone
from shutil import disk_usage
from time import perf_counter

import psutil
from filelock import FileLock

from . import ram_pilot as pilot
from .calibration_cache import COPY_BYTES, PackCache
from .config import ROOT, load_config
from .cpu_calibration import PLAN as TRAIN, prepare, prepare_sample
from .cpu_calibration_eval import losses
from .cpu_calibration_finish import run_activation, select_phase, step
from .cpu_corrective import run_ablation, run_matched, validate_file
from .cpu_corrective_report import competitive, metric_values, native_visit
from .cpu_de_final import verified_visit, verify_selection_budget
from .cpu_de_study import exact_reference, problem_for, verify_row
from .cpu_prospective_plan import (DISK_FLOOR, NAME, NIGHT_SECONDS, PLAN_PATH, RAM_FLOOR,
                                   RAW, STOP_BUFFER, freeze, manifest, verify_plan)
from .cpu_study_batch import shared_profiles
from .cpu_study_validation import OUTPUT, SPEC, evaluate
from .discrete_de import ARMS, optimize
from .m2_protocol import check_command, fingerprint, read, verify_inputs
from .m2_windows import Awake
from .m3_stream import RequestRuntime
from .manifest import now, sha256, write_json
from .runtime import Runtime

PREFLIGHT = manifest(f"{NAME}-samples")
STATE = manifest(NAME)


class SessionPause(Exception):
    """A resource or session gate prevented a new command from starting."""


class NightGuard(Awake):
    def __init__(self, deadline):
        super().__init__()
        self.deadline = deadline

    def check(self):
        super().check()
        if datetime.now(timezone.utc) >= self.deadline:
            raise SessionPause("The frozen eight-hour night deadline has been reached")

    def admit(self):
        self.check()
        if datetime.now(timezone.utc)+timedelta(seconds=STOP_BUFFER) >= self.deadline:
            raise SessionPause("Night admission closed. Resume in the next authorized night.")
        free = disk_usage(ROOT).free
        available = psutil.virtual_memory().available
        self.record["minimum_free_bytes_at_admission"] = min(free, self.record.get("minimum_free_bytes_at_admission", free))
        self.record["minimum_available_ram_at_admission"] = min(available, self.record.get("minimum_available_ram_at_admission", available))
        if free < DISK_FLOOR or available < RAM_FLOOR:
            raise SessionPause("Less than 4 GB scratch reserve or 3 GB available physical RAM")


class BatchRuntime(RequestRuntime):
    def run(self, *args, **kwargs):
        self.manifest.guard.admit()
        return super().run(*args, **kwargs)

    def run_server(self, *args, **kwargs):
        self.manifest.guard.admit()
        return super().run_server(*args, **kwargs)


def session(state, number, stamp):
    nights = state.setdefault("nights", {})
    key = str(number)
    if int(max(nights, key=int, default="0")) > number or (number > 1 and str(number-1) not in nights):
        raise ValueError("Use the current night or the next night in the frozen schedule")
    if key not in nights:
        nights[key] = {"opened_at": stamp.isoformat(),
                       "deadline": (stamp+timedelta(seconds=NIGHT_SECONDS)).isoformat(), "attempts": []}
    return nights[key]


def draw_name(seed):
    return f"{NAME}-seed-{seed}"


def draw_plan(plan, seed, index):
    signed = read(pilot.SIGNOFF)
    a, b = ("phasecert_de", "activation") if index % 2 == 0 else ("activation", "phasecert_de")
    first = ["penalty_only", "hard_verified"] if index % 2 == 0 else ["hard_verified", "penalty_only"]
    return {**TRAIN, "seed": seed, "plan_sha256": sha256(PLAN_PATH),
            "packed_cap_bytes": signed["frozen_targets"]["packed_file_bytes_cap"],
            "budget_reductions_bytes": signed["plan"]["packed_budget_reductions_bytes"][1:],
            "de_seed": plan["phase_selection_seed"], "working_set_cap_bytes": plan["working_set_cap_bytes"],
            "ablation": {**plan["ablation"], "final_order": {str(seed): first}},
            "training_proxy": plan["training_proxy"],
            "matched": {"order": [{"seed": seed, "method": method, "visit": f"match-{seed}-{i}-{method}"}
                                  for i, method in enumerate((a,b,b,a), 1)]}}


def journal_for(name, config, signed, plan, guard, bootstrap=None, *, pending_fields=()):
    journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                 name=name, raw=RAW/name, path=manifest(name), plan=plan,
                                 pending_fields=pending_fields)
    journal.guard = guard
    if bootstrap:
        if journal.data.setdefault("inputs", bootstrap.manifest.data["inputs"]) != signed["inputs"]:
            raise ValueError("The pinned runtime, checkpoint or TRAIN sources differ")
        journal.data["runtime_capabilities"] = bootstrap.capabilities
        journal.save()
    return journal


def bootstrap(plan, signed, guard, *, tokenizer_only=False):
    config = load_config()
    suffix = "tokenizer" if tokenizer_only else "environment"
    journal = journal_for(f"{NAME}-{suffix}", config, signed, {"plan_sha256": sha256(PLAN_PATH)}, guard)
    runtime = Runtime(config, journal) if tokenizer_only else BatchRuntime(config, journal)
    live = [proc.info["name"] for proc in psutil.process_iter(("name",))
            if (proc.info["name"] or "").lower().startswith("llama-")]
    if live:
        raise SessionPause("A llama.cpp process is already active. Wait for it to finish before launching another stage.")
    verify_inputs(runtime)
    if journal.data["inputs"] != signed["inputs"] or journal.data["config"]["threads"] != 8:
        raise ValueError("Fresh environment differs from the signed CPU protocol")
    return runtime


def runtime_for(plan, signed, seed, index, guard, env, *, preflight=False):
    name = draw_name(seed)
    journal = journal_for(name, load_config(ROOT / "configs/phasecert.blocks.json"), signed,
                          draw_plan(plan, seed, index), guard, env,
                          pending_fields=() if preflight else ("phase_selection",))
    runtime = Runtime(journal.data["config"], journal) if preflight else BatchRuntime(journal.data["config"], journal)
    runtime.capabilities = env.capabilities
    runtime._verified_inputs = env._verified_inputs
    return runtime


def check_sample_set(plan, samples, signed, *, raw=False):
    expected = {str(row["seed"]): row for row in plan["calibration"]["draws"]}
    validation = {h for dataset in read(SPEC)["datasets"].values() for span in dataset.get("spans", [])
                  for h in span["window_sha256"]}
    historical = set()
    from .cpu_prospective_plan import BASE_RUNS

    for name in BASE_RUNS:
        draw = read(manifest(name))["draw"]
        historical.update(draw["old_windows"] + draw["windows"])
    used = validation | historical
    if set(samples) != set(expected):
        raise ValueError("Prospective sample receipt is incomplete")
    for seed, row in samples.items():
        windows = set(row["windows"])
        if (any(row[key] != value for key, value in expected[seed].items())
                or len(windows) != TRAIN["chunks"] or windows & used):
            raise ValueError(f"Frozen TRAIN provenance or token-window overlap at seed {seed}")
        used.update(windows)
        if raw:
            import json

            journal = read(manifest(draw_name(seed)))
            command = journal["commands"][row["token_command_id"]]
            stdout, _ = check_command(command)
            ids = json.loads(stdout)
            n = TRAIN["context"]
            if (journal["inputs"] != signed["inputs"] or journal["draw"] != row
                    or sha256(ROOT / row["path"]) != row["sha256"]
                    or [fingerprint(ids[i:i+n]) for i in range(0, TRAIN["chunks"]*n, n)] != row["windows"]):
                raise ValueError("Tokenizer preflight receipt or sampled bytes changed")


def sample_preflight(plan):
    signed = read(pilot.SIGNOFF)
    if PREFLIGHT.exists():
        return load_samples(plan, signed)
    samples = {}
    with Awake() as guard:
        env = bootstrap(plan, signed, guard, tokenizer_only=True)
        for i, row in enumerate(plan["calibration"]["draws"]):
            runtime = runtime_for(plan, signed, row["seed"], i, guard, env, preflight=True)
            sample, *_ = prepare_sample(runtime, signed, seed=row["seed"])
            samples[str(row["seed"])] = sample
    check_sample_set(plan, samples, signed, raw=True)
    write_json(PREFLIGHT, {"protocol_sha256": sha256(PLAN_PATH), "samples": samples, "verified_at": now()})
    print(f"Verified all {len(samples)} fresh TRAIN token windows sets. Only tokenizer and runtime help ran.")
    return samples


def load_samples(plan, signed):
    receipt = read(PREFLIGHT)
    if receipt["protocol_sha256"] != sha256(PLAN_PATH):
        raise ValueError("Tokenizer receipt belongs to a different prospective protocol")
    check_sample_set(plan, receipt["samples"], signed, raw=True)
    return receipt["samples"]


def optimizer_study(runtime, signed, plan):
    journal, data = runtime.manifest, runtime.manifest.data
    protocol = plan["optimizer_plan"]
    loss = data["draw_losses"]
    problem = problem_for(signed, loss, protocol["packed_cap_bytes"])
    path = journal.raw / "optimizer"
    path.mkdir(exist_ok=True)
    reference_path = path / "milp.json"
    identity = fingerprint({"plan": data["plan"]["plan_sha256"], "losses": loss, "draw": data["draw"]["sha256"]})
    if not reference_path.exists():
        journal.guard.admit()
        write_json(reference_path, {"identity": identity, "reference": exact_reference(signed, problem, loss)})
    stored = read(reference_path)
    if stored["identity"] != identity:
        raise ValueError("Exact reference belongs to a different calibration table")
    reference = stored["reference"]
    for seed in protocol["optimizer_seeds"]:
        for arm in ARMS:
            row_path = path / f"{seed:02}-{arm}.json"
            if row_path.exists():
                saved = read(row_path)
                if saved["identity"] != identity:
                    raise ValueError("Nested optimizer trace belongs to a different draw")
                row = saved["run"]
            else:
                journal.guard.check()
                before = perf_counter()
                row = optimize(problem, seed, arm=arm, population=protocol["population"],
                               generations=protocol["generations"])
                if row is None:
                    raise ValueError("The frozen optimizer study problem is infeasible")
                row.update(seconds=perf_counter()-before, map_sha256=fingerprint(row["allocation"]),
                           objective_gap=row["objective"]-reference["objective"])
                verify_row(row, problem, reference, arm, seed)
                write_json(row_path, {"identity": identity, "run": row})
            verify_row(row, problem, reference, arm, seed)
    return {"path": path.relative_to(ROOT).as_posix(), "identity": identity,
            "milp_sha256": sha256(reference_path),
            "traces_sha256": {p.name: sha256(p) for p in sorted(path.glob("??-*.json"))}}


def archive_candidates(cache):
    """Evict only new owned GGUFs whose exact bytes can be rebuilt from uniform tensor ranges."""
    archive = cache.journal.raw / "artifact-archives"
    archive.mkdir(exist_ok=True)
    for receipt in sorted(cache.directory.glob("*.json")):
        pack = read(receipt)["pack"]
        path = cache.stable_path(pack["cache_key"])
        if not path.is_file():
            continue
        dest = archive / receipt.name
        if not dest.exists():
            cache.journal.guard.check()
            cache.runtime.verify_input(pack)
            header, ranges, size = cache.recipe(pack["unit_map"])
            checksum = hashlib.sha256(header)
            for fmt, offset, count in ranges:
                with cache.paths[fmt].open("rb") as stream:
                    stream.seek(offset)
                    while count:
                        block = stream.read(min(COPY_BYTES, count))
                        if not block:
                            raise ValueError("Source range for candidate reassembly ended early")
                        checksum.update(block)
                        count -= len(block)
            equivalent = checksum.hexdigest() == pack["sha256"] and size == pack["total_file_bytes"]
            write_json(dest, {"policy": "archive historical measurements; revalidate memory for an eligible handoff",
                              "pack_receipt_sha256": sha256(receipt), "pack": pack,
                              "recipe_sha256": checksum.hexdigest(), "equivalent": equivalent})
        saved = read(dest)
        if saved["pack_receipt_sha256"] != sha256(receipt) or saved["pack"] != pack:
            raise ValueError("Candidate archival receipt differs from its cache entry")
        if saved["equivalent"]:
            cache.runtime.verify_input(pack)
            cache.evict_profile(pack)


def matched_rows(runtime, artifacts, quality, archive):
    journal, data = runtime.manifest, runtime.manifest.data
    rows = {}
    for method, pack in artifacts.items():
        required = [item["visit"] for item in data["plan"]["matched"]["order"] if item["method"] == method]
        visits = [native_visit(data, label, pack, archive=archive, raw_root=journal.raw)
                  for label in required] if pack else []
        rows[method] = {"pack": pack, "quality": quality.get(method), "visits": visits,
                        "deployment": metric_values(visits), "return_status": "measured" if pack else "no eligible output"}
    return rows


def finish_draw(runtime, signed, plan, prior, evaluation, archive):
    journal, data = runtime.manifest, runtime.manifest.data
    cache = PackCache(runtime, signed)
    if "archived_result" in data:
        archive_candidates(cache)
        return
    guard = journal.guard
    guard.admit()
    reference = data["draw_reference"]["measurement"]
    text = str(runtime.verify_input(data["draw"]))
    runtime.verify_input(reference)
    with step(journal, "nested_optimizer"):
        data["optimizer_receipt"] = optimizer_study(runtime, signed, plan)
        journal.save()
    with step(journal, "phase_selection"):
        phase, _ = select_phase(runtime, signed, cache, text, reference)
        selected_label = data["phase_selection"]
        if phase:
            verify_selection_budget(data, data["phase_attempts"][selected_label], signed)
            validate_file(runtime, phase)
            if verified_visit(data, archive, selected_label, phase, raw_root=journal.raw)["status"] != "completed within cap":
                raise ValueError("Raw PhaseCert selection did not certify the frozen working-set cap")
    with step(journal, "activation"):
        run_activation(runtime, signed, prior, cache, text, reference, measure_visit=False)
    seed = data["draw"]["seed"]
    artifacts = {"phasecert_de": phase, "activation": data["activation_pack"]}
    candidates = [(None, None, None, None, pack, None) for pack in artifacts.values()]
    with step(journal, "competitive_ablation"):
        run_ablation(runtime, signed, candidates, {seed: data}, guard.admit, cache=cache, archive=archive)
        hard = data["competitive"][str(seed)]["hard_verified"]
        if "pack" in hard:
            screen = hard["screening"][-1]
            slot = data["plan"]["ablation"]["optimizer_seeds"].index(hard["candidate"]["seed"])
            validate_file(runtime, hard["pack"])
            if (screen["pack"] != hard["pack"] or screen["rejected"]
                    or hard["pack"]["total_file_bytes"] > data["plan"]["ablation"]["hard_file_caps"][slot]
                    or verified_visit(data, archive, screen["visit"], hard["pack"],
                                      raw_root=journal.raw)["status"] != "completed within cap"):
                raise ValueError("Hard ablation selection did not revalidate")
    with step(journal, "matched_deployment"):
        run_matched(runtime, [(method, seed, None, None, pack, None)
                              for method, pack in artifacts.items()], guard.admit)
    quality = {}
    historical = read(manifest("cpu-study-validation")), OUTPUT
    with step(journal, "frozen_validation"):
        for method, pack in artifacts.items():
            if pack is not None:
                saved = evaluate(evaluation, {"path": pack["path"], "sha256": pack["sha256"]},
                                 output_dir=evaluation.manifest.raw, archived=historical)
                quality[method] = {task: v["ppl" if "ppl" in v else "accuracy"] for task, v in saved["results"].items()}
                data.setdefault("prospective_validation", {})[method] = {
                    "artifact_sha256": pack["sha256"], "metrics": quality[method],
                    "score_path": (evaluation.manifest.raw / f"{pack['sha256']}-scores.json").relative_to(ROOT).as_posix(),
                    "score_receipts": {task: [{**{k: r[k] for k in ("evaluation_key", "command_id", "cache_receipt")},
                                                "receipt_sha256": sha256(ROOT / r["cache_receipt"])}
                                              for r in v["receipts"]] for task, v in saved["results"].items()}}
                journal.save()
    matched = matched_rows(runtime, artifacts, quality, archive)
    ablation = competitive(data, archive=archive, raw_root=journal.raw)["pairs"][str(seed)]
    first_hard = data["proposals"][str(seed)]["hard_verified"][0]
    case = data["competitive"][str(seed)]
    initial_hard_screen = next((row["visit"] for row in case["hard_verified"]["screening"]
                                if row["map"] == fingerprint(first_hard["allocation"])), None)
    result = {"seed": seed, "observations": matched, "ablation": ablation, "optimizer": data["optimizer_receipt"],
              "selection_receipt": selected_label, "status": "archived observed outcomes; no eligible handoff",
              "initial_hard_proposal": {"map": fingerprint(first_hard["allocation"]), "observed_visit": initial_hard_screen,
                                        "uniform_diagnostic": len(set(first_hard["allocation"].values())) <= 1},
              "unverified_penalty_observations": [row.get("receipt") for row in ablation["penalty_only"]["visits"]],
              "ablation_encoded_repair_moves": {
                  arm: sum(row["repair_steps"] for row in data["proposals"][str(seed)][arm])
                  for arm in ("penalty_only", "hard_verified")}}
    data.update(archived_result=result, phase_selection=None)
    journal.save()
    archive_candidates(cache)


def run_batches(plan, samples, signed, guard, through, *, recover_standby):
    env = bootstrap(plan, signed, guard)
    evaluation_journal = journal_for(f"{NAME}-validation", load_config(), signed,
                                     {"plan_sha256": sha256(PLAN_PATH), "evaluator": "existing frozen validation"},
                                     guard, env)
    evaluation = BatchRuntime(evaluation_journal.data["config"], evaluation_journal)
    evaluation._verified_inputs = env._verified_inputs
    prior = read(manifest("cpu-feasibility"))
    order = [row["seed"] for row in plan["calibration"]["draws"]]
    for batch in plan["batches"][:through]:
        paths = [manifest(draw_name(seed)) for seed in batch]
        archived = [read(path).get("archived_result") for path in paths]
        if all(archived) and all(read(path).get("archive_finished") for path in paths):
            continue
        guard.admit()
        runtimes = [runtime_for(plan, signed, seed, order.index(seed), guard, env) for seed in batch]
        if not all(rt.manifest.data.get("profiles_complete") for rt in runtimes):
            for runtime in runtimes:
                seed = runtime.manifest.data["plan"]["seed"]
                with step(runtime.manifest, "prepare_calibration"):
                    prepare(runtime, signed, prior, seed=seed, frozen_sample=samples[str(seed)])
            cache = PackCache(runtimes[0], signed)
            contexts = shared_profiles(signed, runtimes, cache, recover_standby=recover_standby,
                                       before_materialize=guard.admit)
            for runtime, scores, _, _ in contexts:
                data = runtime.manifest.data
                if scores.keys() != signed["profiles"].keys():
                    raise ValueError("The shared profile batch is incomplete")
                base = data["draw_baseline"]["measurement"]["metrics"]["mean_kl"]["mean"]
                data["draw_losses"] = losses({key: value["measurement"]["metrics"]["mean_kl"]["mean"]
                                              for key, value in scores.items()}, base, runtime.config["units"])
                data["profiles_complete"] = fingerprint({"profiles": scores, "losses": data["draw_losses"]})
                runtime.manifest.save()
        for runtime, archive in zip(runtimes, paths, strict=True):
            data = runtime.manifest.data
            if data.get("archive_finished"):
                continue
            if data["profiles_complete"] != fingerprint({"profiles": data["draw_profiles"], "losses": data["draw_losses"]}):
                raise ValueError("Saved calibration sensitivities differ from their completed batch")
            finish_draw(runtime, signed, plan, prior, evaluation, archive)
            data["archive_finished"] = now()
            runtime.manifest.save()


def run_night(plan, night, recover_standby):
    signed = read(pilot.SIGNOFF)
    samples = load_samples(plan, signed)
    identity = {"plan_sha256": sha256(PLAN_PATH), "samples_sha256": sha256(PREFLIGHT)}
    state = read(STATE) if STATE.exists() else {"identity": identity}
    if state["identity"] != identity:
        raise ValueError("Cannot resume under different prospective inputs")
    stamp = datetime.now(timezone.utc)
    window = session(state, night, stamp)
    deadline = datetime.fromisoformat(window["deadline"])
    guard = NightGuard(deadline)
    record = {"started_at": stamp.isoformat(), "status": "running", "wakefulness": guard.record}
    window["attempts"].append(record)
    write_json(STATE, state)
    started = perf_counter()
    try:
        with guard:
            guard.admit()
            run_batches(plan, samples, signed, guard, night, recover_standby=recover_standby)
        record["status"] = "scheduled batches complete"
    except SessionPause as error:
        record.update(status="paused", reason=str(error))
        print(error, flush=True)
    except BaseException as error:
        record.update(status="interrupted", reason=str(error) or type(error).__name__)
        raise
    finally:
        record.update(finished_at=now(), wall_seconds=perf_counter()-started)
        write_json(STATE, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "preflight", "dry-run", "run", "analyze"))
    parser.add_argument("--night", choices=(1,2,3), type=int)
    parser.add_argument("--recover-standby", action="store_true")
    args = parser.parse_args()
    if (args.mode == "run") != bool(args.night) or (args.recover_standby and args.mode != "run"):
        parser.error("Use --night and optional --recover-standby only with run")
    if args.mode == "freeze":
        RAW.mkdir(parents=True, exist_ok=True)
        with FileLock(str(RAW/"runner.lock"), timeout=0):
            freeze()
        return
    plan = read(PLAN_PATH)
    verify_plan(plan)
    if args.mode == "dry-run":
        if PREFLIGHT.exists():
            load_samples(plan, read(pilot.SIGNOFF))
        space = disk_usage(ROOT).free
        design = plan["budget"]["designs"][str(len(plan["calibration"]["draws"]))]
        print(f"Free bytes {space:,}; planning peak plus reserve {design['peak_extra_bytes']+DISK_FLOOR:,}.")
        for number, batch in enumerate(plan["batches"], 1):
            print(f"Night {number}: {batch}")
        print("Verified plan hashes and any existing tokenizer receipts without an inference launch.")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"runner.lock"), timeout=0):
        if args.mode == "preflight":
            sample_preflight(plan)
        elif args.mode == "run":
            run_night(plan, args.night, args.recover_standby)
        else:
            from .cpu_prospective_analysis import publish
            publish(plan)


if __name__ == "__main__":
    main()

