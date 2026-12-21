"""Run the approved PhaseCert-DE Night 1 supplementary experiment."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import disk_usage

import psutil
from filelock import FileLock

from . import ram_pilot as pilot
from .calibration_cache import PackCache, pack_identity
from .config import ROOT, load_config
from .cpu_feasibility import measure
from .cpu_extension_validation import native_panel, prepare, relative
from .cpu_prospective import BatchRuntime, NightGuard, SessionPause, draw_name, load_samples
from .cpu_prospective_analysis import OUT, recheck_draw
from .cpu_prospective_plan import BASE_RUNS, DISK_FLOOR, NIGHT_SECONDS, PLAN_PATH, RAM_FLOOR, RAW as ORIGINAL_RAW, manifest, verify_plan
from .cpu_study_validation import SPEC
from .m2_protocol import fingerprint, read, verify_inputs
from .m2_windows import PowerBlocked
from .manifest import now, sha256, write_json
from .pack import verify

NAME = "cpu-de-extension-v1"
RAW = ROOT/"runs/raw"/NAME
JOURNAL = manifest(NAME)
PROTOCOL = manifest(f"{NAME}-plan")
RESULTS = manifest(f"{NAME}-results")
EVIDENCE = ROOT/"runs/evidence"/f"{NAME}.md"
ARMS = ("penalty_only", "hard_verified")
MATCHED = ("2026121604", "2026121607")
TOLERANCE = 5_000_000
GPTQ_RAM = 8_500_000_000
OLD_VALIDATION = manifest("cpu-study-validation")
TINY_PATH = RAW/"extension.lock"
HISTORICAL = (
    PLAN_PATH, OUT, manifest("cpu-de-prospective"), manifest("cpu-de-prospective-samples"),
    OLD_VALIDATION, manifest("cpu-de-prospective-validation"), manifest("cpu-de-corrective-results"),
    manifest("cpu-gptq-validation"), manifest("cpu-gptq-packed-ov"), SPEC, pilot.SIGNOFF, pilot.PATH,
    ROOT/"runs/evidence/cpu-de-prospective.md", ROOT/"paper/draft.md",
)


def active_workers():
    workers = []
    own = psutil.Process()
    ancestors = {p.pid for p in own.parents()} | {own.pid}
    for proc in psutil.process_iter(("pid", "name", "cmdline")):
        if proc.pid in ancestors:
            continue
        name = (proc.info["name"] or "").lower()
        args = proc.info["cmdline"] or []
        tokens = ("phasecert.cpu_", "evaluate_cpu_gptq", "phasecert.cpu_extension")
        if name.startswith("llama-") or ("python" in name and any(
                token in arg for arg in args for token in tokens)):
            workers.append((proc.pid, name))
    return workers


def verify_archives(cases, plan, signed):
    artifacts = {}
    ablation = {}
    phase_rows = []
    paths = {}
    for seed, case in cases.items():
        path = manifest(draw_name(seed))
        raw = ORIGINAL_RAW/path.stem
        data = read(path)
        saved = recheck_draw(path, data, plan)
        if case != saved or not data.get("archive_finished"):
            raise ValueError(f"Closed prospective result differs for {seed}")
        paths[relative(path)] = sha256(path)
        ablation[seed] = {}
        for arm in ARMS:
            pack = data["competitive"][seed][arm]["pack"]
            if arm == "hard_verified":
                proposals = data["proposals"][seed][arm]
                first = next(p for p in proposals if len(set(p["allocation"].values())) > 1)
                if first["allocation"] != pack["unit_map"]:
                    raise ValueError(f"Encoded-only counterfactual differs for {seed}")
            row = {"seed": seed, "arm": arm, "sha256": pack["sha256"], "file_bytes": pack["total_file_bytes"],
                   "effective_bits": 8*sum(pack["unit_bytes"].values())/signed["eligible_weight_elements"],
                   "deployment": case["ablation"][arm]}
            add_archive(artifacts, pack, raw, signed)
            ablation[seed][arm] = row
        for method, row in case["observations"].items():
            pack = row["pack"]
            add_archive(artifacts, pack, raw, signed)
            phase_rows.append({"method": method, "seed": seed, "sha256": pack["sha256"],
                               "score": data["prospective_validation"][method]["score_path"]})
    if len({row["sha256"] for a in ablation.values() for row in a.values()}) != 14:
        raise ValueError("Expected 14 distinct competitive-ablation artifact hashes")
    return artifacts, ablation, phase_rows, paths


def add_archive(artifacts, pack, raw, signed):
    digest = pack["sha256"]
    if digest in artifacts:
        if artifacts[digest]["pack"]["unit_map"] != pack["unit_map"]:
            raise ValueError("Inconsistent allocation for shared packed SHA256")
        return
    key = pack["cache_key"]
    archived = raw/"artifact-archives"/f"{key}.json"
    cache = raw/"gguf-cache"/archived.name
    retained = [Path(pack["path"]), ORIGINAL_RAW.parent/"cpu-de-corrective"/"gguf-cache"/f"{key}.gguf"]
    candidate = next((path for path in retained if path.is_file()), None)
    if archived.is_file():
        proof = read(archived)
        if (proof["pack"] != pack or proof["equivalent"] is not True or proof["recipe_sha256"] != digest
                or proof["pack_receipt_sha256"] != sha256(cache)):
            raise ValueError(f"Byte-exact reconstruction proof failed: {digest}")
    elif candidate is None:
        raise ValueError(f"Neither artifact nor reconstruction proof exists: {digest}")
    if sum(pack["unit_bytes"].values()) <= 0 or fingerprint(pack["unit_map"]) != pack["map_sha256"]:
        raise ValueError("Archived tensor precision or map identity differs")
    artifacts[digest] = {"pack": pack, "retained": str(candidate) if candidate else None,
                         "proof": relative(archived) if archived.is_file() else None}


def preflight():
    plan = read(PLAN_PATH)
    verify_plan(plan)
    signed = read(pilot.SIGNOFF)
    samples = load_samples(plan, signed)
    analysis = read(OUT)
    if (analysis["protocol_sha256"] != sha256(PLAN_PATH)
            or set(samples) != set(analysis["draws"])
            or list(analysis["draws"]) != [str(seed) for batch in plan["batches"] for seed in batch]):
        raise ValueError("Closed prospective analysis has a different input or schedule")
    artifacts, ablation, panel, paths = verify_archives(analysis["draws"], plan, signed)
    fixed = read(pilot.PATH)["artifacts"]
    corrective = read(manifest("cpu-de-corrective-results"))
    for row in corrective["rows"]:
        if row["seed"] is not None:
            continue
        method = row["method"]
        if method == "gptq_cpu":
            continue
        pack = fixed[method]
        if any(v["gguf_sha256"] != pack["sha256"] for v in row["visits"]):
            raise ValueError("Fixed native baseline provenance differs")
        artifacts[pack["sha256"]] = {"pack": pack, "retained": pack["path"], "proof": None}
        panel.append({"method": method, "seed": None, "sha256": pack["sha256"], "score": row["quality"]["source"]})
    if len({row["sha256"] for row in panel}) != 12:
        raise ValueError("Expected 12 unique native expanded-panel identities")
    blocked = {w for row in samples.values() for w in row["windows"]}
    for name in BASE_RUNS:
        row = read(manifest(name))["draw"]
        blocked.update(row["windows"] + row["old_windows"])
    return signed, artifacts, ablation, panel, blocked, {
        **{relative(path): sha256(path) for path in HISTORICAL}, **paths}


def materialize(runtime, cache, artifact):
    old = artifact["pack"]
    key = old.get("cache_key")
    if artifact["retained"]:
        value = {**old, "path": artifact["retained"]}
    else:
        if disk_usage(ROOT).free < DISK_FLOOR + 2*old["total_file_bytes"]:
            raise SessionPause("Cannot reconstruct while preserving the four-GB scratch reserve")
        runtime.manifest.guard.admit()
        identity = pack_identity(runtime.config, runtime.manifest.data["inputs"], old["unit_map"])
        if fingerprint(identity) != key or not artifact["proof"]:
            raise ValueError("Local quantizer identity differs from the archived recipe")
        building = cache.stable_path(key).with_suffix(".building")
        if building.is_file():
            building.unlink()  # This extension's incomplete reconstruction, protected by the run lock.
        value, source = cache.obtain(old["unit_map"], expected=old)
        if source["origin"] not in {"verified file hit", "byte-verified uniform tensor ranges"}:
            raise ValueError("Unexpected reconstruction source")
    path = runtime.verify_input(value)
    if path.stat().st_size != old.get("total_file_bytes", path.stat().st_size):
        raise ValueError("The actual pack size differs from archived evidence")
    if "unit_map" in old:
        model = runtime.verify_input(runtime.config["model"])
        inventory = verify(path, model, old["unit_map"], runtime.config)
        if any(inventory[k] != old[k] for k in inventory):
            raise ValueError("Archive readback differs from its frozen precision map or byte inventory")
    return value


def evict(cache, artifact, value):
    if artifact["proof"] and not artifact["retained"] and Path(value["path"]).is_file():
        cache.evict_profile(value)


def matches(runtime, cache, ablation, artifacts, q5):
    for index, seed in enumerate(MATCHED):
        mixed_hash = ablation[seed]["hard_verified"]["sha256"]
        mixed = materialize(runtime, cache, artifacts[mixed_hash])
        base = materialize(runtime, cache, artifacts[q5])
        order = ("mixed", "q5_k", "q5_k", "mixed") if index == 0 else ("q5_k", "mixed", "mixed", "q5_k")
        for position, method in enumerate(order, 1):
            label = f"q5-{seed}-{position}-{method}"
            if label not in runtime.manifest.data["visits"]:
                measure(runtime, label, mixed if method == "mixed" else base)
        evict(cache, artifacts[mixed_hash], mixed)


def freeze(guard, artifacts, ablation, panel, supplement, sources, deadline):
    definition = {
        "schema": 1, "deadline_utc": deadline.isoformat(), "source_sha256": sources,
        "protocol_code": {relative(p): sha256(p) for p in (Path(__file__),
                          *Path(__file__).parent.glob("cpu_extension_*.py"),
                          ROOT/"tools/cpu_extension_gptq_worker.py")},
        "working_set_cap_bytes": pilot.CAP, "q5_tolerance_bytes": TOLERANCE,
        "q5_orders": {MATCHED[0]: ["mixed", "q5_k", "q5_k", "mixed"],
                      MATCHED[1]: ["q5_k", "mixed", "mixed", "q5_k"]},
        "working_set": "Windows OS lifetime peak, including loading; every matched visit must fit",
        "resource_gates": {"native_ram": RAM_FLOOR, "gptq_ram": GPTQ_RAM, "disk_reserve": DISK_FLOOR},
        "artifact_sources": {h: {"proof": a["proof"], "proof_sha256": sha256(ROOT/a["proof"]) if a["proof"] else None,
                                 "retained": a["retained"], "pack": a["pack"]} for h, a in artifacts.items()},
        "ablation": {k: {arm: row["sha256"] for arm, row in v.items()} for k, v in ablation.items()},
        "comparison_panel": panel, "expanded_inputs_sha256": sha256(RAW/"validation"/"inputs.json"),
        "expanded_validation": supplement,
        "scoring": {"native": "pinned llama-perplexity; exact original 512-token scoring procedure",
                    "ppl": "exp(total NLL/scored tokens); native NLL derived from printed PPL",
                    "accuracy": "sum correct / sum evaluated",
                    "intervals": "span log-PPL t intervals; item Wilson intervals; paired t intervals for draw contrasts"},
        "statistics": {"draw_pairs": list(ablation), "exploratory_quality_holm_family": list(supplement["datasets"]),
                       "exploratory_throughput_holm_family": ["short", "long"],
                       "tests": "exact paired signed-rank with midranks and exact zeros omitted",
                       "q5": "descriptive only", "expanded": "descriptive with item/span uncertainty",
                       "missing": "preserve missing coverage; no imputation; test only when all seven pairs are verified"},
        "recovery": "Recover completed raw/checkpoint evidence first. At most one invalid retry per logical slot. "
                    "Keep invalid attempts. Do not replay valid measurements. No new deployment decision for archived models.",
    }
    if PROTOCOL.is_file():
        if read(PROTOCOL) != definition:
            raise ValueError("Extension protocol differs from the frozen run")
    else:
        guard.check()
        write_json(PROTOCOL, definition)
    return definition


def run():
    from .cpu_extension_gptq import gptq_stage
    from .cpu_extension_report import publish

    if workers := active_workers():
        raise SessionPause(f"Existing experimental processes: {workers}")
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(TINY_PATH), timeout=0):
        state_path = RAW/"session.json"
        state = read(state_path) if state_path.is_file() else {
            "opened_at": now(), "deadline_utc": (datetime.now(timezone.utc)+timedelta(seconds=NIGHT_SECONDS)).isoformat(),
            "attempts": []}
        deadline = datetime.fromisoformat(state["deadline_utc"])
        state["attempts"].append({"started_at": now()})
        attempt = state["attempts"][-1]
        write_json(state_path, state)
        guard = NightGuard(deadline)
        blocked_reason = None
        initialized = False
        try:
            with guard:
                guard.admit()
                signed, artifacts, ablation, panel, blocked, sources = preflight()
                config = load_config()
                journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                             name=NAME, raw=RAW, path=JOURNAL,
                                             plan={"working_set_cap_bytes": pilot.CAP, "deadline_utc": state["deadline_utc"]})
                journal.guard = guard
                runtime = BatchRuntime(config, journal)
                verify_inputs(runtime)
                if journal.data["inputs"] != signed["inputs"]:
                    raise ValueError("Live native model or CPU runtime differs from the signed study")
                blocks = BatchRuntime(signed["config"], journal)
                blocks.capabilities = runtime.capabilities
                blocks._verified_inputs = runtime._verified_inputs
                cache = PackCache(blocks, signed)
                supplement = prepare(runtime, RAW/"validation", blocked)
                freeze(guard, artifacts, ablation, panel, supplement, sources, deadline)
                initialized = True
                old_panel = read(SPEC)
                tokenizer = read(OLD_VALIDATION)
                for seed, pair in ablation.items():
                    for arm, row in pair.items():
                        h = row["sha256"]
                        data = native_panel(runtime, artifacts[h]["pack"], old_panel, tokenizer, verify_only=True)
                        if not all(all(rows) for rows in data.values()):
                            packed = materialize(blocks, cache, artifacts[h])
                            print(f"Scoring exact ablation artifact {seed} {arm} {h[:12]}", flush=True)
                            native_panel(runtime, packed, old_panel, tokenizer)
                            if not (seed in MATCHED and arm == "hard_verified"):
                                evict(cache, artifacts[h], packed)
                q5 = next(row["sha256"] for row in panel if row["method"] == "q5_k")
                matches(runtime, cache, ablation, artifacts, q5)
                for index in (1, 2):
                    gptq_stage(guard, f"deployment-{index}", supplement)
                for artifact_hash in dict.fromkeys(row["sha256"] for row in panel):
                    info = artifacts[artifact_hash]
                    pieces = native_panel(runtime, info["pack"], supplement, journal.data, verify_only=True)
                    if not all(all(rows) for rows in pieces.values()):
                        packed = materialize(blocks, cache, info)
                        print(f"Scoring added validation for {artifact_hash[:12]}", flush=True)
                        native_panel(runtime, packed, supplement, journal.data)
                        evict(cache, info, packed)
                for task in supplement["datasets"]:
                    gptq_stage(guard, task, supplement)
        except (SessionPause, PowerBlocked) as exc:
            blocked_reason = str(exc)
            print(f"Paused: {blocked_reason}", flush=True)
        finally:
            attempt.update(finished_at=now(), resource_observations=guard.record, pause_reason=blocked_reason,
                           free_bytes=disk_usage(ROOT).free)
            write_json(state_path, state)
            if initialized:
                publish()


def main():
    from .cpu_extension_report import publish

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify", "report"))
    args = parser.parse_args()
    if args.mode == "run":
        run()
    elif args.mode == "verify":
        publish(verify_only=True)
    else:
        publish()


if __name__ == "__main__":
    main()
