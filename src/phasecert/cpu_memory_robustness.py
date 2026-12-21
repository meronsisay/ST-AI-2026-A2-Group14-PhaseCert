"""Repeat deployment of the competitive ablation's previously accepted packs."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random
from time import perf_counter

from filelock import FileLock

from . import ram_pilot as pilot
from .calibration_cache import PackCache, pack_identity
from .config import ROOT, load_config
from .cpu_budget_protocol import CAPS, BudgetJournal, accepted, measure, verify_visit
from .cpu_budget_report import check_pack, replay_screen
from .cpu_budget_study import PLAN as BUDGET_PLAN, RESULTS as BUDGET_RESULTS, cap_path, cap_raw
from .cpu_corrective_report import native_visit
from .cpu_extension import active_workers
from .cpu_extension_validation import relative
from .cpu_final_extension import machine
from .cpu_prospective import BatchRuntime, NightGuard, SessionPause, draw_name
from .cpu_prospective_plan import DISK_FLOOR, RAM_FLOOR, RAW as PROSPECTIVE_RAW, manifest
from .m2_protocol import fingerprint, read, verify_inputs
from .m2_windows import PowerBlocked
from .m3_stream import MEASUREMENT
from .manifest import now, sha256, write_json
from .pack import verify as verify_tensors

NAME = "cpu-de-memory-robustness-v1"
RAW = ROOT / "runs/raw" / NAME
PLAN = manifest(f"{NAME}-plan")
SESSION = RAW / "session.json"
RESULTS = manifest(f"{NAME}-results")
VERIFICATION = manifest(f"{NAME}-verification")
EVIDENCE = ROOT / "runs/evidence" / f"{NAME}.md"
FIGURE = EVIDENCE.with_suffix(".svg")
SEEDS = tuple(map(str, (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)))
REPEATS = 3
ORDER_SEED = 2026121903
MAX_SECONDS = 3*3600


def journal_path(cap):
    return manifest(f"{NAME}-{cap//1_000_000}")


def cap_directory(cap):
    return RAW / str(cap//1_000_000)


def closed_inputs():
    """Check the completed studies through their existing summary and receipt hashes."""
    q5_audit = manifest("cpu-de-q5-surrogate-audit-v1-results")
    q5_plan = manifest("cpu-de-q5-surrogate-audit-v1-plan")
    q5_verification = manifest("cpu-de-q5-surrogate-audit-v1-verification")
    q5_evidence = ROOT/"runs/evidence/cpu-de-q5-surrogate-audit-v1.md"
    verification = read(q5_verification)
    audit = read(q5_audit)
    if (verification["results_sha256"] != sha256(q5_audit) or verification["plan_sha256"] != sha256(q5_plan)
            or verification["evidence_sha256"] != sha256(q5_evidence)
            or verification["traces_checked"] != 420 or verification["certified_milps_recomputed"] != 42
            or any(sha256(ROOT/path) != digest for path, digest in verification["raw_trace_sha256"].items())
            or any(sha256(ROOT/path) != digest for path, digest in read(q5_plan)["source_sha256"].items())
            or audit["totals"]["serialized"]["exact_hits"] != 190
            or audit["totals"]["resident_derived"]["exact_hits"] != 210
            or sum(x["q5_primary_optimal"] and x["primary_unique"] for x in audit["cases"]["serialized"].values()) != 7
            or sum(x["mixed_primary_optimal"] for x in audit["cases"]["resident_derived"].values()) != 2):
        raise ValueError("Experiment 2B or its reproducibility receipts changed")
    gptq = read(manifest("cpu-gptq-completion-v1-results"))
    q5 = read(manifest("cpu-de-q5-matched-v1-results"))
    final = read(manifest("cpu-de-final-supplement-v1-results"))
    if (gptq["outstanding_stages"] or len(gptq["vendor"]["expanded"]) != 5
            or gptq["rows"]["gptq_cpu"]["compatible_visits"] != 3
            or any(x != "uniform Q5_K return" for x in q5["outcomes"].values())
            or {s for s, x in q5["historical"].items() if x["matched"]} != {"2026121604", "2026121607"}
            or final["prospective_integrity"] != {"draws": 7, "sensitivity_profiles": 588, "optimizer_runs": 840}):
        raise ValueError("Closed Experiment 1, Experiment 2, or the prospective study differs")
    return verification["raw_trace_sha256"]


def historical_case(cap, seed, arm, declared, scoped_data, budget_plan):
    if cap == pilot.CAP:
        path = manifest(draw_name(seed))
        data = read(path)
        directory = PROSPECTIVE_RAW / path.stem
        hard = data["competitive"][seed]["hard_verified"]
        pack, candidate = hard["pack"], hard["candidate"]
        visits = [native_visit(data, visit, pack, archive=path, raw_root=directory) for visit in hard["visits"]]
        screened = [native_visit(data, item["visit"], item["pack"], archive=path, raw_root=directory)
                    for item in hard["screening"]]
        slot = int(hard["screening"][-1]["visit"].rsplit("-", 1)[-1])
        recipe = directory / "gguf-cache" / f"{pack['cache_key']}.json"
        proof = directory / "artifact-archives" / recipe.name
        if not (proof.is_file() and read(proof)["equivalent"] and read(proof)["recipe_sha256"] == pack["sha256"]
                and read(proof)["pack_receipt_sha256"] == sha256(recipe)):
            raise ValueError(f"Historical byte-exact reconstruction proof differs for {seed}")
        fallback = "uniform first slot skipped" if declared["uniform_skips"] else "first proposal accepted"
    else:
        path = cap_path(cap)
        directory = cap_raw(cap)
        case = scoped_data["cases"][seed]
        hard = case["visits"]["hard_verified"]
        candidate = case["final"]["hard_verified"]
        pack = case["artifacts"][hard[0]]["pack"]
        check_pack(cap, pack, candidate["allocation"], candidate["encoded_bytes"])
        labels = hard + [row["visit"] for row in case["screening"] if "visit" in row]
        visits_by_label = {label: verify_visit(scoped_data, directory, label, case["artifacts"][label]["pack"],
                                              cap, sha256(BUDGET_PLAN)) for label in labels}
        ordered_screening = replay_screen(cap, case, visits_by_label, budget_plan)
        if ordered_screening != declared:
            raise ValueError(f"Historical screening decisions differ for {cap}, {seed}")
        visits = [visits_by_label[label] for label in hard]
        screened = [r["measurement"] for r in ordered_screening["screening"] if "measurement" in r]
        slot = ordered_screening["screening"][-1]["slot"]
        recipe = directory / "gguf-cache" / f"{pack['cache_key']}.json"
        proof = None
        fallback = "measured first proposal rejected" if ordered_screening["rejections"] else "first proposal accepted"
    if (not arm["eligible"] or pack["unit_map"] != candidate["allocation"] or fingerprint(pack["unit_map"]) != pack["map_sha256"]
            or arm["map_sha256"] != pack["map_sha256"] or arm["sha256"] != pack["sha256"] or pack["mismatches"]
            or pack["total_file_bytes"] != arm["file_bytes"] or pack["total_file_bytes"] != candidate["encoded_bytes"]
            or len(visits) != 2 or any(v["gguf_sha256"] != pack["sha256"]
                or v["status"] != "completed within cap" or v["peak_working_set_bytes"] > cap for v in visits)
            or screened[-1]["gguf_sha256"] != pack["sha256"] or screened[-1]["status"] != "completed within cap"):
        raise ValueError(f"The original artifact was not accepted at {cap}, {seed}")
    keys = ("gguf_sha256", "status", "peak_working_set_bytes", "peak_commit_bytes", "workloads")
    if any(any(a[k] != b[k] for k in keys) for a, b in zip(visits, arm["visits"], strict=True)):
        raise ValueError(f"Historical independent visits changed at {cap}, {seed}")
    recorded = read(recipe)["pack"]
    if any(recorded[k] != pack[k] for k in ("sha256", "unit_map", "map_sha256", "total_file_bytes", "unit_bytes")):
        raise ValueError("Archived cache receipt differs from the accepted GGUF")
    return {"cap": cap, "seed": seed, "source": relative(path), "pack": pack, "encoded_bytes": candidate["encoded_bytes"],
            "effective_bits": arm["effective_bits"], "counts": arm["block_counts"], "screening": screened,
            "independent": visits, "slot": slot, "fallback": fallback,
            "recipe": relative(recipe), "archive_proof": relative(proof) if proof else None}


def freeze():
    closed_traces = closed_inputs()
    signed = read(pilot.SIGNOFF)
    historical = read(BUDGET_RESULTS)
    if historical["protocol_sha256"] != sha256(BUDGET_PLAN):
        raise ValueError("Competitive memory-ablation plan changed")
    budget = read(BUDGET_PLAN)
    sources = set(ROOT / path for path in budget["sources"])
    names = ("cpu-de-prospective-analysis", "cpu-de-corrective", "cpu-de-corrective-results", "cpu-de-extension-v1",
             "cpu-de-extension-v1-results", "cpu-de-budget-v1-environment", "cpu-de-final-supplement-v1-plan",
             "cpu-de-final-supplement-v1-results", "cpu-de-q5-matched-v1-plan", "cpu-de-q5-matched-v1-results",
             "cpu-gptq-completion-v1-plan", "cpu-gptq-completion-v1-results", "cpu-de-q5-surrogate-audit-v1-results",
             "cpu-de-q5-surrogate-audit-v1-verification")
    sources.update(manifest(name) for name in names)
    sources.update(ROOT/f"runs/evidence/{name}.md" for name in ("cpu-de-budget-v1", "cpu-de-prospective",
                    "cpu-de-final-supplement-v1", "cpu-de-q5-matched-v1", "cpu-gptq-completion-v1", "cpu-de-q5-surrogate-audit-v1"))
    sources.update((pilot.SIGNOFF, BUDGET_PLAN, BUDGET_RESULTS, ROOT/"paper/draft.md"))
    cases = {}
    catalog = {}
    for cap in CAPS:
        scoped = None if cap == pilot.CAP else read(cap_path(cap))
        for seed in SEEDS:
            row = historical["cases"][str(cap)][seed]
            info = historical_case(cap, seed, row["arms"]["hard_verified"], row["proof"], scoped, budget)
            pack = info["pack"]
            digest = pack["sha256"]
            if fingerprint(pack_identity(signed["config"], signed["inputs"], pack["unit_map"])) != pack["cache_key"]:
                raise ValueError("Expected historic reconstruction identity differs")
            entry = catalog.setdefault(digest, {"bytes": pack["total_file_bytes"], "map_sha256": pack["map_sha256"],
                                                 "recorded_paths": [], "cases": []})
            if entry["map_sha256"] != pack["map_sha256"] or entry["bytes"] != pack["total_file_bytes"]:
                raise ValueError("Duplicate SHA256 refers to different model bytes or precision map")
            if pack["path"] not in entry["recorded_paths"]:
                entry["recorded_paths"].append(pack["path"])
            key = f"{cap//1_000_000}-{seed}"
            entry["cases"].append(key)
            cases[key] = info
            sources.update(ROOT/info[k] for k in ("source", "recipe", "archive_proof") if info.get(k))
            sources.update(ROOT/(v.get("raw_receipt") or v["receipt"]) for v in info["screening"]+info["independent"])
    sources.update(ROOT/path for path in closed_traces)
    digests = {relative(p): sha256(p) for p in sorted(sources)}
    if any(digests[name] != digest for name, digest in budget["sources"].items()):
        raise ValueError("Protected prospective or competitive-ablation source changed")
    if PLAN.exists():
        saved = read(PLAN)
        if saved["sources"] != digests or saved["cases"] != cases:
            raise ValueError("Frozen robustness inputs or historical measurements changed")
        return saved, signed
    for entry in catalog.values():
        entry["retained_path"] = next((p for p in entry["recorded_paths"] if Path(p).is_file()), None)
    order = []
    rng = Random(ORDER_SEED)
    for repetition in range(1, REPEATS+1):
        draws = list(SEEDS)
        rng.shuffle(draws)
        first = list(CAPS)
        rng.shuffle(first)
        for i, seed in enumerate(draws):
            for cap in first[i%3:]+first[:i%3]:
                order.append({"case": f"{cap//1_000_000}-{seed}", "cap": cap, "visit": repetition,
                              "label": f"robust-{seed}-{repetition}"})
    snapshot = machine()
    to_rebuild = [a for a in catalog.values() if a["retained_path"] is None]
    max_prior = max(v["seconds"] for a in cases.values() for v in a["independent"])
    estimate = {"benchmark_seconds": len(order)*max_prior, "reconstruction_seconds": 60*len(to_rebuild),
                "recovery_seconds": 0.25*len(order)*max_prior+600,
                "target_materializations": len(to_rebuild), "distinct_artifacts": len(catalog),
                "temporary_bytes": sum(a["bytes"] for a in to_rebuild) + max(a["bytes"] for a in catalog.values()),
                "launch_snapshot": snapshot}
    if sum(estimate[k] for k in ("benchmark_seconds", "reconstruction_seconds", "recovery_seconds")) > MAX_SECONDS:
        raise SessionPause("Full visit schedule exceeds three hours under the historical cost estimate")
    if estimate["temporary_bytes"]+DISK_FLOOR > snapshot["free_disk_bytes"]:
        raise SessionPause("Insufficient disk for all planned temporary packs and the protected reserve")
    plan = {"cases": cases, "catalog": catalog, "sources": digests, "schedule": order, "order_seed": ORDER_SEED,
            "visits_per_case": REPEATS, "max_seconds": MAX_SECONDS, "resources": estimate, "workload": MEASUREMENT,
            "ram_floor_bytes": RAM_FLOOR, "disk_reserve_bytes": DISK_FLOOR,
            "primary": "Any valid additional fresh-process deployment exceeds the previously declared resident cap.",
            "status_rule": "A known overrun disproves all-three compliance. Otherwise three completed in-budget visits "
                           "are required for a pass. OOM and twice-invalid slots remain separate and prevent an all-three pass.",
            "retry": "The existing raw checkpoint verifier retries at most one invalid attempt. Valid overruns are terminal.",
            "statistics": "Descriptive only for these selected fixed artifacts and the seven recurring calibration draws. "
                          "Summarize across draw means within budget. Shared hashes and technical visits are dependent; "
                          "do not construct binomial future-failure confidence intervals or run post-hoc significance tests.",
            "scope": "Competitive hard_verified memory-ablation selections only. Reconstruct byte-for-byte using "
                     "official uniform tensor ranges and the archived identity. No new optimization, scoring, or repair."}
    write_json(PLAN, plan)
    return plan, signed


def runtimes(plan, signed, guard):
    source_sha = sha256(pilot.SIGNOFF)
    protocol_sha = sha256(PLAN)
    journal = pilot.PilotJournal(load_config(), source_sha, signed["frozen_prompt_token_ids"], name=NAME+'-environment',
                                 raw=RAW/"environment", path=manifest(NAME+'-environment'), plan={"protocol_sha256": protocol_sha})
    journal.guard = guard
    environment = BatchRuntime(journal.data["config"], journal)
    verify_inputs(environment)
    if journal.data["inputs"] != signed["inputs"] or plan["workload"] != signed["request_protocol"]:
        raise ValueError("Local runtime or model differs from the original competitive study")
    blocks = BatchRuntime(signed["config"], journal)
    blocks.capabilities = environment.capabilities
    blocks._verified_inputs = environment._verified_inputs
    by_cap = {}
    for cap in CAPS:
        entry = BudgetJournal(signed["config"], source_sha, signed["frozen_prompt_token_ids"], name=journal_path(cap).stem,
                              raw=cap_directory(cap), path=journal_path(cap), plan={"working_set_cap_bytes": cap,
                              "budget_protocol_sha256": protocol_sha})
        entry.guard = guard
        entry.data["inputs"] = journal.data["inputs"]
        entry.data["runtime_capabilities"] = environment.capabilities
        entry.save()
        runtime = BatchRuntime(signed["config"], entry)
        runtime.capabilities = environment.capabilities
        runtime._verified_inputs = environment._verified_inputs
        by_cap[cap] = runtime
    return blocks, by_cap


def materialize(cache, archived, retained):
    started = perf_counter()
    if retained and Path(retained).is_file():
        pack = {**archived, "path": retained}
        origin = {"origin": "existing historical GGUF"}
    else:
        building = cache.stable_path(archived["cache_key"]).with_suffix(".building")
        building.unlink(missing_ok=True)
        pack, origin = cache.obtain(archived["unit_map"], expected=archived)
    path = cache.runtime.verify_input(pack)
    inventory = verify_tensors(path, cache.model, pack["unit_map"], cache.runtime.config)
    if (pack["sha256"] != archived["sha256"] or any(inventory[k] != archived[k] for k in inventory)):
        raise ValueError("Reconstructed or retained artifact failed exact byte or tensor audit")
    return {"pack": pack, "file": relative(path), "origin": origin["origin"], "seconds": perf_counter()-started,
            "verified_at": now()}


def execute(plan, signed):
    if workers := active_workers():
        raise SessionPause(f"Another experiment is active: {workers}")
    if SESSION.exists():
        state = read(SESSION)
    else:
        state = {"protocol_sha256": sha256(PLAN), "opened_at": now(), "deadline": (
            datetime.now(timezone.utc)+timedelta(seconds=plan["max_seconds"])).isoformat(), "attempts": [], "artifacts": {}}
    if state["protocol_sha256"] != sha256(PLAN):
        raise ValueError("Run journal differs from the frozen protocol")
    attempt = {"started_at": now(), "preflight": machine()}
    state["attempts"].append(attempt)
    write_json(SESSION, state)
    guard = NightGuard(datetime.fromisoformat(state["deadline"]))
    current = perf_counter()
    try:
        with guard:
            guard.admit()
            blocks, by_cap = runtimes(plan, signed, guard)
            cache = PackCache(blocks, signed)
            audited = {}
            for i, slot in enumerate(plan["schedule"], 1):
                case = plan["cases"][slot["case"]]
                runtime = by_cap[slot["cap"]]
                cap, label = slot["cap"], slot["label"]
                pack = case["pack"]
                digest = pack["sha256"]
                if label in runtime.manifest.data["visits"]:
                    saved = state["artifacts"][digest]["pack"]
                    verify_visit(runtime.manifest.data, runtime.manifest.raw, label, saved, cap, sha256(PLAN))
                    continue
                guard.admit()
                if digest not in audited:
                    artifact = materialize(cache, pack, plan["catalog"][digest]["retained_path"])
                    if digest in state["artifacts"] and state["artifacts"][digest]["pack"]["path"] != artifact["pack"]["path"]:
                        raise ValueError("Resumed artifact path differs from completed measurement provenance")
                    audited[digest] = artifact["pack"]
                    state["artifacts"].setdefault(digest, artifact)
                    write_json(SESSION, state)
                result = measure(runtime, label, audited[digest], cap, sha256(PLAN))
                print(f"{i:02}/{len(plan['schedule'])} {slot['case']} R{slot['visit']}: {result['status']} "
                      f"{result.get('peak_working_set_bytes')} bytes", flush=True)
            attempt["status"] = "complete"
    except (PowerBlocked, SessionPause) as error:
        attempt.update(status="paused", reason=str(error))
        print(f"Paused: {error}", flush=True)
    except Exception as error:
        attempt.update(status="interrupted", reason=str(error))
        raise
    finally:
        attempt.update(finished_at=now(), seconds=perf_counter()-current, guard=guard.record, final_resources=machine())
        write_json(SESSION, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "report", "verify"))
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW/"runner.lock"), timeout=0):
        plan, signed = freeze()
        if args.mode == "plan":
            print(plan["resources"])
            return
        if args.mode == "run":
            execute(plan, signed)
            return
        from .cpu_memory_robustness_report import publish

        publish(plan, verify=args.mode == "verify")


if __name__ == "__main__":
    main()
