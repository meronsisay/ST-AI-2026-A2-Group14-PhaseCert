"""Score a new calibration draw with the pinned PhaseCert allocator and GGUF bytes."""

from pathlib import Path

from .calibration_cache import PackCache, pack_identity
from .calibration_cost import cost, historical, observe_chunks
from .config import ROOT
from .cpu_activation import tokenize
from .cpu_calibration import PLAN
from .cpu_quality import DATASETS, INPUTS, MC, PPL, score
from .m2 import decode_kl
from .m2_protocol import check_command, fingerprint, read, verified_command
from .m3_search import initial_map
from .manifest import now, sha256


def kl_score(runtime, label, packed, text, reference, *, recover_standby=False):
    """Checkpoint only scores bound to this sample, reference and actual pack."""
    journal = runtime.manifest
    args = ["-m", packed["path"], "-f", text, "-c", str(reference["context"]), "--chunks", str(reference["chunks"]),
            "-t", "8", "-ngl", "0", "--kl-divergence-base", str(ROOT/reference["path"]), "--kl-divergence", "-lv", "4", "--perf"]
    key = fingerprint({"kind": "sample-scoped KL", "args": args, "model_sha256": packed["sha256"],
                       "ref_sha256": reference["sha256"], "train_sha256": reference["raw_sha256"],
                       "runtime": journal.data["inputs"]["runtime_archive_sha256"]})
    recoveries = journal.data.get("standby_recoveries", {})
    if key in recoveries:
        key = recoveries[key]["recovery_key"]
    elif recover_standby and journal.saved(key) is None and len(attempts := journal.prior(key)) == 2:
        rejected = []
        for attempt in attempts:
            path = journal.results / f"{key}-invalid-{attempt['command_id']}.json"
            if path.exists():
                rejected.append(read(path))
        if len(rejected) == 2 and all(row["reason"].startswith("Windows sleep/resume during command:") for row in rejected):
            # A hardware interruption invalidates the attempts before any quality result is admitted.
            # Keep both receipts and permit one explicitly requested recovery slot after standby clears.
            journal.guard.check()
            recovery_key = fingerprint({"kind": "sample-scoped KL standby recovery", "original_key": key, "epoch": 1})
            journal.data.setdefault("standby_recoveries", {})[key] = {
                "at": now(), "label": label, "rejected_attempts": rejected, "recovery_key": recovery_key}
            journal.save()
            print(f"Recovering {label} after two standby-invalid receipts", flush=True)
            key = recovery_key

    def parse(command):
        if command["argv"][1:] != args:
            raise ValueError("KL receipt differs from sample, reference or artifact identity")
        logs = check_command(command)
        return {"metrics": decode_kl(logs), "cost": cost(command, logs)}

    def launch():
        journal.guard.check()
        runtime.verify_input(packed)
        runtime.run("perplexity", args, label=label, check=False, observe_stdout=observe_chunks)

    saved = verified_command(runtime, key, launch, parse)
    return {**saved, "pack_sha256": packed["sha256"], "reference_sha256": reference["sha256"]}


def replay_metric(old, new, tolerances):
    errors = {name: abs(old[name]["mean"]-new[name]["mean"]) for name in tolerances}
    if any(err > tolerances[name] for name, err in errors.items()):
        raise ValueError(f"Fresh original-draw scores differ from archived scores: {errors}")
    return errors


def losses(scores, baseline, units):
    result = {unit: {"q8_0": 0.0} for unit in units}
    for label, value in scores.items():
        unit, fmt = label.split("-", 1)
        result[unit][fmt] = value-baseline
    return result


def solve(signed, loss, budget):
    return initial_map(loss, signed["encoded_block_bytes"], signed["fixed_tensor_bytes"], signed["gguf_non_tensor_bytes"],
                       budget, signed["config"]["formats"])


def run_draw(runtime, signed, prior):
    journal, config = runtime.manifest, runtime.config
    data = journal.data
    original_ref = signed["references"]["train"]
    draw = runtime.verify_input(data["draw"])
    new_ref = data["draw_reference"]["measurement"]
    runtime.verify_input(new_ref)
    runtime.verify_input(original_ref)
    source = str(runtime.verify_input(config["quality"]["train"]))
    phase = signed["final_selection"]["map_id"]
    packed_phase = signed["verified_maps"][phase]
    if "archived_costs" not in data:
        data["archived_costs"] = historical(signed)
        journal.save()
    cache = PackCache(runtime, signed)
    q8 = signed["uniform_packs"]["q8_0"]
    replay = data.setdefault("original_seed_replay", {"pack_bytes_and_raw_scores": {}, "fresh_checks": {}})
    checks = replay["fresh_checks"]
    for name, artifact, expected in (("q8_0", q8, signed["profile_baseline"]["metrics"]),
                                     ("selected", packed_phase, signed["measured_quality"][phase]["metrics"])):
        if name not in checks:
            result = kl_score(runtime, f"original-{name}", artifact, source, original_ref)
            checks[name] = {"receipt": result, "mean_absolute_error": replay_metric(
                expected, result["measurement"]["metrics"], PLAN["tolerance"])}
            journal.save()
            print(f"Original calibration {name} replay passed", flush=True)
    if "draw_baseline" not in data:
        data["draw_baseline"] = kl_score(runtime, "draw-q8_0", q8, str(draw), new_ref)
        journal.save()
        print("Additional calibration Q8_0 baseline checkpointed", flush=True)
    scores = data.setdefault("draw_profiles", {})
    for label in sorted(signed["profiles"], key=lambda x: (int(x.split(".")[1].split("-")[0]), x.split("-")[1])):
        old = signed["profiles"][label]
        artifact = old["pack"]
        if label in scores:
            row = scores[label]
            key = fingerprint(pack_identity(config, data["inputs"], artifact["unit_map"]))
            receipt = read(cache.stable_path(key).with_suffix(".json"))
            if row["pack_sha256"] != artifact["sha256"] or receipt["pack"]["sha256"] != artifact["sha256"]:
                raise ValueError(f"Saved draw profile differs from archived bytes at {label}")
            kl_score(runtime, f"draw-{label.replace('.', '-')}", receipt["pack"], str(draw), new_ref)
            cache.evict_profile(receipt["pack"])
            continue
        packed, build = cache.obtain(artifact["unit_map"], artifact)
        proof = {"sha256": packed["sha256"], "original_command_id": old["record"]["command_id"], "metrics": old["metrics"]}
        prior_proof = replay["pack_bytes_and_raw_scores"].setdefault(label, {**proof, "cache": build})
        if any(prior_proof[key] != value for key, value in proof.items()):
            raise ValueError(f"Saved original-draw proof differs at {label}")
        journal.save()
        if label in PLAN["original_replay_profiles"] and label not in checks:
            hit, hit_time = cache.obtain(artifact["unit_map"], artifact)
            result = kl_score(runtime, f"original-{label.replace('.', '-')}", hit, source, original_ref)
            checks[label] = {"receipt": result, "mean_absolute_error": replay_metric(
                old["metrics"], result["measurement"]["metrics"], PLAN["tolerance"]), "cache": hit_time}
            journal.save()
        scores[label] = kl_score(runtime, f"draw-{label.replace('.', '-')}", packed, str(draw), new_ref)
        journal.save()
        cache.evict_profile(packed)
        print(f"Draw profile {len(scores)}/84 {label} checkpointed", flush=True)
    baseline = data["draw_baseline"]["measurement"]["metrics"]["mean_kl"]["mean"]
    old_baseline = signed["profile_baseline"]["metrics"]["mean_kl"]["mean"]
    archive = {label: p["metrics"]["mean_kl"]["mean"] for label, p in replay["pack_bytes_and_raw_scores"].items()}
    archived_budget = next(p["solver_packed_budget"] for p in signed["candidates"].values() if p["map_id"] == phase)
    archived_map = solve(signed, losses(archive, old_baseline, config["units"]), archived_budget)
    updated = {**archive, **{label: checks[label]["receipt"]["measurement"]["metrics"]["mean_kl"]["mean"]
                             for label in PLAN["original_replay_profiles"]}}
    measured_baseline = checks["q8_0"]["receipt"]["measurement"]["metrics"]["mean_kl"]["mean"]
    mixed_map = solve(signed, losses(updated, measured_baseline, config["units"]), archived_budget)
    if fingerprint(archived_map) != phase or archived_map != mixed_map:
        raise ValueError("Original seed exact map did not replay within the tested tolerances")
    replay.update(selected_map_sha256=phase, verified_profiles=len(archive), new_original_seed_inference_calls=len(checks))
    values = {label: result["measurement"]["metrics"]["mean_kl"]["mean"] for label, result in scores.items()}
    data["draw_losses"] = losses(values, baseline, config["units"])
    journal.save()
    from .cpu_calibration_finish import compare
    compare(runtime, signed, prior, cache, str(draw), new_ref)


def evaluate_activation(runtime, signed, prior):
    journal = runtime.manifest
    prepared = read(INPUTS)
    if (prepared["ppl_protocol"] != PPL or prepared["mc_protocol"] != MC
            or sha256(INPUTS) != prior["heldout_inputs"]["sha256"]):
        raise ValueError("Feasibility evaluation inputs or settings differ")
    labels = {"activation_original": prior["activation_pack"]}
    if "activation_pack" in journal.data:
        labels["activation_new_draw"] = journal.data["activation_pack"]
    for artifact in labels.values():
        runtime.verify_input(artifact)
    train = (ROOT/runtime.config["quality"]["train"]["path"]).read_text(encoding="utf-8")
    fp16 = runtime.verify_input(runtime.config["model"])
    lookup = journal.data.setdefault("activation_heldout", {})
    for task, (repo, revision, member) in DATASETS.items():
        spec = prepared["datasets"][task]
        if ((spec["repo"], spec["revision"], spec["member"], spec["split"]) != (repo, revision, member, "validation")
                or sha256(ROOT/spec["path"]) != spec["sha256"] or sha256(ROOT/spec["source"]) != spec["source_sha256"]):
            raise ValueError(f"Saved held-out inputs changed for {task}")
        ids = None
        if "items" in spec:
            if any(r["prompt"]+" "+r["choices"][r["answer"]] in train for r in spec["items"]):
                raise ValueError(f"Exact formatted {task} item overlaps TRAIN")
        else:
            ids = tokenize(runtime, fp16, ROOT/spec["path"], f"heldout-tokenize-{task}")["measurement"][:PPL["chunks"]*512]
            known = set(journal.data["draw"]["windows"] + journal.data["draw"]["old_windows"])
            if len(ids) != PPL["chunks"]*512 or any(fingerprint(ids[i:i+512]) in known for i in range(0, len(ids), 512)):
                raise ValueError(f"Exact held-out {task} window overlaps calibration")
            for model in ("phasecert", "q5_k"):
                stored = prior["heldout_quality"][task][model]["measurement"]["chunks"]
                if [r["tokens_sha256"] for r in stored] != [fingerprint(ids[i:i+512]) for i in range(0, len(ids), 512)]:
                    raise ValueError("Prior held-out scores used different token windows")
        row = lookup.setdefault(task, {})
        for label, artifact in labels.items():
            row[label] = score(runtime, Path(artifact["path"]), label, task, spec, ids, artifact=artifact)
            journal.save()
            print(f"Held-out {task} {label} checkpointed", flush=True)
