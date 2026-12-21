"""Deploy the paired selections with the frozen, independently measured RAM cap."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from . import ram_pilot as pilot
from .cpu_activation import choose, collect_activations, profile
from .cpu_calibration_eval import kl_score, solve
from .cpu_feasibility import measure
from .cpu_repair_smoke import decision, soft_score
from .m2_protocol import fingerprint
from .manifest import now
from .pack import verify


@contextmanager
def step(journal, name):
    start = perf_counter()
    info = {"started_at": now(), "status": "running"}
    journal.data.setdefault("comparison_steps", {}).setdefault(name, []).append(info)
    journal.save()
    try:
        yield
        info["status"] = "complete"
    except BaseException as error:
        info.update(status="interrupted", reason=str(error))
        raise
    finally:
        info.update(finished_at=now(), wall_seconds=perf_counter()-start)
        journal.save()


def checked_visit(runtime, label, packed):
    pilot.verify_runtime_cap(runtime.manifest.data)
    path = runtime.verify_input(packed)
    model = runtime.verify_input(runtime.config["model"])
    inventory = verify(path, model, packed["unit_map"], runtime.config)
    if any(packed[key] != value for key, value in inventory.items()):
        raise ValueError(f"GGUF readback differs before {label}")
    return measure(runtime, label, packed)


def select_phase(runtime, signed, cache, text, reference, *, first_proposal=None, archived_packs=None):
    journal = runtime.manifest
    data = journal.data
    cap = data["plan"]["packed_cap_bytes"]
    data["phase_selection"] = None
    attempts = data.setdefault("phase_attempts", {})
    journal.save()
    pilot.verify_runtime_cap(data)
    plan = data["plan"]
    for i, reduction in enumerate(plan["budget_reductions_bytes"]):
        label = f"phase-draw-{i}"
        t0 = perf_counter()
        budget = cap-reduction
        de_result = None
        if "de_seed" in plan:
            from .cpu_de_study import problem_for
            from .discrete_de import optimize

            problem = problem_for(signed, data["draw_losses"], budget)
            de_result = first_proposal if i == 0 and first_proposal is not None else optimize(problem, plan["de_seed"])
            if de_result is None:
                attempts[label] = {"packed_budget_bytes": budget, "selection_status": "encoded budget infeasible"}
                journal.save()
                continue
            units = de_result["allocation"]
            vector = problem.vector(units)
            if (de_result["seed"] != plan["de_seed"] or de_result["arm"] != "phasecert_de"
                    or problem.bytes(vector) != de_result["encoded_bytes"] or problem.bytes(vector) > budget
                    or problem.objective(vector) != de_result["objective"]):
                raise ValueError("Saved DE result differs from its frozen objective, seed or encoded cap")
        else:
            units = solve(signed, data["draw_losses"], budget)
        elapsed = perf_counter()-t0
        if label not in attempts:
            attempts[label] = {"unit_map": units, "packed_budget_bytes": budget,
                               "map_sha256": fingerprint(units), "solver_seconds": elapsed}
            if de_result is not None:
                attempts[label].update(optimizer="PhaseCert-DE", optimizer_seed=de_result["seed"],
                                       proposal_seconds=de_result.get("seconds", elapsed),
                                       reused_optimizer_receipt=i == 0 and first_proposal is not None,
                                       fitness_evaluations=de_result["fitness_evaluations"], objective=de_result["objective"])
        row = attempts[label]
        if (row["unit_map"] != units or row["map_sha256"] != fingerprint(units)
                or row["packed_budget_bytes"] != budget):
            raise ValueError("Restart changed the PhaseCert allocation or byte budget")
        if len(set(units.values())) < 2:
            row.update(verifier_rejected=False, selection_status="uniform diagnostic")
            journal.save()
            continue
        archived = (archived_packs or {}).get(row["map_sha256"])
        if archived is not None and Path(archived["path"]).is_file():
            if archived["unit_map"] != units or archived["map_sha256"] != row["map_sha256"]:
                raise ValueError("Archived GGUF belongs to a different allocation")
            runtime.verify_input(archived)
            packed, build = archived, {"seconds": 0.0, "origin": "verified archived file"}
        else:
            packed, build = cache.obtain(units, archived or signed["verified_maps"].get(row["map_sha256"]))
        row.update(pack=packed, pack_seconds=row.get("pack_seconds", build["seconds"]))
        if de_result is not None and "origin" in build:
            row["pack_origin"] = build["origin"]
        if packed["unit_map"] != units or packed["map_sha256"] != row["map_sha256"]:
            raise ValueError("Packed artifact differs from the selected allocation")
        if de_result is not None and packed["total_file_bytes"] != de_result["encoded_bytes"]:
            raise ValueError("Realized file size differs from the encoded DE proposal")
        if packed["total_file_bytes"] > budget:
            row.update(verifier_rejected=True, selection_status="realized file exceeds the packed budget")
            journal.save()
            continue
        row["quality"] = kl_score(runtime, f"{label}-train", packed, text, reference)
        journal.save()
        observed = checked_visit(runtime, label, packed)
        accepted, reason = decision(observed, pilot.CAP)
        row.update(verifier_rejected=not accepted, memory_outcome=observed["status"], rejection_reason=reason)
        journal.save()
        if accepted:
            row["selection_status"] = "memory-verified"
            data["phase_selection"] = label
            journal.save()
            return packed, row["quality"]
    return None, None


def run_activation(runtime, signed, prior, cache, text, reference, *, measure_visit=True):
    journal = runtime.manifest
    data = journal.data
    model = runtime.verify_input(runtime.config["model"])
    target = journal.raw / "draw-activation.gguf"
    receipt = collect_activations(runtime, model, Path(text), target)
    data["activation_receipt"] = receipt
    journal.save()
    if "activation_scores" not in data:
        start = perf_counter()
        uniforms = {fmt: runtime.verify_input(signed["uniform_packs"][fmt]) for fmt in ("q4_k", "q5_k")}
        data["activation_scores"] = profile(model, uniforms, target, runtime.config)
        data["activation_score_seconds"] = perf_counter()-start
        journal.save()
    assignment = choose(data["activation_scores"], data["plan"]["activation_counts"]["q4_k"])
    if Counter(assignment.values()) != data["plan"]["activation_counts"]:
        raise ValueError("Activation control does not preserve the frozen counts")
    previous = prior["activation_pack"]
    archived = previous if assignment == previous["unit_map"] else signed["verified_maps"].get(fingerprint(assignment))
    packed, build = cache.obtain(assignment, archived)
    data.update(activation_pack=packed, activation_pack_build=data.get("activation_pack_build", build),
                activation_count=dict(Counter(assignment.values())))
    journal.save()
    if measure_visit:
        checked_visit(runtime, "activation-new-draw", packed)
    data["activation_train_quality"] = kl_score(runtime, "activation-draw-train", packed, text, reference)
    journal.save()


def ablation(runtime, signed, packed, quality):
    journal = runtime.manifest
    data, plan = journal.data, journal.data["plan"]
    q8 = signed["uniform_packs"]["q8_0"]
    proposals = {"q8_0": (q8, data["draw_baseline"])}
    if packed is not None:
        proposals["phasecert"] = (packed, quality)
    scores = {label: soft_score(result["measurement"]["metrics"]["mean_kl"]["mean"], item["total_file_bytes"],
                                pilot.CAP, plan["ablation_penalty"]) for label, (item, result) in proposals.items()}
    ranked = sorted(scores, key=lambda label: (scores[label], label))
    definition = {"starting_proposal": "q8_0", "scores": scores, "ranked_candidates": ranked,
                  "candidate_allowance_per_arm": plan["ablation_candidate_allowance"], "cap_bytes": pilot.CAP,
                  "mixed_proposal_rule": "first mixed allocation under its encoded and realized file budget, regardless of measured RAM",
                  "score_formula": "new draw TRAIN KL + 0.01 * max(file bytes / cap - 1, 0)",
                  "draw_sha256": data["draw"]["sha256"],
                  "candidates": {label: {"gguf_sha256": item["sha256"], "kl_command": result["command_id"]}
                                 for label, (item, result) in proposals.items()}}
    if "de_seed" in plan:
        definition["optimizer_seed"] = plan["de_seed"]
        if "source_draw_manifest" in plan:
            definition["candidates"]["q8_0"]["source_manifest"] = plan["source_draw_manifest"]
    if data.setdefault("ablation_definition", definition) != definition:
        raise ValueError("Ablation proposal definition changed on resume")
    data["ablation"] = {"status": "pending verification", "arms": {}}
    journal.save()
    arms = data["ablation"]["arms"]
    arms["penalty_only"] = {"returned": ranked[0], "considered": ranked, "search_visits": [],
                            "selection_status": "returned without measured screening"}
    hard = arms["hard_verified"] = {"returned": None, "search_visits": [], "considered": [],
                                   "selection_status": "no eligible output"}
    for label in ranked[:plan["ablation_candidate_allowance"]]:
        item, _ = proposals[label]
        visit = f"hard-draw-screen-{label}"
        row = checked_visit(runtime, visit, item)
        accepted, reason = decision(row, pilot.CAP)
        hard["considered"].append(label)
        hard["search_visits"].append({"candidate": label, "visit": visit, "verifier_rejected": not accepted,
                                     "rejection_reason": reason, "observed_outcome": row["status"]})
        if accepted:
            hard.update(returned=label, selection_status="returned after memory verification")
            break
    journal.save()
    for arm, result in arms.items():
        label = result["returned"]
        if label is None:
            result.update(deployment_status="no eligible output", deployment_visit=None)
        else:
            visit = f"deploy-draw-{arm}"
            observed = checked_visit(runtime, visit, proposals[label][0])
            result.update(deployment_status=observed["status"], deployment_visit=visit)
        journal.save()
    data["ablation"]["status"] = "complete"
    journal.save()


def compare(runtime, signed, prior, cache, text, reference):
    journal = runtime.manifest
    with step(journal, "phasecert_allocation_and_deployment"):
        select_phase(runtime, signed, cache, text, reference)
        first = next((row for row in journal.data["phase_attempts"].values() if "quality" in row), None)
    with step(journal, "activation_calibration_and_deployment"):
        run_activation(runtime, signed, prior, cache, text, reference)
    with step(journal, "paired_memory_ablation"):
        ablation(runtime, signed, first["pack"] if first else None, first["quality"] if first else None)
