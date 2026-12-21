"""Compare a soft RAM penalty with hard RAM verification on one frozen proposal list."""

from . import ram_pilot as pilot
from .cpu_feasibility import PLAN, measure
from .pack import verify


def soft_score(kl, predicted_bytes, cap, penalty):
    return kl + penalty * max(0, predicted_bytes / cap - 1)


def decision(row, cap):
    if row["status"] in pilot.DONE and type(row.get("peak_working_set_bytes")) is int:
        passed = 0 < row["peak_working_set_bytes"] <= cap
        return passed, None if passed else "over-cap completion"
    return False, {"confirmed OOM": "confirmed OOM"}.get(row["status"], "invalid or missing memory evidence")


def proposal_plan(signed, artifacts):
    chosen = signed["final_selection"]["map_id"]
    starting = signed["profile_baseline"]["metrics"]["mean_kl"]["mean"]
    repair = signed["measured_quality"][chosen]["metrics"]["mean_kl"]["mean"]
    proposals = [{"name": name, "train_kl": loss, "proxy_working_set_bytes": artifacts[name]["total_file_bytes"]}
                 for name, loss in (("q8_0", starting), ("phasecert", repair))]
    cap, penalty = PLAN["working_set_cap_bytes"], PLAN["ablation_penalty_kl_per_cap_fraction"]
    for row in proposals:
        row["score"] = soft_score(row["train_kl"], row["proxy_working_set_bytes"], cap, penalty)
        row["gguf_sha256"] = artifacts[row["name"]]["sha256"]
    return {"starting_proposal": "q8_0", "proposal_order": [row["name"] for row in proposals],
            "proposals": proposals, "cap_bytes": cap, "score": "saved TRAIN KL + lambda * max(file_bytes/cap - 1, 0)",
            "lambda": penalty, "candidate_allowance_per_arm": PLAN["ablation_search_allowance"],
            "hard": "follow shared score ranking; re-measure any candidate before acceptance; stop at first verified fit",
            "penalty_only": "choose shared soft-score minimum without measured-memory feedback",
            "deployment": "a separate fresh process for each arm's returned model, even for identical artifacts",
            "scope": "one fixed-artifact descriptive smoke pair; file bytes are only a soft RAM proxy",
            "quality_provenance": {"q8_0": "p1-p5-blocks.profile_baseline", "phasecert": f"p1-p5-blocks.measured_quality.{chosen}"}}


def run(runtime, signed):
    journal = runtime.manifest
    data, config = journal.data, runtime.config
    artifacts = data["pilot_artifacts"]
    cap = PLAN["working_set_cap_bytes"]
    frozen = proposal_plan(signed, artifacts)
    if data.setdefault("repair_smoke_plan", frozen) != frozen:
        raise ValueError("Saved repair smoke plan differs")
    data["repair_smoke"] = {"status": "pending verification", "arms": {}}
    journal.save()
    arms = data["repair_smoke"]["arms"]
    fp16 = runtime.verify_input(config["model"])
    chosen = signed["verified_maps"][signed["final_selection"]["map_id"]]
    maps = {"q8_0": signed["uniform_packs"]["q8_0"], "phasecert": chosen}
    for name, item in maps.items():
        if item["sha256"] != artifacts[name]["sha256"]:
            raise ValueError("Proposal provenance differs from pilot")
        pack_path = runtime.verify_input(item)
        if (pack_path.stat().st_size != item["total_file_bytes"] or
                verify(pack_path, fp16, item["unit_map"], config)["mismatches"]):
            raise ValueError("Proposal readback differs")

    candidates = sorted(frozen["proposals"], key=lambda row: (row["score"], row["name"]))
    if candidates[0]["name"] != frozen["starting_proposal"]:
        raise ValueError("Predeclared Q8_0 start did not win the shared objective")
    arms["penalty_only"] = {"considered": [row["name"] for row in candidates], "search_visits": [],
                            "returned": candidates[0]["name"], "selection_status": "returned without measured screening"}
    hard = arms["hard_verified"] = {"considered": [], "search_visits": [], "returned": None,
                                   "selection_status": "no eligible output"}
    for row in candidates[:frozen["candidate_allowance_per_arm"]]:
        name = row["name"]
        label = f"hard-screen-{name}"
        result = measure(runtime, label, artifacts[name])
        accepted, reason = decision(result, cap)
        hard["considered"].append(name)
        hard["search_visits"].append({"model": name, "visit": label, "verifier_rejected": not accepted,
                                      "rejection_reason": reason, "outcome": result["status"]})
        if accepted:
            hard.update(returned=name, selection_status="returned after memory verification")
            break
    journal.save()
    for arm, result in arms.items():
        name = result["returned"]
        if name is None:
            result.update(deployment_status="no eligible output", deployment_visit=None)
        else:
            label = f"deployment-{arm}"
            deployment = measure(runtime, label, artifacts[name])
            result.update(deployment_status=deployment["status"], deployment_visit=label)
        journal.save()
    data["repair_smoke"]["status"] = "complete"
    journal.save()
