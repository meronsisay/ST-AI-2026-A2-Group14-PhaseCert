"""Resume the competitive memory ablation and matched CPU visits on the three archived draws."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from shutil import disk_usage
from statistics import median
from time import perf_counter

from filelock import FileLock

from . import ram_pilot as pilot
from .calibration_cache import PackCache
from .config import ROOT, load_config
from .cpu_calibration_finish import checked_visit
from .cpu_de_final import BASELINES, SEEDS, study_artifacts, verified_visit
from .cpu_de_study import problem_for
from .cpu_repair_smoke import decision
from .cpu_study import original_and_new
from .discrete_de import CROSSOVER, GENERATIONS, MAX_MUTATION, MIN_MUTATION, POPULATION, Problem, optimize
from .m2_protocol import fingerprint, read, verify_inputs
from .m2_windows import Awake
from .m3_stream import RequestRuntime
from .manifest import now, sha256, write_json
from .runtime import Runtime

NAME = "cpu-de-corrective"
RAW = ROOT / "runs/raw" / NAME
MANIFEST = ROOT / "runs/manifests" / f"{NAME}.json"
PLAN = MANIFEST.with_name(f"{NAME}-plan.json")
OPTIMIZER_SEEDS = (1, 2, 3)
PENALTY_GRID = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)
CANDIDATE_OFFSET = 32 * 1024**2


class PenaltyProblem(Problem):
    def __init__(self, problem, overhead, penalty):
        super().__init__(problem.units, problem.formats, problem.costs, problem.sizes, problem.fixed_bytes,
                         problem.fixed_bytes + sum(row[-1] for row in problem.sizes))
        self.overhead, self.penalty = overhead, penalty

    def objective(self, candidate):
        quality = super().objective(candidate)
        fraction = max(0, self.bytes(candidate) + self.overhead - pilot.CAP) / pilot.CAP
        integer_scale = (len(self.units)**2 * len(self.formats) + 1) * 1_000_000
        return quality + round(self.penalty * fraction * integer_scale)


def soft_proposals(signed, losses, overhead, penalty):
    problem = PenaltyProblem(problem_for(signed, losses, pilot.CAP), overhead, penalty)
    result = [optimize(problem, seed) for seed in OPTIMIZER_SEEDS]
    if any(row is None or row["repair_steps"] or row["pre_repair_over_cap_candidates"] for row in result):
        raise ValueError("Penalty comparator unexpectedly invoked encoded-byte repair")
    return result


def chosen_soft(rows):
    mixed = [r for r in rows if len(set(r["allocation"].values())) > 1]
    return min(mixed, key=lambda r: (r["objective"], r["seed"])) if mixed else None


def frozen_plan(signed, planned, draws, deadline):
    source = pilot.PATH
    pilot_history = read(source)
    dev_artifacts = {method: pack for method, seed, _, _, pack, _ in planned if seed is None}
    dev = {name: verified_visit(pilot_history, source, name, dev_artifacts[name])
           for name in ("q4_k", "q5_k", "q8_0")}
    residuals = {name: row["peak_working_set_bytes"] - dev_artifacts[name]["total_file_bytes"] for name, row in dev.items()}
    overhead = median(residuals.values())
    losses = original_and_new(signed, draws[SEEDS[0]])["fixed-prefix"][0]
    sensitivity = []
    for penalty in PENALTY_GRID:
        rows = soft_proposals(signed, losses, overhead, penalty)
        chosen = chosen_soft(rows)
        sensitivity.append({"lambda": penalty, "chosen_map": fingerprint(chosen["allocation"]) if chosen else None,
                            "estimated_peak_bytes": chosen["encoded_bytes"] + overhead if chosen else None,
                            "variants": [{"seed": r["seed"], "bytes": r["encoded_bytes"], "objective": r["objective"],
                                          "mixed": len(set(r["allocation"].values())) > 1} for r in rows]})
    fits = [row["lambda"] for row in sensitivity if row["estimated_peak_bytes"] is not None
            and row["estimated_peak_bytes"] <= pilot.CAP]
    if not fits:
        raise ValueError("No predeclared development penalty yields a mixed predicted fit")
    # Compare at the same estimated zero-penalty boundary. Only the hard arm has
    # an encoded constraint and predeclared tighter fallback bounds.
    initial = pilot.CAP - overhead
    native_order = ("fp16", "q8_0", "q4_k", "q5_k")
    matched = []
    for i, seed in enumerate(SEEDS):
        a, b = ("phasecert_de", "activation") if i % 2 == 0 else ("activation", "phasecert_de")
        matched.extend({"seed": seed, "method": method, "position": j,
                        "visit": f"match-{seed}-{j}-{method}"} for j, method in enumerate((a, b, b, a), 1))
    matched.extend({"seed": None, "method": method, "position": j, "visit": f"fixed-{j}-{method}"}
                   for j, method in enumerate((*native_order, *reversed(native_order)), 1))
    definition = {
        "working_set_cap_bytes": pilot.CAP, "deadline": deadline.isoformat() if deadline else None,
        "native_baseline_manifest_sha256": sha256(source), "signed_sha256": sha256(pilot.SIGNOFF),
        "sources": {path.relative_to(ROOT).as_posix(): sha256(path) for _, _, path, _, _, _ in planned},
        "training_proxy": {"definition": "encoded GGUF bytes plus median fixed-prefix uniform pilot overhead",
                           "overhead_bytes": overhead, "residuals": residuals,
                           "receipt_ids": {name: row["receipt"] for name, row in dev.items()}},
        "ablation": {"optimizer_seeds": OPTIMIZER_SEEDS, "lambda": fits[0], "development_sensitivity": sensitivity,
                     "selection": "first grid value whose soft-score winning mixed development proposal predicts a fit",
                     "hard_file_caps": [initial - CANDIDATE_OFFSET*i for i in range(len(OPTIMIZER_SEEDS))],
                     "soft_rule": "minimize J plus penalty, propose one mixed winner by penalized fitness, no verification visit",
                     "hard_rule": "same J and DE mechanics with encoded repair, first verified mixed fit in descending budget order",
                     "final_order": {str(seed): ["penalty_only", "hard_verified"] if i % 2 == 0
                                     else ["hard_verified", "penalty_only"] for i, seed in enumerate(SEEDS)},
                     "final_repetitions": 2,
                     "fitness_evaluations_per_arm_per_draw": len(OPTIMIZER_SEEDS)*POPULATION*(GENERATIONS+1),
                     "population": POPULATION, "generations": GENERATIONS, "crossover": CROSSOVER,
                     "adaptive_mutation_range": (MIN_MUTATION, MAX_MUTATION),
                     "tie_policy": "signed-rank omits exact zero differences; memory footprint margin 5 MB is descriptive"},
        "matched": {"order": matched, "same_draw_abs_mean_peak_tolerance_bytes": 5_000_000,
                    "basis": "rounded above the approximately 4 MB spread of fixed-prefix native proxy overheads",
                    "technical_repetitions_per_method": 2,
                    "interpretation": "descriptive close footprint only if both pass all visits and paired mean peaks differ by <= 5 MB"},
    }
    if PLAN.exists():
        old = read(PLAN)["plan"]
        if old != read_from_json(definition):
            raise ValueError("Corrective plan differs from its frozen evidence")
        return old
    write_json(PLAN, {"frozen_at": now(), "plan": definition})
    return read(PLAN)["plan"]


def read_from_json(value):
    import json

    return json.loads(json.dumps(value))


def proposals(data, signed, draws):
    ablation = data["plan"]["ablation"]
    rows = {}
    for seed, draw in sorted(draws.items()):
        losses = draw["draw_losses"]
        started = perf_counter()
        penalty = soft_proposals(signed, losses, data["plan"]["training_proxy"]["overhead_bytes"], ablation["lambda"])
        penalty_seconds = perf_counter() - started
        started = perf_counter()
        hard = [optimize(problem_for(signed, losses, cap), optimizer_seed) for cap, optimizer_seed
                in zip(ablation["hard_file_caps"], ablation["optimizer_seeds"], strict=True)]
        row_counts = [r["fitness_evaluations"] for r in [*penalty, *hard] if r is not None]
        if len(row_counts) != 6 or sum(row_counts) != 2*ablation["fitness_evaluations_per_arm_per_draw"]:
            raise ValueError("The competitive comparison did not use its equal allocation budget")
        rows[str(seed)] = {"penalty_only": [compact(r) for r in penalty], "hard_verified": [compact(r) for r in hard],
                           "penalty_seconds": penalty_seconds, "hard_seconds": perf_counter()-started}
    return rows


def compact(row):
    return {key: row[key] for key in ("seed", "allocation", "objective", "encoded_bytes",
                                     "fitness_evaluations", "repair_steps", "pre_repair_over_cap_candidates")}


def validate_file(runtime, pack):
    from .pack import verify

    path = runtime.verify_input(pack)
    original = runtime.verify_input(runtime.config["model"])
    inventory = verify(path, original, pack["unit_map"], runtime.config)
    if pack["map_sha256"] != fingerprint(pack["unit_map"]) or any(pack[k] != value for k, value in inventory.items()):
        raise ValueError("Corrective allocation disagrees with packed inventory")


def run_ablation(runtime, signed, planned, draws, check_deadline, *, cache=None, archive=MANIFEST):
    journal, data = runtime.manifest, runtime.manifest.data
    rules = data["plan"]["ablation"]
    if "proposals" not in data:
        data["proposals"] = proposals(data, signed, draws)
        journal.save()
    reuse = {pack["map_sha256"]: pack for _, _, _, _, pack, _ in planned if pack and "map_sha256" in pack}
    reuse.update(signed["verified_maps"])
    cache = cache or PackCache(runtime, signed)

    def build(row):
        check_deadline()
        key = fingerprint(row["allocation"])
        previous = reuse.get(key)
        if previous:
            validate_file(runtime, previous)
            if previous["total_file_bytes"] != row["encoded_bytes"]:
                raise ValueError("Archived corrective file size differs from its encoded proposal")
            return previous, {"origin": "verified existing GGUF", "seconds": 0.0}
        if disk_usage(journal.raw).free < 2*row["encoded_bytes"]:
            raise OSError("Insufficient space for a corrective GGUF and its temporary pack")
        pack, timing = cache.obtain(row["allocation"])
        validate_file(runtime, pack)
        if pack["total_file_bytes"] != row["encoded_bytes"]:
            raise ValueError("New corrective file size differs from its encoded proposal")
        reuse[key] = pack
        return pack, timing

    for seed, group in data["proposals"].items():
        case = data.setdefault("competitive", {}).setdefault(seed, {"status": "running"})
        if case["status"] == "complete":
            continue
        chosen = chosen_soft(group["penalty_only"])
        if "penalty_only" not in case:
            if chosen is None:
                case["penalty_only"] = {"outcome": "no eligible output", "screening": []}
            else:
                pack, timing = build(chosen)
                case["penalty_only"] = {"pack": pack, "build": timing, "candidate": chosen, "screening": []}
            journal.save()
        hard = case.setdefault("hard_verified", {"screening": []})
        if "pack" not in hard:
            seen = {row.get("map") for row in hard["screening"] if row.get("visit")}
            for i, row in enumerate(group["hard_verified"]):
                key = fingerprint(row["allocation"])
                visit = f"screen-{seed}-hard-{i+1}"
                if len(set(row["allocation"].values())) <= 1 or key in seen:
                    continue
                if row["encoded_bytes"] > rules["hard_file_caps"][i]:
                    raise ValueError("Hard DE returned an over-budget encoded proposal")
                pack, timing = build(row)
                check_deadline()
                measured = checked_visit(runtime, visit, pack)
                accepted, reason = decision(measured, pilot.CAP)
                if measured["status"] != "another failure":
                    verified_visit(data, archive, visit, pack, raw_root=journal.raw)
                hard["screening"].append({"visit": visit, "map": key, "pack": pack, "build": timing,
                                          "rejected": not accepted, "reason": reason, "measurement": measured["status"]})
                seen.add(key)
                if accepted:
                    hard.update(pack=pack, build=timing, candidate=row)
                journal.save()
                if accepted:
                    break
            if "pack" not in hard:
                hard["outcome"] = "no eligible output"
                journal.save()
        first, second = rules["final_order"][seed]
        for j, arm in enumerate((first, second, second, first), 1):
            chosen = case[arm]
            if "pack" not in chosen:
                continue
            key = f"final-{seed}-{j}-{arm}"
            if key not in chosen.setdefault("visits", []):
                check_deadline()
                checked_visit(runtime, key, chosen["pack"])
                chosen["visits"].append(key)
                journal.save()
        case["status"] = "complete"
        journal.save()


def run_matched(runtime, planned, check_deadline):
    journal = runtime.manifest
    artifacts = {(seed, method): pack for method, seed, _, _, pack, _ in planned}
    for row in journal.data["plan"]["matched"]["order"]:
        key = row["visit"]
        if key in journal.data["visits"]:
            continue
        pack = artifacts[row["seed"], row["method"]]
        if pack is None:  # The prospective study records an exhausted selection separately.
            continue
        check_deadline()
        if "unit_map" in pack:
            checked_visit(runtime, key, pack)
        else:
            from .cpu_feasibility import measure

            measure(runtime, key, pack)
    journal.data["matched_status"] = "complete"
    journal.save()


def verify_records(data, planned):
    pilot.verify_runtime_cap(data)
    signed = read(pilot.SIGNOFF)
    plan = read(PLAN)["plan"]
    if (data["plan"] != plan or data["archived_signoff_sha256"] != sha256(pilot.SIGNOFF)
            or data["archived_signoff_sha256"] != plan["signed_sha256"]
            or data["inputs"] != signed["inputs"]
            or data["frozen_prompt_token_ids"] != signed["frozen_prompt_token_ids"]
            or any(sha256(ROOT / path) != value for path, value in plan["sources"].items())):
        raise ValueError("Corrective plan, workload or source artifacts differ from the freeze")
    if data.get("matched_status") == "complete":
        for required in plan["matched"]["order"]:
            if required["visit"] not in data["visits"]:
                raise ValueError("A completed comparison is missing its required fresh visit")

    def identity(pack):
        return pack["sha256"], Path(pack["path"]).resolve()

    artifacts = {identity(row[4]): row[4] for row in planned if row[4]}
    accepted = {}
    for seed, case in data.get("competitive", {}).items():
        if case["status"] != "complete":
            raise ValueError(f"Competitive draw {seed} is incomplete")
        for arm in ("hard_verified", "penalty_only"):
            record = case[arm]
            screening = record["screening"]
            if arm == "penalty_only" and screening:
                raise ValueError("Penalty-only selection used a measured screening visit")
            if len(screening) > len(OPTIMIZER_SEEDS):
                raise ValueError("Hard screening exceeded the frozen opportunity")
            for entry in screening:
                pack = entry["pack"]
                artifacts[identity(pack)] = pack
            if "pack" in record:
                pack = record["pack"]
                artifacts[identity(pack)] = pack
                first, second = plan["ablation"]["final_order"][seed]
                required_visits = [f"final-{seed}-{i}-{name}" for i, name in
                                   enumerate((first, second, second, first), 1) if name == arm]
                if (record["visits"] != required_visits or set(required_visits) - data["visits"].keys()
                        or pack["total_file_bytes"] != record["candidate"]["encoded_bytes"]
                        or pack["unit_map"] != record["candidate"]["allocation"]):
                    raise ValueError("Missing independent deployment visits or mismatched encoded proposal")
                if arm == "hard_verified":
                    slot = OPTIMIZER_SEEDS.index(record["candidate"]["seed"])
                    if (not screening or screening[-1]["rejected"] or screening[-1]["pack"] != pack
                            or pack["total_file_bytes"] > data["plan"]["ablation"]["hard_file_caps"][slot]):
                        raise ValueError("Published hard selection is missing its matching passing screen")
                    accepted[screening[-1]["visit"]] = pack
            elif record.get("outcome") != "no eligible output":
                raise ValueError("An exhausted selection outcome is missing")
    seen = set()
    from .pack import verify

    original = ROOT / signed["config"]["model"]["path"]
    for key, row in data["visits"].items():
        pack = artifacts.get((row["gguf_sha256"], Path(row["gguf_path"]).resolve()))
        if not pack:
            raise ValueError(f"Corrective visit has no artifact receipt: {key}")
        key_identity = identity(pack)
        if key_identity not in seen:
            path = Path(pack["path"])
            if path.stat().st_size != pack["total_file_bytes"] or sha256(path) != pack["sha256"]:
                raise ValueError(f"Corrective artifact bytes changed: {key}")
            if "unit_map" in pack:
                inventory = verify(path, original, pack["unit_map"], signed["config"])
                if any(pack.get(k) != value for k, value in inventory.items()):
                    raise ValueError(f"Corrective artifact tensor layout differs: {key}")
            seen.add(key_identity)
        if row["status"] == "another failure":
            if key in accepted:
                raise ValueError("An invalid screening visit cannot certify memory")
        else:
            measured = verified_visit(data, MANIFEST, key, pack, raw_root=RAW)
            if key in accepted and not decision(measured, pilot.CAP)[0]:
                raise ValueError("A hard selection exceeds the authoritative screening cap")
    if set(accepted) - data["visits"].keys():
        raise ValueError("A published hard selection has no screening receipt")
    print(f"Verified raw receipts and artifact hashes for {len(data['visits'])} corrective visits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "ablation", "matched", "verify", "all"))
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    signed = read(pilot.SIGNOFF)
    planned, draws = study_artifacts()
    if args.stage == "verify":
        verify_records(read(MANIFEST), planned)
        return
    deadline = args.deadline
    if not deadline and PLAN.exists():
        deadline = datetime.fromisoformat(read(PLAN)["plan"]["deadline"])
    if deadline is None or deadline.tzinfo is None:
        raise ValueError("An explicit timezone-aware study deadline is required")
    plan = frozen_plan(signed, planned, draws, deadline)
    if args.stage == "freeze":
        print(f"Frozen corrective protocol and development penalty {plan['ablation']['lambda']}")
        return
    if not MANIFEST.exists() and disk_usage(ROOT).free < 19_000_000_000:
        raise OSError("The corrective run needs 19 GB of available scratch and artifact storage")
    RAW.mkdir(parents=True, exist_ok=True)

    def check_deadline():
        if datetime.now(timezone.utc) >= deadline:
            raise TimeoutError("The corrective study deadline has been reached")

    with FileLock(str(RAW / "runner.lock"), timeout=0), Awake() as guard:
        config = load_config(ROOT / "configs/phasecert.blocks.json")
        journal = pilot.PilotJournal(config, sha256(pilot.SIGNOFF), signed["frozen_prompt_token_ids"],
                                     name=NAME, raw=RAW, path=MANIFEST, plan=plan)
        journal.guard = guard
        original = Runtime(load_config(), journal)
        verify_inputs(original)
        if journal.data["inputs"] != signed["inputs"]:
            raise ValueError("Corrective workload inputs differ from the signed-off inputs")
        runtime = RequestRuntime(config, journal)
        runtime.capabilities = original.capabilities
        if args.stage in {"ablation", "all"}:
            run_ablation(runtime, signed, planned, draws, check_deadline)
        if args.stage in {"matched", "all"}:
            run_matched(runtime, planned, check_deadline)


if __name__ == "__main__":
    main()
