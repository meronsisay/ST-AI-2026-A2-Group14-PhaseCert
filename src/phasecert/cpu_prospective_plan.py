"""Freeze the prospective CPU schedule from verified historical timings and TRAIN byte ranges."""

import hashlib
from pathlib import Path
from shutil import disk_usage
from statistics import fmean

import psutil
import pyarrow.parquet as pq

from . import ram_pilot as pilot
from .config import ROOT
from .cpu_calibration import TEXT_BYTES, draw_source
from .cpu_de_study import SEEDS as OPTIMIZER_SEEDS
from .cpu_optimizer_exploratory import power_design
from .cpu_study_validation import OUTPUT as VALIDATION_OUTPUT, SPEC
from .m2_protocol import fingerprint, read
from .m2_summary import atomic_text
from .manifest import machine_info, now, sha256, write_json

NAME = "cpu-de-prospective"
MANIFESTS = ROOT / "runs/manifests"
RAW = ROOT / "runs/raw" / NAME
PLAN_PATH = MANIFESTS / f"{NAME}-plan.json"
EVIDENCE = ROOT / "runs/evidence" / f"{NAME}-plan.md"
BASE_RUNS = ("cpu-calibration-draw", "cpu-de-study-3-seed-2026121202", "cpu-de-study-3-seed-2026121203")
HISTORICAL = (2026121201, 2026121202, 2026121203)
BATCHES = {6: (2, 2, 2), 7: (3, 2, 2), 8: (3, 3, 2), 9: (3, 3, 3)}
COUNT = 7
NIGHT_SECONDS = 8 * 3600
STOP_BUFFER = 600
FOOTPRINT_MARGIN = 5_000_000
DISK_FLOOR = 4_000_000_000
RAM_FLOOR = 3_000_000_000
SCHEDULE_START = 2026121601
PRIMARY = "hard minus penalty mean headroom bytes, two completed independent visits per arm"
QUALITY = ("wikitext2", "c4", "piqa", "hellaswag", "arc_easy")
TIMING = tuple(f"{work}_{metric}" for work in ("short", "long")
               for metric in ("ttft_ms", "tpot_ms", "decode_tokens_per_second"))
DEPLOYMENT = ("peak_working_set_bytes", *TIMING)
OPT_ENDPOINTS = ("first_hit", "gap_area", "final_gap", "infeasible_fraction", "repair_moves", "seconds")
SOURCE_NAMES = (*BASE_RUNS, "p1-p5-blocks", "cpu-ram-pilot", "cpu-de-corrective-plan", "cpu-de-corrective",
                "cpu-de-corrective-results", "cpu-de-optimizer", "cpu-de-final-verified", "cpu-feasibility",
                "cpu-study-validation", "cpu-gptq-packed-ov", "m1-foundation")
CODE = ("cpu_prospective", "cpu_prospective_plan", "cpu_prospective_analysis", "cpu_study_batch",
        "cpu_study_validation", "cpu_calibration", "cpu_calibration_eval", "cpu_calibration_finish",
        "calibration_cache", "cpu_quality", "cpu_activation", "cpu_corrective", "cpu_corrective_report",
        "discrete_de", "cpu_de_study", "allocation_objective", "cpu_de_final", "solver", "ram_pilot",
        "m2_protocol", "m2_windows", "m3_stream", "runtime", "manifest", "cpu_optimizer_exploratory",
        "pack", "cpu_feasibility", "cpu_repair_smoke")


def manifest(name):
    return MANIFESTS / f"{name}.json"


def sources():
    return [*(manifest(name) for name in SOURCE_NAMES), SPEC,
            ROOT / "configs/phasecert.json", ROOT / "configs/phasecert.blocks.json",
            *(ROOT / "src/phasecert" / f"{name}.py" for name in CODE)]


def digests(paths):
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def schedule(signed, previous, count=COUNT):
    spec = signed["config"]["quality"]["train"]
    parquet = ROOT / "data/wikitext" / spec["parquet"]
    parquet_digest = sha256(parquet)
    prior = [d["draw"] for d in previous]
    if tuple(d["seed"] for d in prior) != HISTORICAL or any(d["parquet_sha256"] != parquet_digest for d in prior):
        raise ValueError("Historical random draws do not match the authorized TRAIN parquet")
    rows = pq.read_table(parquet, columns=["text"])["text"].to_pylist()
    corpus = "".join(rows).encode("utf-8")
    train = ROOT / spec["path"]
    if train.read_bytes() != corpus or sha256(train) != spec["sha256"]:
        raise ValueError("TRAIN byte provenance differs")
    blocked = [0, *(d["source_start_byte"] for d in prior)]
    selected, skipped = [], []
    for seed in range(SCHEDULE_START, SCHEDULE_START+100):
        _, sample, row, offset, eligible = draw_source(rows, seed)
        if any(abs(offset - start) < TEXT_BYTES for start in blocked):
            skipped.append({"seed": seed, "source_row": row, "source_start_byte": offset,
                            "reason": "reserved calibration byte range overlaps"})
            continue
        selected.append({"seed": seed, "source_row": row, "source_start_byte": offset,
                         "eligible_row_starts": eligible, "sha256": hashlib.sha256(sample).hexdigest(),
                         "parquet_sha256": parquet_digest})
        blocked.append(offset)
        if len(selected) == count:
            return {"draws": selected, "skipped": skipped,
                    "blocked_byte_ranges": [[start, start+TEXT_BYTES] for start in blocked[:4]],
                    "sample_byte_limit": TEXT_BYTES}
    raise ValueError("No disjoint fresh schedule in the predeclared seed stream")


def workload_cost(previous, signed, corrective, opt, validation):
    last = previous[1:]
    visit_cost = [r["seconds"] for rows in corrective["rows"] if rows["seed"] is not None for r in rows["visits"]]
    quality_cost = []
    for path in sorted(VALIDATION_OUTPUT.glob("*-scores.json")):
        saved = read(path)
        if Path(saved["artifact"]["path"]).name in ("q8_0.gguf", "qwen2.5-1.5b-instruct-fp16.gguf"):
            continue
        quality_cost.append(sum(validation["commands"][receipt["command_id"]]["wall_seconds"]
                                for task in saved["results"].values() for receipt in task["receipts"]))
    profile_cost = [sum(v["measurement"]["cost"]["command_wall_s"] for v in row["draw_profiles"].values())
                    for row in previous]
    builds = [sum(v["seconds"] for v in row.get("study_profile_builds", {}).values()) for row in last]
    phases = {name: max(sum(v["wall_seconds"] for v in row["comparison_steps"][name] if v["status"] == "complete")
                        for row in last) for name in ("prepare_calibration", "q8_baseline",
                                                       "phasecert_allocation_and_deployment",
                                                       "activation_calibration_and_deployment")}
    ablation = [sum(sum(arm["seconds"].values()) for arm in case.values())
                for case in corrective["competitive"]["pairs"].values()]
    optimizer = sum(r["seconds"] for group in opt["runs"].values() for r in group.values()) + opt["milp"]["seconds"]
    measured = {
        "reference_preparation": phases["prepare_calibration"],
        "q8_baseline": phases["q8_baseline"],
        "isolated_profiles": max(profile_cost),
        "phasecert_selection_train_pack_and_screen": phases["phasecert_allocation_and_deployment"],
        "activation_train_pack_and_scoring_excluding_unpaired_visit": (
            phases["activation_calibration_and_deployment"]-min(visit_cost)),
        "competitive_ablation_pack_screen_and_four_visits": max(ablation),
        "four_matched_native_visits": 4*fmean(visit_cost),
        "validation_two_distinct_artifacts": 2*max(quality_cost),
        "nested_optimizers_and_exact_milp": optimizer,
    }
    allowance = {"per_draw_provenance_rehash_archive_and_journal_seconds": 240,
                 "per_batch_startup_seconds": 120, "fraction_recovery": 0.10,
                 "fixed_recovery_seconds": 15*60,
                 "reason": "Allow raw replay and eviction hashing, plus rechecking and interrupted commands. Wall-clock estimate, not a bound."}
    shared = max(builds)
    per_draw = sum(measured.values())+allowance["per_draw_provenance_rehash_archive_and_journal_seconds"]
    refs = [ROOT / r["draw_reference"]["measurement"]["path"] for r in previous]
    ref_bytes = max(p.stat().st_size for p in refs)
    profile_bytes = max(v["pack"]["total_file_bytes"] for v in signed["profiles"].values())
    full_pack = signed["uniform_packs"]["q8_0"]["total_file_bytes"]
    base = signed["frozen_targets"]["packed_file_bytes_cap"]
    hard = read(manifest("cpu-de-corrective-plan"))["plan"]["ablation"]["hard_file_caps"]
    retained_per_draw = ref_bytes+160_000_000
    active_draw_packs = sum(base-r for r in signed["plan"]["packed_budget_reductions_bytes"][1:])+sum(hard)+2*full_pack
    estimates = {}
    for n, groups in BATCHES.items():
        batches = [size*per_draw+shared+allowance["per_batch_startup_seconds"] for size in groups]
        work = sum(batches)
        reserve = work*allowance["fraction_recovery"]+allowance["fixed_recovery_seconds"]
        estimates[str(n)] = {"batches": list(groups), "batch_work_seconds": batches, "work_seconds": work,
                             "recovery_seconds": reserve, "total_seconds": work+reserve,
                             "peak_extra_bytes": n*retained_per_draw+max(active_draw_packs, 2*profile_bytes),
                             "retained_extra_bytes": n*retained_per_draw,
                             "min_exact_p": 2.0**(1-n),
                             "min_initial_holm_p": {str(k): min(1, k*2.0**(1-n)) for k in (5, 6, 7, 12)}}
    return {"measured_seconds": measured, "allowance": allowance, "shared_build_seconds": shared,
            "historical_profile_seconds": profile_cost, "historical_profile_build_seconds": builds,
            "reference_bytes_per_draw": ref_bytes, "raw_allowance_bytes_per_draw": 160_000_000,
            "profile_spool_bytes": profile_bytes, "active_draw_packs_upper_bytes": active_draw_packs,
            "flat_profile_cache_bytes": sum(v["pack"]["total_file_bytes"] for v in signed["profiles"].values()),
            "disk_floor_bytes": DISK_FLOOR, "night_seconds": NIGHT_SECONDS,
            "night_stop_buffer_seconds": STOP_BUFFER, "designs": estimates}


def create_plan():
    signed = read(pilot.SIGNOFF)
    previous = [read(manifest(name)) for name in BASE_RUNS]
    bench = read(manifest("cpu-de-corrective-results"))
    opt = read(manifest("cpu-de-optimizer"))
    budget = workload_cost(previous, signed, bench, opt, read(manifest("cpu-study-validation")))
    designs = budget["designs"]
    if designs[str(COUNT)]["total_seconds"] >= 3*(NIGHT_SECONDS-STOP_BUFFER):
        raise ValueError("Frozen draw count exceeds the modeled session budget")
    calibration = schedule(signed, previous)
    seed_schedule = [r["seed"] for r in calibration["draws"]]
    boundaries = [0]
    for group in BATCHES[COUNT]:
        boundaries.append(boundaries[-1]+group)
    historical = read(manifest("cpu-de-corrective-plan"))["plan"]
    machine = machine_info()
    if any(machine[key] != signed["machine"][key] for key in
           ("processor", "physical_cores", "logical_cores", "ram_bytes", "platform")):
        raise ValueError("Prospective study requires the verified Windows benchmark device")
    return {
        "sources": digests(sources()), "created_at": now(), "hardware": machine,
        "resource_snapshot": {"free_bytes": disk_usage(ROOT).free, "available_ram_bytes": psutil.virtual_memory().available},
        "historical_calibration_seeds": list(HISTORICAL), "calibration": calibration,
        "batches": [seed_schedule[a:b] for a,b in zip(boundaries, boundaries[1:])],
        "working_set_cap_bytes": pilot.CAP, "footprint_margin_bytes": FOOTPRINT_MARGIN,
        "order_policy": "ABBA on even schedule indices (0-based), BAAB on odd indices, two fresh processes per arm",
        "workload_identity": signed["request_protocol"],
        "validation_reuse": "exact artifact SHA256, input SHA256, runtime archive, evaluator source and scoring options",
        "phase_selection_seed": opt["identity"]["plan"]["fixed_deployment_seed"],
        "optimizer_plan": opt["identity"]["plan"], "validation_protocol": read(SPEC)["protocol"],
        "budget": budget, "ablation": historical["ablation"], "training_proxy": historical["training_proxy"],
        "launch_minimum_available_ram_bytes": RAM_FLOOR,
        "statistics": {"primary": PRIMARY, "practical_headroom_bytes": 5_000_000,
                       "alpha": 0.05, "quality_endpoints": list(QUALITY),
                       "deployment_endpoints": list(DEPLOYMENT), "optimizer_endpoints": list(OPT_ENDPOINTS),
                       "holm_families": {"primary": 1, "matched_quality": 5, "matched_deployment": 7,
                                         "adaptive_vs_fixed": 6, "optimizer_controls_exploratory": 12},
                       "minimum_practical_effects": {"PPL_relative_percent": 1, "accuracy_percentage_points": 2,
                                                     "timing_relative_percent": 5, "memory_bytes": 5_000_000,
                                                     "adaptive_first_hit_generations": 5},
                       "secondary_common_budget": "descriptive on all scheduled draws",
                       "tie_rule": "exact zeros omitted from signed ranks; tied absolute differences use midranks",
                       "missing_rule": "keep all scheduled draws in descriptive counts; no numeric imputation",
                       "footprint_rule": "all four visits pass and absolute difference of two-visit mean peaks <= 5000000",
                       "nested_rule": "average 30 optimizer seeds once per calibration draw and arm",
                       "stopping": "fixed seeds, no significance-dependent stopping or replacement after preflight",
                       "power": {str(effect): power_design(tuple(BATCHES), effect=effect, sds=(10, 18, 25))
                                 for effect in (5, 10, 15)}}}


def verify_plan(plan):
    if plan["sources"] != digests(sources()):
        raise ValueError("A frozen source, benchmark receipt or execution file changed")
    if [seed for batch in plan["batches"] for seed in batch] != [r["seed"] for r in plan["calibration"]["draws"]]:
        raise ValueError("Frozen batches do not reproduce the seed schedule")
    if (len(plan["calibration"]["draws"]) != COUNT or plan["working_set_cap_bytes"] != pilot.CAP
            or plan["footprint_margin_bytes"] != FOOTPRINT_MARGIN
            or plan["optimizer_plan"]["optimizer_seeds"] != list(OPTIMIZER_SEEDS)
            or plan["ablation"]["lambda"] != 0.64 or plan["ablation"]["fitness_evaluations_per_arm_per_draw"] != 9696):
        raise ValueError("Frozen prospective protocol differs from the verified controls")


def render_plan(plan):
    b = plan["budget"]
    lines = ["# PhaseCert-DE prospective protocol", "",
             "Preparation only. The three historical random calibration draws and the fixed TRAIN prefix remain separate. "
             "The design uses the 1,600,000,000-byte measured post-exit working-set gate. The measured 5 MB footprint rule "
             "is descriptive and Windows live-ceiling limits are retained in the corrective evidence.", "",
             "| Fresh draws | Batch groups | Work h | With recovery h | Peak extra GB | Retained GB | Minimum exact p | Holm first-step lower bounds (5 / 6 / 7 / 12) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for n, d in b["designs"].items():
        lower = " / ".join(f"{v:.5f}" for v in d["min_initial_holm_p"].values())
        lines.append(f"| {n} | {d['batches']} | {d['work_seconds']/3600:.2f} | {d['total_seconds']/3600:.2f} | "
                     f"{d['peak_extra_bytes']/1e9:.2f} | {d['retained_extra_bytes']/1e9:.2f} | {d['min_exact_p']:.6f} | {lower} |")
    lines += ["", f"The frozen design uses {COUNT} draws. Eight draws fit only before the recorded recovery allowance. "
              "Each session closes admission 10 minutes before its eight-hour deadline. Work resumes in checkpoint order. "
              "A partly completed batch can span nights. Peak storage is additional use with one disposable profile spool "
              "or one draw's candidate GGUFs, whichever is larger. Allow another 4 GB of free space for operation. "
              "Archive a candidate only after its raw evidence and exact reassembly recipe are verified. "
              "Keep mismatching binaries and pause if disk becomes insufficient.", "",
              "## Cost inputs", ""]
    lines.extend(f"- {key.replace('_', ' ')} {seconds:.2f} s per draw." for key, seconds in b["measured_seconds"].items())
    lines += [f"- Shared pack materialization {b['shared_build_seconds']:.2f} s per batch.",
              "- Planning allowances add 240 s per draw and 120 s per batch, plus 10% recovery and 15 minutes fixed.",
              f"- Full 84-file cache would use {b['flat_profile_cache_bytes']/1e9:.2f} GB. "
              f"Peak single-profile file is {b['profile_spool_bytes']/1e9:.3f} GB and references are "
              f"{b['reference_bytes_per_draw']/1e9:.3f} GB per draw.",
              "", "## Frozen batches and commands", "",
              "Use the same run command to resume a stopped night before its recorded deadline. "
              "The next night continues any unfinished earlier batch before its own. "
              "A stopped launch is not a measured failure. Keep invalid attempts and follow the pinned standby recovery rule.", "",
              'Set $env:PYTHONPATH = "src" in PowerShell.', ""]
    for i, batch in enumerate(plan["batches"], 1):
        hours = b["designs"][str(COUNT)]["batch_work_seconds"][i-1]/3600
        lines += [f"- Night {i}: seeds {', '.join(map(str, batch))}. Batch work {hours:.2f} h before carries and recovery. "
                  f"Run python -B -m phasecert.cpu_prospective run --night {i} using the project venv."]
    lines += ["", "The eligible TRAIN row sampler and 20 x 512 token windows are unchanged. Advancing the candidate seed stream "
              "only rejects overlapping byte intervals before any outcomes. A tokenizer-only preflight verifies all fresh "
              "token windows against the prefix, earlier draws, the validation hashes, and each other before reference scoring.",
              "", "## Statistical protocol", "",
              "The primary endpoint is hard minus penalty mean resident-memory headroom, using the two independent final "
              "completed visits per returned artifact. Five MB is the smallest practically meaningful headroom change, "
              "consistent with the earlier measured footprint margin. The continuous endpoint reflects budget reliability "
              "without combining OOM, verifier rejection and missing outputs. Success requires both visits within cap. "
              "Report the paired binary success and confirmed-OOM outcomes with exact McNemar where both outcomes are classifiable.",
              "", "Draws are the independent units. Exact two-sided signed-rank tests omit zeros and use tied midranks. "
              "Win/Tie/Loss follows the endpoint's favorable direction using exact ties. Report paired differences, mean, "
              "sample SD and descriptive paired t intervals. Report exact binomial intervals for rate estimates. "
              "Keep unmatched and over-cap draws in the common-budget descriptive results. Analyze the matched subset "
              "separately after applying the frozen margin. No missing outcome is replaced by a fabricated memory value.",
              "", "All planned deployment and quality secondary metrics remain in their two Holm families of seven and five. "
              "For RQ C, use 30 seeds per optimizer arm and average the nested outcomes within each draw before comparing "
              "draws. The six adaptive-versus-fixed endpoints form a Holm family. The two other optimizer controls form a "
              "12-test exploratory family. A miss ranks after the last generation. References are exact per fresh profile.",
              "", "Useful effect scales are 1% relative PPL, 2 percentage points accuracy, 5% relative timing, 5 MB of "
              "resident memory or headroom, and five generations to the exact surrogate optimum. These scales do not "
              "change the exact tie rule. Fixed FP16, Q8_0, Q4_K, Q5_K and optimized GPTQ reuse pinned scores and receipts.",
              "", "Power below is favorable rejection probability for the primary test at two-sided alpha 0.05 under "
              "normal paired headroom differences. The three earlier draws had 17.60 MB paired SD. The 10, 18, and 25 MB "
              "scenarios expose sensitivity around this imprecise estimate. Complete pairs, absence of ties and the "
              "modeled symmetry are assumptions. This calculation is not a promise of significance.",
              "", "| Fresh draws | 5 MB power (SD 10 / 18 / 25 MB) | 10 MB power | 15 MB power |",
              "| --- | --- | --- | --- |"]
    power = plan["statistics"]["power"]
    for n in BATCHES:
        groups = [" / ".join(f"{r['power']:.1%}" for r in power[k] if r["n"] == n) for k in ("5", "10", "15")]
        lines.append(f"| {n} | " + " | ".join(groups) + " |")
    lines += ["", "Six and seven complete non-tied draws can reach alpha 0.05 for the primary endpoint only among the "
              "declared families. Eight can also reach it in the 5- and 6-test families. Nine can reach it in all families. "
              "Ties, unmatched draws and missing paired outcomes can raise these floors. The analysis stops at the frozen "
              "draw count or the time/resource limit, regardless of interim results.", "",
              "[Frozen manifest](../manifests/cpu-de-prospective-plan.json) | "
              "[Original comparative evidence](cpu-de-corrective.md)"]
    return "\n".join(lines)+"\n"


def freeze():
    if PLAN_PATH.exists():
        plan = read(PLAN_PATH)
        verify_plan(plan)
    else:
        plan = create_plan()
        write_json(PLAN_PATH, plan)
    report = render_plan(plan)
    if not EVIDENCE.exists() or EVIDENCE.read_text(encoding="utf-8") != report:
        atomic_text(EVIDENCE, report)
    print(f"Frozen {COUNT} fresh draws across {len(plan['batches'])} resumable batches.")

