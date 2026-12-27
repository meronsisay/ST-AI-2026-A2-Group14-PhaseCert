"""Run the bounded block-wise P6 development follow-up."""

import argparse
import csv
from collections import Counter
from itertools import combinations, product
from math import fsum
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from .block_acceptance import BlockExperiment
from .block_report import kl_args, uniform_quality, verify_profiles
from .config import CONFIG, ROOT, load_config
from .finalize import command_for, publish, quality_for, scope_for, validate_map
from .m2_protocol import Journal, fingerprint, read, verify_inputs
from .m2_windows import Awake
from .m3_search import (METRICS, WORKLOADS, acceptance, file_bytes, largest_failure,
                        predicted_kl, quality_key, relative_effects, repeatability_flags, value)
from .m3_stream import MEASUREMENT, RequestRuntime, measure, parse_visit, request_key
from .manifest import Manifest, now, sha256, write_json
from .runtime import Runtime

NAME = "p6-followup"
RAW = ROOT / "runs/raw" / NAME
PATH = ROOT / "runs/manifests" / f"{NAME}.json"
EVIDENCE = ROOT / "runs/evidence"
SIGNED = ROOT / "runs/manifests/p1-p5-blocks.json"
ABLATION = ROOT / "runs/manifests/p1-p5-block-kl-ablation.json"
M3 = ROOT / "runs/manifests/m3.json"
TIMING = EVIDENCE / "m2-timing-table.csv"
START = "df72bbc3baa46f52ff0e9097bcf5fa33e396cc4bb059453c06c3cdb12d6cd5f3"
ARMS = ("quality", "guided")
PLAN = {
    "start_map": START, "reference": "uniform q5_k", "evaluation_budget_per_arm": 6,
    "pool_per_stratum": 16, "probes_per_arm": 0,
    "moves": "All one-block moves across four formats and two-block moves with one ladder step per block.",
    "pool": "Deduplicate under-cap maps. In each size stratum, sort by predicted TRAIN KL then map SHA, "
            "then retain up to 16 in cycles of one per distinct sorted format-transition pattern.",
    "strata": "Within the historical +/-4 MiB tolerance of the start, below it, or above it and under the file cap.",
    "quality_order": "Isolated block TRAIN KL sum, then map SHA.",
    "ttft_order": "Sum seven M2 matrix-type prefill differences from the block's former depth group. "
                  "Use as a heuristic for the failing workload, then predicted KL, then map SHA.",
    "tpot_order": "No compatible block-wise TPOT ordering in this follow-up. Stop if the measured driver is TPOT.",
    "schedule": "Bracket each round by shared uniform Q5_K visits. Alternate which arm goes first. "
                "Overlap reuses the original visit and bracket but is charged once per arm.",
    "measurement": "Two archived start visits and two archived uniform visits revalidated. "
                   "One fresh process per distinct candidate, as in M3.",
    "stopping": "Spend the frozen budget in both arms. Retain valid slow samples.",
    "quality_scoring": "Score all timing, repeatability and memory passes plus each arm's closest nonpass "
                       "by worst proportional latency excess, then map SHA.",
    "selection": "Enforce both caps, all four latency means, repeatability and the historical TRAIN KL limit. "
                 "Choose lowest measured TRAIN KL, then map SHA, among eligible maps in each arm.",
    "commit": "Apply the unchanged M3 numeric cap to the post-exit peak, as for the signed-off block run.",
    "held_out": "No frozen held-out timing workload/protocol is present. No holdout access in this runner.",
}


def source_hashes(signed):
    names = {*signed["historical_sha256"],
             *(path.relative_to(ROOT).as_posix() for path in (SIGNED, ABLATION, TIMING)),
             "runs/evidence/p1-p5-blocks.md", "runs/evidence/p1-p5-blocks-comparison.csv",
             "runs/evidence/m3-comparison.csv", "paper/draft.md"}
    return {name: sha256(ROOT / name) for name in sorted(names)}


class FollowupJournal(Journal):
    def __init__(self, signed, m3, *, name=NAME, raw=None, path=None, plan=PLAN, preserve=None):
        raw = RAW if raw is None else raw
        path = PATH if path is None else path
        self.receipts, self.results = raw / "commands", raw / "records"
        self.job_key = self.guard = None
        for directory in (self.receipts, self.results):
            directory.mkdir(parents=True, exist_ok=True)
        previous = read(path) if path.is_file() else None
        if previous is not None:
            # Clear handoffs before checking sources or reading raw commands.
            previous.update(status="resume verification pending", final_selection=None, finalization=[],
                            candidate_map_ids_for_protocol_freeze=[], comparison=None)
            write_json(path, previous)
        targets = {**m3["frozen_targets"], "commit_observation": "post_exit_lifetime_max"}
        identity = {"config": signed["config"], "plan": plan, "frozen_targets": targets,
                    "request_protocol": MEASUREMENT, "frozen_prompt_token_ids": signed["frozen_prompt_token_ids"],
                    "preserved_sha256": (preserve or source_hashes)(signed)}
        if previous is not None:
            if any(previous[key] != item for key, item in identity.items()):
                raise ValueError("P6 follow-up source, protocol, or frozen settings changed")
            previous["commands"] = [read(path) for path in sorted(self.receipts.glob("*.json"))]
        Manifest.__init__(self, name, signed["config"], raw_root=raw, previous=previous)
        self.data.update(identity, p6="pending")
        self.data.setdefault("selection_run_id", uuid4().hex)
        self.save()


def pilot(signed, m3, model):
    if (signed["status"] != "complete" or m3["status"] != "complete"
            or signed["final_selection"]["map_id"] != START
            or signed["inputs"] != m3["inputs"] or signed["references"] != m3["references"]
            or signed["request_protocol"] != MEASUREMENT or m3["request_protocol"] != MEASUREMENT
            or signed["frozen_prompt_token_ids"] != m3["frozen_prompt_token_ids"]
            or signed["frozen_targets"]["commit_observation"] != "post_exit_lifetime_max"
            or any(signed["frozen_targets"][k] != m3["frozen_targets"][k]
                   for k in ("packed_file_bytes_cap", "peak_commit_bytes"))):
        raise ValueError("Signed-off start and M3 protocol, input provenance or caps differ")
    ablation = read(ABLATION)
    if (ablation["status"] != "complete" or ablation["plan"]["source_manifest_sha256"] != sha256(SIGNED)
            or ablation["inputs"] != signed["inputs"]):
        raise ValueError("Archived matched KL ablation provenance differs from the sign-off")
    verify_profiles(signed)
    uniform_metrics, _ = uniform_quality(signed)
    results = {}
    archives = {"start": signed["final_selection"], "uniform": signed["reference_finalization"]}
    bind = {"start": {"candidate-1-1": True, "candidate-1-2": True},
            "uniform": {"uniform-1": False, "uniform-2": True}}
    for name, archived in archives.items():
        map_id = archived["map_id"]
        packed = signed["verified_maps"][START] if name == "start" else signed["uniform_packs"]["q5_k"]
        verdict = validate_map(signed, model, map_id, packed, bind[name], mode="memory")
        if not verdict["eligible"] or verdict != archived:
            raise ValueError(f"The archived {name} cannot be revalidated")
        results[name] = {"pack": packed, "verdict": verdict, "visits": {
            label: signed["request_visits"][label]["measurement"] for label in bind[name]}}
    packed = results["start"]["pack"]
    metrics, _ = quality_for(signed, packed, signed["measured_quality"][START], kl_args(signed, packed["path"]))
    results["start"]["train"], results["uniform"]["train"] = metrics, uniform_metrics
    return results


def scenario(visits, targets):
    flags = [repeatability_flags(visit, targets["rule"]["same_prompt_relative_spread_limit"]) for visit in visits]
    driver = None if any(flags) else largest_failure(visits, targets["latency"])
    all_pass = all(value(visit, work, metric) <= targets["latency"][work][metric]
                   for visit in visits for work in WORKLOADS for metric in METRICS)
    return {"repeatability_flags": flags, "driver": driver, "start_passes": not any(flags) and all_pass}


def ordering_inputs(signed, m3):
    if m3["m2_hashes"]["m2-timing-table.csv"] != sha256(TIMING):
        raise ValueError("M2 timing table differs from M3 provenance")
    with TIMING.open(encoding="utf-8-sig", newline="") as stream:
        timing = {(int(row["workload"]), row["unit"], row["format"]): float(row["prefill_delta_ms"])
                  for row in csv.DictReader(stream)}
    groups = m3["config"]["units"]
    baseline = signed["profile_baseline"]["metrics"]["mean_kl"]["mean"]
    config = signed["config"]
    loss, prefill = {}, {}
    for unit, entry in config["units"].items():
        loss[unit], prefill[unit] = {}, {}
        layer, = entry["layers"]
        grouped = [group for group, spec in groups.items() if layer in spec["layers"]
                   and group.split("@")[0] in entry["matrices"]]
        if len(grouped) != len(entry["matrices"]):
            raise ValueError(f"Missing or duplicate former M2 groups for {unit}")
        for fmt in config["formats"]:
            loss[unit][fmt] = (0.0 if fmt == "q8_0" else
                              signed["profiles"][f"{unit}-{fmt}"]["metrics"]["mean_kl"]["mean"] - baseline)
            prefill[unit][fmt] = {work: fsum(timing[tokens, group, fmt] for group in grouped)
                                  for work, tokens in WORKLOADS.items()}
    return loss, baseline, prefill


def stratified_shortlist(rows, limit):
    occurrences = Counter()
    ranked = []
    for row in sorted(rows, key=quality_key):
        signature = tuple(sorted(tuple(change) for change in row["changes"].values()))
        ranked.append((occurrences[signature], row))
        occurrences[signature] += 1
    return [row for _, row in sorted(ranked, key=lambda item: item[0])[:limit]]


def freeze_pool(start, formats, encoded, fixed, overhead, loss, baseline, prefill, targets):
    original = file_bytes(start, encoded, fixed, overhead)
    available = {"matched": {}, "smaller": {}, "larger_under_cap": {}}
    cap, tolerance = targets["packed_file_bytes_cap"], targets["rule"]["packed_tolerance_bytes"]
    units = sorted(start)
    adjacent = {unit: [fmt for fmt in formats if abs(formats.index(fmt)-formats.index(start[unit])) == 1]
                for unit in units}
    singles = ({unit: fmt} for unit in units for fmt in formats if fmt != start[unit])
    pairs = ({a: x, b: y} for a, b in combinations(units, 2) for x, y in product(adjacent[a], adjacent[b]))
    for changes in (row for moves in (singles, pairs) for row in moves):
        unit_map = {**start, **changes}
        size = file_bytes(unit_map, encoded, fixed, overhead)
        if size > cap:
            continue
        delta = size - original
        stratum = "matched" if abs(delta) <= tolerance else "smaller" if delta < 0 else "larger_under_cap"
        map_id = fingerprint(unit_map)
        available[stratum][map_id] = {"map_id": map_id, "unit_map": unit_map, "stratum": stratum,
            "changes": {unit: [start[unit], fmt] for unit, fmt in changes.items()},
            "encoded_file_bytes": size, "file_delta_bytes": delta,
            "predicted_train_kl": predicted_kl(unit_map, loss, baseline),
            "prefill_ordering_signal_ms": {work: fsum(prefill[unit][fmt][work]-prefill[unit][start[unit]][work]
                                                for unit, fmt in changes.items()) for work in WORKLOADS}}
    pool = [row for stratum in available.values() for row in
            stratified_shortlist(stratum.values(), PLAN["pool_per_stratum"])]
    return pool, {name: len(rows) for name, rows in available.items()}


def freeze_design(data, signed, m3, controls):
    targets = data["frozen_targets"]
    detected = scenario(list(controls["start"]["visits"].values()), targets)
    design = {"frozen_targets": targets, "request_protocol": MEASUREMENT,
              "frozen_prompt_token_ids": data["frozen_prompt_token_ids"], "rules": PLAN,
              "source_sha256": data["preserved_sha256"], "starting_scenario": detected,
              "pool": [], "orders": {arm: [] for arm in ARMS}}
    driver = detected["driver"]
    if driver and driver["metric"] == "ttft_ms":
        loss, baseline, prefill = ordering_inputs(signed, m3)
        pool, totals = freeze_pool(controls["start"]["pack"]["unit_map"], signed["config"]["formats"],
            signed["encoded_block_bytes"], signed["fixed_tensor_bytes"], signed["gguf_non_tensor_bytes"],
            loss, baseline, prefill, targets)
        prefill_key = lambda row: (row["prefill_ordering_signal_ms"][driver["workload"]], *quality_key(row))
        design.update(pool=pool, legal_counts_by_stratum=totals,
                      orders={"quality": [row["map_id"] for row in sorted(pool, key=quality_key)],
                              "guided": [row["map_id"] for row in sorted(pool, key=prefill_key)]})
    return design


def worst_excess(row, targets):
    return max(-row["margins"][work][metric]/targets["latency"][work][metric]
               for work in WORKLOADS for metric in METRICS)


def schedule(design):
    budget = PLAN["evaluation_budget_per_arm"]
    for index, pair in enumerate(zip(*(design["orders"][arm][:budget] for arm in ARMS)), 1):
        yield index, dict(zip(ARMS, pair)), ARMS if index % 2 else ARMS[::-1]


def replay_visit(data, packed, label):
    prompts = data["frozen_prompt_token_ids"]
    receipt = data["request_visits"][label]
    key = request_key(data["inputs"], packed, label, prompts, scope_for(data))
    command = command_for(data, receipt, key, "server")
    result = parse_visit(command, packed, prompts)
    if receipt["timing"] is not True or receipt["measurement"] != result:
        raise ValueError(f"P6 visit {label} does not replay against its raw evidence")
    return result


def visit_label(map_id):
    return f"candidate-{map_id[:12]}"


def measured_rows(data, design, uniform):
    targets = data["frozen_targets"]
    pool = {row["map_id"]: row for row in design["pool"]}
    observed = {}
    rows = {arm: [] for arm in ARMS}
    for index, choices, order in schedule(design):
        before, after = (replay_visit(data, uniform, f"r{index}-uniform-{edge}") for edge in ("before", "after"))
        for arm in order:
            chosen = choices[arm]
            packed = data["verified_maps"][chosen]
            if chosen not in observed:
                label = visit_label(chosen)
                result = replay_visit(data, packed, label)
                effects, flags = relative_effects(result, before, after, targets["rule"]["reference_drift_flag"])
                receipt = data["request_visits"][label]
                latency = {work: {metric: value(result, work, metric) for metric in METRICS} for work in WORKLOADS}
                margins = {work: {metric: targets["latency"][work][metric] - latency[work][metric]
                                  for metric in METRICS} for work in WORKLOADS}
                size, peak = packed["total_file_bytes"], result["post_exit_peak_commit_bytes"]
                repeats = repeatability_flags(result, targets["rule"]["same_prompt_relative_spread_limit"])
                reasons = acceptance({**result, "peak_commit_bytes": peak}, targets["train_kl"], targets, True, repeats)
                if size > targets["packed_file_bytes_cap"]:
                    reasons.append("actual packed file bytes above cap")
                observed[chosen] = {**pool[chosen], "first_arm": arm, "physical_round": index,
                    "timing_command_id": receipt["command_id"], "visit_label": label,
                    "actual_packed_bytes": size, "peak_commit_bytes": peak, "latency": latency,
                    "margins": margins, "effect_relative_to_uniform": effects, "drift_flags": flags,
                    "timing_reasons": reasons}
            item = observed[chosen]
            rows[arm].append({**item, "position": index, "reused": item["first_arm"] != arm})
    return rows


def scoring_ids(rows, targets):
    result = set()
    for entries in rows.values():
        result.update(row["map_id"] for row in entries if not row["timing_reasons"])
        misses = [row for row in entries if row["timing_reasons"]]
        if misses:
            result.add(min(misses, key=lambda row: (worst_excess(row, targets), row["map_id"]))["map_id"])
    return sorted(result)


def comparison(rows, data, verdicts):
    result = {}
    for arm, entries in rows.items():
        enriched = []
        for row in entries:
            map_id = row["map_id"]
            quality = data["measured_quality"].get(map_id)
            verdict = verdicts.get(map_id)
            enriched.append({**row, "eligible": bool(verdict and verdict["eligible"]),
                             "reasons": verdict["reasons"] if verdict else row["timing_reasons"],
                             "train": quality["metrics"] if quality else None,
                             "quality_command_id": quality["record"]["command_id"] if quality else None})
        passing = [row for row in enriched if row["eligible"]]
        best = min(passing, key=lambda row: (row["train"]["mean_kl"]["mean"], row["map_id"]), default=None)
        closest = min(enriched, key=lambda row: (worst_excess(row, data["frozen_targets"]), row["map_id"]), default=None)
        result[arm] = {"evaluations": enriched, "probes": 0, "best_map_id": best["map_id"] if best else None,
                       "closest_latency_map_id": closest["map_id"] if closest else None,
                       "passing_map_ids": [row["map_id"] for row in passing]}
    id_sets = [{row["map_id"] for row in result[arm]["evaluations"]} for arm in ARMS]
    return {"arms": result, "overlap": sorted(set.intersection(*id_sets)), "set_changed": id_sets[0] != id_sets[1],
            "unique_candidate_visits": len(set.union(*id_sets)),
            "shared_uniform_visits": sum(label.endswith(("-uniform-before", "-uniform-after"))
                                         for label in data["request_visits"])}


class Followup(BlockExperiment):
    def visit(self, packed, label):
        if label not in self.data["request_visits"]:
            self.journal.guard.check()
            self.runtime.verify_input(packed)
            self.announce(f"Streaming {label}")
            self.data["request_visits"][label] = measure(self.runtime, packed, label,
                self.data["frozen_prompt_token_ids"], scope=scope_for(self.data))
            self.journal.save()

    def run_development(self, signed, controls, design):
        data = self.data
        self.encoded = signed["encoded_block_bytes"]
        self.fixed, self.overhead = signed["fixed_tensor_bytes"], signed["gguf_non_tensor_bytes"]
        data["fixed_tensors"] = {name: tuple(spec) for name, spec in signed["fixed_tensors"].items()}
        pool = {row["map_id"]: row for row in design["pool"]}
        uniform = controls["uniform"]["pack"]
        for index, choices, order in schedule(design):
            with self.stage(f"round-{index}") as pending:
                if not pending:
                    continue
                packed = {}
                for map_id in dict.fromkeys(choices.values()):
                    item = self.temporary_pack(f"r{index}-{map_id[:12]}", pool[map_id]["unit_map"])
                    if (item["total_file_bytes"] != pool[map_id]["encoded_file_bytes"]
                            or item["total_file_bytes"] > data["frozen_targets"]["packed_file_bytes_cap"]):
                        raise ValueError("Candidate packed bytes differ from the frozen pool")
                    packed[map_id] = data["verified_maps"][map_id] = item
                self.journal.save()
                self.visit(uniform, f"r{index}-uniform-before")
                for arm in order:
                    chosen = choices[arm]
                    self.visit(packed[chosen], visit_label(chosen))
                self.visit(uniform, f"r{index}-uniform-after")
        rows = measured_rows(data, design, uniform)
        quality_ids = scoring_ids(rows, data["frozen_targets"])
        for map_id in quality_ids:
            with self.stage(f"train-{map_id[:12]}") as pending:
                if pending:
                    data["measured_quality"][map_id] = self.measure_quality(
                        map_id[:12], data["verified_maps"][map_id])
                    self.journal.save()
        candidates = [(map_id, data["verified_maps"][map_id], {visit_label(map_id): True}, None)
                      for map_id in quality_ids]
        publish(data, self.journal.save, self.model, candidates, mode="repair", quality_args=self.kl_args)
        verdicts = {row["map_id"]: row for row in data["finalization"]}
        if any(not verdict.get("visits") for verdict in verdicts.values()):
            raise ValueError("Required candidate evidence failed final validation")
        data["comparison"] = comparison(rows, data, verdicts)
        self.journal.save()


def execute():
    from .p6_report import export

    signed, m3 = read(SIGNED), read(M3)
    journal = FollowupJournal(signed, m3)
    data = journal.data
    awake = journal.guard = Awake()
    data.setdefault("execution_state", []).append(awake.record)
    data.update(status="running", blocker=None)
    journal.save()
    try:
        with awake:
            pinned = Runtime(load_config(CONFIG), journal)
            m1, model = verify_inputs(pinned)
            config = load_config(ROOT / "configs/phasecert.blocks.json")
            if (signed["inputs"] != data["inputs"] or config != data["config"]
                    or any(config[key] != item for key, item in pinned.config.items() if key != "units")
                    or "llama-server.exe" not in data["inputs"]["runtime_binaries"]):
                raise ValueError("Verified inputs or block configuration differ from the sign-off")
            controls = pilot(signed, m3, model)
            data["archived_controls"] = controls
            design = freeze_design(data, signed, m3, controls)
            if "design" in data and data["design"] != design:
                raise ValueError("Previously frozen development design differs")
            data.setdefault("frozen_at", now())
            data["design"], data["design_sha256"] = design, fingerprint(design)
            freeze_path = RAW / "frozen-development.json"
            if freeze_path.exists() and read(freeze_path) != design:
                raise ValueError("Saved development freeze differs")
            write_json(freeze_path, design)
            journal.save()
            runtime = RequestRuntime(config, journal)
            runtime.capabilities = pinned.capabilities
            if design["pool"]:
                Followup(journal, runtime, m1, model, read(ROOT / "runs/manifests/m2.json"), m3).run_development(
                    signed, controls, design)
            awake.check()
        data["status"] = "complete" if design["pool"] else "no comparable repair scenario"
        return 0
    except (Exception, KeyboardInterrupt) as error:
        data.update(status="blocked", blocker=str(error) or type(error).__name__, final_selection=None,
                    finalization=[], comparison=None, candidate_map_ids_for_protocol_freeze=[])
        print(f"P6 follow-up stopped: {data['blocker']}", flush=True)
        return 2
    finally:
        data["finished_at"] = now()
        journal.save()
        export(data)


def main():
    from .p6_report import verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="replay saved receipts without launching the runtime")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return verify() if args.verify else execute()
