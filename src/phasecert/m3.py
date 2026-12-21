"""Run the development-only PhaseCert repair comparison with durable receipts."""

import argparse
import csv
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from filelock import FileLock

from .config import ROOT, load_config
from .finalize import publish, scope_for
from .manifest import Manifest, now, sha256, write_json
from .m2 import Runner
from .m2_analysis import quality_table, timing_table
from .m2_protocol import MANIFEST as M2_MANIFEST
from .m2_protocol import Journal, fingerprint, read, verify_inputs
from .m2_windows import Awake
from .m3_stream import MEASUREMENT, RequestRuntime, measure
from .m3_search import (METRICS, WORKLOADS, acceptance, candidate_pool, costs, file_bytes, initial_map,
                        largest_failure, outcome, predicted_kl, relative_effects, repeatability_flags,
                        select_candidate, value)
from .pack import pack

RAW = ROOT / "runs/raw/m3"
PATH = ROOT / "runs/manifests/m3.json"
EVIDENCE = ROOT / "runs/evidence"
RULE = {"uniform": "q5_k", "uniform_visits": 2, "start_visits": 2, "memory_headroom_bytes": 64*2**20,
        "packed_tolerance_bytes": 4*2**20, "quality_tolerance_kl": 0.003,
        "candidate_pool": 48, "evaluations_per_arm": 6, "decode_probes": 3,
        "allocation_retry": "up to three 32 MiB packed-budget reductions if either start visit exceeds the measured commit cap",
        "same_prompt_relative_spread_limit": 0.20, "reference_drift_flag": 0.10,
        "target_rule": "maximum of two uniform Q5_K visit means for each latency metric",
        "memory_rule": "maximum live lifetime commit across two uniform Q5_K visits plus 64 MiB",
        "quality_rule": "measured uniform TRAIN KL plus 0.003",
        "packed_budget_rule": "uniform Q5_K file bytes, including the fixed tensors and GGUF overhead once",
        "violation_rule": "the same metric must exceed its target on both starting visits",
        "retry": "one retry of a failed instrument/invalid power or sleep receipt. No valid slow sample is dropped",
        "repeatability": "flag pair spread above 20% of their mean for either repeat of a prompt; a flagged candidate cannot pass",
        "drift": "fresh same-start references bracket each paired round. Flag >10% change, retain raw results and disclose drift"}


class M3Journal(Journal):
    def __init__(self, config):
        self.receipts, self.results = RAW / "commands", RAW / "records"
        self.job_key = self.guard = None
        self.receipts.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)
        previous = read(PATH) if PATH.exists() else None
        if previous is not None:
            if previous["config"] != config:
                raise ValueError("M3 checkpoint configuration or predeclared rules differ")
            if previous["predeclared_rules"] != RULE or previous["request_protocol"] != MEASUREMENT:
                if previous.get("request_visits") or previous.get("frozen_targets"):
                    raise ValueError("Cannot revise a verified M3 protocol or frozen targets")
                previous.setdefault("instrumentation_revisions", []).append({"previous_protocol": previous["request_protocol"],
                    "previous_rules": previous["predeclared_rules"], "previous_blocker": previous.get("blocker"), "at": now()})
            previous["commands"] = [read(p) for p in sorted(self.receipts.glob("*.json"))]
            clear_selection(previous)
        Manifest.__init__(self, "m3", config, raw_root=RAW, previous=previous)
        self.data.setdefault("selection_run_id", uuid4().hex)
        self.data.update(predeclared_rules=RULE, request_protocol=MEASUREMENT, p6="pending")


def verify_m2(journal):
    m2 = read(M2_MANIFEST)
    if m2["status"] != "complete" or m2["inputs"] != journal.data["inputs"] or m2["p6"] != "pending":
        raise ValueError("M2 state or pinned inputs do not match M3")
    hashes = {"manifest": sha256(M2_MANIFEST), "evidence": sha256(EVIDENCE / "m2.md")}
    for file, expected in (("m2-timing-table.csv", list(timing_table(m2))),
                           ("m2-quality-table.csv", list(quality_table(m2)))):
        path = EVIDENCE / file
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if rows != [{key: "" if value is None else str(value) for key, value in row.items()} for row in expected]:
            raise ValueError(f"{file} differs from the complete M2 records")
        hashes[file] = sha256(path)
    if "m2_hashes" in journal.data and journal.data["m2_hashes"] != hashes:
        raise ValueError("M2 artifacts changed across M3 continuations")
    journal.data["m2_hashes"] = hashes
    journal.save()
    return m2


class Experiment(Runner):
    def __init__(self, journal, runtime, m1, m2, model):
        super().__init__(journal, runtime, m1, model)
        self.m2 = m2
        self.data.setdefault("request_visits", {})
        self.data.setdefault("verified_maps", {})
        self.data.setdefault("measured_quality", {})
        self.encoded, self.loss, self.prefill, self.decode, self.fixed, self.overhead = costs(
            list(quality_table(m2)), list(timing_table(m2)))
        self.baseline_kl = m2["quality_baseline"]["metrics"]["mean_kl"]["mean"]

    def request_visit(self, packed, label):
        self.journal.guard.check()
        self.runtime.verify_input(packed)
        self.announce(f"Streaming {label}")
        # The first uniform visit binds the tokenizer. Keep its identity stable on resume.
        prompts = None if label == "uniform-1" else self.data["frozen_prompt_token_ids"]
        receipt = measure(self.runtime, packed, label, prompts, scope=scope_for(self.data))
        self.data["request_visits"][label] = receipt
        if prompts is None:
            self.data["frozen_prompt_token_ids"] = receipt["measurement"]["prompt_ids"]
        self.journal.save()
        return receipt

    def uniform(self, *, verify_only=False):
        packed = self.m1_pack(RULE["uniform"])
        self.data["uniform_pack"] = packed
        self.journal.save()
        self.request_visit(packed, "uniform-1")
        if not verify_only:
            self.request_visit(packed, "uniform-2")

    def size(self, unit_map):
        return file_bytes(unit_map, self.encoded, self.fixed, self.overhead)

    def temporary_pack(self, label, unit_map):
        self.journal.guard.check()
        map_id = fingerprint(unit_map)
        path = RAW / "models" / f"{map_id}.gguf"
        receipt = RAW / "maps" / f"{map_id}.json"
        if receipt.is_file() and path.is_file():
            result = read(receipt)
            if result["unit_map"] != unit_map or result["map_id"] != map_id:
                raise ValueError("Cached M3 unit map differs")
            self.runtime.verify_input(result)
        else:
            if shutil.disk_usage(RAW).free < 3*self.model.stat().st_size:
                raise RuntimeError("Insufficient workspace disk for verified M3 packing")
            path.parent.mkdir(exist_ok=True)
            self.announce(f"Packing {label} ({map_id[:12]})")
            start = perf_counter()
            with self.journal.job(f"pack-{map_id}"):
                result = pack(unit_map, path, runtime=self.runtime)
            result = {**self.bytes_by_category(result), "map_id": map_id, "unit_map": unit_map,
                      "map_sha256": map_id, "packing_seconds": perf_counter()-start, "verified_at": now()}
            for unit, fmt in unit_map.items():
                if result["unit_bytes"][unit] != self.encoded[unit][fmt]:
                    raise ValueError(f"M3 readback encoded size differs from M2 for {unit}/{fmt}")
            if (result["total_file_bytes"] != self.size(unit_map) or result["fixed_tensor_bytes"] != self.fixed
                    or result["gguf_non_tensor_bytes"] != self.overhead):
                raise ValueError("M3 packed size or fixed bytes differ from M2 accounting")
            if receipt.is_file() and result["sha256"] != read(receipt)["sha256"]:
                raise ValueError("Rebuilt M3 GGUF differs from its verified receipt")
            write_json(receipt, result)
        self.data["verified_maps"][map_id] = result
        self.journal.save()
        return result

    def quality(self, label, packed):
        map_id = fingerprint(packed["unit_map"])
        result = self.measure_quality(label, packed)
        self.data["measured_quality"][map_id] = result
        self.journal.save()
        return result

    def repeat_flags(self, visit):
        return repeatability_flags(visit, RULE["same_prompt_relative_spread_limit"])

    def freeze(self):
        packed = self.data["uniform_pack"]
        if self.size(packed["unit_map"]) != packed["total_file_bytes"]:
            raise ValueError("Uniform control disagrees with M2 byte accounting")
        reference = [self.data["request_visits"][label]["measurement"] for label in ("uniform-1", "uniform-2")]
        if any(self.repeat_flags(visit) for visit in reference):
            raise ValueError("An observed uniform reference exceeds the frozen same-prompt repeatability limit")
        quality = self.quality("uniform-q5", packed)["metrics"]["mean_kl"]["mean"]
        targets = {"latency": {work: {metric: max(value(v, work, metric) for v in reference)
                                       for metric in METRICS} for work in WORKLOADS},
                   "peak_commit_bytes": max(v["peak_commit_bytes"] for v in reference) + RULE["memory_headroom_bytes"],
                   "commit_observation": "post_exit_lifetime_max",
                   "packed_file_bytes_cap": packed["total_file_bytes"], "train_kl": quality+RULE["quality_tolerance_kl"],
                   "uniform_visits": ["uniform-1", "uniform-2"], "rule": RULE}
        existing = self.data.get("frozen_targets")
        if existing is not None and {key: existing[key] for key in targets} != targets:
            raise ValueError("Frozen reference-derived targets changed")
        self.data["frozen_targets"] = existing or {**targets, "frozen_at": now()}
        self.data["frozen_target_sha256"] = fingerprint(self.data["frozen_targets"])
        write_json(RAW / "frozen-targets.json", self.data["frozen_targets"])
        self.journal.save()

    def allocate(self):
        targets = self.data["frozen_targets"]
        formats = self.config["formats"]
        attempts = self.data.setdefault("starting_attempts", {})
        for index in range(4):
            cap = targets["packed_file_bytes_cap"] - index*32*2**20
            units = initial_map(self.loss, self.encoded, self.fixed, self.overhead, cap, formats)
            packed = self.temporary_pack(f"start-{index}", units)
            labels = [f"start-{index}-{rep}" for rep in (1, 2)]
            visits = [self.request_visit(packed, label)["measurement"] for label in labels]
            peak = max(visit["post_exit_peak_commit_bytes"] for visit in visits)
            attempts[str(index)] = {"map_id": packed["map_id"], "packed_budget": cap, "visit_labels": labels,
                                    "peak_commit_bytes": peak, "memory_feasible": peak <= targets["peak_commit_bytes"]}
            self.journal.save()
            if peak > targets["peak_commit_bytes"]:
                continue
            kl_result = self.quality("start", packed)
            self.data["starting_allocation"] = {"map_id": packed["map_id"], "pack": packed, "visit_labels": labels,
                "predicted_train_kl": predicted_kl(units, self.loss, self.baseline_kl),
                "measured_train_kl": kl_result["metrics"]["mean_kl"]["mean"], "peak_commit_bytes": peak,
                "repeatability_flags": [self.repeat_flags(visit) for visit in visits]}
            driver = largest_failure(visits, targets["latency"])
            if any(self.repeat_flags(visit) for visit in visits):
                description = "No repeatable starting latency violation could be verified"
                driver = None
            elif driver is None and all(value(v, work, metric) <= targets["latency"][work][metric]
                    for v in visits for work in WORKLOADS for metric in METRICS):
                description = "No repair needed. The starting map meets all development latency targets"
            elif driver is None:
                description = "No consistent measured violation across the two starts"
            else:
                description = "Matched-size reference-parity repair comparison"
            self.data["scenario"] = {"description": description, "driver": driver, "condition": "matched size",
                                     "start_meets_latency": driver is None and not any(self.repeat_flags(v) for v in visits)
                                     and all(value(v, work, metric) <= targets["latency"][work][metric]
                                             for v in visits for work in WORKLOADS for metric in METRICS)}
            self.journal.save()
            return
        raise ValueError("The predeclared allocation attempts could not pass the measured peak commit cap")

    def timing_rounds(self):
        start = self.data["starting_allocation"]["pack"]
        targets = self.data["frozen_targets"]
        driver = self.data["scenario"]["driver"]
        pool, total = candidate_pool(start["unit_map"], self.config["formats"], self.encoded, self.loss, self.prefill,
            self.decode, self.fixed, self.overhead, self.baseline_kl, targets["packed_file_bytes_cap"],
            RULE["packed_tolerance_bytes"], RULE["candidate_pool"])
        budget = min(RULE["evaluations_per_arm"], len(pool))
        if "candidate_pool" in self.data and self.data["candidate_pool"] != pool:
            raise ValueError("Candidate generator differs from the frozen pool")
        self.data.update(candidate_pool=pool, all_matched_size_pair_count=total, effective_candidate_budget=budget)
        self.data.setdefault("comparison_started_at", now())
        arms = self.data.setdefault("arms", {"quality": [], "guided": []})
        rounds = self.data.setdefault("rounds", {})
        timings = self.data.setdefault("candidate_timing", {})
        for index in range(1, budget+1):
            number = str(index)
            if rounds.get(number, {}).get("complete"):
                continue
            if number not in rounds:
                choices = {}
                for arm in arms:
                    row, role, signal = select_candidate(pool, arms[arm], arm, driver, budget, RULE["decode_probes"])
                    choices[arm] = {"candidate": row, "role": role, "ordering_signal": signal}
                rounds[number] = {"choices": choices, "started_at": now()}
                self.journal.save()
            round_record = rounds[number]
            choices = round_record["choices"]
            packed = {arm: self.temporary_pack(f"r{index}-{arm}", item["candidate"]["unit_map"]) for arm, item in choices.items()}
            matched = {arm: abs(p["total_file_bytes"]-start["total_file_bytes"]) <= RULE["packed_tolerance_bytes"]
                       and p["total_file_bytes"] <= targets["packed_file_bytes_cap"] for arm, p in packed.items()}
            if not all(matched.values()):
                raise ValueError("A verified candidate violated the frozen actual matched-size envelope")
            before_label, after_label = (f"r{index}-before", f"r{index}-after")
            self.request_visit(start, before_label)
            order = ["quality", "guided"] if index % 2 else ["guided", "quality"]
            for arm in order:
                map_id = choices[arm]["candidate"]["map_id"]
                if map_id in timings:
                    continue
                label = f"c-{map_id[:12]}"
                self.request_visit(packed[arm], label)
                timings[map_id] = {"visit_label": label, "before_reference": before_label,
                                  "after_reference": after_label, "first_arm": arm, "round": index}
                self.journal.save()
            self.request_visit(start, after_label)
            for arm in arms:
                row = choices[arm]
                map_id = row["candidate"]["map_id"]
                timing = timings[map_id]
                result, reference_before, reference_after = [self.data["request_visits"][timing[key]]["measurement"]
                    for key in ("visit_label", "before_reference", "after_reference")]
                relative, drift = relative_effects(result, reference_before, reference_after, RULE["reference_drift_flag"])
                arms[arm].append({**row, "ordinal": index, "logical_evaluations": index,
                    "failed_metric": driver if arm == "guided" else None, "reference_relative_effects": relative,
                    "repeatability_flags": self.repeat_flags(result), "drift_flags": drift, "timing": timing,
                    "observations": {work: {metric: value(result, work, metric) for metric in METRICS} for work in WORKLOADS},
                    "actual_packed_bytes": packed[arm]["total_file_bytes"], "peak_commit_bytes": result["peak_commit_bytes"],
                    "matched_size": matched[arm], "measurement_reused": timing["first_arm"] != arm})
            round_record.update(complete=True, finished_at=now(), before_reference=before_label, after_reference=after_label,
                                order=order)
            self.journal.save()

    def score(self):
        targets = self.data["frozen_targets"]
        arms = self.data["arms"]
        command = self.data["commands"]
        timing_by_map = self.data["candidate_timing"]
        for map_id in timing_by_map:
            self.quality(f"candidate-{map_id[:12]}", self.data["verified_maps"][map_id])
        comparison_start = datetime.fromisoformat(self.data["comparison_started_at"])
        for arm, history in arms.items():
            for row in history:
                map_id = row["candidate"]["map_id"]
                quality = self.data["measured_quality"][map_id]
                receipt = self.data["request_visits"][row["timing"]["visit_label"]]
                timing_command = command[receipt["command_id"]]
                quality_command = command[quality["record"]["command_id"]]
                measured = quality["metrics"]["mean_kl"]["mean"]
                reasons = acceptance(receipt["measurement"], measured, targets, row["matched_size"], row["repeatability_flags"])
                confirmed = max(datetime.fromisoformat(job["finished_at"]) for job in (timing_command, quality_command))
                row.update(measured_train_kl=measured, evaluator_kl_error=quality["metrics"]["mean_kl"]["error"],
                           pass_reasons=reasons, confirmation_elapsed_seconds=(confirmed-comparison_start).total_seconds(),
                           logical_packing_seconds=self.data["verified_maps"][map_id]["packing_seconds"],
                           logical_candidate_timing_seconds=timing_command["wall_seconds"],
                           logical_kl_seconds=quality_command["wall_seconds"])
                row["pass"] = False
        quality_ids, guide_ids = ([row["candidate"]["map_id"] for row in arms[arm]] for arm in ("quality", "guided"))
        driver = self.data["scenario"]["driver"]
        other_metric = "ttft_ms" if driver["metric"] == "tpot_ms" else "tpot_ms"
        alternative = select_candidate(self.data["candidate_pool"], [], "guided", {**driver, "metric": other_metric},
                                       self.data["effective_candidate_budget"], RULE["decode_probes"])
        summary = {"quality": outcome(arms["quality"]), "guided": outcome(arms["guided"]),
                   "order_changed": quality_ids != guide_ids, "set_changed": set(quality_ids) != set(guide_ids),
                   "overlap": len(set(quality_ids) & set(guide_ids)), "unique_candidate_timings": len(timing_by_map),
                   "shared_reference_visits": 2*len(self.data["rounds"]), "alternative_first": alternative[0]["map_id"] if alternative else None,
                   "first_choice_changes_under_alternate_phase": bool(alternative and guide_ids and alternative[0]["map_id"] != guide_ids[0]),
                   "finished_at": now()}
        summary["elapsed_seconds"] = (datetime.fromisoformat(summary["finished_at"])-comparison_start).total_seconds()
        self.data["comparison"] = summary
        self.journal.save()

    def compare(self):
        clear_selection(self.data)
        self.journal.save()
        with self.stage("uniform_and_freeze") as run:
            if run:
                self.freeze()
        if self.data.get("frozen_target_sha256") != fingerprint(self.data.get("frozen_targets")):
            raise ValueError("Frozen M3 targets differ from the committed protocol")
        with self.stage("starting_allocation") as run:
            if run:
                self.allocate()
        if not self.data["scenario"]["driver"]:
            start = self.data["starting_allocation"]
            self.data["diagnostic_start_map_id"] = start["map_id"]
            candidates = []
            if self.data["scenario"].get("start_meets_latency") is True:
                index = next((i for i, row in self.data["starting_attempts"].items()
                              if row["map_id"] == start["map_id"] and row["memory_feasible"]), None)
                candidates.append((start["map_id"], start["pack"],
                                   {f"start-{index}-{rep}": True for rep in (1, 2)} if index is not None else {}, None))
            self.publish_selection(candidates)
            return
        with self.stage("repair_timing") as run:
            if run:
                self.timing_rounds()
        with self.stage("repair_train_quality") as run:
            if run:
                self.score()
        candidates = []
        start_size = self.data["starting_allocation"]["pack"]["total_file_bytes"]
        tried = dict.fromkeys(row["candidate"]["map_id"] for history in self.data["arms"].values() for row in history)
        for map_id in tried:
            candidates.append((map_id, self.data["verified_maps"].get(map_id, {}), {f"c-{map_id[:12]}": True}, start_size))
        self.publish_selection(candidates)

    def publish_selection(self, candidates):
        result = publish(self.data, self.journal.save, self.model, candidates, mode="repair", quality_args=self.kl_args)
        verified = {row["map_id"]: row for row in self.data["finalization"]}
        if self.data.get("comparison") and self.data["scenario"]["driver"]:
            for arm, history in self.data["arms"].items():
                for row in history:
                    verdict = verified[row["candidate"]["map_id"]]
                    row.update(pass_reasons=verdict["reasons"], **{"pass": verdict["eligible"]})
                self.data["comparison"][arm] = outcome(history)
        self.journal.save()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-stream", action="store_true", help="checkpoint the first uniform development visit")
    modes.add_argument("--summarize", action="store_true")
    modes.add_argument("--validate", action="store_true", help="recheck raw receipts, reports, tests and Git status")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return run(args)


def clear_selection(data):
    data.update(candidate_map_ids_for_protocol_freeze=[], final_selection=None, finalization=[])
    for arm, history in data.get("arms", {}).items():
        for row in history:
            row.update(pass_reasons=["Final handoff validation pending"], **{"pass": False})
        if "comparison" in data:
            data["comparison"][arm] = outcome(history)


def run(args):
    if PATH.exists() and not read(PATH).get("selection_run_id"):
        if args.validate:
            from .m3_validation import validate
            validate(read(PATH), PATH, RAW, historical=True)
            return 0
        if args.summarize:
            print((EVIDENCE / "m3.md").read_text(encoding="utf-8"))
            return 0
        print("The original M3 run is historical evidence. Use phasecert.block_acceptance for a new selection.")
        return 0
    if args.validate:
        from .m3_validation import validate
        validate(read(PATH), PATH, RAW)
        return 0
    if args.summarize:
        print((EVIDENCE / "m3.md").read_text(encoding="utf-8"))
        return 0
    journal = M3Journal(load_config())
    runtime = RequestRuntime(journal.data["config"], journal)
    awake = Awake()
    journal.guard = awake
    data = journal.data
    data.update(status="running", runner_pid=os.getpid())
    data.pop("blocker", None)
    data.setdefault("execution_state", []).append(awake.record)
    journal.save()
    try:
        with awake:
            m1, model = verify_inputs(runtime)
            m2 = verify_m2(journal)
            experiment = Experiment(journal, runtime, m1, m2, model)
            experiment.uniform(verify_only=args.verify_stream)
            if not args.verify_stream:
                experiment.compare()
        data["status"] = "stream verified" if args.verify_stream else "complete"
        return 0
    except (Exception, KeyboardInterrupt) as error:
        data.update(status="blocked", blocker=str(error) or type(error).__name__)
        print(f"M3 stopped: {data['blocker']}", file=sys.stderr, flush=True)
        return 2
    finally:
        data["finished_at"] = now()
        journal.save()
        try:
            from .m3_report import export
        except ModuleNotFoundError as error:
            if error.name != "phasecert.m3_report":
                raise
        else:
            export(data)


if __name__ == "__main__":
    raise SystemExit(main())
