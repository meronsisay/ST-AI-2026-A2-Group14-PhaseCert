"""Run the bounded, strictly-smaller block-wise P6 development experiment."""

import argparse
from collections import Counter
from itertools import combinations, product
from math import fsum
from pathlib import Path

from filelock import FileLock

from . import p6_followup as base
from .config import CONFIG, ROOT, load_config
from .finalize import publish, scope_for, validate_map
from .m2_protocol import fingerprint, read, verify_inputs
from .m2_windows import Awake
from .m3_search import METRICS, WORKLOADS, acceptance, file_bytes, predicted_kl, quality_key, repeatability_flags, value
from .m3_stream import MEASUREMENT, RequestRuntime, request_key
from .manifest import now, sha256, write_json
from .p6_report import server_settings
from .runtime import Runtime

NAME = "p6-smaller-maps"
RAW = ROOT / "runs/raw" / NAME
PATH = ROOT / "runs/manifests" / f"{NAME}.json"
FREEZE = RAW / "frozen-development.json"
START_BYTES = 1_368_114_208
SEARCH, CONFIRM = 5, 1
HELD_OUT = {"authorized": False, "missing": ["fixed reserved short and long prompts or prompt IDs",
    "held-out visit/repetition and aggregation rules", "an authorized mapping from held-out workloads to acceptance limits"],
    "quality": "No authorized held-out quality role for this follow-up."}
PLAN = {
    "start": base.START, "start_file_bytes": START_BYTES, "reference": "uniform q5_k",
    "pool_limit": 48,
    "moves": "One block to any eligible format or two or three distinct blocks by one adjacent format step. "
             "Keep only mixed maps with encoded size strictly below start and within the original packed-file cap.",
    "pool": "Deduplicate by map SHA. Shortlist by one per sorted format-transition pattern per cycle, "
            "taking lowest additive TRAIN KL then map SHA within each pattern and cycle.",
    "order": {"quality": base.PLAN["quality_order"], "guided": base.PLAN["ttft_order"],
              "shared_coverage": "Within each arm's ranking, visit one representative per distinct format-transition "
                                 "pattern before repeating a pattern. Retain ranked order within each coverage cycle."},
    "search_slots_per_arm": SEARCH, "confirmation_slots_per_arm": CONFIRM, "probes": 0,
    "budget": "Every scheduled initial map charges one slot per arm, including failed gates, skips and invalid receipts. "
              "Matching maps share the same physical first visit and count once per arm. A confirmation is a fresh "
              "process and counts once for each nominating arm, even when shared. Resuming a slot adds no new charge. "
              "One retry for an invalid receipt belongs to the same slot. Retain valid slow visits.",
    "skip": "After tensor readback, skip an equal/larger or byte-mismatched physical GGUF. Charge its slot with no replacement.",
    "schedule": "Alternate arm priority by round and bracket candidate visits with shared uniform controls. "
                "Controls have no candidate budget charge and use the frozen gates diagnostically.",
    "score": "After initial timing, score all timing/memory/repeatability passes and each arm's closest valid miss. "
             "Distance is worst proportional latency excess, then map SHA.",
    "nominate": "Each arm nominates its lowest measured TRAIN KL provisional pass, then map SHA. "
                "Both first and confirmation visits must pass every latency, memory and repeatability gate, "
                "and the map must meet the unchanged measured TRAIN KL limit. The confirmation slot cannot be reused for search.",
    "held_out": HELD_OUT,
}


def preserve(signed):
    files = ("runs/manifests/p6-followup.json", "runs/evidence/p6-followup.md",
             "runs/evidence/p6-followup-comparison.csv", "runs/raw/p6-followup/frozen-development.json")
    return {**base.source_hashes(signed), **{name: sha256(ROOT / name) for name in files}}


def build_pool(start, formats, encoded, fixed, overhead, loss, baseline, prefill, packed_cap):
    size = file_bytes(start, encoded, fixed, overhead)
    units = sorted(start)
    adjacent = {unit: [fmt for fmt in formats if abs(formats.index(fmt)-formats.index(start[unit])) == 1]
                for unit in units}
    singles = ({unit: fmt} for unit in units for fmt in formats if fmt != start[unit])
    multi = (dict(zip(group, choices)) for count in (2, 3) for group in combinations(units, count)
             for choices in product(*(adjacent[unit] for unit in group)))
    unique = {}
    for moves in (singles, multi):
        for changes in moves:
            candidate_bytes = size + sum(encoded[unit][fmt] - encoded[unit][start[unit]] for unit, fmt in changes.items())
            if candidate_bytes >= size or candidate_bytes > packed_cap:
                continue
            unit_map = {**start, **changes}
            if len(set(unit_map.values())) < 2:
                continue
            map_id = fingerprint(unit_map)
            unique[map_id] = {"map_id": map_id, "unit_map": unit_map, "encoded_file_bytes": candidate_bytes,
                "estimated_bytes_saved": size - candidate_bytes,
                "changes": {unit: [start[unit], fmt] for unit, fmt in changes.items()},
                "predicted_train_kl": predicted_kl(unit_map, loss, baseline),
                "prefill_ordering_signal_ms": {work: fsum(prefill[unit][fmt][work]-prefill[unit][start[unit]][work]
                                             for unit, fmt in changes.items()) for work in WORKLOADS}}
    return base.stratified_shortlist(unique.values(), PLAN["pool_limit"]), len(unique)


def coverage_order(pool, key):
    occurrences = Counter()
    ordered = []
    for row in sorted(pool, key=key):
        signature = tuple(sorted(tuple(change) for change in row["changes"].values()))
        ordered.append((occurrences[signature], row["map_id"]))
        occurrences[signature] += 1
    return [map_id for _, map_id in sorted(ordered, key=lambda entry: entry[0])[:SEARCH]]


def freeze(data, signed, m3, prior, controls):
    start = controls["start"]["pack"]
    if (start["total_file_bytes"] != START_BYTES or prior["status"] != "complete"
            or controls != prior["archived_controls"] or prior["frozen_targets"] != data["frozen_targets"]
            or prior["request_protocol"] != MEASUREMENT or prior["inputs"] != signed["inputs"]):
        raise ValueError("Start size, archived receipts, or exact prior P6 settings differ")
    detected = base.scenario(list(controls["start"]["visits"].values()), data["frozen_targets"])
    if detected != prior["design"]["starting_scenario"]:
        raise ValueError("The archived starting failure does not replay")
    result = {"starting_scenario": detected, "rules": PLAN, "frozen_targets": data["frozen_targets"],
              "request_protocol": MEASUREMENT, "prompt_ids_sha256": fingerprint(data["frozen_prompt_token_ids"]),
              "source_sha256": data["preserved_sha256"], "pool": [], "orders": {arm: [] for arm in base.ARMS}}
    driver = detected["driver"]
    if not driver or driver["metric"] != "ttft_ms":
        return result
    loss, baseline, prefill = base.ordering_inputs(signed, m3)
    pool, legal = build_pool(start["unit_map"], signed["config"]["formats"], signed["encoded_block_bytes"],
        signed["fixed_tensor_bytes"], signed["gguf_non_tensor_bytes"], loss, baseline, prefill,
        data["frozen_targets"]["packed_file_bytes_cap"])
    def guided(row):
        return row["prefill_ordering_signal_ms"][driver["workload"]], *quality_key(row)

    result.update(pool=pool, legal_count=legal, orders={
        "quality": coverage_order(pool, quality_key),
        "guided": coverage_order(pool, guided)})
    return result


def receipts(data, packed, label, *, smaller):
    result = base.replay_visit(data, packed, label)
    targets = data["frozen_targets"]
    latency = {work: {metric: value(result, work, metric) for metric in METRICS} for work in WORKLOADS}
    peak = result["post_exit_peak_commit_bytes"]
    size = packed["total_file_bytes"]
    reasons = acceptance({**result, "peak_commit_bytes": peak}, targets["train_kl"], targets, True,
                         repeatability_flags(result, targets["rule"]["same_prompt_relative_spread_limit"]))
    if size > targets["packed_file_bytes_cap"]:
        reasons.append("actual packed bytes above frozen cap")
    if smaller and size >= START_BYTES:
        reasons.append("actual GGUF is not strictly smaller than the start")
    return {"label": label, "command_id": data["request_visits"][label]["command_id"], "latency": latency,
            "margins": {work: {metric: targets["latency"][work][metric]-latency[work][metric] for metric in METRICS}
                        for work in WORKLOADS}, "packed_bytes": size, "peak_commit_bytes": peak,
            "file_margin_bytes": targets["packed_file_bytes_cap"]-size,
            "commit_margin_bytes": targets["peak_commit_bytes"]-peak, "reasons": reasons}


def search_rows(data, design):
    pool = {row["map_id"]: row for row in design["pool"]}
    rows = {arm: [] for arm in base.ARMS}
    for arm, ids in design["orders"].items():
        for index, map_id in enumerate(ids, 1):
            packed = data["verified_maps"][map_id]
            label = base.visit_label(map_id)
            decision = {"map_id": map_id, "position": index, "packed_bytes": packed["total_file_bytes"],
                        "bytes_saved": START_BYTES-packed["total_file_bytes"],
                        "changes": pool[map_id]["changes"], "prefill_signal_ms": pool[map_id]["prefill_ordering_signal_ms"]}
            if packed["total_file_bytes"] != pool[map_id]["encoded_file_bytes"] or packed["total_file_bytes"] >= START_BYTES:
                decision.update(status="skipped", reasons=["actual size is outside the frozen smaller-map accounting"])
            elif label in data.get("invalid_visits", {}):
                decision.update(status="invalid", reasons=[data["invalid_visits"][label]])
            else:
                decision.update(status="measured", **receipts(data, packed, label, smaller=True))
            rows[arm].append(decision)
    return rows


def scoring_set(rows, targets):
    measured = {arm: [{**row, "timing_reasons": row["reasons"]} for row in items if row["status"] == "measured"]
                for arm, items in rows.items()}
    return base.scoring_ids(measured, targets)


def nominations(rows, quality, targets):
    result = {}
    for arm, items in rows.items():
        passes = [row["map_id"] for row in items if row["status"] == "measured" and not row["reasons"]
                  and quality[row["map_id"]]["metrics"]["mean_kl"]["mean"] <= targets["train_kl"]]
        result[arm] = min(passes, key=lambda key: (quality[key]["metrics"]["mean_kl"]["mean"], key), default=None)
    return result


def confirm_label(map_id):
    return f"confirm-{map_id[:12]}"


def final_inputs(data, nominees):
    return [(map_id, data["verified_maps"][map_id], {base.visit_label(map_id): True, confirm_label(map_id): True}, None)
            for map_id in dict.fromkeys(nominees.values()) if map_id and confirm_label(map_id) in data["request_visits"]]


def summarize(data, rows, nominees, finalization):
    targets = data["frozen_targets"]
    verdicts = {row["map_id"]: row for row in finalization}
    quality = data["measured_quality"]
    result = {}
    for arm, items in rows.items():
        chosen = nominees[arm]
        enriched = []
        for row in items:
            score = quality.get(row["map_id"])
            enriched.append({**row, "train": score["metrics"] if score else None,
                             "quality_command_id": score["record"]["command_id"] if score else None})
        closest = min((row for row in enriched if row["status"] == "measured"),
                      key=lambda row: (base.worst_excess(row, targets), row["map_id"]), default=None)
        confirmed = (receipts(data, data["verified_maps"][chosen], confirm_label(chosen), smaller=True)
                     if chosen and confirm_label(chosen) in data["request_visits"] else None)
        passed = bool(chosen and verdicts.get(chosen, {}).get("eligible"))
        result[arm] = {"search": enriched, "nomination": chosen, "evaluations": len(items)+bool(chosen),
                       "confirmation": confirmed, "confirmation_invalid": data.get("invalid_visits", {}).get(
                           confirm_label(chosen)) if chosen else None, "confirmed_pass": passed,
                       "closest_map_id": closest["map_id"] if closest else None}
    quality_ids, guided_ids = ([row["map_id"] for row in rows[arm]] for arm in base.ARMS)
    return {"arms": result, "order_changed": quality_ids != guided_ids, "set_changed": set(quality_ids) != set(guided_ids),
            "overlap": sorted(set(quality_ids) & set(guided_ids))}


class SmallerExperiment(base.Followup):
    def candidate_visit(self, packed, label):
        if label in self.data["invalid_visits"]:
            return
        try:
            self.visit(packed, label)
        except RuntimeError as error:
            self.journal.guard.check()
            key = request_key(self.data["inputs"], packed, label, self.data["frozen_prompt_token_ids"], scope_for(self.data))
            if not str(error).startswith(f"Two invalid attempts for {key}:"):
                raise
            self.data["invalid_visits"][label] = str(error)
            self.journal.save()

    def run_smaller(self, signed, controls, design):
        data = self.data
        self.encoded = signed["encoded_block_bytes"]
        self.fixed, self.overhead = signed["fixed_tensor_bytes"], signed["gguf_non_tensor_bytes"]
        data["fixed_tensors"] = {name: tuple(spec) for name, spec in signed["fixed_tensors"].items()}
        data.setdefault("invalid_visits", {})
        pool = {row["map_id"]: row for row in design["pool"]}
        uniform = controls["uniform"]["pack"]
        for index, choices, order in base.schedule(design):
            with self.stage(f"round-{index}") as pending:
                if not pending:
                    continue
                packed = {}
                for map_id in dict.fromkeys(choices.values()):
                    item = self.temporary_pack(map_id[:12], pool[map_id]["unit_map"], allow_size_mismatch=True)
                    data["verified_maps"][map_id] = item
                    if item["total_file_bytes"] == pool[map_id]["encoded_file_bytes"] and item["total_file_bytes"] < START_BYTES:
                        packed[map_id] = item
                self.journal.save()
                self.visit(uniform, f"r{index}-uniform-before")
                for arm in order:
                    map_id = choices[arm]
                    if map_id in packed:
                        self.candidate_visit(packed[map_id], base.visit_label(map_id))
                self.visit(uniform, f"r{index}-uniform-after")
        rows = search_rows(data, design)
        for map_id in scoring_set(rows, data["frozen_targets"]):
            with self.stage(f"train-{map_id[:12]}") as pending:
                if pending:
                    data["measured_quality"][map_id] = self.measure_quality(map_id[:12], data["verified_maps"][map_id])
                    self.journal.save()
        nominees = nominations(rows, data["measured_quality"], data["frozen_targets"])
        if data.setdefault("confirmation_nominees", nominees) != nominees:
            raise ValueError("Previously checkpointed confirmation nominations changed")
        self.journal.save()
        if any(nominees.values()):
            with self.stage("confirmation") as pending:
                if pending:
                    self.visit(uniform, "confirm-uniform-before")
                    for map_id in dict.fromkeys(nominees.values()):
                        if map_id:
                            self.candidate_visit(data["verified_maps"][map_id], confirm_label(map_id))
                    self.visit(uniform, "confirm-uniform-after")
        publish(data, self.journal.save, self.model, final_inputs(data, nominees), mode="repair", quality_args=self.kl_args)
        if any(not row.get("visits") for row in data["finalization"]):
            raise ValueError("Required confirmation evidence could not be revalidated")
        data["comparison"] = summarize(data, rows, nominees, data["finalization"])
        self.journal.save()


def execute():
    from .p6_smaller_report import export

    signed, m3, prior = read(base.SIGNED), read(base.M3), read(base.PATH)
    journal = base.FollowupJournal(signed, m3, name=NAME, raw=RAW, path=PATH, plan=PLAN, preserve=preserve)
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
            if (data["inputs"] != signed["inputs"] or config != data["config"]
                    or any(config[key] != item for key, item in pinned.config.items() if key != "units")
                    or "llama-server.exe" not in data["inputs"]["runtime_binaries"]):
                raise ValueError("Runtime or verified block inputs differ from the sign-off")
            controls = base.pilot(signed, m3, model)
            server = server_settings(m3["commands"][m3["request_visits"]["uniform-1"]["command_id"]])
            if any(server_settings(signed["commands"][key]) != server for group in controls.values()
                   for key in group["verdict"]["timing_command_ids"]):
                raise ValueError("Archived request server arguments differ from the original M3 protocol")
            data["archived_controls"] = controls
            design = freeze(data, signed, m3, prior, controls)
            if data.setdefault("design", design) != design or (FREEZE.exists() and read(FREEZE) != design):
                raise ValueError("Previously frozen smaller-map experiment differs")
            data.setdefault("frozen_at", now())
            data["design_sha256"] = fingerprint(design)
            write_json(FREEZE, design)
            journal.save()
            runtime = RequestRuntime(config, journal)
            runtime.capabilities = pinned.capabilities
            if design["pool"]:
                SmallerExperiment(journal, runtime, m1, model, read(ROOT / "runs/manifests/m2.json"), m3).run_smaller(
                    signed, controls, design)
            awake.check()
        data["status"] = "complete" if design["pool"] else "no comparable repair scenario"
        return 0
    except (Exception, KeyboardInterrupt) as error:
        data.update(status="blocked", blocker=str(error) or type(error).__name__, final_selection=None,
                    finalization=[], comparison=None, candidate_map_ids_for_protocol_freeze=[])
        print(f"Smaller-map P6 stopped: {data['blocker']}", flush=True)
        return 2
    finally:
        data["finished_at"] = now()
        journal.save()
        export(data)


def main():
    from .p6_smaller_report import verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="replay saved evidence without running llama.cpp")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RAW / "runner.lock"), timeout=0):
        return verify() if args.verify else execute()
