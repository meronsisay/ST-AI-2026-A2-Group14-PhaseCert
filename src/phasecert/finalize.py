"""Revalidate packed maps and raw evidence at the selection handoff."""

from math import isfinite
from pathlib import Path

from .config import ROOT
from .m2 import decode_kl
from .m2_protocol import check_command, fingerprint
from .m3_search import acceptance, repeatability_flags
from .m3_stream import MEASUREMENT, parse_visit, request_key
from .manifest import sha256
from .pack import verify


def scope_for(data):
    return {"run": data["selection_run_id"], "config_sha256": fingerprint(data["config"])}


def command_for(data, receipt, key, tool):
    index = receipt["command_id"]
    if type(index) is not int or index < 0:
        raise ValueError("Invalid command index")
    command = data["commands"][index]
    directory = ROOT / data["config"]["runtime"]["path"]
    if (command["command_id"] != index or receipt["key"] != key or command["job_key"] != key
            or receipt["sleep_events"] != []
            or Path(command["argv"][0]).resolve() != (directory / f"llama-{tool}.exe").resolve()):
        raise ValueError("Command receipt does not belong to this run, artifact and protocol")
    return command


def quality_for(data, packed, result, args):
    reference = data["references"]["train"]["sha256"]
    key = fingerprint({"kind": "TRAIN KL", "inputs": data["inputs"], "map": packed["map_sha256"],
                       "pack_sha256": packed["sha256"], "args": args})
    command = command_for(data, result["record"], key, "perplexity")
    if (command["argv"][1:] != args or result["reference_sha256"] != reference
            or result["pack"]["sha256"] != packed["sha256"]
            or result["pack"]["map_sha256"] != packed["map_sha256"]):
        raise ValueError("TRAIN quality receipt does not match the packed map or reference")
    logs = check_command(command)
    metrics = decode_kl(logs)
    if result["metrics"] != metrics or not isfinite(metrics["mean_kl"]["mean"]):
        raise ValueError("Invalid raw TRAIN quality measurement")
    return metrics, logs


def validate_map(data, model, map_id, packed, visits, *, mode, quality_args=None, match_bytes=None):
    if data["request_protocol"] != MEASUREMENT or mode not in ("memory", "repair"):
        raise ValueError("Unknown finalization protocol")
    targets = data["frozen_targets"]
    scope = scope_for(data)
    if not scope["run"] or not visits or len(set(visits)) != len(visits):
        raise ValueError("Missing or duplicate required visit labels")
    if (map_id != fingerprint(packed["unit_map"]) or map_id != packed["map_sha256"]
            or set(packed["unit_map"]) != set(data["config"]["units"])
            or set(packed["unit_map"].values()) - set(data["config"]["formats"])):
        raise ValueError("Packed map identity differs from the intended assignment")
    path = Path(packed["path"])
    size = path.stat().st_size
    if size != packed["total_file_bytes"] or sha256(path) != packed["sha256"]:
        raise ValueError("GGUF size or SHA256 differs from its pack receipt")
    inventory = verify(path, model, packed["unit_map"], data["config"])
    if any(packed[key] != value for key, value in inventory.items()):
        raise ValueError("GGUF tensor readback differs from its pack receipt")
    cap = targets["peak_commit_bytes"]
    packed_cap = targets.get("packed_file_bytes_cap")
    if (type(cap) is not int or cap <= 0 or
            (packed_cap is not None and (type(packed_cap) is not int or packed_cap <= 0))):
        raise ValueError("Invalid frozen cap")
    reasons = []
    if packed_cap is not None and size > packed_cap:
        reasons.append("actual packed file bytes above cap")
    if match_bytes is not None and abs(size-match_bytes) > targets["rule"]["packed_tolerance_bytes"]:
        reasons.append("actual packed bytes outside matched-size envelope")
    records, peaks, command_ids = [], [], []
    for label, bind_prompts in visits.items():
        prompts = data["frozen_prompt_token_ids"]
        receipt = data["request_visits"][label]
        key = request_key(data["inputs"], packed, label, prompts if bind_prompts else None, scope)
        command = command_for(data, receipt, key, "server")
        if receipt["timing"] is not True or Path(command["argv"][2]).resolve() != path.resolve():
            raise ValueError(f"{label}: timing receipt does not match the packed file")
        result = parse_visit(command, packed, prompts)
        live, post = result["peak_commit_bytes"], result["post_exit_peak_commit_bytes"]
        if any(type(peak) is not int or peak < size for peak in (live, post)) or post < live:
            raise ValueError(f"{label}: invalid peak process commit")
        if receipt["measurement"] != result:
            raise ValueError(f"{label}: cached timing summary differs from raw evidence")
        command_ids.append(receipt["command_id"])
        records.append(result)
        peak = post if targets.get("commit_observation") == "post_exit_lifetime_max" else live
        peaks.append(peak)
        if peak > cap:
            reasons.append(f"{label}: measured peak process commit {peak} exceeds {cap}")
    if len(set(command_ids)) != len(visits):
        raise ValueError("A process was reused for distinct required visits")
    measured_quality = None
    if mode == "repair":
        metrics, _ = quality_for(data, packed, data["measured_quality"][map_id], quality_args(packed["path"]))
        measured_quality = metrics["mean_kl"]["mean"]
        for label, result in zip(visits, records):
            flags = repeatability_flags(result, targets["rule"]["same_prompt_relative_spread_limit"])
            reasons.extend(f"{label}: {reason}" for reason in acceptance(result, measured_quality, targets, True, flags))
    return {"map_id": map_id, "mode": mode, "eligible": not reasons, "reasons": reasons,
            "packed_file_bytes": size, "packed_sha256": packed["sha256"], "peak_commit_bytes": max(peaks),
            "peak_commit_cap_bytes": cap, "visits": list(visits), "timing_command_ids": command_ids,
            "measured_train_kl": measured_quality}


def publish(data, save, model, candidates, *, mode, quality_args=None):
    """Replace all handoff IDs together. A diagnostic record never confers eligibility."""
    data.update(candidate_map_ids_for_protocol_freeze=[], final_selection=None, finalization=[])
    save()
    for map_id, packed, visits, match_bytes in candidates:
        try:
            result = validate_map(data, model, map_id, packed, visits, mode=mode,
                                  quality_args=quality_args, match_bytes=match_bytes)
        except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError, AttributeError) as error:
            result = {"map_id": map_id, "mode": mode, "eligible": False,
                      "reasons": [f"Unverified required evidence: {error}"]}
        data["finalization"].append(result)
    eligible = [row for row in data["finalization"] if row["eligible"]]
    if mode == "repair":
        eligible.sort(key=lambda row: (row["measured_train_kl"], row["map_id"]))
    if eligible:
        data["final_selection"] = eligible[0]
        if mode == "repair":
            data["candidate_map_ids_for_protocol_freeze"] = [row["map_id"] for row in eligible]
    save()
    return data["final_selection"]
