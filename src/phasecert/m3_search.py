"""Common M3 candidate generation, ordering, budget and acceptance rules."""

from .allocation_objective import allocation_costs
from .m2_protocol import fingerprint
from .solver import solve_quality_only

WORKLOADS = {"short": 128, "long": 1024}
METRICS = ("ttft_ms", "tpot_ms")


def file_bytes(unit_map, encoded, fixed, overhead):
    return fixed + overhead + sum(encoded[unit][fmt] for unit, fmt in unit_map.items())


def costs(quality, timing):
    encoded, loss = {}, {}
    for row in quality:
        unit, fmt = row["unit"], row["format"]
        encoded.setdefault(unit, {})[fmt] = int(row["unit_encoded_bytes"])
        loss.setdefault(unit, {})[fmt] = float(row["delta_kl"])
    prefill, decode = {}, {}
    for row in timing:
        key = (row["unit"], row["format"])
        prefill.setdefault(int(row["workload"]), {})[key] = float(row["prefill_delta_ms"])
        decode.setdefault(int(row["workload"]), {})[key] = float(row["decode_delta_ms_per_token"])
    fixed = {int(row["fixed_tensor_payload_bytes_separate"]) for row in quality}
    overhead = {int(row["gguf_non_tensor_bytes_separate"]) for row in quality}
    if len(fixed) != 1 or len(overhead) != 1:
        raise ValueError("M2 byte accounting is not constant across verified profiles")
    return encoded, loss, prefill, decode, fixed.pop(), overhead.pop()


def initial_map(loss, encoded, fixed, overhead, max_file_bytes, formats):
    # Preserve the published six-digit KL ordering. A bounded integer tie term avoids
    # the solver treating low-order KL differences as numerical tolerances.
    objective = allocation_costs(loss, formats)
    result = solve_quality_only(objective, encoded, fixed+overhead, max_file_bytes)
    if result is None:
        raise ValueError("The encoded byte budget has no starting allocation")
    return result


def predicted_kl(unit_map, loss, baseline):
    return baseline + sum(loss[unit][fmt] for unit, fmt in unit_map.items())


def candidate_pool(start, formats, encoded, loss, prefill, decode, fixed, overhead, baseline, packed_cap,
                   tolerance, pool_limit):
    original = file_bytes(start, encoded, fixed, overhead)
    available = []
    for down in sorted(start):
        lower = formats.index(start[down])-1
        if lower < 0:
            continue
        for up in sorted(start):
            upper = formats.index(start[up])+1
            if up == down or upper == len(formats):
                continue
            unit_map = {**start, down: formats[lower], up: formats[upper]}
            size = file_bytes(unit_map, encoded, fixed, overhead)
            if size > packed_cap or abs(size-original) > tolerance:
                continue
            def difference(table, count):
                return sum(table[count][unit, unit_map[unit]]-table[count][unit, start[unit]] for unit in (down, up))

            available.append({"map_id": fingerprint(unit_map), "unit_map": unit_map, "downgrade": down, "upgrade": up,
                              "signature": [down.split("@")[0], up.split("@")[0]], "encoded_file_bytes": size,
                              "predicted_train_kl": predicted_kl(unit_map, loss, baseline),
                              "predicted_prefill_delta_ms": {work: difference(prefill, count) for work, count in WORKLOADS.items()},
                              "diagnostic_decode_delta_ms_per_token": {work: difference(decode, count) for work, count in WORKLOADS.items()}})
    return sorted(available, key=quality_key)[:pool_limit], len(available)


def quality_key(row):
    return row["predicted_train_kl"], row["map_id"]


def value(result, work, metric):
    return result["workloads"][work][metric]["mean_ms"]


def largest_failure(visits, targets):
    failures = []
    for work in WORKLOADS:
        for metric in METRICS:
            limit = targets[work][metric]
            violations = [(value(visit, work, metric)-limit)/limit for visit in visits]
            if all(v > 0 for v in violations):
                failures.append({"workload": work, "metric": metric, "proportional_violations": violations,
                                 "severity": sum(violations)/len(violations)})
    return max(failures, key=lambda row: row["severity"], default=None)


def probe_key(row, past):
    signatures = {tuple(p["candidate"]["signature"]) for p in past if p["role"] == "probe"}
    return (tuple(row["signature"]) in signatures, *quality_key(row))


def select_candidate(pool, history, arm, driver, budget, probe_budget):
    if len(history) >= budget:
        return None
    used = {p["candidate"]["map_id"] for p in history}
    remaining = [row for row in pool if row["map_id"] not in used]
    if not remaining:
        return None
    if arm == "quality":
        return min(remaining, key=quality_key), "quality", None
    work = driver["workload"]
    if driver["metric"] == "ttft_ms":
        row = min(remaining, key=lambda c: (c["predicted_prefill_delta_ms"][work], *quality_key(c)))
        return row, "prefill-guided", row["predicted_prefill_delta_ms"][work]
    probes = [p for p in history if p["role"] == "probe"]
    if len(probes) < probe_budget:
        return min(remaining, key=lambda c: probe_key(c, history)), "probe", None

    def direct_signal(candidate):
        neighbors = []
        for probe in probes:
            if probe.get("repeatability_flags") or probe.get("drift_flags"):
                continue
            measured = probe.get("reference_relative_effects", {}).get(work, {}).get("tpot_ms")
            if measured is None:
                continue
            other = probe["candidate"]
            similarity = (2*(candidate["downgrade"] == other["downgrade"])
                          + 2*(candidate["upgrade"] == other["upgrade"])
                          + sum(a == b for a, b in zip(candidate["signature"], other["signature"])))
            if similarity:
                neighbors.append((similarity, measured))
        if not neighbors:
            return None
        best_similarity = max(item[0] for item in neighbors)
        values = [effect for similarity, effect in neighbors if similarity == best_similarity]
        return sum(values)/len(values)

    signals = {candidate["map_id"]: direct_signal(candidate) for candidate in remaining}
    row = min(remaining, key=lambda c: (signals[c["map_id"]] is None, signals[c["map_id"]] or 0, *quality_key(c)))
    return row, "decode-probe-guided", signals[row["map_id"]]


def repeatability_flags(result, limit):
    flags = []
    groups = {}
    for request in result["requests"]:
        if not request["warmup"]:
            groups.setdefault(request["prompt_id"], []).append(request)
    for prompt, repeats in groups.items():
        for metric in METRICS:
            pair = [r[metric] for r in repeats]
            if len(pair) != 2:
                raise ValueError("Repeatability checks require two observations of each fixed prompt")
            relative = abs(pair[1]-pair[0]) / ((pair[0]+pair[1])/2)
            if relative > limit:
                flags.append({"prompt": prompt, "metric": metric, "relative_spread": relative})
    return flags


def relative_effects(result, before, after, drift_limit):
    deltas, flags = {}, []
    for work in WORKLOADS:
        deltas[work] = {}
        for metric in METRICS:
            left, right = value(before, work, metric), value(after, work, metric)
            if abs(right-left)/left > drift_limit:
                flags.append({"workload": work, "metric": metric, "drift_fraction": (right-left)/left})
            deltas[work][metric] = value(result, work, metric) - (left+right)/2
    return deltas, flags


def acceptance(result, quality, targets, matched, repeatability):
    reasons = []
    if not matched:
        reasons.append("actual packed bytes outside matched-size envelope")
    if result["peak_commit_bytes"] > targets["peak_commit_bytes"]:
        reasons.append("measured peak commit above cap")
    if repeatability:
        reasons.append("same-prompt repeatability limit exceeded")
    for work in WORKLOADS:
        for metric in METRICS:
            if value(result, work, metric) > targets["latency"][work][metric]:
                reasons.append(f"{work} {metric} exceeds limit")
    if quality is None:
        reasons.append("TRAIN KL pending")
    elif quality > targets["train_kl"]:
        reasons.append("measured TRAIN KL above tolerance")
    return reasons


def outcome(history):
    passing = [row for row in history if row.get("pass") is True]
    if not passing:
        return {"result": "no feasible candidate found within budget", "first": None, "best": None}
    first = passing[0]
    best = min(passing, key=lambda row: (row["measured_train_kl"], row["candidate"]["map_id"]))
    return {"result": "feasible candidate found", "first": first, "best": best}
