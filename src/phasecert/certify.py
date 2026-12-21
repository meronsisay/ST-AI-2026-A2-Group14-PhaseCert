"""Compare measured phase upper bounds and peak working set with hard limits."""

import math

from .solver import _value_by_workload


def values(measurement):
    workloads = measurement["workloads"]
    if not workloads:
        raise ValueError("Certification requires measurements for at least one workload")
    peak = max([measurement["peak_bytes"], *(workload["peak_bytes"] for workload in workloads.values())])
    result = {"peak_bytes": peak}
    for key, workload in workloads.items():
        for phase in ("ttft", "tpot"):
            result[f"{phase}@{key}"] = workload[phase]["upper95_ms"]
    if any(not math.isfinite(value) or value <= 0 for value in result.values()):
        raise ValueError("Certification requires finite positive measurements")
    return result


def limits(workloads, M, L_ttft, L_tpot):
    result = {"peak_bytes": M}
    for key in workloads:
        result[f"ttft@{key}"] = _value_by_workload(L_ttft, key)
        result[f"tpot@{key}"] = _value_by_workload(L_tpot, key)
    if any(type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0 for limit in result.values()):
        raise ValueError("Certification requires finite positive limits")
    return result


def violations(observed, thresholds):
    if set(observed) != set(thresholds):
        raise ValueError("Workloads in the measurements and limits must match")
    return {key: (observed[key] - limit) / limit for key, limit in thresholds.items()}


def certified(measurement, M, L_ttft, L_tpot):
    thresholds = limits(measurement["workloads"], M, L_ttft, L_tpot)
    return max(violations(values(measurement), thresholds).values()) <= 0
