"""Remeasure one-unit repairs and recalibrate additive predictions each round."""

from pathlib import Path
from uuid import uuid4

from .certify import limits, values, violations
from .config import ROOT
from .manifest import now, write_json
from .solver import _value_by_workload


def repair(initial_map, q, b, p, d, B0, M, L_ttft, L_tpot, P0, D0, measure, *,
           strategy="phase-guided", K=8, log_path=None):
    """Repair with a measure(unit_map) callback that returns the bench result schema."""
    if strategy not in ("phase-guided", "quality-ordered") or type(K) is not int or not 0 <= K <= 8:
        raise ValueError("Use phase-guided or quality-ordered repair and a budget from zero through eight")
    if not p or set(p) != set(d) or set(initial_map) != set(q):
        raise ValueError("Prediction tables and initial map must cover the configured workloads and units")
    log_path = Path(log_path) if log_path else ROOT / "runs/raw" / f"repair-{uuid4().hex}.json"
    thresholds = limits(p, M, L_ttft, L_tpot)

    def prediction(unit_map):
        def total(table):
            return sum(table[unit][fmt] for unit, fmt in unit_map.items())

        result = {"peak_bytes": B0 + total(b)}
        for key in p:
            result[f"ttft@{key}"] = _value_by_workload(P0, key) + total(p[key])
            result[f"tpot@{key}"] = _value_by_workload(D0, key) + total(d[key])
        return result

    current = dict(initial_map)
    initial = measure(current.copy())
    observed = values(initial)
    result = {"started_at": now(), "strategy": strategy, "budget": K, "limits": thresholds,
              "initial_map": current.copy(), "initial_measurement": initial, "rounds": []}
    status = "budget"
    for round_number in range(1, K + 1):
        current_v = violations(observed, thresholds)
        if max(current_v.values()) <= 0:
            break
        current_max = max(value for key, value in current_v.items() if key != "peak_bytes")
        current_prediction = prediction(current)
        offsets = {key: observed[key] - value for key, value in current_prediction.items()}
        candidates = []
        for unit, old_format in sorted(current.items()):
            for new_format in sorted(q[unit]):
                if new_format == old_format:
                    continue
                changed = {**current, unit: new_format}
                projected = {key: value + offsets[key] for key, value in prediction(changed).items()}
                if projected["peak_bytes"] > M:
                    continue
                projected_v = violations(projected, thresholds)
                quality_delta = q[unit][new_format] - q[unit][old_format]
                drop = current_max - max(value for key, value in projected_v.items() if key != "peak_bytes")
                if strategy == "phase-guided":
                    if drop <= 0:
                        continue
                    increase = quality_delta + 1e-9
                    score = drop / increase if increase else float("inf")
                    rank = (-score, quality_delta)
                else:
                    if not any(value > 0 and projected_v[key] < value for key, value in current_v.items()):
                        continue
                    rank = (quality_delta, -drop)
                candidates.append((rank, unit, old_format, new_format, changed, projected, projected_v, quality_delta))
        if not candidates:
            status = "no improving change"
            break
        _, unit, old, new, current, projected, projected_v, delta = min(candidates, key=lambda item: item[:2] + (item[3],))
        record = {"round": round_number, "unit": unit, "from": old, "to": new, "quality_delta": delta,
                  "offsets": offsets, "predicted": projected, "predicted_violations": projected_v, "timestamp": now()}
        result["rounds"].append(record)
        try:
            measurement = measure(current.copy())
            observed = values(measurement)
            record.update(measurement=measurement, measured_violations=violations(observed, thresholds))
        except Exception as error:
            record["error"] = str(error)
            raise
        finally:
            write_json(log_path, result)
    if max(violations(observed, thresholds).values()) <= 0:
        status = "certified"
    result.update(unit_map=current, status=status, certified=status == "certified", finished_at=now())
    write_json(log_path, result)
    return result
