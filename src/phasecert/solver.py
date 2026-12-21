"""Binary additive models for the phase-aware and baseline MILPs."""

from collections.abc import Mapping

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def _value_by_workload(table, key):
    if not isinstance(table, Mapping):
        return table
    if key in table:
        return table[key]
    return table[int(key)] if isinstance(key, str) and key.isdecimal() else table[str(key)]


def _solve(q, b, B0, M, latency_rows, *, certificate=None):
    if not q or any(not formats for formats in q.values()):
        raise ValueError("At least one unit and format per unit are required")
    variables = [(unit, fmt) for unit, formats in q.items() for fmt in formats]
    objective = np.asarray([q[u][f] for u, f in variables], dtype=float)
    matrix = [[int(unit == owner) for unit, _ in variables] for owner in q]
    lower = [1] * len(q)
    upper = [1] * len(q)
    matrix.append([b[u][f] for u, f in variables])
    lower.append(-np.inf)
    upper.append(M - B0)
    for table, offset, limit in latency_rows:
        matrix.append([table[u][f] for u, f in variables])
        lower.append(-np.inf)
        upper.append(limit - offset)
    if not (np.all(np.isfinite(objective)) and np.all(np.isfinite(matrix)) and np.all(np.isfinite(upper))):
        raise ValueError("MILP objective values, coefficients and bounds must be finite")
    result = milp(objective, integrality=np.ones(len(variables)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap": 0.0})
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(f"HiGHS failed to solve the PhaseCert MILP: {result.message}")
    selected = {u: f for (u, f), value in zip(variables, result.x) if value > 0.5}
    if len(selected) != len(q) or sum(value > 0.5 for value in result.x) != len(q):
        raise RuntimeError("MILP returned an invalid unit assignment")
    if B0 + sum(b[u][f] for u, f in selected.items()) > M:
        raise RuntimeError("MILP result exceeds the exact byte cap")
    if certificate is not None:
        certificate.update(status=int(result.status), objective=float(result.fun),
                           dual_bound=float(result.mip_dual_bound), relative_gap=float(result.mip_gap),
                           node_count=int(result.mip_node_count))
    return selected


def solve(q, b, p, d, B0, M, L_ttft, L_tpot, P0, D0):
    """Minimize q[unit][format] under byte and per-workload phase constraints.

    b has the same structure as q. p and d index tables first by workload.
    Limits and offsets may be shared scalars or mappings keyed by workload.
    """
    if not p or set(p) != set(d):
        raise ValueError("TTFT and TPOT tables must cover the same nonempty set of workloads")
    rows = [(table[key], _value_by_workload(offset, key), _value_by_workload(limit, key))
            for table, offset, limit in ((p, P0, L_ttft), (d, D0, L_tpot)) for key in p]
    return _solve(q, b, B0, M, rows)


def solve_quality_only(q, b, B0, M, *, certificate=None):
    """Minimize quality loss under the byte cap."""
    return _solve(q, b, B0, M, (), certificate=certificate)


def solve_combined(q, b, p, d, B0, M, L_combined, P0, D0, n_gen=64):
    """Use TTFT + n_gen * TPOT under a common or per-workload limit."""
    if not p or set(p) != set(d) or type(n_gen) is not int or n_gen <= 0:
        raise ValueError("Matching workload tables and a positive generation length are required")
    rows = []
    for key in p:
        table = {u: {f: p[key][u][f] + n_gen * d[key][u][f] for f in formats}
                 for u, formats in q.items()}
        offset = _value_by_workload(P0, key) + n_gen * _value_by_workload(D0, key)
        rows.append((table, offset, _value_by_workload(L_combined, key)))
    return _solve(q, b, B0, M, rows)
