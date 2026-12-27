"""Experiment 1, group B: exact block maps at the byte size of llama.cpp's Q5_K_M file. Uses no model.

    python -B tools/final_maps.py

Embedding and output formats, fixed bytes and the limit are read from the existing Q5_K_M file. Each draw's saved
KL table is solved by dynamic programming, confirmed by MILP, and then given to the existing DE with 30 seeds.
"""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gguf import GGUFReader

from phasecert import ram_pilot as pilot
from phasecert.cpu_de_study import exact_reference, verify_row
from phasecert.discrete_de import Problem, optimize
from phasecert.m2_protocol import fingerprint, read
from phasecert.manifest import sha256, write_json

OUT = ROOT / "runs/final_2026_12"
Q5_K_M = ROOT / "runs/reframe_2026_12/files/q5_k_m-imatrix.json"
LIMIT = 1_285_494_528
SEEDS = (2026121603, 2026121604, 2026121605, 2026121606, 2026121607, 2026121609, 2026121610)
DE_SEEDS = tuple(range(1, 31))
ARM = "phasecert_de"


def fixed_part():
    """Everything in the Q5_K_M file except the 196 block matrices, including metadata and padding."""
    record = read(Q5_K_M)
    path = Path(record["pack"]["path"])
    if sha256(path) != record["pack"]["sha256"] or path.stat().st_size != LIMIT:
        raise ValueError("The Q5_K_M file differs from its record")
    found = {t.name: (t.tensor_type.name, int(t.n_bytes)) for t in GGUFReader(path).tensors}
    blocks = sum(n for name, (kind, n) in found.items() if name.startswith("blk.") and kind != "F32")
    formats = {"embedding": found["token_embd.weight"][0].lower(), "output": found["output.weight"][0].lower()}
    return formats, LIMIT - blocks


def dynamic_program(problem):
    """Lowest integer objective for every reachable file size, one block at a time."""
    best = {problem.fixed_bytes: (0, ())}
    for costs, sizes in zip(problem.costs, problem.sizes):
        following = {}
        for used, (cost, ranks) in best.items():
            for rank, (extra, size) in enumerate(zip(costs, sizes)):
                key, value = used + size, (cost + extra, (*ranks, rank))
                if key <= problem.cap_bytes and (key not in following or value < following[key]):
                    following[key] = value
        best = following
    if not best:
        raise ValueError("No map fits the limit")
    size, (cost, ranks) = min(best.items(), key=lambda item: item[1])
    return {"objective": cost, "allocation": problem.assignment(ranks), "file_bytes": size}


def solve(seed, signed, fixed):
    manifest = ROOT / f"runs/manifests/cpu-de-prospective-seed-{seed}.json"
    loss = read(manifest)["draw_losses"]
    problem = Problem.from_tables(loss, signed["encoded_block_bytes"], signed["config"]["formats"], fixed, LIMIT)
    exact, milp = dynamic_program(problem), exact_reference(signed, problem, loss)
    if exact["objective"] != milp["objective"] or exact["allocation"] != milp["allocation"]:
        raise ValueError(f"Draw {seed}: dynamic programming and MILP disagree")
    gaps = []
    for de_seed in DE_SEEDS:
        row = optimize(problem, de_seed, arm=ARM)
        row.update(map_sha256=fingerprint(row["allocation"]), objective_gap=row["objective"] - milp["objective"])
        verify_row(row, problem, milp, ARM, de_seed)
        found = sum(loss[u][f] for u, f in row["allocation"].items())
        gaps.append({"seed": de_seed, "exact": row["objective_gap"] == 0, "delta_kl": found,
                     "delta_kl_above_exact": found - milp["unrounded_delta_kl"], "file_bytes": row["encoded_bytes"]})
    blocks = sorted(exact["allocation"], key=lambda name: int(name.split(".")[1]))
    return {"map": [exact["allocation"][b] for b in blocks], "map_sha256": fingerprint(exact["allocation"]),
            "block_counts": dict(Counter(exact["allocation"].values())), "file_bytes": exact["file_bytes"],
            "bytes_below_limit": LIMIT - exact["file_bytes"], "surrogate_delta_kl": milp["unrounded_delta_kl"],
            "uniform_q5_k_delta_kl": sum(row["q5_k"] for row in loss.values()), "milp_certificate": milp["certificate"],
            "loss_table_sha256": fingerprint(loss), "source": manifest.relative_to(ROOT).as_posix(),
            "de_exact_matches": sum(g["exact"] for g in gaps), "de_runs": gaps}


def main():
    signed = read(pilot.SIGNOFF)
    formats, fixed = fixed_part()
    draws = {str(seed): solve(seed, signed, fixed) for seed in SEEDS}
    write_json(OUT / "maps.json", {"limit_bytes": LIMIT, "fixed_bytes": fixed, **formats, "draws": draws})
    print(formats, "fixed bytes", fixed)
    for seed, row in draws.items():
        print(seed, row["map_sha256"][:10], row["block_counts"], row["file_bytes"], "KL", round(row["surrogate_delta_kl"], 6),
              "uniform Q5_K", round(row["uniform_q5_k_delta_kl"], 6), "DE exact", row["de_exact_matches"], "of 30")


if __name__ == "__main__":
    main()
