import itertools
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from phasecert.allocation_objective import allocation_costs
from phasecert.cpu_calibration_finish import select_phase
from phasecert.cpu_de_study import paired_objectives
from phasecert.discrete_de import ARMS, Problem, optimize, repair
from phasecert.m2_protocol import fingerprint
from phasecert.m3_stream import MEASUREMENT
from phasecert.solver import solve_quality_only

FORMATS = ("q4_k", "q5_k", "q6_k", "q8_0")


class DiscreteDETests(unittest.TestCase):
    loss = {f"blk.{i}": dict(zip(FORMATS, (0.011 * (i+1), 0.005, 0.002 * (4-i), 0))) for i in range(4)}
    sizes = {unit: dict(zip(FORMATS, (10, 12, 15, 20))) for unit in loss}

    def problem(self, cap):
        return Problem.from_tables(self.loss, self.sizes, FORMATS, 8, cap)

    def test_seed_replay_stochastic_paths_and_matching_fitness_budget(self):
        problem = self.problem(62)
        with patch("scipy.optimize.milp", side_effect=AssertionError("external optimization used")):
            first = optimize(problem, 1, population=8, generations=10)
            self.assertEqual(first, optimize(problem, 1, population=8, generations=10))
            other = optimize(problem, 2, population=8, generations=10)
            self.assertNotEqual(first["pre_repair_over_cap_fractions"], other["pre_repair_over_cap_fractions"])
            for arm in ARMS:
                result = optimize(problem, 1, arm=arm, population=8, generations=10)
                vector = problem.vector(result["allocation"])
                self.assertEqual(problem.bytes(vector), result["encoded_bytes"])
                self.assertLessEqual(result["encoded_bytes"], 62)
                self.assertEqual(problem.objective(vector), result["objective"])
                self.assertEqual(result["fitness_evaluations"], 88)

    def test_equal_byte_cap_and_infeasible_budget(self):
        result = optimize(self.problem(48), 1, generations=1)
        self.assertEqual(result["encoded_bytes"], 48)
        self.assertEqual(set(result["allocation"].values()), {"q4_k"})
        self.assertIsNone(optimize(self.problem(47), 1))

    def test_de_runs_without_site_packages(self):
        src = Path(__file__).resolve().parents[1] / "src"
        code = (f"import sys; sys.path.insert(0, {str(src)!r}); "
                "from phasecert.discrete_de import Problem, optimize; "
                "p = Problem(('blk.0',), ('q4_k', 'q5_k'), ((1, 0),), ((1, 2),), 0, 2); "
                "assert optimize(p, 7, population=4, generations=2)['objective'] == 0")
        subprocess.run([sys.executable, "-B", "-S", "-c", code], check=True, timeout=20)

    def test_exact_milp_objective_and_one_format_per_block(self):
        problem = self.problem(62)
        certificate = {}
        result = solve_quality_only(allocation_costs(self.loss, FORMATS), self.sizes, 8, 62, certificate=certificate)
        possibilities = itertools.product(range(4), repeat=4)
        exact = min(problem.objective(vector) for vector in possibilities if problem.bytes(vector) <= 62)
        self.assertEqual(problem.objective(problem.vector(result)), exact)
        self.assertEqual(certificate["dual_bound"], exact)
        self.assertEqual(certificate["relative_gap"], 0)

    def test_excess_aware_repair_prefers_useful_bytes(self):
        p = Problem(("a", "b"), ("low", "high"), ((6, 0), (3, 0)), ((1, 10), (8, 10)), 0, 18)
        self.assertEqual(repair(p, (1, 1), True)[:3], ((1, 0), 18, 1))
        self.assertEqual(repair(p, (1, 1), False)[:3], ((0, 1), 11, 1))

    def test_paired_objectives_uses_seed_keys_and_exact_tied_ranks(self):
        result = paired_objectives({1: 2, 2: 3, 3: 3, 4: 5}, {4: 5, 2: 4, 1: 3, 3: 4})
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (3, 1, 0))
        self.assertEqual(result["p_exact_two_sided"], .25)
        self.assertEqual(paired_objectives({1: 2}, {1: 2})["p_exact_two_sided"], 1)
        with self.assertRaises(ValueError):
            paired_objectives({1: 2}, {2: 2})

    def test_de_handoff_uses_existing_measured_gate_and_no_milp_fallback(self):
        data = {"plan": {"packed_cap_bytes": 62, "budget_reductions_bytes": [0], "de_seed": 1,
                         "working_set_cap_bytes": 1_600_000_000},
                "request_protocol": MEASUREMENT, "draw_losses": self.loss, "phase_selection": "old"}
        runtime = SimpleNamespace(manifest=SimpleNamespace(data=data, save=lambda: None))
        signed = {"encoded_block_bytes": self.sizes, "fixed_tensor_bytes": 5, "gguf_non_tensor_bytes": 3,
                  "config": {"formats": FORMATS}, "verified_maps": {}}
        proposal = optimize(self.problem(62), 1)
        units = proposal["allocation"]
        packed = {"total_file_bytes": proposal["encoded_bytes"], "unit_map": units, "map_sha256": fingerprint(units)}
        cache = SimpleNamespace(obtain=lambda *_: (packed, {"seconds": 0}))
        prefix = "phasecert.cpu_calibration_finish."
        with (patch(prefix + "solve", side_effect=AssertionError("MILP fallback")),
              patch(prefix + "kl_score", return_value={}), patch(prefix + "checked_visit") as observe):
            for peak, expected in ((1_600_000_001, None), (1_600_000_000, packed)):
                observe.return_value = {"peak_working_set_bytes": peak, "status": "completed over cap" if expected is None
                                        else "completed within cap"}
                result, _ = select_phase(runtime, signed, cache, "train", {})
                self.assertEqual(result, expected)
                self.assertEqual(data["phase_selection"], "phase-draw-0" if expected is not None else None)
