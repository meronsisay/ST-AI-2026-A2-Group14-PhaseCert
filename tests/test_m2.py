import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from phasecert.m2_analysis import quality_table, shared_delta, timing_metrics, timing_table
from phasecert.m2_protocol import PHASES, verified_command


class M2Tests(unittest.TestCase):
    def test_raw_receipt_recovers_result_without_launch(self):
        command = {"command_id": 0, "job_key": "example", "started_at": "a", "finished_at": "b"}
        captured = {}
        journal = SimpleNamespace(saved=captured.get, prior=lambda key: [command], data={"commands": [command]},
                                  checkpoint=lambda key, row: captured.update({key: {"key": key, **row}}))
        runtime = SimpleNamespace(manifest=journal)

        def execute():
            self.fail("A recoverable raw command was launched again")

        with patch("phasecert.m2_protocol.sleep_events", return_value=[]):
            new = verified_command(runtime, "example", execute, lambda _: {"mean": 12})
            cached = verified_command(runtime, "example", execute, lambda _: {"mean": 12})
        self.assertEqual(new, cached)
        self.assertEqual(new["measurement"], {"mean": 12})

    def test_timing_nearest_base_and_structural_zero(self):
        def visit(mean, se):
            values = {phase: {"measurement": {"mean": mean, "mean_se": se, "run_sd": se*math.sqrt(10)}}
                      for phase in PHASES}
            return {"phases": {"128": values, "1024": values}}

        plan = [{"visit": "before", "kind": "base"},
                {"visit": "change", "kind": "variant", "units": ["q@g0", "q@g1", "q@g2", "q@g3"], "format": "q5_k"},
                {"visit": "after", "kind": "base"}]
        data = {"config": {"units": plan[1]["units"]}, "timing_plan": plan,
                "visits": {"before": visit(12, 3), "change": visit(20, 4), "after": visit(16, 9)}}
        rows = list(timing_table(data))
        self.assertEqual(len(rows), 16)
        self.assertEqual(shared_delta({"mean": 20, "mean_se": 4}, {"mean": 12, "mean_se": 3}), (2, 1.25))
        self.assertEqual(rows[0]["base_visit"], "before")
        self.assertEqual(rows[0]["prefill_delta_se_independent_ms"], 1.25)
        self.assertEqual(rows[-1]["prefill_delta_ms"], 0)

    def test_additivity_residual_direction_and_ranking(self):
        rows = [{"workload": 128, "phase": PHASES[0], "prediction": v-2, "measured_mean": v,
                 "residual_measured_minus_predicted": 2, "absolute_percentage_error": 200/v}
                for v in range(30, 40)]
        result, = timing_metrics(rows)
        self.assertEqual(result["mae"], 2)
        self.assertEqual(result["worst_underprediction"], 2)
        self.assertAlmostEqual(result["spearman_rho"], 1)

    def test_quality_bytes_and_evaluator_error_remain_separate(self):
        def result(size, mean):
            return {"pack": {"unit_bytes": {"q@g0": size}, "fixed_tensor_bytes": 100,
                             "gguf_non_tensor_bytes": 20, "total_file_bytes": size+120, "sha256": "fixture"},
                    "metrics": {"mean_kl": {"mean": mean, "error": 0.003}, "ppl_q": {"mean": 13, "error": 0.4}}}

        data = {"config": {"formats": ["q4_k", "q8_0"]}, "quality_baseline": result(40, 0.002),
                "quality_profiles": {"s3-q@g0-q4_k": result(25, 0.006)}}
        q4, q8 = quality_table(data)
        self.assertEqual(q4["unit_encoded_bytes"], 25)
        self.assertEqual(q4["fixed_tensor_payload_bytes_separate"], 100)
        self.assertAlmostEqual(q4["delta_kl"], 0.004)
        self.assertIsNone(q4["delta_kl_se"])
        self.assertEqual(q8["delta_kl"], 0)
