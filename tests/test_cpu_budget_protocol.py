"""Model-free regression checks for the scoped resident-budget protocol."""

from pathlib import Path
import unittest
from unittest.mock import patch

from phasecert import ram_pilot
from phasecert.cpu_budget_protocol import CAPS, accepted, activation_map, balance_order, classify, file_caps, parse_scoped
from phasecert.m3_stream import MEASUREMENT


class BudgetProtocolTests(unittest.TestCase):
    def test_bounds_and_resident_classification_at_each_cap(self):
        expected = {
            1_500_000_000: [1309172512, 1275618080, 1242063648],
            1_600_000_000: [1409172512, 1375618080, 1342063648],
            1_700_000_000: [1509172512, 1475618080, 1442063648],
        }
        for cap in CAPS:
            with self.subTest(cap=cap):
                self.assertEqual(file_caps(cap, 3), expected[cap])
                self.assertEqual(classify(cap, cap)["status"], "completed within cap")
                self.assertEqual(classify(cap+1, cap)["working_set_headroom_bytes"], -1)
                self.assertEqual(classify(cap+1, cap)["status"], "completed over cap")
                self.assertEqual(classify(cap-1, cap)["working_set_headroom_bytes"], 1)
        with self.assertRaises(ValueError):
            classify(0, CAPS[0])

    def test_historical_default_remains_independent(self):
        ram_pilot.verify_runtime_cap({"plan": {"working_set_cap_bytes": CAPS[1]}, "request_protocol": MEASUREMENT})
        for cap in (CAPS[0], CAPS[-1]):
            with self.assertRaises(ValueError):
                ram_pilot.verify_runtime_cap({"plan": {"working_set_cap_bytes": cap}, "request_protocol": MEASUREMENT})

    def test_raw_replay_rejects_wrong_cap_key_and_model(self):
        artifact = {"path": str(Path("expected.gguf").resolve())}
        for cap in CAPS:
            cmd = {"argv": ["llama-server.exe", "-m", artifact["path"]], "job_key": "right",
                   "working_set_cap_bytes": cap, "budget_protocol_sha256": "protocol"}
            stale = next(other for other in CAPS if other != cap)
            for record in ({**cmd, "working_set_cap_bytes": stale}, {**cmd, "job_key": "wrong"},
                           {**cmd, "argv": ["llama-server.exe", "-m", "foreign.gguf"]}):
                with self.assertRaises(ValueError):
                    parse_scoped(record, artifact, {}, cap, "protocol", "right")
            with patch("phasecert.cpu_budget_protocol.pilot.visit_result",
                       return_value={"status": "completed within cap", "peak_working_set_bytes": cap+1}):
                evidence = parse_scoped(cmd, artifact, {}, cap, "protocol", "right")
            self.assertEqual(evidence["status"], "completed over cap")
            good = {**classify(cap, cap), "peak_working_set_bytes": cap, "working_set_cap_bytes": cap}
            self.assertTrue(accepted([good, good], cap, 2))
            self.assertFalse(accepted([good], cap, 2))
            self.assertFalse(accepted([good, evidence], cap, 2))
            self.assertFalse(accepted([good, {**good, "working_set_cap_bytes": stale}], cap, 2))

    def test_activation_ranks_the_actual_precision_pair(self):
        scores = {"blk.0": {"q4_k": 10, "q5_k": 9, "q6_k": 0},
                  "blk.1": {"q4_k": 100, "q5_k": 5, "q6_k": 4}}
        hard = {"blk.0": "q5_k", "blk.1": "q6_k"}
        self.assertEqual(activation_map(scores, hard), {"blk.0": "q6_k", "blk.1": "q5_k"})
        self.assertIsNone(activation_map(scores, dict.fromkeys(scores, "q5_k")))

    def test_fresh_visits_have_balanced_palindromes(self):
        for cap in CAPS:
            for i in range(7):
                order = balance_order(i, cap)
                self.assertEqual(order, order[::-1])
                self.assertEqual(len(set(order[:3])), 3)


if __name__ == "__main__":
    unittest.main()
