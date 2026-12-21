"""Regression tests for final evidence attribution and cap receipt checks."""

import unittest
from unittest.mock import patch

from phasecert.cpu_final_extension_report import phase_attribution, receipt_scope


class FinalExtensionTests(unittest.TestCase):
    def test_peak_attribution_preserves_unsampled_high_water_mark(self):
        marks = [{"phase": "loading", "peak_working_set_bytes": 400},
                 {"phase": "warmup_end", "peak_working_set_bytes": 500}]
        self.assertEqual(phase_attribution(marks, 500)["previous_marker"], "loading")
        self.assertIsNone(phase_attribution(marks, 510)["first_equal_marker"])

    @patch("phasecert.cpu_final_extension_report.read")
    def test_budget_scope_checks_screen_and_independent_visits(self, read):
        read.return_value = {"scheduled": {"1700000000": {"file_caps": [1509172512]}}}
        cap = 1_700_000_000
        hard_visit = {"peak_working_set_bytes": cap-1}
        case = {"proof": {"initial": {"encoded_bytes": 1508857888}, "encoded_only": {},
                          "selection_changed": True, "uniform_skips": 0, "screening_seconds": 2.0,
                          "screening": [
                              {"slot": 1, "measurement": {"peak_working_set_bytes": cap+1, "seconds": 1.0}},
                              {"slot": 2, "measurement": {"peak_working_set_bytes": cap-1, "seconds": 1.0},
                               "artifact": {"sha256": "fallback"}}]},
                "arms": {"hard_verified": {"eligible": True, "sha256": "fallback", "map_sha256": "map",
                                           "visits": [hard_visit, dict(hard_visit)]},
                         "penalty_only": {"eligible": False, "sha256": "penalty"}}}
        data = {"cases": {str(cap): {"draw": case}}}
        self.assertEqual(receipt_scope(data)[str(cap)]["changes"], 1)
        hard_visit["peak_working_set_bytes"] = cap+1
        with self.assertRaisesRegex(ValueError, "measured-verifier"):
            receipt_scope(data)


if __name__ == "__main__":
    unittest.main()
