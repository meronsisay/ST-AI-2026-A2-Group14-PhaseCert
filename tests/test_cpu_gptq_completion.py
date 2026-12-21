"""Model-free checks for the scope and technical-visit accounting."""

import unittest

from phasecert.cpu_gptq_completion import admission
from phasecert.cpu_gptq_completion_report import CAPS, vendor_stats


class GPTQCompletionTests(unittest.TestCase):
    def test_standalone_preflight_enforces_existing_resource_floors(self):
        ready = {"available_ram_bytes": 8_500_000_000, "free_disk_bytes": 4_000_000_000, "ac": True, "workers": []}
        self.assertIsNone(admission(ready))
        self.assertIn("physical RAM", admission({**ready, "available_ram_bytes": 8_499_999_999}))
        self.assertIn("disk reserve", admission({**ready, "free_disk_bytes": 3_999_999_999}))
        self.assertIn("AC power", admission({**ready, "ac": False}))
        self.assertIn("worker", admission({**ready, "workers": [42]}))

    def test_incompatible_visits_remain_visible_and_do_not_enter_aggregation(self):
        workload = {"ttft_ms": 3, "tpot_ms": 4, "decode_tokens_per_second": 250}
        measurement = {"workloads": {"short": workload, "long": workload}}
        archive = {"peak_working_set_bytes": 1_600_000_000, "peak_commit_bytes": 2_000_000_000,
                   "measurement": measurement}
        repeat = {"record": archive, "measurement": measurement, "same_workload": True, "token_parity": True}
        vendor = {"original": archive, "repeats": {"different-tokens": dict(repeat, token_parity=False),
                                                   "different-workload": dict(repeat, same_workload=False)}}
        visits, stats, fit = vendor_stats(vendor)
        self.assertEqual(len(visits), 3)
        self.assertEqual(stats["peak_working_set_bytes"]["n"], 1)
        self.assertIsNone(stats["short_ttft_ms"]["sd"])
        self.assertEqual(fit, dict(zip(CAPS, ([0, 1], [1, 1], [1, 1]), strict=True)))
        vendor["repeats"]["matching"] = repeat
        _, stats, fit = vendor_stats(vendor)
        self.assertEqual(stats["peak_working_set_bytes"]["n"], 2)
        self.assertEqual(stats["short_ttft_ms"]["sd"], 0)
        self.assertEqual(fit[CAPS[1]], [2, 2])
