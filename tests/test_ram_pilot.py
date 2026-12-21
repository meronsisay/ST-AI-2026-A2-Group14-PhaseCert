import json
import unittest
from unittest.mock import patch

from phasecert import ram_pilot as pilot


class RamPilotTests(unittest.TestCase):
    def test_cap_is_inclusive_and_over_cap_keeps_signed_headroom(self):
        self.assertEqual(pilot.cap_result(pilot.CAP),
                         {"status": "completed within cap", "working_set_headroom_bytes": 0})
        self.assertEqual(pilot.cap_result(pilot.CAP + 1),
                         {"status": "completed over cap", "working_set_headroom_bytes": -1})

    def test_oom_requires_inference_failure_and_specific_memory_evidence(self):
        command = {"error": "server did not become ready", "failure_stage": "startup", "finished_at": "now",
                   "ac_at_start": True, "ac_at_end": True, "ac_losses": [],
                   "native_exit_code": 1, "intentional_stop": True}
        self.assertIsNone(pilot.terminal_oom(command, ["could not allocate buffer"]))
        self.assertIsNotNone(pilot.terminal_oom(command, ["CPU backend: out of memory"]))
        self.assertIsNotNone(pilot.terminal_oom({**command, "native_exit_code": -1073741801,
                                                  "intentional_stop": False}, [""]))
        self.assertIsNone(pilot.terminal_oom({**command, "failure_stage": "memory counters"}, ["out of memory"]))
        self.assertIsNone(pilot.terminal_oom({**command, "ac_at_end": False}, ["out of memory"]))

    def test_over_cap_visit_preserves_server_rates_and_both_memory_counters(self):
        trace = {"requests": []}
        for prompt, warmup, rate in (("dev-short-ledger", True, 999), ("dev-short-ledger", False, 12),
                                      ("dev-short-route", False, 14), ("dev-long-inventory", False, 10)):
            event = {"timings": {"predicted_n": pilot.GEN, "predicted_per_second": rate}}
            trace["requests"].append({"warmup": warmup, "prompt_id": prompt,
                                      "frames": [(1, "data: " + json.dumps(event))]})
        measurement = {"peak_working_set_bytes": pilot.CAP, "post_exit_peak_commit_bytes": pilot.CAP+25,
                       "workloads": {work: {"ttft_ms": {"mean_ms": 1}, "tpot_ms": {"mean_ms": 2}}
                                     for work in pilot.WORKLOADS}}
        command = {"peak_working_set_bytes": pilot.CAP+10, "trace": "fixture"}
        with patch.object(pilot, "parse_visit", return_value=measurement), patch.object(pilot, "read", return_value=trace):
            result = pilot.visit_result(command, {}, {})
        self.assertEqual(result["status"], "completed over cap")
        self.assertEqual(result["peak_working_set_bytes"], pilot.CAP+10)
        self.assertEqual(result["peak_commit_bytes"], pilot.CAP+25)
        self.assertEqual(result["workloads"]["short"]["decode_tokens_per_second"], 13)
