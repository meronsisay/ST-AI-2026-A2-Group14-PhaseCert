import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phasecert import p6_followup
from phasecert.p6_followup import (ARMS, METRICS, WORKLOADS, comparison, freeze_pool, scenario, schedule,
                                   scoring_ids)


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.targets = {"latency": {work: {metric: 100 for metric in METRICS} for work in WORKLOADS},
                        "rule": {"same_prompt_relative_spread_limit": 0.2, "packed_tolerance_bytes": 0},
                        "packed_file_bytes_cap": 42}

    def visit(self, long_ttft, *, anomalous_repeat=False):
        means = {work: {metric: {"mean_ms": 95} for metric in METRICS} for work in WORKLOADS}
        means["long"]["ttft_ms"]["mean_ms"] = long_ttft
        requests = [{"prompt_id": "long", "ttft_ms": long_ttft, "tpot_ms": 95, "warmup": False},
                    {"prompt_id": "long", "ttft_ms": long_ttft * (1.5 if anomalous_repeat else 1),
                     "tpot_ms": 95, "warmup": False}]
        return {"workloads": means, "requests": requests}

    def test_driver_needs_same_repeatable_failure(self):
        result = scenario([self.visit(110), self.visit(105)], self.targets)
        self.assertEqual((result["driver"]["workload"], result["driver"]["metric"]), ("long", "ttft_ms"))
        self.assertIsNone(scenario([self.visit(110), self.visit(99)], self.targets)["driver"])
        self.assertIsNone(scenario([self.visit(110, anomalous_repeat=True), self.visit(105)], self.targets)["driver"])
        self.assertTrue(scenario([self.visit(100), self.visit(99)], self.targets)["start_passes"])

    def test_pool_is_legal_deduplicated_and_can_bind_different_block_formats(self):
        formats = ("q4_k", "q5_k", "q6_k", "q8_0")
        start = {"blk.0": "q4_k", "blk.1": "q5_k", "blk.2": "q5_k"}
        encoded = {unit: dict(zip(formats, (8, 10, 13, 24))) for unit in start}
        loss = {unit: dict(zip(formats, (0.01, 0.004, 0.002, 0))) for unit in start}
        prefill = {unit: {fmt: dict.fromkeys(WORKLOADS, delta) for fmt, delta in
                         zip(formats, (0, -5, -3, 20))} for unit in start}
        args = (start, formats, encoded, 4, 5, loss, 0.01, prefill, self.targets)
        rows, counts = freeze_pool(*args)
        self.assertEqual((rows, counts), freeze_pool(*args))
        self.assertEqual(len({row["map_id"] for row in rows}), len(rows))
        self.assertEqual(set(row["stratum"] for row in rows), {"matched", "smaller", "larger_under_cap"})
        self.assertTrue(all(row["encoded_file_bytes"] <= 42 for row in rows))
        matched = [row for row in rows if row["stratum"] == "matched"]
        self.assertTrue(all(row["prefill_ordering_signal_ms"]["long"] == 0 for row in matched))

    def test_schedule_limits_logical_budget_with_overlap(self):
        rounds = list(schedule({"orders": {"quality": list("ABCDEFG"), "guided": list("ABPQRST")}}))
        self.assertEqual(len(rounds), 6)
        self.assertEqual(rounds[0][2], ARMS)
        self.assertEqual(rounds[1][2], ARMS[::-1])
        self.assertEqual(len({choice for _, choices, _ in rounds for choice in choices.values()}), 10)

    def test_scoring_keeps_feasible_and_closest_and_no_winner_stays_empty(self):
        def row(key, long_margin):
            margins = {work: dict.fromkeys(METRICS, 5) for work in WORKLOADS}
            margins["long"]["ttft_ms"] = long_margin
            return {"map_id": key, "margins": margins, "timing_reasons": ["TTFT"] if long_margin < 0 else []}

        rows = {"guided": [row("closest", -1), row("miss", -15)], "quality": [row("quality-miss", -8)]}
        self.assertEqual(scoring_ids(rows, self.targets), ["closest", "quality-miss"])
        result = comparison(rows, {"measured_quality": {}, "frozen_targets": self.targets, "request_visits": {}}, {})
        self.assertIsNone(result["arms"]["guided"]["best_map_id"])
        self.assertTrue(result["set_changed"])

    def test_resume_clears_handoff_before_reading_source_hashes(self):
        original = {"status": "complete", "final_selection": {"eligible": True},
                    "candidate_map_ids_for_protocol_freeze": ["old"], "request_visits": {"old": "proof"}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manifest.json"
            p6_followup.write_json(path, original)

            def interrupted(_):
                first = p6_followup.read(path)
                self.assertEqual(first["status"], "resume verification pending")
                self.assertIsNone(first["final_selection"])
                self.assertEqual(first["candidate_map_ids_for_protocol_freeze"], [])
                self.assertEqual(first["request_visits"], original["request_visits"])
                raise InterruptedError("simulated read failure")

            with (patch.multiple(p6_followup, PATH=path, RAW=root / "raw"),
                  patch.object(p6_followup, "source_hashes", side_effect=interrupted)):
                with self.assertRaises(InterruptedError):
                    p6_followup.FollowupJournal({"config": {}, "frozen_prompt_token_ids": {}},
                                                {"frozen_targets": self.targets})
