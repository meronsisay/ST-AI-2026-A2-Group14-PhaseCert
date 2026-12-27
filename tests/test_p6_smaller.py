import unittest

from phasecert import p6_smaller as study


class SmallerMapTests(unittest.TestCase):
    def test_pool_is_strictly_smaller_deduplicated_and_mixed(self):
        formats = ("q4_k", "q5_k", "q6_k", "q8_0")
        start = {"a": "q4_k", "b": "q5_k", "c": "q5_k", "d": "q5_k"}
        encoded = {unit: dict(zip(formats, (8, 10, 13, 24))) for unit in start}
        loss = {unit: dict(zip(formats, (.03, .02, .01, 0))) for unit in start}
        prefill = {unit: {fmt: dict.fromkeys(study.WORKLOADS, delta)
                          for fmt, delta in zip(formats, (0, -5, -3, 20))} for unit in start}
        args = (start, formats, encoded, 2, 3, loss, 0.01, prefill, 44)
        rows, total = study.build_pool(*args)
        self.assertEqual((rows, total), study.build_pool(*args))
        self.assertTrue(rows)
        self.assertEqual(len({row["map_id"] for row in rows}), len(rows))
        for row in rows:
            self.assertGreater(row["estimated_bytes_saved"], 0)
            self.assertLess(row["encoded_file_bytes"], 43)
            self.assertGreaterEqual(len(set(row["unit_map"].values())), 2)

    def test_shared_coverage_keeps_ordering_signal_and_reserves_one_slot(self):
        def row(key, change, quality, phase):
            return {"map_id": key, "changes": {"a": change}, "predicted_train_kl": quality, "phase": phase}

        pool = [row("a", ["q5_k", "q4_k"], 1, 2), row("b", ["q5_k", "q4_k"], 2, 3),
                row("c", ["q6_k", "q5_k"], 3, 1)]
        self.assertEqual(study.coverage_order(pool, study.quality_key), ["a", "c", "b"])
        self.assertEqual(study.coverage_order(pool, lambda row: row["phase"]), ["c", "a", "b"])
        self.assertEqual(study.SEARCH + study.CONFIRM, 6)

    def test_confirmation_requires_both_receipts_and_does_not_transfer_arm_eligibility(self):
        first = {"status": "measured", "map_id": "first", "reasons": []}
        second = {"status": "measured", "map_id": "second", "reasons": []}
        missed = {"status": "measured", "map_id": "missed", "reasons": ["latency"]}
        quality = {key: {"metrics": {"mean_kl": {"mean": kl}}} for key, kl in
                   (("first", .014), ("second", .013), ("missed", .001))}
        nominees = study.nominations({"quality": [first, second], "guided": [missed]},
                                     quality, {"train_kl": .014023})
        self.assertEqual(nominees, {"quality": "second", "guided": None})
        data = {"verified_maps": {"second": {"path": "fixture"}}, "request_visits": {"candidate-second": {}}}
        self.assertEqual(study.final_inputs(data, nominees), [])
        data["request_visits"]["confirm-second"] = {}
        required = study.final_inputs(data, nominees)
        self.assertEqual(required, [("second", {"path": "fixture"},
                                     {"candidate-second": True, "confirm-second": True}, None)])

    def test_size_mismatch_consumes_search_position_without_a_visit(self):
        data = {"verified_maps": {"map": {"total_file_bytes": study.START_BYTES}}}
        design = {"orders": {"quality": ["map"], "guided": ["map"]},
                  "pool": [{"map_id": "map", "encoded_file_bytes": study.START_BYTES-1, "changes": {},
                            "prefill_ordering_signal_ms": {}}]}
        rows = study.search_rows(data, design)
        for arm in study.base.ARMS:
            self.assertEqual(len(rows[arm]), 1)
            self.assertEqual(rows[arm][0]["status"], "skipped")
            self.assertEqual(rows[arm][0]["bytes_saved"], 0)
