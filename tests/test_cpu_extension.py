"""Model-free checks for supplemental validation and paired reporting."""

import math
import unittest
from random import Random
from types import SimpleNamespace

from phasecert.cpu_extension_report import contrast
from phasecert.cpu_night1_resume import matched_readback
from phasecert.cpu_extension_validation import source_windows, summarize_task
from phasecert.cpu_night1_arc import extended_arc


class CpuExtensionTest(unittest.TestCase):
    def test_arc_capacity_recovery_is_scoped_to_exact_added_payload(self):
        frozen = {"path": "added.bin", "sha256": "abc"}
        self.assertTrue(extended_arc(dict(frozen), frozen))
        self.assertFalse(extended_arc({**frozen, "path": "original.bin"}, frozen))
        self.assertFalse(extended_arc({**frozen, "sha256": "changed"}, frozen))

    def test_perplexity_uses_total_nll_and_scored_token_count(self):
        result = summarize_task([{"nll": 255*math.log(10), "tokens": 255},
                                 {"nll": 510*math.log(20), "tokens": 510}])
        self.assertAlmostEqual(result["value"], 10**(1/3)*20**(2/3))
        self.assertEqual(result["tokens"], 765)

    def test_accuracy_uses_all_items_and_rejects_overlap(self):
        first = {"items": [{"source_id": "a", "correct": 0}]}
        extra = {"items": [{"source_id": "b", "correct": 1}, {"source_id": "c", "correct": 1}]}
        self.assertEqual(summarize_task([first, extra])["value"], 2/3)
        with self.assertRaisesRegex(ValueError, "overlap"):
            summarize_task([first, first])

    def test_added_spans_are_deterministic_and_do_not_overlap(self):
        original = {"source_rows": [2, 5]}
        rows = ["a"*10_000]*40
        added = list(source_windows(rows, original, 0, Random(1)))
        self.assertTrue(added)
        self.assertEqual(added, list(source_windows(rows, original, 0, Random(1))))
        self.assertTrue(all(stop <= 2 or start >= 5 for start, stop, _ in added))
        self.assertTrue(all(len(text) == 20_000 for _, _, text in added))

    def test_partial_contrast_never_supplies_p_value(self):
        first = {str(i): 1 for i in range(6)}
        second = {str(i): 2 for i in range(7)}
        result = contrast(first, second, higher=False)
        self.assertEqual(result["pairs"], 6)
        self.assertEqual(result["wins"], 6)
        self.assertIsNone(result["p_exact_two_sided"])

    def test_matched_handoff_uses_block_readback_with_same_journal(self):
        journal = object()
        config = {"model": {}, "runtime": {}, "threads": 8}
        legacy = SimpleNamespace(manifest=journal, config={**config, "units": {"attn_k@g0": {}}})
        blocks = SimpleNamespace(manifest=journal, config={**config, "units": {f"blk.{i}": {} for i in range(28)}})
        cache = SimpleNamespace(runtime=blocks)
        called = []

        def matches(runtime, unused_cache, ablation, artifacts, baseline):
            called.append((runtime, baseline))

        matched_readback(matches, legacy, cache, {}, {}, "uniform")
        self.assertEqual(called, [(blocks, "uniform")])


if __name__ == "__main__":
    unittest.main()
