import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from phasecert.cpu_activation import activation_error, choose
from phasecert.cpu_quality import choice_binary, parse_choice, parse_ppl
from phasecert.cpu_repair_smoke import decision, soft_score


class CPUFeasibilityTests(unittest.TestCase):
    def test_activation_score_uses_channel_weights_and_numeric_tie_break(self):
        dense = np.array([[2, 3], [1, 5]], dtype=np.float16)
        packed = SimpleNamespace(data=np.array([[1, 1], [0, 5]], dtype=np.float32), tensor_type="fixture")
        with patch("phasecert.cpu_activation.dequantize", side_effect=lambda data, fmt: data):
            self.assertEqual(activation_error(dense, packed, np.array([4, 2])), 16)
        scores = {"blk.12": {"q4_k": 2, "q5_k": 1}, "blk.2": {"q4_k": 3, "q5_k": 2},
                  "blk.1": {"q4_k": 5, "q5_k": 1}}
        self.assertEqual(choose(scores, 1), {"blk.2": "q4_k", "blk.12": "q5_k", "blk.1": "q5_k"})

    def test_native_choice_binary_and_per_item_scores(self):
        items = [{"row": 0, "source_id": "x", "prompt": "Question?", "choices": ["a", "b"], "answer": 1},
                 {"row": 1, "source_id": "y", "prompt": "Second?", "choices": ["c", "d"], "answer": 0}]
        blob = choice_binary(items)
        count, start, second = struct.unpack_from("<III", blob)
        self.assertEqual((count, start, second), (2, 12, 51))
        self.assertEqual(blob[start+4:start+13], b"Question?")
        result = parse_choice("task\tacc_norm\n1\t0.00000000\n2\t50.00000000\n", items)
        self.assertEqual([x["correct"] for x in result["items"]], [0, 1])
        with self.assertRaises(ValueError):
            parse_choice("2\t50.00000000\n", items)

    def test_ppl_rejects_missing_chunk_output(self):
        with self.assertRaises(ValueError):
            parse_ppl("[1]4.0000,\nFinal estimate: PPL = 4.0000 +/- 0.02000", [1]*2048)

    def test_repair_separates_overcap_and_oom(self):
        self.assertAlmostEqual(soft_score(0.02, 120, 100, 0.1), 0.04)
        self.assertEqual(decision({"status": "completed within cap", "peak_working_set_bytes": 100}, 100), (True, None))
        self.assertEqual(decision({"status": "completed over cap", "peak_working_set_bytes": 101}, 100),
                         (False, "over-cap completion"))
        self.assertEqual(decision({"status": "confirmed OOM"}, 100), (False, "confirmed OOM"))
        self.assertEqual(decision({"status": "another failure"}, 100), (False, "invalid or missing memory evidence"))
