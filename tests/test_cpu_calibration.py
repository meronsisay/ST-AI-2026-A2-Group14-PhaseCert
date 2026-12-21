import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from phasecert.calibration_cache import PackCache, pack_identity
from phasecert.calibration_cost import cost
from phasecert.cpu_calibration import TEXT_BYTES, draw_source
from phasecert.cpu_calibration_eval import kl_score, replay_metric
from phasecert.manifest import write_json


class CalibrationDrawTests(unittest.TestCase):
    def test_draw_is_repeatable_and_starts_after_original_prefix(self):
        rows = ["repeat calibration text. " * 1000 for _ in range(30)]
        expected = draw_source(rows)
        self.assertEqual(draw_source(rows), expected)
        raw, sample, _, start, candidates = expected
        self.assertGreaterEqual(start, TEXT_BYTES)
        self.assertGreater(candidates, 0)
        self.assertEqual(sample, raw[start:start+TEXT_BYTES])

    def test_cache_key_changes_for_owning_checkpoint_and_quantizer_options(self):
        config = {"model": {"sha256": "fp"}, "units": {"blk.0": {}}, "packing": {"pure": True}, "threads": 8,
                  "runtime": {"build": "b12900", "sha256": "zip"}}
        inputs = {"runtime_binaries": {"llama-quantize.exe": "exe", "ggml.dll": "dll"}, "train_sha256": "a"}
        assignment = {"blk.0": "q5_k"}
        original = pack_identity(config, inputs, assignment)
        self.assertEqual(original, pack_identity(config, {**inputs, "train_sha256": "new sample"}, assignment))
        for key in ("model", "packing", "runtime"):
            changed = deepcopy(config)
            changed[key]["sha256"] = "different"
            self.assertNotEqual(original, pack_identity(changed, inputs, assignment))
        self.assertNotEqual(original, pack_identity(config, inputs, {"blk.0": "q4_k"}))

    def test_recipe_changes_offsets_and_coalesces_unmodified_tensor_ranges(self):
        cache = object.__new__(PackCache)
        cache.template = bytes(48)
        cache.units = {"b": "blk.0"}
        cache.layouts = {
            "q8_0": {"a": (0, 8, 48, 32), "b": (12, 8, 80, 64), "c": (24, 8, 144, 32)},
            "q4_k": {"b": (12, 12, 80, 32)},
        }
        header, spans, size = cache.recipe({"blk.0": "q4_k"})
        self.assertEqual(spans, [("q8_0", 48, 32), ("q4_k", 80, 32), ("q8_0", 144, 32)])
        self.assertEqual(size, 144)
        self.assertEqual(int.from_bytes(header[12:16], "little"), 12)
        self.assertEqual(int.from_bytes(header[28:36], "little"), 64)
        self.assertEqual(cache.recipe({"blk.0": "q8_0"})[1], [("q8_0", 48, 128)])

    def test_cost_distinguishes_native_eval_from_partial_scoring_and_wall(self):
        command = {"wall_seconds": 85, "stdout_observations": [[i, ((i-1)//4)*16 + (i-1)%4*0.2 + 16]
                                                                 for i in range(1, 21)]}
        logs = ["0.01.500.000 I kl_divergence: computing over 20 chunks, n_ctx=512, batch_size=2048, n_seq=4",
                "kl_divergence: 15.6 seconds per pass",
                "llama_perf_context_print: prompt eval time = 63000.00 ms / 10240 tokens"]
        result = cost(command, logs)
        self.assertEqual(result["setup_through_model_load_s"], 1.5)
        self.assertEqual(result["native_prompt_eval_s"], 63.0)
        self.assertEqual(result["other_post_setup_s"], 20.5)
        self.assertAlmostEqual(result["scoring_plus_reference_io_15_observed_chunks_s"], 3)
        old = {"mean_kl": {"mean": 0.01}}
        self.assertEqual(replay_metric(old, old, {"mean_kl": 0.000002}), {"mean_kl": 0})
        with self.assertRaises(ValueError):
            replay_metric(old, {"mean_kl": {"mean": 0.02}}, {"mean_kl": 0.000002})

    def test_standby_recovery_reuses_one_distinct_slot(self):
        with TemporaryDirectory() as directory:
            results = Path(directory)
            journal = SimpleNamespace(data={"inputs": {"runtime_archive_sha256": "runtime"}}, results=results,
                                      saved=lambda key: None, save=lambda: None,
                                      guard=SimpleNamespace(check=lambda: None),
                                      prior=lambda key: [{"command_id": 1}, {"command_id": 2}])
            runtime = SimpleNamespace(manifest=journal)
            args = (runtime, "profile", {"path": "map.gguf", "sha256": "packed"}, "calibration",
                    {"context": 512, "chunks": 20, "path": "reference", "sha256": "ref", "raw_sha256": "train"})
            with patch("phasecert.cpu_calibration_eval.verified_command", side_effect=lambda runtime, key, *callbacks: {"key": key}):
                original = kl_score(*args)["key"]
                for attempt in (1, 2):
                    write_json(results / f"{original}-invalid-{attempt}.json",
                               {"command_id": attempt, "reason": "Windows sleep/resume during command: recorded"})
                recovered = kl_score(*args, recover_standby=True)["key"]
                self.assertNotEqual(recovered, original)
                self.assertEqual(kl_score(*args)["key"], recovered)
                self.assertEqual(len(journal.data["standby_recoveries"]), 1)
