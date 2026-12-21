import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from phasecert.cpu_study import evaluation_key
from phasecert.cpu_study_batch import shared_profiles


class StudyTests(unittest.TestCase):
    def test_one_artifact_build_serves_two_distinct_calibration_references(self):
        signed = {"uniform_packs": {"q8_0": {"sha256": "uniform"}},
                  "profiles": {"blk.0-q4_k": {"pack": {"unit_map": {"blk.0": "q4_k"}, "sha256": "profile"}}}}
        runtimes = []
        for label in ("a", "b"):
            data = {"draw": {"path": label+"-train.raw"},
                    "draw_reference": {"measurement": {"path": label+".kld", "sha256": label}}}
            runtimes.append(SimpleNamespace(manifest=SimpleNamespace(data=data, save=Mock()),
                                            verify_input=lambda artifact: artifact["path"]))
        cache = Mock()
        pack = {"path": "shared.gguf", "sha256": "profile"}
        cache.obtain.return_value = pack, {"origin": "test artifact"}

        def score(runtime, label, packed, text, ref):
            return {"reference_sha256": ref["sha256"], "pack_sha256": packed["sha256"], "text": text}

        with (
            patch("phasecert.cpu_study_batch.step", return_value=nullcontext()),
            patch("phasecert.cpu_study_batch.kl_score", side_effect=score) as observed,
        ):
            shared_profiles(signed, runtimes, cache)
        cache.obtain.assert_called_once()
        cache.evict_profile.assert_called_once_with(pack)
        self.assertEqual(observed.call_count, 4)
        self.assertEqual([r.manifest.data["draw_profiles"]["blk.0-q4_k"]["reference_sha256"] for r in runtimes],
                         ["a", "b"])

    def test_deterministic_cache_covers_artifact_input_and_evaluator(self):
        key = evaluation_key("gguf", "input", "runtime", {"context": 512})
        self.assertNotEqual(key, evaluation_key("different", "input", "runtime", {"context": 512}))
        self.assertNotEqual(key, evaluation_key("gguf", "other", "runtime", {"context": 512}))
        self.assertNotEqual(key, evaluation_key("gguf", "input", "other", {"context": 512}))
        self.assertNotEqual(key, evaluation_key("gguf", "input", "runtime", {"context": 1024}))
