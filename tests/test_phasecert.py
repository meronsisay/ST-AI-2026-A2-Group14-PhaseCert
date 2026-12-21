import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scipy.stats import t

from phasecert.bench import summarize
from phasecert.config import ROOT, units, validate
from phasecert.manifest import write_json
from phasecert.pack import tensor_regex
from phasecert.repair import repair
from phasecert.solver import solve, solve_combined, solve_quality_only


def fixture_config():
    path = ROOT / "configs/phasecert.template.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    digest = "a" * 64
    cfg["runtime"] = {"path": "tools/fixture", "build": "fixture", "sha256": digest,
                      "asset_url": "https://example.com/fixture.zip"}
    cfg["model"] = {"path": "models/fixture.gguf", "repo": "fixture/model", "revision": "fixture",
                    "sha256": digest, "metadata": {"architecture": "qwen2", "block_count": 29,
                    "context_length": 2048, "embedding_length": 1536, "feed_forward_length": 8960,
                    "attention_head_count": 12, "attention_head_count_kv": 2}}
    cfg["units"] = units(29)
    cfg["quality"].update(repo="fixture/data", revision="fixture", subset="fixture")
    for split in ("train", "test"):
        cfg["quality"][split] = {"path": f"data/wiki.{split}.raw", "sha256": digest, "parquet": f"{split}.parquet"}
    return cfg


class PhaseCertTests(unittest.TestCase):
    def test_regex_matches_only_selected_weight_tensors(self):
        pattern = re.compile(tensor_regex("attn_q", range(7, 14)))
        for layer in range(28):
            self.assertEqual(7 <= layer < 14, bool(pattern.search(f"blk.{layer}.attn_q.weight")))
        for name in ("blk.7.attn_q.bias", "blk.7.attn_k.weight", "prefix.blk.7.attn_q.weight",
                     "blk.7.attn_q.weight.extra", "blkX7.attn_q.weight"):
            self.assertIsNone(pattern.search(name))
        self.assertEqual([len(units(29)[f"attn_q@g{i}"]["layers"]) for i in range(4)], [8, 7, 7, 7])

    def test_milp_feasible_infeasible_and_tight_memory(self):
        q = {"a": {"q4_k": 4, "q8_0": 0}, "b": {"q4_k": 1, "q8_0": 0}}
        b = {unit: {"q4_k": 2, "q8_0": 4} for unit in q}
        p = {128: {"a": {"q4_k": 1, "q8_0": 3}, "b": {"q4_k": 1, "q8_0": 2}}}
        d = {128: {"a": {"q4_k": 1, "q8_0": 1}, "b": {"q4_k": 1, "q8_0": 1}}}
        self.assertEqual(solve(q, b, p, d, 1, 9, 3, 2, 0, 0), {"a": "q4_k", "b": "q8_0"})
        self.assertIsNone(solve(q, b, p, d, 1, 9, 3, 1, 0, 0))
        self.assertEqual(solve(q, b, p, d, 1, 5, 8, 8, 0, 0), {"a": "q4_k", "b": "q4_k"})
        self.assertIsNone(solve(q, b, p, d, 1, 4, 8, 8, 0, 0))
        self.assertEqual(solve_quality_only(q, b, 1, 7), {"a": "q8_0", "b": "q4_k"})
        self.assertEqual(solve_combined(q, b, p, d, 1, 9, 7, 0, 0, n_gen=2), {"a": "q4_k", "b": "q8_0"})

    def test_t_bound_matches_scipy(self):
        samples = [12, 11, 13, 12, 16, 14, 11, 12, 13, 14]
        actual = summarize(samples)
        expected = t.interval(0.90, len(samples) - 1, loc=statistics.mean(samples),
                              scale=statistics.stdev(samples) / math.sqrt(len(samples)))[1]
        self.assertAlmostEqual(actual["upper95_ms"], expected)
        self.assertAlmostEqual(actual["cv"], statistics.stdev(samples) / statistics.mean(samples))

    def test_phase_guided_repair_certifies_in_two_rounds(self):
        q = {"a": {"q8_0": 0, "q4_k": 1}, "b": {"q8_0": 0, "q4_k": 2}}
        b = {unit: {"q8_0": 4, "q4_k": 2} for unit in q}
        p = {128: {unit: {"q8_0": 11, "q4_k": 0} for unit in q}}
        d = {128: {unit: {"q8_0": 0, "q4_k": 0} for unit in q}}

        def measure(mapping):
            peak = 20 + sum(b[unit][fmt] for unit, fmt in mapping.items())
            ttft = 98 + sum(p[128][unit][fmt] for unit, fmt in mapping.items())
            return {"peak_bytes": peak, "workloads": {"128": {
                "peak_bytes": peak, "ttft": {"upper95_ms": ttft}, "tpot": {"upper95_ms": 3}}}}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repair.json"
            result = repair(dict.fromkeys(q, "q8_0"), q, b, p, d, 10, 40, 100, 4, 95, 3, measure,
                            log_path=path)
            self.assertTrue(result["certified"])
            self.assertEqual([row["unit"] for row in result["rounds"]], ["a", "b"])
            self.assertEqual([row["offsets"]["ttft@128"] for row in result["rounds"]], [3, 3])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)

    def test_validator_rejects_zero_ttft_exit_code_two(self):
        cfg = fixture_config()
        validate(cfg)
        cfg["limits"]["ttft_ms"] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            result = subprocess.run([sys.executable, str(ROOT / "src/validate_config.py"), str(path)],
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("limits.ttft_ms", result.stderr)

    def test_manifest_replaces_after_transient_reader_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            write_json(path, {"status": "running"})
            replace = type(path).replace
            calls = 0

            def briefly_locked(temporary, destination):
                nonlocal calls
                calls += 1
                if calls == 1:
                    self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"status": "running"})
                    raise PermissionError("simulated Windows reader lock")
                return replace(temporary, destination)

            with patch.object(type(path), "replace", briefly_locked):
                write_json(path, {"status": "complete"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"status": "complete"})
            self.assertEqual(calls, 2)

    def test_long_receipt_can_be_written_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            path = prefix / ("r" * (241 - len(str(prefix))) + ".json")
            write_json(path, {"rejected": True})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"rejected": True})


if __name__ == "__main__":
    unittest.main()
