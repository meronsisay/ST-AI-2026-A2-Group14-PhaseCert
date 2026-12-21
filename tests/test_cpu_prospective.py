import hashlib
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from phasecert.cpu_prospective import archive_candidates, session
from phasecert.cpu_prospective_analysis import binary_pairs, comparisons, has_footprint_match
from phasecert.cpu_prospective_plan import DEPLOYMENT, OPT_ENDPOINTS, QUALITY
from phasecert.discrete_de import ARMS
from phasecert.manifest import write_json


def observe(peak, statuses=("completed within cap", "completed within cap")):
    return {"pack": {"sha256": "fixture"},
            "visits": [{"status": status} for status in statuses],
            "quality": dict.fromkeys(QUALITY, 1),
            "deployment": {key: {"mean": peak, "n": 2} for key in (*DEPLOYMENT, "peak_commit_bytes")}}


def ablation(headroom, *, success=True):
    state = "completed within cap" if success else "completed over cap"
    return {"classifiable": True, "outcomes": {state: 2}, "success": success, "no_output": False,
            "violation": not success, "oom": False, "mean_headroom": headroom,
            "mean_peak": 1_600_000_000-headroom, "screening_rejections": 0,
            "seconds": dict.fromkeys(("optimizer", "packing", "screening", "independent_validation"), 0)}


class ProspectiveTests(unittest.TestCase):
    def test_night_resume_reuses_original_deadline_and_requires_order(self):
        start = datetime(2026, 12, 16, 19, tzinfo=timezone.utc)
        state = {}
        with self.assertRaises(ValueError):
            session(state, 2, start)
        first = session(state, 1, start)
        self.assertEqual(datetime.fromisoformat(first["deadline"]), start+timedelta(hours=8))
        self.assertEqual(session(state, 1, start+timedelta(hours=3)), first)
        session(state, 2, start+timedelta(days=1))
        with self.assertRaises(ValueError):
            session(state, 1, start+timedelta(days=1))

    def test_exact_footprint_margin_and_every_visit_cap(self):
        a = observe(1_555_000_000)
        b = observe(1_560_000_000)
        self.assertTrue(has_footprint_match({"phasecert_de": a, "activation": b}))
        self.assertFalse(has_footprint_match({"phasecert_de": a, "activation": observe(1_560_000_001)}))
        b["visits"][1]["status"] = "completed over cap"
        self.assertFalse(has_footprint_match({"phasecert_de": a, "activation": b}))

    def test_unmatched_remains_in_common_budget_nested_once_and_pvalues_sealed(self):
        case = {"observations": {"phasecert_de": observe(1_555_000_000), "activation": observe(1_561_000_000)},
                "ablation": {"penalty_only": ablation(-1, success=False), "hard_verified": ablation(1)},
                "nested": {arm: dict.fromkeys(OPT_ENDPOINTS, i) for i,arm in enumerate(ARMS)}}
        result = comparisons({"1":case}, ["1","2"], infer=False)
        self.assertEqual(result["matched_seeds"], [])
        self.assertEqual(result["observed_unmatched_seeds"], ["1"])
        self.assertEqual(result["incomplete_seeds"], ["2"])
        self.assertEqual(result["common_budget_descriptive"]["phasecert_de"]["deployment"]["peak_working_set_bytes"]["n"], 1)
        self.assertEqual(result["nested_optimizer_tests"]["adaptive_vs_fixed"]["fixed_mutation/first_hit"]["pairs"], 1)
        self.assertIsNone(result["primary_headroom"]["p_exact_two_sided"])
        self.assertIsNone(result["competitive_binary"]["oom"]["p_exact_mcnemar"])
        self.assertEqual(result["competitive_rates"]["hard_verified"]["successful_over_scheduled"], [1,2])

    def test_binary_oom_uses_only_classifiable_pairs(self):
        outcome = binary_pairs([(False,False), (True,False), (None,False), (False,True)], "actual OOM")
        self.assertEqual((outcome["classifiable_pairs"],outcome["penalty_only"],outcome["hard_only"]), (3,1,1))
        self.assertEqual(outcome["p_exact_mcnemar"], 1)

    def test_evicts_owned_candidate_only_when_recipe_is_byte_identical(self):
        with TemporaryDirectory() as location:
            raw = Path(location)
            cache_dir = raw/"gguf-cache"
            cache_dir.mkdir()
            upstream = raw/"source.gguf"
            upstream.write_bytes(b"weights")
            for key, payload in (("pass",b"headerweights"),("keep",b"otherweights")):
                path = cache_dir/f"{key}.gguf"
                path.write_bytes(payload)
                write_json(path.with_suffix(".json"), {"pack": {"path": str(path), "cache_key": key, "unit_map": {},
                            "sha256": hashlib.sha256(payload).hexdigest(),"total_file_bytes":len(payload)}})
            cache = SimpleNamespace(directory=cache_dir, journal=SimpleNamespace(raw=raw,guard=Mock()),
                                    paths={"q4_k":upstream},stable_path=lambda key: cache_dir/f"{key}.gguf",
                                    recipe=lambda _: (b"header",[("q4_k",0,7)],13),
                                    runtime=Mock(),evict_profile=Mock())
            archive_candidates(cache)
            self.assertEqual(cache.evict_profile.call_count,1)
            self.assertEqual(cache.evict_profile.call_args.args[0]["cache_key"],"pass")

    def test_batch_resume_skips_finished_night_work(self):
        from phasecert import cpu_prospective as runner

        seed = 2026121603
        with patch.object(runner,"bootstrap",return_value=Mock()), patch.object(runner,"journal_for") as opened, \
                patch.object(runner,"read",return_value={"archived_result":{"seed":seed},"archive_finished":"done"}), \
                patch.object(runner,"sha256",return_value="frozen"), \
                patch.object(runner,"runtime_for") as draw, patch.object(runner,"shared_profiles") as profiles:
            opened.return_value.data = {"config": runner.load_config()}
            runner.run_batches({"batches":[[seed]],"calibration":{"draws":[{"seed":seed}]}}, {},
                               {}, Mock(), 1, recover_standby=False)
            draw.assert_not_called()
            profiles.assert_not_called()

