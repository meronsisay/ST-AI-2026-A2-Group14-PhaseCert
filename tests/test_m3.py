import json
import unittest

from phasecert.m3_search import (acceptance, candidate_pool, file_bytes, initial_map, largest_failure, outcome,
                                 select_candidate)
from phasecert.m3_stream import GEN, SEEDS, parse_request


def observation(short=(100, 10), long=(300, 12)):
    return {"peak_commit_bytes": 900, "workloads": {
        work: {"ttft_ms": {"mean_ms": pair[0]}, "tpot_ms": {"mean_ms": pair[1]}}
        for work, pair in (("short", short), ("long", long))}}


def candidate(name, quality, pp, matrix):
    return {"map_id": name, "predicted_train_kl": quality, "predicted_prefill_delta_ms": {"short": pp, "long": pp},
            "diagnostic_decode_delta_ms_per_token": {"short": -100*quality, "long": -100*quality},
            "downgrade": matrix+"@g0", "upgrade": "up@g0", "signature": [matrix, "up"]}


class M3Tests(unittest.TestCase):
    def test_byte_accounting_counts_fixed_and_overhead_once(self):
        fmt = ("q4_k", "q5_k", "q6_k")
        encoded = {u: dict(zip(fmt, (10, 20, 30))) for u in ("a", "b")}
        losses = {"a": dict(zip(fmt, (.003, .001, 0))), "b": dict(zip(fmt, (.006, .001, 0)))}
        start = initial_map(losses, encoded, 100, 7, 147, fmt)
        self.assertEqual(start, {"a": "q5_k", "b": "q5_k"})
        self.assertEqual(file_bytes(start, encoded, 100, 7), 147)
        effects = {n: {(u, f): 0 for u in encoded for f in fmt} for n in (128, 1024)}
        pool, size = candidate_pool(start, fmt, encoded, losses, effects, effects, 100, 7, .001, 147, 0, 48)
        self.assertEqual(size, 2)
        self.assertTrue(all(row["encoded_file_bytes"] == 147 for row in pool))

    def test_different_failed_phases_change_deterministic_order(self):
        targets = {"short": {"ttft_ms": 100, "tpot_ms": 10}, "long": {"ttft_ms": 300, "tpot_ms": 12}}
        prefill = largest_failure([observation(short=(120, 10)), observation(short=(130, 10))], targets)
        decode = largest_failure([observation(long=(300, 16)), observation(long=(300, 15))], targets)
        a, b = candidate("a", 0.01, 10, "alpha"), candidate("b", 0.02, -10, "beta")
        self.assertEqual(select_candidate([a, b], [], "guided", prefill, 6, 3)[0], b)
        self.assertEqual(select_candidate([b, a], [], "guided", decode, 6, 3)[0], a)
        tied = {**a, "map_id": "z"}
        self.assertEqual(select_candidate([tied, a], [], "quality", decode, 6, 3)[0], a)

    def test_decode_probes_use_observed_effect_and_share_budget(self):
        a, b = candidate("a", .01, 10, "alpha"), candidate("b", .02, -10, "beta")
        c, d = candidate("c", .03, 0, "alpha"), candidate("d", .04, 0, "beta")
        pool = [d, b, a, c]
        history = []
        driver = {"workload": "long", "metric": "tpot_ms"}
        for effect in (2, -3):
            row, role, _ = select_candidate(pool, history, "guided", driver, 3, 2)
            self.assertEqual(role, "probe")
            history.append({"candidate": row, "role": role, "reference_relative_effects": {"long": {"tpot_ms": effect}}})
        row, role, signal = select_candidate(pool, history, "guided", driver, 3, 2)
        self.assertEqual((row, role, signal), (d, "decode-probe-guided", -3))
        history.append({"candidate": row, "role": role})
        self.assertIsNone(select_candidate(pool, history, "guided", driver, 3, 2))
        self.assertIsNone(select_candidate(pool, history, "quality", driver, 3, 2))

    def test_no_feasible_result_checks_both_latency_phases_and_quality(self):
        targets = {"peak_commit_bytes": 1000, "train_kl": .02,
                   "latency": {"short": {"ttft_ms": 100, "tpot_ms": 10}, "long": {"ttft_ms": 300, "tpot_ms": 12}}}
        reasons = acceptance(observation(short=(99, 11), long=(301, 11)), .030, targets, True, [])
        self.assertEqual(reasons, ["short tpot_ms exceeds limit", "long ttft_ms exceeds limit", "measured TRAIN KL above tolerance"])
        self.assertEqual(outcome([{ "pass": False}])["result"], "no feasible candidate found within budget")
        self.assertIsNone(outcome([])["best"])

    def test_stream_requires_one_identity_per_observed_token_and_real_intervals(self):
        final = {"stop": True, "timings": {"predicted_n": GEN, "prompt_n": 128, "cache_n": 0},
                 "tokens_evaluated": 128, "stop_type": "limit", "truncated": False,
                 "generation_settings": {"n_predict": GEN, "seed": SEEDS, "temperature": 0, "ignore_eos": True,
                                          "stream": True, "speculative.types": "none,none", "grammar": ""}}
        record = {"http_status": 200, "content_type": "text/event-stream", "reset": {"id_slot": 0}, "start_ns": 10,
                  "frames": [[10+(i+1)*1_000_000, "data: "+json.dumps({"tokens": [i], "stop": False})] for i in range(GEN)]}
        record["frames"].append([10+(GEN+1)*1_000_000, "data: "+json.dumps(final)])
        result = parse_request(record, 128)
        self.assertEqual((result["ttft_ms"], result["tpot_ms"], result["observed_tokens"]), (1, 1, GEN))
        record["frames"][1][1] = 'data: {"tokens":[1,2],"stop":false}'
        with self.assertRaisesRegex(ValueError, "exactly one token"):
            parse_request(record, 128)
