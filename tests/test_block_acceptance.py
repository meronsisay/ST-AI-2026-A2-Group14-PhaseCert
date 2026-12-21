import re
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from phasecert import block_acceptance
from phasecert.block_acceptance import BlockExperiment
from phasecert.config import FORMATS, MATRICES, ROOT, block_units
from phasecert.finalize import scope_for
from phasecert.m2_protocol import fingerprint, read
from phasecert.m3 import Experiment
from phasecert.m3_search import candidate_pool, initial_map, select_candidate
from phasecert.m3_stream import MEASUREMENT, request_key
from phasecert.manifest import sha256, write_json
from phasecert.pack import tensor_units, unit_regex


class BlockAllocationTests(unittest.TestCase):
    def test_independent_four_choice_assignments_and_exact_tensor_scope(self):
        layout = block_units(28)
        config = {"units": layout}
        self.assertEqual(len(tensor_units(config)), 196)
        for target, spec in layout.items():
            matched = {name for name in tensor_units(config) if re.fullmatch(unit_regex(spec), name)}
            self.assertEqual(matched, {f"{target}.{matrix}.weight" for matrix in MATRICES})
            self.assertIsNone(re.fullmatch(unit_regex(spec), f"{target}.attn_norm.weight"))
            self.assertIsNone(re.fullmatch(unit_regex(spec), "token_embd.weight"))
        units = ["blk.0", "blk.1", "blk.2", "blk.3"]
        encoded = {unit: dict(zip(FORMATS, (10, 20, 30, 40))) for unit in units}
        for rank, unit in enumerate(units):
            loss = {name: {fmt: float(index != ideal) for index, fmt in enumerate(FORMATS)}
                    for ideal, name in enumerate(units)}
            selected = initial_map(loss, encoded, 100, 5, 205, FORMATS)
            self.assertEqual(selected[unit], FORMATS[rank])
        for fmt in FORMATS:
            loss = {unit: {choice: float(choice != fmt) for choice in FORMATS} for unit in units}
            self.assertEqual(set(initial_map(loss, encoded, 100, 5, 265, FORMATS).values()), {fmt})

    def test_block_repair_pairs_and_measured_probe_budget(self):
        start = dict.fromkeys(block_units(4), "q5_k")
        encoded = {unit: dict(zip(FORMATS, (10, 20, 30, 40))) for unit in start}
        losses = {unit: {fmt: rank*(index+1) for rank, fmt in enumerate(FORMATS)} for index, unit in enumerate(start)}
        effects = {length: {(unit, fmt): -gain for unit in start for fmt, gain in costs.items()}
                   for length in (128, 1024) for costs in [dict(zip(FORMATS, (1, 3, 4, 6)))]}
        pool, count = candidate_pool(start, FORMATS, encoded, losses, effects, effects, 17, 3, 0, 100, 0, 48)
        self.assertEqual(count, 12)
        row, _, _ = select_candidate(pool, [], "guided", {"workload": "short", "metric": "ttft_ms"}, 2, 1)
        self.assertEqual(sum(start[unit] != fmt for unit, fmt in row["unit_map"].items()), 2)
        driver = {"workload": "long", "metric": "tpot_ms"}
        probe, role, _ = select_candidate(pool, [], "guided", driver, 2, 1)
        self.assertEqual(role, "probe")
        history = [{"candidate": probe, "role": role, "reference_relative_effects": {"long": {"tpot_ms": -1}}}]
        next_row, role, delta = select_candidate(pool, history, "guided", driver, 2, 1)
        self.assertEqual((role, delta), ("decode-probe-guided", -1))
        self.assertIsNone(select_candidate(pool, [*history, {"candidate": next_row}], "guided", driver, 2, 1))


class HandoffTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = temporary.name
        self.file = Path(directory) / "model.gguf"
        self.file.write_bytes(b"model")
        units = {"blk.0": "q4_k", "blk.1": "q8_0"}
        self.map_id = fingerprint(units)
        self.pack = {"unit_map": units, "map_sha256": self.map_id, "path": str(self.file),
                     "total_file_bytes": 5, "sha256": sha256(self.file)}
        self.data = {"config": {"runtime": {"path": "tools/pinned"}, "units": block_units(2), "formats": list(FORMATS)},
                     "request_protocol": MEASUREMENT, "selection_run_id": "test-block-run",
                     "inputs": {"frozen": True, "runtime_binaries": {"llama-server.exe": "pinned"}},
                     "commands": [], "request_visits": {}, "frozen_prompt_token_ids": {},
                     "frozen_targets": {"packed_file_bytes_cap": 5, "peak_commit_bytes": 10,
                                        "commit_observation": "post_exit_lifetime_max"},
                     "uniform_packs": {"q5_k": self.pack}, "candidates": {"candidate-0": {"map_id": self.map_id}},
                     "verified_maps": {self.map_id: self.pack}}
        self.raw = {}
        for label in ("uniform-1", "uniform-2", "candidate-0-1", "candidate-0-2"):
            self.visit(label)
        self.save_calls = []
        self.runner = BlockExperiment.__new__(BlockExperiment)
        self.runner.data, self.runner.model = self.data, self.file
        self.runner.journal = SimpleNamespace(save=lambda: self.save_calls.append(self.data.get("final_selection")))
        readback = patch("phasecert.finalize.verify", return_value={"total_file_bytes": 5})
        parse = patch("phasecert.finalize.parse_visit", side_effect=lambda command, *_: self.raw[command["command_id"]])
        self.addCleanup(readback.stop)
        self.addCleanup(parse.stop)
        readback.start()
        self.parse_visit = parse.start()

    def visit(self, label):
        key = request_key(self.data["inputs"], self.pack, label,
                          None if label == "uniform-1" else {}, scope_for(self.data))
        index = len(self.data["commands"])
        self.data["commands"].append({"argv": [str(ROOT / "tools/pinned/llama-server.exe"), "-m", str(self.file)],
                                      "job_key": key, "command_id": index})
        self.raw[index] = {"peak_commit_bytes": 9, "post_exit_peak_commit_bytes": 10}
        self.data["request_visits"][label] = {"key": key, "command_id": index, "timing": True,
                                              "sleep_events": [], "measurement": deepcopy(self.raw[index])}

    def assert_rejected(self, reason):
        self.assertIsNone(self.runner.finalize())
        self.assertFalse(self.data["candidate_map_ids_for_protocol_freeze"])
        self.assertIn(reason, " ".join(self.data["finalization"][0]["reasons"]))

    def test_equality_passes_fresh_and_on_resume(self):
        self.assertEqual(self.runner.finalize()["peak_commit_bytes"], 10)
        self.assertIsNone(self.save_calls[0])
        self.assertEqual(self.runner.finalize()["map_id"], self.map_id)
        self.assertEqual(self.data["final_selection"]["mode"], "memory")

    def test_block_runner_rechecks_completed_stage_without_replaying_requests(self):
        self.data.update(steps={}, plan={"packed_budget_reductions_bytes": [0]})
        self.runner.journal.guard = SimpleNamespace(check=lambda: None)
        with patch.object(self.runner, "uniform_packs"), patch.object(self.runner, "profile") as profiles, \
                patch.object(self.runner, "loss_table", return_value=({}, 0)), patch.object(self.runner, "announce"), \
                patch.object(self.runner, "ensure_visits") as visits, patch.object(self.runner, "candidate") as candidates, \
                patch("phasecert.m2.sleep_events", return_value=[]):
            self.assertEqual(self.runner.run()["map_id"], self.map_id)
            self.file.write_bytes(b"wrong")
            self.assertIsNone(self.runner.run())
        profiles.assert_called_once()
        visits.assert_called_once()
        candidates.assert_called_once()
        self.assertIsNone(self.data["final_selection"])

    def resume(self, *, visits=None, interrupt=False):
        """Run the normal entry point with real atomic writes in an isolated directory."""
        prior = deepcopy(self.data)
        prior_selection = {"map_id": self.map_id, "eligible": True, "peak_commit_bytes": 10}
        plan = {"packed_budget_reductions_bytes": [0], "targets": prior["frozen_targets"]}
        prior.update(status="complete", final_selection=prior_selection, finalization=[prior_selection],
                     reference_finalization={"eligible": True}, candidate_map_ids_for_protocol_freeze=[self.map_id],
                     plan=plan, steps={name: {"state": "complete", "windows": []} for name in (
                         "block_profiles", "uniform_requests", "candidate-0", "four_format_readback")})
        if visits is not None:
            prior["request_visits"] = visits
        snapshots = []
        runtime = SimpleNamespace(config=prior["config"], capabilities={})
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            raw = root / "runs/raw/p1-p5-blocks"
            path = root / "runs/manifests/p1-p5-blocks.json"
            write_json(path, prior)
            for command in prior["commands"]:
                write_json(raw / "commands" / f"{command['command_id']:06}.json", command)

            def record_save(destination, data):
                self.assertEqual(destination, path)
                write_json(destination, data)
                snapshots.append((read(destination), self.parse_visit.call_count))
                if interrupt and len(snapshots) == 1:
                    raise KeyboardInterrupt

            stack.enter_context(patch.multiple(block_acceptance, RAW=raw, PATH=path))
            stack.enter_context(patch.multiple("phasecert.manifest", ROOT=root, write_json=record_save))
            for name, result in (("load_config", prior["config"]), ("protocol", plan), ("Runtime", runtime),
                                 ("RequestRuntime", runtime), ("verify_inputs", ({}, self.file)),
                                 ("verify_history", ({}, {}))):
                stack.enter_context(patch.object(block_acceptance, name, return_value=result))
            awake = stack.enter_context(patch.object(block_acceptance, "Awake"))
            awake.return_value.record = {}
            stack.enter_context(patch.object(BlockExperiment, "uniform_packs"))
            stack.enter_context(patch.object(BlockExperiment, "loss_table", return_value=({}, 0)))
            replay = [stack.enter_context(patch.object(BlockExperiment, name))
                      for name in ("profile", "ensure_visits", "candidate")]
            if interrupt:
                with self.assertRaises(KeyboardInterrupt):
                    block_acceptance.execute()
                code = None
            else:
                code = block_acceptance.execute()
            for mock in replay:
                mock.assert_not_called()
            self.assertEqual(read(path), snapshots[-1][0])
        return code, snapshots, prior

    def assert_pending_first_write(self, snapshots, prior):
        first, parsed = snapshots[0]
        self.assertEqual(parsed, 0)
        self.assertIsNone(first["final_selection"])
        self.assertEqual(first["status"], "resume verification pending")
        self.assertEqual(first["finalization"], [])
        self.assertEqual(first["candidate_map_ids_for_protocol_freeze"], [])
        self.assertFalse(first.get("reference_finalization", {}).get("eligible"))
        self.assertEqual(first["previous_selection"]["map_id"], prior["final_selection"]["map_id"])
        self.assertNotIn("eligible", first["previous_selection"])
        self.assertEqual(first["request_visits"], prior["request_visits"])
        self.assertEqual(first["commands"], prior["commands"])

    def assert_no_resume_handoff(self, snapshots):
        for state, _ in snapshots:
            self.assertIsNone(state["final_selection"])
            self.assertFalse(state["candidate_map_ids_for_protocol_freeze"])
            self.assertFalse(any(row["eligible"] for row in state["finalization"]))

    def test_resume_first_write_and_handoff_reject_missing_or_changed_gguf(self):
        for name, replacement, reason in (("missing", None, "Unverified required evidence"),
                                          ("changed", b"other", "GGUF size or SHA256 differs")):
            with self.subTest(artifact=name):
                if replacement is None:
                    self.file.unlink()
                else:
                    self.file.write_bytes(replacement)
                code, snapshots, prior = self.resume()
                self.assert_pending_first_write(snapshots, prior)
                self.assertEqual(code, 2)
                self.assert_no_resume_handoff(snapshots)
                self.assertIn(reason, snapshots[-1][0]["finalization"][0]["reasons"][0])

    def test_resume_interrupted_at_first_write_leaves_no_eligible_selection(self):
        _, snapshots, prior = self.resume(interrupt=True)
        self.assertEqual(len(snapshots), 1)
        self.assert_pending_first_write(snapshots, prior)

    def test_resume_republishes_valid_selection_only_after_receipt_checks(self):
        code, snapshots, prior = self.resume()
        self.assert_pending_first_write(snapshots, prior)
        self.assertEqual(code, 0)
        self.assertEqual(snapshots[-1][0]["status"], "complete")
        self.assertEqual(snapshots[-1][0]["final_selection"]["timing_command_ids"], [2, 3])
        self.assertTrue(all(parsed >= 4 for state, parsed in snapshots if state["final_selection"] is not None))

    def test_resume_first_write_and_handoff_reject_missing_or_mismatched_receipt(self):
        for mismatch in (False, True):
            with self.subTest(mismatched=mismatch):
                self.parse_visit.reset_mock()
                visits = deepcopy(self.data["request_visits"])
                if mismatch:
                    visits["candidate-0-2"] = visits["candidate-0-1"]
                else:
                    visits.pop("candidate-0-2")
                code, snapshots, prior = self.resume(visits=visits)
                self.assert_pending_first_write(snapshots, prior)
                self.assertEqual(code, 2)
                self.assert_no_resume_handoff(snapshots)
                expected = "does not belong" if mismatch else "candidate-0-2"
                self.assertIn(expected, snapshots[-1][0]["finalization"][0]["reasons"][0])

    def test_one_byte_over_in_one_required_visit(self):
        self.raw[3]["post_exit_peak_commit_bytes"] = 11
        self.data["request_visits"]["candidate-0-2"]["measurement"] = deepcopy(self.raw[3])
        self.assert_rejected("measured peak process commit 11 exceeds 10")

    def test_missing_invalid_and_mismatched_peak(self):
        original = self.data["request_visits"].pop("candidate-0-2")
        self.assert_rejected("candidate-0-2")
        self.data["request_visits"]["candidate-0-2"] = original
        self.raw[3]["post_exit_peak_commit_bytes"] = 0
        self.assert_rejected("invalid peak")
        self.raw[3]["post_exit_peak_commit_bytes"] = 9
        self.assert_rejected("cached timing summary differs")

    def test_same_size_changed_gguf_and_map_receipt_mismatch(self):
        self.assertIsNotNone(self.runner.finalize())
        self.file.write_bytes(b"other")
        self.assert_rejected("GGUF size or SHA256 differs")
        self.file.write_bytes(b"model")
        self.data["request_visits"]["candidate-0-2"] = self.data["request_visits"]["candidate-0-1"]
        self.assert_rejected("does not belong")

    def test_size_cap_and_foreign_run(self):
        self.data["frozen_targets"]["packed_file_bytes_cap"] = 4
        self.assert_rejected("actual packed file bytes above cap")
        self.data["frozen_targets"]["packed_file_bytes_cap"] = 5
        self.data["selection_run_id"] = "other-run"
        self.assert_rejected("does not belong")

    def test_m3_completed_no_driver_and_exhaustion_do_not_bypass_handoff(self):
        runner = Experiment.__new__(Experiment)
        runner.data, runner.model, runner.journal = self.data, self.file, self.runner.journal
        self.data.update(frozen_target_sha256=fingerprint(self.data["frozen_targets"]),
                         starting_allocation={"map_id": self.map_id, "pack": self.pack},
                         starting_attempts={"0": {"map_id": self.map_id, "memory_feasible": True}},
                         steps={name: {"state": "complete"} for name in (
                             "uniform_and_freeze", "starting_allocation", "repair_timing", "repair_train_quality")},
                         scenario={"driver": None, "start_meets_latency": False},
                         candidate_map_ids_for_protocol_freeze=[self.map_id])
        runner.compare()
        self.assertEqual(self.data["diagnostic_start_map_id"], self.map_id)
        self.assertEqual(self.data["candidate_map_ids_for_protocol_freeze"], [])
        self.data["scenario"]["start_meets_latency"] = True
        runner.compare()
        self.assertIsNone(self.data["final_selection"])
        self.assertIn("start-0-1", self.data["finalization"][0]["reasons"][0])
        self.data.update(scenario={"driver": {"metric": "ttft_ms"}}, arms={"quality": [], "guided": []},
                         comparison={"quality": {"best": "stale"}, "guided": {"best": "stale"}})
        runner.compare()
        self.assertEqual(self.data["candidate_map_ids_for_protocol_freeze"], [])
        self.assertIsNone(self.data["comparison"]["guided"]["best"])

    def test_m3_no_repair_needed_requires_fresh_memory_and_latency_evidence(self):
        runner = Experiment.__new__(Experiment)
        runner.data, runner.model, runner.journal = self.data, self.file, self.runner.journal
        targets = self.data["frozen_targets"]
        targets.update(latency={work: {"ttft_ms": 5, "tpot_ms": 2} for work in ("short", "long")},
                       train_kl=0.02, rule={"same_prompt_relative_spread_limit": 0.2})
        self.data.update(frozen_target_sha256=fingerprint(targets), measured_quality={self.map_id: {}},
                         starting_allocation={"map_id": self.map_id, "pack": self.pack},
                         starting_attempts={"0": {"map_id": self.map_id, "memory_feasible": True}},
                         steps={name: {"state": "complete"} for name in ("uniform_and_freeze", "starting_allocation")},
                         scenario={"driver": None, "start_meets_latency": True})
        for label in ("start-0-1", "start-0-2"):
            self.visit(label)
            receipt = self.data["request_visits"][label]
            raw = self.raw[receipt["command_id"]]
            raw.update(requests=[], workloads={work: {"ttft_ms": {"mean_ms": 4}, "tpot_ms": {"mean_ms": 1}}
                                               for work in ("short", "long")})
            receipt["measurement"] = deepcopy(raw)
        with patch("phasecert.finalize.quality_for", return_value=({"mean_kl": {"mean": 0.01}}, [])), \
                patch.object(runner, "kl_args", return_value=[]):
            runner.compare()
            self.assertEqual(self.data["candidate_map_ids_for_protocol_freeze"], [self.map_id])
            self.raw[5]["workloads"]["short"]["ttft_ms"]["mean_ms"] = 6
            self.data["request_visits"]["start-0-2"]["measurement"] = deepcopy(self.raw[5])
            runner.compare()
        self.assertIsNone(self.data["final_selection"])
        self.assertIn("short ttft_ms exceeds limit", self.data["finalization"][0]["reasons"][0])


if __name__ == "__main__":
    unittest.main()
