import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phasecert import cpu_de_final as final
from phasecert.cpu_de_final import ARMS, holm, memory_ablation, paired, summary, use_vendor_worker_memory
from phasecert.m3_stream import MEASUREMENT, request_key
from phasecert.manifest import sha256, write_json


class FinalStudyTests(unittest.TestCase):
    def test_three_draw_limit_and_exact_ties(self):
        lower = paired({"a": 1.5, "b": 2.5, "c": 3.5}, {"a": 2.0, "b": 3.0, "c": 4.0})
        self.assertEqual((lower["wins"], lower["ties"], lower["losses"]), (3, 0, 0))
        self.assertEqual(lower["p_exact_two_sided"], 0.25)
        ties = paired({"a": 2, "b": 3}, {"a": 2, "c": 4}, higher=True)
        self.assertEqual(ties["pairs"], 1)
        self.assertEqual(ties["ties"], 1)
        self.assertIsNone(ties["p_exact_two_sided"])
        holm({"ppl": lower, "ties": ties})
        self.assertEqual(lower["p_holm"], 0.5)
        self.assertIsNone(summary([1])["sd"])

    def test_over_cap_is_classifiable_but_never_an_oom(self):
        cases = {1: {"ablation": {"arms": dict(zip(ARMS, (
            {"deployment_visit": "left", "deployment_status": "completed over cap", "search_visits": []},
            {"deployment_visit": "right", "deployment_status": "completed within cap",
             "search_visits": [{"verifier_rejected": True}]})))}}}
        visits = {"left": {"status": "completed over cap", "working_set_headroom_bytes": -1},
                  "right": {"status": "completed within cap", "working_set_headroom_bytes": 5}}
        with patch("phasecert.cpu_de_final.verified_visit", side_effect=lambda _, __, name: visits[name]):
            data = memory_ablation(cases)
        self.assertEqual(data["mcnemar"], {"pairs": 1, "penalty_only_oom": 0, "hard_verified_oom": 0, "p_exact": 1.0})
        self.assertEqual(data["arms"]["hard_verified"]["verifier_rejections"], 1)
        self.assertEqual(data["headroom"]["differences"], {"1": 6})

    def test_vendor_budget_uses_worker_lifetime_peak(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stdout = root / "deployment.stdout"
            stdout.write_text("completed worker output\n", encoding="utf-8")
            argv = ["launcher.exe", "evaluate.py", "--worker", "deployment"]
            deployment = {"status": "complete", "cap_status": "completed within cap", "stdout": stdout.name,
                          "sha256": {"stdout": sha256(stdout)}, "command": argv, "exit_code": 0,
                          "peak_working_set_bytes": 5_000_000, "peak_commit_bytes": 6_000_000,
                          "start": "2026-12-12T20:00:00+00:00", "end": "2026-12-12T20:30:00+00:00"}
            vendor = {"stages": {"deployment": deployment}}
            with patch("phasecert.cpu_de_final.ROOT", root):
                missing = deepcopy(vendor)
                use_vendor_worker_memory(missing)
                self.assertEqual(missing["stages"]["deployment"]["cap_status"], "worker memory unverified")
                proof = {"status": "complete", "worker_started_at": "2026-12-12T20:00:01+00:00",
                         "worker_exit_code": 0, "worker_pid": 42, "launcher_pid": 41,
                         "worker_argv": ["python.exe", *argv[1:]], "launcher_argv": argv,
                         "stdout_sha256": sha256(stdout), "peak_working_set_bytes": 2_000_000_000,
                         "peak_commit_bytes": 2_100_000_000,
                         "peak_live_sample": {"peak_working_set_bytes": 1_999_000_000,
                                              "peak_commit_bytes": 2_099_000_000}}
                write_json(stdout.with_suffix(".process.json"), proof)
                use_vendor_worker_memory(vendor)
                self.assertEqual(deployment["cap_status"], "completed over cap")
                self.assertEqual(deployment["launcher_peak_working_set_bytes"], 5_000_000)
                self.assertEqual(deployment["working_set_headroom_bytes"], -400_000_000)


class VerifiedPublicationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.path = self.root / "phase.gguf"
        self.path.write_bytes(b"original artifact")
        self.artifact = {"path": str(self.path), "sha256": sha256(self.path),
                         "total_file_bytes": self.path.stat().st_size}
        self.archive = self.root / "run.json"
        self.raw = self.root / "commands"
        self.raw.mkdir()
        self.raw_receipt = self.raw / "000000.json"
        self.stack.enter_context(patch.object(final, "ROOT", self.root))
        self.stack.enter_context(patch.object(final.pilot, "PATH", self.archive))
        self.stack.enter_context(patch.object(final.pilot, "RAW", self.root))
        self.draw = {"plan": {"cap_bytes": final.pilot.CAP}, "request_protocol": MEASUREMENT,
                     "inputs": {}, "frozen_prompt_token_ids": {}}
        key = request_key({}, self.artifact, "pilot-de", {})
        self.command = {"command_id": 0, "job_key": key, "argv": ["llama-server", "-m", str(self.path)],
                        "wall_seconds": 5}
        self.draw["commands"] = [self.command]
        write_json(self.raw_receipt, self.command)
        self.result = self.set_peak(final.pilot.CAP)
        self.parse = self.stack.enter_context(patch.object(final.pilot, "visit_result", side_effect=lambda *_: self.result))

    def set_peak(self, peak):
        observed = {**final.pilot.cap_result(peak), "peak_working_set_bytes": peak,
                    "peak_commit_bytes": peak + 100, "workloads": {"short": {}, "long": {}}}
        self.draw["visits"] = {"de": {**observed, "gguf_sha256": self.artifact["sha256"],
                                     "gguf_path": str(self.path), "command_ids": [0],
                                     "receipt": {"key": self.command["job_key"], "command_id": 0, "sleep_events": [],
                                                 "timing": True, "measurement": deepcopy(observed)}}}
        return observed

    def observe(self):
        return final.verified_visit(self.draw, self.archive, "de", self.artifact)

    def test_raw_over_cap_rejects_forged_success(self):
        self.result = self.set_peak(final.pilot.CAP + 1)
        self.draw["visits"]["de"]["status"] = "completed within cap"
        with self.assertRaisesRegex(ValueError, "authoritative"):
            self.observe()

    def test_altered_peak_rejected(self):
        self.draw["visits"]["de"]["peak_working_set_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "authoritative"):
            self.observe()

    def test_artifact_identity_rejected(self):
        self.draw["visits"]["de"]["gguf_sha256"] = "foreign"
        with self.assertRaisesRegex(ValueError, "different artifact"):
            self.observe()

    def test_missing_receipt_rejected(self):
        self.raw_receipt.unlink()
        with self.assertRaisesRegex(ValueError, "Independent command receipt"):
            self.observe()

    def test_invalid_receipt_rejected(self):
        self.draw["visits"]["de"]["receipt"]["sleep_events"] = ["interrupted"]
        with self.assertRaisesRegex(ValueError, "Missing or invalid"):
            self.observe()

    def test_wrong_memory_threshold_rejected(self):
        self.draw["plan"]["cap_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "threshold"):
            self.observe()

    def test_valid_within_budget_resume_reparses_saved_receipt(self):
        self.assertEqual(self.observe()["working_set_headroom_bytes"], 0)
        self.assertEqual(self.observe()["status"], "completed within cap")
        self.assertEqual(self.parse.call_count, 2)

    def test_report_refuses_raw_over_cap_selection_before_writing(self):
        self.result = self.set_peak(final.pilot.CAP + 1)
        sources = [("phasecert_de", 1, self.archive, self.draw, self.artifact, "de")]
        with (patch.object(final, "freeze_plan"),
              patch.object(final, "study_artifacts", return_value=(sources, {})),
              patch.object(final, "quality_for", return_value=None),
              patch.object(final, "write_json") as publish, patch.object(final, "atomic_text") as report,
              patch("sys.argv", ["phasecert.cpu_de_final"])):
            with self.assertRaisesRegex(ValueError, "did not certify"):
                final.main()
            self.draw["visits"]["de"]["status"] = "completed within cap"
            with self.assertRaisesRegex(ValueError, "authoritative"):
                final.main()
        publish.assert_not_called()
        report.assert_not_called()

    def test_report_refuses_altered_artifact_before_writing(self):
        self.path.write_bytes(b"changed  artifact")
        with (patch.object(final, "freeze_plan"), patch.object(final, "collect", return_value={}),
              patch.object(final, "render", return_value="report"), patch.object(final, "study_artifacts",
                    return_value=([("phasecert_de", 1, self.archive, self.draw, self.artifact, "de")], {})),
              patch.object(final, "read", return_value={"config": {"model": {"path": self.path.name}}}),
              patch.object(final, "write_json") as publish, patch.object(final, "atomic_text") as report,
              patch("sys.argv", ["phasecert.cpu_de_final"])):
            with self.assertRaisesRegex(ValueError, "size or SHA256"):
                final.main()
        publish.assert_not_called()
        report.assert_not_called()

    def test_manuscript_note_is_idempotent(self):
        paper = self.root / "draft.md"
        paper.write_text("## 4.3 Limitations\n\nOriginal results.\n\n## 6. Open Science and Artifact Availability\n", encoding="utf-8")
        with patch.object(final, "PAPER", paper):
            final.update_paper_verification_note()
            previous = paper.read_bytes()
            final.update_paper_verification_note()
        self.assertEqual(paper.read_bytes(), previous)
        self.assertEqual(previous.count(b"Revalidated original CPU receipts"), 1)
