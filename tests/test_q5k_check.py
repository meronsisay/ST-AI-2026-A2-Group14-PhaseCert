import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import q5k_check as check

from phasecert.cpu_corrective_report import native_visit
from phasecert.config import load_config
from phasecert.m2_protocol import read


class ScheduleTests(unittest.TestCase):
    def test_28_visits_alternate_abba_and_baab(self):
        rows = check.schedule()
        self.assertEqual((len(rows), len({r["visit"] for r in rows})), (28, 28))
        orders = ["".join("A" if r["arm"] == "policy" else "B" for r in rows[i:i+4]) for i in range(0, 28, 4)]
        self.assertEqual(orders, ["ABBA", "BAAB"] * 3 + ["ABBA"])
        files = Counter(r["file"] for r in rows)
        self.assertEqual((len(files), files.pop("q5_k"), set(files.values())), (10, 10, {2}))

    def test_recorded_packs_cover_the_schedule_and_match_the_skip_history(self):
        packs = check.recorded(read(check.pilot.SIGNOFF))
        self.assertEqual(set(packs), {r["file"] for r in check.schedule()})
        self.assertEqual(set(packs["q5_k"]["unit_map"].values()), {"q5_k"})
        with patch.object(check, "MIXED", (2026121604,)), self.assertRaises(ValueError):
            check.recorded(read(check.pilot.SIGNOFF))

    def test_finished_visits_are_not_repeated(self):
        rows, done = check.schedule(), []
        data = {"visits": {rows[0]["visit"]: {"status": "another failure"}}}
        files = {r["file"]: {"pack": r["file"]} for r in rows}
        check.run_schedule(SimpleNamespace(manifest=SimpleNamespace(data=data)), files,
                           lambda runtime, label, pack: done.append((label, pack)))
        self.assertEqual(done, [(r["visit"], r["file"]) for r in rows[1:]])

    def test_uncommitted_plan_is_refused(self):
        with self.assertRaises(ValueError):
            check.require_committed(check.OUT / "never-committed.md")


class AnalysisTests(unittest.TestCase):
    def test_saved_original_visits_reproduce_the_published_gain(self):
        rows = []
        for seed in check.SEEDS:
            name = f"cpu-de-prospective-seed-{seed}"
            archive = ROOT / f"runs/manifests/{name}.json"
            data = read(archive)
            for arm, old in (("policy", "hard_verified"), ("penalty", "penalty_only")):
                case = data["competitive"][str(seed)][old]
                for label in case["visits"]:
                    rows.append({"draw": seed, "arm": arm, **native_visit(
                        data, label, case["pack"], archive=archive, raw_root=ROOT / "runs/raw/cpu-de-prospective" / name)})
        result = check.summarise([r["difference_mb"] for r in check.draw_rows(rows)])
        self.assertEqual((round(result["mean"], 3), round(result["sd"], 3)), (24.591, 16.051))
        self.assertEqual(result["exact_wilcoxon_p"], 0.015625)
        self.assertTrue(result["mean_reaches_5_mb"])

    def test_a_draw_with_a_missing_visit_has_no_difference(self):
        rows = [{"draw": 2026121603, "arm": arm, "status": "completed within cap", "peak_working_set_bytes": 10**9}
                for arm in ("policy", "policy", "penalty")]
        self.assertIsNone(check.draw_rows(rows)[0]["difference_mb"])

    def test_replayed_receipts_pass_through_the_real_journal_retry_and_analysis(self):
        """Saved server receipts stand in for the server. No process is launched."""
        signed = read(check.pilot.SIGNOFF)
        packs = check.recorded(signed)
        sources = [ROOT / "runs/manifests/cpu-de-corrective.json",
                   *(ROOT / f"runs/manifests/cpu-de-prospective-seed-{seed}.json" for seed in check.SEEDS)]
        saved = {}
        for data in map(read, sources):
            for visit in data["visits"].values():
                if visit.get("receipt"):
                    saved.setdefault((visit["gguf_sha256"], visit["gguf_path"]), data["commands"][visit["receipt"]["command_id"]])
        broken = []

        def replay(runtime, packed, label, prompts):
            old = {k: v for k, v in saved[packed["sha256"], packed["path"]].items()
                   if k not in ("command_id", "job_key", "ac_at_start", "ac_at_end", "ac_losses", "raw_sha256")}
            command = {k: old[k] for k in ("argv", "cwd", "started_at", "stdout", "stderr", "trace")}
            journal = runtime.manifest
            journal.data["commands"].append(command)
            journal.save()
            command.update(old)
            if not broken:
                broken.append(label)
                command["error"] = "simulated invalid visit"
            journal.save()

        def visit(runtime, label, packed):
            check.pilot.verify_runtime_cap(runtime.manifest.data)
            row = check.pilot.collect(runtime, label, packed, runtime.manifest.data["frozen_prompt_token_ids"])
            runtime.manifest.data["visits"][label] = {"gguf_path": packed["path"], "gguf_sha256": packed["sha256"], **row}
            runtime.manifest.save()

        with TemporaryDirectory(dir=ROOT / "runs", prefix="q5k-test-") as folder:
            out = Path(folder)
            guard = SimpleNamespace(check=lambda: None, record={"ac_losses": []})
            files = {name: {"pack": pack} for name, pack in packs.items()}
            with (patch.multiple(check, FOLDER=out.name, OUT=out, RAW=out / "raw", VISITS=out / "visits.json",
                                 FILES=out / "files.json"),
                  patch("phasecert.m2_protocol.on_ac", return_value=True),
                  patch("phasecert.m2_protocol.sleep_events", return_value=[]), patch("builtins.print"),
                  patch.object(check.BatchRuntime, "run_server", replay)):
                check.write_json(check.FILES, files)
                config = load_config(ROOT / "configs/phasecert.blocks.json")
                journal = check.journal_for("visits", config, signed, {"working_set_cap_bytes": check.pilot.CAP}, guard)
                journal.data["inputs"] = signed["inputs"]
                check.run_schedule(check.BatchRuntime(config, journal), files, visit)
                check.analyse()
                rows = check.visit_rows(read(check.VISITS), files)
            invalid = [read(p)["reason"] for p in sorted((out / "raw/visits/records").glob("*-invalid-*.json"))]
            self.assertEqual(invalid, ["simulated invalid visit"])
            self.assertEqual([r["attempts"] for r in rows], [2] + [1] * 27)
            self.assertTrue(all(r["status"] in check.pilot.DONE for r in rows))
            self.assertEqual(len(list((out / "raw/visits/commands").glob("*.json"))), 29)
            self.assertEqual({p.name for p in out.glob("*.csv")}, {"visits.csv", "draws.csv", "overhead.csv"})


if __name__ == "__main__":
    unittest.main()
