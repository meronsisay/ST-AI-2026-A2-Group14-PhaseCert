"""No test launches llama.cpp. Saved receipts or stand-ins replace every process."""

import csv
import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from gguf import GGUFWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import reframe as run
import reframe_analysis as analysis

from phasecert import m3_stream as stream
from phasecert.config import load_config
from phasecert.cpu_extension_validation import check_payload, tokens_for
from phasecert.m2_protocol import read
from phasecert.m2_windows import PowerBlocked
from phasecert.pack import pack

BLOCKS = load_config(ROOT / "configs/phasecert.blocks.json")


class Sandbox(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=ROOT / "runs", prefix="reframe-test-")
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        (self.out / "PLAN.md").write_text("plan", encoding="utf8")
        self.guard = SimpleNamespace(check=lambda: None, admit=lambda: None, floor=0, record={"ac_losses": []})
        for p in (patch.multiple(run, FOLDER=self.out.name, OUT=self.out, RAW=self.out / "raw", PLAN=self.out / "PLAN.md",
                                 MODELS=self.out / "models"),
                  patch("phasecert.m2_protocol.on_ac", return_value=True),
                  patch("phasecert.m2_protocol.sleep_events", return_value=[]), patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        signed = read(run.pilot.SIGNOFF)
        env = SimpleNamespace(manifest=SimpleNamespace(data={"inputs": signed["inputs"]}), capabilities={}, _verified_inputs={})
        self.session = run.Session(self.guard, env)


class PlanTests(unittest.TestCase):
    def test_visit_counts_and_interleaving(self):
        self.assertEqual({g: len(x["rows"]) for g, x in run.GROUPS.items()}, {"a1": 21, "b": 12, "switch": 6, "a3": 15, "a2": 6})
        for group in run.GROUPS.values():
            rows = group["rows"]
            self.assertEqual(len({r["visit"] for r in rows}), len(rows))
            self.assertEqual(len(set(Counter(r["file"] for r in rows).values())), 1)
            for n in {r["round"] for r in rows}:
                names = [r["file"] for r in rows if r["round"] == n]
                self.assertEqual(len(names), len(set(names)))

    def test_maps_match_the_request(self):
        counts = {n: Counter(s["map"]) for n, s in {**run.A1_NEW, **run.A3_NEW}.items()}
        self.assertEqual(counts["alt-q4_k-q8_0"], {"q4_k": 14, "q8_0": 14})
        self.assertEqual(counts["one-q5_k-in-q4_k"], {"q4_k": 27, "q5_k": 1})
        self.assertEqual(counts["one-q6_k-in-q8_0"], {"q8_0": 27, "q6_k": 1})
        self.assertEqual(counts["3b-alt-q4_k-q5_k"], {"q4_k": 18, "q5_k": 18})

    def test_map_arguments_equal_the_original_packer(self):
        spec, seen = run.NEW["alt-q4_k-q8_0"], []

        class Stop(Exception):
            pass

        def record(tool, args, label=None):
            seen.extend(map(str, args))
            raise Stop

        runtime = SimpleNamespace(config=BLOCKS, probe=lambda: None, verify_input=lambda m: Path("model.gguf"), run=record)
        with self.assertRaises(Stop):
            pack({f"blk.{i}": f for i, f in enumerate(spec["map"])}, ROOT / "models/never.gguf", runtime=runtime, cache_enabled=False)
        ours = list(map(str, run.quantize_args(spec, Path("model.gguf"), Path("out.gguf"))))
        seen[seen.index("model.gguf") + 1] = "out.gguf"
        self.assertEqual(ours, seen)

    def test_mixture_arguments(self):
        for name, spec in run.B_NEW.items():
            args = list(map(str, run.quantize_args(spec, "m", "t")))
            self.assertNotIn("--pure", args)
            self.assertEqual("--imatrix" in args, name.endswith("imatrix"))
            self.assertEqual("--output-tensor-type" in args, name.endswith("plain-q8"))
            self.assertEqual(args[-2:], [spec["type"], "8"])

    def test_conditions_change_only_what_they_should(self):
        with patch.dict(os.environ, {"GGML_CPU_TILED_MM_FORCE": "1"}):
            with run.conditions("a1"):
                self.assertFalse([k for k in os.environ if k.startswith("GGML_")])
                self.assertEqual((stream.CONTEXT, stream.MEASUREMENT["context"]), (1280, 1280))
            with run.conditions("a2"):
                self.assertEqual((stream.CONTEXT, stream.MEASUREMENT["context"]), (4096, 4096))
            with run.conditions("switch"):
                self.assertEqual({k: v for k, v in os.environ.items() if k.startswith("GGML_")}, {"GGML_CPU_TILED_MM": "0"})
        self.assertEqual((stream.CONTEXT, stream.MEASUREMENT["context"]), (1280, 1280))

    def test_tensor_check_rejects_a_wrong_format(self):
        path = read(run.pilot.SIGNOFF)["uniform_packs"]["q5_k"]["path"]
        original, packed = run.tensors([ROOT / BLOCKS["model"]["path"]]), run.tensors([path])
        run.check_tensors({"map": ["q5_k"] * 28}, original, packed)
        for spec in ({"map": ["q4_k"] * 28}, {"map": ["q5_k"] * 28, "model": "3b"}):
            with self.assertRaises(ValueError):
                run.check_tensors(spec, original, packed)


class BuildTests(Sandbox):
    def test_every_part_b_file_builds_and_can_be_renamed(self):
        for name in ("q4_k_m-imatrix", "q4_k_m-plain-q8"):
            def quantize(tool, args, label=None, name=name):
                writer = GGUFWriter(args[-3], "qwen2")
                if name.endswith("imatrix"):
                    writer.add_int32("quantize.imatrix.entries_count", 196)
                writer.add_tensor("x", np.zeros((2, 32), dtype=np.float32))
                for step in (writer.write_header_to_file, writer.write_kv_data_to_file, writer.write_tensors_to_file, writer.close):
                    step()
            runtime = SimpleNamespace(verify_input=lambda item: item["path"], run=quantize)
            with patch.object(run, "check_tensors"), patch.object(run, "source", return_value=[{"path": "input"}]), \
                    patch.object(run, "tensors", return_value={}):
                pack_ = run.build(runtime, name)
            self.assertTrue(Path(pack_["path"]).is_file())
            self.assertTrue((self.out / "files" / f"{name}.json").is_file())


class VisitTests(Sandbox):
    def saved(self):
        commands = {}
        for source in ("cpu-ram-pilot", "cpu-de-corrective"):
            data = read(ROOT / f"runs/manifests/{source}.json")
            for visit in data["visits"].values():
                if visit.get("receipt"):
                    command = data["commands"][visit["receipt"]["command_id"]]
                    commands[Path(command["argv"][2]).resolve()] = command
        return commands

    def replay(self, runtime, packed, label, prompts):
        self.launched.append(label)
        if self.fail_after is not None and len(self.launched) > self.fail_after:
            raise PowerBlocked("simulated power loss")
        old = {k: v for k, v in self.commands[Path(packed["path"]).resolve()].items()
               if k not in ("command_id", "job_key", "ac_at_start", "ac_at_end", "ac_losses", "raw_sha256")}
        command = {k: old[k] for k in ("argv", "cwd", "started_at", "stdout", "stderr", "trace")}
        runtime.manifest.data["commands"].append(command)
        runtime.manifest.save()
        command.update(old)
        runtime.manifest.save()

    def test_batch_resumes_after_power_loss_and_reaches_the_tables(self):
        self.commands, self.launched, self.fail_after = self.saved(), [], 4
        known = {"q4_k", "q5_k", "q8_0"}
        real = run.pack_for
        with patch.object(run.BatchRuntime, "run_server", lambda *a: self.replay(*a)), \
                patch.object(run, "pack_for", lambda n: real(n) if n in known else None):
            with self.assertRaises(PowerBlocked):
                run.run_visits(self.session, "a1")
            self.assertEqual(len(read(self.out / "visits-a1.json")["visits"]), 4)
            self.fail_after = None
            run.run_visits(self.session, "a1")
            rows = analysis.visit_rows("a1")
            self.assertEqual(Counter(r["status"] == "file not built" for r in rows), {True: 12, False: 9})
            self.assertEqual(sum(r.get("overhead_mb") is not None for r in rows), 9)
            count = len(self.launched)
            run.run_visits(self.session, "a1")
            self.assertEqual(len(self.launched), count)
            result = {r["file"]: r for r in analysis.a1(rows)}
            self.assertTrue(all(r["holds"] for r in result.values()))
            self.assertAlmostEqual(result["q5_k"]["mean"], 194.0, delta=0.6)
            analysis.main()
            with (self.out / "visits.csv").open(encoding="utf8") as f:
                self.assertEqual(len([r for r in csv.DictReader(f) if r["group"] == "a1"]), 21)

    def test_receipts_with_the_wrong_context_are_rejected(self):
        self.commands, self.launched, self.fail_after = self.saved(), [], None
        with patch.object(run.BatchRuntime, "run_server", lambda *a: self.replay(*a)):
            run.run_visits(self.session, "a2")
        self.assertEqual({v["status"] for v in read(self.out / "visits-a2.json")["visits"].values()}, {"another failure"})
        self.assertEqual(len(self.launched), 12)

    def test_the_server_receives_the_context_and_switch(self):
        seen = []

        def refuse(runtime, argv, **options):
            seen.append((argv[argv.index("-c") + 1], (options["env"] or os.environ).get("GGML_CPU_TILED_MM")))
            raise OSError("no launch in tests")

        with patch.object(run.BatchRuntime, "open_server", refuse):
            for group in ("a1", "a2", "switch"):
                rows = [r for r in run.GROUPS[group]["rows"] if r["file"] == "q5_k"][:1]
                with patch.dict(run.GROUPS[group], {"rows": rows}):
                    run.run_visits(self.session, group)
        self.assertEqual(seen, [("1280", None)] * 2 + [("4096", None)] * 2 + [("1280", "0")] * 2)

    def test_a_failed_step_is_recorded_and_the_batch_continues(self):
        self.assertIsNone(self.session.attempt("bad step", lambda: 1 / 0))
        self.assertEqual(read(self.out / "problems.json")[0]["step"], "bad step")

    def test_uncommitted_plan_is_refused(self):
        with self.assertRaises(ValueError):
            run.require_committed(self.out / "PLAN.md")


class ScoreTests(Sandbox):
    def test_panels_are_the_frozen_validation_inputs_and_tokens(self):
        for datasets, tokens in run.panels().values():
            self.assertEqual(set(datasets), set(analysis.TASKS))
            for data in datasets.values():
                self.assertEqual(data["split"], "validation")
                for spec in data.get("spans", [data]):
                    check_payload(spec)
                    if "spans" in data:
                        tokens_for(spec, tokens)

    def test_each_file_gets_22_scores_with_the_five_slot_rule_only_for_added_arc(self):
        calls = []
        native = lambda rt, pack, task, spec, tokens, verify_only: calls.append(("native", task)) or {}
        five = lambda rt, pack, spec, label, verify_only: calls.append(("five", label)) or {}
        with patch.object(run, "pack_for", lambda n: {"sha256": n}), patch.object(run, "native_piece", native), \
                patch.object(run.arc, "checked_score", five):
            run.run_scores(self.session)
        self.assertEqual(len(calls), 6 * 22)
        self.assertEqual(Counter(calls)["five", "arc_easy-added"], 6)
        self.assertEqual(Counter(calls)["native", "arc_easy"], 6)

    def test_saved_scores_reproduce_table_4_and_the_follow_up_interval(self):
        pieces, old = analysis.saved_scores()
        get = lambda sha: (lambda part, task: pieces(sha, part, task))
        q5 = {t: analysis.panel_vector(get(old.UNIFORM["q5_k"]), "expanded", t) for t in analysis.TASKS}
        self.assertEqual([round(analysis.headline(q5[t], t), 3) for t in analysis.TASKS], [10.070, 22.438, 75.0, 69.922, 75.391])
        mixed = [analysis.panel_vector(get(old.hard(1600, s)["sha256"]), "expanded", "wikitext2") for s in analysis.SEEDS]
        row = analysis.bootstrap(np.array(mixed), np.array([q5["wikitext2"]]), "wikitext2", np.random.default_rng(1))
        with (ROOT / "audit_2026_12/followup/p2_bootstrap.csv").open(encoding="utf8") as f:
            saved = next(r for r in csv.DictReader(f) if r["comparison"].startswith("1600") and r["panel"] == "expanded" and r["endpoint"] == "wikitext2")
        self.assertAlmostEqual(row["difference"], float(saved["ppl_change_pct"]), places=6)
        self.assertAlmostEqual(row["ci_low"], float(saved["ppl_ci_low_pct"]), delta=0.03)


class AnalysisTests(unittest.TestCase):
    def rows(self, values):
        return [{"file": f, "round": i, "file_bytes": 10**9, "overhead_mb": v, "peak_commit_bytes": 2 * 10**9}
                for f, found in values.items() for i, v in enumerate(found, 1)]

    def test_a_failed_prediction_is_reported_as_failed(self):
        result = analysis.a1(self.rows({"q4_k": [190.4], "one-q5_k-in-q4_k": [190.5], "alt-q4_k-q8_0": [194.0]}))
        self.assertEqual({r["file"]: r["holds"] for r in result}, {"q4_k": True, "one-q5_k-in-q4_k": False, "alt-q4_k-q8_0": False})

    def test_calibration_uses_first_visits_and_the_largest_format_value(self):
        rows = self.rows({"q4_k": [190, 300], "q5_k": [194, 300], "q8_0": [191, 300], "q6_k": [195, 300], "one-q5_k-in-q4_k": [193, 195]})
        row, = analysis.calibration(rows, "m", {f: f for f in run.UNIFORM}, ["one-q5_k-in-q4_k"])
        self.assertEqual((row["per_format_error_mb"], row["q4_k_constant_error_mb"]), (0, -4))

    def test_bootstrap_finds_no_difference_between_identical_files(self):
        x = np.array([np.linspace(0, 1, 32)])
        row = analysis.bootstrap(x, x, "c4", np.random.default_rng(0))
        self.assertEqual((row["difference"], row["p"]), (0, 1.0))


if __name__ == "__main__":
    unittest.main()
