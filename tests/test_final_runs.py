"""No test launches llama.cpp. Saved receipts or stand-ins replace every process."""

import re
import shutil
import sys
import unittest
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import final_analysis as analysis
import final_runs as run
import reframe as base

from phasecert import m3_stream as stream
from phasecert.m2_protocol import read
from phasecert.m2_windows import PowerBlocked
from phasecert.manifest import sha256


class Sandbox(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=ROOT / "runs", prefix="final-test-")
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        (self.out / "PLAN.md").write_text("plan", encoding="utf8")
        settings = run.configured(FOLDER=self.out.name, OUT=self.out, RAW=self.out / "raw", PLAN=self.out / "PLAN.md",
                                  MODELS=self.out / "models")
        for p in (settings, patch("phasecert.m2_protocol.on_ac", return_value=True),
                  patch("phasecert.m2_protocol.sleep_events", return_value=[]), patch("builtins.print")):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)
        self.guard = SimpleNamespace(check=lambda: None, admit=lambda: None, floor=0, record={"ac_losses": []})
        env = SimpleNamespace(manifest=SimpleNamespace(data={"inputs": read(base.pilot.SIGNOFF)["inputs"]}),
                              capabilities={}, _verified_inputs={})
        self.session = base.Session(self.guard, env)


class PlanTests(unittest.TestCase):
    def test_files_and_visit_counts(self):
        self.assertEqual([len(g) for g in (run.GROUP_A, run.GROUP_B, run.GROUP_C, run.OPTIONAL, run.missing_files())], [6, 7, 1, 7, 13])
        first = run.GROUPS["exp1"]["rows"]
        self.assertEqual(set(Counter(r["file"] for r in first).values()), {2})
        self.assertEqual([r["file"] for r in first[:15]], [r["file"] for r in first[:14:-1]])
        self.assertIn(run.Q5_K_M, {r["file"] for r in first})
        second = run.GROUPS["exp2"]["rows"]
        self.assertEqual(set(Counter((r["file"], r["threads"]) for r in second).values()), {3})
        self.assertEqual(len({r["visit"] for r in first + second}), 48)

    def test_maps_fit_the_limit_and_shared_maps_are_built_once(self):
        for row in run.MAPS["draws"].values():
            self.assertLessEqual(row["file_bytes"], run.MAPS["limit_bytes"])
            self.assertEqual(row["file_bytes"] + row["bytes_below_limit"], 1_285_494_528)
        self.assertEqual(run.file_for("a", 2026121606), run.file_for("a", 2026121609))
        self.assertEqual(run.GROUP_C["c-uniform-q5_k"], {"map": ["q5_k"] * 28, "imatrix": True, "embedding": "q5_k", "output": "q6_k"})
        self.assertEqual({s["embedding"] for s in run.GROUP_A.values()}, {"q8_0"})

    def test_every_block_gets_its_planned_format(self):
        for spec in run.NEW.values():
            args = list(map(str, run.quantize_args(spec, "in", "out")))
            rules = [args[i + 1].rsplit("=", 1) for i, a in enumerate(args) if a == "--tensor-type"]
            for i, fmt in enumerate(spec["map"]):
                for m in base.MATRICES:
                    hits = [f for pattern, f in rules if re.search(pattern, f"blk.{i}.{m}.weight")]
                    self.assertEqual(hits, [] if fmt == "q4_k" else [fmt])
            self.assertEqual(args[:3], ["--pure", "--imatrix", str(base.IMATRIX["path"])])

    def test_a_wrong_format_is_rejected(self):
        spec = run.GROUP_C["c-uniform-q5_k"]
        names = {f"blk.{i}.{m}.weight": "Q5_K" for i in range(28) for m in base.MATRICES} | {"token_embd.weight": "Q5_K", "output.weight": "Q6_K"}
        original = {n: ["F16", 1, [1]] for n in names}
        run.check_tensors(spec, original, {n: [k, 1, [1]] for n, k in names.items()})
        for wrong in ("output.weight", "blk.3.ffn_down.weight"):
            with self.assertRaises(ValueError):
                run.check_tensors(spec, original, {n: ["Q8_0" if n == wrong else k, 1, [1]] for n, k in names.items()})


class ThreadTests(Sandbox):
    """Replay saved Q4_K and Q5_K visits, with the thread count in the log rewritten."""

    def replay(self, runtime, packed, label, prompts, logged=None):
        source = read(ROOT / "runs/reframe_2026_12/visits-a1.json")
        name = "q4_k" if label.startswith("pilot-q4_k") else "q5_k"
        saved = source["commands"][source["visits"][f"{name}-1"]["receipt"]["command_id"]]
        self.launched.append((label, runtime.threads))
        if self.fail_after and len(self.launched) > self.fail_after:
            raise PowerBlocked("simulated power loss")
        old = {k: v for k, v in saved.items() if k not in ("command_id", "job_key", "ac_at_start", "ac_at_end", "ac_losses", "raw_sha256")}
        argv = list(old["argv"])
        stderr = self.out / f"{len(self.launched)}.txt"
        text = (ROOT / old["stderr"]).read_text(encoding="utf8")
        count = logged or runtime.threads
        stderr.write_text(text.replace("n_threads = 8 (n_threads_batch = 8)", f"n_threads = {count} (n_threads_batch = {count})"), encoding="utf8")
        command = {k: old[k] for k in ("cwd", "started_at", "stdout", "trace")} | {"argv": argv, "stderr": stderr.relative_to(ROOT).as_posix()}
        runtime.manifest.data["commands"].append(command)
        runtime.manifest.save()
        with patch.object(stream.subprocess, "Popen", lambda argv, **options: None):
            runtime.open_server(argv)
        command.update({k: v for k, v in old.items() if k not in command})
        runtime.manifest.save()

    def test_thread_counts_reach_the_server_and_the_tables_and_survive_power_loss(self):
        self.launched, self.fail_after = [], 5
        with patch.object(run.ThreadRuntime, "run_server", lambda *a: self.replay(*a)):
            with self.assertRaises(PowerBlocked):
                run.experiment_2(self.session)
            self.assertFalse(run.is_complete("experiment 2"))
            self.fail_after = None
            run.experiment_2(self.session)
        self.assertTrue(run.is_complete("experiment 2"))
        for label, threads in self.launched:
            self.assertIn(f"-t{threads}-", label)
        rows = [r for r in analysis.visit_table() if r["group"] == "exp2"]
        self.assertEqual(len(rows), 18)
        table = {r["threads"]: r for r in analysis.threads(rows)}
        self.assertEqual(set(table), {4, 8, 16})
        self.assertAlmostEqual(table[8]["gap_mb"], 193.371 - 190.803, places=2)
        self.assertEqual((table[8]["holds"], table[16]["holds"]), (True, False))

    def test_a_log_with_another_thread_count_is_rejected(self):
        self.launched, self.fail_after = [], None
        with patch.object(run.ThreadRuntime, "run_server", lambda *a: self.replay(*a, logged=6)):
            run.experiment_2(self.session)
        self.assertEqual({v["status"] for v in read(self.out / "visits-exp2.json")["visits"].values()}, {"another failure"})
        self.assertFalse(run.is_complete("experiment 2"))


class FlowTests(Sandbox):
    def test_missing_scores_are_the_143_listed_commands_and_rebuilt_files_are_removed(self):
        calls, removed = [], []
        cache = SimpleNamespace(obtain=lambda m, e: ({"sha256": e["sha256"]}, {}), evict_profile=lambda p: removed.append(p["sha256"]))
        native = lambda rt, pack, task, spec, tokens, verify_only: calls.append((pack["sha256"], task)) or {"measurement": 1}
        five = lambda rt, pack, spec, label, verify_only: calls.append((pack["sha256"], "arc_easy")) or {"measurement": 1}
        with patch.object(run, "PackCache", lambda *a: cache), patch.object(base, "native_piece", native), patch.object(base.arc, "checked_score", five):
            run.experiment_3(self.session)
            count = len(calls)
            run.experiment_3(self.session)
        self.assertEqual((count, len(calls), len(removed)), (143, 143, 13))
        listed = Counter()
        for row in analysis.csv_rows(ROOT / "audit_2026_12/followup/p1_missing_expanded_scores.csv"):
            listed[row["file_sha256"], row["task"]] += int(row["commands_missing"])
        self.assertEqual(Counter(calls), listed)
        self.assertTrue(run.is_complete("experiment 3"))

    def test_optional_rule(self):
        done = {name: {"complete": True} for name in run.EXPERIMENTS}
        self.assertTrue(run.optional_allowed(None, done, run.OPTIONAL_LATEST))
        self.assertFalse(run.optional_allowed(None, done, run.OPTIONAL_LATEST + timedelta(seconds=1)))
        self.assertFalse(run.optional_allowed(None, {**done, "experiment 2": {"complete": False}}, run.OPTIONAL_LATEST - timedelta(hours=5)))

    def test_a_blocked_experiment_does_not_stop_the_next(self):
        ran = []
        steps = {"experiment 1": lambda s: 1 / 0, "experiment 2": lambda s: ran.append(2), "experiment 3": lambda s: ran.append(3)}
        guard = type("G", (), {"__init__": lambda s, d: None, "__enter__": lambda s: s, "__exit__": lambda s, *a: None,
                               "admit": lambda s: None, "check": lambda s: None, "record": {"ac_losses": []}})
        inputs = read(base.pilot.SIGNOFF)["inputs"]
        env = SimpleNamespace(manifest=SimpleNamespace(data={"inputs": inputs}))
        with patch.object(base, "Guard", guard), patch.object(run, "EXPERIMENTS", steps), patch.object(run, "BatchRuntime", lambda *a: env), \
                patch.object(run, "verify_inputs"), patch.object(run, "analyse"), patch.object(run.psutil, "process_iter", return_value=[]):
            run.run()
        self.assertEqual(ran, [2, 3])
        self.assertIn("ZeroDivisionError", read(self.out / "problems.json")[0]["error"])
        self.assertFalse(read(self.out / "status.json")["optional"]["run"])


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.context = run.configured()
        self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)
        self.scores = analysis.Scores()

    def test_saved_results_are_reproduced(self):
        rows = analysis.compare(self.scores, "mixed 1600", "uniform q5_k", analysis.TASKS)
        first = {r["endpoint"]: r for r in rows}["wikitext2"]
        self.assertEqual(first["n"], 32)
        self.assertAlmostEqual(first["difference"], 0.38, places=2)
        self.assertAlmostEqual(first["p_holm"], 0.004, delta=0.004)
        ours = analysis.compare(self.scores, "Q5_K_M", "mixed 1500", analysis.TASKS, panel="original")[0]
        saved = next(r for r in analysis.csv_rows(ROOT / "runs/reframe_2026_12/part_b_bootstrap.csv") if r["file"] == run.Q5_K_M
                     and r["against"] == "our mixed 1500" and r["panel"] == "original" and r["endpoint"] == "wikitext2")
        self.assertAlmostEqual(ours["difference"], float(saved["difference"]), places=9)

    def test_span_resampling_uses_eight_spans_and_keeps_the_mean(self):
        by_window, by_span = (analysis.compare(self.scores, "mixed 1600", "uniform q5_k", analysis.PPL, spans=s) for s in (False, True))
        self.assertEqual({r["n"] for r in by_span}, {8})
        for a, b in zip(by_window, by_span):
            self.assertAlmostEqual(a["difference"], b["difference"], places=9)

    def test_a_shared_map_counts_once_per_draw(self):
        self.assertEqual(len(self.scores.matrix(analysis.groups()["mixed 1500"], "original", "c4")), 7)


if __name__ == "__main__":
    unittest.main()
