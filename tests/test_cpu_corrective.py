import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phasecert import cpu_corrective as study
from phasecert.cpu_corrective_report import update_paper
from phasecert.discrete_de import Problem


class CorrectiveStudyTests(unittest.TestCase):
    def test_penalty_preserves_sizes_and_does_not_repair_encoded_overages(self):
        base = Problem(
            units=("blk.0", "blk.1"), formats=("q4_k", "q5_k", "q6_k", "q8_0"),
            costs=((300, 220, 170, 0), (310, 200, 160, 0)),
            sizes=((100, 200, 300, 400), (100, 200, 300, 400)), fixed_bytes=100, cap_bytes=750)
        soft = study.PenaltyProblem(base, overhead=0, penalty=0.64)
        self.assertEqual(soft.bytes((3, 3)), base.bytes((3, 3)))
        self.assertEqual(soft.cap_bytes, 900)
        with patch.object(study.pilot, "CAP", 850):
            self.assertEqual(soft.objective((2, 3)), base.objective((2, 3)))
            self.assertGreater(soft.objective((3, 3)), base.objective((3, 3)))
            with patch("scipy.optimize.milp", side_effect=AssertionError("external allocation")):
                r = study.optimize(soft, 1, population=8, generations=10)
            self.assertEqual(r["repair_steps"], 0)
            self.assertEqual(r["fitness_evaluations"], 88)
            self.assertEqual(r["pre_repair_over_cap_candidates"], 0)

    def test_corrections_replace_only_the_bounded_paper_section(self):
        with TemporaryDirectory() as directory:
            paper = Path(directory) / "draft.md"
            paper.write_text("# Old\n\n### 4.3 Limitations\n\nExisting body.\n", encoding="utf-8")
            data = {"rows": [], "packed": None, "competitive": {}, "matched_tests": {}}
            update_paper(data, paper)
            saved = paper.read_bytes()
            update_paper(data, paper)
            self.assertEqual(saved, paper.read_bytes())
            self.assertEqual(saved.count(b"Corrective CPU comparison"), 1)
            self.assertIn(b"Existing body.", saved)
