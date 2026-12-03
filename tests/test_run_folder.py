"""Tests of the run folder (D41): lines that reach the disk, history.csv, the best solutions
with their headers, run.json, strategies.jsonl and the strategies' readable copies; and the
files a whole run leaves (my-evolve's storage tests, adapted)."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fakes import GREEDY_STRATEGY, TOY, FakeLLM, solution_with_score, strategy_reply, toy_problem
from test_loop import BETTER, EVEN_BETTER, RAISES
from toy_runs import ToyRunTest

from my_evox.languages import PYTHON, fingerprint
from my_evox.records import StrategyRecord, new_id
from my_evox.run_folder import HistoryRow, RunFolder, load_strategies

# The files and folders D41 lists, which every run leaves
RUN_FILES = (
    "programs.jsonl",
    "strategies.jsonl",
    "strategies/strategy_0000.py",
    "llm_calls.jsonl",
    "history.csv",
    "run.json",
    "problem.yaml",
    "operator_texts.json",
    "best_program.py",
    "best/iteration_0000.py",
    "log.txt",
)


def strategy(
    number: int, code: str | None = "class EvolvedSearchStrategy: ...\n"
) -> StrategyRecord:
    """Return strategy number, just deployed, with this code."""
    return StrategyRecord(new_id(), number, "active", code, "A direction.", "An analysis.")


class RunFolderTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "run"
        self.folder = RunFolder(self.path, ".py", "#")

    def test_lines_are_appended_and_reach_the_disk(self) -> None:
        """Each append is flushed and synced before it returns."""
        with mock.patch("os.fsync", wraps=os.fsync) as fsync:
            self.folder.save_solution(solution_with_score(0.5, iteration=3))
            self.folder.save_strategy(strategy(0))
        # The strategy's line, and its readable copy
        self.assertEqual(fsync.call_count, 3)
        lines = (self.path / "programs.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[0])["iteration"], 3)

    def test_history_rows_with_their_header(self) -> None:
        self.folder.save_history(HistoryRow(1, 1, "a", "ok", 0.5, 0.5, "a", "m", 0, "free"))
        skipped = HistoryRow(2, 2, "", "skipped", None, 0.5, "a", "m", 1, "refine")
        self.folder.save_history(skipped)
        self.assertEqual(
            (self.path / "history.csv").read_text(encoding="utf-8"),
            "iteration,completed,solution_id,status,score,best_score,best_id,model,strategy,"
            "change\n"
            "1,1,a,ok,0.5,0.5,a,m,0,free\n"
            "2,2,,skipped,,0.5,a,m,1,refine\n",
        )

    def test_the_best_solutions_header_is_comments_only(self) -> None:
        """best_program.py, its description of several lines included, is the same program;
        so is its snapshot."""
        best = replace(
            solution_with_score(0.5, iteration=3),
            description="Rings of circles.\nThen a local search.",
        )
        self.folder.save_best(best)
        text = (self.path / "best_program.py").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# Best solution of the run\n# Score: 0.5\n"))
        self.assertIn("# Description:\n#   Rings of circles.\n#   Then a local search.\n", text)
        self.assertEqual(fingerprint(text, PYTHON), fingerprint(best.code, PYTHON))
        self.folder.save_snapshot(best, 20)
        snapshot = (self.path / "best" / "iteration_0020.py").read_text(encoding="utf-8")
        self.assertTrue(snapshot.startswith("# Best solution after 20 iterations\n"))

    def test_a_crash_while_writing_run_json_leaves_the_previous_one_whole(self) -> None:
        info = {"run_id": "abc", "seed": 7, "sessions": [{"started_at": "now"}]}
        self.folder.save_run_info(info)
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.folder.save_run_info({"run_id": "abc", "seed": 7, "sessions": [{}, {}]})
        saved = json.loads((self.path / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, info)

    def test_the_last_line_of_each_strategy_wins(self) -> None:
        """In the order of the strategies' first lines."""
        first, second = strategy(0), strategy(1)
        retired = replace(first, status="retired", reason="stagnated", score=0.25)
        for record in [first, second, retired]:
            self.folder.save_strategy(record)
        self.assertEqual(load_strategies(self.path), [retired, second])

    def test_a_readable_copy_is_written_once_by_number_and_attempt(self) -> None:
        self.folder.save_strategy(strategy(3, "first = 1\n"))
        self.folder.save_strategy(strategy(3, "another = 2\n"))
        self.folder.save_strategy(replace(strategy(3, "repaired = 3\n"), attempt=2))
        copies = self.path / "strategies"
        self.assertEqual((copies / "strategy_0003.py").read_text(encoding="utf-8"), "first = 1\n")
        repaired = (copies / "strategy_0003_attempt2.py").read_text(encoding="utf-8")
        self.assertEqual(repaired, "repaired = 3\n")

    def test_a_strategy_without_code_has_no_copy(self) -> None:
        self.folder.save_strategy(strategy(4, code=None))
        self.assertFalse((self.path / "strategies").exists())


class WholeRunFolderTest(ToyRunTest):
    def run_four_iterations(self) -> None:
        """A record, a failure and its duplicate, a new strategy and its record."""
        solution_model = FakeLLM([BETTER, RAISES, RAISES, EVEN_BETTER])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(solution_model, iterations=4, strategy_model=strategy_model)

    def test_every_file_of_d41_after_a_run(self) -> None:
        self.run_four_iterations()
        for name in RUN_FILES:
            with self.subTest(file=name):
                self.assertTrue((self.output / name).is_file())
        copied = (self.output / "problem.yaml").read_text(encoding="utf-8")
        self.assertIn("name: toy", copied)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])

    def test_the_overlays_are_copied_beside_the_problem_file(self) -> None:
        folder = RunFolder(self.output, ".py", "#")
        overlay = self.output.parent / "ablation.yaml"
        overlay.write_text("strategies:\n  directions: none\n", encoding="utf-8")
        folder.save_problem(TOY / "problem.yaml", [overlay])
        copied = (self.output / "overlay_1.yaml").read_text(encoding="utf-8")
        self.assertEqual(copied, "strategies:\n  directions: none\n")
        self.assertIn("name: toy", (self.output / "problem.yaml").read_text(encoding="utf-8"))

    def test_history_holds_each_iteration_its_strategy_and_change_size(self) -> None:
        self.run_four_iterations()
        lines = (self.output / "history.csv").read_text(encoding="utf-8").splitlines()
        rows = [line.split(",") for line in lines[1:]]
        self.assertEqual([row[3] for row in rows], ["ok", "failed", "rejected", "ok"])
        self.assertEqual([(row[8], row[9]) for row in rows[-2:]], [("0", "free"), ("1", "refine")])
        self.assertEqual([row[5] for row in rows], ["0.5", "0.5", "0.5", "0.7"])

    def test_run_json_records_the_session_and_how_it_ended(self) -> None:
        self.run_four_iterations()
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        (session,) = info["sessions"]
        self.assertEqual((session["end"], session["iterations"]), ("completed", 4))
        self.assertIsNotNone(session["ended_at"])
        self.assertEqual(session["llm"]["solution"][0]["name"], "fake-model")

    def test_a_snapshot_every_snapshot_every_iterations(self) -> None:
        problem = replace(toy_problem(), snapshot_every=2)
        self.run_toy(FakeLLM([BETTER, RAISES, EVEN_BETTER]), iterations=3, problem=problem)
        snapshots = sorted(path.name for path in (self.output / "best").iterdir())
        self.assertEqual(snapshots, ["iteration_0000.py", "iteration_0002.py"])
        second = (self.output / "best" / "iteration_0002.py").read_text(encoding="utf-8")
        self.assertIn("# Score: 0.5\n", second)


if __name__ == "__main__":
    unittest.main()
