"""Tests of the summary of several runs (Phase 8): each run's best, metrics, iterations and cost,
then the mean and the best of the best scores."""

import json
import unittest
from pathlib import Path

from fakes import FakeLLM
from test_loop import BETTER, EVEN_BETTER
from toy_runs import ToyRunTest

from my_evox.report import ReportError
from my_evox.summary import summarized, summary_text


class SummaryTest(ToyRunTest):
    def two_runs(self) -> tuple[Path, Path]:
        """Make two toy runs, of 1 and 2 iterations, and return their folders."""
        first = self.output
        self.run_toy(FakeLLM([BETTER]), 1)
        self.output = first.with_name("second")
        self.run_toy(FakeLLM([BETTER, EVEN_BETTER]), 2)
        return first, self.output

    def test_each_runs_best_and_the_mean_and_best_of_them(self) -> None:
        """The toy's best scores are 0.5 and 0.7."""
        first, second = self.two_runs()
        runs = [summarized(first), summarized(second)]
        self.assertEqual([run.iterations for run in runs], [1, 2])
        self.assertEqual([run.best.score for run in runs], [0.5, 0.7])
        text = summary_text(runs)
        self.assertIn("# toy: 2 runs", text)
        self.assertIn("| run | 1 | 0.500000 |", text)
        self.assertIn("| second | 2 | 0.700000 |", text)
        self.assertIn("Best scores: mean 0.600000, best 0.700000.", text)

    def test_the_cost_is_summed_by_role(self) -> None:
        first, _ = self.two_runs()
        calls = first / "llm_calls.jsonl"
        lines = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
        for line in lines:
            line["cost"] = 0.25 if line["role"] == "solution" else 1.0
        calls.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        run = summarized(first)
        solution_calls = sum(1 for line in lines if line["role"] == "solution")
        self.assertEqual(run.costs["solution"], 0.25 * solution_calls)
        self.assertEqual(run.cost, sum(line["cost"] for line in lines))

    def test_runs_of_different_problems_are_refused(self) -> None:
        with self.assertRaisesRegex(ReportError, "one problem"):
            summary_text([])


if __name__ == "__main__":
    unittest.main()
