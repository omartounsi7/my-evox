"""Tests of the run's logging (my-evolve's ME-D52, ME-D78): the console, log.txt, the summary, and
no API key in any output."""

import os
import unittest
from dataclasses import replace
from unittest import mock

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply, toy_problem
from test_loop import BETTER, EVEN_BETTER, RAISES
from toy_runs import ToyRunTest

from my_evox.llm import Ensemble
from my_evox.loop import RunError

# The variable holding the API key of the key test, and the key, which must never be shown
KEY_VARIABLE = "MY_EVOX_TEST_KEY"
SECRET_KEY = "sk-test-0123456789-never-shown"


class LoggingTest(ToyRunTest):
    def log_text(self) -> str:
        """Return what the run wrote to log.txt."""
        return (self.output / "log.txt").read_text(encoding="utf-8")

    def test_log_txt_gets_the_details_the_console_leaves_out(self) -> None:
        """A child that raises: the console shows the error's last line, log.txt all of it, the
        selection, the call and the evaluation's time."""
        self.run_toy(FakeLLM([RAISES]), iterations=1)
        printed = self.console.getvalue()
        self.assertIn("iteration 1/1: failed: ValueError: no answer", printed)
        for detail in ("the child's whole error", "Traceback", "parent ", "evaluated in"):
            with self.subTest(detail=detail):
                self.assertNotIn(detail, printed)
                self.assertIn(detail, self.log_text())
        self.assertIn("INFO my_evox.loop: iteration 1/1: failed", self.log_text())
        self.assertIn("DEBUG my_evox.loop: solution call to fake-model", self.log_text())

    def test_verbose_shows_the_details_on_the_console(self) -> None:
        self.run_toy(FakeLLM([RAISES]), iterations=1, verbose=True)
        printed = self.console.getvalue()
        self.assertIn("iteration 1: parent ", printed)
        self.assertIn("the child's whole error", printed)

    def test_the_summary(self) -> None:
        """A record, a failure and its duplicate, a new strategy and its record (as in
        test_loop); a test request and four calls of the solution model."""
        solution_model = FakeLLM([BETTER, RAISES, RAISES, EVEN_BETTER])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(solution_model, iterations=4, strategy_model=strategy_model)
        printed = self.console.getvalue()
        summary = printed[printed.index("Run finished") :]
        expected = [
            "Run finished: 4 of 4 iterations done (completed).",
            "Best score: 0.700000, found at iteration 4.",
            "Solutions: 5 (3 ok, 1 rejected, 1 failed).",
            "Strategies: 2 deployed (1 stagnated, 1 still active); 0 attempts rejected.",
            "solution model: 5 calls",
            "strategy model: 2 calls",
            "fake-model: 7 calls",
        ]
        for line in expected:
            self.assertIn(line, summary)
            self.assertIn(f"INFO my_evox.loop: {line}", self.log_text())

    def test_a_failed_run_ends_with_its_summary_and_shows_no_api_key(self) -> None:
        """A real client whose server cannot be reached: the test request fails, the run stops,
        and neither the console nor any file of the run folder holds the key."""
        toy = toy_problem()
        model = replace(toy.llm.solution[0], api_key_env=KEY_VARIABLE)
        with mock.patch.dict(os.environ, {KEY_VARIABLE: SECRET_KEY}):
            solution_models = Ensemble.from_settings((model,), toy.llm.max_failures_in_a_row)
            with self.assertRaises(RunError):
                self.run_toy(solution_models, iterations=3, verbose=True)
        printed = self.console.getvalue()
        self.assertIn("Run finished: 0 of 3 iterations done (failed: the solution model's", printed)
        self.assertNotIn(SECRET_KEY, printed)
        for path in self.output.rglob("*"):
            if path.is_file():
                with self.subTest(file=path.name):
                    self.assertNotIn(SECRET_KEY, path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
