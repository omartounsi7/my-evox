"""Tests of errors inside an iteration (my-evolve's ME-D38): an exception that is not the
program's fault gives the child the status error, or records the iteration as an error; enough
in a row stop the run; a skipped iteration is no error."""

import json
import unittest
from dataclasses import replace
from unittest import mock

from fakes import FakeLLM, toy_problem
from test_loop import BETTER, EVEN_BETTER, toy_reply
from test_workers import history_rows
from toy_runs import ToyRunTest

from my_evox.evaluator import Evaluator, LocalRunner
from my_evox.llm import LLMError
from my_evox.loop import RunError
from my_evox.problem import Problem
from my_evox.records import Result, Status


class RaisingEvaluator(Evaluator):
    """The toy's evaluator, raising instead of evaluating the children whose numbers are in
    raising (1 for the first child; the initial program is evaluated as usual), as a broken
    container would."""

    def __init__(self, raising: set[int]) -> None:
        super().__init__(LocalRunner(toy_problem()))
        # The children evaluated so far, the initial program left out
        self.children: int = -1
        self.raising: set[int] = raising

    def evaluate(self, code: str) -> Result:
        """Evaluate the code, or raise for a child in raising."""
        self.children += 1
        if self.children in self.raising:
            raise RuntimeError("the container is gone")
        return super().evaluate(code)


def patient_problem() -> Problem:
    """Return the toy problem with W = 50, so that no strategy stagnates in these runs."""
    toy = toy_problem()
    return replace(toy, strategies=replace(toy.strategies, window=50))


def numbered_replies(count: int) -> list[str | Exception]:
    """Return count replies, each a different working program."""
    return [toy_reply(f"return {number}") for number in range(2, 2 + count)]


class ErrorsTest(ToyRunTest):
    def statuses(self) -> list[str]:
        """Return each completed iteration's status, from history.csv."""
        return [row["status"] for row in history_rows(self.output)]

    def test_an_exception_in_the_evaluation_gives_the_child_error(self) -> None:
        """The run goes on; the child is not tried again (D35)."""
        evaluator = RaisingEvaluator({1})
        problem = patient_problem()
        model = FakeLLM([BETTER, EVEN_BETTER])
        store = self.run_toy(model, iterations=2, problem=problem, evaluator=evaluator)
        child = store.all()[1]
        self.assertEqual(child.result.status, Status.ERROR)
        expected = "the evaluation failed: RuntimeError('the container is gone')"
        self.assertEqual(child.result.error, expected)
        self.assertEqual(self.statuses(), ["error", "ok"])
        self.assertIn("iteration 1/2: error: the evaluation failed", self.console.getvalue())
        self.assertIn("2 of 2 iterations done (completed)", self.console.getvalue())

    def test_three_errors_in_a_row_stop_the_run(self) -> None:
        model = FakeLLM(numbered_replies(10))
        evaluator = RaisingEvaluator(set(range(1, 11)))
        self.run_toy(model, iterations=10, problem=patient_problem(), evaluator=evaluator)
        self.assertEqual(self.statuses(), ["error"] * 3)
        self.assertEqual(len(model.prompts), 3)
        printed = self.console.getvalue()
        self.assertIn("Run finished: 3 of 10 iterations done (too many errors in a row).", printed)
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(info["sessions"][0]["end"], "too many errors in a row")

    def test_errors_not_in_a_row_do_not_stop_it(self) -> None:
        model = FakeLLM(numbered_replies(5))
        evaluator = RaisingEvaluator({1, 2, 4, 5})
        self.run_toy(model, iterations=5, problem=patient_problem(), evaluator=evaluator)
        self.assertEqual(self.statuses(), ["error", "error", "ok", "error", "error"])
        self.assertIn("5 of 5 iterations done (completed)", self.console.getvalue())

    def test_a_skipped_iteration_counts_as_done_and_is_no_error(self) -> None:
        """A failed call between errors neither counts as one nor starts the count again:
        the third error, at iteration 4, stops the run."""
        replies: list[str | Exception] = [BETTER, EVEN_BETTER, LLMError("fake-model: down")]
        model = FakeLLM(replies + numbered_replies(5))
        evaluator = RaisingEvaluator({1, 2, 3})
        self.run_toy(model, iterations=10, problem=patient_problem(), evaluator=evaluator)
        self.assertEqual(self.statuses(), ["error", "error", "skipped", "error"])
        self.assertIn("4 of 10 iterations done (too many errors in a row)", self.console.getvalue())

    def test_a_call_raising_something_else_is_an_error_without_a_child(self) -> None:
        """Not a model's failure (an LLMError), but a bug in its client."""
        model = FakeLLM([RuntimeError("a bug in the client"), BETTER])
        store = self.run_toy(model, iterations=2, problem=patient_problem())
        self.assertEqual(self.statuses(), ["error", "ok"])
        self.assertEqual(len(store.all()), 2)
        calls = (self.output / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
        errors = [json.loads(line)["error"] for line in calls]
        self.assertIn("RuntimeError('a bug in the client')", errors)
        expected = "iteration 1/2: error: RuntimeError('a bug in the client')"
        self.assertIn(expected, self.console.getvalue())

    def test_an_exception_in_the_checks_gives_the_child_error(self) -> None:
        with mock.patch("my_evox.loop.check_child", side_effect=RuntimeError("checks broke")):
            store = self.run_toy(FakeLLM([BETTER]), iterations=1, problem=patient_problem())
        child = store.all()[1]
        self.assertEqual(child.result.status, Status.ERROR)
        self.assertEqual(child.result.error, "the checks failed: RuntimeError('checks broke')")
        self.assertIn("return 5", child.code)


class MissingEvaluator(Evaluator):
    """The toy's evaluator, whose first misses evaluations give the status invalid, as a timed
    program missing a case's time limit would."""

    def __init__(self, misses: int) -> None:
        super().__init__(LocalRunner(toy_problem()))
        self.misses: int = misses
        self.evaluations: int = 0

    def evaluate(self, code: str) -> Result:
        """Evaluate the code, unless the evaluation is one of the first misses."""
        self.evaluations += 1
        if self.evaluations <= self.misses:
            return Result.failure(Status.INVALID, "the judge's result is TIME_LIMIT_EXCEEDED")
        return super().evaluate(code)


class InitialProgramTest(ToyRunTest):
    def test_an_initial_program_that_misses_once_is_evaluated_again(self) -> None:
        evaluator = MissingEvaluator(misses=1)
        store = self.run_toy(FakeLLM([BETTER]), 1, evaluator=evaluator)
        self.assertEqual(store.all()[0].result.status, Status.OK)
        self.assertIn("the initial program gets no score", self.console.getvalue())

    def test_a_run_stops_after_three_evaluations_without_a_score(self) -> None:
        evaluator = MissingEvaluator(misses=3)
        with self.assertRaisesRegex(RunError, "the initial program gets no score: the judge's"):
            self.run_toy(FakeLLM([BETTER]), 1, evaluator=evaluator)
        self.assertEqual(evaluator.evaluations, 3)


if __name__ == "__main__":
    unittest.main()
