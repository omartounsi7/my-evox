"""Tests of the target score and patience (my-evolve's ME-D37), after a continuation too."""

import json
import unittest

from fakes import FakeLLM
from test_errors import patient_problem
from test_loop import toy_reply
from toy_runs import ToyRunTest

from my_evox.llm import LLMError


def returning(*numbers: int) -> list[str | Exception]:
    """Return replies whose programs return these numbers: scores of a tenth of each."""
    return [toy_reply(f"return {number}") for number in numbers]


class StopsTest(ToyRunTest):
    def session_end(self) -> str:
        """Return how run.json says the last session ended."""
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        return str(info["sessions"][-1]["end"])

    def test_the_target_score_stops_the_run(self) -> None:
        model = FakeLLM(returning(2, 9, 10, 3))
        self.run_toy(model, iterations=4, problem=patient_problem(), target_score=0.9)
        self.assertEqual(len(model.prompts), 2)
        printed = self.console.getvalue()
        self.assertIn("Stopping: target score reached", printed)
        self.assertIn("Run finished: 2 of 4 iterations done (target score reached).", printed)
        self.assertEqual(self.session_end(), "target score reached")

    def test_patience_counts_iterations_without_a_better_best(self) -> None:
        """Skipped iterations count too."""
        replies = [*returning(5, 3), LLMError("fake-model: down"), *returning(9)]
        model = FakeLLM(replies)
        self.run_toy(model, iterations=4, problem=patient_problem(), patience=2)
        self.assertEqual(len(model.prompts), 3)
        self.assertIn("3 of 4 iterations done (patience ran out)", self.console.getvalue())

    def test_patience_counts_on_after_a_continuation(self) -> None:
        """The best's completed count survives; a run already out of patience asks for
        nothing more."""
        problem = patient_problem()
        self.run_toy(FakeLLM(returning(5, 3)), iterations=2, problem=problem, patience=3)
        model = FakeLLM(returning(4, 2, 1))
        self.run_toy(model, iterations=10, problem=problem, patience=3)
        self.assertEqual(len(model.prompts), 2)
        self.assertIn("4 of 10 iterations done (patience ran out)", self.console.getvalue())
        idle = FakeLLM([])
        self.run_toy(idle, iterations=10, problem=problem, patience=2)
        self.assertEqual(idle.prompts, [])
        self.assertEqual(self.session_end(), "patience ran out")

    def test_both_are_off_unless_given(self) -> None:
        model = FakeLLM(returning(2, 2, 2))
        self.run_toy(model, iterations=3, problem=patient_problem())
        self.assertIn("3 of 3 iterations done (completed)", self.console.getvalue())


if __name__ == "__main__":
    unittest.main()
