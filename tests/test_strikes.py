"""Tests of strikes (D36): a deployed strategy that fails while it runs, the random strategy
standing in for it, its worker restarted, and its retirement after three strikes.

Each run first fails twice: the random strategy stagnates after iteration 2 (W = 2), and the
strategy written in its place, which passes its trial, chooses from iteration 3 on.
"""

import unittest
from dataclasses import replace

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply, toy_problem
from test_loop import RAISES, toy_reply
from toy_runs import ToyRunTest

from my_evox.llm import LLMError
from my_evox.store import Store
from my_evox.writing import TRIAL_SELECTS

# The two failures that make the random strategy stagnate, the second a different program
STAGNATING = [RAISES, toy_reply("raise ValueError('none either')")]


def records(count: int) -> list[str]:
    """Return replies whose programs each set a record: 0.2, 0.3, ..."""
    return [toy_reply(f"return {number}") for number in range(2, 2 + count)]


def failing_strategy(select_failure: str = "pass", observe_failure: str = "pass") -> str:
    """Return a strategy that passes its trial, then fails as told: select_failure runs in each
    select after its first, observe_failure in each observe of a child of iteration 3 or later.
    It asks for refinements, so that its selections are told from the random strategy's."""
    return (
        "import os, time\n"
        "class EvolvedSearchStrategy:\n"
        "    def __init__(self, rng):\n        self.calls = 0\n"
        "    def observe(self, child):\n"
        f"        if child.iteration >= 3:\n            {observe_failure}\n"
        "    def select(self, view):\n"
        "        self.calls += 1\n"
        f"        if self.calls > {TRIAL_SELECTS}:\n            {select_failure}\n"
        "        return Selection(view.working()[0].id, 'refine', ())\n"
    )


class StrikeTest(ToyRunTest):
    def run_with(self, strategy: str, iterations: int, *more_strategies: str) -> Store:
        """Run the toy problem: two failures, then records, the strategy written after them."""
        solution_model = FakeLLM(STAGNATING + records(iterations - 2))
        replies = [strategy_reply(code) for code in (strategy, *more_strategies)]
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, select_timeout=0.5))
        return self.run_toy(solution_model, iterations, FakeLLM(replies), problem)

    def changes(self, store: Store) -> list[str | None]:
        """Return the change size of each child from iteration 3 on."""
        return [solution.change for solution in store.all()[3:]]

    def test_a_select_that_raises_is_a_strike_and_the_random_strategy_chooses(self) -> None:
        store = self.run_with(failing_strategy("raise RuntimeError('too tired')"), 3)
        printed = self.console.getvalue()
        self.assertIn("select raised RuntimeError: too tired; strike 1 of 3; the random", printed)
        self.assertEqual(self.changes(store), ["free"])

    def test_a_select_over_its_time_limit_restarts_the_worker(self) -> None:
        """The restarted worker replays the history; its strategy starts counting afresh, and
        chooses the next iteration."""
        store = self.run_with(failing_strategy("time.sleep(30)"), 4)
        self.assertIn(
            "select ran over its time limit of 0.5 s; strike 1 of 3", self.console.getvalue()
        )
        self.assertEqual(self.changes(store), ["free", "refine"])

    def test_a_worker_that_crashes_is_restarted(self) -> None:
        store = self.run_with(failing_strategy("os._exit(3)"), 4)
        self.assertIn("(exit code 3)", self.console.getvalue())
        self.assertEqual(self.changes(store), ["free", "refine"])

    def test_an_invalid_selection_is_a_strike(self) -> None:
        invalid = "return Selection(view.working()[0].id, 'bold', ())"
        self.run_with(failing_strategy(invalid), 3)
        self.assertIn("the change 'bold' is not one of", self.console.getvalue())

    def test_an_observe_that_raises_is_a_strike(self) -> None:
        self.run_with(failing_strategy(observe_failure="raise ValueError('cannot')"), 3)
        expected = "observe raised ValueError: cannot; strike 1 of 3; this child goes unobserved"
        self.assertIn(expected, self.console.getvalue())

    def test_the_third_strike_retires_the_strategy(self) -> None:
        """Strikes at iterations 3, 4 and 5, all records; strategy 2 chooses iteration 6."""
        failing = failing_strategy("raise RuntimeError('no')")
        store = self.run_with(failing, 6, GREEDY_STRATEGY)
        self.assertIn("strategy 1 struck out after 3 strikes", self.console.getvalue())
        retired = [line for line in self.status_lines() if line["status"] == "retired"]
        self.assertEqual(
            [(line["number"], line["reason"]) for line in retired],
            [
                (0, "stagnated"),
                (1, "struck out"),
            ],
        )
        self.assertEqual(retired[1]["strikes"], 3)
        self.assertEqual(self.changes(store), ["free", "free", "free", "refine"])

    def test_without_a_replacement_the_random_built_in_stands_in(self) -> None:
        """Strategy 2 defines no class: the random built-in takes over, as a new strategy 0."""
        failing = failing_strategy("raise RuntimeError('no')")
        self.run_with(failing, 6, *["class Nothing:\n    pass\n"] * 3)
        self.assertIn("the random built-in stands in for strategy 1", self.console.getvalue())
        lines = self.status_lines()
        self.assertEqual((lines[-1]["number"], lines[-1]["status"]), (0, "active"))
        self.assertNotEqual(lines[-1]["id"], lines[0]["id"])

    def test_striking_out_near_the_end_brings_the_random_built_in_without_a_new_strategy(
        self,
    ) -> None:
        """With a warm-up of 3: strategy 1 is written after iteration 2 of 7, strikes out after
        iteration 5, with 2 iterations left, too few for a new strategy (D25)."""
        toy = toy_problem()
        settings = replace(toy.strategies, warm_up=3)
        problem = replace(toy, strategies=settings)
        failing = failing_strategy("raise RuntimeError('no')")
        strategy_model = FakeLLM([strategy_reply(failing)])
        self.run_toy(FakeLLM(STAGNATING + records(5)), 7, strategy_model, problem)
        self.assertIn("too few iterations remain for a new strategy", self.console.getvalue())
        self.assertEqual(len(strategy_model.prompts), 1)
        last = self.status_lines()[-1]
        self.assertEqual((last["number"], last["status"]), (0, "active"))

    def test_failed_calls_and_failed_children_are_never_strikes(self) -> None:
        """Only the strategy's own errors count (D36)."""
        solution_model = FakeLLM([*STAGNATING, LLMError("fake-model: down"), RAISES, *records(2)])
        strategy_model = FakeLLM([strategy_reply(failing_strategy())])
        self.run_toy(solution_model, 6, strategy_model)
        self.assertNotIn("strike", self.console.getvalue())


if __name__ == "__main__":
    unittest.main()
