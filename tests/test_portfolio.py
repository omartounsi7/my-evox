"""Tests of several active strategies (D19, D20, D21): the round-robin with warm-up, the slots
filled one at a time, and each strategy's children and score kept apart."""

import threading
import time
import unittest
from collections.abc import Callable
from dataclasses import replace
from unittest import mock

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply, toy_problem
from test_continue import BROKEN
from test_loop import toy_reply
from test_stops import returning
from test_workers import SlowLLM, history_rows
from toy_runs import ToyRunTest

from my_evox import strategy_prompt
from my_evox.llm import LLMError
from my_evox.operators import GENERIC_TEXTS
from my_evox.problem import Problem, StrategySettings
from my_evox.records import StrategyRecord, new_id
from my_evox.run_folder import load_strategies
from my_evox.scheduler import ActiveStrategy, RoundRobin
from my_evox.strategy_handle import LocalWorkers, StrategyHandle, StrategyLimits
from my_evox.writing import Background


def active(number: int, iterations: int) -> ActiveStrategy:
    """Return an active strategy, its worker never started, that has chosen iterations."""
    handle = StrategyHandle(LocalWorkers(), "code", "seed", StrategyLimits(5.0, 1.0, 60.0))
    record = StrategyRecord(new_id(), number, "active", "code", None, None)
    return ActiveStrategy(handle, record, iterations=iterations)


def served(scheduler: RoundRobin, actives: list[ActiveStrategy], turns: int) -> list[int]:
    """Return the numbers of the strategies served for turns iterations, each counted as the
    loop counts them."""
    numbers = []
    for _ in range(turns):
        chosen = scheduler.choose(actives)
        chosen.iterations += 1
        numbers.append(chosen.record.number)
    return numbers


class RoundRobinTest(unittest.TestCase):
    def test_turns_in_slot_order(self) -> None:
        actives = [active(0, 10), active(1, 10), active(2, 10)]
        self.assertEqual(served(RoundRobin(2), actives, 7), [0, 1, 2, 0, 1, 2, 0])

    def test_warm_up_first_taking_turns(self) -> None:
        """Strategies 1 and 2, new, get their 2 iterations each before strategy 0 is served."""
        actives = [active(0, 10), active(1, 0), active(2, 0)]
        self.assertEqual(served(RoundRobin(2), actives, 7), [1, 2, 1, 2, 0, 1, 2])

    def test_a_strategy_deployed_in_a_slot_gets_its_warm_up(self) -> None:
        scheduler = RoundRobin(2)
        actives = [active(0, 10), active(1, 10)]
        self.assertEqual(served(scheduler, actives, 2), [0, 1])
        actives[0] = active(3, 0)
        self.assertEqual(served(scheduler, actives, 4), [3, 3, 1, 3])


def two_slots() -> Problem:
    """Return the toy problem with K = 2 (W = 2, a warm-up of 1)."""
    toy = toy_problem()
    return replace(toy, strategies=replace(toy.strategies, active_strategies=2))


class InlineBackground(Background):
    """Writes the strategy at once, on the main thread, so that a test knows when it joins:
    at the next step."""

    def start(self) -> None:
        self.work()


class PortfolioRunTest(ToyRunTest):
    """Strategies written for empty slots join at the next step, as InlineBackground writes
    them."""

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(mock.patch("my_evox.loop.Background", InlineBackground))

    def strategies_by_iteration(self) -> list[str]:
        """Return the strategy that chose each completed iteration, from history.csv."""
        return [row["strategy"] for row in history_rows(self.output)]

    def test_two_strategies_take_turns_their_children_and_scores_apart(self) -> None:
        """The initial strategy's warm-up, then slot 2 filled: strategy 1's warm-up, then turns.
        Every child sets a record, so that no strategy stagnates."""
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(FakeLLM(returning(2, 3, 4, 5, 6, 7)), 6, strategy_model, two_slots())
        self.assertEqual(self.strategies_by_iteration(), ["0", "1", "0", "1", "0", "1"])
        self.assertIn("slot 2 is empty: writing a new strategy", self.console.getvalue())
        initial, greedy = load_strategies(self.output)
        self.assertEqual((initial.status, greedy.status), ("active", "active"))
        self.assertEqual((len(initial.children), len(greedy.children)), (3, 3))
        self.assertNotEqual(initial.score, greedy.score)
        prompt = strategy_model.prompts[0]
        self.assertIn("Up to 2 strategies are active at once and share one pool", prompt.system)
        self.assertIn("ended: still active", prompt.user)
        self.assertNotIn("# Other past strategies", prompt.user)

    def test_a_slot_whose_strategies_all_failed_is_filled_w_iterations_later(self) -> None:
        """Three broken replies after iteration 1, strategy 1's attempts; W = 2 iterations later,
        strategy 2."""
        strategy_model = FakeLLM([BROKEN] * 3 + [strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(FakeLLM(returning(2, 3, 4, 5, 6)), 5, strategy_model, two_slots())
        self.assertEqual(self.strategies_by_iteration(), ["0", "0", "0", "2", "0"])
        self.assertEqual(len(strategy_model.prompts), 4)

    def starving_replies(self, count: int) -> list[str | Exception]:
        """Return the solution model's replies of a run where strategy 1's every call fails:
        records for the initial strategy at iterations 1, 3 and 5, then records."""
        down = LLMError("fake-model: down")
        return [*returning(2), down, *returning(3), down, *returning(4), *returning(5, 6)][:count]

    def test_a_strategy_without_a_record_in_the_runs_last_k_w_iterations_starves(self) -> None:
        """K * W = 4: strategy 1, deployed after iteration 1, has no child at all, so it never
        stagnates; after iteration 5 it starves, and strategy 2 takes its slot."""
        greedy = strategy_reply(GREEDY_STRATEGY)
        strategy_model = FakeLLM([greedy, strategy_reply(GREEDY_STRATEGY, "Go further.")])
        self.run_toy(FakeLLM(self.starving_replies(6)), 6, strategy_model, two_slots())
        self.assertEqual(self.strategies_by_iteration(), ["0", "1", "0", "1", "0", "2"])
        expected = "strategy 1 starved: no record of its own in the run's last 4 iterations"
        self.assertIn(expected, self.console.getvalue())
        starved = load_strategies(self.output)[1]
        self.assertEqual((starved.status, starved.reason), ("retired", "starved"))
        self.assertIn("ended: starved", strategy_model.prompts[1].user)

    def test_without_a_replacement_the_slot_stays_empty_for_w_iterations(self) -> None:
        """D34 with K > 1: strategy 1 is retired, and the initial strategy runs alone."""
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY), *[BROKEN] * 3])
        self.run_toy(FakeLLM(self.starving_replies(7)), 7, strategy_model, two_slots())
        self.assertEqual(self.strategies_by_iteration(), ["0", "1", "0", "1", "0", "0", "0"])
        expected = "strategy 1 is retired; its slot stays empty for 2 iterations"
        self.assertIn(expected, self.console.getvalue())

    def test_the_strategy_prompt_states_starvation_only_with_several_strategies(self) -> None:
        def system(active_strategies: int) -> str:
            settings = StrategySettings(window=5, active_strategies=active_strategies)
            return strategy_prompt.system_message(settings, GENERIC_TEXTS)

        rule = "And it is replaced when it sets no record during the run's last 10\n  iterations"
        self.assertIn(rule, system(2))
        self.assertNotIn("sets no record during", system(1))

    def test_two_strategies_ending_together_are_replaced_one_after_the_other(self) -> None:
        """After iteration 5, the initial strategy stagnates and strategy 1, which never had a
        child, starves: strategy 2 replaces the last one at once, and strategy 3 is written
        only after strategy 2's warm-up, iteration 6, so that the two are judged apart."""
        down = LLMError("fake-model: down")
        same = [*returning(2), down, *returning(2), down, *returning(2)]
        solution_model = FakeLLM([*same, *returning(3, 4, 5)])
        replies = [strategy_reply(GREEDY_STRATEGY, f"Direction {n}.") for n in (1, 2, 3)]
        self.run_toy(solution_model, 8, FakeLLM(replies), two_slots())
        expected = ["0", "1", "0", "1", "0", "2", "3", "2"]
        self.assertEqual(self.strategies_by_iteration(), expected)
        printed = self.console.getvalue()
        self.assertLess(printed.index("iteration 6/8"), printed.index("strategy 3 deployed"))

    def test_a_continued_run_keeps_both_strategies(self) -> None:
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(FakeLLM(returning(2, 3, 4, 5)), 4, strategy_model, two_slots())
        idle = FakeLLM([])
        self.run_toy(FakeLLM(returning(6, 7)), 6, idle, two_slots())
        self.assertEqual(idle.prompts, [])
        self.assertEqual(self.strategies_by_iteration(), ["0", "1", "0", "1", "0", "1"])


def slots(count: int) -> Problem:
    """Return the toy problem with K = count (W = 2, a warm-up of 1)."""
    toy = toy_problem()
    return replace(toy, strategies=replace(toy.strategies, active_strategies=count))


class SequentialStartTest(ToyRunTest):
    """D21, strategies written at once as InlineBackground writes them."""

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(mock.patch("my_evox.loop.Background", InlineBackground))

    def test_slots_are_filled_one_at_a_time(self) -> None:
        """K = 3: the initial strategy's warm-up, strategy 1 and its warm-up, then strategy 2,
        which revises strategy 1: the initial strategy is no longer drawn."""
        replies = [strategy_reply(GREEDY_STRATEGY, f"Direction {n}.") for n in (1, 2)]
        strategy_model = FakeLLM(replies)
        self.run_toy(FakeLLM(returning(*range(2, 10))), 8, strategy_model, slots(3))
        strategies = [row["strategy"] for row in history_rows(self.output)]
        self.assertEqual(strategies, ["0", "1", "2", "0", "1", "2", "0", "1"])
        printed = self.console.getvalue()
        self.assertLess(printed.index("slot 2 is empty"), printed.index("strategy 1 deployed"))
        self.assertLess(printed.index("strategy 1 deployed"), printed.index("slot 3 is empty"))
        initial, first, second = load_strategies(self.output)
        self.assertEqual(second.parent_id, first.id)
        self.assertEqual(initial.status, "active")
        # Strategy 2 was asked to complement both active ones (Appendix B).
        block = strategy_model.prompts[1].user.split("# Active strategies\n")[1]
        self.assertTrue(block.startswith("## Strategy 0\nDirection: none\n"))
        self.assertIn("## Strategy 1\nDirection: Direction 1.\n", block)

    def test_the_initial_strategy_is_judged_like_the_others(self) -> None:
        """K = 2: its children after its warm-up fail, so it stagnates after iteration 5, and is
        retired at once, strategy 1 running on; strategy 2 takes its slot."""
        failing = [toy_reply(f"raise ValueError('{n}')") for n in ("a", "b")]
        solutions = [*returning(2, 3), failing[0], *returning(4), failing[1], *returning(5)]
        replies = [strategy_reply(GREEDY_STRATEGY, f"Direction {n}.") for n in (1, 2)]
        self.run_toy(FakeLLM(solutions), 6, FakeLLM(replies), slots(2))
        strategies = [row["strategy"] for row in history_rows(self.output)]
        self.assertEqual(strategies, ["0", "1", "0", "1", "0", "2"])
        expected = (
            "strategy 0 is retired; its replacement is written while the other strategies run"
        )
        self.assertIn(expected, self.console.getvalue())
        initial = load_strategies(self.output)[0]
        self.assertEqual((initial.status, initial.reason), ("retired", "stagnated"))


class Until(threading.Event):
    """An event seen as set only once ready() is true, whether it is set or not."""

    def __init__(self, ready: Callable[[], bool]) -> None:
        super().__init__()
        self.ready: Callable[[], bool] = ready

    def is_set(self) -> bool:
        return self.ready()


def late_background(ready: Callable[[], bool]) -> type[Background]:
    """Return a Background that writes the strategy at once, but is seen as done only once
    ready() is true: a strategy still being written while the run goes on, in a known order."""

    class LateBackground(Background):
        def start(self) -> None:
            self.work()
            self.done = Until(ready)

    return LateBackground


class LateWritingTest(ToyRunTest):
    def test_a_strategy_written_meanwhile_waits_for_the_replacements_warm_up(self) -> None:
        """Strategy 1 is still being written when the initial strategy, alone, stagnates
        after iteration 3: strategy 2 replaces it at once. Strategy 1, done once strategy 2 is
        written, joins only once strategy 2 has chosen its warm-up's iteration, 4 (Milestone
        6's bandit run): its first iteration is 5, not 4."""
        strategy_model = FakeLLM(
            [strategy_reply(GREEDY_STRATEGY, f"Direction {n}.") for n in (1, 2)]
        )
        background = late_background(lambda: len(strategy_model.prompts) == 2)
        self.enterContext(mock.patch("my_evox.loop.Background", background))
        self.run_toy(FakeLLM(returning(2, 2, 2, 3, 4, 5)), 6, strategy_model, two_slots())
        strategies = [row["strategy"] for row in history_rows(self.output)]
        self.assertEqual(strategies, ["0", "0", "0", "2", "1", "2"])
        first_iterations = {s.number: s.first_iteration for s in load_strategies(self.output)}
        self.assertEqual(first_iterations, {0: 1, 1: 5, 2: 4})


class BackgroundWritingTest(ToyRunTest):
    """D22, with strategies written on a thread of their own, as in a real run."""

    def test_iterations_go_on_while_a_strategy_is_written(self) -> None:
        """The strategy model takes a second, during which the initial strategy chooses the
        iterations; strategy 1 then joins with its warm-up, and the two take turns."""
        strategy_model = SlowLLM([strategy_reply(GREEDY_STRATEGY)], [1.0])
        solution_model = FakeLLM(returning(*range(2, 22)))
        self.run_toy(solution_model, 20, strategy_model, two_slots())
        strategies = [row["strategy"] for row in history_rows(self.output)]
        joined = strategies.index("1")
        self.assertGreaterEqual(joined, 3)
        self.assertEqual(set(strategies[:joined]), {"0"})
        after = strategies[joined:]
        self.assertEqual(after, ["1", "0"] * (len(after) // 2) + ["1"] * (len(after) % 2))

    def test_one_strategy_is_written_at_a_time(self) -> None:
        """K = 3, each strategy taking half a second to write: the third slot's is asked for
        only once strategy 1 has joined, never both at once (D21)."""
        replies = [strategy_reply(GREEDY_STRATEGY, f"Direction {n}.") for n in (1, 2)]
        strategy_model = SlowLLM(replies, [0.5, 0.5])
        self.run_toy(FakeLLM(returning(*range(2, 32))), 30, strategy_model, slots(3))
        self.assertEqual(strategy_model.most_at_once, 1)
        printed = self.console.getvalue()
        self.assertLess(printed.index("strategy 1 deployed"), printed.index("slot 3 is empty"))
        self.assertIn("strategy 2 deployed", printed)

    def test_the_run_does_not_wait_for_a_strategy_still_being_written(self) -> None:
        """Its iterations done, the run ends while the strategy model is still thinking."""
        strategy_model = SlowLLM([strategy_reply(GREEDY_STRATEGY)], [10.0])
        started = time.monotonic()
        self.run_toy(FakeLLM(returning(2, 3, 4)), 3, strategy_model, two_slots())
        self.assertLess(time.monotonic() - started, 8.0)
        self.assertEqual(set(row["strategy"] for row in history_rows(self.output)), {"0"})


if __name__ == "__main__":
    unittest.main()
