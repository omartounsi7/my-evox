"""Tests of the view strategies read (D15): the facts computed for them, the worker's copy of
the population, and the refusal of a failed parent."""

import hashlib
import random
import unittest
from dataclasses import replace

from fakes import RUN_FACTS, STRATEGY_FACTS, solution_with_score, view_of

from my_evox.judge import Judge
from my_evox.records import Result, Solution, Status
from my_evox.store import Store
from my_evox.strategy_handle import LocalWorkers, StrategyHandle, StrategyLimits
from my_evox.strategy_loader import StrategyError, load_strategy


def child(score: float | None, parent: Solution, iteration: int) -> Solution:
    """Return a child of parent with this score; None makes it a failed one."""
    return replace(solution_with_score(score, iteration), parent_id=parent.id)


def made_up_population() -> list[Solution]:
    """Return the initial program (0.5), a better child (0.7), a failed child, and a child of
    the better one that falls back (0.6), shown the initial program as an inspiration."""
    initial = replace(solution_with_score(0.5, 0), change=None)
    better = child(0.7, initial, 1)
    failed = child(None, initial, 2)
    worse = replace(child(0.6, better, 3), inspiration_ids=(initial.id,))
    return [initial, better, failed, worse]


class SolutionFactsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store()
        for solution in made_up_population():
            self.store.add(solution)
        self.view = view_of(self.store)
        self.initial, self.better, self.failed, self.worse = self.view.solutions

    def test_gains_over_the_parent_and_over_the_best_of_the_moment(self) -> None:
        """g_i is measured against the best score just before the solution (D23)."""
        self.assertIsNone(self.initial.gain)
        self.assertAlmostEqual(self.better.gain or 0.0, 0.2)
        self.assertAlmostEqual(self.worse.gain or 0.0, -0.1)
        self.assertAlmostEqual(self.better.gain_over_parent or 0.0, 0.2)
        self.assertAlmostEqual(self.worse.gain_over_parent or 0.0, -0.1)
        self.assertEqual((self.failed.gain, self.failed.gain_over_parent), (None, None))

    def test_ranks_children_and_the_working_solutions(self) -> None:
        ranks = [solution.rank for solution in self.view.solutions]
        self.assertEqual(ranks, [3, 1, None, 2])
        children = [solution.children for solution in self.view.solutions]
        self.assertEqual(children, [2, 1, 0, 0])
        working = [solution.id for solution in self.view.working()]
        self.assertEqual(working, [self.initial.id, self.better.id, self.worse.id])

    def test_the_records_fields(self) -> None:
        """Failed solutions are in the view, with their status; the record's own fields are kept."""
        self.assertEqual((self.failed.status, self.failed.works()), ("failed", False))
        self.assertEqual(self.worse.inspiration_ids, (self.initial.id,))
        self.assertEqual(self.worse.parent_id, self.better.id)
        self.assertEqual(self.view.get(self.worse.id), self.worse)
        self.assertEqual((self.view.run, self.view.strategy), (RUN_FACTS, STRATEGY_FACTS))

    def test_a_failed_parent_is_refused_whatever_the_strategy_returns(self) -> None:
        code = (
            "class EvolvedSearchStrategy:\n"
            "    def __init__(self, rng):\n        pass\n"
            "    def observe(self, child):\n        pass\n"
            "    def select(self, view):\n"
            "        failed = [s for s in view.solutions if not s.works()][0]\n"
            "        return Selection(failed.id, 'free', ())\n"
        )
        strategy = load_strategy(code, random.Random(1))
        with self.assertRaisesRegex(StrategyError, "is not a working solution"):
            strategy.select(self.view)


class WorkerCopyTest(unittest.TestCase):
    def test_the_workers_view_is_the_runs_after_many_observes(self) -> None:
        """The strategy sends back a hash of the view it got: the worker built it from the
        children it observed, the run from its store."""
        code = (
            "import hashlib\n"
            "class EvolvedSearchStrategy:\n"
            "    def __init__(self, rng):\n        pass\n"
            "    def observe(self, child):\n        pass\n"
            "    def select(self, view):\n"
            "        raise RuntimeError(hashlib.sha256(repr(view).encode()).hexdigest())\n"
        )
        rng = random.Random(3)
        store = Store()
        solutions = [replace(solution_with_score(0.1, 0), change=None)]
        for iteration in range(1, 40):
            score = rng.choice([None, round(rng.random(), 3)])
            parent = rng.choice([s for s in solutions if s.score is not None])
            metrics = {"x": rng.random()}
            result = (
                Result.ok(score, metrics)
                if score is not None
                else Result.failure(Status.INVALID, "broke", metrics)
            )
            solutions.append(replace(child(score, parent, iteration), result=result))
        for solution in solutions:
            store.add(solution)
        handle = StrategyHandle(LocalWorkers(), code, "1:1", StrategyLimits(5.0, 5.0, 60.0))
        self.addCleanup(handle.close)
        handle.start()
        handle.replay(store.all())
        view = view_of(store)
        expected = hashlib.sha256(repr(view).encode()).hexdigest()
        with self.assertRaisesRegex(StrategyError, f"RuntimeError: {expected}$"):
            handle.select(view)


class StrategyFactsTest(unittest.TestCase):
    def facts_after(self, gains: list[float], window: int = 3) -> tuple[int, bool, int, int]:
        """Return the judge's facts after children with these gains over a best of 0.5."""
        judge = Judge(window, window, tau_relative=0.0, tau_floor=0.0)
        for gain in gains:
            judge.record(solution_with_score(0.5 + gain), 0.5)
        facts = judge.facts()
        return facts.iterations, facts.in_warm_up, facts.records, facts.children_until_retired

    def test_a_new_strategy_has_its_whole_trial_ahead(self) -> None:
        self.assertEqual(self.facts_after([]), (0, True, 0, 3))

    def test_a_record_puts_the_retirement_w_children_away(self) -> None:
        self.assertEqual(self.facts_after([-0.1, 0.2]), (2, True, 1, 3))
        self.assertEqual(self.facts_after([0.2, -0.1, -0.1, -0.1]), (4, False, 1, 0))

    def test_without_a_record_the_trial_decides(self) -> None:
        self.assertEqual(self.facts_after([-0.1]), (1, True, 0, 2))
        self.assertEqual(self.facts_after([0.2, -0.1]), (2, True, 1, 2))


if __name__ == "__main__":
    unittest.main()
