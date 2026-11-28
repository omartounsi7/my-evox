"""Tests of the built-in strategies, random and weighted, loaded from their code, and of the
strategies' random generators."""

import random
import unittest
from collections import Counter
from dataclasses import replace

from fakes import solution_with_score, view_of

from my_evox.store import Store
from my_evox.strategies import (
    MAX_INSPIRATIONS,
    builtin_strategy_code,
    random_strategy_code,
    strategy_rng,
)
from my_evox.strategy_loader import LoadedStrategy, StrategyError, load_strategy


def store_with_scores(*scores: float | None) -> Store:
    """Return a store holding one solution per score (None: a failed solution)."""
    store = Store()
    for score in scores:
        store.add(solution_with_score(score))
    return store


def random_strategy(seed: int) -> LoadedStrategy:
    """Return the random strategy, loaded from its code like any strategy, with this seed."""
    return load_strategy(random_strategy_code(), random.Random(seed))


class RandomStrategyTest(unittest.TestCase):
    def test_its_code_is_written_as_strategies_must_be(self) -> None:
        """A class named EvolvedSearchStrategy, its imports included (D17)."""
        code = random_strategy_code()
        self.assertTrue(code.startswith("import random\n"))
        self.assertIn("class EvolvedSearchStrategy:", code)

    def test_failed_solutions_are_never_drawn(self) -> None:
        store = store_with_scores(0.1, None, 0.2, None, None, 0.3)
        strategy = random_strategy(1)
        failed_ids = {solution.id for solution in store.all() if solution.score is None}
        for _ in range(200):
            selection = strategy.select(view_of(store))
            self.assertNotIn(selection.parent_id, failed_ids)
            self.assertFalse(failed_ids & set(selection.inspiration_ids))

    def test_the_parent_is_never_among_its_inspirations(self) -> None:
        store = store_with_scores(0.1, 0.2, 0.3)
        strategy = random_strategy(2)
        for _ in range(200):
            selection = strategy.select(view_of(store))
            self.assertNotIn(selection.parent_id, selection.inspiration_ids)

    def test_up_to_four_inspirations_always_free(self) -> None:
        strategy = random_strategy(3)
        many = strategy.select(view_of(store_with_scores(*[0.1] * 10)))
        self.assertEqual(len(many.inspiration_ids), MAX_INSPIRATIONS)
        few = strategy.select(view_of(store_with_scores(0.1, 0.2)))
        self.assertEqual(len(few.inspiration_ids), 1)
        alone = strategy.select(view_of(store_with_scores(0.1)))
        self.assertEqual(alone.inspiration_ids, ())
        self.assertEqual({many.change, few.change, alone.change}, {"free"})

    def test_the_same_seed_gives_the_same_draws(self) -> None:
        view = view_of(store_with_scores(*[0.1] * 10))
        first, second = random_strategy(4), random_strategy(4)
        for _ in range(20):
            self.assertEqual(first.select(view), second.select(view))

    def test_an_empty_view_is_refused(self) -> None:
        with self.assertRaises(StrategyError):
            random_strategy(5).select(view_of(Store()))


class WeightedStrategyTest(unittest.TestCase):
    def setUp(self) -> None:
        """Scores 0.1 (two children), 0.5, 0.9 (one child) and 0.5, and a failed solution: the
        median is 0.5 and the spread 0.2, so the first weighs sigmoid(-20) / 3, about 0, and
        the three others 0.5 each (sigmoid(20) / 2 for the third)."""
        initial = solution_with_score(0.1)
        middle = replace(solution_with_score(0.5), parent_id=initial.id)
        best = replace(solution_with_score(0.9), parent_id=initial.id)
        again = replace(solution_with_score(0.5), parent_id=best.id)
        failed = solution_with_score(None)
        self.store = Store()
        for solution in (initial, middle, best, again, failed):
            self.store.add(solution)
        self.strategy = load_strategy(builtin_strategy_code("weighted"), random.Random(2))

    def test_draw_frequencies_follow_the_weights(self) -> None:
        view = view_of(self.store)
        draws = Counter(self.strategy.select(view).parent_id for _ in range(3000))
        initial, middle, best, again, failed = self.store.all()
        self.assertLess(draws[initial.id], 5)
        self.assertEqual(draws[failed.id], 0)
        for solution in (middle, best, again):
            self.assertAlmostEqual(draws[solution.id] / 3000, 1 / 3, delta=0.04)

    def test_inspirations_are_other_working_solutions_drawn_once(self) -> None:
        view = view_of(self.store)
        working = {solution.id for solution in view.working()}
        for _ in range(100):
            selection = self.strategy.select(view)
            inspirations = selection.inspiration_ids
            self.assertEqual(len(set(inspirations)), len(inspirations))
            self.assertNotIn(selection.parent_id, inspirations)
            self.assertTrue(set(inspirations) <= working)
            self.assertEqual(selection.change, "free")

    def test_equal_scores_weigh_by_children_alone(self) -> None:
        """Every first term is 0.5 when every score is equal."""
        store = store_with_scores(0.3, 0.3)
        strategy = load_strategy(builtin_strategy_code("weighted"), random.Random(5))
        draws = Counter(strategy.select(view_of(store)).parent_id for _ in range(2000))
        self.assertAlmostEqual(draws[store.all()[0].id] / 2000, 0.5, delta=0.05)


class StrategyRngTest(unittest.TestCase):
    def test_one_generator_per_seed_and_number(self) -> None:
        self.assertEqual(strategy_rng(7, 1).random(), strategy_rng(7, 1).random())
        self.assertNotEqual(strategy_rng(7, 1).random(), strategy_rng(7, 2).random())
        self.assertNotEqual(strategy_rng(7, 1).random(), strategy_rng(8, 1).random())


if __name__ == "__main__":
    unittest.main()
