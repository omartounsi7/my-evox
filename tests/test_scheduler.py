"""Tests of the bandit (D20, the plan's P3: discounted UCB) on made-up rewards, its rewards, and
a run with it."""

import unittest
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from unittest import mock

from fakes import GREEDY_STRATEGY, FakeLLM, solution_with_score, strategy_reply, toy_problem
from test_portfolio import InlineBackground, active
from test_stops import returning
from test_workers import history_rows
from toy_runs import ToyRunTest

from my_evox.scheduler import ActiveStrategy, Bandit, reward_of


def bandit_served(
    bandit: Bandit,
    actives: list[ActiveStrategy],
    turns: int,
    reward: Callable[[int, int], float],
) -> list[int]:
    """Return the numbers of the strategies served for turns iterations, each child's reward
    given by reward(strategy number, turn)."""
    numbers = []
    for turn in range(turns):
        chosen = bandit.choose(actives)
        chosen.iterations += 1
        bandit.reward(chosen.record.id, reward(chosen.record.number, turn))
        numbers.append(chosen.record.number)
    return numbers


class BanditTest(unittest.TestCase):
    def test_more_iterations_go_to_the_better_strategy(self) -> None:
        actives = [active(0, 10), active(1, 10)]
        served = bandit_served(Bandit(2), actives, 60, lambda number, _: 0.9 - 0.8 * number)
        self.assertGreater(Counter(served)[0], 40)

    def test_old_rewards_fade(self) -> None:
        """Strategy 0's children rank high for 40 iterations, then strategy 1's: in the last
        20, strategy 1 is served the more."""

        def reward(number: int, turn: int) -> float:
            better = 0 if turn < 40 else 1
            return 0.9 if number == better else 0.1

        served = bandit_served(Bandit(2), [active(0, 10), active(1, 10)], 80, reward)
        self.assertGreater(Counter(served[:40])[0], 25)
        self.assertGreater(Counter(served[60:])[1], 12)

    def test_warm_up_still_comes_first(self) -> None:
        """Strategy 1, new, gets its 3 iterations though strategy 0 does far better."""
        bandit = Bandit(3)
        for _ in range(10):
            bandit.reward("unused", 0.0)
        actives = [active(0, 10), active(1, 0)]
        bandit.reward(actives[0].record.id, 1.0)
        served = bandit_served(bandit, actives, 3, lambda number, _: 1.0 - number)
        self.assertEqual(served, [1, 1, 1])

    def test_a_strategy_without_a_reward_is_tried_first(self) -> None:
        bandit = Bandit(1)
        actives = [active(0, 10), active(1, 10)]
        bandit.reward(actives[0].record.id, 1.0)
        self.assertIs(bandit.choose(actives), actives[1])


class RewardTest(unittest.TestCase):
    def test_the_fraction_of_the_working_solutions_it_beats(self) -> None:
        before = [solution_with_score(score) for score in (0.1, 0.3, 0.5, 0.7)]
        self.assertEqual(reward_of(solution_with_score(0.6), before), 0.75)
        self.assertEqual(reward_of(solution_with_score(0.05), before), 0.0)
        self.assertEqual(reward_of(solution_with_score(None), before), 0.0)


class BanditRunTest(ToyRunTest):
    def test_a_run_with_two_strategies_and_the_bandit(self) -> None:
        """Strategy 1 gets its warm-up first; both choose iterations afterwards."""
        self.enterContext(mock.patch("my_evox.loop.Background", InlineBackground))
        toy = toy_problem()
        strategies = replace(toy.strategies, active_strategies=2, scheduler="bandit")
        problem = replace(toy, strategies=strategies)
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(FakeLLM(returning(*range(2, 12))), 10, strategy_model, problem)
        strategies_chosen = [row["strategy"] for row in history_rows(self.output)]
        self.assertEqual(strategies_chosen[:2], ["0", "1"])
        self.assertEqual(set(strategies_chosen[2:]), {"0", "1"})


if __name__ == "__main__":
    unittest.main()
