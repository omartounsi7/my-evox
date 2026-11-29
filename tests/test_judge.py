"""Tests of the judge: gains, records, the strategy's score (D24), and stagnation."""

import math
import unittest

from fakes import solution_with_score

from my_evox.judge import Judge, gain_of, weight


def absolute_judge(window: int, threshold: float, clipping: bool = False) -> Judge:
    """Return a judge whose tau is threshold, whatever the best score: a floor alone."""
    return Judge(window, window, tau_relative=0.0, tau_floor=threshold, clipping=clipping)


def judge_children(judge: Judge, scores: list[float | None], best: float) -> float:
    """Show the judge one child per score, keeping the run's best score as a run would.

    Returns the best score after the last child.
    """
    for score in scores:
        judge.record(solution_with_score(score), best)
        if score is not None:
            best = max(best, score)
    return best


class GainTest(unittest.TestCase):
    def test_a_gain_is_the_score_minus_the_best_of_its_moment(self) -> None:
        self.assertAlmostEqual(gain_of(0.7, 0.5), 0.2)
        self.assertAlmostEqual(gain_of(0.4, 0.5), -0.1)

    def test_a_failed_child_gains_minus_infinity(self) -> None:
        self.assertEqual(gain_of(None, 0.5), -math.inf)

    def test_rounding_noise_is_no_gain(self) -> None:
        """Milestone 6: the best packing again, its score differing by about 1e-15."""
        best = 2.635983082281678 / 2.635
        self.assertEqual(gain_of(best - 2e-15, best), 0.0)
        self.assertEqual(gain_of(1000.0 + 1e-7, 1000.0), 0.0)
        self.assertGreater(gain_of(best + 1e-8, best), 0.0)


class ScoreTest(unittest.TestCase):
    """D24's J, the run's best score being 0.5 when the strategy is deployed: w(0.5) is
    1 + ln 1.5, about 1.405465."""

    def started_judge(self, threshold: float = 0.0, clipping: bool = False) -> Judge:
        """Return a judge of a strategy deployed when the best score was 0.5."""
        judge = absolute_judge(10, threshold, clipping)
        judge.new_strategy(0.5)
        return judge

    def test_the_weight(self) -> None:
        self.assertAlmostEqual(weight(0.5), 1 + math.log(1.5))
        self.assertEqual(weight(-3.0), 1.0)

    def test_records_against_hand_computed_gains(self) -> None:
        """0.6 sets a record (+0.1); 0.55 does not (best is 0.6 by then); 0.7 does: J is
        w(0.5) * 0.2 / sqrt(4), about 0.140547."""
        judge = self.started_judge()
        judge_children(judge, [0.6, None, 0.55, 0.7], best=0.5)
        self.assertEqual(len(judge.records()), 2)
        self.assertAlmostEqual(judge.records()[0], 0.1)
        self.assertAlmostEqual(judge.records()[1], 0.1)
        self.assertAlmostEqual(judge.strategy_score() or 0.0, 0.1405465, places=6)

    def test_without_a_record_the_score_is_the_closest_approach(self) -> None:
        """w(0.5) * -0.05 / sqrt(3), about -0.040572; clipped, 0."""
        judge = self.started_judge()
        judge_children(judge, [0.4, 0.45, None], best=0.5)
        self.assertAlmostEqual(judge.strategy_score() or 0.0, -0.0405723, places=6)
        clipped = self.started_judge(clipping=True)
        judge_children(clipped, [0.4, 0.45, None], best=0.5)
        self.assertEqual(clipped.strategy_score(), 0.0)

    def test_clipped_it_is_skydiscovers_score_over_a_window_of_w(self) -> None:
        """With K = 1 and W children: (best at the end - best at the start) * w(start) / sqrt(W)
        (evox-in-code, section 8.2)."""
        for scores in ([0.55, 0.52, 0.6, None, 0.58], [0.4, 0.45, None, 0.3, 0.5]):
            with self.subTest(scores=scores):
                judge = absolute_judge(5, 0.0, True)
                judge.new_strategy(0.5)
                end = judge_children(judge, scores, best=0.5)
                skydiscover = (end - 0.5) * weight(0.5) / math.sqrt(5)
                self.assertAlmostEqual(judge.strategy_score() or 0.0, skydiscover)

    def test_nothing_to_score_without_a_working_child(self) -> None:
        judge = self.started_judge()
        self.assertIsNone(judge.strategy_score())
        judge_children(judge, [None, None], best=0.5)
        self.assertIsNone(judge.strategy_score())


class ChampionTest(unittest.TestCase):
    """D26: a strategy's champion is the best of its own children."""

    def test_a_champion_below_the_runs_best(self) -> None:
        """Every child below the best of 0.8: the best of them is still the champion."""
        judge = absolute_judge(5, 0.0)
        judge.new_strategy(0.8)
        children = [solution_with_score(score) for score in [0.3, None, 0.5, 0.4]]
        for child in children:
            judge.record(child, 0.8)
        expected = {"id": children[2].id, "score": 0.5, "new_best": False}
        self.assertEqual(judge.champion(), expected)

    def test_a_champion_that_set_a_new_best(self) -> None:
        judge = absolute_judge(5, 0.0)
        judge_children(judge, [0.6, 0.9, 0.7], best=0.5)
        champion = judge.champion()
        assert champion is not None
        self.assertEqual((champion["score"], champion["new_best"]), (0.9, True))
        self.assertEqual(champion["id"], judge.children[1].id)

    def test_the_first_of_equal_children(self) -> None:
        judge = absolute_judge(5, 0.0)
        children = [solution_with_score(0.4), solution_with_score(0.4)]
        for child in children:
            judge.record(child, 0.5)
        self.assertEqual((judge.champion() or {})["id"], children[0].id)

    def test_none_while_no_child_works(self) -> None:
        judge = absolute_judge(5, 0.0)
        self.assertIsNone(judge.champion())
        judge.record(solution_with_score(None), 0.5)
        self.assertIsNone(judge.champion())


class SignalTest(unittest.TestCase):
    """D41: each child's signal, and the strategy's score after each child (D26)."""

    def test_each_childs_gain_and_record_and_the_score_after_it(self) -> None:
        judge = absolute_judge(5, 0.0)
        judge.new_strategy(0.5)
        better, failed = solution_with_score(0.7, iteration=3), solution_with_score(None, 4)
        judge.record(better, 0.5)
        judge.record(failed, 0.7)
        signals = judge.signals()
        self.assertEqual([signal["id"] for signal in signals], [better.id, failed.id])
        self.assertAlmostEqual(signals[0]["gain"], 0.2)
        self.assertIsNone(signals[1]["gain"])
        self.assertEqual([signal["record"] for signal in signals], [True, False])
        iterations = [iteration for iteration, _ in judge.history]
        scores = [score or 0.0 for _, score in judge.history]
        self.assertEqual(iterations, [3, 4])
        self.assertAlmostEqual(scores[0], weight(0.5) * 0.2)
        self.assertAlmostEqual(scores[1], weight(0.5) * 0.2 / math.sqrt(2))

    def test_a_new_strategy_starts_without_children(self) -> None:
        judge = absolute_judge(5, 0.0)
        judge_children(judge, [0.6, None], best=0.5)
        judge.new_strategy(0.6)
        self.assertEqual((judge.signals(), judge.history, judge.champion()), ([], [], None))


class TauTest(unittest.TestCase):
    """D25: tau is 1% of the best score's size, at least 1e-6."""

    def setUp(self) -> None:
        self.judge = Judge(window=2, warm_up=2, tau_relative=0.01, tau_floor=1e-6)

    def test_on_scores_near_1_large_negative_and_near_0(self) -> None:
        self.assertAlmostEqual(self.judge.tau(1.0), 0.01)
        self.assertAlmostEqual(self.judge.tau(1000.0), 10.0)
        self.assertAlmostEqual(self.judge.tau(-50.0), 0.5)
        self.assertEqual(self.judge.tau(0.0), 1e-6)
        self.assertEqual(self.judge.tau(1e-5), 1e-6)

    def test_a_record_must_beat_the_best_of_its_moment_by_tau(self) -> None:
        """From 1.0, a gain of 0.005 is no record and one of 0.02 is; from 1000, a gain of 5 is
        none; from -50, a gain of 1 is one."""
        self.assertFalse(self.judge.record(solution_with_score(1.005), 1.0))
        self.assertTrue(self.judge.record(solution_with_score(1.02), 1.0))
        self.assertFalse(self.judge.record(solution_with_score(1005.0), 1000.0))
        self.assertTrue(self.judge.record(solution_with_score(-49.0), -50.0))
        self.assertEqual(len(self.judge.records()), 2)


class StagnationTest(unittest.TestCase):
    def test_it_fires_after_w_children_without_a_record_not_before(self) -> None:
        judge = absolute_judge(3, 0.0)
        best = judge_children(judge, [0.4, None], best=0.5)
        self.assertFalse(judge.stagnated())
        judge_children(judge, [0.45], best)
        self.assertTrue(judge.stagnated())

    def test_a_record_in_the_window_keeps_it_going(self) -> None:
        judge = absolute_judge(3, 0.0)
        judge_children(judge, [0.4, 0.6, 0.5], best=0.5)
        self.assertFalse(judge.stagnated())

    def test_a_gain_below_tau_is_not_progress(self) -> None:
        judge = absolute_judge(2, 0.01)
        judge_children(judge, [0.505, 0.506], best=0.5)
        self.assertTrue(judge.stagnated())

    def test_a_gain_below_tau_is_no_record_in_the_score_either(self) -> None:
        """The score then is the closest approach, not a sum of noise (Milestone 2)."""
        judge = absolute_judge(2, 0.01)
        judge.new_strategy(0.5)
        judge_children(judge, [0.505, 0.502], best=0.5)
        self.assertEqual(judge.records(), [])
        # w(0.5) * 0.005 / sqrt(2)
        self.assertAlmostEqual(judge.strategy_score() or 0.0, 0.0049690, places=6)

    def test_a_new_strategy_starts_from_nothing(self) -> None:
        judge = absolute_judge(2, 0.0)
        best = judge_children(judge, [0.6, 0.4, 0.4], best=0.5)
        self.assertTrue(judge.stagnated())
        judge.new_strategy(best)
        self.assertEqual(judge.records(), [])
        self.assertIsNone(judge.strategy_score())
        judge_children(judge, [0.4], best)
        self.assertFalse(judge.stagnated())

    def test_a_new_trial_waits_for_w_more_children(self) -> None:
        judge = absolute_judge(2, 0.0)
        best = judge_children(judge, [0.4, 0.4], best=0.5)
        self.assertTrue(judge.stagnated())
        judge.new_trial()
        best = judge_children(judge, [0.4], best)
        self.assertFalse(judge.stagnated())
        judge_children(judge, [0.4], best)
        self.assertTrue(judge.stagnated())


if __name__ == "__main__":
    unittest.main()
