"""Tests of the population statistics (D30): each number on a made-up population, the window of
the last K * W iterations, the per-strategy versions, and the short vector of each archive
entry."""

import unittest
from dataclasses import replace

from fakes import default_tau, made_solution, made_up_population, solution_with_score

from my_evox.records import Solution
from my_evox.statistics import (
    Population,
    best_median_gap,
    gains_over_best,
    parent_concentration,
    percentile,
    state_vector,
)


def child(score: float | None, iteration: int, parent_id: str) -> Solution:
    """Return a child of parent_id with this score, written at iteration."""
    return replace(solution_with_score(score, iteration), parent_id=parent_id)


class MadeUpPopulationTest(unittest.TestCase):
    """Strategy 1 makes a record (0.5 over 0.1), a near miss and a failure; strategy 2 a new
    best too small for a record (0.503 over 0.5, tau 0.005) and a rejected child."""

    def setUp(self) -> None:
        solutions = made_up_population()
        self.initial, self.a, self.b, self.c, self.d, self.e = solutions
        self.population = Population(solutions, default_tau)
        self.numbers = {"s1": 1, "s2": 2}

    def test_the_gains_and_the_records(self) -> None:
        gains = gains_over_best(self.population.solutions)
        self.assertEqual(set(gains), {self.a.id, self.b.id, self.d.id})
        self.assertAlmostEqual(gains[self.b.id][0], -0.05)
        self.assertEqual(gains[self.d.id][1], 0.5)
        self.assertEqual(self.population.records, {self.a.id})

    def test_the_summary_of_the_whole_population(self) -> None:
        """Scores 0.1, 0.45, 0.5 and 0.503: one in each tier."""
        lines = self.population.summary_lines()
        expected = [
            "- Population size: 6",
            "- Scores: best 0.503000, 75th percentile 0.500750, median 0.475000, "
            "25th percentile 0.362500, worst 0.100000",
            "- Score tiers: top (score >= 0.500750) 25%, "
            "upper middle (0.475000 <= score < 0.500750) 25%, "
            "lower middle (0.362500 <= score < 0.475000) 25%, bottom (score < 0.362500) 25%",
            "- Distinct scores (to 4 decimals): 4",
            "- Children per parent, on average: 1.7",
            "- The 4 best scores: 0.503000, 0.500000, 0.450000, 0.100000",
        ]
        self.assertEqual(lines, expected)

    def test_the_last_three_iterations(self) -> None:
        lines = self.population.window_lines(5, 3, self.numbers)
        expected = [
            "- Execution trace:",
            "  - Iteration 3, strategy 1, refine: parent 0.500000, inspirations none -> failed",
            "  - Iteration 4, strategy 2, diverge: parent 0.500000, inspirations 0.450000 "
            "-> 0.503000, a new best, not a record",
            "  - Iteration 5, strategy 2, free: parent 0.503000, inspirations none -> rejected",
            "- Children's scores, in order: failed, 0.503000, rejected",
            "- Their parents' scores: 0.500000, 0.500000, 0.503000",
            "- Iterations since the last record: 4",
            "- Most reused parent: 67% of them, score 0.500000, rank 2; most reused "
            "inspiration: 100% of them, score 0.450000, rank 3",
            "- Outcomes per change size: free: children 1, none works, records 0; "
            "refine: children 1, none works, records 0; diverge: children 1, mean rank 1.0, "
            "records 0",
            "- Failures: 1 failed, 1 rejected",
        ]
        self.assertEqual(lines, expected)

    def test_the_window_holds_only_its_iterations(self) -> None:
        """With K * W = 1 only iteration 5 is traced; with 10, the whole run, the record
        included."""
        last = self.population.window_lines(5, 1, self.numbers)
        self.assertEqual(sum(line.startswith("  - Iteration") for line in last), 1)
        self.assertTrue(last[5].endswith("most reused inspiration: none"))
        whole = self.population.window_lines(5, 10, self.numbers)
        self.assertIn(
            "  - Iteration 1, strategy 1, free: parent 0.100000, inspirations none "
            "-> 0.500000, a record",
            whole,
        )
        self.assertEqual(
            self.population.window_lines(9, 3, self.numbers),
            ["- No child in the last 3 iterations."],
        )

    def test_a_strategys_own_records_near_misses_and_outcomes(self) -> None:
        children = self.population.strategy_children("s1")
        self.assertEqual(children, [self.a, self.b, self.c])
        self.assertEqual(
            self.population.records_text(children),
            "Records: +0.400000 (+400.00%); near misses: -0.050000 (-10.00%)",
        )
        self.assertEqual(
            self.population.change_size_text(children),
            "Outcomes per change size: free: children 1, mean rank 2.0, records 1; "
            "refine: children 2, mean rank 3.0, records 0; diverge: none",
        )

    def test_the_summary_of_a_deployment(self) -> None:
        self.assertEqual(
            self.population.deployment_text("s1"),
            "iterations 1 to 3, 3 children (2 ok, 1 failed), records 1; the run's best score "
            "went from 0.100000 to 0.500000",
        )
        self.assertEqual(
            self.population.deployment_text("s2"),
            "iterations 4 to 5, 2 children (1 ok, 1 rejected), records 0; the run's best score "
            "went from 0.500000 to 0.503000",
        )
        self.assertEqual(self.population.deployment_text("s3"), "no child yet")


class OutOfOrderDeploymentTest(unittest.TestCase):
    def test_a_deployment_spans_its_lowest_to_its_highest_iteration(self) -> None:
        """With several workers, as in Milestone 5: strategy s1 chose iterations 2 and 3, and
        iteration 3 finished first. Its deployment began at iteration 2, when the best was
        iteration 1's 0.2; not at 3, which would include iteration 2's 0.5 in the best before
        it."""
        initial = made_solution(0.1, 0, None, None, None)
        earlier = made_solution(0.2, 1, initial, "s0", "free")
        third = made_solution(0.3, 3, initial, "s1", "refine")
        second = made_solution(0.5, 2, initial, "s1", "free")
        population = Population([initial, earlier, third, second], default_tau)
        self.assertEqual(
            population.deployment_text("s1"),
            "iterations 2 to 3, 2 children (2 ok), records 2; the run's best score went from "
            "0.200000 to 0.500000",
        )


class PercentileTest(unittest.TestCase):
    def test_interpolated_between_the_nearest_scores(self) -> None:
        scores = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(scores, 0.5), 2.5)
        self.assertEqual(percentile(scores, 0.25), 1.75)
        self.assertEqual((percentile(scores, 0.0), percentile(scores, 1.0)), (1.0, 4.0))

    def test_one_score_is_every_percentile(self) -> None:
        self.assertEqual(percentile([5.0], 0.75), 5.0)


class EmptyPopulationTest(unittest.TestCase):
    def test_no_working_solution(self) -> None:
        population = Population([solution_with_score(None)], default_tau)
        self.assertEqual(
            population.summary_lines(), ["- Population size: 1", "- No solution works."]
        )


class BestMedianGapTest(unittest.TestCase):
    def test_a_share_of_the_scores_range_failed_solutions_left_out(self) -> None:
        """Scores 0.1, 0.5 and 0.7: the median is 0.6 * 1/3 below the best."""
        solutions = [solution_with_score(score) for score in [0.1, 0.5, None, 0.7]]
        self.assertAlmostEqual(best_median_gap(solutions), 1 / 3)

    def test_0_when_every_score_is_the_same_or_none_works(self) -> None:
        self.assertEqual(best_median_gap([solution_with_score(0.5)] * 3), 0.0)
        self.assertEqual(best_median_gap([solution_with_score(None)]), 0.0)


class ParentConcentrationTest(unittest.TestCase):
    def setUp(self) -> None:
        # The initial program has no parent, and counts for nothing
        self.solutions = [
            solution_with_score(0.1, iteration=0),
            child(0.2, 3, "p"),
            child(0.3, 4, "p"),
            child(None, 5, "q"),
        ]

    def test_the_share_of_the_most_used_parent_in_the_window(self) -> None:
        self.assertAlmostEqual(parent_concentration(self.solutions, 5, 3), 2 / 3)
        self.assertEqual(parent_concentration(self.solutions, 5, 2), 0.5)
        self.assertEqual(parent_concentration(self.solutions, 4, 2), 1.0)

    def test_0_before_any_child(self) -> None:
        self.assertEqual(parent_concentration(self.solutions, 2, 2), 0.0)


class StateVectorTest(unittest.TestCase):
    def test_every_number_is_a_share(self) -> None:
        """After iteration 5 of 20, the last record at iteration 3, with W = 2."""
        solutions = [solution_with_score(0.1, 0), child(0.5, 4, "p"), child(0.7, 5, "q")]
        vector = state_vector(solutions, 5, 20, 3, 2)
        expected = {
            "best_median_gap": (0.7 - 0.5) / 0.6,
            "since_record": 0.1,
            "parent_concentration": 0.5,
            "budget_used": 0.25,
        }
        self.assertEqual(vector.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(vector[key], value, msg=key)


if __name__ == "__main__":
    unittest.main()
