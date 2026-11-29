"""Tests of the strategy prompt (Appendix B): the system message's filled-in rules and limits, and
the exact user message for a made-up run."""

import unittest
from dataclasses import replace

from fakes import default_tau, made_up_population, solution_with_score, toy_problem

from my_evox import strategy_prompt
from my_evox.operators import GENERIC_TEXTS
from my_evox.problem import StrategySettings
from my_evox.records import Result, StrategyRecord
from my_evox.statistics import Population
from my_evox.store import Store
from my_evox.strategy_prompt import RunSoFar

# The system message of a run with W = 5, the default limits and the generic operator texts
SYSTEM = strategy_prompt.system_message(StrategySettings(window=5), GENERIC_TEXTS)

# The user message for the made-up run, after its iteration 5 of 20, with K * W = 3: strategy 2
# has just stagnated, and is revised; strategy 1 is shown besides
EXPECTED_USER_MESSAGE = """\
# Problem
Write a function solve() that returns a number. The larger the number, the higher the score.
Higher scores are better.

# The run so far
Iteration 5 of 20. Best score: 0.503000.
Records: iteration 1, 0.500000 (+0.400000), strategy 1
Solutions: 6 (4 ok, 1 rejected, 1 failed)

# Population statistics
- Population size: 6
- Scores: best 0.503000, 75th percentile 0.500750, median 0.475000, 25th percentile 0.362500, \
worst 0.100000
- Score tiers: top (score >= 0.500750) 25%, upper middle (0.475000 <= score < 0.500750) 25%, \
lower middle (0.362500 <= score < 0.475000) 25%, bottom (score < 0.362500) 25%
- Distinct scores (to 4 decimals): 4
- Children per parent, on average: 1.7
- The 4 best scores: 0.503000, 0.500000, 0.450000, 0.100000
The run's last 3 iterations:
- Execution trace:
  - Iteration 3, strategy 1, refine: parent 0.500000, inspirations none -> failed
  - Iteration 4, strategy 2, diverge: parent 0.500000, inspirations 0.450000 -> 0.503000, \
a new best, not a record
  - Iteration 5, strategy 2, free: parent 0.503000, inspirations none -> rejected
- Children's scores, in order: failed, 0.503000, rejected
- Their parents' scores: 0.500000, 0.500000, 0.503000
- Iterations since the last record: 4
- Most reused parent: 67% of them, score 0.500000, rank 2; most reused inspiration: 100% of \
them, score 0.450000, rank 3
- Outcomes per change size: free: children 1, none works, records 0; refine: children 1, none \
works, records 0; diverge: children 1, mean rank 1.0, records 0
- Failures: 1 failed, 1 rejected

# Best solutions
- 0.503000: Return 5.03.
  Results: value 5.03
- 0.500000: Return 5.
- 0.450000: Return 4.5.
- 0.100000: The initial program.

# Strategy to revise
Direction: Diverge.
Score: 0.010000; iterations: 2; ended: stagnated
Records: none; near misses: +0.003000 (+0.60%)
Outcomes per change size: free: children 1, none works, records 0; refine: none; diverge: \
children 1, mean rank 1.0, records 0
Champion: score 0.503000, a new best for the run; Return 5.03.
Deployment: iterations 4 to 5, 2 children (1 ok, 1 rejected), records 0; the run's best score \
went from 0.500000 to 0.503000
```python
code
```
```python
class EvolvedSearchStrategy:
    pass  # 2
```

# Other past strategies

## Strategy 1
Direction: Refine the best.
Score: 0.420000; iterations: 3; ended: stagnated
Records: +0.400000 (+400.00%); near misses: -0.050000 (-10.00%)
Outcomes per change size: free: children 1, mean rank 2.0, records 1; refine: children 2, \
mean rank 3.0, records 0; diverge: none
Champion: score 0.500000, a new best for the run; Return 5.
Deployment: iterations 1 to 3, 3 children (2 ok, 1 failed), records 1; the run's best score \
went from 0.100000 to 0.500000
```python
class EvolvedSearchStrategy:
    pass
```

# Task
Analyse the run, then write a new direction and the class that serves it."""


def run_of(store: Store, iteration: int, window: int, numbers: dict[str, int]) -> RunSoFar:
    """Return the run so far of store's solutions, out of 20 iterations."""
    population = Population(store.all(), default_tau)
    return RunSoFar(store, population, iteration, 20, window, numbers)


class SystemMessageTest(unittest.TestCase):
    def test_the_rules_and_limits_of_the_run(self) -> None:
        # The replacement rules (D25, D36), with the run's W and tau
        self.assertIn("A new strategy is judged once it has 5 children.", SYSTEM)
        self.assertIn("none of its last\n  5 children sets a record", SYSTEM)
        self.assertIn(
            "by more than\n  1% of that best score's size (and by more than 1e-06)", SYSTEM
        )
        self.assertIn("A new best by\n  less is not a record.", SYSTEM)
        self.assertIn("fails 3 times while it\n  runs", SYSTEM)
        # J in words (D24)
        self.assertIn("# How strategies are scored\nYour score is the sum of the gains", SYSTEM)
        self.assertIn("by 1 + ln(1 + max(0, b))", SYSTEM)
        # The limits a strategy is checked against (D13, D32, D10)
        self.assertIn("in at most 1500 characters", SYSTEM)
        self.assertIn("most 20000 characters of code.", SYSTEM)
        self.assertIn("select() must return within 5 s, observe() within 1 s.", SYSTEM)
        self.assertIn("at most 4 ids", SYSTEM)

    def test_the_change_sizes_and_what_to_write(self) -> None:
        """The three change sizes' texts, and the rule that the direction leaves them alone
        (D13); the analysis claims only what the numbers support (D31)."""
        self.assertIn("## free\nAny change that improves the score.", SYSTEM)
        self.assertIn("## refine\n## IMPORTANT", SYSTEM)
        self.assertIn("Produce a **fundamentally different** solution", SYSTEM)
        self.assertIn("It never says how far to move from the\n   parent", SYSTEM)
        self.assertIn("Claim only\n   what the numbers shown support.", SYSTEM)
        self.assertIn("__init__(self, rng)", SYSTEM)
        self.assertIn("<DIRECTION>", SYSTEM)

    def test_no_starvation_rule_with_one_strategy(self) -> None:
        """With K = 1 it never fires before stagnation (D25)."""
        self.assertNotIn("starv", SYSTEM)


def made_up_run() -> tuple[Store, StrategyRecord, StrategyRecord]:
    """Return the store of the made-up run, and its two strategies: strategy 1, retired, and
    strategy 2, which has just stagnated."""
    solutions = made_up_population()
    _, a, _, _, d, _ = solutions
    store = Store()
    for solution in solutions:
        store.add(solution)
    # The best solution's results say what its score means (Milestone 1)
    store.solutions[d.id] = replace(d, result=Result.ok(0.503, metrics={"value": 5.03}))
    s1 = StrategyRecord(
        "s1",
        1,
        "retired",
        "class EvolvedSearchStrategy:\n    pass\n",
        "Refine the best.",
        "An analysis.",
        score=0.42,
        reason="stagnated",
        champion={"id": a.id, "score": 0.5, "new_best": True},
    )
    s2 = replace(
        s1,
        id="s2",
        number=2,
        status="active",
        code="class EvolvedSearchStrategy:\n    pass  # 2\n",
        direction="Diverge.",
        score=0.01,
        champion={"id": d.id, "score": 0.503, "new_best": True},
    )
    return store, s1, s2


class UserMessageTest(unittest.TestCase):
    def test_the_exact_text_for_a_made_up_run(self) -> None:
        store, s1, s2 = made_up_run()
        run = run_of(store, 5, 3, {"s1": 1, "s2": 2})
        prompt = strategy_prompt.build(SYSTEM, toy_problem(), run, s2, [s1])
        self.assertEqual(prompt.system, SYSTEM)
        self.assertEqual(prompt.user, EXPECTED_USER_MESSAGE)

    def test_the_active_strategies_with_several_active(self) -> None:
        """K = 2, both strategies of the made-up run active as a third is written for an empty
        slot: strategy 1 chose 1 of the run's last 3 children, strategy 2 the other 2."""
        store, s1, s2 = made_up_run()
        s1 = replace(s1, status="active", reason=None)
        run = replace(run_of(store, 5, 3, {"s1": 1, "s2": 2}), actives=(s1, s2))
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, active_strategies=2))
        prompt = strategy_prompt.build(SYSTEM, problem, run, s2, [s1])
        expected = (
            "- 0.100000: The initial program.\n\n"
            "# Active strategies\n"
            "## Strategy 1\n"
            "Direction: Refine the best.\n"
            "Score: 0.420000; share of the run's last 3 iterations: 33%\n"
            "## Strategy 2\n"
            "Direction: Diverge.\n"
            "Score: 0.010000; share of the run's last 3 iterations: 67%\n"
            "Write a direction that complements theirs instead of repeating them.\n\n"
            "# Strategy to revise\n"
        )
        self.assertIn(expected, prompt.user)
        # With K = 1, the same run shows no such block.
        alone = strategy_prompt.build(SYSTEM, toy_problem(), run, s2, [s1])
        self.assertNotIn("# Active strategies", alone.user)

    def test_the_initial_strategy_revised_before_any_record(self) -> None:
        """No champion, no record, no other strategy; the direction is "none"."""
        store = Store()
        for score in (0.1, None):
            store.add(solution_with_score(score))
        parent = StrategyRecord("id", 0, "active", "class EvolvedSearchStrategy: ...", None, None)
        prompt = strategy_prompt.build(SYSTEM, toy_problem(), run_of(store, 1, 2, {}), parent, [])
        user = prompt.user
        self.assertIn("Records: none\nSolutions: 2 (1 ok, 1 failed)", user)
        self.assertIn("# Strategy to revise\nDirection: none\nScore: none; iterations: 0;", user)
        self.assertIn("Champion: none, no child works\nDeployment: no child yet\n```python", user)
        self.assertNotIn("# Other past strategies", user)

    def test_each_of_the_best_solutions_results_is_cut(self) -> None:
        """To the problem file's max_result_chars, as in the solution prompt (D38)."""
        store = Store()
        store.add(solution_with_score(0.5))
        best = solution_with_score(0.998)
        metrics = {"sum_radii": 2.6298, "target_ratio": 0.998}
        store.add(replace(best, result=Result.ok(0.998, metrics, {"note": "x" * 50})))
        toy = toy_problem()
        problem = replace(toy, prompt=replace(toy.prompt, max_result_chars=20))
        parent = StrategyRecord("id", 0, "active", "class EvolvedSearchStrategy: ...", None, None)
        prompt = strategy_prompt.build(SYSTEM, problem, run_of(store, 2, 2, {}), parent, [])
        # The note is cut to 20 characters, its name included
        results = "sum_radii 2.6298; target_ratio 0.998; note: " + "x" * 11 + "..."
        self.assertIn(f"- 0.998000: no description\n  Results: {results}\n", prompt.user)


if __name__ == "__main__":
    unittest.main()
