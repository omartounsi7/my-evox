"""Tests of D4's ablations as settings of the problem file: directions evolved (the default),
static or none, each setting's prompts exactly. score_clipping, the third, is the judge's
(test_judge)."""

import unittest
from dataclasses import replace

from fakes import GREEDY_STRATEGY, FakeLLM, toy_problem
from test_continue import RAISES_AGAIN
from test_loop import BETTER, EVEN_BETTER, RAISES, toy_reply
from toy_runs import ToyRunTest

from my_evox import solution_prompt, strategy_prompt
from my_evox.loop import RunError
from my_evox.operators import GENERIC_TEXTS
from my_evox.problem import NO_DIRECTION, STATIC, Problem, StrategySettings
from my_evox.run_folder import load_strategies

# A strategy reply without a direction, as the ablations ask for
UNDIRECTED_REPLY = (
    "<ANALYSIS>\nThe best solution returns the largest number so far.\n</ANALYSIS>\n"
    f"```python\n{GREEDY_STRATEGY}```"
)
# The static direction the strategy model writes at the start
STATIC_DIRECTION = "Return ever larger numbers."
STATIC_REPLY = f"<DIRECTION>\n{STATIC_DIRECTION}\n</DIRECTION>"
# What a strategy writes when it writes no direction, and the reply's format then
WHAT_YOU_WRITE = """\
# What you write
1. A short analysis of the run: what has worked, what has not, what could work. Claim only
   what the numbers shown support. End it with how your strategy differs from the strategy
   you revise, and why.
2. The class EvolvedSearchStrategy, with three methods:"""
REPLY_FORMAT = """\
# Reply format
<ANALYSIS>
...
</ANALYSIS>
```python
the complete class
```"""


def with_directions(directions: str) -> Problem:
    """Return the toy problem with this setting of directions."""
    toy = toy_problem()
    return replace(toy, strategies=replace(toy.strategies, directions=directions))


def strategy_system(directions: str) -> str:
    """Return the strategy prompt's system message with this setting, W = 5."""
    settings = StrategySettings(window=5, directions=directions)
    return strategy_prompt.system_message(settings, GENERIC_TEXTS)


class NoDirectionTest(ToyRunTest):
    def test_the_solution_prompt_never_mentions_one(self) -> None:
        system = solution_prompt.system_message(with_directions(NO_DIRECTION))
        self.assertNotIn("irection", system)
        self.assertTrue(system.startswith(solution_prompt.ROLE_WITHOUT_DIRECTION + "\n\n"))
        guidance = (
            "# How to use the guidance\n- The change size says how far to move from the "
            "parent: a free change, a small\n  refinement of the same approach, or a different "
            "approach.\n\n# Rules"
        )
        self.assertIn(guidance, system)

    def test_the_strategy_prompt_asks_for_none(self) -> None:
        system = strategy_system(NO_DIRECTION)
        self.assertNotIn("irection", system)
        self.assertIn(WHAT_YOU_WRITE, system)
        self.assertTrue(system.endswith(REPLY_FORMAT))
        self.assertIn("in this order: the inspirations with their scores, results and\n", system)
        self.assertIn("and how big a change it asks\nfor.\n\n# How the search works", system)

    def test_a_run_without_directions(self) -> None:
        """Strategy 1, written without a direction, is deployed; no prompt shows one."""
        solution_model = FakeLLM([BETTER, RAISES, RAISES_AGAIN, EVEN_BETTER])
        strategy_model = FakeLLM([UNDIRECTED_REPLY])
        problem = with_directions(NO_DIRECTION)
        self.run_toy(solution_model, 4, strategy_model, problem)
        greedy = load_strategies(self.output)[-1]
        self.assertEqual((greedy.number, greedy.status, greedy.direction), (1, "active", None))
        for prompt in solution_model.prompts:
            self.assertNotIn("irection", prompt.system + prompt.user)
        user = strategy_model.prompts[0].user
        self.assertNotIn("Direction:", user)
        self.assertTrue(user.endswith("# Task\nAnalyse the run, then write a new strategy class."))


class StaticDirectionTest(ToyRunTest):
    def test_the_strategy_prompt_says_the_run_has_one(self) -> None:
        system = strategy_system(STATIC)
        intro = (
            "The solution LLM also gets one direction for the whole run, written at its "
            "start:\nstrategies write none."
        )
        self.assertIn(intro, system)
        self.assertIn("in this order: the run's direction, the inspirations with their\n", system)
        self.assertIn(WHAT_YOU_WRITE, system)
        self.assertTrue(system.endswith(REPLY_FORMAT))

    def test_the_prompt_writing_it_from_the_problem_alone(self) -> None:
        prompt = strategy_prompt.static_direction_prompt("Return a large number.", 1500)
        self.assertIn("You write one direction for the whole search", prompt.system)
        self.assertIn("- Write it in at most 1500 characters.", prompt.system)
        self.assertTrue(prompt.system.endswith("# Reply format\n<DIRECTION>\n...\n</DIRECTION>"))
        expected = (
            "# Problem\nReturn a large number.\nHigher scores are better.\n\n"
            "# Task\nWrite the direction."
        )
        self.assertEqual(prompt.user, expected)

    def test_a_run_with_one_direction_shown_in_every_solution_prompt(self) -> None:
        """Written before the first iteration, saved, and reused when the run continues;
        strategy 1 writes none."""
        solution_model = FakeLLM([BETTER, RAISES, RAISES_AGAIN, EVEN_BETTER])
        strategy_model = FakeLLM([STATIC_REPLY, UNDIRECTED_REPLY])
        problem = with_directions(STATIC)
        self.run_toy(solution_model, 4, strategy_model, problem)
        heading = f"# Direction of the search\n{STATIC_DIRECTION}\n\n"
        for prompt in solution_model.prompts:
            self.assertTrue(prompt.user.startswith(heading))
        saved = (self.output / "static_direction.txt").read_text(encoding="utf-8")
        self.assertEqual(saved, STATIC_DIRECTION + "\n")
        self.assertIsNone(load_strategies(self.output)[-1].direction)
        more = FakeLLM([toy_reply("return 9")])
        self.run_toy(more, 5, FakeLLM([]), problem)
        self.assertTrue(more.prompts[0].user.startswith(heading))

    def test_a_reply_without_a_direction_stops_the_run(self) -> None:
        with self.assertRaisesRegex(RunError, "the static direction could not be written"):
            self.run_toy(FakeLLM([]), 1, FakeLLM(["No idea."]), with_directions(STATIC))


if __name__ == "__main__":
    unittest.main()
