"""Tests of the checks before a strategy is deployed (D32), each failure with a fake
strategy-model reply.

Each run first fails twice: the random strategy stagnates after iteration 2 (W = 2), and the
strategy model's reply is checked; one that fails is rejected, saved with its error, and the
random strategy keeps running.
"""

import unittest
from dataclasses import replace

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply, toy_problem
from test_loop import BETTER, RAISES, toy_reply
from toy_runs import ToyRunTest

# The two failures that make the random strategy stagnate, and a third iteration
STAGNATING = [RAISES, toy_reply("raise ValueError('none either')"), toy_reply("return 3")]


def strategy_with_select(body: str) -> str:
    """Return a strategy whose select runs body, its lines indented as written."""
    lines = "".join(f"        {line}\n" for line in body.splitlines())
    return (
        "import time\n"
        "class EvolvedSearchStrategy:\n"
        "    def __init__(self, rng):\n        self.calls = 0\n"
        "    def observe(self, child):\n        pass\n"
        f"    def select(self, view):\n        self.calls += 1\n{lines}"
    )


class DeploymentCheckTest(ToyRunTest):
    def rejection_of(self, reply: str) -> dict[str, object]:
        """Run with this strategy-model reply, and return the line of its rejected strategy."""
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, select_timeout=0.5))
        # The same reply to the request and to both repair messages (D34)
        self.run_toy(FakeLLM(STAGNATING), 3, FakeLLM([reply] * 3), problem)
        line = self.strategy_lines()[1]
        self.assertEqual((line["number"], line["status"]), (1, "rejected"))
        self.assertIn("strategy 0 keeps running", self.console.getvalue())
        return line

    def test_a_reply_without_its_analysis(self) -> None:
        reply = strategy_reply(GREEDY_STRATEGY).replace("<ANALYSIS>", "").replace("</ANALYSIS>", "")
        self.assertIn("no <ANALYSIS> section", str(self.rejection_of(reply)["error"]))

    def test_a_direction_over_its_cap(self) -> None:
        line = self.rejection_of(strategy_reply(GREEDY_STRATEGY, direction="x" * 1501))
        self.assertEqual(
            line["error"], "the direction has 1501 characters, more than its cap of 1500"
        )

    def test_code_over_its_length_limit(self) -> None:
        """Saved with its code, though it never ran."""
        code = GREEDY_STRATEGY + "#" * 20_000 + "\n"
        line = self.rejection_of(strategy_reply(code))
        self.assertIn("more than the limit of 20000", str(line["error"]))
        self.assertEqual(line["code"], code)

    def test_code_without_the_class(self) -> None:
        line = self.rejection_of(strategy_reply("class Nothing:\n    pass\n"))
        self.assertIn("no class named EvolvedSearchStrategy", str(line["error"]))

    def test_a_class_without_select(self) -> None:
        code = GREEDY_STRATEGY.split("    def select")[0]
        self.assertIn("has no method select", str(self.rejection_of(strategy_reply(code))["error"]))

    def test_an_invalid_answer_in_the_trial(self) -> None:
        code = strategy_with_select("return Selection('unknown', 'free', ())")
        line = self.rejection_of(strategy_reply(code))
        self.assertIn("the parent 'unknown' is not a working solution", str(line["error"]))

    def test_a_strategy_too_slow_in_the_trial(self) -> None:
        """Its third trial call runs over the time limit."""
        body = (
            "if self.calls == 3:\n"
            "    time.sleep(30)\n"
            "return Selection(view.working()[0].id, 'free', ())"
        )
        line = self.rejection_of(strategy_reply(strategy_with_select(body)))
        self.assertIn("select ran over its time limit of 0.5 s", str(line["error"]))

    def test_the_same_parent_in_every_trial_call_is_logged_not_rejected(self) -> None:
        """With two working solutions, the greedy strategy always picks the better one."""
        solution_model = FakeLLM([BETTER, RAISES, toy_reply("raise ValueError('again')"), BETTER])
        self.run_toy(solution_model, 4, FakeLLM([strategy_reply(GREEDY_STRATEGY)]))
        printed = self.console.getvalue()
        self.assertIn("strategy 1 picked the same parent in all 5 calls of its trial", printed)
        self.assertIn("strategy 1 deployed", printed)


if __name__ == "__main__":
    unittest.main()
