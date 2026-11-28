"""Tests of repairing a strategy (D34): a strategy that fails its checks is sent back in the same
conversation, with the error, up to three attempts in all.

Each run first fails twice: the random strategy stagnates after iteration 2 (W = 2), and the
strategy model is asked for strategy 1.
"""

import unittest

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply
from test_deployment_checks import STAGNATING
from toy_runs import ToyRunTest

from my_evox.llm import LLMError

BROKEN = strategy_reply("class Nothing:\n    pass\n")
REPAIR = (
    "Your strategy failed: the code defines no class named EvolvedSearchStrategy. "
    "Reply again in the same format."
)


class RepairTest(ToyRunTest):
    def run_with(self, *replies: str | Exception) -> FakeLLM:
        """Run three iterations with these strategy-model replies; return the strategy model."""
        strategy_model = FakeLLM(list(replies))
        self.run_toy(FakeLLM(STAGNATING), 3, strategy_model)
        return strategy_model

    def attempts(self) -> list[tuple[int, str, int]]:
        """Return the number, status and attempt of every line of strategies.jsonl."""
        return [(line["number"], line["status"], line["attempt"]) for line in self.strategy_lines()]

    def test_a_strategy_fixed_at_its_second_attempt(self) -> None:
        """The repair continues the conversation: the request and the broken reply come first."""
        model = self.run_with(BROKEN, strategy_reply(GREEDY_STRATEGY))
        first, second = model.prompts
        self.assertEqual(second.earlier, ((first.user, BROKEN),))
        self.assertEqual(second.user, REPAIR)
        self.assertEqual(second.system, first.system)
        self.assertIn((1, "rejected", 1), self.attempts())
        self.assertIn((1, "active", 2), self.attempts())
        self.assertIn("asking for a repair (attempt 2 of 3)", self.console.getvalue())
        self.assertIn("strategy 1 deployed", self.console.getvalue())

    def test_three_failures_and_the_stagnated_strategy_keeps_running(self) -> None:
        model = self.run_with(BROKEN, BROKEN, BROKEN)
        third = model.prompts[2]
        self.assertEqual([user for user, _ in third.earlier], [model.prompts[0].user, REPAIR])
        rejected = [attempt for number, status, attempt in self.attempts() if status == "rejected"]
        self.assertEqual(rejected, [1, 2, 3])
        printed = self.console.getvalue()
        self.assertIn("no attempt left of 3", printed)
        self.assertIn("strategy 0 keeps running for another trial", printed)

    def test_a_failed_call_counts_as_an_attempt(self) -> None:
        """It has no reply to repair: the same request follows (D39)."""
        model = self.run_with(LLMError("fake-model: down"), strategy_reply(GREEDY_STRATEGY))
        self.assertEqual(model.prompts[0], model.prompts[1])
        lines = self.strategy_lines()
        self.assertEqual((lines[1]["status"], lines[1]["error"]), ("rejected", "fake-model: down"))
        self.assertIn((1, "active", 2), self.attempts())


if __name__ == "__main__":
    unittest.main()
