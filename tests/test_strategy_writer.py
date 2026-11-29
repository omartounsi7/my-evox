"""Tests of the strategy writer: reading the strategy model's reply."""

import unittest

from fakes import GREEDY_STRATEGY, strategy_reply

from my_evox.strategy_loader import StrategyError
from my_evox.strategy_writer import parse_strategy_reply


class ParseTest(unittest.TestCase):
    def test_the_three_parts(self) -> None:
        reply = parse_strategy_reply(strategy_reply(GREEDY_STRATEGY))
        self.assertEqual(reply.analysis, "The best solution returns the largest number so far.")
        self.assertEqual(reply.direction, "Return larger numbers.")
        self.assertEqual(reply.code, GREEDY_STRATEGY)

    def test_tags_in_any_case(self) -> None:
        text = strategy_reply(GREEDY_STRATEGY).replace("DIRECTION", "Direction")
        self.assertEqual(parse_strategy_reply(text).direction, "Return larger numbers.")

    def test_code_in_the_analysis_is_not_the_strategy(self) -> None:
        text = strategy_reply(GREEDY_STRATEGY).replace(
            "so far.", "so far:\n```python\nreturn 5\n```"
        )
        self.assertEqual(parse_strategy_reply(text).code, GREEDY_STRATEGY)

    def test_without_a_direction(self) -> None:
        """D4's ablations: the analysis, then the code."""
        reply = strategy_reply(GREEDY_STRATEGY)
        without = reply.split("<DIRECTION>")[0] + "```python" + reply.split("```python")[1]
        parsed = parse_strategy_reply(without, with_direction=False)
        self.assertEqual((parsed.direction, parsed.code), (None, GREEDY_STRATEGY))
        with self.assertRaisesRegex(StrategyError, "no code block after its <ANALYSIS>"):
            parse_strategy_reply(reply.split("```python")[0], with_direction=False)

    def test_a_missing_part_is_named(self) -> None:
        full = strategy_reply(GREEDY_STRATEGY)
        without_analysis = full.replace("<ANALYSIS>", "").replace("</ANALYSIS>", "")
        without_direction = full.replace("<DIRECTION>", "")
        without_code = full.split("```python")[0]
        cases = {
            "ANALYSIS": without_analysis,
            "DIRECTION": without_direction,
            "no code block": without_code,
        }
        for part, text in cases.items():
            with self.subTest(part=part):
                with self.assertRaisesRegex(StrategyError, part):
                    parse_strategy_reply(text)


if __name__ == "__main__":
    unittest.main()
