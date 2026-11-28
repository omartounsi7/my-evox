"""Tests of the run folder's strategy files (D41): strategies.jsonl and the readable copies."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from my_evox.records import StrategyRecord, new_id
from my_evox.run_folder import RunFolder, load_strategies


def strategy(
    number: int, code: str | None = "class EvolvedSearchStrategy: ...\n"
) -> StrategyRecord:
    """Return strategy number, just deployed, with this code."""
    return StrategyRecord(new_id(), number, "active", code, "A direction.", "An analysis.")


class RunFolderTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "run"
        self.folder = RunFolder(self.path, ".py")

    def test_the_last_line_of_each_strategy_wins(self) -> None:
        """In the order of the strategies' first lines."""
        first, second = strategy(0), strategy(1)
        retired = replace(first, status="retired", reason="stagnated", score=0.25)
        for record in [first, second, retired]:
            self.folder.save_strategy(record)
        self.assertEqual(load_strategies(self.path), [retired, second])

    def test_a_readable_copy_is_written_once_by_number_and_attempt(self) -> None:
        self.folder.save_strategy(strategy(3, "first = 1\n"))
        self.folder.save_strategy(strategy(3, "another = 2\n"))
        self.folder.save_strategy(replace(strategy(3, "repaired = 3\n"), attempt=2))
        copies = self.path / "strategies"
        self.assertEqual((copies / "strategy_0003.py").read_text(encoding="utf-8"), "first = 1\n")
        repaired = (copies / "strategy_0003_attempt2.py").read_text(encoding="utf-8")
        self.assertEqual(repaired, "repaired = 3\n")

    def test_a_strategy_without_code_has_no_copy(self) -> None:
        self.folder.save_strategy(strategy(4, code=None))
        self.assertFalse((self.path / "strategies").exists())


if __name__ == "__main__":
    unittest.main()
