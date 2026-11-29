"""Tests of the report (D43): it runs on the run folder of a whole toy run, marks each
strategy's deployment, tables the strategies, and leaves the run folder as it was."""

import contextlib
import importlib.util
import io
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply
from test_continue import RAISES_AGAIN
from test_loop import BETTER, EVEN_BETTER, RAISES
from toy_runs import ToyRunTest

from my_evox.report import ReportError, write_report

# The command line's script
REPORT_SCRIPT = Path(__file__).parent.parent / "scripts" / "report.py"


class ReportTest(ToyRunTest):
    def setUp(self) -> None:
        """A record, two failures, a new strategy and its record."""
        super().setUp()
        solution_model = FakeLLM([BETTER, RAISES, RAISES_AGAIN, EVEN_BETTER])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(solution_model, iterations=4, strategy_model=strategy_model)

    def test_the_progress_plot_marks_each_deployment_with_its_gain_and_score(self) -> None:
        progress, _ = write_report(self.output)
        svg = progress.read_text(encoding="utf-8")
        root = ElementTree.fromstring(svg)
        texts = [element.text for element in root.iter("{http://www.w3.org/2000/svg}text")]
        # The random strategy's record of 0.4; the greedy one's of 0.2
        self.assertIn("0: +0.4, J 0.253", texts)
        self.assertIn("1: +0.2, J 0.281", texts)
        self.assertIn("toy: progress", texts)
        circles = list(root.iter("{http://www.w3.org/2000/svg}circle"))
        self.assertEqual(len(circles), 2)

    def test_the_table_of_strategies(self) -> None:
        _, table = write_report(self.output)
        markdown = table.read_text(encoding="utf-8")
        self.assertIn("2 strategies deployed; 0 attempts rejected by their checks.", markdown)
        self.assertIn(
            "| Strategy | Iterations | Ended | Records | free | refine | diverge | J | Direction |",
            markdown,
        )
        self.assertIn(
            "| 0 | 1 to 3 (3 children) | stagnated | 1 | 3 | 0 | 0 | 0.252951 | none |", markdown
        )
        self.assertIn("| 1 | 4 to 4 (1 children) | still active | 1 | 0 | 1 | 0 |", markdown)
        self.assertIn("### Strategy 1\n\nReturn larger numbers.", markdown)

    def test_a_run_in_progress_is_reported_on_as_it_is(self) -> None:
        """A last line being written is left out, and left in the file."""
        programs = self.output / "programs.jsonl"
        with programs.open("a", encoding="utf-8") as file:
            file.write('{"id": "being written')
        before = programs.read_text(encoding="utf-8")
        write_report(self.output)
        self.assertEqual(programs.read_text(encoding="utf-8"), before)

    def test_the_command_line(self) -> None:
        spec = importlib.util.spec_from_file_location("report_script", REPORT_SCRIPT)
        assert spec is not None and spec.loader is not None
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(script.main([str(self.output)]), 0)
        self.assertIn("2 files written in", printed.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(script.main([str(self.output / "strategies")]), 1)

    def test_a_folder_that_is_no_run_folder(self) -> None:
        with self.assertRaisesRegex(ReportError, "no run.json"):
            write_report(self.output / "strategies")


if __name__ == "__main__":
    unittest.main()
