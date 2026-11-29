"""Tests of refusing to continue a changed problem (my-evolve's ME-D50): a changed initial
program, evaluator or problem stops the run, naming what changed; a changed llm section does
not."""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fakes import TOY, FakeLLM
from test_loop import BETTER, EVEN_BETTER
from toy_runs import ToyRunTest

from my_evox.fingerprints import changed_parts, fingerprints
from my_evox.loop import RunError
from my_evox.problem import Problem


class FingerprintTest(ToyRunTest):
    def setUp(self) -> None:
        super().setUp()
        # A copy of the toy problem's files, which the tests change
        self.toy = Path(self.enterContext(tempfile.TemporaryDirectory())) / "toy"
        shutil.copytree(TOY, self.toy)

    def problem(self) -> Problem:
        """Return the toy problem, as its copied files now describe it."""
        evaluator = self.toy / "evaluator"
        return Problem.load(self.toy / "problem.yaml", self.toy / "initial_program.py", evaluator)

    def continue_run(self) -> None:
        """Run one iteration, then continue the run to two with the problem as it then is."""
        self.run_toy(FakeLLM([BETTER]), iterations=1, problem=self.problem())

    def test_run_json_holds_the_fingerprints(self) -> None:
        self.continue_run()
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(info["fingerprints"], fingerprints(self.problem()))

    def test_a_changed_evaluator_stops_the_run_saying_so(self) -> None:
        self.continue_run()
        evaluator = self.toy / "evaluator" / "evaluator.py"
        evaluator.write_text(evaluator.read_text(encoding="utf-8") + "\n# changed\n", "utf-8")
        with self.assertRaisesRegex(RunError, "the evaluator folder \\(and so its image\\)"):
            self.run_toy(FakeLLM([EVEN_BETTER]), iterations=2, problem=self.problem())
        # Nothing of the refused session was written.
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(len(info["sessions"]), 1)

    def test_a_changed_initial_program_or_problem_stops_it_too(self) -> None:
        before = fingerprints(self.problem())
        self.assertEqual(changed_parts(before, fingerprints(self.problem())), [])
        initial = self.toy / "initial_program.py"
        initial.write_text(initial.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        described = replace(self.problem(), description="Another problem.")
        changed = changed_parts(before, fingerprints(described))
        self.assertEqual(
            changed, ["the initial program", "the problem file (its llm section aside)"]
        )

    def test_a_changed_llm_section_does_not(self) -> None:
        self.continue_run()
        problem = self.problem()
        changed_llm = replace(problem, llm=replace(problem.llm, max_failures_in_a_row=7))
        self.run_toy(FakeLLM([EVEN_BETTER]), iterations=2, problem=changed_llm)
        self.assertIn("Continuing the run: 1 of 2 iterations done", self.console.getvalue())

    def test_a_run_without_fingerprints_cannot_be_continued(self) -> None:
        self.continue_run()
        path = self.output / "run.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        del info["fingerprints"]
        path.write_text(json.dumps(info), encoding="utf-8")
        with self.assertRaisesRegex(RunError, "saved no fingerprints"):
            self.run_toy(FakeLLM([EVEN_BETTER]), iterations=2, problem=self.problem())


if __name__ == "__main__":
    unittest.main()
