"""A base for the tests that make whole runs on the toy problem, with fake models and local
strategy workers."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fakes import TOY, FakeLLM, toy_evaluator, toy_problem

from my_evox.evaluator import Evaluator
from my_evox.llm import Ensemble
from my_evox.loop import RunOptions, run
from my_evox.problem import Problem
from my_evox.store import Store
from my_evox.strategy_handle import LocalWorkers


class ToyRunTest(unittest.TestCase):
    """Each test gets a fresh run folder, and keeps what its runs print in self.console."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "run"
        # What the runs print, kept here rather than shown
        self.console = io.StringIO()

    def run_toy(
        self,
        solution_model: FakeLLM | Ensemble,
        iterations: int,
        strategy_model: FakeLLM | None = None,
        problem: Problem | None = None,
        verbose: bool = False,
        workers: int = 1,
        evaluator: Evaluator | None = None,
        seed: int = 1,
        target_score: float | None = None,
        patience: int | None = None,
    ) -> Store:
        """Run the toy problem (W = 2) with fake models, keeping what it prints in self.console.

        A fake model is the only one of its role; an ensemble is used as it is. Without a
        strategy model, the run must never ask for a strategy: the fake one given has no reply
        to give.
        """
        # The toy problem file is copied only when the run uses the problem it describes
        problem_file = TOY / "problem.yaml" if problem is None else None
        problem = problem or toy_problem()
        options = RunOptions(
            iterations,
            self.output,
            seed,
            "test-run",
            verbose,
            workers=workers,
            target_score=target_score,
            patience=patience,
            problem_file=problem_file,
        )
        if isinstance(solution_model, FakeLLM):
            solution_model = Ensemble([solution_model])
        strategy_models = Ensemble([strategy_model or FakeLLM([])])
        with contextlib.redirect_stdout(self.console):
            evaluator = evaluator or toy_evaluator(problem)
            return run(problem, solution_model, strategy_models, evaluator, LocalWorkers(), options)

    def strategy_lines(self) -> list[dict[str, Any]]:
        """Return the lines of strategies.jsonl, in order."""
        text = (self.output / "strategies.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def status_lines(self) -> list[dict[str, Any]]:
        """Return the lines of strategies.jsonl where a strategy's status changes, in order:
        each strategy's first line, and each with a status other than its line before. The
        lines written after each child, which only update a strategy's scores, are left out."""
        status_of: dict[str, str] = {}
        changes = []
        for line in self.strategy_lines():
            if status_of.get(line["id"]) != line["status"]:
                changes.append(line)
            status_of[line["id"]] = line["status"]
        return changes
