"""Tests of Ctrl+C and SIGTERM (my-evolve's ME-D53, ME-D54): the first Ctrl+C lets the
iterations in flight finish, a second, or SIGTERM, stops at once, and no container of the run is
left after either."""

import _thread
import contextlib
import importlib.util
import io
import json
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest import mock

from docker_check import docker_is_available
from fakes import TOY, FakeLLM, toy_problem
from test_errors import numbered_replies
from test_workers import history_rows
from toy_runs import ToyRunTest

from my_evox.containers import run_containers
from my_evox.llm import CHECK_PROMPT, Ensemble, LLMReply
from my_evox.loop import StopNow, stop_on_sigterm
from my_evox.problem import Problem
from my_evox.prompt import Prompt
from my_evox.run_folder import HistoryRow, RunFolder

# The command line's script
RUN_SCRIPT = Path(__file__).parent.parent / "scripts" / "run.py"


class CtrlCLLM(FakeLLM):
    """A fake model that presses Ctrl+C presses times, 0.5 s apart, 0.2 s into its first call;
    each call takes delay seconds."""

    def __init__(self, replies: Sequence[str | Exception], presses: int, delay: float) -> None:
        super().__init__(replies)
        self.presses: int = presses
        self.delay: float = delay
        # Guards the replies and the first call, which several threads use
        self.lock: threading.Lock = threading.Lock()
        self.called: bool = False

    def complete(self, prompt: Prompt) -> LLMReply:
        """Return the next reply after the delay, pressing Ctrl+C first if this is the first
        call: late enough that every iteration the run starts at once is in flight."""
        if prompt == CHECK_PROMPT:
            return super().complete(prompt)
        with self.lock:
            first, self.called = not self.called, True
        started = time.monotonic()
        if first:
            for press in range(self.presses):
                time.sleep(0.2 if press == 0 else 0.5)
                _thread.interrupt_main()
        time.sleep(max(0.0, self.delay - (time.monotonic() - started)))
        with self.lock:
            return super().complete(prompt)


def patient_problem() -> Problem:
    """Return the toy problem with W = 50, so that no strategy stagnates in these runs."""
    toy = toy_problem()
    return replace(toy, strategies=replace(toy.strategies, window=50))


class InterruptTest(ToyRunTest):
    def session_end(self) -> str:
        """Return how run.json says the session ended."""
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        return str(info["sessions"][-1]["end"])

    def test_the_first_ctrl_c_finishes_the_iterations_in_flight(self) -> None:
        """No new iteration starts; the two in flight finish and are saved; a summary ends it."""
        model = CtrlCLLM(numbered_replies(6), presses=1, delay=1.0)
        store = self.run_toy(model, iterations=6, problem=patient_problem(), workers=2)
        self.assertEqual(sorted(child.iteration for child in store.all()[1:]), [1, 2])
        printed = self.console.getvalue()
        self.assertIn("Ctrl+C: no new iteration starts; the 2 in progress finish", printed)
        self.assertIn("Run finished: 2 of 6 iterations done (stopped by Ctrl+C).", printed)
        self.assertEqual(self.session_end(), "stopped by Ctrl+C")
        # Ctrl+C is Python's own again once the run is over.
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_a_ctrl_c_while_an_iteration_is_saved_lets_it_finish(self) -> None:
        """Ctrl+C arriving in the middle of the main thread's bookkeeping, not while it waits,
        does not cut the iteration short: it is saved whole, and the run ends."""
        original = RunFolder.save_history

        def interrupted(folder: RunFolder, row: HistoryRow) -> None:
            if row.iteration == 1:
                signal.raise_signal(signal.SIGINT)
            original(folder, row)

        with mock.patch.object(RunFolder, "save_history", interrupted):
            self.run_toy(FakeLLM(numbered_replies(4)), iterations=4, problem=patient_problem())
        self.assertIn("1 of 4 iterations done (stopped by Ctrl+C)", self.console.getvalue())
        self.assertEqual([row["iteration"] for row in history_rows(self.output)], ["1"])

    def test_a_second_ctrl_c_stops_at_once(self) -> None:
        """Even while a call is still waiting: its thread is not waited for."""
        model = CtrlCLLM(numbered_replies(1), presses=2, delay=30.0)
        started = time.monotonic()
        with self.assertRaisesRegex(StopNow, "a second Ctrl"):
            self.run_toy(model, iterations=1, problem=patient_problem())
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertEqual(self.session_end(), "interrupted")
        self.assertIn(
            "Run finished: 0 of 1 iterations done (interrupted).", self.console.getvalue()
        )

    @unittest.skipIf(sys.platform == "win32", "SIGTERM is Linux and macOS only")
    def test_sigterm_stops_at_once(self) -> None:
        model = CtrlCLLM(numbered_replies(1), presses=0, delay=30.0)
        previous = stop_on_sigterm()
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM)).start()
        with self.assertRaisesRegex(StopNow, "SIGTERM"):
            self.run_toy(model, iterations=1, problem=patient_problem())
        self.assertEqual(self.session_end(), "interrupted")


def run_script() -> ModuleType:
    """Return the command line's script, loaded as a module."""
    spec = importlib.util.spec_from_file_location("run_script", RUN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(docker_is_available(), "Docker is not running")
class NoContainerLeftTest(unittest.TestCase):
    """The command line, with the toy problem in Docker and fake models: after either way of
    stopping, no container of the run is left."""

    def run_command(self, model: FakeLLM) -> tuple[int, str]:
        """Run the command line on the toy problem; return its exit code and the run's id."""
        output = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run"
        ensembles = [Ensemble([model]), Ensemble([FakeLLM([])])]
        arguments = [
            str(TOY / "initial_program.py"),
            str(TOY / "evaluator"),
            "--config",
            str(TOY / "problem.yaml"),
            "--iterations",
            "3",
            "--output",
            str(output),
        ]
        with (
            mock.patch.object(Ensemble, "from_settings", side_effect=ensembles),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = run_script().main(arguments)
        run_id = json.loads((output / "run.json").read_text(encoding="utf-8"))["run_id"]
        return code, run_id

    def test_after_a_first_ctrl_c(self) -> None:
        code, run_id = self.run_command(CtrlCLLM(numbered_replies(3), presses=1, delay=1.0))
        self.assertEqual(code, 0)
        self.assertEqual(run_containers(run_id), [])

    def test_after_a_second_ctrl_c(self) -> None:
        code, run_id = self.run_command(CtrlCLLM(numbered_replies(3), presses=2, delay=30.0))
        self.assertEqual(code, 130)
        self.assertEqual(run_containers(run_id), [])


if __name__ == "__main__":
    unittest.main()
