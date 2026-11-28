"""Tests of strategies in Docker (D10): the worker's container and its isolation, and a whole run
whose strategies run in containers.

Skipped when Docker is not available. The first run builds the strategy image, Python alone,
which takes a minute.
"""

import contextlib
import io
import tempfile
import unittest
import uuid
from pathlib import Path

from docker_check import docker_is_available
from fakes import (
    GREEDY_STRATEGY,
    FakeLLM,
    solution_with_score,
    strategy_reply,
    toy_evaluator,
    toy_problem,
    view_of,
)
from test_loop import BETTER, EVEN_BETTER, RAISES

from my_evox.containers import DockerWorkers, run_containers
from my_evox.llm import Ensemble
from my_evox.loop import run
from my_evox.store import Store
from my_evox.strategy_handle import StrategyHandle, StrategyLimits
from my_evox.strategy_loader import StrategyError

LIMITS = StrategyLimits(select=10.0, observe=5.0, replay=30.0)


def strategy_trying(action: str) -> str:
    """Return a strategy whose select first runs action, a line of code, then picks the first
    working solution."""
    return (
        "import os, socket\n"
        "class EvolvedSearchStrategy:\n"
        "    def __init__(self, rng):\n        pass\n"
        "    def observe(self, child):\n        pass\n"
        f"    def select(self, view):\n        {action}\n"
        "        return Selection(view.working()[0].id, 'free', ())\n"
    )


@unittest.skipUnless(docker_is_available(), "Docker is not available")
class StrategyContainerTest(unittest.TestCase):
    """A strategy's worker in its container."""

    def setUp(self) -> None:
        self.run_id = f"test-{uuid.uuid4().hex}"
        self.workers = DockerWorkers.start(self.run_id)
        self.addCleanup(self.workers.close)
        self.store = Store()
        self.store.add(solution_with_score(0.4))

    def started(self, code: str) -> StrategyHandle:
        """Return a started handle of code's strategy in a container, with the store replayed."""
        handle = StrategyHandle(self.workers, code, "1:1", LIMITS)
        self.addCleanup(handle.close)
        handle.start()
        handle.replay(self.store.all())
        return handle

    def test_a_strategy_selects_in_its_container(self) -> None:
        handle = self.started(GREEDY_STRATEGY)
        self.assertEqual(handle.select(view_of(self.store)).parent_id, self.store.all()[0].id)
        self.assertEqual(len(run_containers(self.run_id)), 1)

    def test_no_network(self) -> None:
        handle = self.started(strategy_trying("socket.create_connection(('1.1.1.1', 53), 2)"))
        with self.assertRaisesRegex(StrategyError, "select raised OSError"):
            handle.select(view_of(self.store))

    def test_no_host_files_and_nothing_to_write_but_tmp(self) -> None:
        """The container holds no file of this repository but the package, read-only."""
        handle = self.started(strategy_trying("assert not os.path.exists('/app/tests')"))
        handle.select(view_of(self.store))
        writer = self.started(strategy_trying("open('/app/my_evox/new.py', 'w')"))
        with self.assertRaisesRegex(StrategyError, "Read-only file system"):
            writer.select(view_of(self.store))
        tmp_writer = self.started(strategy_trying("open('/tmp/scratch.txt', 'w').write('ok')"))
        tmp_writer.select(view_of(self.store))

    def test_a_strategy_importing_numpy_fails_to_load(self) -> None:
        """The image holds Python's standard library only."""
        with self.assertRaisesRegex(StrategyError, "No module named 'numpy'"):
            self.started("import numpy\n" + GREEDY_STRATEGY)

    def test_closing_the_worker_removes_its_container(self) -> None:
        handle = self.started(GREEDY_STRATEGY)
        handle.close()
        self.assertEqual(run_containers(self.run_id), [])


@unittest.skipUnless(docker_is_available(), "Docker is not available")
class RunInDockerTest(unittest.TestCase):
    def test_the_end_to_end_run_with_strategies_in_containers(self) -> None:
        """As the end-to-end test: the random strategy stagnates after iteration 3, and the
        greedy strategy, written in its place, chooses iteration 4; no container is left."""
        run_id = f"test-{uuid.uuid4().hex}"
        workers = DockerWorkers.start(run_id)
        self.addCleanup(workers.close)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        problem = toy_problem()
        solution_model = Ensemble([FakeLLM([BETTER, RAISES, RAISES, EVEN_BETTER])])
        strategy_model = Ensemble([FakeLLM([strategy_reply(GREEDY_STRATEGY)])])
        with contextlib.redirect_stdout(io.StringIO()) as console:
            store = run(
                problem,
                solution_model,
                strategy_model,
                toy_evaluator(problem),
                4,
                Path(folder.name) / "run",
                seed=1,
                run_id=run_id,
                workers=workers,
            )
        better, last = store.all()[1], store.all()[4]
        self.assertEqual((last.parent_id, last.change), (better.id, "refine"))
        self.assertIn("strategy 1 deployed", console.getvalue())
        self.assertEqual(run_containers(run_id), [])


if __name__ == "__main__":
    unittest.main()
