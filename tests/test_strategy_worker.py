"""Tests of the strategy worker, driven through its pipes by a StrategyHandle (D10)."""

import unittest

from fakes import GREEDY_STRATEGY, solution_with_score, view_of

from my_evox.store import Store
from my_evox.strategies import Selection
from my_evox.strategy_handle import LocalWorkers, StrategyHandle, StrategyLimits
from my_evox.strategy_loader import StrategyError

# Short limits, so that the tests of time limits stay quick
LIMITS = StrategyLimits(select=2.0, observe=2.0, replay=10.0)

# A strategy that remembers what it observed, prints as it goes, and picks the first working
# solution it saw
RECORDING_STRATEGY = """\
class EvolvedSearchStrategy:
    def __init__(self, rng):
        self.seen = []

    def observe(self, child):
        print("observed", child.id)
        self.seen.append(child.id)

    def select(self, view):
        working = {solution.id for solution in view.working()}
        first = next(solution_id for solution_id in self.seen if solution_id in working)
        return Selection(first, "diverge", ())
"""


def strategy_code(select_body: str, observe_body: str = "pass") -> str:
    """Return a strategy's code whose select and observe run the bodies given."""
    return (
        "import os, time\n"
        "class EvolvedSearchStrategy:\n"
        "    def __init__(self, rng):\n        pass\n"
        f"    def observe(self, child):\n        {observe_body}\n"
        f"    def select(self, view):\n        {select_body}\n"
    )


class WorkerTest(unittest.TestCase):
    def setUp(self) -> None:
        # A failed solution, then two working ones
        self.store = Store()
        for score in (None, 0.3, 0.9):
            self.store.add(solution_with_score(score))

    def started(self, code: str, limits: StrategyLimits = LIMITS) -> StrategyHandle:
        """Return a started handle of code's strategy, closed when the test ends."""
        handle = StrategyHandle(LocalWorkers(), code, "1:1", limits)
        self.addCleanup(handle.close)
        handle.start()
        return handle

    def test_load_observe_and_select(self) -> None:
        """The worker selects from the children it observed, whatever the strategy prints."""
        handle = self.started(RECORDING_STRATEGY)
        handle.replay(self.store.all())
        first_working = self.store.all()[1]
        self.assertEqual(handle.select(view_of(self.store)), Selection(first_working.id, "diverge"))

    def test_a_strategy_that_does_not_load(self) -> None:
        with self.assertRaisesRegex(StrategyError, "no class named EvolvedSearchStrategy"):
            self.started("class Nothing:\n    pass\n")

    def test_an_exception_comes_back_with_its_traceback(self) -> None:
        handle = self.started(strategy_code("return 1 / 0"))
        with self.assertRaises(StrategyError) as raised:
            handle.select(view_of(self.store))
        message = str(raised.exception)
        self.assertIn('File "<strategy>", line 8, in select\n    return 1 / 0', message)
        self.assertNotIn("strategy_loader.py", message)
        self.assertTrue(message.endswith("select raised ZeroDivisionError: division by zero"))
        # The worker is still running, and answers the next call
        handle.observe(self.store.all()[0])

    def test_a_call_over_its_time_limit_kills_the_worker(self) -> None:
        limits = StrategyLimits(select=0.5, observe=2.0, replay=10.0)
        handle = self.started(strategy_code("time.sleep(30)"), limits)
        with self.assertRaisesRegex(StrategyError, "select ran over its time limit of 0.5 s"):
            handle.select(view_of(self.store))
        with self.assertRaisesRegex(StrategyError, "worker is not running"):
            handle.select(view_of(self.store))

    def test_the_replay_has_a_limit_of_its_own(self) -> None:
        limits = StrategyLimits(select=2.0, observe=2.0, replay=0.6)
        handle = self.started(strategy_code("pass", observe_body="time.sleep(0.4)"), limits)
        with self.assertRaisesRegex(StrategyError, r"the replay \(limited to 0.6 s in all\)"):
            handle.replay(self.store.all())

    def test_a_worker_that_crashes_says_so_with_what_it_printed(self) -> None:
        crash = "import sys; print('about to go', file=sys.stderr); os._exit(3)"
        handle = self.started(strategy_code(crash))
        with self.assertRaisesRegex(
            StrategyError, "ended during select .exit code 3.: about to go"
        ):
            handle.select(view_of(self.store))

    def test_the_run_checks_the_selection_against_its_own_view(self) -> None:
        """A selection the worker found valid is refused if the run's view lacks its parent."""
        handle = self.started(GREEDY_STRATEGY)
        handle.replay(self.store.all())
        only_the_weaker = Store()
        only_the_weaker.add(self.store.all()[1])
        with self.assertRaisesRegex(StrategyError, "is not a working solution"):
            handle.select(view_of(only_the_weaker))


if __name__ == "__main__":
    unittest.main()
