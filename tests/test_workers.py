"""Tests of iterations in parallel (D9): several in flight, the same draws with one worker and
one seed, and a child finishing after a switch of strategy credited to its strategy."""

import csv
import tempfile
import threading
import time
import unittest
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply, toy_problem
from test_loop import BETTER, EVEN_BETTER, toy_reply
from toy_runs import ToyRunTest

from my_evox.llm import CHECK_PROMPT, Ensemble, LLMReply
from my_evox.prompt import Prompt
from my_evox.run_folder import load_strategies
from my_evox.store import Store


class SlowLLM(FakeLLM):
    """A fake model whose replies take time: each reply waits its delay, in seconds, in the
    order the replies are given. It counts the calls in progress at once."""

    def __init__(self, replies: Sequence[str], delays: Sequence[float]) -> None:
        super().__init__(replies)
        # The delays still to wait, first one first
        self.delays: list[float] = list(delays)
        # Guards the replies, the delays and the counts, which several threads use
        self.lock: threading.Lock = threading.Lock()
        # The calls in progress, and the most there were at once
        self.in_progress: int = 0
        self.most_at_once: int = 0

    def complete(self, prompt: Prompt) -> LLMReply:
        """Return the next reply, once its delay has passed."""
        if prompt == CHECK_PROMPT:
            return super().complete(prompt)
        with self.lock:
            reply = super().complete(prompt)
            delay = self.delays.pop(0)
            self.in_progress += 1
            self.most_at_once = max(self.most_at_once, self.in_progress)
        time.sleep(delay)
        with self.lock:
            self.in_progress -= 1
        return reply


def history_rows(folder: Path) -> list[dict[str, str]]:
    """Return the rows of a run folder's history.csv."""
    with (folder / "history.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class WorkersTest(ToyRunTest):
    def test_several_iterations_in_flight(self) -> None:
        """Two workers: the model is asked twice at once; every iteration is done once."""
        model = SlowLLM([toy_reply(f"return {n}") for n in range(2, 6)], [0.3] * 4)
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, window=50))
        store = self.run_toy(model, iterations=4, problem=problem, workers=2)
        self.assertEqual(model.most_at_once, 2)
        self.assertEqual(len(store.all()), 5)
        rows = history_rows(self.output)
        self.assertEqual(sorted(int(row["iteration"]) for row in rows), [1, 2, 3, 4])
        self.assertEqual([row["completed"] for row in rows], ["1", "2", "3", "4"])

    def test_a_strategys_last_iteration_is_its_highest_not_its_last_to_finish(self) -> None:
        """Milestone 5: iteration 1, the first asked, takes longer than iteration 2."""
        model = SlowLLM([toy_reply("return 2"), toy_reply("return 3")], [0.6, 0.0])
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, window=50))
        store = self.run_toy(model, iterations=2, problem=problem, workers=2)
        self.assertEqual(len(store.all()), 3)
        (entry,) = load_strategies(self.output)
        self.assertEqual((entry.first_iteration, entry.last_iteration), (1, 2))

    def test_one_worker_and_one_seed_repeat_the_same_draws(self) -> None:
        """Two models drawn by weight, and the random strategy's parents and inspirations."""

        def draws() -> tuple[list[tuple[str, str, str, str]], list[int]]:
            models = [
                FakeLLM([toy_reply(f"return {n}") for n in range(2, 9)], name="a"),
                FakeLLM([toy_reply(f"return {n}") for n in range(12, 19)], name="b"),
            ]
            toy = toy_problem()
            problem = replace(toy, strategies=replace(toy.strategies, window=50))
            store = self.run_toy(Ensemble(models), iterations=6, problem=problem)
            return self.drawn(store)

        first = draws()
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory())) / "again"
        self.assertEqual(draws(), first)

    def drawn(self, store: Store) -> tuple[list[tuple[str, str, str, str]], list[int]]:
        """Return what a run drew: each iteration's model, status, score and change size, and
        each child's parent, by its place in the store."""
        rows = history_rows(self.output)
        outcomes = [(row["model"], row["status"], row["score"], row["change"]) for row in rows]
        places = {solution.id: place for place, solution in enumerate(store.all())}
        parents = [places[child.parent_id] for child in store.all()[1:] if child.parent_id]
        return outcomes, parents

    def test_a_child_finishing_after_a_switch_is_credited_to_its_strategy(self) -> None:
        """Two workers, W = 2. The random strategy's first two children fail at once and after
        0.3 s, while its third, started when the first was done, takes a second: strategy 0
        stagnates and strategy 1 is deployed while the third is in flight."""
        replies = [
            toy_reply("raise ValueError('a')"),
            toy_reply("raise ValueError('b')"),
            toy_reply("raise ValueError('late')"),
            BETTER,
            EVEN_BETTER,
        ]
        model = SlowLLM(replies, [0.0, 0.3, 1.0, 0.0, 0.0])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        store = self.run_toy(model, iterations=5, strategy_model=strategy_model, workers=2)
        (late,) = [child for child in store.all() if "late" in (child.result.error or "")]
        random_entry, greedy_entry = load_strategies(self.output)
        self.assertEqual((late.iteration, late.strategy_id), (3, random_entry.id))
        self.assertEqual((random_entry.status, random_entry.reason), ("retired", "stagnated"))
        self.assertIn(late.id, [child["id"] for child in random_entry.children])
        self.assertEqual(len(random_entry.children), 3)
        self.assertEqual(greedy_entry.first_iteration, 4)
        self.assertNotIn(late.id, [child["id"] for child in greedy_entry.children])
        row = [row for row in history_rows(self.output) if row["iteration"] == "3"][0]
        self.assertEqual(row["strategy"], "0")
        self.assertIn("iteration 3/5: failed: ValueError: late", self.console.getvalue())
        printed = self.console.getvalue()
        self.assertLess(printed.index("strategy 1 deployed"), printed.index("iteration 3/5"))


if __name__ == "__main__":
    unittest.main()
