"""Tests of continuing a run (D42): the same command and folder finish an interrupted run as if
it had not stopped, a larger --iterations extends it, the active strategy and its stagnation
state survive, an unfinished iteration is done again, and a folder in use is refused."""

import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fakes import GREEDY_STRATEGY, FakeLLM, strategy_reply, toy_problem
from test_errors import numbered_replies
from test_interrupts import CtrlCLLM
from test_loop import BETTER, EVEN_BETTER, RAISES, toy_reply
from test_workers import history_rows
from toy_runs import ToyRunTest

from my_evox.languages import line_comment
from my_evox.loop import RunError
from my_evox.problem import Problem
from my_evox.run_folder import RunFolder, load_strategies

# A failure after RAISES, different from it so that it is not a duplicate
RAISES_AGAIN = toy_reply("raise ValueError('none either')")
# A strategy that defines no class: it fails its checks
BROKEN = strategy_reply("class Nothing:\n    pass\n")


def failures(count: int) -> list[str | Exception]:
    """Return count replies, each a different failing program."""
    return [toy_reply(f"raise ValueError('failure {number}')") for number in range(count)]


class ContinueTest(ToyRunTest):
    def iteration_lines(self) -> list[str]:
        """Return the console's iteration lines, in order."""
        return re.findall(r"^iteration \d+/\d+: .*$", self.console.getvalue(), re.MULTILINE)

    def sessions(self) -> list[dict[str, object]]:
        """Return run.json's sessions."""
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        sessions: list[dict[str, object]] = info["sessions"]
        return sessions

    def test_the_same_command_finishes_an_interrupted_run_as_if_it_had_not_stopped(self) -> None:
        """A record, Ctrl+C, then two failures, a new strategy and its record: the iteration
        lines, scores of strategies included, are those of the run made at once."""
        strategy_reply_ = strategy_reply(GREEDY_STRATEGY)
        replies = [BETTER, RAISES, RAISES_AGAIN, EVEN_BETTER]
        self.run_toy(FakeLLM(replies), iterations=4, strategy_model=FakeLLM([strategy_reply_]))
        at_once = self.iteration_lines()

        self.output = Path(self.enterContext(tempfile.TemporaryDirectory())) / "continued"
        self.console.truncate(0)
        self.console.seek(0)
        self.run_toy(CtrlCLLM([BETTER], presses=1, delay=0.5), iterations=4)
        self.assertIn("1 of 4 iterations done (stopped by Ctrl+C)", self.console.getvalue())
        rest = FakeLLM([RAISES, RAISES_AGAIN, EVEN_BETTER])
        self.run_toy(rest, iterations=4, strategy_model=FakeLLM([strategy_reply_]))
        self.assertEqual(self.iteration_lines(), at_once)
        self.assertIn("Continuing the run: 1 of 4 iterations done", self.console.getvalue())
        ends = [session["end"] for session in self.sessions()]
        self.assertEqual(ends, ["stopped by Ctrl+C", "completed"])
        self.assertEqual([row["iteration"] for row in history_rows(self.output)], list("1234"))

    def test_a_larger_iterations_extends_it_keeping_its_w(self) -> None:
        """W is 10% of the first session's 10 iterations: 1, not the 3 of 30 in all. Every
        child sets a record, so that no strategy stagnates."""
        toy = toy_problem()
        strategies = replace(toy.strategies, window=None, warm_up=None)
        problem = replace(toy, strategies=strategies)
        better = [toy_reply(f"return {number}") for number in range(2, 32)]
        self.run_toy(FakeLLM(better[:10]), iterations=10, problem=problem)
        self.run_toy(FakeLLM(better[10:]), iterations=30, problem=problem)
        self.assertEqual(len(history_rows(self.output)), 30)
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual((info["window"], info["warm_up"]), (1, 1))
        system = info["sessions"][1]["system_messages"]["strategy"]
        self.assertIn("A new strategy is judged once it has 1 children.", system)

    def test_other_models_than_the_last_sessions_are_warned_of(self) -> None:
        """As when a run of the experiments is continued without experiments/gpt5.yaml; the
        same models are not."""
        replies = [toy_reply(f"return {number}") for number in range(2, 6)]
        self.run_toy(FakeLLM(replies[:2]), iterations=2)
        self.run_toy(FakeLLM(replies[2:3]), iterations=3)
        self.assertNotIn("Warning: the models", self.console.getvalue())
        self.run_toy(FakeLLM(replies[3:], name="other-model"), iterations=4)
        expected = "Warning: the models are not the last session's (solution: fake-model -> other"
        self.assertIn(expected, self.console.getvalue())

    def test_the_active_strategy_survives(self) -> None:
        """Strategy 1, deployed in the first session, chooses the second's iterations."""
        model = FakeLLM([BETTER, RAISES, RAISES_AGAIN, EVEN_BETTER])
        self.run_toy(model, iterations=4, strategy_model=FakeLLM([strategy_reply(GREEDY_STRATEGY)]))
        greedy = load_strategies(self.output)[-1]
        self.run_toy(FakeLLM([toy_reply("return 9")]), iterations=5)
        last = self.store_children()[-1]
        self.assertEqual((last["iteration"], last["strategy_id"]), (5, greedy.id))
        self.assertEqual(last["change"], "refine")
        entry = load_strategies(self.output)[-1]
        self.assertEqual((entry.id, len(entry.children)), (greedy.id, 2))

    def store_children(self) -> list[dict[str, object]]:
        """Return programs.jsonl's lines, the initial program left out."""
        lines = (self.output / "programs.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines[1:]]

    def test_a_strategy_in_another_trial_is_not_judged_before_its_end(self) -> None:
        """W = 3: strategy 0 stagnates after iteration 3, its replacement fails three times,
        and it gets another trial, of which the first session leaves it one child. Continued
        to 6 iterations, it is not judged after iteration 5, with two children of its trial:
        the strategy model, which has no reply, is never asked."""
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, window=3))
        self.run_toy(FakeLLM(failures(4)), 4, FakeLLM([BROKEN] * 3), problem)
        self.assertIn("strategy 0 keeps running for another trial", self.console.getvalue())
        strategy_model = FakeLLM([])
        self.run_toy(FakeLLM(failures(6)[4:]), 6, strategy_model, problem)
        self.assertEqual(strategy_model.prompts, [])
        self.assertEqual(len(history_rows(self.output)), 6)
        self.assertEqual(load_strategies(self.output)[0].trial_start, 3)

    def test_a_child_without_its_history_row_is_done_again(self) -> None:
        """A crash between storing the child and writing its row: it is dropped, and its
        iteration done again under its number."""
        self.run_toy(FakeLLM(numbered_replies(3)), iterations=3, problem=self.patient())
        history = self.output / "history.csv"
        lines = history.read_text(encoding="utf-8").splitlines(keepends=True)
        history.write_text("".join(lines[:-1]), encoding="utf-8")
        self.run_toy(FakeLLM([toy_reply("return 9")]), iterations=3, problem=self.patient())
        self.assertIn("1 children of unfinished iterations dropped", self.console.getvalue())
        self.assertEqual([row["iteration"] for row in history_rows(self.output)], list("123"))
        children = self.store_children()
        self.assertEqual([child["iteration"] for child in children], [1, 2, 3])
        self.assertIn("return 9", str(children[-1]["code"]))

    def patient(self) -> Problem:
        """Return the toy problem with W = 50: no strategy stagnates."""
        toy = toy_problem()
        return replace(toy, strategies=replace(toy.strategies, window=50))

    def test_a_last_line_cut_off_by_a_crash_is_dropped(self) -> None:
        self.run_toy(FakeLLM(numbered_replies(2)), iterations=2, problem=self.patient())
        with (self.output / "programs.jsonl").open("a", encoding="utf-8") as file:
            file.write('{"id": "cut')
        with (self.output / "history.csv").open("a", encoding="utf-8") as file:
            file.write("3,3,abc,o")
        self.run_toy(FakeLLM([toy_reply("return 9")]), iterations=3, problem=self.patient())
        self.assertEqual(len(history_rows(self.output)), 3)
        self.assertEqual(len(self.store_children()), 3)

    def test_a_folder_run_by_another_process_is_refused(self) -> None:
        problem = toy_problem()
        other = RunFolder(self.output, ".py", line_comment(problem.language))
        other.lock()
        self.addCleanup(other.unlock)
        with self.assertRaisesRegex(RunError, "is in use"):
            self.run_toy(FakeLLM([BETTER]), iterations=1)

    def test_the_run_keeps_its_seed(self) -> None:
        self.run_toy(FakeLLM([BETTER]), iterations=1, seed=5)
        self.run_toy(FakeLLM([EVEN_BETTER]), iterations=2, seed=6)
        self.assertIn("The run keeps its seed, 5: --seed 6 is ignored", self.console.getvalue())
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(info["seed"], 5)

    def test_a_folder_with_solutions_but_no_run_json_cannot_be_continued(self) -> None:
        self.run_toy(FakeLLM([BETTER]), iterations=1)
        (self.output / "run.json").unlink()
        with self.assertRaisesRegex(RunError, "no run.json"):
            self.run_toy(FakeLLM([EVEN_BETTER]), iterations=2)


if __name__ == "__main__":
    unittest.main()
