"""The end-to-end test: whole runs on the toy problem, with fake solution and strategy models.

This test grows with every step of the plan.
"""

import json
import math
import random
import re
import unittest
from dataclasses import replace

from fakes import GREEDY_STRATEGY, TOY, FakeLLM, strategy_reply, toy_problem, view_of
from toy_runs import ToyRunTest

from my_evox.llm import Ensemble, LLMError
from my_evox.loop import TRIAL_SELECTS, RunError
from my_evox.problem import Problem
from my_evox.records import Solution, Status
from my_evox.run_folder import load_strategies
from my_evox.strategies import random_strategy_code
from my_evox.strategy_loader import load_strategy, replay_and_check


def toy_reply(body: str, before: str = "") -> str:
    """Return a reply holding a toy program's evolve block, whose solve() runs body."""
    block = f"# EVOLVE-BLOCK-START\ndef solve():\n    {body}\n# EVOLVE-BLOCK-END\n"
    return f"{before}```python\n{block}```"


# What the fake solution model replies: better programs, one that raises, one without code
BETTER = toy_reply("return 5", before="Here is a better one:\n")
EVEN_BETTER = toy_reply("return 7")
RAISES = toy_reply("raise ValueError('no answer')")
NO_CODE = "Sorry, I cannot help with that."

# A strategy that passes its check, then fails at its first real call
TIRED_STRATEGY = f"""\
class EvolvedSearchStrategy:
    def __init__(self, rng):
        self.calls = 0

    def observe(self, child):
        pass

    def select(self, view):
        self.calls += 1
        if self.calls > {TRIAL_SELECTS}:
            raise RuntimeError("too tired")
        return Selection(view.working()[0].id, "free", ())
"""


class LoopTest(ToyRunTest):
    def test_children_are_evaluated_and_stored(self) -> None:
        store = self.run_toy(FakeLLM([BETTER, RAISES, NO_CODE]), iterations=3)
        initial, better, raises, no_code = store.all()
        self.assertEqual(initial.score, 0.1)
        self.assertEqual(better.score, 0.5)
        self.assertIn("ValueError: no answer", raises.result.error or "")
        # A reply without code is taken whole, and has no evolve block: it is rejected
        self.assertEqual(no_code.result.status, Status.REJECTED)
        self.assertIn("markers were changed: no evolve block", no_code.result.error or "")
        self.assertEqual([solution.iteration for solution in store.all()], [0, 1, 2, 3])
        self.assertIs(store.best(), better)

    def test_a_child_keeps_the_initial_programs_code_outside_its_blocks(self) -> None:
        """The code the reply writes outside the evolve block is replaced; a child with broken
        markers is rejected, never evaluated, and shown to the strategy like any child."""
        rewritten = toy_reply("return 5").replace("```python\n", "```python\nimport os\n")
        broken = toy_reply("return 6").replace("# EVOLVE-BLOCK-END\n", "")
        store = self.run_toy(FakeLLM([rewritten, broken]), iterations=2)
        initial, kept, rejected = store.all()
        before_block = initial.code.split("# EVOLVE-BLOCK-START")[0]
        block = "# EVOLVE-BLOCK-START\ndef solve():\n    return 5\n# EVOLVE-BLOCK-END\n"
        self.assertEqual(kept.code, before_block + block)
        self.assertEqual(kept.score, 0.5)
        self.assertEqual((rejected.result.status, rejected.result.duration), (Status.REJECTED, 0))
        self.assertIn("without a # EVOLVE-BLOCK-END after it", rejected.result.error or "")
        # The rejected child keeps the code the reply gave, for the record
        self.assertIn("return 6", rejected.code)
        self.assertIn("iteration 2/2: rejected: the evolve-block markers", self.console.getvalue())

    def test_children_that_do_not_compile_or_lack_an_entry_function_are_rejected(self) -> None:
        no_compile = toy_reply("return (5")
        no_solve = toy_reply("return 5").replace("def solve():", "def answer():")
        store = self.run_toy(FakeLLM([no_compile, no_solve]), iterations=2)
        reasons = [child.result.error or "" for child in store.all()[1:]]
        self.assertIn("the program does not compile: '(' was never closed", reasons[0])
        self.assertIn("must define the function solve() at its top level", reasons[1])

    def test_a_child_identical_to_an_earlier_solution_costs_no_evaluation(self) -> None:
        """A copy of the initial program with a comment added is rejected; every solution's
        fingerprint is saved."""
        code = (TOY / "initial_program.py").read_text(encoding="utf-8")
        copy = "```python\n" + code.replace("return 1.0", "return 1.0  # unchanged") + "```"
        store = self.run_toy(FakeLLM([copy]), iterations=1)
        initial, duplicate = store.all()
        self.assertEqual(duplicate.result.status, Status.REJECTED)
        self.assertEqual(duplicate.result.error, f"same program as {initial.id[:8]}")
        self.assertEqual(duplicate.fingerprint, initial.fingerprint)
        lines = (self.output / "programs.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[0])["fingerprint"], initial.fingerprint)

    def run_with_retries(self, replies: list[str | Exception], iterations: int) -> FakeLLM:
        """Run the toy problem with 3 attempts per selection, and a window too large for any
        stagnation; return the solution model."""
        model = FakeLLM(replies)
        toy = toy_problem()
        strategies = replace(toy.strategies, window=10)
        problem = replace(toy, attempts_per_selection=3, strategies=strategies)
        self.run_toy(model, iterations=iterations, problem=problem)
        return model

    def test_retries_stop_at_the_first_working_child(self) -> None:
        """The retry shows the failed attempt; the next selection starts afresh."""
        model = self.run_with_retries([RAISES, BETTER, EVEN_BETTER], iterations=3)
        first, retry, next_selection = (prompt.user for prompt in model.prompts)
        self.assertNotIn("# Failed attempts", first)
        self.assertIn("# Failed attempts\n## Attempt 1: failed\nError: ", retry)
        self.assertIn("ValueError: no answer\n```python\n", retry)
        self.assertIn("raise ValueError('no answer')", retry.split("# Failed attempts")[1])
        self.assertNotIn("# Failed attempts", next_selection)

    def test_retries_stop_at_the_third_attempt_and_each_is_an_iteration(self) -> None:
        """The second attempt repeats the first: a duplicate, rejected, is a failed attempt too."""
        third = toy_reply("raise ValueError('still none')")
        model = self.run_with_retries([RAISES, RAISES, third, BETTER], iterations=4)
        prompts = [prompt.user for prompt in model.prompts]
        self.assertEqual(len(prompts), 4)
        self.assertIn("## Attempt 2: rejected\nError: same program as ", prompts[2])
        self.assertNotIn("# Failed attempts", prompts[3])
        lines = (self.output / "programs.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["iteration"] for line in lines], [0, 1, 2, 3, 4])

    def test_the_last_iteration_ends_a_selection(self) -> None:
        model = self.run_with_retries([RAISES, RAISES], iterations=2)
        self.assertEqual(len(model.prompts), 2)

    def test_no_retry_after_an_error_or_a_failed_call(self) -> None:
        """An evaluator that breaks (here, the program kills it) is not the program's fault."""
        kills = toy_reply("import os; os._exit(3)")
        down = LLMError("fake-model: down")
        model = self.run_with_retries([kills, BETTER, down, BETTER], iterations=4)
        prompts = [prompt.user for prompt in model.prompts]
        self.assertFalse(any("# Failed attempts" in prompt for prompt in prompts))
        self.assertIn("iteration 1/4: error", self.console.getvalue())

    def test_an_initial_program_without_evolve_blocks_stops_the_run(self) -> None:
        program = self.output.parent / "no_blocks.py"
        program.write_text("def solve():\n    return 1.0\n", encoding="utf-8")
        problem = Problem.load(TOY / "problem.yaml", program, TOY / "evaluator")
        with self.assertRaisesRegex(RunError, "evolve blocks are broken: no evolve block"):
            self.run_toy(FakeLLM([]), iterations=1, problem=problem)

    def test_a_childs_description_is_kept_and_saved(self) -> None:
        """A reply's description stays with its child; a reply without one keeps its code."""
        described = "<DESCRIPTION>Returns five.</DESCRIPTION>\n" + BETTER
        store = self.run_toy(FakeLLM([described, EVEN_BETTER]), iterations=2)
        initial, five, seven = store.all()
        self.assertEqual((initial.description, five.description), (None, "Returns five."))
        self.assertEqual((seven.description, seven.score), (None, 0.7))
        lines = (self.output / "programs.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[1])["description"], "Returns five.")

    def test_diffs_are_applied_to_the_parent(self) -> None:
        """In the diff format, a change applies to the initial program; a change whose SEARCH
        text is not in the parent gives no program, which is not evaluated."""
        toy = toy_problem()
        problem = replace(toy, prompt=replace(toy.prompt, edit_format="diff"))
        applies = "<<<<<<< SEARCH\n    return 1.0\n=======\n    return 5.0\n>>>>>>> REPLACE"
        misses = "<<<<<<< SEARCH\n    return 9.0\n=======\n    return 7.0\n>>>>>>> REPLACE"
        model = FakeLLM([applies, misses])
        store = self.run_toy(model, iterations=2, problem=problem)
        initial, five, missed = store.all()
        self.assertEqual(five.code, initial.code.replace("return 1.0", "return 5.0"))
        self.assertEqual(five.score, 0.5)
        self.assertIsNone(missed.score)
        self.assertIn("change 1 of 1 does not apply", missed.result.error or "")
        self.assertIn("<<<<<<< SEARCH", model.prompts[0].system)

    def test_children_are_tagged_with_their_origins(self) -> None:
        store = self.run_toy(FakeLLM([BETTER]), iterations=1)
        initial, child = store.all()
        self.assertEqual(child.parent_id, initial.id)
        self.assertEqual(child.change, "free")
        self.assertEqual(child.strategy_id, self.status_lines()[0]["id"])
        self.assertIsNone(initial.strategy_id)

    def test_the_first_prompt_shows_the_initial_program(self) -> None:
        model = FakeLLM([BETTER])
        self.run_toy(model, iterations=1)
        self.assertIn("return 1.0", model.prompts[0].user)
        self.assertIn(toy_problem().description.strip(), model.prompts[0].system)
        # The parent's results and the run's best score (D38)
        self.assertIn(
            "best score so far in this run: 0.100000\nResults: validity 1\n", model.prompts[0].user
        )

    def test_a_failed_model_call_skips_the_iteration(self) -> None:
        store = self.run_toy(FakeLLM([LLMError("fake-model: down"), BETTER]), iterations=2)
        self.assertEqual([solution.iteration for solution in store.all()], [0, 2])

    def test_the_run_folder_holds_every_solution_and_the_best(self) -> None:
        store = self.run_toy(FakeLLM([BETTER, RAISES]), iterations=2)
        lines = (self.output / "programs.jsonl").read_text(encoding="utf-8").splitlines()
        saved = [Solution.from_dict(json.loads(line)) for line in lines]
        self.assertEqual(saved, store.all())
        best_program = (self.output / "best_program.py").read_text(encoding="utf-8")
        self.assertEqual(best_program, store.all()[1].code)

    def test_the_status_is_saved_and_shown(self) -> None:
        self.run_toy(FakeLLM([BETTER, RAISES]), iterations=2)
        lines = (self.output / "programs.jsonl").read_text(encoding="utf-8").splitlines()
        statuses = [json.loads(line)["result"]["status"] for line in lines]
        self.assertEqual(statuses, ["ok", "ok", "failed"])
        self.assertIn("iteration 2/2: failed: ValueError: no answer", self.console.getvalue())

    def test_the_console_shows_the_strategy_and_its_score(self) -> None:
        """The record of BETTER (0.5 over 0.1), the strategy's only child: J = w(0.1) * 0.4,
        with w(0.1) = 1 + ln 1.1 (D24)."""
        self.run_toy(FakeLLM([BETTER]), iterations=1)
        expected = "score 0.500000; best 0.500000; strategy 0, J = 0.438124"
        self.assertIn(expected, self.console.getvalue())

    def test_a_stagnated_strategy_is_replaced_and_its_direction_reaches_the_prompts(self) -> None:
        """A record, then two failures: the random strategy stagnates after iteration 3, and
        the greedy strategy written in its place chooses iteration 4."""
        solution_model = FakeLLM([BETTER, RAISES, RAISES, EVEN_BETTER])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        store = self.run_toy(solution_model, iterations=4, strategy_model=strategy_model)
        # The strategy model saw the random strategy's code, which runs as it stands when copied
        shown = strategy_model.prompts[0].user
        self.assertIn(random_strategy_code().rstrip(), shown)
        # The strategy's code follows its champion's
        revised = shown.split("# Strategy to revise", 1)[1].split("# Task")[0]
        current_code = re.findall(r"```python\n(.*?)```", revised, re.DOTALL)[-1]
        copied = load_strategy(current_code, random.Random(1))
        replay_and_check(copied, store, view_of(store))
        prompts = [prompt.user for prompt in solution_model.prompts]
        self.assertFalse(any("Direction" in prompt for prompt in prompts[:3]))
        self.assertTrue(prompts[3].startswith("# Direction of the search\nReturn larger numbers."))
        # The greedy strategy chose the best solution, and asked for a refinement
        better, last = store.all()[1], store.all()[4]
        self.assertEqual((last.parent_id, last.change), (better.id, "refine"))
        lines = self.status_lines()
        statuses = [(line["number"], line["status"]) for line in lines]
        self.assertEqual(statuses, [(0, "active"), (0, "retired"), (1, "active")])
        # The random strategy's record of 0.4, from a best of 0.1, over its three children
        self.assertAlmostEqual(lines[1]["score"], (1 + math.log(1.1)) * 0.4 / math.sqrt(3))
        self.assertEqual(lines[2]["direction"], "Return larger numbers.")
        self.assertEqual(last.strategy_id, lines[2]["id"])
        # Its last line carries its score: 0.7 over 0.5, its one child, deployed at a best of 0.5
        self.assertAlmostEqual(self.strategy_lines()[-1]["score"], (1 + math.log(1.5)) * 0.2)

    def test_each_deployed_strategy_is_an_entry_with_its_champion_and_deployment(self) -> None:
        """The same run: the random strategy chose iterations 1 to 3, its champion the record of
        0.5; the greedy strategy chose iteration 4, written by the run's sixth call."""
        solution_model = FakeLLM([BETTER, RAISES, RAISES, EVEN_BETTER])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        store = self.run_toy(solution_model, iterations=4, strategy_model=strategy_model)
        random_entry, greedy_entry = load_strategies(self.output)
        better = store.all()[1]
        self.assertEqual((random_entry.status, random_entry.reason), ("retired", "stagnated"))
        self.assertEqual(random_entry.champion, {"id": better.id, "score": 0.5, "new_best": True})
        self.assertEqual([child["record"] for child in random_entry.children], [True, False, False])
        self.assertEqual([point[0] for point in random_entry.score_history], [1, 2, 3])
        spans = [
            (entry.first_iteration, entry.last_iteration) for entry in load_strategies(self.output)
        ]
        self.assertEqual(spans, [(1, 3), (4, 4)])
        assert random_entry.start_state and random_entry.end_state
        self.assertEqual(random_entry.start_state["budget_used"], 0.0)
        self.assertEqual(random_entry.end_state["budget_used"], 0.75)
        # Two test requests and three solution calls, then the strategy model's reply
        calls = (self.output / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual((random_entry.call, greedy_entry.call), (None, 6))
        self.assertEqual(json.loads(calls[5])["strategy"], 1)
        copies = self.output / "strategies"
        self.assertEqual((copies / "strategy_0000.py").read_text("utf-8"), random_strategy_code())
        self.assertEqual((copies / "strategy_0001.py").read_text("utf-8"), greedy_entry.code)

    def test_the_first_strategy_revises_the_initial_one_shown_as_it_ended(self) -> None:
        """D27: the initial strategy is the parent of the first strategy written, and the only
        entry; no other strategy is shown."""
        solution_model = FakeLLM([BETTER, RAISES, RAISES, EVEN_BETTER])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(solution_model, iterations=4, strategy_model=strategy_model)
        random_entry, greedy_entry = load_strategies(self.output)
        self.assertEqual(
            (greedy_entry.parent_id, greedy_entry.inspiration_ids), (random_entry.id, ())
        )
        shown = strategy_model.prompts[0].user
        self.assertIn("; iterations: 3; ended: stagnated\n", shown)
        self.assertNotIn("# Other past strategies", shown)

    def test_a_broken_strategy_is_dropped_and_the_old_one_keeps_running(self) -> None:
        """Strategy 1 defines no EvolvedSearchStrategy, in its three attempts: the random
        strategy gets another trial, stagnates again after iteration 4, and strategy 2 takes
        over."""
        solution_model = FakeLLM([RAISES] * 5)
        broken = strategy_reply("class Nothing:\n    pass\n")
        strategy_model = FakeLLM([broken] * 3 + [strategy_reply(GREEDY_STRATEGY)])
        store = self.run_toy(solution_model, iterations=5, strategy_model=strategy_model)
        lines = self.status_lines()
        statuses = [(line["number"], line["status"]) for line in lines]
        rejected = [(1, "rejected")] * 3
        expected = [(0, "active"), *rejected, (0, "retired"), (2, "active")]
        self.assertEqual(statuses, expected)
        self.assertIn("no class named EvolvedSearchStrategy", lines[1]["error"])
        self.assertIn("strategy 0 keeps running", self.console.getvalue())
        children = store.all()[1:]
        random_id, greedy_id = lines[0]["id"], lines[5]["id"]
        self.assertEqual([child.strategy_id for child in children], [random_id] * 4 + [greedy_id])

    def test_every_call_is_saved_with_its_role_failed_ones_included(self) -> None:
        """A record, a failed call, two failures: the random strategy stagnates after
        iteration 4, and the strategy model writes strategy 1 before iteration 5."""
        solution_model = FakeLLM(
            [BETTER, LLMError("fake-model: down"), RAISES, RAISES, BETTER],
            price_input=1.0,
            price_output=2.0,
        )
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(solution_model, iterations=5, strategy_model=strategy_model)
        text = (self.output / "llm_calls.jsonl").read_text(encoding="utf-8")
        calls = [json.loads(line) for line in text.splitlines()]
        kinds = [(call["role"], call["iteration"], call["strategy"]) for call in calls]
        # First the test requests (D39), then the run's calls
        checks = [("solution", 0, None), ("strategy", 0, None)]
        expected = [("solution", i, None) for i in (1, 2, 3, 4)]
        self.assertEqual(kinds, [*checks, *expected, ("strategy", 4, 1), ("solution", 5, None)])
        self.assertEqual(calls[0]["user_message"], "Reply with the word OK.")
        self.assertEqual(calls[3]["error"], "fake-model: down")
        self.assertIsNone(calls[3]["reply"])
        self.assertEqual(calls[6]["reply"], strategy_reply(GREEDY_STRATEGY))
        # Tokens and cost, summed per role: the solution model has prices, the strategy model not
        solution_in = sum(call["input_tokens"] for call in calls if call["role"] == "solution")
        printed = self.console.getvalue()
        self.assertIn(f"solution model: 6 calls, {solution_in} tokens in", printed)
        self.assertIn("strategy model: 2 calls", printed)
        self.assertIn("cost unknown", printed)

    def test_a_failed_test_request_stops_the_run_before_any_iteration(self) -> None:
        """D39: a run without one of its roles is no EvoX run."""
        broken = FakeLLM([], name="broken", check_error=LLMError("broken: unauthorized"))
        with self.assertRaisesRegex(RunError, "strategy model's test request failed: broken"):
            self.run_toy(FakeLLM([BETTER]), iterations=1, strategy_model=broken)
        self.assertFalse((self.output / "programs.jsonl").exists())

    def test_three_failures_in_a_row_of_the_only_model_stop_the_run(self) -> None:
        """Each failed call ends its selection; the fourth call finds no model left."""
        down = LLMError("fake-model: down")
        with self.assertRaisesRegex(RunError, "no solution model is left"):
            self.run_toy(FakeLLM([down, down, down, BETTER]), iterations=5)
        self.assertEqual(self.console.getvalue().count("skipped: fake-model: down"), 3)

    def test_a_failing_model_is_dropped_and_the_other_goes_on(self) -> None:
        """With an alternative in its role, a model failing three times in a row is dropped."""
        down = LLMError("flaky: down")
        flaky = FakeLLM([down] * 3, name="flaky")
        steady = FakeLLM([BETTER] * 20, name="steady")
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, window=50))
        store = self.run_toy(Ensemble([flaky, steady]), iterations=12, problem=problem)
        self.assertEqual(len(flaky.prompts), 3)
        self.assertEqual(len(store.all()), 1 + 12 - 3)

    def test_run_json_holds_the_id_the_seed_and_the_system_messages(self) -> None:
        self.run_toy(FakeLLM([BETTER]), iterations=1)
        info = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual((info["run_id"], info["seed"], info["problem"]), ("test-run", 1, "toy"))
        self.assertEqual(info["models"], {"solution": ["fake-model"], "strategy": ["fake-model"]})
        self.assertIn("# Problem", info["system_messages"]["solution"])
        self.assertIn("EvolvedSearchStrategy", info["system_messages"]["strategy"])

    def test_generated_operator_texts_reach_both_prompts_and_the_run_folder(self) -> None:
        """The strategy model writes the examples before the first iteration; the greedy
        strategy's refine then shows them to the solution model."""
        toy = toy_problem()
        prompt_settings = replace(toy.prompt, operator_texts="generated")
        problem = replace(toy, prompt=prompt_settings, packages=("numpy",))
        examples = (
            "### EXPLORATION\nEXAMPLES OF DIFFERENT approaches:\n- larger constants\n"
            "### EXPLOITATION\nEXAMPLES OF REFINEMENT strategies:\n- one more digit\n"
        )
        solution_model = FakeLLM([BETTER, RAISES, RAISES, EVEN_BETTER])
        strategy_model = FakeLLM([examples, strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(solution_model, 4, strategy_model=strategy_model, problem=problem)
        asked = strategy_model.prompts[0].user
        self.assertIn("```\nnumpy\n```", asked)
        self.assertIn("print(json.dumps(result))", asked)
        refine = "### Examples\nEXAMPLES OF REFINEMENT strategies:\n- one more digit\n"
        self.assertIn(refine, solution_model.prompts[3].user)
        self.assertIn(refine, strategy_model.prompts[1].system)
        saved = json.loads((self.output / "operator_texts.json").read_text(encoding="utf-8"))
        self.assertIn(refine, saved["refine"])
        calls = (self.output / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
        # After the two test requests
        first = json.loads(calls[2])
        self.assertEqual(
            (first["role"], first["iteration"], first["strategy"]), ("strategy", 0, None)
        )

    def test_operator_texts_without_examples_stop_the_run(self) -> None:
        toy = toy_problem()
        problem = replace(toy, prompt=replace(toy.prompt, operator_texts="generated"))
        with self.assertRaisesRegex(RunError, "operator texts could not be written: .*EXPLORATION"):
            self.run_toy(FakeLLM([]), 1, strategy_model=FakeLLM(["No idea."]), problem=problem)

    def test_a_failed_strategy_model_call_is_a_rejection(self) -> None:
        solution_model = FakeLLM([RAISES] * 3)
        strategy_model = FakeLLM([LLMError("fake-model: down")] * 3)
        self.run_toy(solution_model, iterations=3, strategy_model=strategy_model)
        rejected = self.status_lines()[1]
        self.assertEqual((rejected["status"], rejected["code"]), ("rejected", None))
        self.assertEqual(rejected["error"], "fake-model: down")

    def test_a_strategy_failing_while_it_runs_is_stood_in_for(self) -> None:
        """TIRED_STRATEGY passes its check, then raises: the random strategy chooses instead,
        and the child is still credited to the deployed strategy."""
        solution_model = FakeLLM([RAISES, RAISES, BETTER])
        strategy_model = FakeLLM([strategy_reply(TIRED_STRATEGY)])
        store = self.run_toy(solution_model, iterations=3, strategy_model=strategy_model)
        expected = "strategy 1 failed: select raised RuntimeError: too tired"
        self.assertIn(expected, self.console.getvalue())
        self.assertEqual(store.all()[3].strategy_id, self.status_lines()[2]["id"])

    def test_the_view_carries_the_runs_and_the_strategys_facts(self) -> None:
        """After its trial, the strategy reports what it sees before iteration 3: one iteration
        left, two since the last record (none yet); none of its own children, and two more
        without a record to retire it."""
        reporting = (
            "class EvolvedSearchStrategy:\n"
            "    def __init__(self, rng):\n        self.calls = 0\n"
            "    def observe(self, child):\n        pass\n"
            "    def select(self, view):\n"
            "        self.calls += 1\n"
            "        run, mine = view.run, view.strategy\n"
            f"        if self.calls > {TRIAL_SELECTS}:\n"
            "            raise RuntimeError(f'run {run.iteration} {run.iterations_left} '\n"
            "                f'{run.iterations_since_record}; mine {mine.iterations} '\n"
            "                f'{mine.in_warm_up} {mine.children_until_retired}')\n"
            "        return Selection(view.working()[0].id, 'free', ())\n"
        )
        solution_model = FakeLLM([RAISES, RAISES, BETTER])
        strategy_model = FakeLLM([strategy_reply(reporting)])
        self.run_toy(solution_model, iterations=3, strategy_model=strategy_model)
        self.assertIn("RuntimeError: run 3 1 2; mine 0 True 2", self.console.getvalue())

    def test_the_problem_file_chooses_the_initial_strategy(self) -> None:
        """The weighted built-in starts the run, as strategy 0, and the strategy model is shown
        its code when it replaces it; the random strategy still stands in for failures."""
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, initial_strategy="weighted"))
        solution_model = FakeLLM([RAISES, toy_reply("raise ValueError('none either')"), BETTER])
        strategy_model = FakeLLM([strategy_reply(GREEDY_STRATEGY)])
        self.run_toy(solution_model, 3, strategy_model=strategy_model, problem=problem)
        first = self.status_lines()[0]
        self.assertEqual(first["number"], 0)
        self.assertIn("The weighted strategy", first["code"])
        self.assertIn("The weighted strategy", strategy_model.prompts[0].user)

    def test_no_strategy_is_written_when_fewer_iterations_remain_than_its_warm_up(self) -> None:
        """D25: with a warm-up of 2, the stagnation after iteration 2 of 3 asks nothing of the
        strategy model, whose fake has no reply; the random strategy runs to the end."""
        toy = toy_problem()
        problem = replace(toy, strategies=replace(toy.strategies, warm_up=2))
        solution_model = FakeLLM([RAISES, toy_reply("raise ValueError('again')"), BETTER])
        store = self.run_toy(solution_model, iterations=3, problem=problem)
        self.assertNotIn("stagnated", self.console.getvalue())
        self.assertEqual(len(store.all()), 4)

    def test_no_strategy_is_written_after_the_last_iteration(self) -> None:
        """Stagnation at the last iteration asks nothing of the strategy model."""
        self.run_toy(FakeLLM([BETTER, RAISES, RAISES]), iterations=3)
        self.assertNotIn("stagnated", self.console.getvalue())

    def test_a_folder_holding_a_run_is_refused(self) -> None:
        self.run_toy(FakeLLM([BETTER]), iterations=1)
        with self.assertRaises(FileExistsError):
            self.run_toy(FakeLLM([BETTER]), iterations=1)

    def test_an_initial_program_without_a_score_stops_the_run(self) -> None:
        broken = self.output.parent / "broken.py"
        code = "# EVOLVE-BLOCK-START\ndef solve():\n    return 'nothing'\n# EVOLVE-BLOCK-END\n"
        broken.write_text(code, encoding="utf-8")
        problem = Problem.load(TOY / "problem.yaml", broken, TOY / "evaluator")
        with self.assertRaisesRegex(RunError, "not a number"):
            self.run_toy(FakeLLM([]), iterations=1, problem=problem)


if __name__ == "__main__":
    unittest.main()
