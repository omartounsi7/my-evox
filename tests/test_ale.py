"""Tests of an ALE-Bench-Lite problem's evaluator in its container (D3): skydiscover's evaluator
scores ALE-Agent's solution of ahc025 on its 50 public cases, judged by ALE-Bench in containers
of its own. And of the compiler C++ programs pass before they are evaluated (D33).

Skipped unless Docker runs and ALE-Bench's C++20 judge image is on this machine (see
problems/ale/README.md). The first run builds the evaluator's image, and ALE-Bench fetches the
problem's data and builds its tools: several minutes. Each evaluation then takes about a minute.
"""

import unittest
import uuid
from dataclasses import replace
from pathlib import Path

from docker_check import docker_is_available, image_exists
from fakes import FakeLLM, toy_problem
from toy_runs import ToyRunTest

from my_evox.containers import ContainerRunner, CppCompiler, remove_run_containers
from my_evox.evaluator import Evaluator
from my_evox.problem import EvaluationSettings, Problem
from my_evox.records import Result, Status

AHC025 = Path(__file__).parent.parent / "problems" / "ale" / "ahc025"
# The image ALE-Bench judges C++20 programs in, under the name it looks for
JUDGE_IMAGE = "ale-bench:cpp20-202301"
# A program that does not compile
BROKEN_PROGRAM = "int main() { return undefined_name; }\n"
# The solution model's replies in the end-to-end run, SEARCH/REPLACE changes to ahc025's
# program: a shorter search, a change that does not compile, and a fixed seed
SHORTER_SEARCH = (
    "<DESCRIPTION>Searches for 1.8 s.</DESCRIPTION>\n"
    "<<<<<<< SEARCH\nstd::chrono::milliseconds time_limit_ms(1850); \n\n"
    "// Global problem parameters and query counter/cache\n=======\n"
    "std::chrono::milliseconds time_limit_ms(1800);\n\n"
    "// Global problem parameters and query counter/cache\n>>>>>>> REPLACE\n"
)
UNDECLARED_NAME = (
    "<DESCRIPTION>Counts its queries from an unknown value.</DESCRIPTION>\n"
    "<<<<<<< SEARCH\nint queries_made = 0;\n=======\nint queries_made = undefined_name;\n"
    ">>>>>>> REPLACE\n"
)
FIXED_SEED = (
    "<DESCRIPTION>Seeds its generator with 7 first.</DESCRIPTION>\n"
    "<<<<<<< SEARCH\nstd::mt19937 rng_engine;\n=======\nstd::mt19937 rng_engine(7);\n"
    ">>>>>>> REPLACE\n"
)


def check_judged(test: unittest.TestCase, result: Result) -> None:
    """Check that the judge accepted one of ALE-Agent's ahc025 programs on every public case,
    or, this machine being slower than AtCoder's judges (problems/ale/README.md), that it only
    missed a time limit: such a program fails about 1 case in 120 here."""
    if result.status is Status.INVALID:
        test.assertIn("the judge's result is TIME_LIMIT_EXCEEDED", result.error or "")
        return
    test.assertEqual(result.status, Status.OK, result.error)
    test.assertEqual(result.artifacts["judge_result"], "ACCEPTED")
    test.assertLess(result.score or 0.0, 0.0)


def ale_is_available() -> bool:
    """Return True if Docker runs and ALE-Bench's judge image is on this machine."""
    return docker_is_available() and image_exists(JUDGE_IMAGE)


@unittest.skipUnless(ale_is_available(), f"Docker or the image {JUDGE_IMAGE} is not available")
class AleEvaluatorTest(unittest.TestCase):
    """ahc025's evaluator, in its container, shared by the tests of this class."""

    runner: ContainerRunner
    evaluator: Evaluator

    @classmethod
    def setUpClass(cls) -> None:
        evaluation = EvaluationSettings(timeout=10_000, starts_containers=True)
        problem = replace(
            toy_problem(),
            initial_program=AHC025 / "initial_program.cpp",
            evaluator_folder=AHC025 / "evaluator",
            evaluation=evaluation,
        )
        cls.runner = ContainerRunner.start(problem, f"test-{uuid.uuid4().hex}")
        cls.evaluator = Evaluator(cls.runner)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.runner.close()

    def test_ale_agents_solution_is_accepted_on_the_50_public_cases(self) -> None:
        """ahc025's lower absolute scores are better: the score is minus their mean."""
        code = (AHC025 / "initial_program.cpp").read_text(encoding="utf-8")
        check_judged(self, self.evaluator.evaluate(code))

    def test_a_program_that_does_not_compile_is_invalid(self) -> None:
        result = self.evaluator.evaluate(BROKEN_PROGRAM)
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("the judge's result is COMPILATION_ERROR", result.error or "")

    def test_the_runner_of_a_cpp_problem_compiles_programs(self) -> None:
        """So that the checks reject it before its evaluation (D33)."""
        error = self.evaluator.compile_error(BROKEN_PROGRAM) or ""
        self.assertIn("'undefined_name' was not declared in this scope", error)


@unittest.skipUnless(ale_is_available(), f"Docker or the image {JUDGE_IMAGE} is not available")
class CppCompilerTest(unittest.TestCase):
    """The compiler's container, shared by the tests of this class."""

    run_id: str
    compiler: CppCompiler

    @classmethod
    def setUpClass(cls) -> None:
        cls.run_id = f"test-{uuid.uuid4().hex}"
        cls.compiler = CppCompiler.start(cls.run_id)

    @classmethod
    def tearDownClass(cls) -> None:
        remove_run_containers(cls.run_id)

    def test_ale_agents_program_compiles_its_markers_removed(self) -> None:
        code = (AHC025 / "initial_program.cpp").read_text(encoding="utf-8")
        self.assertIsNone(self.compiler.error(code))

    def test_the_compilers_errors_say_what_is_wrong(self) -> None:
        error = self.compiler.error(BROKEN_PROGRAM) or ""
        self.assertIn("<stdin>:1:21: error: 'undefined_name' was not declared", error)

    def test_a_program_is_linked_too(self) -> None:
        """A program without main compiles, but does not link."""
        error = self.compiler.error("int helper() { return 1; }\n") or ""
        self.assertIn("undefined reference to `main'", error)


@unittest.skipUnless(ale_is_available(), f"Docker or the image {JUDGE_IMAGE} is not available")
class AleRunTest(ToyRunTest):
    def test_a_run_of_three_iterations_on_ahc025(self) -> None:
        """With its problem file, its evaluator and compiler in their containers, and fake
        models: a child judged on the 50 cases, one rejected by the compiler, and its
        selection's second attempt, judged. W is 10, so that no strategy is judged."""
        loaded = Problem.load(
            AHC025 / "problem.yaml", AHC025 / "initial_program.cpp", AHC025 / "evaluator"
        )
        problem = replace(
            loaded,
            strategies=replace(loaded.strategies, window=10),
            prompt=replace(loaded.prompt, operator_texts="generic"),
        )
        solution_model = FakeLLM([SHORTER_SEARCH, UNDECLARED_NAME, FIXED_SEED])
        with ContainerRunner.start(problem, f"test-{uuid.uuid4().hex}") as runner:
            store = self.run_toy(solution_model, 3, problem=problem, evaluator=Evaluator(runner))
        initial, shorter, undeclared, seeded = store.all()
        self.assertEqual(initial.result.status, Status.OK, initial.result.error)
        for solution in (shorter, seeded):
            check_judged(self, solution.result)
        self.assertIn("time_limit_ms(1800);", shorter.code)
        self.assertEqual(undeclared.result.status, Status.REJECTED)
        self.assertIn("does not compile", undeclared.result.error or "")
        self.assertIn("'undefined_name' was not declared", undeclared.result.error or "")
        self.assertEqual(seeded.parent_id, undeclared.parent_id)
        best = (self.output / "best_program.cpp").read_text(encoding="utf-8")
        self.assertTrue(best.startswith("// "))
        self.assertIn("int main()", solution_model.prompts[0].system + best)
        self.assertIn("C++20, compiled with GCC 12", solution_model.prompts[0].system)


if __name__ == "__main__":
    unittest.main()
