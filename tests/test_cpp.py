"""Tests of C++ solutions (D2): the language, the evolve blocks of skydiscover's C++ programs, the
checks before evaluation with a compiler (D33), the fingerprint (D40), and the solution
prompt's rule (Appendix A). The real compiler, in its container, is tested in test_ale.py."""

import tempfile
import unittest
from pathlib import Path

from fakes import toy_problem

from my_evox.checks import Rejected, check_child, split_evolve_blocks
from my_evox.languages import (
    CPP,
    fingerprint,
    language_of,
    language_rule,
    line_comment,
    parses,
    without_markers,
)
from my_evox.problem import Problem, ProblemError

AHC025 = Path(__file__).parent.parent / "problems" / "ale" / "ahc025"
INITIAL_CODE = (AHC025 / "initial_program.cpp").read_text(encoding="utf-8")
# A small C++ program with one evolve block, marked as skydiscover marks its C++ programs
PROGRAM = """\
#include <iostream>
# EVOLVE-BLOCK-START
int answer() { return 1; }
# EVOLVE-BLOCK-END
int main() { std::cout << answer() << "\\n"; }
"""


def compiles(code: str) -> str | None:
    """A fake compiler: every program compiles."""
    return None


class LanguageTest(unittest.TestCase):
    def test_a_cpp_file_is_cpp_with_line_comments_of_two_slashes(self) -> None:
        """The comment starts the best solutions' headers, which must stay C++."""
        self.assertEqual(language_of(Path("initial_program.cpp")), CPP)
        self.assertEqual(line_comment(CPP), "//")

    def test_cpp_code_is_never_parsed_here(self) -> None:
        """Only compiled, in the checks: here, any code is taken for C++."""
        self.assertTrue(parses("int main( {", CPP))

    def test_the_markers_are_removed_as_skydiscovers_evaluator_removes_them(self) -> None:
        expected = "#include <iostream>\n\nint answer() { return 1; }\n\nint main() { std::cout"
        self.assertTrue(without_markers(PROGRAM).startswith(expected))

    def test_the_prompts_rule_names_the_compiler_and_the_time_limit(self) -> None:
        rule = language_rule(CPP, ("numpy",))
        self.assertIn("C++20, compiled with GCC 12 (g++ -std=gnu++20 -O2)", rule)
        self.assertIn("within the time limit the problem states", rule)


class CppChecksTest(unittest.TestCase):
    def test_ale_agents_program_has_one_evolve_block(self) -> None:
        self.assertEqual(len(split_evolve_blocks(INITIAL_CODE, CPP)[1]), 1)

    def test_the_initial_program_passes_against_itself(self) -> None:
        checked = check_child(INITIAL_CODE, INITIAL_CODE, CPP, (), {}, compiles)
        # The file does not end with a newline; the code evaluated does.
        self.assertEqual(checked, INITIAL_CODE + "\n")

    def test_the_code_outside_the_block_is_put_back(self) -> None:
        child = PROGRAM.replace("return 1", "return 2").replace("int main()", "int  main()")
        fixed = check_child(child, PROGRAM, CPP, (), {}, compiles)
        self.assertEqual(fixed, PROGRAM.replace("return 1", "return 2"))

    def test_the_compilers_errors_are_the_reason(self) -> None:
        def broken(code: str) -> str | None:
            return "<stdin>:3:22: error: 'x' was not declared in this scope"

        with self.assertRaisesRegex(Rejected, "does not compile: <stdin>:3:22: error: 'x'"):
            check_child(PROGRAM, PROGRAM, CPP, (), {}, broken)


class CppFingerprintTest(unittest.TestCase):
    def test_comments_and_spacing_leave_it_unchanged(self) -> None:
        reformatted = (
            "#include <iostream>\n// a comment\n# EVOLVE-BLOCK-START\n"
            "int answer( ) {\n    return 1;  /* one */\n}\n# EVOLVE-BLOCK-END\n"
            'int main() {\n  std::cout<<answer()<<"\\n";\n}\n'
        )
        self.assertEqual(fingerprint(reformatted, CPP), fingerprint(PROGRAM, CPP))

    def test_what_the_program_does_changes_it(self) -> None:
        for change in (("return 1", "return 2"), ('"\\n"', '" \\n"'), ("answer()", "answer2()")):
            with self.subTest(change=change):
                changed = PROGRAM.replace(*change)
                self.assertNotEqual(fingerprint(changed, CPP), fingerprint(PROGRAM, CPP))

    def test_spaces_that_matter_are_kept(self) -> None:
        """Between two words, and between two symbols: "a + +b" is not "a++b"."""
        self.assertNotEqual(fingerprint("int x = a + +b;", CPP), fingerprint("int x = a++b;", CPP))
        self.assertNotEqual(fingerprint("long long x;", CPP), fingerprint("longlong x;", CPP))
        self.assertEqual(fingerprint("x = a + b;", CPP), fingerprint("x=a+b;", CPP))

    def test_comment_signs_inside_strings_are_kept(self) -> None:
        with_slashes = 'auto s = "http://x"; // a comment'
        self.assertNotEqual(fingerprint(with_slashes, CPP), fingerprint('auto s = "http:', CPP))


class CppProblemTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.problem_file = folder / "problem.yaml"
        self.program = folder / "initial_program.cpp"
        self.program.write_text(PROGRAM, encoding="utf-8")
        self.evaluator = Path(__file__).parent / "toy" / "evaluator"

    def load(self, entry_functions: str) -> Problem:
        """Load a C++ problem, the toy's otherwise, with the given entry_functions line."""
        text = (Path(__file__).parent / "toy" / "problem.yaml").read_text(encoding="utf-8")
        lines = [line for line in text.splitlines() if not line.startswith("entry_functions")]
        self.problem_file.write_text("\n".join([*lines, entry_functions]) + "\n", "utf-8")
        return Problem.load(self.problem_file, self.program, self.evaluator)

    def test_a_cpp_problem_names_no_entry_functions(self) -> None:
        problem = self.load("")
        self.assertEqual((problem.language, problem.entry_functions), (CPP, ()))
        with self.assertRaisesRegex(ProblemError, "a C\\+\\+ problem names no entry_functions"):
            self.load("entry_functions: [main]")

    def test_a_python_problem_may_name_none_too(self) -> None:
        self.assertEqual(toy_problem().entry_functions, ("solve",))


class AleProblemsTest(unittest.TestCase):
    def test_every_ale_problem_loads(self) -> None:
        """Each one a C++ problem whose evaluator starts containers, with skydiscover's
        evaluator for it, the same as the others but for the problem's id."""
        folders = sorted(path.parent for path in AHC025.parent.glob("*/problem.yaml"))
        self.assertIn(AHC025, folders)
        template = (AHC025 / "evaluator" / "evaluator.py").read_text(encoding="utf-8")
        for folder in folders:
            with self.subTest(problem=folder.name):
                problem = Problem.load(
                    folder / "problem.yaml",
                    folder / "initial_program.cpp",
                    folder / "evaluator",
                )
                self.assertEqual((problem.name, problem.language), (folder.name, CPP))
                self.assertTrue(problem.evaluation.starts_containers)
                self.assertEqual(problem.entry_functions, ())
                evaluator = (folder / "evaluator" / "evaluator.py").read_text(encoding="utf-8")
                self.assertEqual(evaluator.replace(folder.name, "ahc025"), template)
                self.assertIn("time_limit=", problem.description)


if __name__ == "__main__":
    unittest.main()
