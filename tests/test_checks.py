"""Tests of the checks before evaluation (D33): the evolve blocks, and the code outside them put
back (my-evolve's tests, adapted)."""

import unittest
from pathlib import Path

from my_evox.checks import MarkerError, Rejected, check_child, split_evolve_blocks, with_fixed_code
from my_evox.languages import PYTHON, fingerprint

PROBLEMS = Path(__file__).parent.parent / "problems"
INITIAL_PROGRAMS = {
    name: (PROBLEMS / name / "initial_program.py").read_text(encoding="utf-8")
    for name in ("circle_packing", "min_max_min_dist_3")
}
START = "# EVOLVE-BLOCK-START"
END = "# EVOLVE-BLOCK-END"

# A small program with two blocks, and code before, between and after them
TWO_BLOCKS = f"""import math

{START}
def a():
    return 1
{END}

def middle():
    return 2

    {START}
def b():
    return 3
    {END}

if __name__ == "__main__":
    print(a())
"""


def fixed(child: str, initial: str = TWO_BLOCKS) -> str:
    """Return a Python child with the initial program's code outside its blocks."""
    return with_fixed_code(child, initial, PYTHON)


class SplitTest(unittest.TestCase):
    def test_the_segments_and_blocks(self) -> None:
        """One outside segment more than blocks; marker lines belong to the outside."""
        outside, blocks = split_evolve_blocks(TWO_BLOCKS, PYTHON)
        self.assertEqual(len(outside), 3)
        self.assertEqual(blocks[0], ["def a():", "    return 1"])
        self.assertEqual(outside[0][-1], START)
        self.assertEqual(outside[1][0], END)
        self.assertEqual(outside[1][-1], f"    {START}")

    def test_the_initial_programs_split(self) -> None:
        """Both math problems' initial programs have one block."""
        for name, code in INITIAL_PROGRAMS.items():
            with self.subTest(name=name):
                self.assertEqual(len(split_evolve_blocks(code, PYTHON)[1]), 1)

    def test_broken_markers(self) -> None:
        """Each way of breaking the markers is reported."""
        for code, error in [
            (f"{START}\n{START}\n{END}\n", "inside an evolve block"),
            (f"{END}\n", "without a # EVOLVE-BLOCK-START before it"),
            (f"{START}\nx = 1\n", "without a # EVOLVE-BLOCK-END after it"),
            ("x = 1\n", "no evolve block"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(MarkerError, error):
                split_evolve_blocks(code, PYTHON)


class WithFixedCodeTest(unittest.TestCase):
    def test_the_blocks_go_into_the_initial_programs_fixed_code(self) -> None:
        """The child's blocks are kept, and everything outside them is the initial program's."""
        child = (
            TWO_BLOCKS.replace("    return 1", "    return 10")
            .replace("    return 3", "    return 30")
            .replace("    return 2", "    return 20")
            .replace("import math", "import os")
        )
        expected = TWO_BLOCKS.replace("    return 1", "    return 10").replace(
            "    return 3", "    return 30"
        )
        self.assertEqual(fixed(child), expected)

    def test_a_reply_that_stops_at_the_last_marker(self) -> None:
        """What the initial program has after its last block comes back."""
        code = INITIAL_PROGRAMS["circle_packing"]
        cut = code[: code.index(END) + len(END)] + "\n"
        child = cut.replace("n = 26", "n = 26  # still 26")
        self.assertEqual(fixed(child, code), code.replace("n = 26", "n = 26  # still 26"))

    def test_unchanged_programs_stay_the_same(self) -> None:
        for name, code in {**INITIAL_PROGRAMS, "two blocks": TWO_BLOCKS}.items():
            with self.subTest(name=name):
                self.assertEqual(fixed(code, code), code)

    def test_broken_markers_and_another_number_of_blocks_are_rejected(self) -> None:
        """Every change that breaks the markers is a rejection, with what broke."""
        for child, reason in [
            ("def a():\n    return 1\n", "no evolve block"),
            (TWO_BLOCKS.replace(f"{START}\ndef a():", "def a():"), "without a"),
            (TWO_BLOCKS.replace(START, "# EVOLVE-BLOCK START"), "without a"),
            (TWO_BLOCKS.replace(f"{END}\n\ndef middle", f"{START}\n\ndef middle"), "inside an"),
            (TWO_BLOCKS + f"{START}\nx = 1\n{END}\n", "expected 2 evolve block.s., found 3"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(Rejected, reason):
                fixed(child)

    def test_an_initial_program_without_blocks_is_a_marker_error(self) -> None:
        with self.assertRaisesRegex(MarkerError, "no evolve block"):
            fixed(TWO_BLOCKS, "x = 1\n")


def checked(
    child: str,
    entry_functions: tuple[str, ...] = ("a", "middle"),
    known_fingerprints: dict[str, str] | None = None,
) -> str:
    """Return a Python child of TWO_BLOCKS as it is evaluated, if it passes the checks."""
    return check_child(child, TWO_BLOCKS, PYTHON, entry_functions, known_fingerprints or {})


class CheckChildTest(unittest.TestCase):
    def test_a_good_child_comes_back_fixed(self) -> None:
        child = TWO_BLOCKS.replace("    return 1", "    return 10") + "print('added')\n"
        self.assertEqual(checked(child), TWO_BLOCKS.replace("    return 1", "    return 10"))

    def test_each_rejection_with_its_reason(self) -> None:
        for child, reason in [
            ("", "no code in the reply"),
            ("  \n", "no code in the reply"),
            ("def a():\n    return 1\n", "the evolve-block markers were changed: no evolve block"),
            (TWO_BLOCKS.replace("def a():", "def a(:"), "does not compile: .*line 4"),
            (TWO_BLOCKS.replace("def a():\n    return 1", "a = lambda: 1"), "function a\\(\\)"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(Rejected, reason):
                checked(child)

    def test_the_checks_come_in_order(self) -> None:
        """A program that fails several checks gets the reason of the first."""
        no_markers_and_no_function = "def b(:\n    return 1\n"
        with self.assertRaisesRegex(Rejected, "evolve-block markers"):
            checked(no_markers_and_no_function)

    def test_entry_functions_must_be_at_the_top_level(self) -> None:
        """A function of that name inside a class does not count."""
        in_a_class = "class K:\n    def a(self):\n        return 1"
        with self.assertRaisesRegex(Rejected, "must define the function a\\(\\) at its top level"):
            checked(TWO_BLOCKS.replace("def a():\n    return 1", in_a_class))

    def test_the_initial_programs_pass_against_themselves(self) -> None:
        """With the entry functions their problem files name."""
        entry_functions = {
            "circle_packing": ("run_packing", "construct_packing"),
            "min_max_min_dist_3": ("min_max_dist_dim3_14",),
        }
        for name, code in INITIAL_PROGRAMS.items():
            with self.subTest(name=name):
                self.assertEqual(check_child(code, code, PYTHON, entry_functions[name], {}), code)


class DuplicateTest(unittest.TestCase):
    def test_comments_and_spacing_leave_a_fingerprint_unchanged(self) -> None:
        commented = TWO_BLOCKS.replace("def a():", "# the first\n\ndef a():  # really")
        self.assertEqual(fingerprint(commented, PYTHON), fingerprint(TWO_BLOCKS, PYTHON))
        changed = TWO_BLOCKS.replace("return 1", "return 2")
        self.assertNotEqual(fingerprint(changed, PYTHON), fingerprint(TWO_BLOCKS, PYTHON))

    def test_code_that_does_not_parse_has_no_fingerprint(self) -> None:
        self.assertIsNone(fingerprint("def a(:\n", PYTHON))

    def test_a_known_program_is_rejected_with_the_short_id_of_the_first(self) -> None:
        """The same program with a comment added is no new program."""
        known = {fingerprint(TWO_BLOCKS, PYTHON) or "": "0123456789abcdef"}
        with self.assertRaisesRegex(Rejected, "^same program as 01234567$"):
            checked(TWO_BLOCKS.replace("def a():", "def a():  # new"), known_fingerprints=known)

    def test_the_duplicate_check_comes_last(self) -> None:
        known = {fingerprint(TWO_BLOCKS, PYTHON) or "": "0123456789abcdef"}
        with self.assertRaisesRegex(Rejected, "function z"):
            checked(TWO_BLOCKS, entry_functions=("z",), known_fingerprints=known)


if __name__ == "__main__":
    unittest.main()
