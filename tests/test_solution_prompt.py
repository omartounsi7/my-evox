"""Tests of the solution prompt of Appendix A: its exact text, and its budget."""

import unittest
from dataclasses import replace

from fakes import toy_problem

from my_evox import solution_prompt
from my_evox.operators import FREE_TEXT, GENERIC_TEXTS
from my_evox.problem import Problem
from my_evox.records import Result, Solution, Status


def solution(code: str, result: Result, description: str | None = None) -> Solution:
    """Return a solution with this code, result and description."""
    return Solution(f"id-{result.score}", code, result, None, 1, None, "free", description)


def problem_with(edit_format: str = "rewrite", max_chars: int = 60_000) -> Problem:
    """Return the toy problem with a short description, one package, results cut to 20
    characters, and the given edit format and budget."""
    toy = toy_problem()
    prompt = replace(toy.prompt, edit_format=edit_format, max_result_chars=20, max_chars=max_chars)
    return replace(toy, description="Return a large number.\n", packages=("numpy",), prompt=prompt)


# The parent has a description and metrics; the first inspiration a description and an
# artifact, longer than the limit; the second neither
PARENT = solution(
    "def solve():\n    return 2\n",
    Result.ok(0.2, {"answer": 2.0, "validity": 1.0}),
    "Returns two.",
)
INSPIRATIONS = [
    solution(
        "def solve():\n    return 5\n",
        Result.ok(0.5, artifacts={"note": "a" * 40}),
        "Returns five.",
    ),
    solution("x = 1\n", Result.ok(0.1)),
]
FAILED = solution(
    "def solve():\n    return 1 / 0\n",
    Result.failure(Status.FAILED, "ZeroDivisionError: division by zero"),
)
REQUEST = solution_prompt.Request(
    PARENT, INSPIRATIONS, "Try larger constants.", FREE_TEXT, 0.5, failed_attempts=[FAILED]
)

EXPECTED_SYSTEM = """\
You are an expert software engineer improving a program that solves the problem below.
Each request shows you the program to improve (the parent), some other solutions with
their results, and guidance from the search: a direction and the size of the change to
make. Write a new version of the parent that scores higher.

# Problem
Return a large number.

# How to use the guidance
- The direction says what the search is currently pursuing. Follow it unless it
  conflicts with the problem or the rules below, which always come first.
- The change size says how far to move from the parent: a free change, a small
  refinement of the same approach, or a different approach.

# Rules
- Change only the code between the EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers, and
  keep the markers; the code outside them is kept as it is.
- The program is written in Python; besides its standard library, it may import numpy.
- Higher scores are better.
- In the description, say what the program does, for a reader who has never seen any
  other version of it. Never compare it with another program: no "still", "now",
  "instead", "keeps", "replaces" or "this version". Explain what you changed outside
  the description.

# Reply format
Your reply must contain these two parts. You may write anything else around them.
<DESCRIPTION>
What the program does and how, in a few sentences.
</DESCRIPTION>
```python
the complete program
```"""

EXPECTED_DIFF_FORMAT = """\
# Reply format
Your reply must contain these two parts. You may write anything else around them.
<DESCRIPTION>
What the program does and how, in a few sentences.
</DESCRIPTION>
One or more changes, each in this form:
<<<<<<< SEARCH
code copied exactly from the parent, inside the evolve blocks
=======
the code that replaces it
>>>>>>> REPLACE"""

EXPECTED_USER = """\
# Direction of the search
Try larger constants.

# Other solutions
## Solution 1: score 0.500000
Description: Returns five.
Results: note: aaaaaaaaaaa...
```python
def solve():
    return 5
```

## Solution 2: score 0.100000
```python
x = 1
```

# Program to improve (the parent): score 0.200000; best score so far in this run: 0.500000
Description: Returns two.
Results: answer 2; validity 1
```python
def solve():
    return 2
```

# Failed attempts
## Attempt 1: failed
Error: ZeroDivisionError: division by zero
```python
def solve():
    return 1 / 0
```
Avoid these errors.

# Change to make
Any change that improves the score.

Write the new program."""


def user_message(
    request: solution_prompt.Request = REQUEST,
    edit_format: str = "rewrite",
    max_chars: int = 60_000,
) -> str:
    """Return the user message the request gets, the problem set as problem_with sets it."""
    return solution_prompt.build(problem_with(edit_format, max_chars), request).user


class SystemMessageTest(unittest.TestCase):
    def test_the_exact_text_for_rewrites(self) -> None:
        self.assertEqual(solution_prompt.system_message(problem_with()), EXPECTED_SYSTEM)

    def test_the_exact_text_for_diffs(self) -> None:
        """Appendix A's reply format for diffs (D37); the rest is the same."""
        system = solution_prompt.system_message(problem_with(edit_format="diff"))
        before_format = EXPECTED_SYSTEM.split("# Reply format", 1)[0]
        self.assertEqual(system, before_format + EXPECTED_DIFF_FORMAT)

    def test_without_packages_only_the_standard_library(self) -> None:
        problem = replace(problem_with(), packages=())
        rule = "- The program is written in Python, and may import only its standard library.\n"
        self.assertIn(rule, solution_prompt.system_message(problem))


class UserMessageTest(unittest.TestCase):
    def test_the_exact_text(self) -> None:
        """Results are cut to the limit; a missing description or missing results are left out
        with their label; the failed attempts come before the change to make."""
        self.assertEqual(user_message(), EXPECTED_USER)

    def test_the_same_text_for_diffs(self) -> None:
        self.assertEqual(user_message(edit_format="diff"), EXPECTED_USER)

    def test_without_a_direction_or_failed_attempts_their_sections_are_left_out(self) -> None:
        user = user_message(replace(REQUEST, direction=None, failed_attempts=[]))
        middle = EXPECTED_USER.split("# Other solutions", 1)[1].split("# Failed attempts", 1)[0]
        ending = f"# Change to make\n{FREE_TEXT}\n\nWrite the new program."
        self.assertEqual(user, "# Other solutions" + middle + ending)

    def test_without_inspirations_only_the_parent_is_shown(self) -> None:
        user = user_message(replace(REQUEST, inspirations=[], direction=None))
        expected = "# Program to improve" + EXPECTED_USER.split("# Program to improve", 1)[1]
        self.assertEqual(user, expected)

    def test_each_change_size_brings_its_text(self) -> None:
        """refine and diverge show the run's texts, here skydiscover's generic ones (D14)."""
        refine = user_message(replace(REQUEST, change_text=GENERIC_TEXTS.refine))
        diverge = user_message(replace(REQUEST, change_text=GENERIC_TEXTS.diverge))
        self.assertIn("# Change to make\n## IMPORTANT", refine)
        self.assertIn("**within the same core structure**", refine)
        self.assertIn("Produce a **fundamentally different** solution", diverge)
        self.assertTrue(
            refine.endswith("2. OUTPUT: The full refined solution.\n\nWrite the new program.")
        )


class BudgetTest(unittest.TestCase):
    def full_length(self) -> int:
        """Return the length of the whole prompt, every other solution shown in full."""
        prompt = solution_prompt.build(problem_with(), REQUEST)
        return len(prompt.system) + len(prompt.user)

    def test_within_the_budget_everything_is_shown(self) -> None:
        self.assertEqual(user_message(max_chars=self.full_length()), EXPECTED_USER)

    def test_over_it_the_last_other_solution_goes_first(self) -> None:
        """Shown by score and description only; it has no description."""
        user = user_message(max_chars=self.full_length() - 1)
        self.assertIn("## Solution 2: score 0.100000\n\n# Program to improve", user)
        self.assertIn("Results: note: aaaaaaaaaaa...", user)

    def test_far_over_it_every_other_solution_loses_its_results_and_code(self) -> None:
        """The parent and the failed attempts are always shown in full."""
        user = user_message(max_chars=100)
        self.assertIn("## Solution 1: score 0.500000\nDescription: Returns five.\n\n", user)
        self.assertNotIn("note:", user)
        self.assertEqual(user.count("```python\n"), 2)


class FailedAttemptsTest(unittest.TestCase):
    def test_their_error_and_code_are_cut_to_their_limits(self) -> None:
        """The error keeps its end, the code its start; an attempt without code (its diffs did
        not apply) shows its error only."""
        long_error = "Traceback\n" + "x" * 900 + "\nValueError: no answer"
        failed = solution("y = 1\n" * 300, Result.failure(Status.FAILED, long_error))
        no_code = solution("", Result.failure(Status.REJECTED, "change 1 of 1 does not apply"))
        user = user_message(replace(REQUEST, failed_attempts=[failed, no_code]))
        attempts = user.split("# Failed attempts\n", 1)[1].split("\n\n# Change", 1)[0]
        first, second = attempts.split("\n\n")
        error_shown = first.split("Error: ", 1)[1].split("\n```python\n", 1)[0]
        self.assertTrue(first.startswith("## Attempt 1: failed\nError: (cut) ...\n"))
        self.assertTrue(error_shown.endswith("x\nValueError: no answer"))
        self.assertTrue(first.endswith("y = 1\n... (cut)\n```"))
        self.assertLessEqual(len(first), 1500 + 800 + 100)
        expected_second = "## Attempt 2: rejected\nError: change 1 of 1 does not apply\n"
        self.assertEqual(second, expected_second + "Avoid these errors.")


if __name__ == "__main__":
    unittest.main()
