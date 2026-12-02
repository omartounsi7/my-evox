"""Tests of reading the models' replies: the program and its description (my-evolve's parser
tests, ported), and the fake model the other tests use."""

import unittest

from fakes import FakeLLM

from my_evox.diffs import DIFF, REWRITE
from my_evox.languages import CPP, PYTHON
from my_evox.llm import LLMError
from my_evox.prompt import Prompt
from my_evox.replies import ParsedReply, parse_reply
from my_evox.replies import extract_code as extract_in_language

# The marker that opens and closes a code block, named so the tests stay readable
FENCE = "```"


def extract_code(reply: str, parent_code: str | None = None) -> str:
    """Return the Python program a reply holds."""
    return extract_in_language(reply, PYTHON, parent_code)


def rewrite(reply: str, parent_code: str = "") -> ParsedReply:
    """Return what a reply in the rewrite format holds."""
    return parse_reply(reply, PYTHON, parent_code, REWRITE)


class ExtractCodeTest(unittest.TestCase):
    """One shape of reply per test."""

    def test_code_block_with_a_language_name(self) -> None:
        self.assertEqual(extract_code(f"{FENCE}python\nx = 1\n{FENCE}"), "x = 1\n")

    def test_code_block_without_a_language_name(self) -> None:
        self.assertEqual(extract_code(f"{FENCE}\nx = 1\n{FENCE}"), "x = 1\n")

    def test_sentences_around_the_code_block_are_dropped(self) -> None:
        reply = f"Here is a better version.\n\n{FENCE}python\nx = 1\n{FENCE}\n\nIt is faster."
        self.assertEqual(extract_code(reply), "x = 1\n")

    def test_longest_of_several_code_blocks_is_kept(self) -> None:
        reply = (
            f"First change this line:\n{FENCE}python\nx = 1\n{FENCE}\n"
            f"The full program is:\n{FENCE}python\nx = 1\ny = 2\n{FENCE}\n"
        )
        self.assertEqual(extract_code(reply), "x = 1\ny = 2\n")

    def test_code_block_that_is_never_closed(self) -> None:
        self.assertEqual(
            extract_code(f"Here it is.\n{FENCE}python\nx = 1\ny = 2"), "x = 1\ny = 2\n"
        )

    def test_reply_without_a_code_block_is_taken_whole(self) -> None:
        self.assertEqual(extract_code("x = 1\ny = 2\n"), "x = 1\ny = 2\n")

    def test_indentation_and_blank_lines_inside_the_code_are_kept(self) -> None:
        code = "def f():\n    a = 1\n\n    return a\n"
        self.assertEqual(extract_code(f"{FENCE}python\n{code}{FENCE}"), code)

    def test_reasoning_of_a_thinking_model_is_dropped(self) -> None:
        reply = "<think>\nMaybe x = 5? No, too big.\n</think>\n\nx = 1\ny = 2\n"
        self.assertEqual(extract_code(reply), "x = 1\ny = 2\n")

    def test_code_block_inside_the_reasoning_is_not_taken_for_the_program(self) -> None:
        # The discarded attempt is longer than the answer, and must still lose
        reply = (
            f"<think>\nFirst idea:\n{FENCE}python\nx = 100\ny = 200\nz = 300\n{FENCE}\n</think>\n"
            f"{FENCE}python\nx = 1\n{FENCE}\n"
        )
        self.assertEqual(extract_code(reply), "x = 1\n")

    def test_original_program_quoted_before_a_shorter_improved_one_is_not_kept(self) -> None:
        parent_code = "def f():\n    '''A long explanation of what f does.'''\n    return 1\n"
        improved_code = "def f():\n    return 2\n"
        reply = (
            f"Original:\n{FENCE}python\n{parent_code}{FENCE}\n"
            f"Improved:\n{FENCE}python\n{improved_code}{FENCE}\n"
        )
        self.assertEqual(extract_code(reply, parent_code), improved_code)

    def test_copy_of_the_parent_is_recognised_despite_comments_and_spacing(self) -> None:
        parent_code = "def f():\n    return 1\n"
        # The same program, with a comment and blank lines added: a longer text
        quoted_parent = "# the original\n\ndef f():\n\n    return 1\n"
        improved_code = "def f():\n    return 2\n"
        reply = (
            f"{FENCE}python\n{quoted_parent}{FENCE}\n"
            f"Better:\n{FENCE}python\n{improved_code}{FENCE}\n"
        )
        self.assertEqual(extract_code(reply, parent_code), improved_code)

    def test_reply_that_only_repeats_the_parent_still_gives_that_program(self) -> None:
        parent_code = "x = 1\n"
        reply = f"{FENCE}python\n{parent_code}{FENCE}"
        self.assertEqual(extract_code(reply, parent_code), parent_code)

    def test_block_that_is_not_python_loses_to_a_shorter_block_that_is(self) -> None:
        sample_output = "Score: 1.5\nBest point found: [0.1, 0.2]\nDone in 3 steps.\n"
        reply = f"{FENCE}python\nx = 1\n{FENCE}\nIt prints:\n{FENCE}\n{sample_output}{FENCE}\n"
        self.assertEqual(extract_code(reply), "x = 1\n")

    def test_code_block_written_on_one_line(self) -> None:
        self.assertEqual(extract_code(f"Use {FENCE}x = 1{FENCE} instead."), "x = 1\n")

    def test_three_backticks_inside_the_code_do_not_end_the_block(self) -> None:
        code = f'TEXT = """{FENCE}python\nprint(1)\n{FENCE}"""\nx = 1\n'
        self.assertEqual(extract_code(f"{FENCE}python\n{code}{FENCE}\n"), code)

    def test_lines_of_three_backticks_inside_the_code_do_not_cut_it_in_pieces(self) -> None:
        code = f'TEXT = """\n{FENCE}python\nprint(1)\n{FENCE}\n"""\nx = 1\n'
        self.assertEqual(extract_code(f"{FENCE}python\n{code}{FENCE}\n"), code)

    def test_a_block_indented_as_a_whole_loses_that_indentation(self) -> None:
        """As inside a numbered list; the indentation within the code is kept."""
        reply = f"1. The program:\n   {FENCE}python\n   def f():\n       return 1\n   {FENCE}\n"
        self.assertEqual(extract_code(reply), "def f():\n    return 1\n")

    def test_empty_reply_gives_no_code(self) -> None:
        self.assertEqual(extract_code(""), "")
        self.assertEqual(extract_code(f"{FENCE}python\n{FENCE}"), "")


class ParseReplyTest(unittest.TestCase):
    """The description and the code, in the rewrite format."""

    def test_the_description_and_the_code(self) -> None:
        reply = (
            "Let me think.\n<DESCRIPTION>\nA hexagonal grid, then a local search.\n</DESCRIPTION>\n"
            f"{FENCE}python\nx = 1\n{FENCE}\n"
        )
        parsed = rewrite(reply)
        self.assertEqual(parsed, ParsedReply("x = 1\n", "A hexagonal grid, then a local search."))

    def test_windows_line_endings(self) -> None:
        reply = (
            f"<DESCRIPTION>Ones.</DESCRIPTION>\r\n{FENCE}python\r\nx = 1\r\ny = 2\r\n{FENCE}\r\n"
        )
        self.assertEqual(rewrite(reply), ParsedReply("x = 1\ny = 2\n", "Ones."))

    def test_the_tags_in_any_letter_case(self) -> None:
        parsed = rewrite(f"<description>Rings.</Description>\n{FENCE}\nx = 1\n{FENCE}")
        self.assertEqual(parsed.description, "Rings.")

    def test_code_quoted_in_the_description_is_never_the_program(self) -> None:
        reply = (
            f"<DESCRIPTION>It replaces\n{FENCE}python\nslow_code_that_is_much_longer = 1\n"
            f"{FENCE}\nwith a faster loop.</DESCRIPTION>\n{FENCE}python\nx = 1\n{FENCE}"
        )
        self.assertEqual(rewrite(reply).code, "x = 1\n")

    def test_a_reply_without_a_description_keeps_its_code(self) -> None:
        parsed = rewrite(f"{FENCE}python\nx = 1\n{FENCE}")
        self.assertEqual(parsed, ParsedReply("x = 1\n", None))

    def test_an_empty_description_is_none(self) -> None:
        reply = "<DESCRIPTION>  \n </DESCRIPTION>x = 1"
        self.assertIsNone(rewrite(reply).description)

    def test_a_description_inside_the_reasoning_is_ignored(self) -> None:
        reply = (
            "<think><DESCRIPTION>draft</DESCRIPTION></think><DESCRIPTION>Final.</DESCRIPTION>x = 1"
        )
        self.assertEqual(rewrite(reply).description, "Final.")

    def test_the_parent_quoted_back_is_not_the_program(self) -> None:
        parent_code = "x = 1\n"
        reply = f"{FENCE}python\nx = 1\n{FENCE}\n{FENCE}python\nx = 2\n{FENCE}"
        self.assertEqual(rewrite(reply, parent_code).code, "x = 2\n")


class DiffReplyTest(unittest.TestCase):
    """The description and the parent changed, in the diff format (D37)."""

    PARENT = "a = 1\nb = 2\n"

    def test_the_changes_are_applied_to_the_parent(self) -> None:
        reply = (
            "<DESCRIPTION>Sets a to 3.</DESCRIPTION>\n"
            "<<<<<<< SEARCH\na = 1\n=======\na = 3\n>>>>>>> REPLACE\n"
        )
        parsed = parse_reply(reply, PYTHON, self.PARENT, DIFF)
        self.assertEqual(parsed, ParsedReply("a = 3\nb = 2\n", "Sets a to 3."))

    def test_changes_inside_a_code_block_and_windows_line_endings(self) -> None:
        change = "<<<<<<< SEARCH\r\nb = 2\r\n=======\r\nb = 4\r\n>>>>>>> REPLACE\r\n"
        reply = f"{FENCE}python\r\n{change}{FENCE}"
        self.assertEqual(parse_reply(reply, PYTHON, self.PARENT, DIFF).code, "a = 1\nb = 4\n")

    def test_a_reply_whose_changes_do_not_apply_gives_no_program(self) -> None:
        """The description is kept; the error says why there is no program."""
        reply = (
            "<DESCRIPTION>X.</DESCRIPTION>\n<<<<<<< SEARCH\nc = 1\n=======\nc = 2\n>>>>>>> REPLACE"
        )
        parsed = parse_reply(reply, PYTHON, self.PARENT, DIFF)
        self.assertEqual((parsed.code, parsed.description), ("", "X."))
        self.assertIn("change 1 of 1 does not apply", parsed.error or "")

    def test_a_whole_program_is_no_change(self) -> None:
        parsed = parse_reply(f"{FENCE}python\na = 5\n{FENCE}", PYTHON, self.PARENT, DIFF)
        self.assertEqual(parsed.error, "the reply holds no SEARCH/REPLACE change")

    def test_cpp_search_lines_match_whatever_their_indentation(self) -> None:
        """C++ indentation means nothing; Python's does."""
        parent = "int main() {\n    int x = 1;\n}\n"
        reply = "<<<<<<< SEARCH\nint x = 1;\n=======\n    int x = 2;\n>>>>>>> REPLACE\n"
        parsed = parse_reply(reply, CPP, parent, DIFF)
        self.assertEqual(parsed.code, "int main() {\n    int x = 2;\n}\n")
        self.assertIn("other indentation", parse_reply(reply, PYTHON, parent, DIFF).error or "")


class FakeLLMTest(unittest.TestCase):
    def test_replies_in_order_and_prompts_remembered(self) -> None:
        model = FakeLLM(["one", LLMError("fake-model: down")])
        prompt = Prompt(system="s", user="u")
        self.assertEqual(model.complete(prompt).text, "one")
        with self.assertRaises(LLMError):
            model.complete(prompt)
        self.assertEqual(model.prompts, [prompt, prompt])


if __name__ == "__main__":
    unittest.main()
