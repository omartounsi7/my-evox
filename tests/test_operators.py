"""Tests of the operator texts (D14): the generic ones, and those built from the strategy model's
examples."""

import unittest

from my_evox.operator_prompt import COMBINED_SYSTEM_PROMPT
from my_evox.operators import (
    DIVERGE_TEXT,
    FREE_TEXT,
    GENERIC_TEXTS,
    REFINE_TEXT,
    OperatorTextError,
    generation_prompt,
    texts_from_reply,
)

FENCE = "```"

# A reply as the strategy model writes it: both sections, the examples inside fences, and a
# closing line after the refinement examples that skydiscover's parser stops at
REPLY = f"""\
Here are the two blocks.

### EXPLORATION (diverge_label)
{FENCE}
EXAMPLES OF DIFFERENT approaches (NOT LIMITED TO, PROPOSE YOUR OWN):
- **Libraries / solvers**: scipy.optimize: minimize(method='SLSQP') ↔ differential_evolution
- **Construction**: hexagonal rows ↔ concentric rings
{FENCE}

### EXPLOITATION (refine_label)
EXAMPLES OF REFINEMENT strategies (NOT LIMITED TO, PROPOSE YOUR OWN):
- **Computational budget**: more restarts ↔ higher maxiter

Format: the reader may ignore this line
"""


class TextsFromReplyTest(unittest.TestCase):
    def test_the_examples_go_into_skydiscovers_templates(self) -> None:
        texts = texts_from_reply(REPLY)
        diverge_examples = (
            "### Examples\nEXAMPLES OF DIFFERENT approaches (NOT LIMITED TO, PROPOSE YOUR OWN):\n"
            "- **Libraries / solvers**: scipy.optimize: minimize(method='SLSQP') ↔ "
            "differential_evolution\n- **Construction**: hexagonal rows ↔ concentric rings\n\n"
            "### Output"
        )
        self.assertIn(diverge_examples, texts.diverge)
        self.assertIn("FUNDAMENTALLY DIFFERENT APPROACH", texts.diverge)
        refine_examples = (
            "### Examples\nEXAMPLES OF REFINEMENT strategies (NOT LIMITED TO, PROPOSE YOUR OWN):\n"
            "- **Computational budget**: more restarts ↔ higher maxiter\n\n### Output"
        )
        self.assertIn(refine_examples, texts.refine)
        self.assertNotIn("{GENERATED_EXAMPLES}", texts.refine + texts.diverge)

    def test_each_change_has_its_text(self) -> None:
        texts = texts_from_reply(REPLY)
        self.assertEqual(texts.text("free"), FREE_TEXT)
        self.assertEqual(texts.text("refine"), texts.refine)
        self.assertEqual(texts.text("diverge"), texts.diverge)
        with self.assertRaises(KeyError):
            texts.text("bold")

    def test_a_reply_without_a_section_is_refused(self) -> None:
        without_exploitation = REPLY.split("### EXPLOITATION")[0]
        with self.assertRaisesRegex(OperatorTextError, "no EXPLOITATION section"):
            texts_from_reply(without_exploitation)
        with self.assertRaisesRegex(OperatorTextError, "no EXPLORATION section"):
            texts_from_reply("Nothing useful.")

    def test_a_section_without_its_label_is_kept_whole(self) -> None:
        """skydiscover's rule: with no "EXAMPLES OF ..." line, the whole section is the list."""
        reply = REPLY.replace("EXAMPLES OF DIFFERENT approaches", "Other approaches")
        self.assertIn("### Examples\n```\nOther approaches", texts_from_reply(reply).diverge)


class GenericTextsTest(unittest.TestCase):
    def test_skydiscovers_generic_templates(self) -> None:
        self.assertEqual(GENERIC_TEXTS.text("refine"), REFINE_TEXT)
        self.assertEqual(GENERIC_TEXTS.text("diverge"), DIVERGE_TEXT)
        self.assertEqual(GENERIC_TEXTS.text("free"), "Any change that improves the score.")


class GenerationPromptTest(unittest.TestCase):
    def test_the_prompt_holds_the_description_the_packages_and_the_evaluator(self) -> None:
        prompt = generation_prompt("Pack circles.\n", "def evaluate(path):\n    ...\n", ["numpy"])
        self.assertEqual(prompt.system, COMBINED_SYSTEM_PROMPT)
        self.assertIn("## Problem Description:\n```\nPack circles.\n\n```", prompt.user)
        self.assertIn("current uv environment:\n```\nnumpy\n```", prompt.user)
        self.assertIn("## Evaluator Code:\n```python\ndef evaluate(path):\n", prompt.user)

    def test_without_packages_the_prompt_says_so(self) -> None:
        prompt = generation_prompt("Pack circles.", "code", [])
        self.assertIn("```\nNo packages found\n```", prompt.user)


if __name__ == "__main__":
    unittest.main()
