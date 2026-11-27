"""The operator texts: what each change size asks of the solution model (D13, D14).

A strategy chooses a change size at each iteration; the solution prompt then shows its text, in
Appendix A's "Change to make" block:
    free      "Any change that improves the score." (D14)
    refine    skydiscover's refinement template, with examples of refinements
    diverge   skydiscover's structural-variation template, with examples of other approaches

The examples are written once per run, before the first iteration, by the strategy model: it
gets skydiscover's generation prompt (operator_prompt.py), with the problem's description, the
packages programs may import, and the evaluator's source; its reply's two example lists go into
skydiscover's DIVERGE_TEMPLATE and REFINE_TEMPLATE, verbatim. The parsing is skydiscover's
(variation_operator_generator.py's _parse_combined_response and _extract_examples).

The problem file can ask for skydiscover's generic texts instead, without examples:
DEFAULT_REFINE_TEMPLATE and DEFAULT_DIVERGE_TEMPLATE, from template.py. All of skydiscover's
texts are from skydiscover at commit 0d932b6 (Apache-2.0), verbatim.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from my_evox.operator_prompt import (
    COMBINED_SYSTEM_PROMPT,
    DIVERGE_TEMPLATE,
    REFINE_TEMPLATE,
    USER_MESSAGE,
)
from my_evox.prompt import Prompt

# The two kinds of texts a problem file can ask for (D14)
GENERATED = "generated"
GENERIC = "generic"
OPERATOR_TEXT_KINDS = (GENERATED, GENERIC)

# The text of the free change: nothing beyond improving the score (D14)
FREE_TEXT = "Any change that improves the score."

# skydiscover's DEFAULT_REFINE_TEMPLATE, verbatim
REFINE_TEXT = """\
## IMPORTANT: YOU MUST FOLLOW THE FOLLOWING IN YOUR GENERATION, OTHERWISE THE SOLUTION WILL BE REJECTED.

### Goal
Improve the current solution **within the same core structure**.
Do **not** change the fundamental structure of the following solution; instead make it stronger, cleaner, and more reliable.

Allowed: rewriting for clarity, fixing weaknesses, improving completeness, better edge-case handling, and added polish.
DO NOT switch to a fundamentally different approach.

### Constraints
- Keep the output **valid** for the same task and constraints.
- Spend effort on higher-quality execution and fewer mistakes.

### Output
1. REFINEMENT: One short paragraph describing what you improved and how.
2. OUTPUT: The full refined solution.
"""

# skydiscover's DEFAULT_DIVERGE_TEMPLATE, verbatim
DIVERGE_TEXT = """\
## IMPORTANT: YOU MUST FOLLOW THE FOLLOWING IN YOUR GENERATION, OTHERWISE THE SOLUTION WILL BE REJECTED.

### Goal
Produce a **fundamentally different** solution than the current one.
This must be a real **strategy shift**, not minor edits or small tweaks.

Allowed: new structure, new strategy, different generation plan, different style/format, new components.
DO NOT do: superficial rewrites, polishing, or the same idea with only small changes.

### Constraints
- Keep the output **valid** for the same task and constraints.
- Prefer changes that introduce something **not present** in the following current solution.
- If reliable tools or shortcuts exist, use them instead of manual re-creation.

### Output
1. APPROACH: One short paragraph describing what is different and why.
2. OUTPUT: The full generated solution.
"""


class OperatorTextError(ValueError):
    """Raised when the strategy model's reply holds no examples for a change size."""


@dataclass(frozen=True)
class OperatorTexts:
    """The texts of a run's refine and diverge changes; the free change's is always FREE_TEXT."""

    refine: str
    diverge: str

    def text(self, change: str) -> str:
        """Return the text of a change size. Raises KeyError for one that is not free, refine
        or diverge."""
        return {"free": FREE_TEXT, "refine": self.refine, "diverge": self.diverge}[change]

    def to_dict(self) -> dict[str, str]:
        """Return the texts as plain JSON values, for the run folder."""
        return {"refine": self.refine, "diverge": self.diverge}


# skydiscover's generic texts, without examples
GENERIC_TEXTS = OperatorTexts(refine=REFINE_TEXT, diverge=DIVERGE_TEXT)


def generation_prompt(description: str, evaluator_code: str, packages: Sequence[str]) -> Prompt:
    """Return skydiscover's prompt asking for the two example lists: the problem's description,
    the packages programs may import, and the evaluator's source (D14)."""
    packages_list = "\n".join(packages) if packages else "No packages found"
    user = USER_MESSAGE.format(
        system_message=description, packages_list=packages_list, evaluator_code=evaluator_code
    )
    return Prompt(system=COMBINED_SYSTEM_PROMPT, user=user)


def texts_from_reply(reply: str) -> OperatorTexts:
    """Return the run's texts: the reply's two example lists, each put into its template.

    Raises OperatorTextError if the reply has no exploration or no exploitation section.
    """
    exploration, exploitation = combined_sections(reply)
    diverge_examples = examples(exploration, "EXAMPLES OF DIFFERENT")
    refine_examples = examples(exploitation, "EXAMPLES OF REFINEMENT")
    for name, found in (("EXPLORATION", diverge_examples), ("EXPLOITATION", refine_examples)):
        if not found.strip():
            raise OperatorTextError(f"the reply has no {name} section, or an empty one")
    return OperatorTexts(
        refine=REFINE_TEMPLATE.replace("{GENERATED_EXAMPLES}", refine_examples),
        diverge=DIVERGE_TEMPLATE.replace("{GENERATED_EXAMPLES}", diverge_examples),
    )


def combined_sections(reply: str) -> tuple[str, str]:
    """Return the reply's exploration and exploitation sections, as skydiscover's
    _parse_combined_response finds them: each runs from its heading to the next heading, and a
    heading met again starts its section afresh."""
    sections: dict[str, list[str]] = {"exploration": [], "exploitation": []}
    current: str | None = None
    for line in reply.split("\n"):
        heading = line.upper().strip()
        if "### EXPLORATION" in heading or "EXPLORATION (DIVERGE" in heading:
            current = "exploration"
            sections[current] = []
        elif "### EXPLOITATION" in heading or "EXPLOITATION (REFINE" in heading:
            current = "exploitation"
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return "\n".join(sections["exploration"]), "\n".join(sections["exploitation"])


def examples(section: str, label: str) -> str:
    """Return a section's example list, as skydiscover's _extract_examples finds it: from the
    line holding label on, fence lines left out, up to a line starting with "Format:" or
    "Your solution". The whole section, stripped, if no line holds label."""
    lines: list[str] = []
    inside = False
    for line in section.strip().split("\n"):
        if label in line.upper():
            inside = True
            lines.append(line)
        elif inside:
            if line.strip().startswith(("Format:", "Your solution")):
                break
            if line.strip() != "```":
                lines.append(line)
    if not lines:
        return section.strip()
    while not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)
