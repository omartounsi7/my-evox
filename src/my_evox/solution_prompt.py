"""The solution prompt of Appendix A: what the solution model is asked at each iteration (D38).

The system message is the same for the whole run (providers can cache it): the role; the
problem's description; how to use the guidance, with its precedence (D13); the rules, those of
the solutions' language among them; and the reply format of the problem's edit format (D37).

The user message is new for each iteration, its parts in this order:
    # Direction of the search       the active strategy's direction; left out for the
                                    initial strategy, which has none
    # Other solutions               the inspirations the strategy chose, in its order, each
                                    with its score, description, results and code
    # Program to improve            the parent, with its score, the run's best score, its
                                    description, results and code
    # Failed attempts               on a retry only (D35): each failed attempt of this
                                    selection, with its status, error and code
    # Change to make                the text of the change size the strategy chose (D14)
    Write the new program.
An empty field (no description, no results) is left out with its label. Results are cut to a
size limit, and so are a failed attempt's error and code. Over the prompt's budget, in
characters, the other solutions are shown by score and description only, the last ones first.
"""

from dataclasses import dataclass, field

from my_evox.diffs import DIFF
from my_evox.languages import language_rule
from my_evox.problem import NO_DIRECTION, Problem
from my_evox.prompt import Prompt
from my_evox.records import Result, Solution, format_score

# How much of a failed attempt's code and error the prompt shows, in characters: skydiscover's
# limits for a retry's failed code and its traceback
FAILED_CODE_CHARS = 1500
FAILED_ERROR_CHARS = 800

# The system message's opening: the role, and what each request holds
ROLE = """\
You are an expert software engineer improving a program that solves the problem below.
Each request shows you the program to improve (the parent), some other solutions with
their results, and guidance from the search: a direction and the size of the change to
make. Write a new version of the parent that scores higher."""

# The opening without a direction, in the ablation that has none (D4)
ROLE_WITHOUT_DIRECTION = """\
You are an expert software engineer improving a program that solves the problem below.
Each request shows you the program to improve (the parent), some other solutions with
their results, and guidance from the search: the size of the change to make. Write a new
version of the parent that scores higher."""

# How to use the guidance without a direction (D4)
GUIDANCE_WITHOUT_DIRECTION = """\
- The change size says how far to move from the parent: a free change, a small
  refinement of the same approach, or a different approach."""

# How to use the guidance: the problem and the rules first, the direction second, the change
# size third (D13)
GUIDANCE = """\
- The direction says what the search is currently pursuing. Follow it unless it
  conflicts with the problem or the rules below, which always come first.
- The change size says how far to move from the parent: a free change, a small
  refinement of the same approach, or a different approach."""

# The rules, with a blank for the solutions' language's
RULES = """\
- Change only the code between the EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers, and
  keep the markers; the code outside them is kept as it is.
- {language_rule}
- Higher scores are better.
- In the description, say what the program does, for a reader who has never seen any
  other version of it. Never compare it with another program: no "still", "now",
  "instead", "keeps", "replaces" or "this version". Explain what you changed outside
  the description."""

# The reply format for a full rewrite, with a blank for the code block's language...
REWRITE_FORMAT = """\
Your reply must contain these two parts. You may write anything else around them.
<DESCRIPTION>
What the program does and how, in a few sentences.
</DESCRIPTION>
```{language}
the complete program
```"""

# ...and for diffs, the edit format of every problem of the experiments
DIFF_FORMAT = """\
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


@dataclass(frozen=True)
class Request:
    """What one iteration's prompt shows, besides what the problem fixes."""

    # The solution to improve
    parent: Solution
    # The other solutions the strategy chose, in the order they are shown
    inspirations: list[Solution]
    # The active strategy's direction; None for a strategy that has none
    direction: str | None
    # The text of the change size the strategy chose: the run's operator text for it (D14)
    change_text: str
    # The run's best score so far
    best_score: float
    # This selection's earlier attempts, which failed (D35); none on a first attempt
    failed_attempts: list[Solution] = field(default_factory=list)


def build(problem: Problem, request: Request) -> Prompt:
    """Return the prompt asking for a child of the request's parent."""
    system = system_message(problem)
    return Prompt(system=system, user=user_message(problem, request, len(system)))


def system_message(problem: Problem) -> str:
    """Return the system message: the role, the problem, the guidance, the rules, and the
    reply format of the problem's edit format."""
    if problem.prompt.edit_format == DIFF:
        reply_format = DIFF_FORMAT
    else:
        reply_format = REWRITE_FORMAT.format(language=problem.language)
    rules = RULES.format(language_rule=language_rule(problem.language, problem.packages))
    # In the ablation without directions, no mention of one (Appendix A)
    directed = problem.strategies.directions != NO_DIRECTION
    sections = [
        ROLE if directed else ROLE_WITHOUT_DIRECTION,
        f"# Problem\n{problem.description.strip()}",
        f"# How to use the guidance\n{GUIDANCE if directed else GUIDANCE_WITHOUT_DIRECTION}",
        f"# Rules\n{rules}",
        f"# Reply format\n{reply_format}",
    ]
    return "\n\n".join(sections)


def user_message(problem: Problem, request: Request, system_chars: int) -> str:
    """Return the user message, within the prompt's budget if it can be.

    system_chars is the system message's length. Over the budget, the other solutions lose
    their results and code, the last one first, until the prompt fits or none has them left.
    """
    shown_in_full = len(request.inspirations)
    message = compose(problem, request, shown_in_full)
    while shown_in_full > 0 and system_chars + len(message) > problem.prompt.max_chars:
        shown_in_full -= 1
        message = compose(problem, request, shown_in_full)
    return message


def compose(problem: Problem, request: Request, shown_in_full: int) -> str:
    """Return the user message, the first shown_in_full other solutions shown in full and the
    rest by score and description only."""
    sections = []
    if request.direction is not None:
        sections.append(f"# Direction of the search\n{request.direction.strip()}")
    if request.inspirations:
        sections.append(inspirations_section(problem, request.inspirations, shown_in_full))
    sections.append(parent_section(problem, request.parent, request.best_score))
    if request.failed_attempts:
        sections.append(failed_attempts_section(request.failed_attempts, problem.language))
    sections.append(f"# Change to make\n{request.change_text.strip()}")
    sections.append("Write the new program.")
    return "\n\n".join(sections)


def inspirations_section(problem: Problem, inspirations: list[Solution], shown_in_full: int) -> str:
    """Return the section showing the other solutions: the first shown_in_full with their
    score, description, results and code, the others with their score and description."""
    parts = []
    for number, solution in enumerate(inspirations, start=1):
        title = f"## Solution {number}: score {format_score(solution.score)}"
        parts.append(solution_section(problem, title, solution, number <= shown_in_full))
    return "# Other solutions\n" + "\n\n".join(parts)


def parent_section(problem: Problem, parent: Solution, best_score: float) -> str:
    """Return the section showing the parent, in full, and the run's best score."""
    title = (
        f"# Program to improve (the parent): score {format_score(parent.score)}; "
        f"best score so far in this run: {format_score(best_score)}"
    )
    return solution_section(problem, title, parent, in_full=True)


def solution_section(problem: Problem, title: str, solution: Solution, in_full: bool) -> str:
    """Return a solution's title and description; in full, also its results and code. A
    missing description or missing results are left out with their label."""
    lines = [title]
    if solution.description:
        lines.append(f"Description: {solution.description}")
    if not in_full:
        return "\n".join(lines)
    results = results_text(solution.result, problem.prompt.max_result_chars)
    if results:
        lines.append(f"Results: {results}")
    lines.append(code_block(solution.code, problem.language))
    return "\n".join(lines)


def failed_attempts_section(attempts: list[Solution], language: str) -> str:
    """Return the section showing a selection's failed attempts, each with its status, its
    error (its end, which says what went wrong) and its code (its start), each cut to a size
    limit as skydiscover cuts them. An attempt without code (diffs that did not apply) shows
    its error only."""
    parts = []
    for number, attempt in enumerate(attempts, start=1):
        lines = [f"## Attempt {number}: {attempt.result.status.value}"]
        lines.append(f"Error: {cut_start(attempt.result.error or '', FAILED_ERROR_CHARS)}")
        if attempt.code.strip():
            lines.append(code_block(cut_end(attempt.code, FAILED_CODE_CHARS), language))
        parts.append("\n".join(lines))
    return "# Failed attempts\n" + "\n\n".join(parts) + "\nAvoid these errors."


def cut_end(text: str, max_chars: int) -> str:
    """Return the first max_chars characters of text, followed by a line saying it was cut."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n... (cut)"


def cut_start(text: str, max_chars: int) -> str:
    """Return the last max_chars characters of text, after a line saying it was cut."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return "(cut) ...\n" + text[-max_chars:].lstrip()


def results_text(result: Result, max_result_chars: int) -> str:
    """Return the evaluator's metrics and artifacts on one line, each cut to max_result_chars."""
    metrics = [f"{name} {value:g}" for name, value in result.metrics.items()]
    artifacts = [f"{name}: {text}" for name, text in result.artifacts.items()]
    return "; ".join(cut(item, max_result_chars) for item in metrics + artifacts)


def cut(text: str, max_chars: int) -> str:
    """Return text on one line, cut to max_chars, ending with "..." when it was cut."""
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 3] + "..."


def code_block(code: str, language: str) -> str:
    """Return code inside a fenced block, named with its language."""
    return f"```{language}\n{code.rstrip()}\n```"
