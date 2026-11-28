"""The strategy prompt, in its basic form: what the strategy model is asked after a stagnation.

The system message, the same for the whole run, says what a strategy is, the run's texts of the
three change sizes (D13: the direction never says how far to move), the interface of the class
EvolvedSearchStrategy, the constraints and the reply format (Appendix B's, shortened).
The user message gives the problem's description; the best scores so far, with the best
solution's results (the evaluator's metrics and artifacts, which say what a score means); and
the current strategy: its direction, its score and its code. Appendix B's full prompt, with the
archive of past strategies and the population statistics, arrives in steps 4.3 to 4.6.
"""

from my_evox.operators import OperatorTexts
from my_evox.problem import StrategySettings
from my_evox.prompt import Prompt
from my_evox.records import StrategyRecord, format_score
from my_evox.solution_prompt import results_text
from my_evox.store import Store
from my_evox.strategies import MAX_INSPIRATIONS

# How many of the best scores the user message lists
SHOWN_SCORES = 5

SYSTEM_MESSAGE = """\
You design search strategies for an evolutionary system that improves solutions to a problem.
A strategy decides, at each iteration of the search, which solution the solution LLM improves
(the parent), which other solutions it sees (the inspirations), and how big a change it asks
for. It also gives the solution LLM one direction: what the search should pursue while the
strategy is active.

# How the search works
- Each iteration, the strategy picks a parent, inspirations and a change size; the solution
  LLM writes one child from them; the child is evaluated and stored.
- The solution LLM sees your direction, the inspirations with their scores, results and code,
  the parent, then the text of the change size you chose. It never sees your code.
- A strategy is replaced when none of its last {window} children sets a record: a new best
  score, above the best before it by more than {threshold:g}.

# The change sizes
The text the solution LLM sees for each change size:
## free
{free_text}
## refine
{refine_text}
## diverge
{diverge_text}

# What you write
1. A short analysis of the run: what has worked, what has not, what could work.
2. One direction for the solution LLM, in at most {direction_cap} characters: what to pursue.
   General enough that children of different parents still differ; concrete enough to act on.
   It must not contradict the problem. It never says how far to move from the parent (keep
   the structure, rewrite it): the change size says that.
3. The class EvolvedSearchStrategy, which serves your direction, with three methods:
   - __init__(self, rng): rng is a random.Random of your own; make every random draw with it.
   - observe(self, child): called after every child is stored, in order; update your own
     state here. child is a solution, as in the view below.
   - select(self, view): return Selection(parent_id, change, inspiration_ids), where change is
     "free", "refine" or "diverge", and inspiration_ids lists at most {max_inspirations} ids
     of other working solutions. The view is read-only:
     - view.solutions: every solution, failed ones included, oldest first; view.working():
       the working ones (status "ok"), the only possible parents and inspirations;
       view.get(id): one solution by its id.
     - Each solution has: id, code, description, status ("ok", "rejected", "failed",
       "invalid", "timeout" or "error"), works(), score (None unless it works), metrics (a
       dict), parent_id, inspiration_ids, strategy_id, change, iteration; and, computed:
       gain_over_parent (its score minus its parent's), gain (its score minus the run's best
       score just before it: above 0 for a new best), rank (1 for the best working solution;
       None if it does not work), children (how many solutions have it as parent).
     - view.run: iteration (the one about to be made), iterations_left, best_score,
       iterations_since_record, active_strategies.
     - view.strategy, yours: iterations (your children so far), in_warm_up, records,
       children_until_retired (how many more of your children without a record retire you).
   Selection, SearchStrategy, SolutionInView, View, MAX_INSPIRATIONS, CHANGE_SIZES and the
   random module are already defined, as in the current strategy's code; import anything else
   you use.

# Constraints
- Imports from Python's standard library only; no files, no network, no LLM calls.
- At most {max_code_chars} characters of code.
- select() must return within {select_seconds:g} s, observe() within {observe_seconds:g} s.
- Never choose a failed solution; avoid always picking the same parent.
- Keep it simple: the population is small.

# Reply format
<ANALYSIS>
...
</ANALYSIS>
<DIRECTION>
...
</DIRECTION>
```python
the complete class
```"""


# What the strategy model is told when its strategy fails its checks (D34, Appendix B)
REPAIR_MESSAGE = "Your strategy failed: {error}. Reply again in the same format."


def repair_message(error: str) -> str:
    """Return the message that sends a failed strategy back to the strategy model, in the same
    conversation (D34)."""
    return REPAIR_MESSAGE.format(error=error.strip().rstrip("."))


def build(
    system: str,
    problem_description: str,
    store: Store,
    iteration: int,
    iterations: int,
    current: StrategyRecord,
    current_score: float | None,
    max_result_chars: int,
) -> Prompt:
    """Return the prompt asking for a strategy to replace current, whose score is current_score.

    system is the run's system message (system_message). Each of the best solution's results
    is cut to max_result_chars.
    """
    sections = [
        f"# Problem\n{problem_description.strip()}\nHigher scores are better.",
        run_section(store, iteration, iterations, max_result_chars),
        current_strategy_section(current, current_score),
        "# Task\nAnalyse the run, then write a new direction and the class that serves it.",
    ]
    return Prompt(system=system, user="\n\n".join(sections))


def system_message(settings: StrategySettings, operator_texts: OperatorTexts) -> str:
    """Return the system message, the same for every strategy of a run: it shows the run's
    texts of the three change sizes, and the strategies' limits."""
    return SYSTEM_MESSAGE.format(
        window=settings.window,
        threshold=settings.threshold,
        direction_cap=settings.direction_cap,
        max_code_chars=settings.strategy_max_chars,
        select_seconds=settings.select_timeout,
        observe_seconds=settings.observe_timeout,
        max_inspirations=MAX_INSPIRATIONS,
        free_text=operator_texts.text("free"),
        refine_text=operator_texts.refine.strip(),
        diverge_text=operator_texts.diverge.strip(),
    )


def run_section(store: Store, iteration: int, iterations: int, max_result_chars: int) -> str:
    """Return the section on the run so far: where it is, the counts by status, the best scores,
    and the best solution's results (left out when it has none)."""
    counts = ", ".join(
        f"{count} {status.value}" for status, count in store.counts_by_status().items()
    )
    scores = sorted((solution.score or 0.0 for solution in store.working()), reverse=True)
    best_scores = ", ".join(format_score(score) for score in scores[:SHOWN_SCORES])
    section = (
        f"# The run so far\n"
        f"Iteration {iteration} of {iterations}. Best score: {format_score(store.best_score())}.\n"
        f"Solutions: {len(store.all())} ({counts}). The best scores: {best_scores}."
    )
    best = store.best()
    results = results_text(best.result, max_result_chars) if best is not None else ""
    if not results:
        return section
    # Without the results, the model reads a normalised score as the raw quantity (Milestone 1)
    return f"{section}\nThe best solution's results: {results}"


def current_strategy_section(current: StrategyRecord, score: float | None) -> str:
    """Return the section on the current strategy: its direction, its score and its code."""
    return (
        f"# Current strategy\n"
        f"Direction: {current.direction or 'none'}\n"
        f"Score: {format_score(score)} (the sum of the gains its children made over the best "
        f"score; when none beat it, how close the nearest came)\n"
        f"```python\n{(current.code or '').rstrip()}\n```"
    )
