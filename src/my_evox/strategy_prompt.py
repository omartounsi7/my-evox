"""The strategy prompt of Appendix B: what the strategy model is asked when a strategy ends.

The system message, the same for the whole run (D31), says what a strategy is; how the search
works: the replacement rules, what the solution LLM sees, and the run's texts of the three
change sizes (D13: the direction never says how far to move); how strategies are scored (J,
D24, in words); what to write, with the interface of the class EvolvedSearchStrategy; the
constraints; and the reply format. With K = 1, it leaves out the starvation rule, which never
fires before stagnation (D25). In D4's ablations, where strategies write no direction, it asks
for none: the passages on directions are those of the setting.

The user message, new for each strategy, gives in this order: the problem's description; the
run so far (its records, and its solutions by status); the population statistics (D30); the 5
best solutions, by score, description and results, without code; the strategy to revise (D27),
with its champion's code; the other past strategies (D28); the task. Each strategy is shown with
its direction, score, how it ended, records and near misses, outcomes per change size, champion
and deployment, all from its own children, and its code. With K = 1 there is no block of other
active strategies.
"""

from dataclasses import dataclass

from my_evox.operators import OperatorTexts
from my_evox.problem import EVOLVED, NO_DIRECTION, STATIC, Problem, StrategySettings
from my_evox.prompt import Prompt
from my_evox.records import StrategyRecord, format_score
from my_evox.solution_prompt import code_block, results_text
from my_evox.statistics import Population
from my_evox.store import Store
from my_evox.strategies import MAX_INSPIRATIONS, MAX_STRIKES

# How many of the best solutions the user message shows (D31)
SHOWN_SOLUTIONS = 5

SYSTEM_MESSAGE = """\
You design search strategies for an evolutionary system that improves solutions to a problem.
A strategy decides, at each iteration of the search, which solution the solution LLM improves
(the parent), which other solutions it sees (the inspirations), and how big a change it asks
for.{intro_direction}

# How the search works
- Each iteration, the active strategy picks a parent, inspirations and a change size; the
  solution LLM writes one child from them; the child is evaluated and stored.
- {portfolio}
- A new strategy is judged once it has {window} children. It is replaced when none of its last
  {window} children sets a record: a new best score, above the best before it by more than
  {tau_percent:g}% of that best score's size (and by more than {tau_floor:g}). A new best by
  less is not a record. It is replaced too when its code fails {max_strikes} times while it
  runs.{starvation}
- The solution LLM sees, in this order: {seen}
- The change size is one of these texts, chosen by your code at each iteration:
## free
{free_text}
## refine
{refine_text}
## diverge
{diverge_text}

# How strategies are scored
Your score is the sum of the gains of the records your children set, each gain measured
against the run's best score at the moment the child was made. If you set no record, it is
the gain of your best child instead: negative or near 0, how close you came. It is weighted
by the best score b when you started, by 1 + ln(1 + max(0, b)), and divided by the square root
of your number of iterations.

# What you write
{what_you_write}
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
   random module are already defined, as in the strategies' code shown; import anything else
   you use.

# Constraints
- No LLM calls, no file or network access, imports from Python's standard library only; at
  most {max_code_chars} characters of code.
- select() must return within {select_seconds:g} s, observe() within {observe_seconds:g} s.
  Never choose a failed solution as parent or inspiration.
- Avoid always picking the same parent; keep it simple: the population is small.

# Reply format
<ANALYSIS>
...
</ANALYSIS>
{reply_direction}```python
the complete class
```"""

# The passages of the system message that depend on where directions come from (D4): the
# opening's last sentence, what the solution LLM sees, what to write, and the reply's parts
INTRO_DIRECTION = {
    EVOLVED: (
        " It also gives the solution LLM one direction: what the search should pursue while"
        " the\nstrategy is active."
    ),
    STATIC: """ The solution LLM also gets one direction for the whole run, written at its start:
strategies write none.""",
    NO_DIRECTION: "",
}
SEEN = {
    EVOLVED: """your direction, the inspirations with their scores,
  results and code, the parent, and the change size. It never sees your code.""",
    STATIC: """the run's direction, the inspirations with their
  scores, results and code, the parent, and the change size. It never sees your code.""",
    NO_DIRECTION: """the inspirations with their scores, results and
  code, the parent, and the change size. It never sees your code.""",
}
WHAT_YOU_WRITE_WITH_DIRECTION = """\
1. A short analysis of the run: what has worked, what has not, what could work. Claim only
   what the numbers shown support. End it with how your direction differs from the direction
   of the strategy you revise, and why.
2. One direction for the solution LLM: what to pursue, in at most {direction_cap} characters.
   General enough that children made from different parents still differ; concrete enough to
   act on. It must not contradict the problem's rules. It never says how far to move from the
   parent (keep the structure, rewrite it): the change size says that.
3. The class EvolvedSearchStrategy, which serves your direction, with three methods:"""
WHAT_YOU_WRITE_WITHOUT_DIRECTION = """\
1. A short analysis of the run: what has worked, what has not, what could work. Claim only
   what the numbers shown support. End it with how your strategy differs from the strategy
   you revise, and why.
2. The class EvolvedSearchStrategy, with three methods:"""
REPLY_DIRECTION = "<DIRECTION>\n...\n</DIRECTION>\n"

# The user message's last section, when strategies write no direction (D4)
TASK_WITHOUT_DIRECTION = "# Task\nAnalyse the run, then write a new strategy class."

# The prompt asking for the static direction of D4's ablation, written at the start of the
# run from the problem alone
STATIC_DIRECTION_SYSTEM = """\
You guide an evolutionary search that improves programs solving a problem. A solution LLM
writes each new program from a parent program, some other solutions, and the size of the
change to make. You write one direction for the whole search: what it should pursue. It is
shown in every request to the solution LLM, and never changes.
- Write it in at most {direction_cap} characters.
- General enough that programs made from different parents still differ; concrete enough to
  act on. It must not contradict the problem's rules. It never says how far to move from the
  parent (keep the structure, rewrite it): the change size says that.

# Reply format
<DIRECTION>
...
</DIRECTION>"""

# The user message's last section
TASK = "# Task\nAnalyse the run, then write a new direction and the class that serves it."

# What the strategy model is told when its strategy fails its checks (D34, Appendix B)
REPAIR_MESSAGE = "Your strategy failed: {error}. Reply again in the same format."


@dataclass(frozen=True)
class RunSoFar:
    """The run, as the user message shows it."""

    # Every solution of the run
    store: Store
    # The same solutions, with their ranks, gains and records
    population: Population
    # The iteration just completed, and the run's iterations in all
    iteration: int
    iterations: int
    # K * W: the run's last iterations the statistics describe (D30)
    window: int
    # Each deployed strategy's number, by its id
    numbers: dict[str, int]
    # The active strategies, each in its current state; shown when K > 1 (D19)
    actives: tuple[StrategyRecord, ...] = ()


def repair_message(error: str) -> str:
    """Return the message that sends a failed strategy back to the strategy model, in the same
    conversation (D34)."""
    return REPAIR_MESSAGE.format(error=error.strip().rstrip("."))


def build(
    system: str,
    problem: Problem,
    run: RunSoFar,
    parent: StrategyRecord,
    others: list[StrategyRecord],
) -> Prompt:
    """Return the prompt asking for a new strategy, revising parent, others shown besides.

    system is the run's system message (system_message).
    """
    evolved = problem.strategies.directions == EVOLVED
    sections = [
        f"# Problem\n{problem.description.strip()}\nHigher scores are better.",
        run_section(run),
        statistics_section(run),
        best_solutions_section(run.store, problem.prompt.max_result_chars),
        active_strategies_section(run, problem.strategies.active_strategies, evolved),
        revised_strategy_section(parent, run, problem.language, evolved),
        past_strategies_section(others, run, evolved),
        TASK if evolved else TASK_WITHOUT_DIRECTION,
    ]
    return Prompt(system=system, user="\n\n".join(section for section in sections if section))


def system_message(settings: StrategySettings, operator_texts: OperatorTexts) -> str:
    """Return the system message, the same for every strategy of a run: it shows the run's
    replacement rules, its texts of the three change sizes, and the strategies' limits; and
    asks for a direction only when strategies write theirs (D4)."""
    directions = settings.directions
    evolved = directions == EVOLVED
    what = WHAT_YOU_WRITE_WITH_DIRECTION if evolved else WHAT_YOU_WRITE_WITHOUT_DIRECTION
    return SYSTEM_MESSAGE.format(
        portfolio=portfolio_rule(settings.active_strategies),
        starvation=starvation_rule(settings),
        intro_direction=INTRO_DIRECTION[directions],
        seen=SEEN[directions],
        what_you_write=what.format(direction_cap=settings.direction_cap),
        reply_direction=REPLY_DIRECTION if evolved else "",
        window=settings.window,
        tau_percent=100 * settings.tau_relative,
        tau_floor=settings.tau_floor,
        max_strikes=MAX_STRIKES,
        direction_cap=settings.direction_cap,
        max_code_chars=settings.strategy_max_chars,
        select_seconds=settings.select_timeout,
        observe_seconds=settings.observe_timeout,
        max_inspirations=MAX_INSPIRATIONS,
        free_text=operator_texts.text("free"),
        refine_text=operator_texts.refine.strip(),
        diverge_text=operator_texts.diverge.strip(),
    )


def portfolio_rule(active_strategies: int) -> str:
    """Return the system message's rule on how many strategies are active at once (D19)."""
    if active_strategies == 1:
        return "One strategy is active at a time, and every solution of the run is in one pool."
    return (
        f"Up to {active_strategies} strategies are active at once and share one pool of\n"
        "  solutions; each is judged and replaced on its own."
    )


def starvation_rule(settings: StrategySettings) -> str:
    """Return the system message's starvation rule (D25), left out with one strategy active,
    where stagnation always comes first."""
    if settings.active_strategies == 1:
        return ""
    run_window = settings.active_strategies * (settings.window or 0)
    return (
        f" And it is replaced when it sets no record during the run's last {run_window}\n"
        "  iterations, those of the other strategies included."
    )


def run_section(run: RunSoFar) -> str:
    """Return the section on the run so far: where it is, its records, and its solutions by
    status."""
    store = run.store
    counts = ", ".join(
        f"{count} {status.value}" for status, count in store.counts_by_status().items()
    )
    return (
        f"# The run so far\n"
        f"Iteration {run.iteration} of {run.iterations}. Best score: "
        f"{format_score(store.best_score())}.\n"
        f"Records: {run.population.run_records_text(run.numbers)}\n"
        f"Solutions: {len(store.all())} ({counts})"
    )


def statistics_section(run: RunSoFar) -> str:
    """Return the population statistics (D30): the whole population's, then those of the run's
    last K * W iterations."""
    population = run.population
    return "\n".join(
        [
            "# Population statistics",
            *population.summary_lines(),
            f"The run's last {run.window} iterations:",
            *population.window_lines(run.iteration, run.window, run.numbers),
        ]
    )


def best_solutions_section(store: Store, max_result_chars: int) -> str:
    """Return the SHOWN_SOLUTIONS best solutions, by score, description and results (each cut
    to max_result_chars), without code: which approaches exist."""
    # sorted keeps the order of equal scores: the earlier first.
    best = sorted(store.working(), key=lambda solution: -(solution.score or 0.0))
    lines = ["# Best solutions"]
    for solution in best[:SHOWN_SOLUTIONS]:
        lines.append(
            f"- {format_score(solution.score)}: {solution.description or 'no description'}"
        )
        # Without the results, the model reads a normalised score as the raw quantity (Milestone 1)
        results = results_text(solution.result, max_result_chars)
        if results:
            lines.append(f"  Results: {results}")
    return "\n".join(lines)


def active_strategies_section(run: RunSoFar, active_strategies: int, evolved: bool) -> str:
    """Return the section on the strategies active as the new one is written, with the
    instruction to complement them (Appendix B): each one's direction (when strategies write
    theirs, D4), score so far and share of the run's last K * W iterations. Left out when
    K = 1, or no strategy is active."""
    if active_strategies == 1 or not run.actives:
        return ""
    children = run.population.children_between(run.iteration - run.window + 1, run.iteration)
    lines = ["# Active strategies"]
    for active in run.actives:
        chosen = sum(child.strategy_id == active.id for child in children)
        share = 100 * chosen / len(children) if children else 0.0
        lines.append(f"## Strategy {active.number}")
        if evolved:
            lines.append(f"Direction: {active.direction or 'none'}")
        lines.append(
            f"Score: {format_score(active.score)}; share of the run's last {run.window} "
            f"iterations: {share:.0f}%"
        )
    what = "direction" if evolved else "strategy"
    lines.append(f"Write a {what} that complements theirs instead of repeating them.")
    return "\n".join(lines)


def revised_strategy_section(
    parent: StrategyRecord, run: RunSoFar, language: str, evolved: bool = True
) -> str:
    """Return the section on the strategy to revise: what any past strategy shows, with its
    champion's code before its own, so that the model sees what its direction produced."""
    lines = ["# Strategy to revise", *strategy_lines(parent, run, evolved)]
    if parent.champion is not None:
        lines.append(code_block(run.store.get(parent.champion["id"]).code, language))
    lines.append(code_block(parent.code or "", "python"))
    return "\n".join(lines)


def past_strategies_section(
    others: list[StrategyRecord], run: RunSoFar, evolved: bool = True
) -> str:
    """Return the section on the other past strategies; empty when there are none."""
    if not others:
        return ""
    parts = ["# Other past strategies"]
    for other in others:
        lines = [f"## Strategy {other.number}", *strategy_lines(other, run, evolved)]
        parts.append("\n".join([*lines, code_block(other.code or "", "python")]))
    return "\n\n".join(parts)


def strategy_lines(strategy: StrategyRecord, run: RunSoFar, evolved: bool = True) -> list[str]:
    """Return what the prompt says of a past strategy, from its own children: its direction
    (when strategies write theirs, D4), score, iterations and how it ended, records and near
    misses, outcomes per change size, champion and deployment."""
    population = run.population
    children = population.strategy_children(strategy.id)
    direction = [f"Direction: {strategy.direction or 'none'}"] if evolved else []
    return [
        *direction,
        f"Score: {format_score(strategy.score)}; iterations: {len(children)}; "
        f"ended: {strategy.reason or 'still active'}",
        population.records_text(children),
        population.change_size_text(children),
        f"Champion: {champion_text(strategy, run.store)}",
        f"Deployment: {population.deployment_text(strategy.id)}",
    ]


def static_direction_prompt(problem_description: str, direction_cap: int) -> Prompt:
    """Return the prompt asking for the static direction of D4's ablation, from the problem
    alone."""
    return Prompt(
        system=STATIC_DIRECTION_SYSTEM.format(direction_cap=direction_cap),
        user=f"# Problem\n{problem_description.strip()}\nHigher scores are better.\n\n"
        "# Task\nWrite the direction.",
    )


def champion_text(strategy: StrategyRecord, store: Store) -> str:
    """Return a strategy's champion (D26): its score, whether it set a new best for the run,
    and its description."""
    champion = strategy.champion
    if champion is None:
        return "none, no child works"
    description = store.get(champion["id"]).description or "no description"
    new_best = ", a new best for the run" if champion["new_best"] else ""
    return f"score {format_score(champion['score'])}{new_best}; {description}"
