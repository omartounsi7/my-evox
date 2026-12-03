"""The lines a run logs: one per iteration, the strategy level's events, the details verbose
shows, and the lines of the end-of-run summary.
"""

from collections import Counter

from my_evox.records import Solution, StrategyRecord, Usage, format_score
from my_evox.store import Store
from my_evox.strategies import Selection

# The longest error or direction shown on a line; the run folder's files keep the whole text
MAX_SHOWN_CHARS = 150


def iteration_line(
    iteration: int,
    iterations: int,
    child: Solution,
    best: float,
    strategy_number: int,
    strategy_score: float | None,
) -> str:
    """Return the line printed after an iteration.

    It shows the child's score, or its status and error; the best score; and the active
    strategy with its score J (D24).
    """
    if child.result.works:
        outcome = f"score {format_score(child.score)}"
    else:
        outcome = f"{child.result.status.value}: {short_error(child.result.error or '')}"
    strategy = f"strategy {strategy_number}, J = {format_score(strategy_score)}"
    return f"iteration {iteration}/{iterations}: {outcome}; best {format_score(best)}; {strategy}"


def skipped_line(iteration: int, iterations: int, reason: str) -> str:
    """Return the line printed when an iteration is skipped, saying why."""
    return f"iteration {iteration}/{iterations}: skipped: {short_error(reason)}"


def other_models_line(before: dict[str, list[str]], now: dict[str, list[str]]) -> str:
    """Return the warning printed when a continued run's models are not its last session's."""
    changes = [
        f"{role}: {', '.join(before.get(role, []))} -> {', '.join(models)}"
        for role, models in now.items()
        if before.get(role) != models
    ]
    return "Warning: the models are not the last session's (" + "; ".join(changes) + ")"


def continuing_line(completed: int, iterations: int, best: Solution | None, dropped: int) -> str:
    """Return the line printed when a run is continued (D42)."""
    score = format_score(best.score if best else None)
    line = f"Continuing the run: {completed} of {iterations} iterations done, best {score}"
    if dropped:
        line += f"; {dropped} children of unfinished iterations dropped, to be done again"
    return line


def ctrl_c_line(in_flight: int) -> str:
    """Return the line printed after the first Ctrl+C (ME-D53)."""
    return (
        f"Ctrl+C: no new iteration starts; the {in_flight} in progress finish and are saved. "
        "Press Ctrl+C again to stop at once."
    )


def error_line(iteration: int, iterations: int, error: str) -> str:
    """Return the line printed when an iteration ends in an error before it has a child."""
    return f"iteration {iteration}/{iterations}: error: {short_error(error)}"


def stagnated_line(strategy_number: int, strategy_score: float | None, window: int) -> str:
    """Return the line printed when the active strategy stagnates (D25)."""
    return (
        f"strategy {strategy_number} stagnated: none of its last {window} children set a "
        f"record (J = {format_score(strategy_score)}); writing a new strategy"
    )


def starved_line(strategy_number: int, run_window: int) -> str:
    """Return the line printed when an active strategy starves (D25)."""
    return (
        f"strategy {strategy_number} starved: no record of its own in the run's last "
        f"{run_window} iterations; writing a new strategy"
    )


def deployed_line(strategy_number: int, direction: str | None) -> str:
    """Return the line printed when a new strategy is deployed, with its direction."""
    return f"strategy {strategy_number} deployed; its direction: {one_line(direction or 'none')}"


def rejected_line(strategy_number: int, error: str, consequence: str) -> str:
    """Return the line printed when a new strategy fails its checks, saying why and what
    comes next."""
    return f"strategy {strategy_number} rejected: {short_error(error)}; {consequence}"


def vacated_line(strategy_number: int) -> str:
    """Return the line printed when an active strategy is retired while others run (D22)."""
    return (
        f"strategy {strategy_number} is retired; its replacement is written while the other "
        "strategies run"
    )


def initial_again_line(error: str) -> str:
    """Return the line printed when the initial program gets no score, and is evaluated again."""
    return f"the initial program gets no score ({one_line(error)}); evaluating it again"


def filling_line(slot: int) -> str:
    """Return the line printed when an empty slot is filled with a new strategy (D21)."""
    return f"slot {slot} is empty: writing a new strategy"


def empty_slot_line(strategy_number: int, window: int) -> str:
    """Return the line printed when no strategy could replace a retired one, with several
    active: its slot stays empty until the next attempt (D34)."""
    return (
        f"strategy {strategy_number} is retired; its slot stays empty for {window} iterations "
        "before a new strategy is written"
    )


def another_trial_line(strategy_number: int) -> str:
    """Return the line printed when no new strategy passed its checks, and the stagnated one
    keeps running (D34)."""
    return f"strategy {strategy_number} keeps running for another trial"


def strategy_failed_line(strategy_number: int, error: str, consequence: str) -> str:
    """Return the line printed when the active strategy fails while it runs (D36)."""
    return f"strategy {strategy_number} failed: {short_error(error)}; {consequence}"


def same_parent_line(strategy_number: int, calls: int) -> str:
    """Return the line printed when a new strategy picks the same parent in every call of its
    trial: logged, not a reason to reject it (D32)."""
    return f"strategy {strategy_number} picked the same parent in all {calls} calls of its trial"


def struck_out_line(strategy_number: int, strikes: int, too_late: bool) -> str:
    """Return the line printed when the active strategy is retired for its strikes (D36):
    replaced by a new strategy, or by the random built-in when too few iterations remain."""
    if too_late:
        then = "too few iterations remain for a new strategy: the random built-in stands in"
    else:
        then = "writing a new strategy"
    return f"strategy {strategy_number} struck out after {strikes} strikes; {then}"


def stand_in_line(strategy_number: int) -> str:
    """Return the line printed when the random built-in stands in for a struck-out strategy
    whose replacement failed its checks (D34)."""
    return (
        f"the random built-in stands in for strategy {strategy_number}, as strategy 0, "
        "until a new strategy is written"
    )


def selection_line(iteration: int, selection: Selection, store: Store) -> str:
    """Return the detail logged for a selection: its parent, change size and inspirations."""
    parent = store.get(selection.parent_id)
    scores = [format_score(store.get(other).score) for other in selection.inspiration_ids]
    return (
        f"iteration {iteration}: parent {parent.id[:8]} (score {format_score(parent.score)}), "
        f"change {selection.change}, inspirations: {', '.join(scores) or 'none'}"
    )


def strategies_line(entries: list[StrategyRecord], rejected_attempts: int) -> str:
    """Return the summary's line on the strategies: how many were deployed, how they ended,
    and how many attempts at new ones failed their checks."""
    ended = Counter(entry.reason or "still active" for entry in entries)
    endings = ", ".join(f"{count} {reason}" for reason, count in ended.items())
    return (
        f"Strategies: {len(entries)} deployed ({endings}); {rejected_attempts} attempts rejected."
    )


def usage_line(label: str, usage: Usage) -> str:
    """Return the summary's line about the calls of one role or one model (D6)."""
    spent = f"${usage.cost:.4f}" if usage.cost is not None else "cost unknown"
    return (
        f"{label}: {usage.calls} calls, {usage.input_tokens} tokens in, "
        f"{usage.output_tokens} tokens out, {spent}"
    )


def short_error(error: str) -> str:
    """Return the last non-empty line of an error, which says what went wrong, cut to a length.

    A traceback ends with the exception and its message, the most useful line to show.
    """
    lines = [line.strip() for line in error.splitlines() if line.strip()]
    return cut(lines[-1] if lines else "(no message)")


def one_line(text: str) -> str:
    """Return text on one line, each run of spaces and line breaks made one space, then cut."""
    return cut(" ".join(text.split()))


def cut(text: str) -> str:
    """Return text cut to MAX_SHOWN_CHARS, ending with "..." when it was cut."""
    if len(text) <= MAX_SHOWN_CHARS:
        return text
    return text[: MAX_SHOWN_CHARS - 3] + "..."
