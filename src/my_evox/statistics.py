"""Population statistics (D30): what the strategy model is told about the population, all of it
written by the framework.

skydiscover's set (search/base_database.py's get_statistics, formatted as
context_builder/evox/formatters.py's format_population_state does), cut to the run's last K * W
iterations as skydiscover intends (its code uses the last 100, §13.1), without its dead
SOTA line (§13.11), with the failed children counted (skydiscover never stores them), and with
two more lines: the outcomes per change size and the failures by status. Iterations without
improvement are measured with tau (D25), as records are. Statistics about one strategy use
only its own children.

Each archive entry also stores a short vector of normalized statistics, at the start and end of
its deployment, for analysis: the gap between the best and the median score, the iterations
since the last record, how concentrated the recent parent choices are, and the share of the
budget used. Each is between 0 and 1.
"""

import math
from collections import Counter
from collections.abc import Callable

from my_evox.records import Solution, format_score
from my_evox.strategies import CHANGE_SIZES
from my_evox.view import working_ranks

# How many of the best scores are listed (skydiscover's k)
TOP_SCORES = 20
# How many of a strategy's best children without a record are shown as its near misses
NEAR_MISSES = 3


def percentile(scores: list[float], share: float) -> float:
    """Return the percentile of sorted scores at share (0.5 for the median), interpolated
    linearly between the two nearest scores, as numpy's default does."""
    position = share * (len(scores) - 1)
    below = int(position)
    above = min(below + 1, len(scores) - 1)
    return scores[below] + (scores[above] - scores[below]) * (position - below)


def gains_over_best(solutions: list[Solution]) -> dict[str, tuple[float, float]]:
    """Return each working solution's gain over the run's best score just before it, with
    that best score, by id (D23). The first working solution, the initial program, has none."""
    gains: dict[str, tuple[float, float]] = {}
    best: float | None = None
    for solution in solutions:
        score = solution.score
        if score is None:
            continue
        if best is not None:
            gains[solution.id] = (score - best, best)
        best = score if best is None else max(best, score)
    return gains


class Population:
    """The run's solutions, oldest first, with what the statistics compute from all of them."""

    def __init__(self, solutions: list[Solution], tau: Callable[[float], float]) -> None:
        self.solutions: list[Solution] = solutions
        self.by_id: dict[str, Solution] = {solution.id: solution for solution in solutions}
        # Each working solution's rank, 1 for the best
        self.ranks: dict[str, int] = working_ranks(solutions)
        # Each working child's gain over the best score before it, with that best score
        self.gains: dict[str, tuple[float, float]] = gains_over_best(solutions)
        # The children that set a record: a gain above tau of the best score before it (D25)
        self.records: set[str] = {
            solution_id for solution_id, (gain, best) in self.gains.items() if gain > tau(best)
        }

    def summary_lines(self) -> list[str]:
        """Return the lines on the whole population: its size, its scores' distribution and
        tiers, its distinct scores, its children per parent, and its best scores."""
        scores = sorted(solution.score for solution in self.solutions if solution.score is not None)
        lines = [f"- Population size: {len(self.solutions)}"]
        if not scores:
            return [*lines, "- No solution works."]
        q75, q50, q25 = (percentile(scores, share) for share in (0.75, 0.5, 0.25))
        best_scores = ", ".join(format_score(score) for score in scores[::-1][:TOP_SCORES])
        return [
            *lines,
            f"- Scores: best {format_score(scores[-1])}, 75th percentile {format_score(q75)}, "
            f"median {format_score(q50)}, 25th percentile {format_score(q25)}, "
            f"worst {format_score(scores[0])}",
            f"- Score tiers: {tiers_text(scores, q75, q50, q25)}",
            f"- Distinct scores (to 4 decimals): {len({round(score, 4) for score in scores})}",
            f"- Children per parent, on average: {self.children_per_parent():.1f}",
            f"- The {min(len(scores), TOP_SCORES)} best scores: {best_scores}",
        ]

    def children_per_parent(self) -> float:
        """Return the children of each distinct parent, on average; 0 before any child."""
        parents = [solution.parent_id for solution in self.solutions if solution.parent_id]
        return len(parents) / len(set(parents)) if parents else 0.0

    def window_lines(self, iteration: int, window: int, numbers: dict[str, int]) -> list[str]:
        """Return the lines on the run's last window iterations up to iteration, every
        strategy's children included: the execution trace, the trajectory, the iterations since
        the last record, the most reused parent and inspiration, the outcomes per change size,
        and the failures. numbers gives each strategy's number by its id."""
        children = self.children_between(iteration - window + 1, iteration)
        if not children:
            return [f"- No child in the last {window} iterations."]
        trajectory = ", ".join(self.score_text(child.id) for child in children)
        parents = ", ".join(self.score_text(child.parent_id or "") for child in children)
        return [
            "- Execution trace:",
            *(f"  - {self.trace_text(child, numbers)}" for child in children),
            f"- Children's scores, in order: {trajectory}",
            f"- Their parents' scores: {parents}",
            f"- Iterations since the last record: {iteration - self.last_record_iteration()}",
            self.reuse_line(children),
            f"- {self.change_size_text(children)}",
            f"- Failures: {failures_text(children)}",
        ]

    def children_between(self, first: int, last: int) -> list[Solution]:
        """Return the children of iterations first to last, in order."""
        return [
            solution
            for solution in self.solutions
            if solution.parent_id is not None and first <= solution.iteration <= last
        ]

    def score_text(self, solution_id: str) -> str:
        """Return a solution's score, or its status if it does not work."""
        solution = self.by_id[solution_id]
        if solution.score is None:
            return solution.result.status.value
        return format_score(solution.score)

    def trace_text(self, child: Solution, numbers: dict[str, int]) -> str:
        """Return one iteration of the execution trace: its strategy and change size, its
        parent's and inspirations' scores, and what the child scored."""
        number = numbers.get(child.strategy_id or "", "?")
        parent = self.score_text(child.parent_id or "")
        inspirations = ", ".join(self.score_text(other) for other in child.inspiration_ids)
        return (
            f"Iteration {child.iteration}, strategy {number}, {child.change}: parent {parent}, "
            f"inspirations {inspirations or 'none'} -> {self.outcome_text(child)}"
        )

    def outcome_text(self, child: Solution) -> str:
        """Return what a child scored, and how that compares with its parent and the best: a
        new best too small for a record is said to be one (Milestone 4: an analysis took one
        for a record)."""
        score = child.score
        if score is None:
            return child.result.status.value
        if child.id in self.records:
            return f"{format_score(score)}, a record"
        if self.gains[child.id][0] > 0:
            return f"{format_score(score)}, a new best, not a record"
        parent_score = self.by_id[child.parent_id or ""].score or 0.0
        if score == parent_score:
            return f"{format_score(score)}, equal to its parent"
        side = "above" if score > parent_score else "below"
        return f"{format_score(score)}, {side} its parent"

    def run_records_text(self, numbers: dict[str, int]) -> str:
        """Return the run's records, in order: each one's iteration, score, gain and strategy;
        numbers gives each strategy's number by its id."""
        records = sorted((self.by_id[record] for record in self.records), key=by_iteration)
        parts = []
        for record in records:
            number = numbers.get(record.strategy_id or "", "?")
            gain = self.gains[record.id][0]
            score = format_score(record.score)
            parts.append(f"iteration {record.iteration}, {score} ({gain:+.6f}), strategy {number}")
        return "; ".join(parts) or "none"

    def last_record_iteration(self) -> int:
        """Return the iteration of the run's last record; 0 before any."""
        iterations = [self.by_id[solution_id].iteration for solution_id in self.records]
        return max(iterations, default=0)

    def reuse_line(self, children: list[Solution]) -> str:
        """Return the line on the most reused parent and inspiration among children: their
        share of the children (with inspirations, for an inspiration), score and rank."""
        parents = [child.parent_id or "" for child in children]
        inspired = [child for child in children if child.inspiration_ids]
        inspirations = [other for child in inspired for other in child.inspiration_ids]
        parent_text = self.reused_text(parents, len(children))
        return f"- Most reused parent: {parent_text}; most reused inspiration: " + (
            self.reused_text(inspirations, len(inspired)) if inspirations else "none"
        )

    def reused_text(self, ids: list[str], among: int) -> str:
        """Return the most frequent of ids: its share of among, its score and its rank."""
        top, count = Counter(ids).most_common(1)[0]
        rank = self.ranks.get(top)
        return f"{100 * count / among:.0f}% of them, score {self.score_text(top)}, rank {rank}"

    def change_size_text(self, children: list[Solution]) -> str:
        """Return the outcomes of children per change size: how many, their mean rank among
        the working solutions, and how many set a record."""
        parts = []
        for change in CHANGE_SIZES:
            chosen = [child for child in children if child.change == change]
            ranks = [self.ranks[child.id] for child in chosen if child.id in self.ranks]
            mean = f"mean rank {sum(ranks) / len(ranks):.1f}" if ranks else "none works"
            records = sum(child.id in self.records for child in chosen)
            text = f"children {len(chosen)}, {mean}, records {records}" if chosen else "none"
            parts.append(f"{change}: {text}")
        return "Outcomes per change size: " + "; ".join(parts)

    def strategy_children(self, strategy_id: str) -> list[Solution]:
        """Return a strategy's own children, in the order they were stored: with several
        workers, not always the order of their iterations."""
        return [solution for solution in self.solutions if solution.strategy_id == strategy_id]

    def records_text(self, children: list[Solution]) -> str:
        """Return the gains of the children's records, and of their NEAR_MISSES best other
        working children, each raw and as a share of the best score before it."""
        gained = [child.id for child in children if child.id in self.gains]
        records = [child_id for child_id in gained if child_id in self.records]
        misses = sorted(
            (child_id for child_id in gained if child_id not in self.records),
            key=lambda child_id: -self.gains[child_id][0],
        )[:NEAR_MISSES]
        return f"Records: {self.gains_text(records)}; near misses: {self.gains_text(misses)}"

    def gains_text(self, child_ids: list[str]) -> str:
        """Return the children's gains, each raw and as a percentage of the best before it."""
        parts = []
        for child_id in child_ids:
            gain, best = self.gains[child_id]
            share = f" ({100 * gain / abs(best):+.2f}%)" if best != 0 else ""
            parts.append(f"{gain:+.6f}{share}")
        return ", ".join(parts) or "none"

    def deployment_text(self, strategy_id: str) -> str:
        """Return the summary of a strategy's deployment: its iterations, its children by
        status, its records, and the run's best score before and after it."""
        children = self.strategy_children(strategy_id)
        if not children:
            return "no child yet"
        # Its lowest and highest iterations, not its first and last children stored: with
        # several workers, children finish out of order (Milestone 5: a strategy that began at
        # iteration 22 was said to begin at 23, the first of its children to finish).
        iterations = [child.iteration for child in children]
        first, last = min(iterations), max(iterations)
        statuses = Counter(child.result.status.value for child in children)
        counts = ", ".join(f"{count} {status}" for status, count in statuses.items())
        records = sum(child.id in self.records for child in children)
        before, after = self.best_until(first - 1), self.best_until(last)
        return (
            f"iterations {first} to {last}, {len(children)} children ({counts}), "
            f"records {records}; the run's best score went from {before} to {after}"
        )

    def best_until(self, iteration: int) -> str:
        """Return the run's best score once iteration was complete."""
        scores = [
            solution.score
            for solution in self.solutions
            if solution.score is not None and solution.iteration <= iteration
        ]
        return format_score(max(scores, default=None))


def by_iteration(solution: Solution) -> int:
    """Sort solutions by the iteration that made them."""
    return solution.iteration


def tiers_text(scores: list[float], q75: float, q50: float, q25: float) -> str:
    """Return the share of the scores in each of the four tiers, with the tiers' bounds: a
    tier holds the scores from its lower bound, included, to its upper one, left out."""
    low, middle, high = format_score(q25), format_score(q50), format_score(q75)
    tiers = [
        (f"top (score >= {high})", q75, math.inf),
        (f"upper middle ({middle} <= score < {high})", q50, q75),
        (f"lower middle ({low} <= score < {middle})", q25, q50),
        (f"bottom (score < {low})", -math.inf, q25),
    ]
    shares = []
    for name, lower, upper in tiers:
        share = 100 * sum(1 for score in scores if lower <= score < upper) / len(scores)
        shares.append(f"{name} {share:.0f}%")
    return ", ".join(shares)


def failures_text(children: list[Solution]) -> str:
    """Return how many children did not work, by status; "none" when every one worked."""
    failed = Counter(child.result.status.value for child in children if child.score is None)
    return ", ".join(f"{count} {status}" for status, count in failed.items()) or "none"


def best_median_gap(solutions: list[Solution]) -> float:
    """Return how far the median score lies below the best, as a share of the scores' range:
    0 when half the population ties with the best, 1 when the median is the worst."""
    scores = sorted(solution.score for solution in solutions if solution.score is not None)
    if not scores or scores[-1] == scores[0]:
        return 0.0
    return (scores[-1] - percentile(scores, 0.5)) / (scores[-1] - scores[0])


def parent_concentration(solutions: list[Solution], iteration: int, window: int) -> float:
    """Return the share of the most used parent among the children of the last window
    iterations up to iteration; 0 when there are none."""
    recent = [
        solution.parent_id
        for solution in solutions
        if solution.parent_id is not None and iteration - window < solution.iteration <= iteration
    ]
    if not recent:
        return 0.0
    return Counter(recent).most_common(1)[0][1] / len(recent)


def state_vector(
    solutions: list[Solution],
    iteration: int,
    iterations: int,
    last_record_iteration: int,
    window: int,
) -> dict[str, float]:
    """Return D30's vector once iteration is complete (0 before the first): the run's counts
    are shares of its iterations, the parents' concentration is over its last W iterations."""
    return {
        "best_median_gap": best_median_gap(solutions),
        "since_record": (iteration - last_record_iteration) / iterations,
        "parent_concentration": parent_concentration(solutions, iteration, window),
        "budget_used": iteration / iterations,
    }
