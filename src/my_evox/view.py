"""What a strategy reads (D15): a read-only view of the population, with facts computed for it.

select(view) receives a View:
    view.solutions     every stored solution, failed ones included, oldest first, each a
                       frozen SolutionInView
    view.working()     the working ones (status "ok"), the only possible parents and
                       inspirations; view.get(id) one solution by its id
    view.run           the run: the iteration about to be made, the iterations left, the best
                       score, the iterations since the last record, the active strategies
    view.strategy      the strategy itself: its iterations, whether it is in warm-up, its
                       records, and how many more of its children without a record would
                       retire it (D25)
and observe(child) receives the child as a SolutionInView.

Each solution's computed facts: its gain over its parent; its gain over the run's best score
just before it (g_i, D23); its rank among the working solutions; its number of children. They
are computed here from the solutions alone, so that a strategy's worker, which keeps its own copy
of the population from the children it observes, sees exactly what the run sees. The run's and
the strategy's facts come from the run with each select.

In Milestone 0 every strategy counted "children since the last record" itself, and badly: the
facts are computed once, here. Like the worker, this module needs Python's standard library
alone.
"""

from collections import Counter
from dataclasses import dataclass

from my_evox.records import Solution, Status


@dataclass(frozen=True)
class SolutionInView:
    """One stored solution, as strategies see it."""

    id: str
    code: str
    # What the program does, in the solution model's words; None if it gave none
    description: str | None
    # "ok", "rejected", "failed", "invalid", "timeout" or "error" (D33)
    status: str
    # None unless the status is "ok"
    score: float | None
    # The evaluator's other numbers, by name
    metrics: dict[str, float]
    # The solution it was written from, the others its prompt showed, the strategy that chose
    # them, and the change size asked for; None (or nothing) for the initial program
    parent_id: str | None
    inspiration_ids: tuple[str, ...]
    strategy_id: str | None
    change: str | None
    # The iteration that wrote it; 0 for the initial program
    iteration: int
    # Its score minus its parent's; None unless both work
    gain_over_parent: float | None
    # Its score minus the run's best score just before it (g_i, D23): above 0 for a new best;
    # None unless it works and a working solution came before it
    gain: float | None
    # 1 for the best working solution, 2 for the next, ...; None unless it works
    rank: int | None
    # How many stored solutions have it as their parent
    children: int

    def works(self) -> bool:
        """True when the solution works: its status is ok, and it has a score."""
        return self.status == Status.OK.value


@dataclass(frozen=True)
class RunFacts:
    """What a strategy sees of the run, before the iteration it selects for."""

    # The iteration about to be made
    iteration: int
    # The iterations left in the run, this one included
    iterations_left: int
    # The run's best score so far
    best_score: float
    # The iterations since the last record of the run, by any strategy
    iterations_since_record: int
    # How many strategies are active at once (K, D19)
    active_strategies: int


@dataclass(frozen=True)
class StrategyFacts:
    """What a strategy sees of itself."""

    # Its children so far
    iterations: int
    # True during its first W children, before it can be retired for stagnating (D20, D25)
    in_warm_up: bool
    # How many of its children set a record above tau (D23)
    records: int
    # How many more of its children without a record would retire it (D25)
    children_until_retired: int


@dataclass(frozen=True)
class View:
    """The read-only view select receives (D15)."""

    solutions: tuple[SolutionInView, ...]
    run: RunFacts
    strategy: StrategyFacts

    def working(self) -> tuple[SolutionInView, ...]:
        """Return the working solutions, oldest first: the only possible parents and
        inspirations."""
        return tuple(solution for solution in self.solutions if solution.works())

    def get(self, solution_id: str) -> SolutionInView:
        """Return the solution with this id. Raises KeyError if there is none."""
        for solution in self.solutions:
            if solution.id == solution_id:
                return solution
        raise KeyError(solution_id)


def solutions_in_view(solutions: list[Solution]) -> tuple[SolutionInView, ...]:
    """Return every solution, oldest first, with the facts computed from all of them."""
    scores = {solution.id: solution.score for solution in solutions}
    children = Counter(solution.parent_id for solution in solutions)
    ranks = working_ranks(solutions)
    entries = []
    best_before: float | None = None
    for solution in solutions:
        gain = None
        if solution.score is not None and best_before is not None:
            gain = solution.score - best_before
        parent_score = scores.get(solution.parent_id) if solution.parent_id else None
        gain_over_parent = None
        if solution.score is not None and parent_score is not None:
            gain_over_parent = solution.score - parent_score
        entries.append(in_view(solution, gain_over_parent, gain, ranks.get(solution.id), children))
        if solution.score is not None:
            best_before = (
                solution.score if best_before is None else max(best_before, solution.score)
            )
    return tuple(entries)


def child_in_view(solutions: list[Solution]) -> SolutionInView:
    """Return the last of the solutions, the child just stored, as strategies see it then."""
    return solutions_in_view(solutions)[-1]


def working_ranks(solutions: list[Solution]) -> dict[str, int]:
    """Return each working solution's rank by score, 1 for the best; on a tie, the earlier
    solution ranks first."""
    working = [solution for solution in solutions if solution.score is not None]
    # sorted keeps the order of equal scores: the earlier first.
    by_score = sorted(working, key=lambda solution: -(solution.score or 0.0))
    return {solution.id: rank for rank, solution in enumerate(by_score, start=1)}


def in_view(
    solution: Solution,
    gain_over_parent: float | None,
    gain: float | None,
    rank: int | None,
    children: Counter[str | None],
) -> SolutionInView:
    """Return a stored solution as strategies see it, with its computed facts."""
    return SolutionInView(
        id=solution.id,
        code=solution.code,
        description=solution.description,
        status=solution.result.status.value,
        score=solution.score,
        metrics=dict(solution.result.metrics),
        parent_id=solution.parent_id,
        inspiration_ids=tuple(solution.inspiration_ids),
        strategy_id=solution.strategy_id,
        change=solution.change,
        iteration=solution.iteration,
        gain_over_parent=gain_over_parent,
        gain=gain,
        rank=rank,
        children=children[solution.id],
    )
