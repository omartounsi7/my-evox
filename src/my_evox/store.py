"""The Store: every solution of the run, kept in memory in the order it was added (D40).

The framework alone adds solutions. Strategies never touch the store: they read a view of it,
a tuple of frozen records, so that nothing they do can change a solution (D11).

The store also knows which solution first had each fingerprint, for the duplicate check (D33,
D40). Rejected solutions are left out of it: they were never evaluated, and their code is the
reply's, which may differ from the code the checks would have evaluated only by its comments,
the evolve-block markers among them.
"""

import math
from dataclasses import dataclass

from my_evox.records import Solution, Status


@dataclass(frozen=True)
class SolutionInView:
    """What a strategy sees of a working solution, for now: its id, score and code."""

    id: str
    score: float
    code: str


class Store:
    """Every solution of the run, by id."""

    def __init__(self) -> None:
        # Every solution, by id; a dict keeps the order in which they were added
        self.solutions: dict[str, Solution] = {}
        # The id of the first solution with each fingerprint, rejected solutions left out
        self.fingerprints: dict[str, str] = {}

    def add(self, solution: Solution) -> None:
        """Keep a new solution. Raises ValueError if its id is already taken."""
        if solution.id in self.solutions:
            raise ValueError(f"the store already holds a solution with the id {solution.id}")
        self.solutions[solution.id] = solution
        if solution.fingerprint is None or solution.result.status is Status.REJECTED:
            return
        self.fingerprints.setdefault(solution.fingerprint, solution.id)

    def get(self, solution_id: str) -> Solution:
        """Return the solution with this id. Raises KeyError if there is none."""
        return self.solutions[solution_id]

    def all(self) -> list[Solution]:
        """Return every solution, in the order they were added."""
        return list(self.solutions.values())

    def best(self) -> Solution | None:
        """Return the working solution with the highest score, or None if none works.

        On a tie, the earliest one wins.
        """
        best_solution = None
        best_score = -math.inf
        for solution in self.solutions.values():
            if solution.score is not None and solution.score > best_score:
                best_solution, best_score = solution, solution.score
        return best_solution

    def best_score(self) -> float:
        """Return the highest score of a working solution; minus infinity if none works."""
        best = self.best()
        if best is None or best.score is None:
            return -math.inf
        return best.score

    def view(self) -> tuple[SolutionInView, ...]:
        """Return what strategies may read: the working solutions, in the order they were added.

        Solutions whose status is not ok are left out, so that no strategy can choose one.
        """
        entries = []
        for solution in self.solutions.values():
            if solution.result.works and solution.score is not None:
                entries.append(SolutionInView(solution.id, solution.score, solution.code))
        return tuple(entries)

    def counts_by_status(self) -> dict[Status, int]:
        """Return how many solutions ended with each status, in Status's order, leaving out
        the statuses no solution has."""
        counts = {status: 0 for status in Status}
        for solution in self.solutions.values():
            counts[solution.result.status] += 1
        return {status: count for status, count in counts.items() if count > 0}
