"""The judge: how the active strategy is doing, from its children (D23 to D25).

Each child's gain is g = s - b, its score s minus the run's best score b just before it was
evaluated (D23); a failed child's gain is minus infinity. A child with g > tau(b) set a record,
where tau(b) = max(tau_relative * |b|, tau_floor) (D25): relative to the best score, so that the
test means the same on every scale, with a floor for scores near 0.

The active strategy's score (D24) is

    J = w(b_start) / sqrt(n) * (the sum of its records' gains, or, if it set none, its best gain)

with n its children so far, b_start the run's best score when it was deployed, and
w(b) = 1 + ln(1 + max(0, b)), skydiscover's weight, which favours gains made from a higher score.
Without a record the best gain is negative or near 0: how close the strategy came. Clipping it
to 0 gives skydiscover's score (D4's ablation).

The strategy stagnates when none of its last W children set a record (D25), and it is judged
only once it has had W children: its trial. Its warm-up is its first n_min children (D20).

The judge also keeps what the strategy's archive entry shows (D26): its champion, each child's
signal, and its score after each child.
"""

import math
from typing import Any

from my_evox.records import Solution
from my_evox.view import StrategyFacts

# A gain this small, relative to the best score (or 1 when that is smaller), is rounding noise
ROUNDING_NOISE = 1e-9


def gain_of(score: float | None, best_before: float) -> float:
    """Return a child's gain over the best score of its moment: minus infinity if it failed,
    0 for a gain within rounding noise of 0."""
    if score is None:
        return -math.inf
    gain = score - best_before
    # The same solution, its score summed in another order, differs by about 1e-15: Milestone 6
    # showed such gains as strategy scores of "-0.000000".
    if abs(gain) <= ROUNDING_NOISE * max(1.0, abs(best_before)):
        return 0.0
    return gain


def weight(best_start: float) -> float:
    """Return skydiscover's weight of a strategy deployed when the best score was best_start."""
    return 1.0 + math.log(1.0 + max(0.0, best_start))


class Judge:
    """Judges the active strategy from the gains of its children."""

    def __init__(
        self,
        window: int,
        warm_up: int,
        tau_relative: float,
        tau_floor: float,
        clipping: bool = False,
    ) -> None:
        # W: how many of the strategy's last children the stagnation test looks at
        self.window: int = window
        # n_min: the strategy's first children, its warm-up (D20)
        self.warm_up: int = warm_up
        # tau's share of the best score's size, and its floor (D25)
        self.tau_relative: float = tau_relative
        self.tau_floor: float = tau_floor
        # True to clip a score without records to 0, as skydiscover's is (D24)
        self.clipping: bool = clipping
        # The active strategy's children, in order, their gains, and which of them set a record
        self.children: list[Solution] = []
        self.gains: list[float] = []
        self.set_records: list[bool] = []
        # The strategy's score after each of its children: (the child's iteration, J) (D26)
        self.history: list[tuple[int, float | None]] = []
        # The strategy's children since its trial began; it is judged only after W of them
        self.children_in_trial: int = 0
        # The run's best score when the strategy was deployed
        self.best_start: float = 0.0

    def new_trial(self) -> None:
        """Give the active strategy W more children before it is judged again."""
        self.children_in_trial = 0

    def new_strategy(self, best_start: float) -> None:
        """Start judging a strategy just deployed, when the run's best score was best_start: no
        children yet, and a trial ahead."""
        self.children = []
        self.gains = []
        self.set_records = []
        self.history = []
        self.best_start = best_start
        self.new_trial()

    def tau(self, best: float) -> float:
        """Return the smallest gain over best that is a record (D25)."""
        return max(self.tau_relative * abs(best), self.tau_floor)

    def record(self, child: Solution, best_before: float) -> bool:
        """Note a child of the active strategy; return True if it set a record.

        best_before is the run's best score just before the child was evaluated.
        """
        gain = gain_of(child.score, best_before)
        self.children.append(child)
        self.gains.append(gain)
        self.set_records.append(gain > self.tau(best_before))
        self.children_in_trial += 1
        self.history.append((child.iteration, self.strategy_score()))
        return self.set_records[-1]

    def champion(self) -> dict[str, Any] | None:
        """Return the best of the strategy's own children (D26), even below the run's best: its
        id, its score, and whether it set a new best for the run. None while none works."""
        best_index, best_score = -1, -math.inf
        for index, child in enumerate(self.children):
            score = child.score
            if score is not None and score > best_score:
                best_index, best_score = index, score
        if best_index < 0:
            return None
        champion_id = self.children[best_index].id
        return {"id": champion_id, "score": best_score, "new_best": self.gains[best_index] > 0}

    def signals(self) -> list[dict[str, Any]]:
        """Return each child's signal, in order (D41): its id, its gain (None if it failed) and
        whether it set a record."""
        triples = zip(self.children, self.gains, self.set_records, strict=True)
        return [
            {"id": child.id, "gain": gain if math.isfinite(gain) else None, "record": record}
            for child, gain, record in triples
        ]

    def records(self) -> list[float]:
        """Return the gains of the children that set a record, in order.

        The same rule as the stagnation test's: a smaller gain is rounding noise between equal
        solutions (Milestone 2 saw gains of 2.2e-16 scored as records).
        """
        pairs = zip(self.gains, self.set_records, strict=True)
        return [gain for gain, record in pairs if record]

    def strategy_score(self) -> float | None:
        """Return the strategy's score J (D24); None while no child of it works, since there
        is then nothing to score."""
        best_gain = max(self.gains, default=-math.inf)
        if best_gain == -math.inf:
            return None
        records = self.records()
        progress = sum(records) if records else best_gain
        if not records and self.clipping:
            progress = max(progress, 0.0)
        return weight(self.best_start) * progress / math.sqrt(len(self.gains))

    def facts(self) -> StrategyFacts:
        """Return what the strategy sees of itself in the view (D15)."""
        return StrategyFacts(
            iterations=len(self.gains),
            in_warm_up=len(self.gains) < self.warm_up,
            records=len(self.records()),
            children_until_retired=self.children_until_stagnation(),
        )

    def children_until_stagnation(self) -> int:
        """Return how many more children without a record would make the strategy stagnate.

        Its last record must leave the window of its last W children, and its trial of W
        children must be complete; 0 when it has stagnated already.
        """
        since_record = 0
        for record in reversed(self.set_records):
            if record:
                break
            since_record += 1
        return max(self.window - since_record, self.window - self.children_in_trial, 0)

    def last_record_iteration(self) -> int:
        """Return the iteration of the strategy's last record; 0 before any."""
        pairs = zip(self.children, self.set_records, strict=True)
        return max((child.iteration for child, record in pairs if record), default=0)

    def stagnated(self) -> bool:
        """True when none of the strategy's last W children set a record.

        Never before the strategy has had its trial of W children.
        """
        if self.children_in_trial < self.window:
            return False
        return not any(self.set_records[-self.window :])
