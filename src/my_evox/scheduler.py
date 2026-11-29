"""Scheduling (D20): which of the active strategies chooses the next iteration.

Up to K strategies are active at once, each in a slot, and share one pool of solutions (D19).
A new strategy first gets n_min iterations of its own, its warm-up: strategies in warm-up are
served first, taking turns. After it, two schedulers:
- the round-robin: strategies take turns;
- the bandit: discounted UCB (the plan's P3). Each child gives its strategy a reward, its rank
  among the working solutions when it is evaluated: the fraction of them it beats, 0 for a
  failed child (D20). At every reward, every strategy's past rewards and counts are multiplied
  by DISCOUNT, so that old results count less, improvements getting harder as a run goes on.
  The strategy with the highest discounted mean reward plus UCB1's exploration term is served;
  one with no reward yet, first. There is no randomness: a run repeats with one worker.
"""

import math
from dataclasses import dataclass

from my_evox.problem import BANDIT
from my_evox.records import Solution, StrategyRecord
from my_evox.strategy_handle import StrategyHandle

# The factor every past reward and count of the bandit is multiplied by at each new reward (P3)
DISCOUNT = 0.9


@dataclass
class ActiveStrategy:
    """An active strategy: its worker, its record, and what the run counts of it."""

    strategy: StrategyHandle
    record: StrategyRecord
    # Its strikes during its deployment (D36)
    strikes: int = 0
    # The iterations it has chosen since it was deployed, retries included: its warm-up (D20)
    iterations: int = 0
    # The iterations the run had started when its current trial began: its deployment, or
    # another trial after a failed replacement (D34); starvation counts from there (D25)
    trial_began: int = 0


class RoundRobin:
    """D20's round-robin: strategies in warm-up first, taking turns; then all take turns, in
    the order of their slots."""

    def __init__(self, warm_up: int) -> None:
        # n_min: the iterations of a new strategy's warm-up
        self.warm_up: int = warm_up
        # The id of the strategy served last; None before the first
        self.last_served: str | None = None

    def choose(self, actives: list[ActiveStrategy]) -> ActiveStrategy:
        """Return the strategy that chooses the next iteration: the next one after the last
        served, in slot order, among those in warm-up if any are."""
        warming = [active for active in actives if active.iterations < self.warm_up]
        chosen = next_after(actives, warming or actives, self.last_served)
        self.last_served = chosen.record.id
        return chosen

    def reward(self, strategy_id: str, reward: float) -> None:
        """Take a child's reward: the round-robin has no use for it."""


class Bandit(RoundRobin):
    """D20's bandit, discounted UCB (P3), after the warm-ups, which come first as with the
    round-robin."""

    def __init__(self, warm_up: int, discount: float = DISCOUNT) -> None:
        super().__init__(warm_up)
        self.discount: float = discount
        # Each strategy's discounted count of rewards, and their discounted sum, by its id
        self.counts: dict[str, float] = {}
        self.sums: dict[str, float] = {}

    def choose(self, actives: list[ActiveStrategy]) -> ActiveStrategy:
        """Return the strategy that chooses the next iteration: a strategy in warm-up, taking
        turns; otherwise the one of highest index, the first in slot order on a tie."""
        warming = [active for active in actives if active.iterations < self.warm_up]
        if warming:
            chosen = next_after(actives, warming, self.last_served)
        else:
            total = sum(self.counts.get(active.record.id, 0.0) for active in actives)
            chosen = max(actives, key=lambda active: self.index(active.record.id, total))
        self.last_served = chosen.record.id
        return chosen

    def index(self, strategy_id: str, total: float) -> float:
        """Return a strategy's UCB index: its discounted mean reward plus UCB1's exploration
        term; infinite for a strategy without a reward yet."""
        count = self.counts.get(strategy_id, 0.0)
        if count == 0.0:
            return math.inf
        exploration = math.sqrt(2.0 * math.log(max(total, 1.0)) / count)
        return self.sums[strategy_id] / count + exploration

    def reward(self, strategy_id: str, reward: float) -> None:
        """Discount every strategy's past rewards, then add a child's reward to its own."""
        for key in self.counts:
            self.counts[key] *= self.discount
            self.sums[key] *= self.discount
        self.counts[strategy_id] = self.counts.get(strategy_id, 0.0) + 1.0
        self.sums[strategy_id] = self.sums.get(strategy_id, 0.0) + reward


def new_scheduler(name: str, warm_up: int) -> RoundRobin:
    """Return the scheduler a problem file names (D20)."""
    return Bandit(warm_up) if name == BANDIT else RoundRobin(warm_up)


def reward_of(child: Solution, working_before: list[Solution]) -> float:
    """Return a child's reward (D20): the fraction of the working solutions before it that it
    beats; 0 if it does not work."""
    score = child.score
    if score is None or not working_before:
        return 0.0
    beaten = sum(1 for solution in working_before if (solution.score or 0.0) < score)
    return beaten / len(working_before)


def next_after(
    actives: list[ActiveStrategy], pool: list[ActiveStrategy], last_served: str | None
) -> ActiveStrategy:
    """Return the first strategy of pool after the one last served, in the order of actives,
    going round."""
    ids = [active.record.id for active in actives]
    start = ids.index(last_served) + 1 if last_served in ids else 0
    in_pool = {active.record.id for active in pool}
    for offset in range(len(actives)):
        candidate = actives[(start + offset) % len(actives)]
        if candidate.record.id in in_pool:
            return candidate
    return pool[0]
