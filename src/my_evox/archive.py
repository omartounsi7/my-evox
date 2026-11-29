"""The archive: one entry per deployed strategy (D26), from which the strategy to revise and the
inspiration strategies are drawn (D27, D28).

A strategy enters when it is deployed, marked active; its entry is updated as its children
arrive, and marked retired, with the reason, when it leaves its slot. Strategies that fail their
checks are never entries: they are saved in the run folder only (D41).

The strategy to revise, its parent, is drawn with probability exp(-rank / T) (D27). The
strategies that set a record rank first, by their score J; those that set none rank after them,
the newest first: their J is only how close their best child came, often rounding noise
(Milestone 4: 2.6e-8 against 0 made the same strategy the parent of all those after it). The
built-ins, numbered 0, are never drawn once a generated strategy is an entry: the initial
strategy runs while gains are cheapest, so its J outranks every later one's.
"""

import math
import random

from my_evox.records import StrategyRecord

# How many strategies are shown besides the parent (D28)
INSPIRATION_STRATEGIES = 2


class Archive:
    """The deployed strategies, each in its current state."""

    def __init__(self) -> None:
        # Each entry by its strategy's id, in the order the strategies were deployed
        self.entries_by_id: dict[str, StrategyRecord] = {}

    def put(self, record: StrategyRecord) -> None:
        """Enter a deployed strategy, or replace its entry with its current state."""
        if record.status == "rejected":
            raise ValueError(f"strategy {record.number} was rejected: it is no archive entry")
        self.entries_by_id[record.id] = record

    def get(self, strategy_id: str) -> StrategyRecord:
        """Return the entry of one strategy. Raises KeyError if it is none."""
        return self.entries_by_id[strategy_id]

    def entries(self) -> list[StrategyRecord]:
        """Return the entries, in the order their strategies were deployed."""
        return list(self.entries_by_id.values())

    def candidates(self) -> list[StrategyRecord]:
        """Return the entries that may be drawn, by rank: those that set a record, the best J
        first, then the others, the newest first. Every entry may be drawn, but the built-ins
        once a generated strategy is one (D27)."""
        entries = self.entries()
        pool = [entry for entry in entries if entry.number > 0] or entries
        with_records = [entry for entry in pool if set_a_record(entry)]
        without = [entry for entry in reversed(pool) if not set_a_record(entry)]
        return sorted(with_records, key=lambda entry: -(entry.score or 0.0)) + without

    def draw_origins(
        self, ended: StrategyRecord | None, rng: random.Random, temperature: float
    ) -> tuple[StrategyRecord, list[StrategyRecord]]:
        """Draw the strategy to revise (D27), and up to INSPIRATION_STRATEGIES others (D28):
        ended, the strategy that just ended, if it is not the parent, then draws by the same
        weights among the other candidates, without replacement. With no strategy just ended
        (an empty slot filled), every one shown is drawn.

        ended is shown as it ended, its reason set: it stands for its own entry.
        """
        ended_id = ended.id if ended is not None else None
        candidates = [
            ended if ended is not None and entry.id == ended_id else entry
            for entry in self.candidates()
        ]
        weights = rank_weights(candidates, temperature)
        parent = draw(candidates, weights, rng, 1)[0]
        shown = [ended] if ended is not None and ended.id != parent.id else []
        taken = {parent.id, ended_id}
        others = [entry for entry in candidates if entry.id not in taken]
        count = INSPIRATION_STRATEGIES - len(shown)
        return parent, shown + draw(others, weights, rng, count)


def set_a_record(entry: StrategyRecord) -> bool:
    """True if one of the strategy's children set a record (D25)."""
    return any(child["record"] for child in entry.children)


def rank_weights(ranked: list[StrategyRecord], temperature: float) -> dict[str, float]:
    """Return each entry's weight exp(-rank / T), by its id; ranked is the best first (D27)."""
    return {entry.id: math.exp(-rank / temperature) for rank, entry in enumerate(ranked)}


def draw(
    entries: list[StrategyRecord], weights: dict[str, float], rng: random.Random, count: int
) -> list[StrategyRecord]:
    """Draw up to count entries without replacement, each with a probability proportional to
    its weight among those left; fewer when there are fewer."""
    left = list(entries)
    drawn: list[StrategyRecord] = []
    while left and len(drawn) < count:
        chosen = rng.choices(left, weights=[weights[entry.id] for entry in left])[0]
        left.remove(chosen)
        drawn.append(chosen)
    return drawn
