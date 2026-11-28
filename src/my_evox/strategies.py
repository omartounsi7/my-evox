"""Search strategies: what chooses each iteration's parent, inspirations and change size (D11).

A strategy has two methods:
    observe(child)  called after every child is stored, with the child as the view shows it,
                    to update the strategy's own state;
    select(view)    called before each of its iterations, with a read-only view of the
                    population and the run (view.py, D15); it returns a Selection.

SearchStrategy is the interface every strategy follows, as the framework sees it. Every
strategy is code that defines a class named EvolvedSearchStrategy with the same two methods,
loaded by strategy_loader.py: those the strategy model writes, and the two built-in ones (D17),
written by hand in the same form in builtin_strategies/, so that the code the strategy model is
shown runs as it stands when copied: random, the paper's initial strategy, and weighted,
my-evolve's parent rule.
"""

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import resources

from my_evox.view import SolutionInView, View

# The change sizes a strategy can ask of the solution model (D13)
CHANGE_SIZES = ("free", "refine", "diverge")
# The failures of a deployed strategy's code that retire it (D36)
MAX_STRIKES = 3
# The most inspirations a strategy may show besides the parent (D12)
MAX_INSPIRATIONS = 4
# The built-in strategies (D17), by name: files of the package, read as text
BUILTIN_STRATEGIES = {
    "random": "builtin_strategies/random_strategy.py",
    "weighted": "builtin_strategies/weighted_strategy.py",
}


@dataclass(frozen=True)
class Selection:
    """A strategy's choice for one iteration."""

    # The solution the solution model improves
    parent_id: str
    # How far the child should move from the parent: one of CHANGE_SIZES
    change: str
    # The other solutions shown in the prompt, in the order they are shown
    inspiration_ids: tuple[str, ...] = ()


class SearchStrategy(ABC):
    """What every strategy must be able to do: observe children and select parents."""

    @abstractmethod
    def observe(self, child: SolutionInView) -> None:
        """Learn from a child just stored. Changes the strategy's own state only."""

    @abstractmethod
    def select(self, view: View) -> Selection:
        """Choose the parent, the inspirations and the change size of the next iteration."""


def random_strategy_code() -> str:
    """Return the code of the random strategy, the paper's initial strategy (D17)."""
    return builtin_strategy_code("random")


def builtin_strategy_code(name: str) -> str:
    """Return the code of a built-in strategy, "random" or "weighted" (D17)."""
    path = resources.files("my_evox").joinpath(BUILTIN_STRATEGIES[name])
    return path.read_text(encoding="utf-8")


def strategy_rng(seed: int, number: int) -> random.Random:
    """Return the random generator of the strategy with this number, in the run with this seed.

    Each strategy gets its own generator, derived from the run's seed and the strategy's
    number (D44), so that the same seed gives the same draws.
    """
    return random.Random(strategy_seed(seed, number))


def strategy_seed(seed: int, number: int) -> str:
    """Return the text a strategy's generator is seeded with, as its worker receives it.

    Text seeds are hashed the same way on every machine and in every session.
    """
    return f"{seed}:{number}"
