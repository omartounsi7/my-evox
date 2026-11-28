import math
import random
import statistics


class EvolvedSearchStrategy:
    """The weighted strategy: my-evolve's parent rule, ShinkaEvolve's, over every working solution.

    Each working solution is drawn with a probability proportional to
        sigmoid(LAMBDA * (score - median) / spread) / (1 + children)
    where the median and the spread are those of the working solutions' scores. The first term
    favours good solutions, the second those that have had few children. The spread is the
    median absolute deviation, or the standard deviation if that is 0; if both are 0, every
    first term is 0.5. Up to MAX_INSPIRATIONS other solutions are drawn the same way, and the
    change is always "free". It keeps no state: the view counts the children.
    """

    # How sharply the rule favours solutions above the median: ShinkaEvolve's value
    LAMBDA = 10.0

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def observe(self, child: SolutionInView) -> None:
        """Learn nothing from the child."""

    def select(self, view: View) -> Selection:
        """Draw a parent, then up to MAX_INSPIRATIONS other solutions, all by weight."""
        working = list(view.working())
        weights = self.weights(working)
        parent = self.rng.choices(working, weights=weights)[0]
        inspirations = self.draw_others(working, weights, parent)
        return Selection(parent.id, "free", tuple(solution.id for solution in inspirations))

    def weights(self, solutions: list) -> list:
        """Return each solution's weight, in order."""
        scores = [solution.score for solution in solutions]
        median = statistics.median(scores)
        spread = statistics.median(abs(score - median) for score in scores)
        if spread == 0:
            spread = statistics.pstdev(scores)
        weights = []
        for solution, score in zip(solutions, scores):
            performance = 0.5 if spread == 0 else sigmoid(self.LAMBDA * (score - median) / spread)
            weights.append(performance / (1 + solution.children))
        return weights

    def draw_others(self, solutions: list, weights: list, parent: SolutionInView) -> list:
        """Draw up to MAX_INSPIRATIONS solutions other than the parent, by weight, without
        drawing any twice."""
        pairs = zip(solutions, weights)
        others = [(solution, weight) for solution, weight in pairs if solution.id != parent.id]
        drawn = []
        while others and len(drawn) < MAX_INSPIRATIONS:
            if sum(weight for _, weight in others) == 0:
                break
            pick = self.rng.choices(range(len(others)), weights=[w for _, w in others])[0]
            drawn.append(others.pop(pick)[0])
        return drawn


def sigmoid(x: float) -> float:
    """Return 1 / (1 + e^-x), computed without overflow for large x of either sign."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exponential = math.exp(x)
    return exponential / (1.0 + exponential)
