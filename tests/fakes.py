"""Stand-ins the tests use in place of the real building blocks: the toy problem, solutions,
and a model that replies with texts written in advance."""

from collections.abc import Sequence
from pathlib import Path

from my_evox.evaluator import Evaluator, LocalRunner
from my_evox.llm import CHECK_PROMPT, LLM, LLMError, LLMReply
from my_evox.problem import Problem
from my_evox.prompt import Prompt
from my_evox.records import Result, Solution, Status, new_id
from my_evox.store import Store
from my_evox.view import RunFacts, StrategyFacts, View

# The toy problem's folder: solve() returns a number, scored as that number divided by 10
TOY = Path(__file__).parent / "toy"


def toy_problem() -> Problem:
    """Return the toy problem, as its problem file describes it."""
    return Problem.load(TOY / "problem.yaml", TOY / "initial_program.py", TOY / "evaluator")


def toy_evaluator(problem: Problem | None = None) -> Evaluator:
    """Return an evaluator of the toy problem (or of problem) that runs its evaluator.py on this
    machine, without Docker."""
    return Evaluator(LocalRunner(problem or toy_problem()))


def toy_program(answer: str) -> str:
    """Return a toy program whose solve() returns the Python expression answer."""
    return f"def solve():\n    return {answer}\n"


def solution_with_score(score: float | None, iteration: int = 1) -> Solution:
    """Return a child solution with this score; None makes it a failed one."""
    result = Result.ok(score) if score is not None else Result.failure(Status.FAILED, "it broke")
    return Solution(
        id=new_id(),
        code=toy_program(str(score)),
        result=result,
        parent_id=None,
        iteration=iteration,
        strategy_id=None,
        change="free",
    )


# The facts of a view for the tests that do not look at them: the first iteration of ten, and a
# strategy just deployed with W = 2
RUN_FACTS = RunFacts(
    iteration=1, iterations_left=10, best_score=0.0, iterations_since_record=0, active_strategies=1
)
STRATEGY_FACTS = StrategyFacts(iterations=0, in_warm_up=True, records=0, children_until_retired=2)


def view_of(store: Store) -> View:
    """Return the view of a store, with the facts above."""
    return store.view(RUN_FACTS, STRATEGY_FACTS)


class FakeLLM(LLM):
    """An LLM that returns replies written in advance, in order, and remembers the prompts.

    A reply that is an exception is raised instead of returned, as a failing model would. The
    test request every run starts with (D39) is answered apart: it uses up no reply, and is
    not remembered with the prompts.
    """

    def __init__(
        self,
        replies: Sequence[str | Exception],
        name: str = "fake-model",
        price_input: float | None = None,
        price_output: float | None = None,
        check_error: LLMError | None = None,
    ) -> None:
        super().__init__(name, price_input, price_output)
        # The replies still to give, first one first
        self.replies: list[str | Exception] = list(replies)
        # Every prompt received, in order
        self.prompts: list[Prompt] = []
        # What the test request raises; None when it succeeds
        self.check_error: LLMError | None = check_error

    def complete(self, prompt: Prompt) -> LLMReply:
        """Return the next reply written in advance, or raise it if it is an exception.

        The tokens are counted as one per word of the user message and of the reply.
        """
        if prompt == CHECK_PROMPT:
            if self.check_error is not None:
                raise self.check_error
            return LLMReply("OK", self.name, 5, 1, 0.01)
        self.prompts.append(prompt)
        if not self.replies:
            raise AssertionError("FakeLLM: no reply left to give")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMReply(reply, self.name, len(prompt.user.split()), len(reply.split()), 0.01)


# A strategy the fake strategy model writes: always the best solution, asking for a refinement.
# Its inspirations come as a list, as a model may well write them.
GREEDY_STRATEGY = """\
class EvolvedSearchStrategy:
    \"\"\"Always improves the best solution, showing no other.\"\"\"

    def __init__(self, rng):
        self.rng = rng

    def observe(self, child):
        pass

    def select(self, view):
        best = max(view.working(), key=lambda solution: solution.score)
        return Selection(best.id, "refine", [])
"""


def strategy_reply(code: str, direction: str = "Return larger numbers.") -> str:
    """Return a reply of the strategy model in Appendix B's format, holding code and direction."""
    return (
        "<ANALYSIS>\nThe best solution returns the largest number so far.\n</ANALYSIS>\n"
        f"<DIRECTION>\n{direction}\n</DIRECTION>\n"
        f"```python\n{code}```\n"
    )
