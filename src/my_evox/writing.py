"""Writing one strategy (D32, D34), apart from the run, so that it can run on a thread of its own
while the other strategies choose the iterations (D22).

The main thread takes what writing needs (the strategy's number and origins, the prompt, the
solutions so far and the view of the trial) and hands it to write, which asks the strategy
model, checks each reply as D32 does on that snapshot, and sends a failed one back in the same
conversation, up to REPAIR_ATTEMPTS attempts in all (D34); a failed call counts as an attempt
(D39), and is followed by the same request. write touches nothing of the run: it returns every
attempt, which the main thread then records, and the worker of the strategy that passed. Its
models are drawn with a generator of its own, seeded from the run's seed and the strategy's
number, so that the draws are the same on any thread (D44).
"""

import logging
import random
import threading
import time
from dataclasses import dataclass, field, replace

from my_evox import console, strategy_prompt
from my_evox.llm import LLM, Ensemble, LLMError, LLMReply, NoModelLeft
from my_evox.problem import StrategySettings
from my_evox.prompt import Prompt
from my_evox.records import Solution, StrategyRecord, new_id
from my_evox.strategies import strategy_seed
from my_evox.strategy_handle import StrategyHandle, StrategyLimits, WorkerError, WorkerLauncher
from my_evox.strategy_loader import StrategyError
from my_evox.strategy_writer import check_lengths, parse_strategy_reply
from my_evox.view import View

logger = logging.getLogger(__name__)

# How many times the trial before deployment asks a new strategy to select (D32; the plan's P5)
TRIAL_SELECTS = 5
# The attempts at a new strategy, repairs included (D34)
REPAIR_ATTEMPTS = 3


class WritingError(Exception):
    """Raised when a strategy cannot be written at all: no model of the role is left, or a
    worker cannot start. The run stops."""


@dataclass(frozen=True)
class Request:
    """What writing one strategy needs, taken on the main thread."""

    # The new strategy's record so far: its number, and its parent and inspirations
    origins: StrategyRecord
    # The prompt asking for it
    prompt: Prompt
    # The iteration after which it is written, for its calls' records
    iteration: int
    # The solutions so far, which its worker replays, and the view its trial selects from
    solutions: list[Solution]
    view: View


@dataclass(frozen=True)
class Attempt:
    """One attempt at the strategy, as the main thread records it."""

    # The model asked, the prompt it was sent, and its reply (empty when the call failed)
    model: LLM
    prompt: Prompt
    reply: LLMReply
    # Why the call failed; None when the model replied
    call_error: str | None
    # The attempt's record, with whatever the reply held
    record: StrategyRecord
    # Why the attempt was rejected; None for the one that passed its checks
    rejection: str | None


@dataclass
class Outcome:
    """What writing a strategy came to: every attempt, and the checked strategy's worker,
    None when every attempt failed."""

    attempts: list[Attempt] = field(default_factory=list)
    handle: StrategyHandle | None = None


class Writer:
    """Writes strategies: one at a time, on whichever thread calls write."""

    def __init__(
        self,
        models: Ensemble,
        launcher: WorkerLauncher,
        limits: StrategyLimits,
        settings: StrategySettings,
        seed: int,
        directed: bool,
    ) -> None:
        self.models: Ensemble = models
        self.launcher: WorkerLauncher = launcher
        self.limits: StrategyLimits = limits
        self.settings: StrategySettings = settings
        # The run's seed, from which each strategy's draws are derived
        self.seed: int = seed
        # True when strategies write a direction (D4)
        self.directed: bool = directed

    def write(self, request: Request) -> Outcome:
        """Write and check one strategy. Raises WritingError if it cannot be written at all."""
        number = request.origins.number
        rng = random.Random(f"{self.seed}/writing/{number}")
        outcome = Outcome()
        prompt = request.prompt
        for attempt in range(1, REPAIR_ATTEMPTS + 1):
            record = replace(request.origins, id=new_id(), attempt=attempt)
            model = self.drawn_model(rng)
            reply, call_error = timed_call(model, prompt)
            if call_error is not None:
                outcome.attempts.append(
                    Attempt(model, prompt, reply, call_error, record, call_error)
                )
                continue
            record, rejection, handle = self.checked(reply.text, record, request)
            outcome.attempts.append(Attempt(model, prompt, reply, None, record, rejection))
            if handle is not None:
                outcome.handle = handle
                return outcome
            assert rejection is not None
            prompt = prompt.followed_by(reply.text, strategy_prompt.repair_message(rejection))
        return outcome

    def drawn_model(self, rng: random.Random) -> LLM:
        """Return a model of the strategy role. Raises WritingError if none is left (D39)."""
        try:
            return self.models.draw(rng)
        except NoModelLeft as error:
            raise WritingError(f"the run stops: no strategy model is left, {error}") from error

    def checked(
        self, text: str, record: StrategyRecord, request: Request
    ) -> tuple[StrategyRecord, str | None, StrategyHandle | None]:
        """Return the record of a reply, with what it holds; why it was rejected, or None; and
        the worker of its strategy, checked (D32), when it passed."""
        try:
            reply = parse_strategy_reply(text, self.directed)
        except StrategyError as error:
            return record, str(error), None
        record = replace(
            record, code=reply.code, direction=reply.direction, analysis=reply.analysis
        )
        settings = self.settings
        try:
            check_lengths(reply, settings.direction_cap, settings.strategy_max_chars)
            seed = strategy_seed(self.seed, record.number)
            handle = StrategyHandle(self.launcher, reply.code, seed, self.limits)
            trial(handle, request.solutions, request.view, record.number)
        except StrategyError as error:
            return record, str(error), None
        return replace(record, status="active"), None, handle


def timed_call(model: LLM, prompt: Prompt) -> tuple[LLMReply, str | None]:
    """Ask the model; return its reply and None, or, when the call fails, an empty reply that
    took the time the call took, and why."""
    started = time.monotonic()
    try:
        return model.complete(prompt), None
    except LLMError as error:
        return LLMReply("", model.name, 0, 0, time.monotonic() - started), str(error)


def trial(handle: StrategyHandle, solutions: list[Solution], view: View, number: int) -> None:
    """Check strategy number, held by handle, as D32 does: its worker loads it (its class and
    two methods), the solutions are replayed through it (D16), then the trial asks it to select
    TRIAL_SELECTS times from view, each answer valid and in time.

    A strategy picking the same parent in every trial call is logged, not rejected: no child
    arrives between the calls. Raises StrategyError at the first failure, the worker then
    closed; WritingError if the worker cannot start at all.
    """
    try:
        handle.start()
        handle.replay(solutions)
        parents = {handle.select(view).parent_id for _ in range(TRIAL_SELECTS)}
    except StrategyError:
        handle.close()
        raise
    except WorkerError as error:
        raise WritingError(str(error)) from error
    if len(parents) == 1 and len(view.working()) > 1:
        logger.info(console.same_parent_line(number, TRIAL_SELECTS))
    logger.debug(
        "strategy %d passed its checks: %d solutions replayed, %d selections in its trial",
        number,
        len(solutions),
        TRIAL_SELECTS,
    )


class Background:
    """A strategy being written on a daemon thread of its own (D22): never waited for when the
    run ends, so that stopping cannot hang on a call in progress."""

    def __init__(self, writer: Writer, request: Request, ended: StrategyRecord | None) -> None:
        self.request: Request = request
        # The retired strategy it replaces; None for a slot filled at the start (D21)
        self.ended: StrategyRecord | None = ended
        # Its outcome, or the exception writing raised, once done
        self.outcome: Outcome | None = None
        self.error: BaseException | None = None
        # Set once writing is over
        self.done: threading.Event = threading.Event()
        # Set when the run no longer wants it: a strategy then passing is closed at once
        self.cancelled: threading.Event = threading.Event()
        self.writer: Writer = writer

    def start(self) -> None:
        """Start writing, on a daemon thread of its own."""
        threading.Thread(target=self.work, name="strategy-writer", daemon=True).start()

    def work(self) -> None:
        """Write the strategy, keeping its outcome or the exception raised."""
        try:
            self.outcome = self.writer.write(self.request)
        except BaseException as error:
            self.error = error
        if self.cancelled.is_set() and self.outcome and self.outcome.handle:
            self.outcome.handle.close()
        self.done.set()

    def cancel(self) -> None:
        """Say that the run no longer wants the strategy; its worker, if it passes, is closed."""
        self.cancelled.set()
        if self.done.is_set() and self.outcome and self.outcome.handle:
            self.outcome.handle.close()
