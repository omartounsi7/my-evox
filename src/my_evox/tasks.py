"""Iterations in parallel (D9): the threads that do an iteration's slow work, and what the main
thread knows of each iteration in flight.

my-evolve's WorkerPool (ME-D70): worker threads take tasks from one queue and put their results
on another, which the main thread reads. A worker only calls the solution model or evaluates a
child; the main thread alone selects, builds prompts, runs the checks, stores, judges and writes
the run folder (D8). The threads are daemons, never waited for when the program ends, so that
stopping a run cannot hang on a call in progress.
"""

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from my_evox.llm import LLM
from my_evox.prompt import Prompt
from my_evox.records import Solution, StrategyRecord, new_id
from my_evox.replies import ParsedReply
from my_evox.strategies import Selection

# A task's kinds: the solution model's call, and the child's evaluation
CALL = "call"
EVALUATE = "evaluate"


@dataclass(frozen=True)
class TaskResult:
    """A finished task: its value, or the exception it raised, and how long it took."""

    kind: str
    iteration: int
    value: Any
    error: BaseException | None
    # In seconds
    duration: float


class TaskPool:
    """Daemon threads taking tasks from one queue and putting their results on another."""

    def __init__(self, threads: int) -> None:
        """Start that many worker threads."""
        # The tasks waiting for a thread; None tells a thread to end
        self.tasks: queue.Queue[tuple[str, int, Callable[..., Any], tuple[Any, ...]] | None] = (
            queue.Queue()
        )
        # How many threads there are
        self.threads: int = threads
        # The finished tasks, waiting for the main thread
        self.results: queue.Queue[TaskResult] = queue.Queue()
        for number in range(threads):
            threading.Thread(target=self.work, name=f"iteration-{number}", daemon=True).start()

    def work(self) -> None:
        """Run tasks, one after another, until told to end."""
        while (task := self.tasks.get()) is not None:
            kind, iteration, function, arguments = task
            started = time.monotonic()
            try:
                value = function(*arguments)
            except BaseException as error:
                self.results.put(TaskResult(kind, iteration, None, error, elapsed(started)))
            else:
                self.results.put(TaskResult(kind, iteration, value, None, elapsed(started)))

    def submit(
        self, kind: str, iteration: int, function: Callable[..., Any], *arguments: Any
    ) -> None:
        """Hand a task to the threads."""
        self.tasks.put((kind, iteration, function, arguments))

    def next_result(self, timeout: float) -> TaskResult | None:
        """Return the next finished task, or None if none finishes within timeout seconds."""
        try:
            return self.results.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        """Drop the tasks no thread has taken yet, and let each thread end once its current
        task, if any, is done (its result is then never read)."""
        while True:
            try:
                self.tasks.get_nowait()
            except queue.Empty:
                break
        for _ in range(self.threads):
            self.tasks.put(None)


def elapsed(started: float) -> float:
    """Return the seconds since started, a time.monotonic() reading."""
    return time.monotonic() - started


@dataclass
class InFlight:
    """What the main thread knows of one iteration in flight: an attempt at a selection."""

    # The iteration's number
    iteration: int
    selection: Selection
    # The strategy that chose the selection, credited with its children even if it is retired
    # before they finish (D9); its direction reaches the prompt
    strategy: StrategyRecord
    # The selection's failed attempts so far, shown in the prompt (D35)
    failed: list[Solution]
    # The model asked, and the prompt it was sent
    model: LLM
    prompt: Prompt
    # The id the child will have, so that a duplicate in flight can name it
    child_id: str = field(default_factory=new_id)
    # Once the model replied: its parsed reply, and the code that passed the checks with its
    # fingerprint, while the child is evaluated
    parsed: ParsedReply | None = None
    code: str = ""
    fingerprint: str | None = None
    # Once it is done: its child; None when the call failed
    child: Solution | None = None
