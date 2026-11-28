"""The run's side of a strategy's worker: StrategyHandle, which stands where the strategy stood.

The handle starts the worker (strategy_worker.py) and talks to it through its pipes, one message
at a time (strategy_protocol.py). Each call has a time limit: past it, the worker is killed and
the call fails. A worker that ends, or a strategy that raises, makes the call fail too. Every
failure is a StrategyError, the strategy's own fault (D36); a worker that cannot even start is a
WorkerError, the machine's. The selection a worker sends is checked again here, against the
run's own view: the run never trusts what the strategy's code returns (D12).

A reader thread collects the worker's messages in a queue, so that waiting for an answer can
stop at its time limit; another keeps the end of what the worker writes on its standard error,
for the error messages. Where the worker runs is a launcher's choice: as a plain subprocess
(LocalWorkers, for the tests and trusted code), or in a container (step 3.2).

Adapted from my-evolve's sandbox.py at commit 04879a1 (SandboxSession, LocalSandbox).
"""

import queue
import subprocess
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import IO, Any

from my_evox.records import Solution
from my_evox.strategies import Selection
from my_evox.strategy_loader import StrategyError, checked_selection
from my_evox.strategy_protocol import Message, receive, selection_from, send
from my_evox.view import View

# How long a worker may take to start and load its strategy, in seconds: a container takes a
# few seconds to start on Docker Desktop
LOAD_SECONDS = 60.0
# How long closing a worker waits for it to end on its own, in seconds
CLOSE_WAIT_SECONDS = 5.0
# How much of the end of the worker's error output an error message keeps, in characters
ERROR_TAIL_CHARS = 2000
# How many bytes the error output's reader takes at a time
ERROR_CHUNK_BYTES = 65536


class WorkerError(Exception):
    """Raised when a strategy's worker cannot start at all: the machine's fault, not the
    strategy's."""


@dataclass(frozen=True)
class StrategyLimits:
    """How long a strategy's calls may take, in seconds (D10)."""

    # One select
    select: float
    # One observe
    observe: float
    # The whole replay of the history, when the strategy is deployed (D16)
    replay: float


class WorkerLauncher(ABC):
    """Says how a strategy's worker is started, and stopped."""

    @abstractmethod
    def command(self, name: str) -> list[str]:
        """Return the command that starts a worker; name identifies it (a container's name)."""

    def stop(self, name: str) -> None:  # noqa: B027 - a plain subprocess has nothing else to stop
        """Stop what runs the worker besides its process, such as its container."""

    def close(self) -> None:  # noqa: B027 - plain subprocesses leave nothing behind
        """Remove whatever the run's workers left behind, once the run is over."""


class LocalWorkers(WorkerLauncher):
    """Runs each worker as a plain subprocess of this Python, without any isolation.

    The strategy's code can then read your files and use your network: for the tests and
    trusted code only.
    """

    def command(self, name: str) -> list[str]:
        """Return the command that starts a worker with this Python."""
        return [sys.executable, "-m", "my_evox.strategy_worker"]


class StrategyHandle:
    """One strategy, held by its worker; every call is a message, within its time limit."""

    def __init__(
        self, launcher: WorkerLauncher, code: str, seed: str, limits: StrategyLimits
    ) -> None:
        """Prepare the handle; start() starts the worker and loads the strategy into it.

        seed is the text the strategy's random generator is seeded with (D44).
        """
        self.launcher: WorkerLauncher = launcher
        self.code: str = code
        self.seed: str = seed
        self.limits: StrategyLimits = limits
        # The worker's name (its container's, in Docker), and its process
        self.name: str = ""
        self.process: subprocess.Popen[str] | None = None
        # The worker's messages, None once its output has ended, and the thread that reads them
        self.messages: queue.Queue[Message | None] = queue.Queue()
        self.reader: threading.Thread | None = None
        # The end of what the worker wrote on its standard error
        self.errors: ErrorTail = ErrorTail()
        # True while the worker holds the loaded strategy and can answer
        self.alive: bool = False

    def start(self) -> None:
        """Start a worker and load the strategy into it.

        Called again after the worker died, it starts a fresh one (D36): the old one's pipes are
        closed, and its messages forgotten. Raises StrategyError if the strategy does not load,
        or not in time; WorkerError if the worker cannot start.
        """
        if self.process is not None:
            self.close()
        self.launch()
        load = {"type": "load", "code": self.code, "seed": self.seed}
        answer = self.exchange(load, LOAD_SECONDS, "loading the strategy")
        if answer.get("type") != "loaded":
            self.close()
            raise StrategyError(str(answer.get("error", f"an unexpected answer {answer!r}")))
        self.alive = True

    def launch(self) -> None:
        """Start a fresh worker process, and the threads reading its two outputs.

        Raises WorkerError if the process cannot start.
        """
        self.messages = queue.Queue()
        self.errors = ErrorTail()
        self.name = f"my-evox-strategy-{uuid.uuid4().hex[:12]}"
        try:
            self.process = subprocess.Popen(
                self.launcher.command(self.name),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                # What the strategy prints may be in the system's encoding: never a reason to fail
                encoding="utf-8",
                errors="replace",
                **apart_from_the_terminal(),
            )
        except OSError as error:
            raise WorkerError(f"a strategy's worker cannot start: {error}") from error
        assert self.process.stdout is not None and self.process.stderr is not None
        self.reader = threading.Thread(
            target=read_messages, args=(self.process.stdout, self.messages), daemon=True
        )
        self.reader.start()
        self.errors.follow(self.process.stderr)

    def observe(self, child: Solution) -> None:
        """Pass a child to the strategy. Raises StrategyError if the call fails."""
        message = {"type": "observe", "child": child.to_dict()}
        self.request(message, self.limits.observe, "observe")

    def replay(self, solutions: list[Solution]) -> None:
        """Pass every solution to the strategy, in order, within the replay's time limit (D16).

        Raises StrategyError at the first call that fails.
        """
        deadline = time.monotonic() + self.limits.replay
        for solution in solutions:
            left = deadline - time.monotonic()
            if left < self.limits.observe:
                # The replay's own limit is the nearer: say so if it passes.
                what = f"the replay (limited to {self.limits.replay:g} s in all)"
                self.request({"type": "observe", "child": solution.to_dict()}, max(left, 0), what)
            else:
                self.observe(solution)

    def select(self, view: View) -> Selection:
        """Ask the strategy for a selection, checked against the run's view.

        The worker computes the same view from the children it observed: only the run's and
        the strategy's facts travel. Raises StrategyError if the call fails, or if the
        selection is invalid.
        """
        message = {"type": "select", "run": asdict(view.run), "strategy": asdict(view.strategy)}
        answer = self.request(message, self.limits.select, "select")
        return checked_selection(selection_from(answer), view)

    def request(self, message: Message, seconds: float, what: str) -> Message:
        """Send a message to the worker and return its answer.

        Raises StrategyError if the worker is not running, if the strategy raised, if the
        worker ended, or if the answer did not come within seconds (the worker is then killed).
        """
        if not self.alive:
            raise StrategyError("the strategy's worker is not running")
        answer = self.exchange(message, seconds, what)
        if answer.get("type") == "raised":
            # The traceback first, for the strategy model's repair; the summary last, as the
            # line the console shows
            details = str(answer.get("traceback", "")).strip()
            error = str(answer.get("error"))
            raise StrategyError(f"{details}\n{error}" if details else error)
        return answer

    def exchange(self, message: Message, seconds: float, what: str) -> Message:
        """Send one message and wait for the answer, for at most seconds.

        Raises StrategyError if the time passes (the worker is killed) or the worker ends.
        """
        assert self.process is not None and self.process.stdin is not None
        try:
            send(self.process.stdin, message)
        except OSError:
            # The worker has ended: the end of its output, below, says how.
            pass
        try:
            answer = self.messages.get(timeout=seconds)
        except queue.Empty:
            self.kill()
            raise StrategyError(f"{what} ran over its time limit of {seconds:g} s") from None
        if answer is None:
            self.alive = False
            exit_code = self.process.wait()
            ended = f"the strategy's worker ended during {what} (exit code {exit_code})"
            raise StrategyError(f"{ended}: {self.errors.text() or '(no message)'}")
        return answer

    def kill(self) -> None:
        """Stop the worker at once, if it is still running."""
        self.alive = False
        if self.process is not None and self.process.poll() is None:
            self.launcher.stop(self.name)
            self.process.kill()
            self.process.wait()

    def close(self) -> None:
        """End the worker: close its input, so that it stops, and kill it if it does not."""
        self.alive = False
        if self.process is None:
            return
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        try:
            self.process.wait(timeout=CLOSE_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            self.kill()
        self.release()

    def release(self) -> None:
        """Close the pipes of a worker that has ended, once their readers have read them."""
        assert self.process is not None
        if self.reader is not None:
            self.reader.join(CLOSE_WAIT_SECONDS)
        self.errors.finish(CLOSE_WAIT_SECONDS)
        for stream in (self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()


class ErrorTail:
    """The end of what a worker writes on its standard error, read by a thread of its own, so
    that a worker writing without end costs no memory and never blocks on a full pipe."""

    def __init__(self) -> None:
        self.text_kept: str = ""
        self.lock: threading.Lock = threading.Lock()
        self.reader: threading.Thread | None = None

    def follow(self, stream: IO[str]) -> None:
        """Start reading a worker's error output; the reading ends with the stream."""
        self.reader = threading.Thread(target=self.read_all, args=(stream,), daemon=True)
        self.reader.start()

    def finish(self, timeout: float) -> None:
        """Wait for the reader of a worker that has ended to read the rest of its output."""
        if self.reader is not None:
            self.reader.join(timeout)

    def read_all(self, stream: IO[str]) -> None:
        """Read the stream to its end, keeping its last characters."""
        while chunk := stream.read(ERROR_CHUNK_BYTES):
            with self.lock:
                self.text_kept = (self.text_kept + chunk)[-ERROR_TAIL_CHARS:]

    def text(self) -> str:
        """Return the end of the error output so far, stripped."""
        with self.lock:
            return self.text_kept.strip()


def read_messages(stream: IO[str], messages: "queue.Queue[Message | None]") -> None:
    """Put every message the worker sends in the queue, then None when its output ends.

    Runs in the handle's reader thread. A line that is not a message is skipped.
    """
    while True:
        try:
            message = receive(stream)
        except ValueError:
            continue
        except (OSError, UnicodeDecodeError):
            message = None
        messages.put(message)
        if message is None:
            return


def apart_from_the_terminal() -> dict[str, Any]:
    """Return the Popen options that start a worker in a process group of its own, so that
    Ctrl+C in the terminal stops the run, not the strategy inside its worker."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}
