"""The run: the initial program, then one iteration after another (D8), and the strategy loop.

The active strategy selects a parent, inspirations and a change size; the solution model
writes a child from the prompt, which carries the strategy's direction; the child is checked
(D33; one that fails a check is rejected, never evaluated), evaluated, stored, written to the
run folder, shown to the strategy, and judged. That is one iteration. A child that fails is
followed by another attempt at the same selection, its prompt showing the failed attempts, up
to attempts_per_selection attempts, each an iteration (D35).

An exception that is not the program's fault, in the evaluator's container, the checks or the
call, gives the child the status error, or, when there is no child yet, records the iteration as
an error; max_errors_in_a_row of them in a row stop the run (my-evolve's ME-D38). An exception
in the main thread's own work, such as the disk refusing a write, stops it at once.

Up to --workers iterations run at once (D8, D9): worker threads call the solution model and
evaluate the children, while the main thread alone selects, builds the prompts, runs the
checks, stores, judges and writes the run folder. A child is credited to the strategy that chose
its parent, even if it finishes after that strategy was retired: each strategy has its judge.

When the active strategy stagnates, which is tested once a selection is over, the strategy
model writes a new one; the run waits meanwhile, since only one strategy is active (K = 1,
D22). A new strategy that passes its checks is deployed and the old one retired. One that fails
is rejected, and the old strategy keeps running for another trial of W children. A deployed
strategy that fails while it runs is stood in for by the random strategy for that call, and
gets a strike; its third retires it (D36).

Every deployed strategy is an entry of the archive (D26), updated after each of its children,
and its line of strategies.jsonl is appended at the same moments (D41).

Each role, solution and strategy, has an ensemble of models (D5); each call draws one with the
run's generator. Before anything else, every model gets a test request, and a failed one stops
the run (D39); a model failing too often in a row is dropped, and a role left without one stops
the run. Every call to a model, test requests and failed calls included, is recorded in
llm_calls.jsonl with its tokens, time and cost (D6), and the totals of each role are printed at
the end.

Stopping (my-evolve's ME-D53, ME-D54): the first Ctrl+C lets the iterations in flight finish and
be saved, then the run ends as usual; it only sets a flag, which the main thread reads between
two steps, so that it never interrupts an iteration being saved. A second Ctrl+C, or SIGTERM
(Linux, macOS), stops at once: the worker threads are not waited for, and the iterations in
flight are lost; everything finished is already saved. Whoever started the run removes its
containers, evaluator and strategy workers, however it ends.

Everything is logged (D41, my-evolve's ME-D52): the console shows one line per iteration and the
strategy level's events, verbose adds the details, and log.txt gets everything. The run ends with
a summary, however it ends: the iterations done and why the run stopped, the best score, the
solutions by status, the strategies deployed and how they ended, and the tokens and cost of each
role and each model.
"""

import logging
import random
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from my_evox import console, solution_prompt, statistics, strategy_prompt
from my_evox.archive import Archive
from my_evox.checks import MarkerError, Rejected, check_child, split_evolve_blocks
from my_evox.evaluator import Evaluator
from my_evox.fingerprints import changed_parts, fingerprints
from my_evox.judge import Judge
from my_evox.languages import fingerprint, line_comment
from my_evox.llm import CHECK_PROMPT, LLM, Ensemble, LLMError, LLMReply, NoModelLeft
from my_evox.logs import setup_logging, stop_logging
from my_evox.operators import (
    GENERATED,
    GENERIC_TEXTS,
    OperatorTextError,
    OperatorTexts,
    generation_prompt,
    texts_from_reply,
)
from my_evox.problem import EVOLVED, STATIC, Problem, StrategySettings, resolved
from my_evox.prompt import Prompt
from my_evox.records import (
    LLMCall,
    Result,
    Solution,
    Status,
    StrategyRecord,
    Usage,
    format_score,
    new_id,
)
from my_evox.replies import ParsedReply, extract_tagged, parse_reply
from my_evox.run_folder import (
    HistoryRow,
    RunFolder,
    RunFolderError,
    git_commit,
    load_strategies,
    now,
)
from my_evox.store import Store
from my_evox.strategies import (
    MAX_STRIKES,
    Selection,
    builtin_strategy_code,
    random_strategy_code,
    strategy_rng,
    strategy_seed,
)
from my_evox.strategy_handle import StrategyHandle, StrategyLimits, WorkerError, WorkerLauncher
from my_evox.strategy_loader import (
    LoadedStrategy,
    StrategyError,
    load_strategy,
    replay_and_check,
)
from my_evox.strategy_writer import StrategyReply, check_lengths, parse_strategy_reply
from my_evox.tasks import CALL, EVALUATE, InFlight, TaskPool, TaskResult
from my_evox.view import RunFacts, StrategyFacts, View

logger = logging.getLogger(__name__)

# The two roles a model can have (D5)
SOLUTION_ROLE = "solution"
STRATEGY_ROLE = "strategy"
# The statuses after which a selection is tried again (D35): the program's faults. An error is
# the infrastructure's fault, and is not retried.
RETRIED_STATUSES = (Status.REJECTED, Status.FAILED, Status.TIMEOUT, Status.INVALID)
# How many times the trial before deployment asks a new strategy to select (D32; the plan's P5)
TRIAL_SELECTS = 5
# The attempts at a new strategy, repairs included (D34)
REPAIR_ATTEMPTS = 3
# How long the main thread waits for a finished task before looking again, in seconds: short,
# so that Ctrl+C reaches it promptly
WAIT_SECONDS = 0.1
# Why a strategy is retired
STAGNATED = "stagnated"
STRUCK_OUT = "struck out"


class RunError(Exception):
    """Raised when a run cannot start or go on; the message says why."""


class StopNow(KeyboardInterrupt):
    """Stops a run at once: a second Ctrl+C, or SIGTERM (ME-D54)."""


def stop_on_sigterm() -> Any:
    """Make SIGTERM stop a run at once, as a second Ctrl+C does; return the previous handler.

    SIGTERM exists on Linux and macOS only: on Windows nothing changes, and None is returned.
    Call it from the main thread.
    """
    if sys.platform == "win32" or not hasattr(signal, "SIGTERM"):
        return None

    def handler(signal_number: int, frame: Any) -> None:
        raise StopNow("SIGTERM")

    return signal.signal(signal.SIGTERM, handler)


@dataclass(frozen=True)
class RunOptions:
    """How a run is made: what the command line gives."""

    # How many iterations the run makes in all
    iterations: int
    # The run folder; one that holds a run is continued (D42)
    output: Path
    # The run's seed, from which every random generator is derived (D44); None to draw one.
    # A continued run keeps its own.
    seed: int | None
    # Identifies the run, and labels its containers
    run_id: str
    # True to show every detail on the console, as log.txt does
    verbose: bool = False
    # The most iterations in flight at once, each on a thread of its own (D9)
    workers: int = 1
    # The run stops starting iterations once the best score reaches target_score, or after
    # patience completed iterations without a better best score; None for no such stop
    # (ME-D37)
    target_score: float | None = None
    patience: int | None = None
    # The command that started the run, for run.json
    command: tuple[str, ...] = field(default_factory=tuple)
    # The problem file, copied into the run folder; None to copy none
    problem_file: Path | None = None


@dataclass
class ActiveStrategy:
    """The strategy choosing the iterations, held by its worker, and its record."""

    strategy: StrategyHandle
    record: StrategyRecord


class Run:
    """The state of one run: its solutions, its strategies, and what it talks to."""

    def __init__(
        self,
        problem: Problem,
        solution_models: Ensemble,
        strategy_models: Ensemble,
        evaluator: Evaluator,
        folder: RunFolder,
        launcher: WorkerLauncher,
        options: RunOptions,
        saved: dict[str, Any] | None = None,
    ) -> None:
        """Prepare a run; saved, the run folder's run.json, makes it a continued one (D42), and
        options.seed must then be its seed."""
        assert options.seed is not None
        self.problem: Problem = problem
        # How the run was started
        self.options: RunOptions = options
        # The initial program's code, whose code outside the evolve blocks every child keeps
        self.initial_code: str = problem.initial_program.read_text(encoding="utf-8")
        # The models of the two roles (D5), by role
        self.models: dict[str, Ensemble] = {
            SOLUTION_ROLE: solution_models,
            STRATEGY_ROLE: strategy_models,
        }
        self.evaluator: Evaluator = evaluator
        self.folder: RunFolder = folder
        # How many iterations the run makes in all
        self.iterations: int = options.iterations
        # The run's seed, from which every random generator is derived (D44)
        self.seed: int = options.seed
        # The run's own generator, for the framework's draws: which model answers a call
        self.rng: random.Random = random.Random(options.seed)
        # Identifies the run, and labels its containers
        self.run_id: str = options.run_id
        # What each role's calls took
        self.usage: dict[str, Usage] = {SOLUTION_ROLE: Usage(), STRATEGY_ROLE: Usage()}
        # Every solution of the run
        self.store: Store = Store()
        # Where the strategies' workers run, and how long their calls may take (D10)
        self.launcher: WorkerLauncher = launcher
        # The strategies' settings, with W and the warm-up set for the run's length (D25), as
        # its first session set them: a continued run with more iterations keeps them
        settings = resolved(problem.strategies, options.iterations)
        if saved is not None:
            settings = replace(settings, window=saved["window"], warm_up=saved["warm_up"])
        self.settings: StrategySettings = settings
        self.limits: StrategyLimits = StrategyLimits(
            settings.select_timeout, settings.observe_timeout, settings.replay_timeout
        )
        # The random strategy, the stand-in for a strategy that fails while it runs (D36): the
        # framework's own code, run in this process so that it cannot fail as a worker can
        self.random_strategy: LoadedStrategy = load_random_strategy(options.seed)
        # The active strategy: at first the built-in initial strategy (D17), whose worker start()
        # starts
        code = builtin_strategy_code(settings.initial_strategy)
        self.active: ActiveStrategy = initial_strategy(self.handle_for(code, 0))
        # How many strategies the strategy model has written, rejected ones included
        self.strategies_written: int = 0
        # Each deployed strategy's judge, by its id: a child finishing after its strategy was
        # retired is judged for it still (D9)
        self.judges: dict[str, Judge] = {self.active.record.id: self.new_judge()}
        # The deployed strategies, each in its current state (D26)
        self.archive: Archive = Archive()
        # The calls recorded in llm_calls.jsonl so far: the last one's line
        self.calls_recorded: int = 0
        # The texts of the change sizes (D14): skydiscover's generic ones until start() settles
        # the run's
        self.operator_texts: OperatorTexts = GENERIC_TEXTS
        # The run's one direction, in D4's static ablation; None otherwise
        self.static_direction: str | None = None
        # The iteration of the run's last record, for the view (D15); 0 before any
        self.last_record_iteration: int = 0
        # The active strategy's strikes during its deployment (D36)
        self.strikes: int = 0
        # What each model's calls took, by its name, both roles together (D6)
        self.model_usage: dict[str, Usage] = {}
        # The iterations started so far, and those done, skipped ones included: the rows of
        # history.csv
        self.started: int = 0
        self.completed: int = 0
        # The iterations a continued run's earlier sessions did, and the lowest number a new
        # iteration may take: one lost when the run stopped is done again under its number
        self.done_before: set[int] = set()
        self.next_number: int = 1
        # The iterations completed when the best score last improved, for --patience
        self.best_changed_at: int = 0
        # The fingerprints of the children being evaluated, with their ids, so that a
        # duplicate in flight is rejected too (D33)
        self.pending: dict[str, str] = {}
        # The iterations in a row that ended in an error not the program's fault (ME-D38)
        self.errors_in_a_row: int = 0
        # Why the run stops starting iterations before the last; None while it goes on
        self.stop_reason: str | None = None
        # True once Ctrl+C was pressed while iterations ran (ME-D53)
        self.interrupted: bool = False
        # What run.json holds, this session's record last
        self.info: dict[str, Any] = saved or self.new_run_info()
        if saved is not None:
            saved["sessions"].append(self.new_session())
        # The attempts at new strategies that failed their checks (D34)
        self.rejected_attempts: int = 0

    def start(self) -> None:
        """Send every model its test request, evaluate and keep the initial program, settle the
        run's operator texts, and start the initial strategy's worker. Raises RunError if one
        of them fails.

        run.json is written first, so that a session that fails at once is recorded too.
        """
        self.folder.save_run_info(self.info)
        if self.options.problem_file is not None:
            self.folder.save_problem(self.options.problem_file)
        self.check_models()
        initial = self.evaluated_initial_program()
        self.operator_texts = self.written_operator_texts()
        if self.settings.directions == STATIC:
            self.static_direction = self.written_static_direction()
            self.folder.save_static_direction(self.static_direction)
        self.session["system_messages"] = {
            SOLUTION_ROLE: solution_prompt.system_message(self.problem),
            STRATEGY_ROLE: self.strategy_system_message(),
        }
        self.folder.save_run_info(self.info)
        self.keep(initial)
        self.folder.save_snapshot(initial, 0)
        # The built-in strategies are checked like any other, though they are the framework's
        # own code.
        try:
            replay_and_check(self.random_strategy, self.store, self.view(1))
            self.prepare(self.active.strategy, 1, 0)
        except StrategyError as error:
            raise RunError(f"the initial strategy fails its checks: {error}") from error
        self.begin_deployment(0)

    def restore(self) -> None:
        """Continue the run in the run folder (D42): the store, the archive and the operator
        texts are read back, each strategy's judge is rebuilt from its stored children, and
        the active strategy from the history, by replay (D16). The initial program is not
        evaluated again.

        Children of iterations without a row in history.csv are dropped first, and their
        iterations done again. The run's generator is reseeded from its seed and the number
        of solutions, so that its draws continue instead of repeating the first session's
        (D44). Raises RunError if the run cannot be continued.
        """
        self.folder.save_run_info(self.info)
        self.check_models()
        try:
            history = self.folder.load_history()
            self.done_before = {row.iteration for row in history}
            dropped = self.folder.drop_unfinished(self.done_before)
            solutions = self.folder.load_solutions()
            strategies = load_strategies(self.folder.path)
            self.operator_texts = OperatorTexts(**self.folder.load_operator_texts())
            if self.settings.directions == STATIC:
                self.static_direction = self.folder.load_static_direction()
        except (RunFolderError, OSError, ValueError, TypeError, KeyError) as error:
            raise RunError(f"the run cannot be continued: {error}") from None
        if not solutions or solutions[0].parent_id is not None:
            raise RunError("the run cannot be continued: it has no initial program")
        for solution in solutions:
            self.store.add(solution)
        self.rng.seed(f"{self.seed}/{len(solutions)}")
        self.started = self.completed = len(history)
        # The best's row says when it was found; the initial program has none
        best = self.store.best()
        found = [row.completed for row in history if best and row.solution_id == best.id]
        self.best_changed_at = found[0] if found else 0
        self.session["system_messages"] = {
            SOLUTION_ROLE: solution_prompt.system_message(self.problem),
            STRATEGY_ROLE: self.strategy_system_message(),
        }
        self.folder.save_run_info(self.info)
        self.restore_strategies(strategies)
        best = self.store.best()
        if best is not None:
            self.folder.save_best(best)
        logger.info(console.continuing_line(self.completed, self.iterations, best, dropped))

    def restore_strategies(self, records: list[StrategyRecord]) -> None:
        """Rebuild the archive, each deployed strategy's judge, and the active strategy, from
        the strategies' last lines. Raises RunError if there is not exactly one active."""
        self.strategies_written = max((record.number for record in records), default=0)
        self.rejected_attempts = sum(record.status == "rejected" for record in records)
        deployed = [record for record in records if record.status != "rejected"]
        for entry in deployed:
            self.archive.put(entry)
            self.judges[entry.id] = self.rebuilt_judge(entry)
        self.last_record_iteration = max(
            (
                child.iteration
                for judge in self.judges.values()
                for child, record in zip(judge.children, judge.set_records, strict=True)
                if record
            ),
            default=0,
        )
        active = [entry for entry in deployed if entry.status == "active"]
        if len(active) != 1:
            raise RunError(f"the run cannot be continued: {len(active)} active strategies")
        self.activate(active[0])

    def rebuilt_judge(self, entry: StrategyRecord) -> Judge:
        """Return a deployed strategy's judge as it was: its children judged in the order they
        were stored, each against the best score of its moment, its trial as it was."""
        judge = self.new_judge()
        judge.new_strategy(entry.best_start or 0.0)
        best_before: float | None = None
        for solution in self.store.all():
            if solution.strategy_id == entry.id and best_before is not None:
                judge.record(solution, best_before)
            if solution.score is not None:
                best_before = max(solution.score, best_before or solution.score)
        judge.children_in_trial = len(judge.gains) - entry.trial_start
        return judge

    def activate(self, entry: StrategyRecord) -> None:
        """Make the strategy of entry the active one again: its worker started, its state
        rebuilt by replay (D16), its generator seeded so that its draws continue too (D44).
        Raises RunError if it cannot be rebuilt."""
        seed = f"{strategy_seed(self.seed, entry.number)}/{len(self.store.all())}"
        handle = StrategyHandle(self.launcher, entry.code or "", seed, self.limits)
        try:
            handle.start()
            handle.replay(self.store.all())
        except StrategyError as error:
            handle.close()
            raise RunError(
                f"the active strategy {entry.number} cannot be rebuilt: {error}"
            ) from error
        except WorkerError as error:
            raise RunError(str(error)) from error
        self.active = ActiveStrategy(handle, entry)
        self.strikes = entry.strikes

    def handle_for(self, code: str, number: int) -> StrategyHandle:
        """Return the handle of strategy number's worker, not started yet; its random generator
        is seeded from the run's seed and the strategy's number (D44)."""
        return StrategyHandle(self.launcher, code, strategy_seed(self.seed, number), self.limits)

    def prepare(self, handle: StrategyHandle, iteration: int, number: int) -> None:
        """Check strategy number, held by handle, as D32 does, as a new strategy before
        iteration: its worker loads it (its class and two methods), the history is replayed
        through it (D16), then the trial asks it to select TRIAL_SELECTS times, each answer
        valid and in time.

        A strategy picking the same parent in every trial call is logged, not rejected: no
        child arrives between the calls. Raises StrategyError at the first failure, the worker
        then closed; RunError if the worker cannot start at all.
        """
        view = self.view(iteration, self.new_judge().facts())
        try:
            handle.start()
            handle.replay(self.store.all())
            parents = {handle.select(view).parent_id for _ in range(TRIAL_SELECTS)}
        except StrategyError:
            handle.close()
            raise
        except WorkerError as error:
            raise RunError(str(error)) from error
        if len(parents) == 1 and len(view.working()) > 1:
            logger.info(console.same_parent_line(number, TRIAL_SELECTS))
        logger.debug(
            "strategy %d passed its checks: %d solutions replayed, %d selections in its trial",
            number,
            len(self.store.all()),
            TRIAL_SELECTS,
        )

    def close(self) -> None:
        """Stop the active strategy's worker."""
        self.active.strategy.close()

    def check_models(self) -> None:
        """Send every model of both roles a test request, recorded like any call (D39).

        Raises RunError at the first that fails: a run without one of its roles is no EvoX run.
        """
        for role, ensemble in self.models.items():
            for model in ensemble.models:
                try:
                    self.call(model, CHECK_PROMPT, role, iteration=0)
                except LLMError as error:
                    raise RunError(f"the {role} model's test request failed: {error}") from error

    def evaluated_initial_program(self) -> Solution:
        """Return the initial program, evaluated.

        Raises RunError if its evolve blocks are broken (every child's are checked against
        them), or if it gets no score.
        """
        try:
            split_evolve_blocks(self.initial_code, self.problem.language)
        except MarkerError as error:
            raise RunError(f"the initial program's evolve blocks are broken: {error}") from None
        result = self.evaluator.evaluate(self.initial_code)
        if not result.works:
            raise RunError(f"the initial program gets no score: {result.error}")
        code_fingerprint = fingerprint(self.initial_code, self.problem.language)
        return Solution(
            new_id(), self.initial_code, result, None, 0, None, None, fingerprint=code_fingerprint
        )

    def written_static_direction(self) -> str:
        """Return the run's one direction, which the strategy model writes from the problem
        alone, in D4's static ablation. Raises RunError if the call fails, or its reply holds no
        direction within the cap."""
        cap = self.settings.direction_cap
        prompt = strategy_prompt.static_direction_prompt(self.problem.description, cap)
        try:
            reply = self.ask(STRATEGY_ROLE, prompt, iteration=0)
        except LLMError as error:
            raise RunError(f"the static direction could not be written: {error}") from error
        direction = extract_tagged(reply.text, "DIRECTION")
        if not direction or len(direction) > cap:
            raise RunError(
                "the static direction could not be written: the reply has no <DIRECTION> "
                f"section of at most {cap} characters"
            )
        return direction

    def written_operator_texts(self) -> OperatorTexts:
        """Return the run's operator texts, saved in the run folder (D14): skydiscover's generic
        ones, or ones with examples the strategy model writes now, as the problem file asks.

        Raises RunError if the strategy model's call fails, or its reply holds no examples.
        """
        texts = GENERIC_TEXTS
        if self.problem.prompt.operator_texts == GENERATED:
            problem = self.problem
            evaluator_code = problem.evaluator_script.read_text(encoding="utf-8")
            prompt = generation_prompt(problem.description, evaluator_code, problem.packages)
            try:
                reply = self.ask(STRATEGY_ROLE, prompt, iteration=0)
                texts = texts_from_reply(reply.text)
            except (LLMError, OperatorTextError) as error:
                raise RunError(f"the operator texts could not be written: {error}") from error
        self.folder.save_operator_texts(texts.to_dict())
        return texts

    def new_run_info(self) -> dict[str, Any]:
        """Return what run.json says of a new run: its id, seed and problem, its W and warm-up
        (D25), and the record of this session."""
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "problem": self.problem.name,
            # What a continued run must not change (ME-D50)
            "fingerprints": fingerprints(self.problem),
            "window": self.window,
            "warm_up": self.warm_up,
            "sessions": [self.new_session()],
        }

    def new_session(self) -> dict[str, Any]:
        """Return the record of this session: when it started, how (the command, the code's
        commit, the iterations), its models and their settings. The system messages join it
        once they are known, and the end once the session ends."""
        return {
            "started_at": now(),
            "ended_at": None,
            "end": None,
            "command": list(self.options.command),
            "git_commit": git_commit(),
            "iterations": self.iterations,
            "workers": self.options.workers,
            "target_score": self.options.target_score,
            "patience": self.options.patience,
            "verbose": self.options.verbose,
            "models": {
                role: [model.name for model in ensemble.models]
                for role, ensemble in self.models.items()
            },
            # The models' settings name the variables holding the API keys, never the keys
            "llm": asdict(self.problem.llm),
        }

    @property
    def session(self) -> dict[str, Any]:
        """This session's record in run.json: the last one."""
        session: dict[str, Any] = self.info["sessions"][-1]
        return session

    def end_session(self, reason: str) -> None:
        """Record in run.json when and how this session ended."""
        self.session.update(ended_at=now(), end=reason)
        self.folder.save_run_info(self.info)

    def strategy_system_message(self) -> str:
        """Return the strategy prompt's system message, the same for the whole run."""
        return strategy_prompt.system_message(self.settings, self.operator_texts)

    def run_iterations(self) -> None:
        """Run the iterations, up to options.workers at once (D9), until every one is done or
        the run stops.

        The first Ctrl+C stops new iterations from starting, and the run ends once those in
        flight are done (ME-D53); a second raises StopNow (ME-D54). Ctrl+C is handled by
        on_ctrl_c, except outside the main thread, where Python lets no handler be installed:
        it is then caught as KeyboardInterrupt between steps.
        """
        # A continued run may have reached its target, or run out of patience, already.
        self.check_stop()
        pool = TaskPool(self.options.workers)
        in_flight: dict[int, InFlight] = {}
        in_main_thread = threading.current_thread() is threading.main_thread()
        previous_handler = signal.getsignal(signal.SIGINT)
        if in_main_thread:
            signal.signal(signal.SIGINT, self.on_ctrl_c)
        try:
            while self.step_noticing_ctrl_c(pool, in_flight):
                pass
        finally:
            pool.close()
            if in_main_thread:
                signal.signal(signal.SIGINT, previous_handler or signal.default_int_handler)

    def on_ctrl_c(self, signal_number: int, frame: Any) -> None:
        """Handle Ctrl+C while iterations run: the first sets a flag, the second stops at once.

        A flag, not an exception: Ctrl+C arriving while the main thread saves an iteration
        would otherwise leave that iteration half saved.
        """
        if self.interrupted:
            raise StopNow("a second Ctrl+C")
        self.interrupted = True

    def step_noticing_ctrl_c(self, pool: TaskPool, in_flight: dict[int, InFlight]) -> bool:
        """Take one step, after saying that the run stops if Ctrl+C was just pressed; a
        KeyboardInterrupt, outside the main thread, counts as a Ctrl+C."""
        if self.interrupted and self.stop_reason is None:
            self.stop_reason = "stopped by Ctrl+C"
            logger.info(console.ctrl_c_line(len(in_flight)))
        try:
            return self.step(pool, in_flight)
        except StopNow:
            raise
        except KeyboardInterrupt:
            if self.interrupted:
                raise StopNow("a second Ctrl+C") from None
            self.interrupted = True
            return True

    def step(self, pool: TaskPool, in_flight: dict[int, InFlight]) -> bool:
        """Start selections while fewer than options.workers iterations are in flight, then
        wait a short while for a finished task and handle it. Return False once nothing is
        left to do."""
        while self.may_start() and len(in_flight) < self.options.workers:
            selection = self.select(self.upcoming())
            logger.debug(console.selection_line(self.upcoming(), selection, self.store))
            self.start_attempt(pool, in_flight, selection, self.active.record, [])
        if not in_flight:
            return False
        task = pool.next_result(WAIT_SECONDS)
        if task is None:
            return True
        state = in_flight[task.iteration]
        if task.kind == CALL:
            if self.after_call(state, task):
                pool.submit(EVALUATE, state.iteration, self.evaluator.evaluate, state.code)
                return True
        else:
            self.after_evaluation(state, task)
        del in_flight[task.iteration]
        self.after_attempt(pool, in_flight, state)
        return True

    def start_attempt(
        self,
        pool: TaskPool,
        in_flight: dict[int, InFlight],
        selection: Selection,
        strategy: StrategyRecord,
        failed: list[Solution],
    ) -> None:
        """Start an iteration, an attempt at strategy's selection: build its prompt, draw its
        model, and hand the call to a thread."""
        iteration = self.upcoming()
        self.next_number = iteration + 1
        self.started += 1
        direction = self.static_direction if self.static_direction else strategy.direction
        prompt = self.prompt_for(selection, failed, direction)
        model = self.draw_model(SOLUTION_ROLE)
        state = InFlight(iteration, selection, strategy, failed, model, prompt)
        in_flight[state.iteration] = state
        pool.submit(CALL, state.iteration, model.complete, prompt)

    def after_attempt(
        self, pool: TaskPool, in_flight: dict[int, InFlight], state: InFlight
    ) -> None:
        """After an iteration: the selection's next attempt if its child was rejected, failed,
        timed out or was invalid, while attempts remain (D35); otherwise the selection is over,
        and the active strategy is judged.

        A working child, an error (not the program's fault), a failed call, or the run's last
        iteration started ends a selection. A strategy is judged only once one is over, never in
        the middle of one, and not once the last iteration has started: a new strategy would
        never run.
        """
        child = state.child
        attempts = len(state.failed) + 1
        retried = child is not None and child.result.status in RETRIED_STATUSES
        if child is not None and retried and self.may_start():
            if attempts < self.problem.attempts_per_selection:
                failed = [*state.failed, child]
                self.start_attempt(pool, in_flight, state.selection, state.strategy, failed)
                return
        if self.may_start():
            self.judge_active()

    def upcoming(self) -> int:
        """Return the number the next iteration takes: the lowest not yet used, an earlier
        session's iterations left out."""
        number = self.next_number
        while number in self.done_before:
            number += 1
        return number

    def may_start(self) -> bool:
        """True while iterations remain to start, and nothing stops the run, Ctrl+C included."""
        running = self.stop_reason is None and not self.interrupted
        return running and self.started < self.iterations

    def check_stop(self) -> None:
        """Stop the run from starting iterations once the best score reaches the target, or
        after patience completed iterations without a better best score, when given (ME-D37);
        say why once."""
        options = self.options
        reason = None
        if options.target_score is not None and self.store.best_score() >= options.target_score:
            reason = "target score reached"
        elif options.patience is not None:
            if self.completed - self.best_changed_at >= options.patience:
                reason = "patience ran out"
        if reason is not None and self.stop_reason is None:
            self.stop_reason = reason
            logger.info("Stopping: %s", reason)

    def count_error(self, is_error: bool) -> None:
        """Count an iteration that ended in an error, or start the count again after one that
        did not; enough in a row stop the run (ME-D38)."""
        self.errors_in_a_row = self.errors_in_a_row + 1 if is_error else 0
        if self.errors_in_a_row >= self.problem.max_errors_in_a_row and self.stop_reason is None:
            self.stop_reason = "too many errors in a row"
            logger.info("Stopping: %d errors in a row", self.errors_in_a_row)

    def judge_active(self) -> None:
        """Replace the active strategy if it struck out (D36) or stagnated (D25), once the
        iterations started so far are its last.

        When fewer iterations remain than a new strategy's warm-up, none is written, since it
        could never be judged (D25): a stagnated strategy runs to the end, and one that struck
        out gives way to the random built-in.
        """
        iteration = self.started
        too_late = self.iterations - iteration < self.warm_up
        number = self.active.record.number
        if self.strikes >= MAX_STRIKES:
            logger.info(console.struck_out_line(number, self.strikes, too_late))
            if too_late:
                self.retire_active(iteration, STRUCK_OUT)
                self.deploy(self.random_stand_in(iteration), iteration)
            else:
                self.replace_strategy(iteration, STRUCK_OUT)
        elif self.judge.stagnated() and not too_late:
            score = self.judge.strategy_score()
            logger.info(console.stagnated_line(number, score, self.window))
            self.replace_strategy(iteration, STAGNATED)

    @property
    def judge(self) -> Judge:
        """The active strategy's judge."""
        return self.judges[self.active.record.id]

    def new_judge(self) -> Judge:
        """Return a judge of a new strategy, with the run's settings (D24, D25)."""
        settings = self.settings
        return Judge(
            self.window,
            self.warm_up,
            settings.tau_relative,
            settings.tau_floor,
            settings.score_clipping,
        )

    @property
    def window(self) -> int:
        """W, for this run (D25)."""
        assert self.settings.window is not None
        return self.settings.window

    @property
    def warm_up(self) -> int:
        """n_min, for this run (D20)."""
        assert self.settings.warm_up is not None
        return self.settings.warm_up

    def after_call(self, state: InFlight, task: TaskResult) -> bool:
        """Handle the solution model's reply to an iteration; return True if its child must be
        evaluated.

        A failed call skips the iteration (D39). A reply without a program, or whose program
        fails a check, gives a rejected child, never evaluated (D33); one that passes is
        evaluated, its fingerprint meanwhile among those in flight.
        """
        if isinstance(task.error, LLMError):
            self.skip(state, task.error, task.duration)
            return False
        if task.error is not None:
            self.fail(state, task.error, task.duration)
            return False
        reply: LLMReply = task.value
        self.record_call(
            call_record(
                SOLUTION_ROLE, state.iteration, None, state.prompt, reply, state.model, None
            )
        )
        self.models[SOLUTION_ROLE].record_success(state.model.name)
        log_call(SOLUTION_ROLE, reply)
        try:
            state.parsed = self.parsed_reply(state, reply.text)
            rejection = self.checked(state)
        except Exception as error:
            # The checks' own failure, not the program's (ME-D38)
            code = state.parsed.code if state.parsed else ""
            self.finish(state, code, Result.failure(Status.ERROR, f"the checks failed: {error!r}"))
            return False
        if rejection is not None:
            self.finish(state, state.parsed.code, Result.failure(Status.REJECTED, rejection))
            return False
        return True

    def fail(self, state: InFlight, error: BaseException, duration: float) -> None:
        """Record an iteration whose call raised something other than a model's failure: it
        has no child, counts as an error (ME-D38), and still counts as done."""
        failed = LLMReply("", state.model.name, 0, 0, duration)
        call = call_record(
            SOLUTION_ROLE, state.iteration, None, state.prompt, failed, state.model, repr(error)
        )
        self.record_call(call)
        logger.info(console.error_line(state.iteration, self.iterations, repr(error)))
        self.save_history(state, None, "error")
        self.count_error(True)
        self.check_stop()

    def skip(self, state: InFlight, error: LLMError, duration: float) -> None:
        """Record an iteration whose call failed: it has no child, and still counts (D39)."""
        failed = LLMReply("", state.model.name, 0, 0, duration)
        call = call_record(
            SOLUTION_ROLE, state.iteration, None, state.prompt, failed, state.model, str(error)
        )
        self.record_call(call)
        self.models[SOLUTION_ROLE].record_failure(state.model.name)
        logger.info(console.skipped_line(state.iteration, self.iterations, str(error)))
        self.save_history(state, None)
        self.check_stop()

    def parsed_reply(self, state: InFlight, reply: str) -> ParsedReply:
        """Return the child the reply writes: a full rewrite, or changes to the parent (D37)."""
        selection = state.selection
        parent = self.store.get(selection.parent_id)
        # The other solutions, by the names the prompt gave them, for the diffs' errors
        others = {
            f"Solution {number}": self.store.get(solution_id).code
            for number, solution_id in enumerate(selection.inspiration_ids, start=1)
        }
        edit_format = self.problem.prompt.edit_format
        return parse_reply(reply, self.problem.language, parent.code, edit_format, others)

    def checked(self, state: InFlight) -> str | None:
        """Run the checks before evaluation on the iteration's reply (D33); return why its
        child is rejected, or None, the checked code and its fingerprint then kept in state."""
        parsed = state.parsed
        assert parsed is not None
        if parsed.error is not None:
            return parsed.error
        problem = self.problem
        known = {**self.store.fingerprints, **self.pending}
        try:
            code = check_child(
                parsed.code, self.initial_code, problem.language, problem.entry_functions, known
            )
        except Rejected as rejection:
            return str(rejection)
        state.code = code
        state.fingerprint = fingerprint(code, problem.language)
        if state.fingerprint is not None:
            self.pending[state.fingerprint] = state.child_id
        return None

    def after_evaluation(self, state: InFlight, task: TaskResult) -> None:
        """Handle an iteration's evaluation: its child is finished."""
        if state.fingerprint is not None:
            self.pending.pop(state.fingerprint, None)
        if task.error is not None:
            # The evaluator never raises because of a program: this is not its fault (ME-D38).
            error = f"the evaluation failed: {task.error!r}"
            self.finish(state, state.code, Result.failure(Status.ERROR, error))
            return
        result: Result = task.value
        logger.debug(
            "iteration %d: evaluated in %.1f s: %s",
            state.iteration,
            result.duration,
            result.status.value,
        )
        self.finish(state, state.code, result)

    def finish(self, state: InFlight, code: str, result: Result) -> None:
        """Store an iteration's child, show it to the active strategy, judge it for the
        strategy that chose its parent, and write its rows (D8, D9)."""
        child = self.child_of(state, code, result)
        state.child = child
        if result.error:
            # The console shows the error's last line; the log keeps all of it.
            logger.debug(
                "iteration %d: the child's whole error:\n%s", state.iteration, result.error
            )
        # The child is judged against the best score of its moment, before it joins the store.
        best_before = self.store.best_score()
        self.keep(child)
        self.show_child(child)
        if self.judges[state.strategy.id].record(child, best_before):
            self.last_record_iteration = max(self.last_record_iteration, state.iteration)
        self.save_entry(state.strategy.id, state.iteration)
        self.save_history(state, child)
        if self.store.best() is child:
            self.best_changed_at = self.completed
        self.print_iteration(state, child)
        self.count_error(result.status is Status.ERROR)
        self.check_stop()

    def child_of(self, state: InFlight, code: str, result: Result) -> Solution:
        """Return an iteration's child, tagged with its origins, its description and its
        fingerprint: with the checked code, or the reply's code when it was rejected."""
        selection = state.selection
        return Solution(
            id=state.child_id,
            code=code,
            result=result,
            parent_id=selection.parent_id,
            iteration=state.iteration,
            strategy_id=state.strategy.id,
            change=selection.change,
            description=state.parsed.description if state.parsed else None,
            inspiration_ids=selection.inspiration_ids,
            fingerprint=fingerprint(code, self.problem.language),
        )

    def save_history(
        self, state: InFlight, child: Solution | None, outcome: str = "skipped"
    ) -> None:
        """Write the completed iteration's row of history.csv, and the best solution's
        snapshot when one is due (D41). Without a child, the outcome is "skipped" (the call
        failed) or "error" (it raised something else)."""
        self.completed += 1
        best = self.store.best()
        row = HistoryRow(
            iteration=state.iteration,
            completed=self.completed,
            solution_id=child.id if child else "",
            status=child.result.status.value if child else outcome,
            score=child.score if child else None,
            best_score=best.score if best else None,
            best_id=best.id if best else "",
            model=state.model.name,
            strategy=state.strategy.number,
            change=state.selection.change,
        )
        self.folder.save_history(row)
        if best is not None and self.completed % self.problem.snapshot_every == 0:
            self.folder.save_snapshot(best, self.completed)

    def summary_lines(self, reason: str) -> list[str]:
        """Return the end-of-run summary: the iterations done and why the run stopped, the best
        score and where it was found, the solutions by status, the strategies deployed and how
        they ended, and what each role's and each model's calls took (D6)."""
        lines = [f"Run finished: {self.completed} of {self.iterations} iterations done ({reason})."]
        best = self.store.best()
        if best is not None:
            found = f"found at iteration {best.iteration}"
            lines.append(f"Best score: {format_score(best.score)}, {found}.")
        counts = self.store.counts_by_status().items()
        statuses = ", ".join(f"{count} {status.value}" for status, count in counts)
        lines.append(f"Solutions: {len(self.store.all())} ({statuses or 'none'}).")
        lines.append(console.strategies_line(self.archive.entries(), self.rejected_attempts))
        for role, usage in self.usage.items():
            lines.append(console.usage_line(f"{role} model", usage))
        for name, usage in self.model_usage.items():
            lines.append(console.usage_line(name, usage))
        return lines

    def draw_model(self, role: str) -> LLM:
        """Return a model of the role, drawn by weight among those not dropped. Raises RunError
        if every model of the role has been dropped (D39)."""
        try:
            return self.models[role].draw(self.rng)
        except NoModelLeft as error:
            raise RunError(f"the run stops: no {role} model is left, {error}") from error

    def ask(
        self,
        role: str,
        prompt: Prompt,
        iteration: int,
        strategy: int | None = None,
        model: LLM | None = None,
    ) -> LLMReply:
        """Ask model, or a model of the role drawn by weight; record the call; return the reply.

        strategy is the number of the strategy being written, for a strategy call. Raises
        LLMError, once the failed call is recorded and counted against its model, if the model
        gives no reply; RunError if every model of the role has been dropped (D39).
        """
        ensemble = self.models[role]
        model = model or self.draw_model(role)
        try:
            reply = self.call(model, prompt, role, iteration, strategy)
        except LLMError:
            ensemble.record_failure(model.name)
            raise
        ensemble.record_success(model.name)
        return reply

    def call(
        self, model: LLM, prompt: Prompt, role: str, iteration: int, strategy: int | None = None
    ) -> LLMReply:
        """Ask one model, record the call, and return the reply.

        Raises LLMError, once the failed call is recorded, if the model gives no reply.
        """
        started = time.monotonic()
        try:
            reply = model.complete(prompt)
        except LLMError as error:
            # A failed call has no reply: it is recorded with no tokens, and its error.
            failed = LLMReply("", model.name, 0, 0, time.monotonic() - started)
            self.record_call(
                call_record(role, iteration, strategy, prompt, failed, model, str(error))
            )
            raise
        self.record_call(call_record(role, iteration, strategy, prompt, reply, model, None))
        log_call(role, reply)
        return reply

    def record_call(self, call: LLMCall) -> None:
        """Write a call to llm_calls.jsonl, and count it in its role's usage."""
        self.folder.save_llm_call(call)
        self.calls_recorded += 1
        self.usage[call.role].add(call)
        self.model_usage.setdefault(call.model, Usage()).add(call)

    def view(self, iteration: int, strategy: StrategyFacts | None = None) -> View:
        """Return the view a strategy reads before iteration (D15); its own facts are the
        active strategy's unless strategy gives others."""
        run = RunFacts(
            iteration=iteration,
            iterations_left=self.iterations - iteration + 1,
            best_score=self.store.best_score(),
            iterations_since_record=iteration - 1 - self.last_record_iteration,
            active_strategies=1,
        )
        return self.store.view(run, strategy or self.judge.facts())

    def select(self, iteration: int) -> Selection:
        """Return the active strategy's selection for iteration; the random strategy's if the
        active one fails."""
        view = self.view(iteration)
        try:
            return self.active.strategy.select(view)
        except StrategyError as error:
            self.strike(error, "the random strategy chooses this iteration")
            return self.random_strategy.select(view)

    def prompt_for(
        self, selection: Selection, failed: list[Solution], direction: str | None
    ) -> Prompt:
        """Return the solution prompt for a selection: its parent and inspirations, the
        direction of the strategy that chose it, and its failed attempts so far."""
        request = solution_prompt.Request(
            parent=self.store.get(selection.parent_id),
            inspirations=[self.store.get(solution_id) for solution_id in selection.inspiration_ids],
            direction=direction,
            change_text=self.operator_texts.text(selection.change),
            best_score=self.store.best_score(),
            failed_attempts=list(failed),
        )
        return solution_prompt.build(self.problem, request)

    def keep(self, solution: Solution) -> None:
        """Store a solution and write it to the run folder, with best_program if it is the best."""
        self.store.add(solution)
        self.folder.save_solution(solution)
        if self.store.best() is solution:
            self.folder.save_best(solution)

    def show_child(self, child: Solution) -> None:
        """Pass the child to the active strategy; if the strategy fails, it gets a strike and the
        run goes on."""
        try:
            self.active.strategy.observe(child)
        except StrategyError as error:
            self.strike(error, "this child goes unobserved")

    def strike(self, error: StrategyError, consequence: str) -> None:
        """Count a strike against the active strategy (D36), saying so with its consequence,
        and restart its worker if the failure ended it."""
        self.strikes += 1
        said = f"strike {self.strikes} of {MAX_STRIKES}; {consequence}"
        logger.info(console.strategy_failed_line(self.active.record.number, str(error), said))
        if not self.active.strategy.alive and self.strikes < MAX_STRIKES:
            self.restart_active()

    def restart_active(self) -> None:
        """Start a fresh worker for the active strategy, its state rebuilt by replay (D16, D36).

        If that fails too, the strategy stays without a worker: its next calls fail, each a
        strike.
        """
        handle = self.active.strategy
        try:
            handle.start()
            handle.replay(self.store.all())
        except StrategyError as error:
            consequence = "its worker could not be restarted"
            number = self.active.record.number
            logger.info(console.strategy_failed_line(number, str(error), consequence))
        except WorkerError as error:
            raise RunError(str(error)) from error

    def print_iteration(self, state: InFlight, child: Solution) -> None:
        """Log the iteration's line: the child, the best score, the strategy that chose its
        parent and its score."""
        line = console.iteration_line(
            state.iteration,
            self.iterations,
            child,
            self.store.best_score(),
            state.strategy.number,
            self.judges[state.strategy.id].strategy_score(),
        )
        logger.info(line)

    def replace_strategy(self, iteration: int, reason: str) -> None:
        """Replace the active strategy, retired for reason, by a new one.

        If no new strategy passes its checks, a stagnated strategy gets another trial; one that
        struck out gives way to the random built-in (D34).
        """
        candidate = self.write_candidate(iteration, reason)
        if candidate is None and reason == STAGNATED:
            logger.info(console.another_trial_line(self.active.record.number))
            self.judge.new_trial()
            return
        if candidate is None:
            logger.info(console.stand_in_line(self.active.record.number))
            candidate = self.random_stand_in(iteration)
        self.retire_active(iteration, reason)
        self.deploy(candidate, iteration)

    def random_stand_in(self, iteration: int) -> ActiveStrategy:
        """Return the random built-in, ready to stand in for a struck-out strategy, as a new
        deployment numbered 0 (D34). Raises RunError if it fails its checks: the framework's own
        code must not."""
        handle = self.handle_for(random_strategy_code(), 0)
        try:
            self.prepare(handle, iteration + 1, 0)
        except StrategyError as error:
            raise RunError(f"the random built-in fails its checks: {error}") from error
        return initial_strategy(handle)

    def write_candidate(self, iteration: int, reason: str) -> ActiveStrategy | None:
        """Ask the strategy model for a new strategy, the active one having ended for reason,
        and check it (D32); if it fails, send it back in the same conversation, with the error,
        up to REPAIR_ATTEMPTS attempts in all (D34). A failed call counts as an attempt (D39),
        and is followed by the same request.

        Returns the strategy ready to deploy, its state rebuilt by replay (D16), or None if
        every attempt failed.
        """
        self.strategies_written += 1
        origins, prompt = self.strategy_request(iteration, reason)
        for attempt in range(1, REPAIR_ATTEMPTS + 1):
            record = replace(origins, id=new_id(), attempt=attempt)
            try:
                text = self.ask(STRATEGY_ROLE, prompt, iteration, record.number).text
            except LLMError as error:
                self.reject(replace(record, call=self.calls_recorded), str(error))
                continue
            # The call that wrote the reply is the last one recorded
            record = replace(record, call=self.calls_recorded)
            try:
                reply = parse_strategy_reply(text, self.settings.directions == EVOLVED)
                record = replace(
                    record, code=reply.code, direction=reply.direction, analysis=reply.analysis
                )
                return self.deployable(reply, record, iteration)
            except StrategyError as error:
                self.reject(record, str(error))
                prompt = prompt.followed_by(text, strategy_prompt.repair_message(str(error)))
        return None

    def strategy_request(self, iteration: int, reason: str) -> tuple[StrategyRecord, Prompt]:
        """Draw the strategy to revise and the other strategies shown (D27, D28), the active
        one having just ended for reason; return the new strategy's record so far, holding
        their ids, and the prompt asking for it."""
        ended = replace(self.archive.get(self.active.record.id), reason=reason)
        temperature = self.settings.rank_temperature
        parent, others = self.archive.draw_origins(ended, self.rng, temperature)
        origins = StrategyRecord(
            "",
            self.strategies_written,
            "rejected",
            code=None,
            direction=None,
            analysis=None,
            parent_id=parent.id,
            inspiration_ids=tuple(other.id for other in others),
        )
        return origins, self.strategy_prompt(iteration, parent, others)

    def deployable(
        self, reply: StrategyReply, record: StrategyRecord, iteration: int
    ) -> ActiveStrategy:
        """Return the strategy of a reply, whose record holds it, checked (D32) and ready to
        deploy before iteration. Raises StrategyError at the first check it fails."""
        settings = self.settings
        check_lengths(reply, settings.direction_cap, settings.strategy_max_chars)
        handle = self.handle_for(reply.code, record.number)
        self.prepare(handle, iteration + 1, record.number)
        return ActiveStrategy(handle, replace(record, status="active"))

    def strategy_prompt(
        self, iteration: int, parent: StrategyRecord, others: list[StrategyRecord]
    ) -> Prompt:
        """Return the prompt asking the strategy model for a new strategy, revising parent,
        once iteration is complete (Appendix B)."""
        run = strategy_prompt.RunSoFar(
            store=self.store,
            population=statistics.Population(self.store.all(), self.judge.tau),
            iteration=iteration,
            iterations=self.iterations,
            # K * W, with K = 1 (D30)
            window=self.window,
            numbers={entry.id: entry.number for entry in self.archive.entries()},
        )
        system = self.strategy_system_message()
        return strategy_prompt.build(system, self.problem, run, parent, others)

    def reject(self, record: StrategyRecord, error: str) -> None:
        """Record an attempt at a strategy that failed its checks, with whatever its reply
        held, and say what comes next."""
        self.folder.save_strategy(replace(record, error=error))
        self.rejected_attempts += 1
        logger.debug("strategy %d's whole error:\n%s", record.number, error)
        number, attempt = record.number, record.attempt
        if attempt < REPAIR_ATTEMPTS:
            consequence = f"asking for a repair (attempt {attempt + 1} of {REPAIR_ATTEMPTS})"
        else:
            consequence = f"no attempt left of {REPAIR_ATTEMPTS}"
        logger.info(console.rejected_line(number, error, consequence))

    def retire_active(self, iteration: int, reason: str) -> None:
        """Record the active strategy as retired after iteration, with its reason."""
        self.save_entry(self.active.record.id, iteration, ended=reason)

    def deploy(self, candidate: ActiveStrategy, iteration: int) -> None:
        """Make a checked strategy the active one after iteration, its predecessor's worker
        stopped; its direction reaches the next prompts."""
        self.active.strategy.close()
        self.active = candidate
        self.begin_deployment(iteration)
        logger.info(console.deployed_line(candidate.record.number, candidate.record.direction))

    def begin_deployment(self, iteration: int) -> None:
        """Start judging the active strategy, deployed once iteration is complete (0 before
        the first), and enter it in the archive with D30's vector of that moment (D26)."""
        judge = self.new_judge()
        judge.new_strategy(self.store.best_score())
        self.judges[self.active.record.id] = judge
        self.strikes = 0
        self.active.record = replace(
            self.active.record,
            first_iteration=iteration + 1,
            start_state=self.state_vector(iteration),
            best_start=judge.best_start,
        )
        self.archive.put(self.active.record)
        self.folder.save_strategy(self.active.record)

    def save_entry(self, strategy_id: str, iteration: int, ended: str | None = None) -> None:
        """Update a deployed strategy's archive entry, once iteration is complete, with what its
        judge knows of it, and append it to strategies.jsonl (D26, D41); ended, a reason,
        retires it.

        A retired strategy's entry is updated too when a child it chose finishes late (D9):
        its deployment's end, and the statistics then, stay as they were. With several workers,
        children finish out of order: the deployment's end is the highest iteration done, not
        the last to finish (Milestone 5).
        """
        entry = self.archive.get(strategy_id)
        judge = self.judges[strategy_id]
        late = entry.status == "retired"
        last = max(iteration, entry.last_iteration or 0)
        if strategy_id == self.active.record.id:
            entry = replace(entry, strikes=self.strikes)
        if ended is not None:
            entry = replace(entry, status="retired", reason=ended)
        record = replace(
            entry,
            score=judge.strategy_score(),
            last_iteration=entry.last_iteration if late else last,
            children=tuple(judge.signals()),
            champion=judge.champion(),
            score_history=tuple(judge.history),
            end_state=entry.end_state if late else self.state_vector(last),
            trial_start=len(judge.gains) - judge.children_in_trial,
        )
        self.archive.put(record)
        self.folder.save_strategy(record)

    def state_vector(self, iteration: int) -> dict[str, float]:
        """Return D30's vector of the population once iteration is complete."""
        return statistics.state_vector(
            self.store.all(), iteration, self.iterations, self.last_record_iteration, self.window
        )


def call_record(
    role: str,
    iteration: int,
    strategy: int | None,
    prompt: Prompt,
    reply: LLMReply,
    llm: LLM,
    error: str | None,
) -> LLMCall:
    """Return the record of one call: what was sent, what came back, and what it cost."""
    return LLMCall(
        role=role,
        iteration=iteration,
        strategy=strategy,
        model=reply.model,
        user_message=prompt.user,
        reply=reply.text if error is None else None,
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
        duration=reply.duration,
        cost=llm.cost(reply),
        error=error,
    )


def refuse_changes(saved: dict[str, Any], problem: Problem, path: Path) -> None:
    """Raise RunError if the run in path cannot be continued: it was started before
    fingerprints existed, or its problem has changed since (ME-D50), as the error says."""
    if not saved.get("fingerprints"):
        raise RunError(
            f"the run in {path} cannot be continued: it was started by an earlier my-evox, "
            "which saved no fingerprints"
        )
    changed = changed_parts(saved["fingerprints"], fingerprints(problem))
    if changed:
        raise RunError(
            f"the run in {path} cannot be continued: {', '.join(changed)} changed since it "
            "started; start a new run in another folder"
        )


def resolved_seed(given: int | None, saved: dict[str, Any] | None) -> int:
    """Return the run's seed: a continued run's own, the one given, or one drawn from the
    system's randomness (D44)."""
    if saved is None:
        return given if given is not None else random.SystemRandom().randrange(2**32)
    if given is not None and given != saved["seed"]:
        logger.warning("The run keeps its seed, %d: --seed %d is ignored", saved["seed"], given)
    return int(saved["seed"])


def log_call(role: str, reply: LLMReply) -> None:
    """Log the details of a call that got its reply."""
    logger.debug(
        "%s call to %s: %d tokens in, %d out, %.1f s",
        role,
        reply.model,
        reply.input_tokens,
        reply.output_tokens,
        reply.duration,
    )


def load_random_strategy(seed: int) -> LoadedStrategy:
    """Return the random strategy, loaded in this process from its code like any strategy, as
    number 0, the stand-in for a strategy that fails while it runs (D36)."""
    return load_strategy(random_strategy_code(), strategy_rng(seed, 0))


def initial_strategy(handle: StrategyHandle) -> ActiveStrategy:
    """Return the run's first active strategy, number 0, held by handle (D17).

    Its record holds its code, which the strategy model sees when it replaces it: the same code
    the worker loads, written as the strategy model must write its own.
    """
    record = StrategyRecord(new_id(), 0, "active", handle.code, direction=None, analysis=None)
    return ActiveStrategy(handle, record)


def run(
    problem: Problem,
    solution_models: Ensemble,
    strategy_models: Ensemble,
    evaluator: Evaluator,
    launcher: WorkerLauncher,
    options: RunOptions,
) -> Store:
    """Run the whole evolution and return its store of solutions; the strategies' workers are
    started by launcher, and stopped however the run ends. Everything is logged to the console
    and to log.txt in the run folder; options.verbose shows the details on the console too.

    A folder that holds a run is continued (D42), unless its problem changed since (ME-D50).
    Raises RunError if a model fails its test request, if the initial program gets no score, if
    a role is left without a model, or if the run in the folder cannot be continued or is being
    run by another process.
    """
    comment = line_comment(problem.language)
    folder = RunFolder(options.output, problem.initial_program.suffix, comment)
    try:
        folder.lock()
    except RunFolderError as error:
        raise RunError(str(error)) from None
    try:
        models = (solution_models, strategy_models)
        return run_in(folder, problem, *models, evaluator, launcher, options)
    finally:
        folder.unlock()


def run_in(
    folder: RunFolder,
    problem: Problem,
    solution_models: Ensemble,
    strategy_models: Ensemble,
    evaluator: Evaluator,
    launcher: WorkerLauncher,
    options: RunOptions,
) -> Store:
    """Run, or continue, the run of a locked run folder (D42); return its store."""
    if folder.holds_a_run() and folder.read_run_info() is None:
        raise RunError(f"{folder.path} holds solutions but no run.json: it cannot be continued")
    saved = folder.read_run_info() if folder.holds_a_run() else None
    if saved is not None:
        refuse_changes(saved, problem, folder.path)
    setup_logging(folder.path, options.verbose)
    options = replace(options, seed=resolved_seed(options.seed, saved))
    logger.info("Run folder: %s\nSeed: %d", folder.path, options.seed)
    models = (solution_models, strategy_models)
    the_run = Run(problem, *models, evaluator, folder, launcher, options, saved)
    reason = "interrupted"
    try:
        if saved is None:
            the_run.start()
        else:
            the_run.restore()
        the_run.run_iterations()
        reason = the_run.stop_reason or "completed"
    except BaseException as error:
        if not isinstance(error, KeyboardInterrupt):
            reason = f"failed: {error}"
        raise
    finally:
        the_run.close()
        the_run.end_session(reason)
        for line in the_run.summary_lines(reason):
            logger.info(line)
        stop_logging()
    return the_run.store
