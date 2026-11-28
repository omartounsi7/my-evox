"""The run: the initial program, then one iteration after another (D8), and the strategy loop.

The active strategy selects a parent, inspirations and a change size; the solution model
writes a child from the prompt, which carries the strategy's direction; the child is checked
(D33; one that fails a check is rejected, never evaluated), evaluated, stored, written to the
run folder, shown to the strategy, and judged. That is one iteration. A child that fails is
followed by another attempt at the same selection, its prompt showing the failed attempts, up
to attempts_per_selection attempts, each an iteration (D35).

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
"""

import random
import time
from dataclasses import dataclass, replace
from pathlib import Path

from my_evox import console, solution_prompt, statistics, strategy_prompt
from my_evox.archive import Archive
from my_evox.checks import MarkerError, Rejected, check_child, split_evolve_blocks
from my_evox.evaluator import Evaluator
from my_evox.judge import Judge
from my_evox.languages import fingerprint
from my_evox.llm import CHECK_PROMPT, LLM, Ensemble, LLMError, LLMReply, NoModelLeft
from my_evox.operators import (
    GENERATED,
    GENERIC_TEXTS,
    OperatorTextError,
    OperatorTexts,
    generation_prompt,
    texts_from_reply,
)
from my_evox.problem import Problem, StrategySettings, resolved
from my_evox.prompt import Prompt
from my_evox.records import LLMCall, Result, Solution, Status, StrategyRecord, Usage, new_id
from my_evox.replies import ParsedReply, parse_reply
from my_evox.run_folder import RunFolder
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
from my_evox.view import RunFacts, StrategyFacts, View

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
# Why a strategy is retired
STAGNATED = "stagnated"
STRUCK_OUT = "struck out"


class RunError(Exception):
    """Raised when a run cannot start or go on; the message says why."""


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
        iterations: int,
        seed: int,
        run_id: str,
        workers: WorkerLauncher,
    ) -> None:
        self.problem: Problem = problem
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
        self.iterations: int = iterations
        # The run's seed, from which every random generator is derived (D44)
        self.seed: int = seed
        # The run's own generator, for the framework's draws: which model answers a call
        self.rng: random.Random = random.Random(seed)
        # Identifies the run, and labels its containers
        self.run_id: str = run_id
        # What each role's calls took
        self.usage: dict[str, Usage] = {SOLUTION_ROLE: Usage(), STRATEGY_ROLE: Usage()}
        # Every solution of the run
        self.store: Store = Store()
        # Where the strategies' workers run, and how long their calls may take (D10)
        self.workers: WorkerLauncher = workers
        # The strategies' settings, with W and the warm-up set for this run's length (D25)
        settings = resolved(problem.strategies, iterations)
        self.settings: StrategySettings = settings
        self.limits: StrategyLimits = StrategyLimits(
            settings.select_timeout, settings.observe_timeout, settings.replay_timeout
        )
        # The random strategy, the stand-in for a strategy that fails while it runs (D36): the
        # framework's own code, run in this process so that it cannot fail as a worker can
        self.random_strategy: LoadedStrategy = load_random_strategy(seed)
        # The active strategy: at first the built-in initial strategy (D17), whose worker start()
        # starts
        code = builtin_strategy_code(settings.initial_strategy)
        self.active: ActiveStrategy = initial_strategy(self.handle_for(code, 0))
        # How many strategies the strategy model has written, rejected ones included
        self.strategies_written: int = 0
        # Judges the active strategy from its children
        self.judge: Judge = self.new_judge()
        # The deployed strategies, each in its current state (D26)
        self.archive: Archive = Archive()
        # The calls recorded in llm_calls.jsonl so far: the last one's line
        self.calls_recorded: int = 0
        # The texts of the change sizes (D14): skydiscover's generic ones until start() settles
        # the run's
        self.operator_texts: OperatorTexts = GENERIC_TEXTS
        # The iteration of the run's last record, for the view (D15); 0 before any
        self.last_record_iteration: int = 0
        # The active strategy's strikes during its deployment (D36)
        self.strikes: int = 0

    def start(self) -> None:
        """Send every model its test request, evaluate and keep the initial program, settle the
        run's operator texts, and start the initial strategy's worker. Raises RunError if one
        of them fails."""
        self.check_models()
        initial = self.evaluated_initial_program()
        self.operator_texts = self.written_operator_texts()
        self.folder.save_run_info(self.run_info())
        self.keep(initial)
        # The built-in strategies are checked like any other, though they are the framework's
        # own code.
        try:
            replay_and_check(self.random_strategy, self.store, self.view(1))
            self.prepare(self.active.strategy, 1, 0)
        except StrategyError as error:
            raise RunError(f"the initial strategy fails its checks: {error}") from error
        self.begin_deployment(0)

    def handle_for(self, code: str, number: int) -> StrategyHandle:
        """Return the handle of strategy number's worker, not started yet; its random generator
        is seeded from the run's seed and the strategy's number (D44)."""
        return StrategyHandle(self.workers, code, strategy_seed(self.seed, number), self.limits)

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
            print(console.same_parent_line(number, TRIAL_SELECTS))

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
                texts = texts_from_reply(reply)
            except (LLMError, OperatorTextError) as error:
                raise RunError(f"the operator texts could not be written: {error}") from error
        self.folder.save_operator_texts(texts.to_dict())
        return texts

    def run_info(self) -> dict[str, object]:
        """Return what run.json says of the run: its id, seed, models and system messages."""
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "problem": self.problem.name,
            "iterations": self.iterations,
            "models": {
                role: [model.name for model in ensemble.models]
                for role, ensemble in self.models.items()
            },
            "system_messages": {
                SOLUTION_ROLE: solution_prompt.system_message(self.problem),
                STRATEGY_ROLE: self.strategy_system_message(),
            },
        }

    def strategy_system_message(self) -> str:
        """Return the strategy prompt's system message, the same for the whole run."""
        return strategy_prompt.system_message(self.settings, self.operator_texts)

    def run_selection(self, first_iteration: int) -> int:
        """Run one selection, its first attempt at first_iteration; return the last iteration
        its attempts used.

        After a child that is rejected, failed, timed out or invalid, the solution model is
        asked again with the same selection, the failed attempts shown, up to
        attempts_per_selection attempts in all, each an iteration (D35). A working child, an
        error (not the program's fault), a failed call or the run's last iteration ends it.
        """
        selection = self.select(first_iteration)
        failed: list[Solution] = []
        end = min(first_iteration + self.problem.attempts_per_selection, self.iterations + 1)
        last_iteration = first_iteration
        for iteration in range(first_iteration, end):
            last_iteration = iteration
            child = self.attempt(selection, failed, iteration)
            if child is None or child.result.status not in RETRIED_STATUSES:
                break
            failed.append(child)
        # Judged once the selection is over, so that no strategy is replaced in the middle of its
        # own selection. After the last iteration, a new strategy would never run.
        if last_iteration < self.iterations:
            self.judge_active(last_iteration)
        return last_iteration

    def judge_active(self, iteration: int) -> None:
        """Replace the active strategy if it struck out (D36) or stagnated (D25).

        When fewer iterations remain than a new strategy's warm-up, none is written, since it
        could never be judged (D25): a stagnated strategy runs to the end, and one that struck
        out gives way to the random built-in.
        """
        too_late = self.iterations - iteration < self.warm_up
        number = self.active.record.number
        if self.strikes >= MAX_STRIKES:
            print(console.struck_out_line(number, self.strikes, too_late))
            if too_late:
                self.retire_active(iteration, STRUCK_OUT)
                self.deploy(self.random_stand_in(iteration), iteration)
            else:
                self.replace_strategy(iteration, STRUCK_OUT)
        elif self.judge.stagnated() and not too_late:
            score = self.judge.strategy_score()
            print(console.stagnated_line(number, score, self.window))
            self.replace_strategy(iteration, STAGNATED)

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

    def attempt(
        self, selection: Selection, failed: list[Solution], iteration: int
    ) -> Solution | None:
        """Make one attempt at a selection: ask the solution model, then check, evaluate, keep,
        observe and judge the child. Return the child; None if the call failed, which skips the
        iteration."""
        prompt = self.prompt_for(selection, failed)
        try:
            reply = self.ask(SOLUTION_ROLE, prompt, iteration)
        except LLMError as error:
            print(console.skipped_line(iteration, self.iterations, str(error)))
            return None
        child = self.make_child(reply, selection, iteration)
        # The child is judged against the best score of its moment, before it joins the store.
        best_before = self.store.best_score()
        self.keep(child)
        self.show_child(child)
        if self.judge.record(child, best_before):
            self.last_record_iteration = iteration
        self.save_active(iteration)
        self.print_iteration(iteration, child)
        return child

    def finish(self) -> None:
        """Print what each role's calls took. The active strategy's last line, saved after its
        last child, already holds its final state."""
        for role, usage in self.usage.items():
            print(console.usage_line(role, usage))

    def ask(self, role: str, prompt: Prompt, iteration: int, strategy: int | None = None) -> str:
        """Ask a model of the role, drawn by weight; record the call; return the reply's text.

        strategy is the number of the strategy being written, for a strategy call. Raises
        LLMError, once the failed call is recorded and counted against its model, if the model
        gives no reply; RunError if every model of the role has been dropped (D39).
        """
        ensemble = self.models[role]
        try:
            model = ensemble.draw(self.rng)
        except NoModelLeft as error:
            raise RunError(f"the run stops: no {role} model is left, {error}") from error
        try:
            reply = self.call(model, prompt, role, iteration, strategy)
        except LLMError:
            ensemble.record_failure(model.name)
            raise
        ensemble.record_success(model.name)
        return reply.text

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
        return reply

    def record_call(self, call: LLMCall) -> None:
        """Write a call to llm_calls.jsonl, and count it in its role's usage."""
        self.folder.save_llm_call(call)
        self.calls_recorded += 1
        self.usage[call.role].add(call)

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

    def prompt_for(self, selection: Selection, failed: list[Solution]) -> Prompt:
        """Return the solution prompt for a selection: its parent, inspirations and direction,
        and its failed attempts so far."""
        request = solution_prompt.Request(
            parent=self.store.get(selection.parent_id),
            inspirations=[self.store.get(solution_id) for solution_id in selection.inspiration_ids],
            direction=self.active.record.direction,
            change_text=self.operator_texts.text(selection.change),
            best_score=self.store.best_score(),
            failed_attempts=list(failed),
        )
        return solution_prompt.build(self.problem, request)

    def make_child(self, reply: str, selection: Selection, iteration: int) -> Solution:
        """Return the child written in the reply, evaluated, and tagged with its origins, its
        description and its fingerprint.

        A child that fails a check is kept with the code the reply gave, rejected; one that
        passes them all is kept with the code that was evaluated (D33).
        """
        parent = self.store.get(selection.parent_id)
        edit_format = self.problem.prompt.edit_format
        # The other solutions, by the names the prompt gave them, for the diffs' errors
        others = {
            f"Solution {number}": self.store.get(solution_id).code
            for number, solution_id in enumerate(selection.inspiration_ids, start=1)
        }
        parsed = parse_reply(reply, self.problem.language, parent.code, edit_format, others)
        code, result = self.check_and_evaluate(parsed)
        return Solution(
            id=new_id(),
            code=code,
            result=result,
            parent_id=selection.parent_id,
            iteration=iteration,
            strategy_id=self.active.record.id,
            change=selection.change,
            description=parsed.description,
            inspiration_ids=selection.inspiration_ids,
            fingerprint=fingerprint(code, self.problem.language),
        )

    def check_and_evaluate(self, parsed: ParsedReply) -> tuple[str, Result]:
        """Return the child's code and its result: the checked code, evaluated; or, if the
        reply gives no program or the program fails a check, the reply's code, rejected with
        the reason, never evaluated."""
        if parsed.error is not None:
            return parsed.code, Result.failure(Status.REJECTED, parsed.error)
        problem = self.problem
        try:
            code = check_child(
                parsed.code,
                self.initial_code,
                problem.language,
                problem.entry_functions,
                self.store.fingerprints,
            )
        except Rejected as rejection:
            return parsed.code, Result.failure(Status.REJECTED, str(rejection))
        return code, self.evaluator.evaluate(code)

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
        print(console.strategy_failed_line(self.active.record.number, str(error), said))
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
            print(console.strategy_failed_line(self.active.record.number, str(error), consequence))
        except WorkerError as error:
            raise RunError(str(error)) from error

    def print_iteration(self, iteration: int, child: Solution) -> None:
        """Print the iteration's line: the child, the best score, the strategy and its score."""
        line = console.iteration_line(
            iteration,
            self.iterations,
            child,
            self.store.best_score(),
            self.active.record.number,
            self.judge.strategy_score(),
        )
        print(line)

    def replace_strategy(self, iteration: int, reason: str) -> None:
        """Replace the active strategy, retired for reason, by a new one.

        If no new strategy passes its checks, a stagnated strategy gets another trial; one that
        struck out gives way to the random built-in (D34).
        """
        candidate = self.write_candidate(iteration, reason)
        if candidate is None and reason == STAGNATED:
            print(console.another_trial_line(self.active.record.number))
            self.judge.new_trial()
            return
        if candidate is None:
            print(console.stand_in_line(self.active.record.number))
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
                text = self.ask(STRATEGY_ROLE, prompt, iteration, record.number)
            except LLMError as error:
                self.reject(replace(record, call=self.calls_recorded), str(error))
                continue
            # The call that wrote the reply is the last one recorded
            record = replace(record, call=self.calls_recorded)
            try:
                reply = parse_strategy_reply(text)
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
        number, attempt = record.number, record.attempt
        if attempt < REPAIR_ATTEMPTS:
            consequence = f"asking for a repair (attempt {attempt + 1} of {REPAIR_ATTEMPTS})"
        else:
            consequence = f"no attempt left of {REPAIR_ATTEMPTS}"
        print(console.rejected_line(number, error, consequence))

    def retire_active(self, iteration: int, reason: str) -> None:
        """Record the active strategy as retired after iteration, with its reason."""
        self.save_active(iteration, "retired", reason)

    def deploy(self, candidate: ActiveStrategy, iteration: int) -> None:
        """Make a checked strategy the active one after iteration, its predecessor's worker
        stopped; its direction reaches the next prompts."""
        self.active.strategy.close()
        self.active = candidate
        self.begin_deployment(iteration)
        print(console.deployed_line(candidate.record.number, candidate.record.direction))

    def begin_deployment(self, iteration: int) -> None:
        """Start judging the active strategy, deployed once iteration is complete (0 before
        the first), and enter it in the archive with D30's vector of that moment (D26)."""
        self.judge.new_strategy(self.store.best_score())
        self.strikes = 0
        self.active.record = replace(
            self.active.record,
            first_iteration=iteration + 1,
            start_state=self.state_vector(iteration),
        )
        self.archive.put(self.active.record)
        self.folder.save_strategy(self.active.record)

    def save_active(
        self, iteration: int, status: str = "active", reason: str | None = None
    ) -> None:
        """Update the active strategy's archive entry, once iteration is complete, with what
        the judge knows of it, and append it to strategies.jsonl (D26, D41)."""
        judge = self.judge
        record = replace(
            self.active.record,
            status=status,
            reason=reason,
            score=judge.strategy_score(),
            strikes=self.strikes,
            last_iteration=iteration,
            children=tuple(judge.signals()),
            champion=judge.champion(),
            score_history=tuple(judge.history),
            end_state=self.state_vector(iteration),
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
    iterations: int,
    output: Path,
    seed: int,
    run_id: str,
    workers: WorkerLauncher,
) -> Store:
    """Run the whole evolution and return its store of solutions; the strategies' workers are
    started by workers, and stopped however the run ends.

    Raises RunError if a model fails its test request, if the initial program gets no score, or
    if a role is left without a model; FileExistsError if output already holds a run.
    """
    folder = RunFolder(output, problem.initial_program.suffix)
    models = (solution_models, strategy_models)
    the_run = Run(problem, *models, evaluator, folder, iterations, seed, run_id, workers)
    try:
        the_run.start()
        iteration = 1
        while iteration <= iterations:
            iteration = the_run.run_selection(iteration) + 1
        the_run.finish()
    finally:
        the_run.close()
    return the_run.store
