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
strategy that fails while it runs is stood in for by the random strategy for that call (D36;
strikes arrive in step 3.4).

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

from my_evox import console, solution_prompt, strategy_prompt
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
from my_evox.problem import Problem
from my_evox.prompt import Prompt
from my_evox.records import LLMCall, Result, Solution, Status, StrategyRecord, Usage, new_id
from my_evox.replies import ParsedReply, parse_reply
from my_evox.run_folder import RunFolder
from my_evox.store import Store
from my_evox.strategies import SearchStrategy, Selection, random_strategy_code, strategy_rng
from my_evox.strategy_loader import (
    LoadedStrategy,
    StrategyError,
    load_strategy,
    replay_and_check,
)
from my_evox.strategy_writer import StrategyReply, parse_strategy_reply

# The two roles a model can have (D5)
SOLUTION_ROLE = "solution"
STRATEGY_ROLE = "strategy"
# The statuses after which a selection is tried again (D35): the program's faults. An error is
# the infrastructure's fault, and is not retried.
RETRIED_STATUSES = (Status.REJECTED, Status.FAILED, Status.TIMEOUT, Status.INVALID)


class RunError(Exception):
    """Raised when a run cannot start or go on; the message says why."""


@dataclass
class ActiveStrategy:
    """The strategy choosing the iterations, and its record."""

    strategy: SearchStrategy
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
        # The random strategy: the initial strategy (D17), and the stand-in for a strategy that
        # fails while it runs (D36); and the active strategy, which it is at first
        self.random_strategy: LoadedStrategy = load_random_strategy(seed)
        self.active: ActiveStrategy = initial_strategy(self.random_strategy)
        # How many strategies the strategy model has written, rejected ones included
        self.strategies_written: int = 0
        # Judges the active strategy from its children
        self.judge: Judge = Judge(problem.strategies.window, problem.strategies.threshold)
        # The texts of the change sizes (D14): skydiscover's generic ones until start() settles
        # the run's
        self.operator_texts: OperatorTexts = GENERIC_TEXTS

    def start(self) -> None:
        """Send every model its test request, evaluate and keep the initial program, settle the
        run's operator texts, and check the random strategy. Raises RunError if one fails."""
        self.check_models()
        initial = self.evaluated_initial_program()
        self.operator_texts = self.written_operator_texts()
        self.folder.save_run_info(self.run_info())
        self.keep(initial)
        # The random strategy is checked like any other, though it is the framework's own code.
        try:
            replay_and_check(self.random_strategy, self.store)
        except StrategyError as error:
            raise RunError(f"the random strategy fails its checks: {error}") from error
        self.folder.save_strategy(self.active.record)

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
        return strategy_prompt.system_message(self.problem.strategies.window, self.operator_texts)

    def run_selection(self, first_iteration: int) -> int:
        """Run one selection, its first attempt at first_iteration; return the last iteration
        its attempts used.

        After a child that is rejected, failed, timed out or invalid, the solution model is
        asked again with the same selection, the failed attempts shown, up to
        attempts_per_selection attempts in all, each an iteration (D35). A working child, an
        error (not the program's fault), a failed call or the run's last iteration ends it.
        """
        selection = self.select()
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
        # own selection. After the last iteration, a new strategy would never run: none is
        # written.
        if self.judge.stagnated() and last_iteration < self.iterations:
            self.replace_strategy(last_iteration)
        return last_iteration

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
        self.judge.record(child, best_before)
        self.print_iteration(iteration, child)
        return child

    def finish(self) -> None:
        """Write the active strategy's final score to strategies.jsonl, and print what each
        role's calls took."""
        final = replace(self.active.record, score=self.judge.strategy_score())
        self.folder.save_strategy(final)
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
        self.usage[call.role].add(call)

    def select(self) -> Selection:
        """Return the active strategy's selection; the random strategy's if the active one fails."""
        view = self.store.view()
        try:
            return self.active.strategy.select(view)
        except StrategyError as error:
            consequence = "the random strategy chooses this iteration"
            print(console.strategy_failed_line(self.active.record.number, str(error), consequence))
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
        """Pass the child to the active strategy; if the strategy fails, the run goes on."""
        try:
            self.active.strategy.observe(child)
        except StrategyError as error:
            consequence = "this child goes unobserved"
            print(console.strategy_failed_line(self.active.record.number, str(error), consequence))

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

    def replace_strategy(self, iteration: int) -> None:
        """Replace the stagnated strategy, or give it another trial if no new strategy passes."""
        number, score = self.active.record.number, self.judge.strategy_score()
        print(console.stagnated_line(number, score, self.problem.strategies.window))
        candidate = self.write_candidate(iteration)
        if candidate is None:
            self.judge.new_trial()
            return
        self.retire_active()
        self.deploy(candidate)

    def write_candidate(self, iteration: int) -> ActiveStrategy | None:
        """Ask the strategy model for a new strategy and check it (D32).

        Returns it ready to deploy, its state rebuilt by replay (D16), or None if it was
        rejected.
        """
        self.strategies_written += 1
        number = self.strategies_written
        prompt = self.strategy_prompt(iteration)
        try:
            text = self.ask(STRATEGY_ROLE, prompt, iteration, number)
            reply = parse_strategy_reply(text)
        except (LLMError, StrategyError) as error:
            self.reject(number, None, str(error))
            return None
        try:
            strategy = load_strategy(reply.code, strategy_rng(self.seed, number))
            replay_and_check(strategy, self.store)
        except StrategyError as error:
            self.reject(number, reply, str(error))
            return None
        record = StrategyRecord(
            new_id(), number, "active", reply.code, reply.direction, reply.analysis
        )
        return ActiveStrategy(strategy, record)

    def strategy_prompt(self, iteration: int) -> Prompt:
        """Return the prompt asking the strategy model to replace the active strategy."""
        return strategy_prompt.build(
            self.strategy_system_message(),
            self.problem.description,
            self.store,
            iteration,
            self.iterations,
            self.active.record,
            self.judge.strategy_score(),
            self.problem.prompt.max_result_chars,
        )

    def reject(self, number: int, reply: StrategyReply | None, error: str) -> None:
        """Record a strategy that failed its checks, with whatever its reply held."""
        record = StrategyRecord(
            id=new_id(),
            number=number,
            status="rejected",
            code=reply.code if reply else None,
            direction=reply.direction if reply else None,
            analysis=reply.analysis if reply else None,
            error=error,
        )
        self.folder.save_strategy(record)
        print(console.rejected_line(number, error, self.active.record.number))

    def retire_active(self) -> None:
        """Record the active strategy as retired, with its final score."""
        retired = replace(self.active.record, status="retired", score=self.judge.strategy_score())
        self.folder.save_strategy(retired)

    def deploy(self, candidate: ActiveStrategy) -> None:
        """Make a checked strategy the active one; its direction reaches the next prompts."""
        self.active = candidate
        self.judge.new_strategy()
        self.folder.save_strategy(candidate.record)
        print(console.deployed_line(candidate.record.number, candidate.record.direction))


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
    """Return the random strategy, loaded from its code like any strategy, as number 0."""
    return load_strategy(random_strategy_code(), strategy_rng(seed, 0))


def initial_strategy(random_strategy: LoadedStrategy) -> ActiveStrategy:
    """Return the random strategy as the run's first active strategy, number 0 (D17).

    Its record holds its code, which the strategy model sees when it replaces it: the same code
    the run loaded, written as the strategy model must write its own.
    """
    code = random_strategy_code()
    record = StrategyRecord(new_id(), 0, "active", code, direction=None, analysis=None)
    return ActiveStrategy(random_strategy, record)


def run(
    problem: Problem,
    solution_models: Ensemble,
    strategy_models: Ensemble,
    evaluator: Evaluator,
    iterations: int,
    output: Path,
    seed: int,
    run_id: str,
) -> Store:
    """Run the whole evolution and return its store of solutions.

    Raises RunError if a model fails its test request, if the initial program gets no score, or
    if a role is left without a model; FileExistsError if output already holds a run.
    """
    folder = RunFolder(output, problem.initial_program.suffix)
    models = (solution_models, strategy_models)
    the_run = Run(problem, *models, evaluator, folder, iterations, seed, run_id)
    the_run.start()
    iteration = 1
    while iteration <= iterations:
        iteration = the_run.run_selection(iteration) + 1
    the_run.finish()
    return the_run.store
