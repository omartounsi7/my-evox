"""Evolve a program with my-evox: the command line.

Usage:
    python scripts/run.py INITIAL_PROGRAM EVALUATION_FOLDER --config PROBLEM_FILE
        --iterations N [--overlay FILE ...] [--output FOLDER] [--seed S] [--workers W]
        [--target-score T] [--patience P] [--verbose]
        [--unsafe-local-evaluation] [--unsafe-local-strategies]

The evaluation folder holds the problem's evaluator, in skydiscover's container protocol (a
Dockerfile and an evaluate.sh). Every child is evaluated in a container built from it, and every
strategy runs in a container of its own (D10), so Docker must be installed and running. The run
folder defaults to runs/<problem name>_<date>_<time>; one that holds a run is continued, the
same command finishing it, a larger --iterations extending it (D42). Each --overlay is a YAML
file merged over the problem file, such as experiments/gpt5.yaml for the experiments' models;
a continued run needs the same overlays, its llm section aside. The run is
logged to the console and to log.txt in the run folder, which gets every detail; --verbose
shows the details on the console too.

Example, from the repository root:
    python scripts/run.py problems/circle_packing/initial_program.py
        problems/circle_packing/evaluator --config problems/circle_packing/problem.yaml
        --iterations 30 --output runs/circle_packing_1
"""

import argparse
import io
import math
import sys
import uuid
from datetime import datetime
from pathlib import Path

from my_evox.containers import (
    ContainerError,
    ContainerRunner,
    DockerWorkers,
    remove_run_containers,
)
from my_evox.evaluator import Evaluator, LocalRunner, Runner
from my_evox.llm import Ensemble, MissingKeyError
from my_evox.loop import RunError, RunOptions, StopNow, run, stop_on_sigterm
from my_evox.problem import Problem, ProblemError
from my_evox.store import Store
from my_evox.strategy_handle import LocalWorkers, WorkerLauncher

# Shown when the code the models write runs without a container: the flag's name goes first
UNSAFE_WARNING = (
    "WARNING: {flag}: the code the models write runs as plain processes, with your files, "
    "your network and your environment variables (API keys included). "
    "Use it for tests and trusted code only."
)


def positive_integer(text: str) -> int:
    """Read a whole number of at least 1, for argparse."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def finite_number(text: str) -> float:
    """Read a finite number, for argparse: a target of nan or inf could never be reached."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text}")
    return value


def parse_arguments(arguments: list[str]) -> argparse.Namespace:
    """Read the command line; a wrong value stops the script with a usage message."""
    parser = argparse.ArgumentParser(description="Evolve a program, and its search strategy.")
    parser.add_argument("initial_program", type=Path, help="the program evolution starts from")
    parser.add_argument("evaluation_folder", type=Path, help="the folder holding evaluator.py")
    parser.add_argument("--config", type=Path, required=True, help="the problem file (YAML)")
    parser.add_argument(
        "--iterations", type=positive_integer, required=True, help="how many iterations in all"
    )
    parser.add_argument(
        "--overlay",
        type=Path,
        action="append",
        default=[],
        help="a YAML file merged over the problem file, such as experiments/gpt5.yaml; "
        "may be given several times, each merged over the ones before",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="the run folder, continued if it holds a run (default: runs/<problem>_<date>_<time>)",
    )
    parser.add_argument(
        "--seed", type=int, help="fixes the random draws (default: drawn; a continued run's own)"
    )
    parser.add_argument(
        "--target-score",
        type=finite_number,
        help="stop once the best score reaches it (default: none)",
    )
    parser.add_argument(
        "--patience",
        type=positive_integer,
        help="stop after this many iterations without a better best score (default: none)",
    )
    parser.add_argument(
        "--workers",
        type=positive_integer,
        default=1,
        help="the most iterations at once, each on a thread of its own (default: 1)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="show every detail on the console, as log.txt does"
    )
    parser.add_argument(
        "--unsafe-local-evaluation",
        action="store_true",
        help="run the evaluator's evaluator.py as a plain process, without Docker (tests only)",
    )
    parser.add_argument(
        "--unsafe-local-strategies",
        action="store_true",
        help="run the strategies' workers as plain processes, without Docker (tests only)",
    )
    return parser.parse_args(arguments)


def default_output(problem_name: str) -> Path:
    """Return the default run folder: runs/, the problem's name, the date and the time."""
    return Path("runs") / f"{problem_name}_{datetime.now():%Y-%m-%d_%H-%M-%S}"


def make_runner(problem: Problem, unsafe_local: bool, run_id: str) -> Runner:
    """Return what runs the problem's evaluator: its container, labelled with the run's id,
    unless the unsafe local one is asked for. Raises ContainerError if Docker fails."""
    if unsafe_local:
        print(UNSAFE_WARNING.format(flag="--unsafe-local-evaluation"), file=sys.stderr)
        return LocalRunner(problem)
    print("Starting the evaluator's container...")
    return ContainerRunner.start(problem, run_id)


def make_workers(unsafe_local: bool, run_id: str) -> WorkerLauncher:
    """Return what starts the strategies' workers: containers labelled with the run's id, unless
    the unsafe local subprocesses are asked for. Raises ContainerError if Docker fails."""
    if unsafe_local:
        print(UNSAFE_WARNING.format(flag="--unsafe-local-strategies"), file=sys.stderr)
        return LocalWorkers()
    return DockerWorkers.start(run_id)


def run_problem(
    problem: Problem, parsed: argparse.Namespace, options: RunOptions, run_id: str
) -> Store:
    """Run the problem with its runner and its strategies' workers, labelled with run_id,
    whose containers are removed however the run ends, a second Ctrl+C or SIGTERM included."""
    try:
        return run_with_containers(problem, parsed, options, run_id)
    finally:
        # Whatever happened, no container of the run outlives it (ME-D54).
        if not (parsed.unsafe_local_evaluation and parsed.unsafe_local_strategies):
            remove_run_containers(run_id)


def run_with_containers(
    problem: Problem, parsed: argparse.Namespace, options: RunOptions, run_id: str
) -> Store:
    """Run the problem with its runner and its strategies' workers, labelled with run_id."""
    # The models of the two roles (D5), each an ensemble of one model or more
    llm = problem.llm
    solution_models = Ensemble.from_settings(llm.solution, llm.max_failures_in_a_row)
    strategy_models = Ensemble.from_settings(llm.strategy, llm.max_failures_in_a_row)
    with make_runner(problem, parsed.unsafe_local_evaluation, run_id) as runner:
        evaluator = Evaluator(runner)
        models = (solution_models, strategy_models)
        workers = make_workers(parsed.unsafe_local_strategies, run_id)
        try:
            return run(problem, *models, evaluator, workers, options)
        finally:
            workers.close()


def main(arguments: list[str]) -> int:
    """Run my-evox from the command line; return the exit code."""
    # Text beyond plain English must reach a Windows console too, even when redirected.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    parsed = parse_arguments(arguments)
    stop_on_sigterm()
    output = parsed.output
    try:
        overlays = tuple(parsed.overlay)
        problem = Problem.load(
            parsed.config, parsed.initial_program, parsed.evaluation_folder, overlays
        )
        output = parsed.output or default_output(problem.name)
        # Labels the containers of this session
        run_id = uuid.uuid4().hex
        options = RunOptions(
            iterations=parsed.iterations,
            output=output,
            seed=parsed.seed,
            run_id=run_id,
            verbose=parsed.verbose,
            workers=parsed.workers,
            target_score=parsed.target_score,
            patience=parsed.patience,
            command=("scripts/run.py", *arguments),
            problem_file=parsed.config,
            overlays=overlays,
        )
        run_problem(problem, parsed, options, run_id)
    except (ProblemError, RunError, MissingKeyError, ContainerError, OSError) as error:
        # A mistake in the user's files, a missing API key, Docker failing, or a run folder that
        # cannot be written: one clear message, no traceback.
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except StopNow as stop:
        # Everything finished is already saved; the containers are removed.
        print(f"\nStopped at once ({stop}). Everything finished is in {output}")
        print(f"To continue the run, run the same command with --output {output}")
        return 130
    except KeyboardInterrupt:
        # Ctrl+C before the iterations started
        print("\nStopped by Ctrl+C before the run started.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
