"""Score a program on an ALE-Bench-Lite problem's private cases, for the paper's average private
performance (D4), as skydiscover's private_eval.py does.

Usage:
    python scripts/private_eval.py PROGRAM --problem-id ahc025

PROGRAM is a C++ program, such as a run folder's best_program.cpp. skydiscover's script, kept
unchanged in problems/ale/private_eval.py, runs in a container of the problem's evaluator image,
with the Docker socket, as the evaluations do (D3): it judges the program 3 times on the full
set of private cases, and prints each result and their averages (rank, performance, score).
It takes long: thousands of cases, each up to the problem's time limit, judged 13 at a time.
"""

import argparse
import io
import subprocess
import sys
import uuid
from pathlib import Path

from my_evox.containers import (
    DOCKER_COMMAND_SECONDS,
    ContainerError,
    check_docker_running,
    docker,
    ensure_image,
    remove_run_containers,
    start_container,
)

# The ALE-Bench-Lite problems' folder, and skydiscover's private evaluation in it
ALE = Path(__file__).parent.parent / "problems" / "ale"
PRIVATE_EVAL = ALE / "private_eval.py"
# Where the program and the script go in the container
PROGRAM_PATH = "/tmp/program.cpp"
SCRIPT_PATH = "/tmp/private_eval.py"


def copy_in(container_id: str, text: str, path: str) -> None:
    """Write text to a file in the container. Raises ContainerError if it fails."""
    command = ["exec", "--interactive", container_id, "sh", "-c", 'cat > "$1"', "sh", path]
    if docker(command, DOCKER_COMMAND_SECONDS, input_text=text).returncode != 0:
        raise ContainerError(f"copying {path} into the container failed")


def evaluate_privately(program: Path, problem_id: str) -> int:
    """Run skydiscover's private evaluation of the program in a container of the problem's
    evaluator, showing what it prints as it goes; return its exit code. Raises ContainerError
    if Docker fails."""
    check_docker_running()
    image = ensure_image(ALE / problem_id / "evaluator")
    run_id = f"private-eval-{uuid.uuid4().hex}"
    try:
        container_id = start_container(image, run_id, starts_containers=True)
        copy_in(container_id, program.read_text(encoding="utf-8"), PROGRAM_PATH)
        copy_in(container_id, PRIVATE_EVAL.read_text(encoding="utf-8"), SCRIPT_PATH)
        command = ["docker", "exec", container_id, "python", "-u", SCRIPT_PATH]
        command += ["--program-path", PROGRAM_PATH, "--problem-id", problem_id]
        return subprocess.run(command, check=False).returncode
    finally:
        remove_run_containers(run_id)


def main(arguments: list[str]) -> int:
    """Run the private evaluation from the command line; return the exit code."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Score a program on an ALE problem's private cases."
    )
    parser.add_argument("program", type=Path, help="the C++ program, such as best_program.cpp")
    parser.add_argument("--problem-id", required=True, help="the problem, such as ahc025")
    parsed = parser.parse_args(arguments)
    if not parsed.program.is_file():
        parser.error(f"no such file: {parsed.program}")
    if not (ALE / parsed.problem_id / "evaluator").is_dir():
        parser.error(f"no ALE-Bench-Lite problem {parsed.problem_id!r} in {ALE}")
    try:
        return evaluate_privately(parsed.program, parsed.problem_id)
    except ContainerError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
