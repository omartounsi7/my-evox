"""Docker containers, for all the LLM-written code of a run (D3, D10).

Solutions: the problem's image is built from its evaluator folder (skydiscover's container
protocol: a Dockerfile, and an evaluate.sh that receives a program's path and prints JSON) the
first time it is needed, and tagged with a hash of the folder, so that a changed folder gets a
new image. A run starts one long-lived container from it. Each child is copied into the
container's /tmp and evaluated there by evaluate.sh, as skydiscover does, within the problem's
time limit.

C++ solutions are compiled before they are evaluated (D33), in a container of the run started
from the image of ALE-Bench's C++20 judge, with its compiler and flags.

Strategies: each strategy's worker runs in a container of its own, from an image holding Python
and its standard library only (strategy_image/), with the my_evox package mounted read-only. The
container lives as long as the worker, which talks to the run through its standard input and
output, and is removed when the worker ends.

Every container has no network, a read-only file system except /tmp, limits on memory and
processes, and no privileges, so that whatever the models' code does stays inside it. One
exception: an evaluator that judges programs in containers of its own, as ALE-Bench's does
(evaluation.starts_containers, D3), runs as root with the Docker socket and the network, and
shares a folder with those containers at the same path, since Docker resolves the folders they
mount on its own machine; the programs themselves run only in those containers. Every
container is labelled with the run's id. The run removes all of them when it stops, and at
start-up removes any left by an earlier session of the same run, so that none outlives its run.
"""

import hashlib
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from my_evox.evaluator import Runner, RunOutput
from my_evox.languages import CPP, without_markers
from my_evox.problem import Problem
from my_evox.strategy_handle import WorkerLauncher

# The strategy image's folder and name, and its containers' limits: my-evolve's (D10)
STRATEGY_IMAGE_FOLDER = Path(__file__).parent / "strategy_image"
STRATEGY_REPOSITORY = "my-evox-strategy"
STRATEGY_MEMORY_LIMIT = "1g"
STRATEGY_MAX_PROCESSES = 64
STRATEGY_TMP_SIZE = "64m"
# The images' name; each problem's tag is a hash of its evaluator folder
IMAGE_REPOSITORY = "my-evox-evaluator"
# The label that marks a run's containers, so that all of them can be found and removed
RUN_LABEL = "my-evox.run"
# The container's limits: memory (without swap), processes and threads, and the size of /tmp
MEMORY_LIMIT = "2g"
MAX_PROCESSES = 256
TMP_SIZE = "512m"
# The folder an evaluator that starts containers shares with them, on Docker's machine and in
# its container alike: not under /tmp, which Docker Desktop's machine mounts without the right
# to run programs, as ALE-Bench's tools and the programs it compiles must be
SHARED_FOLDER = "/var/lib/my-evox-shared"
# The image C++ programs are compiled in before they are evaluated (D33): ALE-Bench's C++20
# judge, under the name ALE-Bench gives it (problems/ale/README.md says how to get it)
CPP_COMPILER_IMAGE = "ale-bench:cpp20-202301"
# The command that compiles a C++ program read from standard input: ALE-Bench's for C++20
# (AtCoder's of 2023, in its judge_command_profiles.py) at -O0, which finds the same errors as
# its -O2 in less time, linking included (a missing main), the program written nowhere
CPP_COMPILE_COMMAND = [
    "g++-12", "-std=gnu++20", "-O0", "-DONLINE_JUDGE", "-DATCODER", "-mtune=native",
    "-march=native", "-fconstexpr-depth=2147483647", "-fconstexpr-loop-limit=2147483647",
    "-fconstexpr-ops-limit=2147483647", "-I/opt/ac-library", "-I/opt/boost/gcc/include",
    "-L/opt/boost/gcc/lib", "-I/usr/include/eigen3", "-o", "/dev/null", "-x", "c++", "-",
    "-lgmpxx", "-lgmp",
]  # fmt: skip
# Seconds one compilation may take: a program of 45 KB takes about 3
COMPILE_SECONDS = 120
# The longest part of the compiler's errors kept as a rejection's reason: the first errors
# are the ones to fix
MAX_COMPILER_ERROR_CHARS = 2000
# Where skydiscover's Dockerfiles put the evaluator, and the mode its evaluate.sh receives
EVALUATE_SCRIPT = "/benchmark/evaluate.sh"
EVALUATION_MODE = "train"
# Seconds the timeout command waits, once the time limit is reached, before killing everything
KILL_AFTER_SECONDS = 5
# Exit codes of the timeout command when it stopped the evaluation: 124 when the evaluation ended
# on SIGTERM, 137 when it had to be killed
TIMEOUT_EXIT_CODES = (124, 137)
# The exit code of a process killed with SIGKILL, as the memory limit kills
KILLED_EXIT_CODE = 137
# Seconds docker exec may take beyond the time limit before the run stops waiting for it
DOCKER_GRACE_SECONDS = 60
# Seconds the other docker commands may take; building an image takes much longer
DOCKER_COMMAND_SECONDS = 120
BUILD_SECONDS = 3600
# The longest part of Docker's output kept in an error message
MAX_DOCKER_OUTPUT = 3000


class ContainerError(Exception):
    """Raised when Docker is missing, stopped, or cannot do what is asked; the message says how."""


class DockerWorkers(WorkerLauncher):
    """Runs each strategy's worker in a container of its own (D10), with my-evolve's limits:
    1 GB of memory without swap, one CPU, 64 processes."""

    def __init__(self, image: str, run_id: str) -> None:
        # The strategy image, and the run's id, which labels the containers
        self.image: str = image
        self.run_id: str = run_id

    @classmethod
    def start(cls, run_id: str) -> "DockerWorkers":
        """Build the strategy image if needed. Raises ContainerError if Docker is missing or
        stopped, or if the image does not build."""
        check_docker_running()
        return cls(ensure_image(STRATEGY_IMAGE_FOLDER, STRATEGY_REPOSITORY), run_id)

    def command(self, name: str) -> list[str]:
        """Return the docker run command of a worker in a new container called name."""
        package_folder = Path(__file__).resolve().parent
        isolation = [
            "--network", "none",
            "--read-only",
            "--tmpfs", f"/tmp:size={STRATEGY_TMP_SIZE}",
            "--memory", STRATEGY_MEMORY_LIMIT,
            "--memory-swap", STRATEGY_MEMORY_LIMIT,
            "--cpus", "1",
            "--pids-limit", str(STRATEGY_MAX_PROCESSES),
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
        ]  # fmt: skip
        mount = f"type=bind,source={package_folder},target=/app/my_evox,readonly"
        # The docker client passes no signal on to the container: Ctrl+C stops the run only.
        command = ["docker", "run", "--rm", "--interactive", "--sig-proxy=false", "--name", name]
        command += ["--label", f"{RUN_LABEL}={self.run_id}", *isolation, "--mount", mount]
        return [*command, self.image, "python", "-m", "my_evox.strategy_worker"]

    def stop(self, name: str) -> None:
        """Kill the worker's container: killing the docker client alone would leave it running."""
        docker(["kill", name], DOCKER_COMMAND_SECONDS)

    def close(self) -> None:
        """Remove every container of the run that is still there."""
        remove_run_containers(self.run_id)


class ContainerRunner(Runner):
    """Runs a problem's evaluator inside one long-lived container (D10)."""

    def __init__(
        self,
        container_id: str,
        run_id: str,
        extension: str,
        time_limit: float,
        compiler: "CppCompiler | None" = None,
    ) -> None:
        super().__init__(extension, time_limit)
        # The container the evaluations run in
        self.container_id: str = container_id
        # The run's id, which labels its containers
        self.run_id: str = run_id
        # What compiles C++ programs before they are evaluated; None for Python's
        self.compiler: CppCompiler | None = compiler

    @classmethod
    def start(cls, problem: Problem, run_id: str) -> "ContainerRunner":
        """Build the problem's image if needed, and start the run's container from it.

        Raises ContainerError if Docker is missing or stopped, or if the image does not build.
        """
        check_docker_running()
        image = ensure_image(problem.evaluator_folder)
        # Containers left by an earlier session of this run, if it was killed, go first.
        remove_run_containers(run_id)
        container_id = start_container(image, run_id, problem.evaluation.starts_containers)
        compiler = CppCompiler.start(run_id) if problem.language == CPP else None
        extension = problem.initial_program.suffix
        return cls(container_id, run_id, extension, problem.evaluation.timeout, compiler)

    def compile_error(self, code: str) -> str | None:
        """Return why a program does not compile, or None: C++ programs are compiled in the
        compiler's container, Python's parsed here."""
        if self.compiler is not None:
            return self.compiler.error(code)
        return super().compile_error(code)

    def run(self, code: str) -> RunOutput:
        """Copy the code into the container's /tmp, run evaluate.sh on it, and remove it."""
        path = f"/tmp/{uuid.uuid4().hex}{self.extension}"
        self.copy_in(code, path)
        try:
            return self.evaluate_file(path)
        finally:
            docker(["exec", self.container_id, "rm", "-f", path], DOCKER_COMMAND_SECONDS)

    def copy_in(self, code: str, path: str) -> None:
        """Write the code to a file in the container, through docker exec's standard input."""
        command = ["exec", "--interactive", self.container_id, "sh", "-c", 'cat > "$1"', "sh", path]
        copied = docker(command, DOCKER_COMMAND_SECONDS, input_text=code)
        if copied.returncode != 0:
            raise ContainerError(f"copying a program into the container failed: {tail(copied)}")

    def evaluate_file(self, path: str) -> RunOutput:
        """Run evaluate.sh on the program file, stopped by the timeout command at the time limit.

        The timeout command stops the evaluation's whole process group, so that a program that
        never ends leaves nothing running in the container.
        """
        limit = f"{self.time_limit:g}"
        command = ["exec", self.container_id, "timeout", f"--kill-after={KILL_AFTER_SECONDS}"]
        command += [limit, EVALUATE_SCRIPT, path, EVALUATION_MODE]
        started = time.monotonic()
        try:
            completed = docker(command, self.time_limit + DOCKER_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            message = "docker exec did not answer, even after the time limit and a grace period"
            return RunOutput("", message, None, time.monotonic() - started)
        seconds = time.monotonic() - started
        return run_output(completed, seconds, self.time_limit)

    def close(self) -> None:
        """Stop and remove every container of the run."""
        remove_run_containers(self.run_id)


class CppCompiler:
    """Compiles C++ programs before they are evaluated (D33), in a long-lived container of the
    run, isolated as the evaluator's, from the image of ALE-Bench's C++20 judge."""

    def __init__(self, container_id: str) -> None:
        # The container the compilations run in
        self.container_id: str = container_id

    @classmethod
    def start(cls, run_id: str) -> "CppCompiler":
        """Start the compiler's container, labelled with the run's id. Raises ContainerError
        if the judge's image is not on this machine, or if the container does not start."""
        inspected = docker(["image", "inspect", CPP_COMPILER_IMAGE], DOCKER_COMMAND_SECONDS)
        if inspected.returncode != 0:
            raise ContainerError(
                f"the image {CPP_COMPILER_IMAGE}, which compiles C++ programs, is not on this "
                "machine: problems/ale/README.md says how to get it"
            )
        return cls(start_container(CPP_COMPILER_IMAGE, run_id))

    def error(self, code: str) -> str | None:
        """Return the compiler's errors for a program, the evolve-block markers removed as the
        evaluator removes them; None if it compiles and links."""
        command = ["exec", "--interactive", self.container_id, *CPP_COMPILE_COMMAND]
        try:
            compiled = docker(command, COMPILE_SECONDS, input_text=without_markers(code))
        except subprocess.TimeoutExpired:
            return f"the compiler did not finish within {COMPILE_SECONDS} s"
        if compiled.returncode == 0:
            return None
        errors = compiled.stderr.strip() or f"the compiler exited with {compiled.returncode}"
        return errors[:MAX_COMPILER_ERROR_CHARS]


def run_output(
    completed: subprocess.CompletedProcess[str], seconds: float, limit: float
) -> RunOutput:
    """Return what an evaluation in the container printed, and how it ended.

    The timeout command exits with 124 or 137 when it stopped the evaluation; 137 before the
    time limit means something else killed it, most likely the memory limit.
    """
    code = completed.returncode
    timed_out = code in TIMEOUT_EXIT_CODES and seconds >= limit
    killed = code == KILLED_EXIT_CODE and not timed_out
    return RunOutput(completed.stdout, completed.stderr, code, seconds, timed_out, killed)


def docker(
    arguments: list[str], timeout: float, input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a docker command and return how it went. Raises ContainerError if Docker is missing.

    A command that takes longer than timeout seconds raises subprocess.TimeoutExpired.
    """
    if shutil.which("docker") is None:
        raise ContainerError("Docker is not installed; install Docker Desktop or Docker Engine")
    return subprocess.run(
        ["docker", *arguments],
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def check_docker_running() -> None:
    """Raise ContainerError if Docker is missing, or installed but not running."""
    info = docker(["info", "--format", "{{.ServerVersion}}"], DOCKER_COMMAND_SECONDS)
    if info.returncode != 0:
        raise ContainerError(f"Docker is not running; start it. Docker said: {tail(info)}")


def ensure_image(folder: Path, repository: str = IMAGE_REPOSITORY) -> str:
    """Build the image of a folder holding a Dockerfile unless it exists, and return its tag:
    the repository's name and the folder's hash.

    Raises ContainerError if the build fails.
    """
    tag = f"{repository}:{folder_hash(folder)}"
    if docker(["image", "inspect", tag], DOCKER_COMMAND_SECONDS).returncode == 0:
        return tag
    print(f"Building the image {tag} from {folder}; the first time takes minutes...")
    built = docker(["build", "--tag", tag, str(folder)], BUILD_SECONDS)
    if built.returncode != 0:
        raise ContainerError(f"building the image of {folder} failed:\n{tail(built)}")
    return tag


def folder_hash(folder: Path) -> str:
    """Return a short hash of every file in the folder, names included, in a fixed order."""
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def start_container(image: str, run_id: str, starts_containers: bool = False) -> str:
    """Start the run's container from the image, idle until evaluations are run in it; with
    starts_containers, one whose evaluator starts containers of its own.

    Returns the container's id. Raises ContainerError if it does not start.
    """
    isolation = [
        "--read-only",
        "--tmpfs", f"/tmp:rw,exec,size={TMP_SIZE}",
        "--memory", MEMORY_LIMIT,
        "--memory-swap", MEMORY_LIMIT,
        "--pids-limit", str(MAX_PROCESSES),
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        # Libraries that write caches into the home folder find one they may write to.
        "--env", "HOME=/tmp",
    ]  # fmt: skip
    isolation += container_starter() if starts_containers else ["--network", "none"]
    if not starts_containers:
        isolation += ["--user", "65534:65534"]
    command = ["run", "--detach", "--rm", "--label", f"{RUN_LABEL}={run_id}", *isolation]
    command += ["--entrypoint", "sleep", image, "infinity"]
    started = docker(command, DOCKER_COMMAND_SECONDS)
    if started.returncode != 0:
        raise ContainerError(f"the evaluator's container did not start: {tail(started)}")
    return started.stdout.strip()


def container_starter() -> list[str]:
    """Return the options of an evaluator's container that starts containers of its own (D3).

    It runs as root, the owner of the Docker socket, with the network, which ALE-Bench needs to
    fetch a problem's data the first time. The shared folder holds the temporary folders it
    mounts into its containers, and its cache (the problems' data and their built tools), kept
    from one run to the next.
    """
    return [
        "--user", "0:0",
        "--volume", "/var/run/docker.sock:/var/run/docker.sock",
        "--volume", f"{SHARED_FOLDER}:{SHARED_FOLDER}",
        "--env", f"TMPDIR={SHARED_FOLDER}",
        "--env", f"ALE_BENCH_CACHE={SHARED_FOLDER}/cache",
    ]  # fmt: skip


def run_containers(run_id: str) -> list[str]:
    """Return the ids of every container of the run, running or not."""
    label = f"label={RUN_LABEL}={run_id}"
    listed = docker(["ps", "--all", "--quiet", "--filter", label], DOCKER_COMMAND_SECONDS)
    return listed.stdout.split()


def remove_run_containers(run_id: str) -> None:
    """Remove every container of the run, running or not."""
    containers = run_containers(run_id)
    if containers:
        docker(["rm", "--force", *containers], DOCKER_COMMAND_SECONDS)


def tail(completed: subprocess.CompletedProcess[str]) -> str:
    """Return the end of what a docker command printed, where its error is."""
    output = (completed.stdout + completed.stderr).strip()
    return output[-MAX_DOCKER_OUTPUT:] or "(nothing)"
