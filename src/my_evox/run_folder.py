"""The run folder: where a run's records are written, each as soon as it exists (D41).

    programs.jsonl          one line of JSON per solution, appended as the solution is stored
    strategies.jsonl        one line of JSON per strategy, appended again whenever its status
                            or score changes: its last line is its current state
    strategies/             a readable copy of each strategy's code, strategy_NNNN.py by its
                            number (strategy_NNNN_attemptN.py for a repair)
    llm_calls.jsonl         one line of JSON per call to a model, failed ones included: its
                            role, user message, reply, tokens, time and cost
    history.csv             one row per completed iteration: its child, the best score, the
                            model, the strategy and the change size
    run.json                the run's id and seed, and one record per session: when it ran,
                            how it was started, its models and system messages, how it ended
    problem.yaml            a copy of the problem file, from the first session
    overlay_N.yaml          a copy of each overlay merged over it, in order, if any
    operator_texts.json     the texts of the refine and diverge changes the run uses (D14)
    static_direction.txt    the run's one direction, in D4's static ablation only
    best_program.<ext>      the best solution so far under a comment header, with the
                            solutions' file extension, rewritten whenever the best changes
    best/iteration_NNNN.<ext>   the best solution after every snapshot_every iterations
    log.txt                 everything logged (logs.py)
    run.lock                locked while a process runs the folder

Every line reaches the disk before its write returns, and a file written whole is written
through a temporary file and a rename (my-evolve's storage), so that nothing finished is lost
and no file is left half written if the run stops abruptly.

Reading the folder back, to continue a run (D42), a last line cut off by a crash is dropped, and
the file rewritten without it; an unreadable line elsewhere is an error.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from my_evox.records import LLMCall, Solution, StrategyRecord

# The file listing every solution of the run
PROGRAMS_FILE = "programs.jsonl"
# The file listing every strategy of the run, rejected ones included
STRATEGIES_FILE = "strategies.jsonl"
# The folder of the strategies' readable copies
STRATEGIES_FOLDER = "strategies"
# The file listing every call to a model
LLM_CALLS_FILE = "llm_calls.jsonl"
# The file of the completed iterations
HISTORY_FILE = "history.csv"
# The file describing the run and its sessions
RUN_FILE = "run.json"
# The copy of the problem file
PROBLEM_COPY = "problem.yaml"
# The file holding the run's operator texts, written once
OPERATOR_TEXTS_FILE = "operator_texts.json"
# The file of the static direction, in D4's ablation that has one
STATIC_DIRECTION_FILE = "static_direction.txt"
# The folder of the best solution's snapshots
SNAPSHOT_FOLDER = "best"
# Locked by the process running the folder, so that a second one cannot run it too
LOCK_FILE = "run.lock"


class RunFolderError(Exception):
    """Raised when the run folder cannot be run or read back; the message names the file."""


@dataclass(frozen=True)
class HistoryRow:
    """One completed iteration: one row of history.csv."""

    # The iteration's number
    iteration: int
    # How many iterations were completed with it, this one included
    completed: int
    # The child's id; empty when there is no child (a failed call)
    solution_id: str
    # The child's status; "skipped" when the call failed
    status: str
    # The child's score; None when it has none
    score: float | None
    # The run's best score so far, and the id of the solution that has it
    best_score: float | None
    best_id: str
    # The model that was asked
    model: str
    # The number of the strategy that chose the parent, and the change size it chose
    strategy: int
    change: str

    @classmethod
    def from_csv(cls, row: dict[str, str]) -> "HistoryRow":
        """Rebuild a row from history.csv. Raises ValueError if it is incomplete."""
        columns = [field for field in cls.__dataclass_fields__]
        if any(value is None for value in row.values()) or list(row) != columns:
            raise ValueError("an incomplete row")
        return cls(
            iteration=int(row["iteration"]),
            completed=int(row["completed"]),
            solution_id=row["solution_id"],
            status=row["status"],
            score=float(row["score"]) if row["score"] else None,
            best_score=float(row["best_score"]) if row["best_score"] else None,
            best_id=row["best_id"],
            model=row["model"],
            strategy=int(row["strategy"]),
            change=row["change"],
        )


class RunFolder:
    """The folder of one run, and the files written in it."""

    def __init__(self, path: Path, extension: str, comment: str) -> None:
        """Create the folder if needed; one that holds a run is continued (D42).

        extension is the solutions' file extension, such as ".py"; comment what starts a
        comment in their language, such as "#", for the best solutions' headers.
        """
        path.mkdir(parents=True, exist_ok=True)
        # Where everything is written
        self.path: Path = path
        # The extension of the best solutions' files, so that they open as code of their
        # language, and what starts a comment in it
        self.extension: str = extension
        self.comment: str = comment
        # run.lock, open while this process holds its lock
        self.lock_file: IO[str] | None = None

    def lock(self) -> None:
        """Hold the folder's lock until unlock, so that no other process runs it meanwhile.

        The operating system releases the lock when the process ends, however it ends, so a
        crash never leaves the folder locked. Raises RunFolderError if another process holds
        it.
        """
        lock_file = (self.path / LOCK_FILE).open("a", encoding="utf-8")
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_file.close()
            raise RunFolderError(f"{self.path} is in use: another process is running it") from None
        self.lock_file = lock_file

    def unlock(self) -> None:
        """Release the folder's lock, if this process holds it."""
        if self.lock_file is not None:
            self.lock_file.close()
            self.lock_file = None

    def holds_a_run(self) -> bool:
        """True once a solution has been saved here."""
        return (self.path / PROGRAMS_FILE).exists()

    def save_solution(self, solution: Solution) -> None:
        """Append the solution to programs.jsonl."""
        append_json_line(self.path / PROGRAMS_FILE, solution.to_dict())

    def save_strategy(self, record: StrategyRecord) -> None:
        """Append the strategy's current state to strategies.jsonl, and write its readable copy
        if it has none yet."""
        append_json_line(self.path / STRATEGIES_FILE, record.to_dict())
        self.save_strategy_copy(record)

    def save_strategy_copy(self, record: StrategyRecord) -> None:
        """Write the strategy's code to strategies/, once: its code never changes.

        The built-ins share number 0: the random one standing in for a strategy that struck
        out finds the initial strategy's copy there, and leaves it.
        """
        if record.code is None:
            return
        suffix = "" if record.attempt == 1 else f"_attempt{record.attempt}"
        copy = self.path / STRATEGIES_FOLDER / f"strategy_{record.number:04d}{suffix}.py"
        if copy.exists():
            return
        copy.parent.mkdir(exist_ok=True)
        write_whole(copy, record.code)

    def save_llm_call(self, call: LLMCall) -> None:
        """Append the call to llm_calls.jsonl."""
        append_json_line(self.path / LLM_CALLS_FILE, call.to_dict())

    def save_history(self, row: HistoryRow) -> None:
        """Append a completed iteration's row to history.csv, its header first if the file is
        new."""
        path = self.path / HISTORY_FILE
        values = asdict(row)
        rows = [] if path.exists() else [list(values)]
        rows.append(["" if value is None else str(value) for value in values.values()])
        with path.open("a", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(rows)
            synced(file)

    def save_run_info(self, info: dict[str, Any]) -> None:
        """Write run.json whole, replacing what it held."""
        write_whole(self.path / RUN_FILE, json.dumps(info, indent=2) + "\n")

    def save_problem(self, problem_file: Path, overlays: Sequence[Path] = ()) -> None:
        """Copy the problem file into the run folder, and each overlay merged over it."""
        shutil.copyfile(problem_file, self.path / PROBLEM_COPY)
        for number, overlay in enumerate(overlays, start=1):
            shutil.copyfile(overlay, self.path / f"overlay_{number}.yaml")

    def save_operator_texts(self, texts: dict[str, str]) -> None:
        """Write operator_texts.json: the text of each change size that has one, by name."""
        write_whole(self.path / OPERATOR_TEXTS_FILE, json.dumps(texts, indent=2) + "\n")

    def save_static_direction(self, direction: str) -> None:
        """Write static_direction.txt: the run's one direction (D4)."""
        write_whole(self.path / STATIC_DIRECTION_FILE, direction + "\n")

    def load_static_direction(self) -> str:
        """Read static_direction.txt back."""
        return (self.path / STATIC_DIRECTION_FILE).read_text(encoding="utf-8").strip()

    def save_best(self, solution: Solution) -> None:
        """Rewrite best_program: a comment header, then the best solution's code."""
        text = self.header(solution, "Best solution of the run") + solution.code
        write_whole(self.path / f"best_program{self.extension}", text)

    def save_snapshot(self, solution: Solution, completed: int) -> None:
        """Write best/iteration_NNNN: the best solution once that many iterations were done."""
        title = f"Best solution after {completed} iterations"
        snapshot = self.path / SNAPSHOT_FOLDER / f"iteration_{completed:04d}{self.extension}"
        snapshot.parent.mkdir(exist_ok=True)
        write_whole(snapshot, self.header(solution, title) + solution.code)

    def header(self, solution: Solution, title: str) -> str:
        """Return a best solution's header, comments only: its score, iteration, id and
        description."""
        lines = [
            title,
            f"Score: {solution.score}",
            f"Iteration: {solution.iteration}",
            f"Id: {solution.id}",
        ]
        if solution.description:
            lines.append("Description:")
            lines.extend(f"  {line}".rstrip() for line in solution.description.splitlines())
        return "".join(f"{self.comment} {line}".rstrip() + "\n" for line in lines) + "\n"

    def read_run_info(self) -> dict[str, Any] | None:
        """Return what run.json holds, or None if there is none yet."""
        path = self.path / RUN_FILE
        if not path.exists():
            return None
        info: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return info

    def load_solutions(self) -> list[Solution]:
        """Read programs.jsonl back, in order, a last line cut off by a crash dropped from the
        file too."""
        return read_solutions(self.path)

    def load_history(self) -> list[HistoryRow]:
        """Read history.csv back, in order, a last row cut off by a crash dropped from the file
        too."""
        return read_history(self.path)

    def drop_unfinished(self, finished: set[int]) -> int:
        """Drop the children of iterations without a row in history.csv: a crash between
        storing a child and writing its row leaves one, whose iteration is done again
        (my-evolve's P3). Returns how many were dropped. llm_calls.jsonl keeps every call:
        each was made, and paid for."""
        path = self.path / PROGRAMS_FILE
        records = read_json_lines(path)
        kept = [record for record in records if record["iteration"] in finished | {0}]
        if len(kept) != len(records):
            write_whole(path, "".join(json.dumps(record) + "\n" for record in kept))
        return len(records) - len(kept)

    def load_operator_texts(self) -> dict[str, str]:
        """Read operator_texts.json back."""
        texts: dict[str, str] = json.loads(
            (self.path / OPERATOR_TEXTS_FILE).read_text(encoding="utf-8")
        )
        return texts


def read_solutions(folder: Path, repair: bool = True) -> list[Solution]:
    """Return the solutions of the run folder at folder, in order: programs.jsonl read back
    (with repair, a last line cut off by a crash is dropped from the file too). Raises
    RunFolderError for a line that is not a saved solution."""
    solutions = []
    lines = read_json_lines(folder / PROGRAMS_FILE, repair)
    for number, record in enumerate(lines, start=1):
        try:
            solutions.append(Solution.from_dict(record))
        except (ValueError, TypeError, KeyError) as error:
            raise RunFolderError(f"{PROGRAMS_FILE}: line {number}: {error}") from None
    return solutions


def read_history(folder: Path, repair: bool = True) -> list[HistoryRow]:
    """Return the completed iterations of the run folder at folder, in order: history.csv
    read back (with repair, a last row cut off by a crash is dropped from the file too).
    Raises RunFolderError for an unreadable row elsewhere."""
    path = folder / HISTORY_FILE
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    rows = []
    # Line 1 is the header.
    for number, row in enumerate(csv.DictReader(lines), start=2):
        try:
            rows.append(HistoryRow.from_csv(row))
        except (ValueError, TypeError) as error:
            if number == len(lines):
                if repair:
                    drop_last_line(path)
                break
            raise RunFolderError(f"{HISTORY_FILE}: line {number}: {error}") from None
    return rows


def load_strategies(path: Path, repair: bool = True) -> list[StrategyRecord]:
    """Return the strategies saved in the run folder at path, each in the state of its last
    line, in the order of their first lines. Raises ValueError if a line lacks a key."""
    records: dict[str, StrategyRecord] = {}
    for data in read_json_lines(path / STRATEGIES_FILE, repair):
        record = StrategyRecord.from_dict(data)
        records[record.id] = record
    return list(records.values())


def read_json_lines(path: Path, repair: bool = True) -> list[dict[str, Any]]:
    """Return the records of a JSON-lines file, in order; none if it does not exist.

    A last line cut off by a crash is dropped, and, with repair, the file rewritten without
    it (without, the folder is only read: the report reads a run that may be in progress).
    Raises RunFolderError for an unreadable line elsewhere.
    """
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    records = []
    for number, line in enumerate(lines, start=1):
        try:
            records.append(json.loads(line))
        except ValueError as error:
            if number == len(lines):
                if repair:
                    drop_last_line(path)
                break
            raise RunFolderError(f"{path.name}: line {number} cannot be read: {error}") from None
    return records


def drop_last_line(path: Path) -> None:
    """Rewrite a file without its last line: one cut off by a crash."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    write_whole(path, "".join(lines[:-1]))


def append_json_line(path: Path, record: dict[str, Any]) -> None:
    """Append one record to a JSONL file, as one line of JSON that reaches the disk before
    this returns."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
        synced(file)


def write_whole(path: Path, text: str) -> None:
    """Write a file through a temporary file and a rename, so that a crash never leaves half
    of it."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        file.write(text)
        synced(file)
    os.replace(temporary, path)


def synced(file: Any) -> None:
    """Make what was written to an open file reach the disk."""
    file.flush()
    os.fsync(file.fileno())


def now() -> str:
    """Return the current time, in UTC, as ISO 8601 text, for run.json."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def git_commit() -> str | None:
    """Return the commit of the my-evox code that runs, or None if it is not known."""
    try:
        found = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (found.stdout.strip() or None) if found.returncode == 0 else None
