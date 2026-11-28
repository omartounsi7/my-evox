"""The run folder: where a run's records are written, each as soon as it exists (D41).

For now it holds:
    programs.jsonl          one line of JSON per solution, appended as the solution is stored
    strategies.jsonl        one line of JSON per strategy, appended again whenever its status
                            or score changes: its last line is its current state
    strategies/             a readable copy of each strategy's code, strategy_NNNN.py by its
                            number (strategy_NNNN_attemptN.py for a repair)
    llm_calls.jsonl         one line of JSON per call to a model, failed ones included: its
                            role, user message, reply, tokens, time and cost
    run.json                the run's id, its seed, and the system messages of both prompts
    operator_texts.json     the texts of the refine and diverge changes the run uses (D14)
    best_program.<ext>      the best solution so far, with the solutions' file extension,
                            rewritten whenever the best changes

A folder that already holds a run is refused: continuing a run arrives in step 5.6.
"""

import json
from pathlib import Path
from typing import Any

from my_evox.records import LLMCall, Solution, StrategyRecord

# The file listing every solution of the run
PROGRAMS_FILE = "programs.jsonl"
# The file listing every strategy of the run, rejected ones included
STRATEGIES_FILE = "strategies.jsonl"
# The folder of the strategies' readable copies
STRATEGIES_FOLDER = "strategies"
# The file listing every call to a model
LLM_CALLS_FILE = "llm_calls.jsonl"
# The file describing the run
RUN_FILE = "run.json"
# The file holding the run's operator texts, written once
OPERATOR_TEXTS_FILE = "operator_texts.json"


class RunFolder:
    """The folder of one run, and the files written in it."""

    def __init__(self, path: Path, extension: str) -> None:
        """Create the folder if needed. Raises FileExistsError if it already holds a run.

        extension is the solutions' file extension, such as ".py".
        """
        if (path / PROGRAMS_FILE).exists():
            raise FileExistsError(f"{path} already holds a run; choose another --output folder")
        path.mkdir(parents=True, exist_ok=True)
        # Where everything is written
        self.path: Path = path
        # The extension of best_program, so that it opens as code of its language
        self.extension: str = extension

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
        copy.write_text(record.code, encoding="utf-8")

    def save_llm_call(self, call: LLMCall) -> None:
        """Append the call to llm_calls.jsonl."""
        append_json_line(self.path / LLM_CALLS_FILE, call.to_dict())

    def save_run_info(self, info: dict[str, Any]) -> None:
        """Write run.json, replacing what it held."""
        text = json.dumps(info, indent=2)
        (self.path / RUN_FILE).write_text(text + "\n", encoding="utf-8")

    def save_operator_texts(self, texts: dict[str, str]) -> None:
        """Write operator_texts.json: the text of each change size that has one, by name."""
        text = json.dumps(texts, indent=2)
        (self.path / OPERATOR_TEXTS_FILE).write_text(text + "\n", encoding="utf-8")

    def save_best(self, solution: Solution) -> None:
        """Write the solution's code to best_program, replacing the previous best."""
        best_file = self.path / f"best_program{self.extension}"
        best_file.write_text(solution.code, encoding="utf-8")


def load_strategies(path: Path) -> list[StrategyRecord]:
    """Return the strategies saved in the run folder at path, each in the state of its last
    line, in the order of their first lines. Raises ValueError if a line lacks a key."""
    records: dict[str, StrategyRecord] = {}
    text = (path / STRATEGIES_FILE).read_text(encoding="utf-8")
    for line in text.splitlines():
        record = StrategyRecord.from_dict(json.loads(line))
        records[record.id] = record
    return list(records.values())


def append_json_line(path: Path, record: dict[str, Any]) -> None:
    """Append one record to a JSONL file, as one line of JSON."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
