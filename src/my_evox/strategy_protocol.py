"""The messages between the run and a strategy's worker: one JSON object per line (D10).

The run sends:
    {"type": "load", "code": "...", "seed": "7:3"}     build the strategy, its generator seeded
                                                       with the text seed (D44)
    {"type": "observe", "child": {...}}                 a solution, as programs.jsonl writes it
    {"type": "select", "run": {...},                    choose the next iteration's parent,
     "strategy": {...}}                                 with the run's and the strategy's
                                                       facts (view.py, D15)

The worker answers every message, one answer each:
    {"type": "loaded"}
    {"type": "load_failed", "error": "..."}
    {"type": "observed"}
    {"type": "selection", "parent_id": "...", "change": "...", "inspiration_ids": [...]}
    {"type": "raised", "error": "...", "traceback": "..."}

Adapted from my-evolve's sandbox_protocol.py at commit 04879a1 (ME-D77). The records travel as
the run folder writes them, so nothing but plain JSON crosses: the worker can send the run no
code to run. Like the worker, this module imports nothing outside Python's standard library and
my_evox's records.
"""

import json
from typing import IO, Any

from my_evox.strategies import Selection

# One message: a JSON object, read as a dictionary
Message = dict[str, Any]


def send(stream: IO[str], message: Message) -> None:
    """Write one message as one line, and make sure it leaves at once."""
    stream.write(json.dumps(message) + "\n")
    stream.flush()


def receive(stream: IO[str]) -> Message | None:
    """Read one message; None when the stream has ended. Raises ValueError for a bad line."""
    line = stream.readline()
    if not line:
        return None
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError(f"a message must be a JSON object, got {line!r}")
    return message


def selection_message(selection: Selection) -> Message:
    """Return the message carrying a selection."""
    return {
        "type": "selection",
        "parent_id": selection.parent_id,
        "change": selection.change,
        "inspiration_ids": list(selection.inspiration_ids),
    }


def selection_from(message: Message) -> Selection:
    """Return the selection a message carries, as it came: the run still checks it."""
    inspirations = message.get("inspiration_ids")
    return Selection(
        parent_id=message.get("parent_id", ""),
        change=message.get("change", ""),
        inspiration_ids=tuple(inspirations) if isinstance(inspirations, list) else (),
    )
