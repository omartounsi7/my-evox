"""What a continued run must not change (my-evolve's ME-D50): the hashes run.json keeps of the
initial program, the evaluator folder (whose hash is also its image's tag), and the problem
without its llm section.

The llm section, and the command line's flags, may change between sessions: they change how
children are asked for, not how they are scored. So may my-evox's own code, the strategies'
image included.
"""

import hashlib
import json
from dataclasses import asdict
from typing import Any

from my_evox.containers import folder_hash
from my_evox.problem import Problem

# What the fingerprints are of, as a refusal to continue names them
FINGERPRINT_NAMES = {
    "initial_program": "the initial program",
    "evaluator_folder": "the evaluator folder (and so its image)",
    "problem_without_llm": "the problem file (its llm section aside)",
}


def fingerprints(problem: Problem) -> dict[str, str]:
    """Return the hashes of what a continued run must not change, by FINGERPRINT_NAMES' keys."""
    settings: dict[str, Any] = asdict(problem)
    # The models may change; where the files are read from is not what they hold.
    for key in ("llm", "initial_program", "evaluator_folder"):
        settings.pop(key)
    problem_text = json.dumps(settings, sort_keys=True, default=str)
    return {
        "initial_program": hashlib.sha256(problem.initial_program.read_bytes()).hexdigest(),
        "evaluator_folder": folder_hash(problem.evaluator_folder),
        "problem_without_llm": hashlib.sha256(problem_text.encode("utf-8")).hexdigest(),
    }


def changed_parts(saved: dict[str, str], current: dict[str, str]) -> list[str]:
    """Return the names of what changed between two sets of fingerprints, in a fixed order."""
    return [name for key, name in FINGERPRINT_NAMES.items() if saved.get(key) != current[key]]
