"""The checks a child passes before it is evaluated (D33).

They run in the run's process, without running the child. A child that fails one is stored
with the status rejected and the reason, and never evaluated, so the mistake costs no
evaluation.

The solution model may change only the code inside the evolve blocks, between the lines
`# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`, in C++ programs too, as skydiscover writes them
(D2). So the child's evolve blocks are put back into the initial program's code
outside them (with_fixed_code, ME-D12): whatever the model wrote outside the blocks is dropped,
so leaving that code out of its reply, or changing it, costs nothing. Only broken markers, or
a different number of blocks, reject the child.

The checks, in order (check_child), each done as the solutions' language requires (D2):
1. the reply holds some code;
2. its evolve blocks are sound, and as many as the initial program's;
3. the code, with the initial program's fixed code put back, compiles: Python's parses here, and
   C++'s is compiled by the compiler that judges it, in a container of the run (D33);
4. it defines, at its top level, every entry function the problem file names, if any;
5. it is not the same program as an earlier solution: no earlier solution has its fingerprint
   (D40), so comments and spacing alone never make a new program.

Adapted from my-evolve's checks.py at commit 04879a1 (split_evolve_blocks, with_fixed_code,
check_child).
"""

from collections.abc import Callable, Mapping, Sequence
from functools import partial

from my_evox.languages import (
    BLOCK_END,
    BLOCK_START,
    fingerprint,
    syntax_error,
    top_level_functions,
)

# A function that returns why code does not compile, or None if it does
CompileCheck = Callable[[str], str | None]


class Rejected(Exception):
    """Raised when a child fails a check; the message is the reason, stored with the child."""


class MarkerError(ValueError):
    """Raised when a program's evolve-block markers are broken; the message says how."""


def split_evolve_blocks(code: str, language: str) -> tuple[list[list[str]], list[list[str]]]:
    """Return the lines outside the evolve blocks and the lines inside them.

    The outside segments, marker lines included, are one more than the blocks: the code before
    the first block, between blocks, and after the last. Raises MarkerError if a start comes
    inside a block, an end without a start, a start without an end, or if there is no block.
    """
    start, end = BLOCK_START, BLOCK_END
    outside: list[list[str]] = []
    blocks: list[list[str]] = []
    current: list[str] = []
    inside = False
    for line in code.splitlines():
        marker = line.strip()
        if marker == start:
            if inside:
                raise MarkerError(f"a {start} inside an evolve block")
            outside.append([*current, line])
            current, inside = [], True
        elif marker == end:
            if not inside:
                raise MarkerError(f"a {end} without a {start} before it")
            blocks.append(current)
            current, inside = [line], False
        else:
            current.append(line)
    if inside:
        raise MarkerError(f"a {start} without a {end} after it")
    if not blocks:
        raise MarkerError("no evolve block")
    outside.append(current)
    return outside, blocks


def with_fixed_code(child_code: str, initial_code: str, language: str) -> str:
    """Return the child's evolve blocks inside the initial program's code outside them (ME-D12).

    What the child has outside its blocks, the markers' own lines included, is replaced by the
    initial program's: a reply that stops at the last end marker, or rewrites the fixed code,
    keeps its blocks and loses only that. Raises Rejected if the child's markers are broken or
    its blocks are not as many as the initial program's; MarkerError if the initial program's
    own markers are broken.
    """
    initial_outside, initial_blocks = split_evolve_blocks(initial_code, language)
    try:
        _, child_blocks = split_evolve_blocks(child_code, language)
    except MarkerError as error:
        raise Rejected(f"the evolve-block markers were changed: {error}") from None
    if len(child_blocks) != len(initial_blocks):
        raise Rejected(
            f"the evolve-block markers were changed: expected {len(initial_blocks)} evolve "
            f"block(s), found {len(child_blocks)}"
        )
    lines = list(initial_outside[0])
    for block, segment in zip(child_blocks, initial_outside[1:], strict=True):
        lines += block + segment
    return "\n".join(lines) + "\n"


def check_child(
    code: str,
    initial_code: str,
    language: str,
    entry_functions: Sequence[str],
    known_fingerprints: Mapping[str, str],
    compile_error: CompileCheck | None = None,
) -> str:
    """Run the checks of D33 on a child's code, in order, and return the code to evaluate: its
    evolve blocks inside the initial program's fixed code.

    known_fingerprints gives, for the fingerprint of each earlier solution, that solution's
    id. compile_error says why code does not compile; by default, Python's parser. Raises
    Rejected, with the reason, at the first check the child fails.
    """
    if not code.strip():
        raise Rejected("no code in the reply")
    fixed = with_fixed_code(code, initial_code, language)
    check_compiles(fixed, compile_error or partial(syntax_error, language=language))
    check_entry_functions(fixed, language, entry_functions)
    check_new(fixed, language, known_fingerprints)
    return fixed


def check_compiles(code: str, compile_error: CompileCheck) -> None:
    """Raise Rejected if code does not compile, as compile_error tells."""
    error = compile_error(code)
    if error is not None:
        raise Rejected(f"the program does not compile: {error}")


def check_entry_functions(code: str, language: str, entry_functions: Sequence[str]) -> None:
    """Raise Rejected if code, which compiles, does not define every entry function at its top
    level. A problem without entry functions, as a C++ one, needs none."""
    if not entry_functions:
        return
    defined = top_level_functions(code, language)
    missing = [name for name in entry_functions if name not in defined]
    if missing:
        raise Rejected(f"the program must define the function {missing[0]}() at its top level")


def check_new(code: str, language: str, known_fingerprints: Mapping[str, str]) -> None:
    """Raise Rejected if code, which compiles, is the same program as an earlier solution:
    same fingerprint (D40). The reason gives that solution's short id."""
    known_id = known_fingerprints.get(fingerprint(code, language) or "")
    if known_id is not None:
        raise Rejected(f"same program as {short_id(known_id)}")


def short_id(solution_id: str) -> str:
    """Return the first 8 characters of an id, as logs and prompts show it (D40)."""
    return solution_id[:8]
