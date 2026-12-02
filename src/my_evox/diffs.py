"""Diffs: the SEARCH/REPLACE changes a solution model writes instead of a whole program (D37).

A reply in the diff format holds one or more changes, each in this form:

    <<<<<<< SEARCH
    code copied exactly from the parent
    =======
    the code that replaces it
    >>>>>>> REPLACE

The changes are applied to the parent's code in order, each to the code the earlier ones left;
each replaces the first place, line for line, where its SEARCH text occurs. This is
skydiscover's extract_diffs and apply_diff (skydiscover/optimize/utils/code_utils.py at commit
0d932b6, Apache-2.0), with these differences:
- skydiscover skips a change whose SEARCH text is not found; here such a change makes the reply
  unusable, and the reason says which one it was;
- lines match without the blank space at their ends, which models rarely copy: a fifth of the
  lines of ALE-Agent's C++ programs end with spaces;
- in C++, whose indentation means nothing, lines match whatever the spaces at their start:
  Haiku wrote 7 of Milestone 7's 16 children's SEARCH lines without them.
"""

import re

# The two edit formats a problem file can ask for: changes to the parent, or a whole program
DIFF = "diff"
REWRITE = "rewrite"
EDIT_FORMATS = (DIFF, REWRITE)

# One change: the SEARCH text and the REPLACE text, each kept without the markers' lines
CHANGE = re.compile(r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE", re.DOTALL)
# How much of a SEARCH text an error message quotes, in characters
QUOTED_CHARS = 100


class DiffError(ValueError):
    """Raised when a reply's changes cannot be applied; the message says which one, and why."""


def extract_changes(reply: str) -> list[tuple[str, str]]:
    """Return the reply's changes, in order, as (SEARCH text, REPLACE text) pairs.

    Blank space at the end of each text is dropped, as skydiscover does.
    """
    return [(search.rstrip(), replace.rstrip()) for search, replace in CHANGE.findall(reply)]


def apply_changes(
    code: str,
    changes: list[tuple[str, str]],
    others: dict[str, str] | None = None,
    any_indentation: bool = False,
) -> str:
    """Return code with each change applied in order.

    others gives the code of the other solutions the prompt showed, by the name it gave them
    (such as "Solution 2"), so that an error can say where a SEARCH text came from. With
    any_indentation, for a language whose indentation means nothing (C++), a SEARCH line
    matches whatever the spaces at its start; the REPLACE text is used as written. Raises
    DiffError if there is no change, or if a change's SEARCH text is empty or not found in the
    code as the earlier changes left it.
    """
    if not changes:
        raise DiffError("the reply holds no SEARCH/REPLACE change")
    # Milestone 7: Haiku wrote 7 of its 16 children's SEARCH lines without their indentation.
    comparable = stripped if any_indentation else without_ends
    lines = code.split("\n")
    for number, (search, replace) in enumerate(changes, start=1):
        where = f"change {number} of {len(changes)}"
        if not search.strip():
            raise DiffError(f"{where} has an empty SEARCH text")
        start = find_lines(comparable(lines), comparable(search.split("\n")))
        if start is None:
            reason = why_not_found(search, lines, others or {})
            raise DiffError(f"{where} does not apply: its SEARCH text {quoted(search)} {reason}")
        lines[start : start + len(search.split("\n"))] = replace.split("\n")
    return "\n".join(lines)


def why_not_found(search: str, lines: list[str], others: dict[str, str]) -> str:
    """Return what an error says of a SEARCH text not found in lines: whether lines hold it
    with other indentation, or another solution of the prompt holds it.

    In Milestone 2, the misses were of these two kinds, or of lines left out of the text.
    """
    wanted = search.split("\n")
    if find_lines(stripped(lines), stripped(wanted)) is not None:
        return "is in the parent, but with other indentation: copy its lines exactly"
    for name, other_code in others.items():
        if find_lines(other_code.split("\n"), wanted) is not None:
            return f"is in {name}, not in the parent: copy SEARCH texts from the parent"
    return "is not in the parent: copy it exactly, every line in order"


def without_ends(lines: list[str]) -> list[str]:
    """Return lines without the blank space at their ends."""
    return [line.rstrip() for line in lines]


def stripped(lines: list[str]) -> list[str]:
    """Return lines without the spaces around them."""
    return [line.strip() for line in lines]


def find_lines(lines: list[str], wanted: list[str]) -> int | None:
    """Return where the lines wanted first occur in lines, one after another; None if nowhere."""
    for start in range(len(lines) - len(wanted) + 1):
        if lines[start : start + len(wanted)] == wanted:
            return start
    return None


def quoted(search: str) -> str:
    """Return the start of a SEARCH text, on one line and quoted, for an error message."""
    flat = " ".join(search.split())
    if len(flat) > QUOTED_CHARS:
        flat = flat[: QUOTED_CHARS - 3] + "..."
    return repr(flat)
