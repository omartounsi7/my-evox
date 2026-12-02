"""Reading the models' replies: the program and its description, and the sections between tags.

A solution model's reply holds the new program and its description between <DESCRIPTION> and
</DESCRIPTION> (D38). Finding the program follows my-evolve's parse_reply (ME-D68), adapted
from my-evolve's reply_parser.py at commit 04879a1: the reasoning of thinking models is
dropped; among the code blocks, the valid ones are kept, then those that do not merely repeat
the parent, then the longest; a block cut short and a reply without any block are handled too.
Windows line endings become plain ones, and a block indented as a whole (inside a list, say)
loses that indentation. Whether a block is valid code, and whether it repeats the parent, is
decided by the solutions' language (languages.py).

In the diff format (D37), the program is instead the parent with the reply's SEARCH/REPLACE
changes applied (diffs.py); a reply whose changes cannot be applied gives no program, and says
why.

The strategy writer uses the smaller helpers: the first code block, and a section between tags.
"""

import re
import textwrap
from dataclasses import dataclass

from my_evox.diffs import REWRITE, DiffError, apply_changes, extract_changes
from my_evox.languages import CPP, parses, same_program

# A code block: a line starting with three backticks (and an optional language name), the
# code, and a line holding only three backticks. Backticks inside the code that do not stand
# alone on their line do not end the block.
#   ^[ \t]*```          opening backticks at the start of a line
#   [^\n`]*\n           optional language name, such as "python"
#   (.*?)               the code (the part kept), as short as possible
#   ^[ \t]*```[ \t]*$   closing backticks, alone on their line
# DOTALL lets the code span several lines; MULTILINE makes ^ and $ match at every line.
CODE_BLOCK = re.compile(r"^[ \t]*```[^\n`]*\n(.*?)^[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE)
# A code block on a single line: ```code```
ONE_LINE_CODE_BLOCK = re.compile(r"```(.+?)```")
# A code block that is opened but never closed: a reply that was cut short
UNCLOSED_CODE_BLOCK = re.compile(r"^[ \t]*```[^\n`]*\n(.*)", re.DOTALL | re.MULTILINE)
# Everything from the first opening line of backticks to the last closing one: unlike
# CODE_BLOCK, (.*) is greedy and takes as much as it can
WIDEST_CODE_BLOCK = re.compile(
    r"^[ \t]*```[^\n`]*\n(.*)^[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE
)
# The reasoning some models write before the answer, which is not part of the program
THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedReply:
    """What is kept of a solution model's reply: the program, and its description."""

    # The program's code; empty if the reply holds none
    code: str
    # What the program does, in the model's words; None if it gave none
    description: str | None
    # Why the reply gives no program, such as a SEARCH text not found; None when it gives one
    error: str | None = None


def parse_reply(
    reply: str,
    language: str,
    parent_code: str,
    edit_format: str,
    others: dict[str, str] | None = None,
) -> ParsedReply:
    """Return the program written in language, and its description, that a reply holds.

    In the rewrite format, the program is the reply's code; a block that merely repeats
    parent_code is not taken for it. In the diff format, it is parent_code with the reply's
    changes applied; if they cannot be applied, there is no program, and the error says why,
    naming the other solution of the prompt (others, by name) that holds a SEARCH text. A
    reply without a description is still accepted.
    """
    without_thinking = THINKING.sub("", reply.replace("\r\n", "\n"))
    # The description is taken out first, so that code quoted inside it is never the program.
    description, rest = take_out_tagged(without_thinking, "DESCRIPTION")
    description = description or None
    if edit_format == REWRITE:
        return ParsedReply(extract_code(rest, language, parent_code), description)
    try:
        changes = extract_changes(rest)
        code = apply_changes(parent_code, changes, others, any_indentation=language == CPP)
    except DiffError as error:
        return ParsedReply("", description, str(error))
    return ParsedReply(code, description)


def extract_code(reply: str, language: str, parent_code: str | None = None) -> str:
    """Return the program a reply holds, stripped of blank space and ending with one newline.

    If there are code blocks, the most likely one is the program (choose_code_block); if a
    block is opened but never closed, everything after its opening is; if there is no code
    block, the whole reply is. A reply without any code gives an empty string.
    """
    reply = THINKING.sub("", reply)
    blocks: list[str] = CODE_BLOCK.findall(reply) or ONE_LINE_CODE_BLOCK.findall(reply)
    blocks = [unindented(block) for block in blocks]
    if blocks:
        code = choose_code_block(blocks, reply, language, parent_code)
    else:
        unclosed = UNCLOSED_CODE_BLOCK.search(reply)
        code = unclosed.group(1) if unclosed else reply
    code = code.strip()
    return code + "\n" if code else ""


def choose_code_block(blocks: list[str], reply: str, language: str, parent_code: str | None) -> str:
    """Return the code block of a reply most likely to be the new program.

    A reply can hold several blocks (the parent quoted back, sample output, small snippets).
    Three rules apply in turn, each only if it leaves a block:
    1. keep the blocks that are valid code in language;
    2. drop the blocks that merely repeat the parent;
    3. keep the longest block.
    """
    candidates = [block for block in blocks if parses(block, language)]
    if not candidates:
        # Backticks alone on a line inside the program may have cut it in pieces.
        widest = WIDEST_CODE_BLOCK.search(reply)
        if widest and parses(widest.group(1), language):
            return widest.group(1)
        candidates = blocks
    if parent_code is not None:
        new_blocks = [
            block for block in candidates if not same_program(block, parent_code, language)
        ]
        candidates = new_blocks or candidates
    return max(candidates, key=len)


def unindented(block: str) -> str:
    """Return a code block without the indentation all its lines share, if they all have some
    (a block inside a list); any other block exactly as it is."""
    lines = [line for line in block.splitlines() if line.strip()]
    if lines and all(line[0] in " \t" for line in lines):
        return textwrap.dedent(block)
    return block


def take_out_tagged(text: str, tag: str) -> tuple[str | None, str]:
    """Return what the text holds between <tag> and </tag>, stripped, and the text without it.

    None, and the text unchanged, if there is no such pair. Tags match whatever their case.
    """
    pattern = re.compile(f"<{tag}>(.*?)</{tag}>", re.DOTALL | re.IGNORECASE)
    found = pattern.search(text)
    if found is None:
        return None, text
    return found.group(1).strip(), text[: found.start()] + text[found.end() :]


def find_code_block(text: str) -> str | None:
    """Return the code of the first fenced code block in text, or None if there is none."""
    match = CODE_BLOCK.search(text)
    if match is None:
        return None
    return match.group(1)


def extract_tagged(reply: str, tag: str) -> str | None:
    """Return what the reply holds between <tag> and </tag>, stripped; None if there is no pair.

    Tags are matched whatever their case: <DIRECTION> and <Direction> alike.
    """
    found, _ = take_out_tagged(reply, tag)
    return found


def text_after(reply: str, marker: str) -> str:
    """Return the part of the reply after the first occurrence of marker, whatever its case.

    The whole reply if marker does not occur.
    """
    position = reply.lower().find(marker.lower())
    if position == -1:
        return reply
    return reply[position + len(marker) :]
