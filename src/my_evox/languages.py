"""What depends on the language the solutions are written in (D2).

Solutions may be written in Python or C++ (ALE-Bench-Lite's problems); strategies are always
Python. Each function here does one language-dependent job for the rest of the code, which
stays language-neutral. A problem's language is read from its initial program's file extension.

Python code is parsed here, in the run's process. C++ code is not: it is compiled, in a
container of the run (containers.CppCompiler), with the compiler that judges it (D33).
"""

import ast
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

# The languages solutions can be written in, by name; the name also labels code blocks
PYTHON = "python"
CPP = "cpp"
# Each language, by the file extension of its programs
LANGUAGES_BY_EXTENSION = {".py": PYTHON, ".cpp": CPP}
# What starts a comment running to the end of the line, in each language
LINE_COMMENTS = {PYTHON: "#", CPP: "//"}
# The lines that open and close an evolve block, in every language: skydiscover writes them so
# in its C++ programs too, though they are not C++, and its evaluators remove them before
# compiling (C++ comments, as D2 planned, would differ from the paper's programs)
BLOCK_START = "# EVOLVE-BLOCK-START"
BLOCK_END = "# EVOLVE-BLOCK-END"
# The solution prompt's rule for C++ programs (Appendix A): the compiler and flags ALE-Bench
# judges them with (AtCoder's of 2023), and the time limit
CPP_RULE = (
    "The program is written in C++20, compiled with GCC 12 (g++ -std=gnu++20 -O2), as on "
    "AtCoder in 2023, with the AtCoder Library, Boost and Eigen available. It reads its input "
    "from standard input and writes to standard output, and must end within the time limit "
    "the problem states (time_limit, in seconds)."
)
# The pieces of C++ code that matter to what it does (D40): comments, which are left out,
# string and character literals, kept whole, words (names, keywords, numbers), and single
# symbols. Spaces between them are left out where they cannot matter. Raw string literals are
# not recognized: a quote inside one may make a comment of code, which only weakens the
# detection of duplicates.
CPP_PIECE = re.compile(
    r"""
    //[^\n]*                    # a comment to the end of the line
    | /\*.*?\*/                 # a block comment
    | "(?:\\.|[^"\\\n])*"       # a string literal
    | '(?:\\.|[^'\\\n])*'       # a character literal
    | \w+                       # a word
    | \S                        # any other symbol
    """,
    re.VERBOSE | re.DOTALL,
)
# The pairs of symbols that a space keeps apart in C++: those that, side by side, would begin
# an operator of two characters or more ("+ +" is not "++", "< =" is not "<=")
CPP_JOINING_SYMBOLS = frozenset(
    {
        "::", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=",
        "*=", "/=", "%=", "&=", "|=", "^=", "##", "..", ".*", "//", "/*",
    }
)  # fmt: skip


class UnknownLanguageError(ValueError):
    """Raised for a program in a language my-evox cannot handle yet."""


def language_of(program: Path) -> str:
    """Return the language a program is written in, from its file extension.

    Raises UnknownLanguageError for an extension of no known language.
    """
    language = LANGUAGES_BY_EXTENSION.get(program.suffix)
    if language is None:
        known = ", ".join(LANGUAGES_BY_EXTENSION)
        raise UnknownLanguageError(
            f"{program.name}: no known language has the extension {program.suffix!r} "
            f"(known: {known})"
        )
    return language


def line_comment(language: str) -> str:
    """Return what starts a comment running to the end of the line in language, such as "#"."""
    check_known(language)
    return LINE_COMMENTS[language]


def language_rule(language: str, packages: Sequence[str]) -> str:
    """Return the solution prompt's rule for programs in language (Appendix A): for Python, what
    they may import besides the standard library, the packages the problem file lists; for
    C++, the compiler and the time limit."""
    check_known(language)
    if language == CPP:
        return CPP_RULE
    if not packages:
        return "The program is written in Python, and may import only its standard library."
    allowed = ", ".join(packages)
    return (
        f"The program is written in Python; besides its standard library, it may import {allowed}."
    )


def without_markers(code: str) -> str:
    """Return code as skydiscover's ALE evaluator compiles it: the evolve-block markers' text
    removed, and the blank space around the code."""
    return code.replace(BLOCK_START, "").replace(BLOCK_END, "").strip()


def parses(code: str, language: str) -> bool:
    """Tell whether code is valid in its language, as far as it can be told here: C++ code is
    never parsed here, so it always is. The code is only parsed, never run."""
    return syntax_error(code, language) is None


def syntax_error(code: str, language: str) -> str | None:
    """Return why code does not parse in its language, with the line if known; None if it does.

    The code is only parsed, never run. C++ code is not parsed here: None (it is compiled in
    the checks, D33).
    """
    check_known(language)
    if language == CPP:
        return None
    try:
        ast.parse(code)
    except SyntaxError as error:
        line = f" (line {error.lineno})" if error.lineno else ""
        return f"{error.msg}{line}"
    except ValueError as error:
        # Raised for code holding a null character
        return str(error)
    return None


def top_level_functions(code: str, language: str) -> set[str]:
    """Return the names of the functions Python code defines at its top level, outside any
    class. The code must parse (syntax_error gives None).

    Raises UnknownLanguageError for C++, whose problems name no entry functions: the compile
    check, which links the program, finds a missing main.
    """
    check_known(language)
    if language == CPP:
        raise UnknownLanguageError("my-evox cannot find the functions of C++ code")
    tree = ast.parse(code)
    return {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def fingerprint(code: str, language: str) -> str | None:
    """Return the SHA-256 of code after a normalization that keeps only what the program does
    (D40); None if Python code does not parse.

    For Python, the normalization is the syntax tree written out without line numbers, as in
    my-evolve; for C++, the code without its comments and needless spaces. Either way,
    comments and spacing do not change the fingerprint.
    """
    check_known(language)
    if language == CPP:
        return hashlib.sha256(cpp_normalized(code).encode("utf-8")).hexdigest()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()


def cpp_normalized(code: str) -> str:
    """Return C++ code without its comments, its pieces separated by one space only where the
    code had space between them and the space matters: between two words, or two symbols that
    would make one operator. "a + +b" and "a++b" stay apart; "x = y" and "x=y" do not."""
    pieces: list[str] = []
    previous_end = 0
    spaced = False
    for match in CPP_PIECE.finditer(code):
        piece = match.group()
        spaced = spaced or match.start() > previous_end
        previous_end = match.end()
        if piece.startswith(("//", "/*")):
            # A comment separates what is on either side, as a space does.
            spaced = True
            continue
        if pieces and spaced and space_matters(pieces[-1][-1], piece[0]):
            pieces.append(" ")
        pieces.append(piece)
        spaced = False
    return "".join(pieces)


def space_matters(left: str, right: str) -> bool:
    """Tell whether a space between two characters of C++ code changes what it means."""
    both_words = is_word(left) and is_word(right)
    return both_words or left + right in CPP_JOINING_SYMBOLS


def is_word(character: str) -> bool:
    """Tell whether a character can be part of a C++ word: a letter, a digit or "_"."""
    return character.isalnum() or character == "_"


def same_program(first_code: str, second_code: str, language: str) -> bool:
    """Tell whether two pieces of code are the same program, whatever their comments and
    spacing: whether they have the same fingerprint. Code that does not parse is the same
    program as nothing."""
    first = fingerprint(first_code, language)
    return first is not None and first == fingerprint(second_code, language)


def check_known(language: str) -> None:
    """Raise UnknownLanguageError if language is not one my-evox handles."""
    if language not in LANGUAGES_BY_EXTENSION.values():
        raise UnknownLanguageError(f"my-evox cannot handle programs in {language!r} yet")
