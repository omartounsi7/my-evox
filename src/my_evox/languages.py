"""What depends on the language the solutions are written in (D2).

Solutions may be written in any language a problem's evaluator runs; strategies are always
Python. Each function here does one language-dependent job for the rest of the code, which
stays language-neutral. Python is the only language for now; C++ arrives in step 7.2, adding
its own case to each function.

A problem's language is read from its initial program's file extension.
"""

import ast
import hashlib
from collections.abc import Sequence
from pathlib import Path

# The languages solutions can be written in, by name; the name also labels code blocks
PYTHON = "python"
# Each language, by the file extension of its programs
LANGUAGES_BY_EXTENSION = {".py": PYTHON}
# What starts a comment running to the end of the line, in each language
LINE_COMMENTS = {PYTHON: "#"}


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
    they may import besides the standard library, the packages the problem file lists."""
    check_known(language)
    if not packages:
        return "The program is written in Python, and may import only its standard library."
    allowed = ", ".join(packages)
    return (
        f"The program is written in Python; besides its standard library, it may import {allowed}."
    )


def parses(code: str, language: str) -> bool:
    """Tell whether code is valid in its language. The code is only parsed, never run."""
    return syntax_error(code, language) is None


def syntax_error(code: str, language: str) -> str | None:
    """Return why code is not valid in its language, with the line if known; None if it is.

    The code is only parsed, never run.
    """
    check_known(language)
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
    """Return the names of the functions code defines at its top level, outside any class.

    The code must parse (syntax_error gives None).
    """
    check_known(language)
    tree = ast.parse(code)
    return {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def fingerprint(code: str, language: str) -> str | None:
    """Return the SHA-256 of code after a normalization that keeps only what the program does
    (D40); None if the code does not parse.

    For Python, the normalization is the syntax tree written out without line numbers, as in
    my-evolve: comments and spacing are not part of it, so they do not change the fingerprint.
    """
    check_known(language)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    return hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest()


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
