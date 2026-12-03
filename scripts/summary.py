"""Summarize several runs of one problem, as Phase 8 reports them: each run's best score, its best
solution's metrics, iterations and cost; then the mean and the best of the best scores, and the
mean cost of a run (D4).

Usage:
    python scripts/summary.py RUN_FOLDER [RUN_FOLDER ...]

The summary is printed in Markdown. The run folders are only read.
"""

import argparse
import io
import sys
from pathlib import Path

from my_evox.report import ReportError
from my_evox.summary import summarized, summary_text


def main(arguments: list[str]) -> int:
    """Print the summary from the command line; return the exit code."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Summarize several runs of one problem.")
    parser.add_argument("run_folders", type=Path, nargs="+", help="the runs' folders")
    parsed = parser.parse_args(arguments)
    try:
        print(summary_text([summarized(folder) for folder in parsed.run_folders]), end="")
    except ReportError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
