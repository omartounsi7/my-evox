"""The report of a run (D43, my-evolve's ME-D51): what scripts/report.py writes into
RUN_FOLDER/report/.

    progress.svg    the best score so far against completed iterations, as a step line from
                    the initial program's score, every ok child's score as a dot, and each
                    strategy's deployment marked with its gain and its score J (as the
                    paper's Figure 2)
    strategies.md   a table of the deployed strategies: their iterations, how they ended,
                    their records, their children per change size, J and direction (as the
                    paper's Tables A7 to A9), then each direction in full

The plot is written as SVG by hand, so that the report needs nothing beyond Python. The run
folder is only read: a run still in progress can be reported on, a last line being written left
out.
"""

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

from my_evox.records import Solution, StrategyRecord, format_score
from my_evox.run_folder import (
    RUN_FILE,
    HistoryRow,
    RunFolderError,
    load_strategies,
    read_history,
    read_solutions,
)
from my_evox.strategies import CHANGE_SIZES

# The report's folder, inside the run folder
REPORT_FOLDER = "report"
# The colours of my-evolve's report: the reference palette's first two series, its surface
# and its inks
BEST_COLOUR = "#2a78d6"
CHILD_COLOUR = "#eb6834"
SURFACE_COLOUR = "#fcfcfb"
TEXT_COLOUR = "#0b0b0b"
MUTED_COLOUR = "#52514e"
GRID_COLOUR = "#e4e3df"
# The plot's size and margins, in pixels
WIDTH, HEIGHT = 900, 500
LEFT, RIGHT, TOP, BOTTOM = 70, 20, 60, 50
# The ticks on each axis, at most
TICKS = 5
# The longest direction the table shows; the section after it gives each in full
TABLE_DIRECTION_CHARS = 200


class ReportError(Exception):
    """Raised when a run folder cannot be reported on; the message says why."""


@dataclass(frozen=True)
class RunData:
    """What a run folder holds, read back."""

    # The problem's name
    name: str
    # Every solution, in the order stored; the first is the initial program
    solutions: list[Solution]
    # One row per completed iteration, in the order completed
    history: list[HistoryRow]
    # The deployed strategies, each in its last state, in the order deployed
    strategies: list[StrategyRecord]
    # The attempts at new strategies that failed their checks
    rejected: int


def load_run(folder: Path) -> RunData:
    """Read a run folder back, without changing it. Raises ReportError if it cannot be read."""
    if not (folder / RUN_FILE).is_file():
        raise ReportError(f"{folder} has no {RUN_FILE}: it is not a run folder")
    try:
        name = str(json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))["problem"])
        solutions = read_solutions(folder, repair=False)
        history = read_history(folder, repair=False)
        records = load_strategies(folder, repair=False)
    except (RunFolderError, ValueError, KeyError) as error:
        raise ReportError(f"{folder} cannot be read: {error}") from None
    if not solutions:
        raise ReportError(f"{folder} holds no solution yet")
    deployed = [record for record in records if record.status != "rejected"]
    return RunData(name, solutions, history, deployed, len(records) - len(deployed))


@dataclass(frozen=True)
class Scale:
    """Maps the plot's data to pixels: completed iterations across, scores up."""

    x_max: float
    y_min: float
    y_max: float

    def x(self, value: float) -> float:
        """Return the pixel of a completed count."""
        return LEFT + (WIDTH - LEFT - RIGHT) * value / self.x_max

    def y(self, value: float) -> float:
        """Return the pixel of a score."""
        share = (value - self.y_min) / (self.y_max - self.y_min)
        return HEIGHT - BOTTOM - (HEIGHT - TOP - BOTTOM) * share


def scale_of(run: RunData) -> Scale:
    """Return the scale fitting every score the plot shows, with a little room around."""
    scores = [solution.score for solution in run.solutions if solution.score is not None]
    low, high = min(scores), max(scores)
    room = (high - low) * 0.05 or 0.5
    return Scale(max(1, len(run.history)), low - room, high + room)


def gain_of(strategy: StrategyRecord) -> float:
    """Return the sum of a strategy's records' gains: what it added to the best score."""
    return float(sum(child["gain"] for child in strategy.children if child["record"]))


def axes_svg(scale: Scale) -> list[str]:
    """Return the plot's grid, ticks and their labels."""
    parts = []
    for tick in range(TICKS):
        value = scale.y_min + (scale.y_max - scale.y_min) * tick / (TICKS - 1)
        y = scale.y(value)
        parts.append(line_svg(LEFT, y, WIDTH - RIGHT, y, GRID_COLOUR))
        parts.append(text_svg(LEFT - 8, y + 4, f"{value:.4g}", MUTED_COLOUR, "end"))
    step = max(1, math.ceil(scale.x_max / 10))
    for count in range(0, int(scale.x_max) + 1, step):
        x = scale.x(count)
        parts.append(text_svg(x, HEIGHT - BOTTOM + 18, str(count), MUTED_COLOUR, "middle"))
    parts.append(line_svg(LEFT, HEIGHT - BOTTOM, WIDTH - RIGHT, HEIGHT - BOTTOM, MUTED_COLOUR))
    parts.append(line_svg(LEFT, TOP, LEFT, HEIGHT - BOTTOM, MUTED_COLOUR))
    return parts


def data_svg(run: RunData, scale: Scale) -> list[str]:
    """Return every ok child's score as a dot, and the best score so far as a step line."""
    parts = [
        f'<circle cx="{scale.x(row.completed):.1f}" cy="{scale.y(row.score):.1f}" r="4" '
        f'fill="{CHILD_COLOUR}" fill-opacity="0.6"/>'
        for row in run.history
        if row.status == "ok" and row.score is not None
    ]
    best = run.solutions[0].score or 0.0
    path = f"M {scale.x(0):.1f} {scale.y(best):.1f}"
    for row in run.history:
        best = row.best_score if row.best_score is not None else best
        path += f" H {scale.x(row.completed):.1f} V {scale.y(best):.1f}"
    parts.append(f'<path d="{path}" fill="none" stroke="{BEST_COLOUR}" stroke-width="2"/>')
    return parts


def deployments_svg(run: RunData, scale: Scale) -> list[str]:
    """Return each strategy's deployment as a dashed line, labelled with its number, its
    gain and its score J."""
    parts = []
    for strategy in run.strategies:
        deployed = min(max(0, (strategy.first_iteration or 1) - 1), scale.x_max)
        x = scale.x(deployed)
        parts.append(line_svg(x, TOP, x, HEIGHT - BOTTOM, MUTED_COLOUR, dashed=True))
        score = f"{strategy.score:.3g}" if strategy.score is not None else "none"
        label = f"{strategy.number}: {gain_of(strategy):+.4g}, J {score}"
        parts.append(
            f'<text x="{x + 4:.1f}" y="{TOP + 4}" fill="{MUTED_COLOUR}" font-size="11" '
            f'transform="rotate(90 {x + 4:.1f} {TOP + 4})">{escape(label)}</text>'
        )
    return parts


def progress_svg(run: RunData) -> str:
    """Return the progress plot, as an SVG document."""
    scale = scale_of(run)
    title = f"{run.name}: progress"
    legend = [
        text_svg(WIDTH - RIGHT, 24, "best score so far", BEST_COLOUR, "end"),
        text_svg(WIDTH - RIGHT, 42, "ok child", CHILD_COLOUR, "end"),
        text_svg(WIDTH - RIGHT - 160, 42, "strategy deployed: gain, J", MUTED_COLOUR, "end"),
    ]
    parts = [
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE_COLOUR}"/>',
        *axes_svg(scale),
        *deployments_svg(run, scale),
        *data_svg(run, scale),
        text_svg(LEFT, 28, title, TEXT_COLOUR, "start", size=16),
        *legend,
        text_svg((LEFT + WIDTH - RIGHT) / 2, HEIGHT - 12, "completed iterations", TEXT_COLOUR),
        f'<text x="18" y="{HEIGHT / 2}" fill="{TEXT_COLOUR}" font-size="12" '
        f'transform="rotate(-90 18 {HEIGHT / 2})" text-anchor="middle">score</text>',
    ]
    body = "\n".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif">\n{body}\n</svg>\n'
    )


def line_svg(x1: float, y1: float, x2: float, y2: float, colour: str, dashed: bool = False) -> str:
    """Return a line of the plot."""
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{colour}"{dash}/>'
    )


def text_svg(
    x: float, y: float, text: str, colour: str, anchor: str = "middle", size: int = 12
) -> str:
    """Return a text of the plot."""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{colour}" font-size="{size}" '
        f'text-anchor="{anchor}">{escape(text)}</text>'
    )


def strategies_markdown(run: RunData) -> str:
    """Return the table of the deployed strategies, then each one's direction in full."""
    header = "| Strategy | Iterations | Ended | Records | " + " | ".join(CHANGE_SIZES)
    lines = [
        f"# {run.name}: strategies",
        "",
        f"{len(run.strategies)} strategies deployed; {run.rejected} attempts rejected by "
        "their checks.",
        "",
        f"{header} | J | Direction |",
        "|---" * (len(CHANGE_SIZES) + 6) + "|",
        *(strategy_row(run, strategy) for strategy in run.strategies),
        "",
        "## Directions",
    ]
    for strategy in run.strategies:
        lines += ["", f"### Strategy {strategy.number}", "", strategy.direction or "none"]
    return "\n".join(lines) + "\n"


def strategy_row(run: RunData, strategy: StrategyRecord) -> str:
    """Return one strategy's row of the table."""
    children = [solution for solution in run.solutions if solution.strategy_id == strategy.id]
    changes = [str(sum(child.change == change for child in children)) for change in CHANGE_SIZES]
    first, last = strategy.first_iteration, strategy.last_iteration
    span = f"{first} to {last}" if first and last else "none"
    records = sum(1 for child in strategy.children if child["record"])
    direction = " ".join((strategy.direction or "none").split()).replace("|", "\\|")
    if len(direction) > TABLE_DIRECTION_CHARS:
        direction = direction[: TABLE_DIRECTION_CHARS - 3] + "..."
    cells = [
        str(strategy.number),
        f"{span} ({len(children)} children)",
        strategy.reason or "still active",
        str(records),
        *changes,
        format_score(strategy.score),
        direction,
    ]
    return "| " + " | ".join(cells) + " |"


def write_report(folder: Path) -> list[Path]:
    """Write a run folder's report into its report folder; return the files written. Raises
    ReportError if the folder cannot be read."""
    run = load_run(folder)
    report = folder / REPORT_FOLDER
    report.mkdir(exist_ok=True)
    progress, table = report / "progress.svg", report / "strategies.md"
    progress.write_text(progress_svg(run), encoding="utf-8")
    table.write_text(strategies_markdown(run), encoding="utf-8")
    return [progress, table]
