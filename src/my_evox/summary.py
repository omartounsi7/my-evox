"""The summary of several runs of one problem (Phase 8): each run's best score, the metrics of its
best solution, its iterations and its cost by role; then the mean and the best of the runs' best
scores, and the mean cost of a run, as the paper's Table 2 reports them (D4).

The paper's numbers are sometimes a metric rather than the score: circle packing's is the sum
of the radii (metric sum_radii), MinMaxMinDist's the inverse of min_max_ratio. The run folders
are only read: runs still in progress can be summarized.
"""

from dataclasses import dataclass
from pathlib import Path

from my_evox.records import Solution, format_score
from my_evox.report import ReportError, load_run
from my_evox.run_folder import LLM_CALLS_FILE, RunFolderError, read_json_lines


@dataclass(frozen=True)
class RunSummary:
    """What a summary shows of one run."""

    # The run folder
    folder: Path
    # The problem's name
    problem: str
    # The iterations completed
    iterations: int
    # The run's best solution
    best: Solution
    # What the calls cost, by role, in dollars; calls of a model without prices count 0
    costs: dict[str, float]

    @property
    def cost(self) -> float:
        """The whole run's cost, both roles together."""
        return sum(self.costs.values())


def summarized(folder: Path) -> RunSummary:
    """Read one run folder's summary. Raises ReportError if it cannot be read, or holds no
    working solution."""
    run = load_run(folder)
    working = [solution for solution in run.solutions if solution.score is not None]
    if not working:
        raise ReportError(f"{folder} holds no working solution")
    best = max(working, key=lambda solution: solution.score or 0.0)
    try:
        calls = read_json_lines(folder / LLM_CALLS_FILE, repair=False)
    except RunFolderError as error:
        raise ReportError(f"{folder} cannot be read: {error}") from None
    costs: dict[str, float] = {}
    for call in calls:
        role = str(call.get("role"))
        costs[role] = costs.get(role, 0.0) + float(call.get("cost") or 0.0)
    return RunSummary(folder, run.name, len(run.history), best, costs)


def summary_text(runs: list[RunSummary]) -> str:
    """Return the summary of runs of one problem, in Markdown. Raises ReportError if they are
    of different problems, or if there are none."""
    problems = {run.problem for run in runs}
    if len(problems) != 1:
        raise ReportError(f"the runs must be of one problem, not {sorted(problems) or 'none'}")
    lines = [
        f"# {runs[0].problem}: {len(runs)} runs",
        "",
        "| Run | Iterations | Best score | Its metrics | Solution cost | Strategy cost | Cost |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [table_row(run) for run in runs]
    scores = [run.best.score or 0.0 for run in runs]
    mean_cost = sum(run.cost for run in runs) / len(runs)
    lines += [
        "",
        f"Best scores: mean {format_score(sum(scores) / len(scores))}, "
        f"best {format_score(max(scores))}. Mean cost of a run: ${mean_cost:.2f}.",
    ]
    return "\n".join(lines) + "\n"


def table_row(run: RunSummary) -> str:
    """Return one run's row of the summary's table."""
    metrics = "; ".join(f"{name} {value:.6g}" for name, value in run.best.result.metrics.items())
    solution_cost = run.costs.get("solution", 0.0)
    strategy_cost = run.costs.get("strategy", 0.0)
    return (
        f"| {run.folder.name} | {run.iterations} | {format_score(run.best.score or 0.0)} | "
        f"{metrics or 'none'} | ${solution_cost:.2f} | ${strategy_cost:.2f} | ${run.cost:.2f} |"
    )
