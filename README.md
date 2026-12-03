# my-evox

A re-implementation of EvoX: LLM-driven evolution of programs in which the search strategy (how parents,
inspirations and the size of a change are chosen) is itself written and rewritten by an LLM, as the run
goes.

The design is in [docs/design-decisions.md](docs/design-decisions.md), how the authors' code implements
EvoX in [docs/evox-in-code.md](docs/evox-in-code.md), the order in which my-evox is built in
[docs/implementation-plan.md](docs/implementation-plan.md), and how the result differs from the
authors' code in [docs/differences.md](docs/differences.md). Its two loops are followed step by
step, with an example, beside the authors' in
[docs/solution-loops-compared.md](docs/solution-loops-compared.md) and
[docs/strategy-loops-compared.md](docs/strategy-loops-compared.md).

## Layout

| Path | Contents |
|---|---|
| `src/my_evox/` | The package |
| `problems/` | The problems, one folder each, taken from skydiscover's benchmarks: the two math problems, and ALE-Bench-Lite's ten in `problems/ale/` |
| `experiments/` | The experiments' overlays (GPT-5, the ablations) and their commands |
| `scripts/` | Files you launch directly: `run.py`, `report.py`, `summary.py`, `private_eval.py` |
| `tests/` | Automatic checks, and the toy problem they run (`tests/toy/`) |
| `docs/` | The design and the plan |
| `pyproject.toml` | Project description and tool settings |

## Setup

Run once, from the repository root. Python 3.11 or later is needed.

Linux and macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Running a problem

A run needs Docker, installed and running (Docker Desktop on Windows). Every child is evaluated in a
container built from the problem's evaluator folder, without network, with a read-only file system
except `/tmp`, limited memory and processes, and within the problem file's `evaluation.timeout`. The
image is built the first time it is needed, which takes a few minutes; the container is removed when
the run ends. `--unsafe-local-evaluation` runs the evaluator folder's `evaluator.py` as a plain process
on this machine instead, with your files and your network: it is for the tests' toy problem.

Every strategy runs in a container of its own too, from an image holding Python and its standard library
only (built the first time, in a minute), with the same isolation: its `select` must answer within 5 s
and its `observe` within 1 s, or its container is killed. `--unsafe-local-strategies` runs strategies as
plain processes instead, for the tests.

A run needs the problem file's models reachable, in two roles: the solution models write the
children, the strategy models the strategies and the operator texts' examples. Each role lists one
model or more; each call draws one by its weight. Every model gets a test request before the run
starts, and a failed one stops the run. Circle packing's problem file names `claude-haiku-5-5` in
both roles, reached through Anthropic's OpenAI-compatible endpoint. The key is named by its
environment variable, never written in the file:

```yaml
llm:
  api_base: https://api.anthropic.com/v1/
  api_key: ${ANTHROPIC_API_KEY}   # the variable holding the key
  max_tokens: 16000               # the longest reply, in tokens (32,000 if absent)
  solution:                       # the keys above apply to every model of both roles
    - name: claude-haiku-5-5
  strategy:
    - name: claude-haiku-5-5
```

so the variable must be set before a run (in PowerShell: `$env:ANTHROPIC_API_KEY = "sk-ant-..."`).

A local [Ollama](https://ollama.com) server works too: name its model and `http://localhost:11434/v1`,
without `api_key`. Ollama silently cuts prompts longer than its context length, 4096 tokens unless set
otherwise, and a circle-packing prompt with four other solutions takes 6,000 tokens or more: start it with
`OLLAMA_CONTEXT_LENGTH=16384` or more. Small local models are not enough: in Milestone 0,
`qwen2.5-coder:3b` never wrote a strategy that passed its checks.

```bash
.venv/bin/python scripts/run.py problems/circle_packing/initial_program.py problems/circle_packing/evaluator --config problems/circle_packing/problem.yaml --iterations 30 --output runs/circle_packing_1
```

The other problem, MinMaxMinDist in 3 dimensions, runs the same way from `problems/min_max_min_dist_3/`.
Each problem's README says where its files come from and how its score compares with the paper's.
ALE-Bench-Lite's C++ problems need a one-time setup and one worker: see `problems/ale/README.md`.

An overlay, a YAML file given with `--overlay`, is merged over the problem file: `experiments/gpt5.yaml`
gives both roles the experiments' model, and the other files of `experiments/` the ablations' settings.
`experiments/README.md` has the experiments' commands.

| Flag | Meaning | Default |
|---|---|---|
| `--config` | The problem file: the problem's description and its model | required |
| `--iterations` | How many iterations in all | required |
| `--overlay` | A YAML file merged over the problem file; may be given several times, each over the ones before | none |
| `--output` | The run folder; one that holds a run is continued: the same command finishes it, a larger `--iterations` extends it | `runs/<problem>_<date>_<time>` |
| `--seed` | The seed of the run's random draws; a continued run keeps its own | drawn, and printed |
| `--target-score` | Stop once the best score reaches it | none |
| `--patience` | Stop after this many iterations without a better best score | none |
| `--workers` | The most iterations at once, each on a thread of its own | 1 |
| `--verbose` | Show every detail on the console, as `log.txt` does | off |
| `--unsafe-local-evaluation` | Evaluate on this machine, without Docker or any isolation: tests only | off |
| `--unsafe-local-strategies` | Run the strategies on this machine, without Docker or any isolation: tests only | off |

The console shows one line per iteration, and each change of strategy; `log.txt` gets every
detail too. The run folder holds:

| File | Contents |
|---|---|
| `programs.jsonl` | Every solution, one line of JSON each, written as it is stored |
| `strategies.jsonl` | Every strategy, rejected ones included, with its direction, analysis, code, status and score; written again when its status or score changes, so that its last line is its current state |
| `llm_calls.jsonl` | Every call to a model, failed ones included: its role (solution or strategy), the user message, the reply, the tokens, the time and the cost |
| `strategies/` | A readable copy of each strategy's code |
| `history.csv` | One row per completed iteration: its child, the best score, the model, the strategy and the change size |
| `run.json` | The run's id and seed, and one record per session: when it ran, its command, models and system messages, how it ended |
| `problem.yaml` | A copy of the problem file |
| `overlay_N.yaml` | A copy of each overlay merged over it, if any |
| `operator_texts.json` | The texts of the refine and diverge change sizes |
| `best_program.py` | The best solution so far, under a comment header (`.cpp` for C++ problems) |
| `best/iteration_NNNN.py` | The best solution every `snapshot_every` iterations (10 by default) |
| `log.txt` | Everything logged, details included |

The run ends with a summary: the iterations done and why the run stopped, the best score, the
solutions by status, the strategies and how they ended, and each role's and each model's calls,
tokens and cost; the cost needs the problem file's `price_input` and `price_output`, in dollars per
million tokens.

After a run, or during one, `scripts/report.py RUN_FOLDER` writes its report into
`RUN_FOLDER/report/`: `progress.svg`, the best score against completed iterations with each
strategy's deployment marked, labelled with its gain and score; and `strategies.md`, a table of the
strategies (iterations, how each ended, records, children per change size, score, direction).

```bash
.venv/bin/python scripts/report.py runs/circle_packing_1
```

`scripts/summary.py RUN_FOLDER ...` summarizes several runs of one problem: each run's best score, its
best solution's metrics and its cost, then the mean and the best of the best scores. For ALE-Bench-Lite,
`scripts/private_eval.py BEST_PROGRAM --problem-id ahcNNN` scores a run's best program on the problem's
private cases, as the paper reports it (`problems/ale/README.md`).

## Everyday commands

These are written for Linux and macOS. On Windows, replace `.venv/bin/python` with
`.venv\Scripts\python.exe`.

```bash
# Run the tests (those that need Docker are skipped without it; the first run builds images)
.venv/bin/python -m unittest discover tests

# Check the types
.venv/bin/python -m mypy

# Check for common mistakes and style problems
.venv/bin/python -m ruff check

# Check the formatting, or reformat the code automatically
.venv/bin/python -m ruff format --check
.venv/bin/python -m ruff format
```
