# my-evox vs skydiscover's EvoX: the differences

What was compared:

- **my-evox** at `ec3ca91` (branch `review`): Phases 0 to 7 and the review before Phase 8, as built.
  Its design is in [design-decisions.md](design-decisions.md); the decision numbers (D1 to D46) give
  the details, and their "As built" notes say how the code settled what the design left open.
- **skydiscover's EvoX** at `0d932b6`, the checkout next to it: `skydiscover optimize ... --search evox`,
  with the settings of the benchmark configurations the paper's runs used (GPT-5, SEARCH/REPLACE diffs,
  100 iterations). How it works is in [evox-in-code.md](evox-in-code.md), cited as §8.1 (a section)
  or §13.5 (item 5 of its list of weak spots).

Neither is compared by its results: my-evox's Phase 8 runs are not done, and skydiscover was read,
not run.

Part A covers the strategy level, where EvoX's own ideas live; Part B the solution level; Part C the
engineering around both. Part D lists what exists in only one of them, and Part E the weak spots of
each. [solution-loops-compared.md](solution-loops-compared.md) and
[strategy-loops-compared.md](strategy-loops-compared.md) follow the two loops step by step in each,
with an example.

File references: `src/my_evox/...` for my-evox; skydiscover's EvoX files are named as in
evox-in-code.md (`controller.py` is `skydiscover/optimize/search/evox/controller.py`).

Words used as in design-decisions.md: a **strategy** chooses the parent, the **inspirations** (the
paper's inspiration set, skydiscover's "context programs") and the **change size** (the paper's
variation operator); a **record** is a child that beats the run's best score of its moment by more
than the stagnation threshold $\tau$; a **deployment** is the iterations during which a strategy is
active.

---

## Part A: the strategy level

### A1. What a strategy is

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Form | A Python class, `EvolvedSearchStrategy`, with `observe(child)` and `select(view)` (D11) | A Python file defining `EvolvedProgram(Program)` and `EvolvedProgramDatabase(ProgramDatabase)`, with `add()` and `sample()` (§6.1) |
| Who owns the solutions | The framework: a strategy observes them and selects among them, and can neither lose nor alter one (D11, D40) | The strategy: it *is* the solution database. Its `add()` must store every program unchanged, which a 777-line validator checks (§10.1) |
| What it decides at each iteration | The parent (a working solution), up to 4 inspirations (working solutions), and a change size by name: `free`, `refine` or `diverge` (D12); the framework refuses a failed parent | The parent, up to 4 context programs, and an operator, given as the parent's dict key: `""`, `DIVERGE_LABEL` or `REFINE_LABEL`, whose value is the operator's whole text (§6.1, §7.1) |
| What it decides for its deployment | A direction for the solution model, at most 1,500 characters, written with the class (D13) | Nothing |
| What it can read | A read-only view of every solution, failed ones included, with facts computed by the framework (its gain over its parent and over the best of its moment, its rank, its number of children); the run's state (iteration, budget left, best score, iterations since the last record); its own (iterations, warm-up, records, how many more children without a record would retire it) (D15) | Its own `self.programs` and the base class's helpers (`get_best_program()`, `get_top_programs()`, `get_statistics()`, ...). Failed children never reach it (§13.8); a counter such as "iterations since the last record" it must keep itself |
| How its state is built | By replay: before its first `select`, `observe` is called for every stored solution, in order (D16) | By migration: every solution, in order of iteration, is passed to the new class's `add()` (§10.2) |
| Its random draws | A `random.Random` handed to its constructor, seeded from the run's seed and the strategy's number (D44) | `self.rng`, seeded by `search.database.random_seed`, unset by default |
| The initial strategy | Random: parent and up to 4 inspirations drawn uniformly among the working solutions, always `free`, no direction (D17). A second built-in, `weighted` (my-evolve's parent rule), may be chosen instead | Random: parent drawn uniformly among all programs, up to 4 context programs drawn at random, always `""` (§6.2); from the Pareto front in multiobjective mode |

### A2. The guidance given to the solution model

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Change sizes | `free`, `refine`, `diverge`, recorded by name with each child | The same three; a child records the operator's whole text in `parent_info`, and the execution trace prints it at every iteration that used it (§13.12) |
| Their texts | skydiscover's `REFINE_TEMPLATE` and `DIVERGE_TEMPLATE`, verbatim, with examples written once per run; `free` adds "Any change that improves the score." (D14) | The two templates with examples written once per run; free-form adds nothing (§7.1) |
| Who writes the examples | The strategy model, with skydiscover's prompt: the problem description, the evaluator's source, and the packages the problem file lists (D14) | The guide model (`gpt-5-mini`), in one call, with the same prompt; the packages from the benchmark's `requirements.txt`, or else those installed (§7.2) |
| If writing them fails | The run stops before its first iteration (D14) | Both labels stay `""`: refine and diverge add nothing to the prompt, though the log says generic texts are used (§13.4) |
| Where they are kept | `operator_texts.json` in the run folder, reused when the run continues | `search/iteration_1/labels.yaml`, written only if the first strategy generation succeeds; a resumed run writes new ones (§11.2) |
| Generic texts, without examples | `prompt.operator_texts: generic` | `auto_generate_variation_operators: false` |
| Direction | Each strategy's direction opens the solution prompt's user message. The system message ranks the problem and its rules first, the direction second, the change size third; a direction never says how far to move from the parent, which is the change size's job (D13). For the ablations, `strategies.directions` is `evolved`, `static` (one direction, written at the start from the problem alone) or `none` (D4) | None: a strategy speaks to the solution model only through the three operator texts |

### A3. Running a strategy

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Where its code runs | In a long-lived Docker container of its own, from an image with Python's standard library only: no network, a read-only file system except a 64 MB `/tmp`, 1 GB of memory without swap, 1 CPU, 64 processes, no capabilities, user `nobody` (D10) | In skydiscover's own process, its imports unrestricted (§13.9) |
| How the run talks to it | Messages on the container's standard input and output: every child, then a request to `select` | Python calls, in the main thread |
| Time limits | 5 s per `select`, 1 s per `observe`, 60 s for the replay; a worker over its limit is killed (D45) | None: an endless loop in `sample()` or `add()` hangs the run, and a slow one slows every iteration (§13.9) |
| A call that fails | A strike: that iteration uses the random rule instead, and a crashed worker is restarted and rebuilt by replay. After 3 strikes the strategy is retired; if its replacement fails its checks, the random built-in takes its place (D36) | The previous strategy is restored (the fallback), with the children the failing one stored, and the iteration is repeated (§10.3) |
| What counts as the strategy's failure | Only its own errors: a failed LLM call or evaluation never counts against it (D36) | Any error before the prompt exists, a failed solution-model call included: a network error can roll back a working strategy. The fallback stays armed for the strategy's whole life (§13.7) |

### A4. When a strategy is replaced

| | my-evox | skydiscover's EvoX |
|---|---|---|
| The test | For each strategy: none of its own last $W$ children set a record (stagnated), or it set none during the run's last $K \cdot W$ iterations (starved) (D25) | For the run: its best score has not risen by more than 0.01 from one pass of the loop to the next, $W$ passes in a row (§8.1) |
| $W$ | 10% of the run's iterations, set by its first session, so that a run extended later keeps it (D42) | `switch_interval`, by default 10% of the iterations |
| $\tau$ | Relative: 1% of the best score's size, at least $10^{-6}$ (D45). The two math problems set 0.01%: their scores are ratios to the best known result, and past 0.99 no record was possible at 1% | Absolute: 0.01, which means 1% only for scores near 1, as the math benchmarks' are (§13.19). On ALE-Bench-Lite's scores, in the thousands to millions, almost any gain counts |
| Many small gains | Each record above $\tau$ keeps the strategy going | Gains of 0.01 or less never reset the counter, however many there are (§13.5) |
| Minimum trial | $W$ children of its own, given first, as its warm-up (D20, D25) | About $W$ passes of the loop |
| What is counted | The strategy's own children, retries included | Passes of the loop, while the budget counts LLM attempts (§13.5) |
| Near the end of the run | No strategy is written once fewer than $n_{\min}$ iterations remain, since it could not be judged: the last one keeps running (D25) | A strategy can be written up to the last iteration |
| If the strategy model does not answer | The run does not start: every model gets a test request first (D39) | The stagnation test always says no, and the initial strategy runs the whole run (§8.1) |

### A5. Scoring strategies

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Formula | $J_s = \frac{w(b_\text{start})}{\sqrt{n_s}} \times$ the sum of the gains of the records its children set; without records, the largest gain among its children, a negative number: how close it came (D24) | $J = (\text{best at the end} - \text{best at the start}) \times w(\text{start}) / \sqrt{W}$ (§8.2) |
| Weight | $w(b) = 1 + \ln(1 + \max(0, b))$, skydiscover's | The same |
| Gains credited | Its own children's records, each against the run's best score just before that child was evaluated | The run's whole gain during the deployment (with one strategy at a time, the same thing) |
| A strategy without records | Ranked by how close its best child came | 0: all such strategies tie |
| Divided by | $\sqrt{n_s}$, its own number of iterations | $\sqrt{W}$, however long it ran (§13.6) |
| Rounding noise | A gain smaller than a billionth of the best score's size is 0, and a record must exceed $\tau$ (D23) | Any gain counts |
| When it is computed | After each of its children, its archive entry updated each time | When the strategy is replaced, or at the end of the run. A strategy whose replacement failed to be written is never scored again (§8.3) |
| skydiscover's score | `strategies.score_clipping: true` clips a score without records to 0, for the ablation (`experiments/score_clipping.yaml`) | — |

### A6. The archive, and what the strategy model revises

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Entries | One per deployed strategy, added at deployment and marked active, updated after each of its children, then marked retired with its reason: stagnated, starved or struck out (D26) | One per deployed strategy, added when it is replaced or at the end of the run (§8.3) |
| What an entry holds | Code, analysis, direction, $J_s$, its champion (the best of its own children), its signals per child, the population statistics at its start and end as numbers and ids, a short vector of normalized statistics (D26, D41) | Code, $J$ and its window's numbers, and two complete statistics snapshots, each with the last 100 solutions' code (§13.12) |
| The strategy to revise | Drawn by rank, $p \propto e^{-\text{rank}/T}$ with $T = 1$: strategies with records ranked by $J_s$, those without after them, newest first. The initial strategy is never drawn once a generated one exists (D27, D28) | Always the highest $J$ (§9.2); the paper says "score-biased selection" |
| Other strategies shown | Up to 2: the one that just ended, with why it ended, then draws by the same weights (D28) | Up to 2, drawn uniformly (§9.2) |
| Strategies that failed their checks | Saved in `strategies.jsonl`, never archive entries; shown only in their own repair conversation (D26) | Saved under `search/iteration_k/`, never archive entries |

### A7. Writing a strategy

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Models | One role, the strategy model, for strategies, repairs and the operator texts; GPT-5 in the experiments (D5) | Two: the meta model (`gpt-5`) writes strategies; the guide model (`gpt-5-mini`) writes the operator texts and three summaries per attempt (§11.3). Both are OpenAI's whatever `--model` says, unless `share_llm: true` (§13.18) |
| Who writes the prompt's texts | The framework, every word: it costs nothing, invents nothing, and can be checked (D30, D31) | The guide model summarizes the problem, the population statistics and the other strategies; the meta model sees only the summaries (§9.4) |
| Problem description | Verbatim | A guide summary of under 100 words, from the description and the evaluator's source |
| Population statistics | skydiscover's, written as numbers, over the run's last $K \cdot W$ iterations, plus the outcomes per change size and the failures by status (D30) | Over the last 100 iterations, those of earlier strategies included (§13.1), then summarized by the guide model |
| Solutions shown | The 5 best, by score, description and results, without code; and the code of the revised strategy's champion (D31) | None, except through the summaries |
| The strategy to revise | Its direction, score, records and near misses, outcomes per change size, champion, how it ended, a summary of its deployment, and its code (D31) | Its $J$, its score change, "ran from iteration k to k (0 iterations)" (§13.1), "focus areas" that compare its $J$ with a solution's score (§13.2), and its code |
| Other past strategies | The same as the strategy to revise, champion code aside | Their $J$ and a guide summary, instead of their code |
| Active strategies | When $K > 1$, shown in a block of their own, with the instruction to complement their directions | — |
| Reply | An analysis (claiming only what the numbers shown support, ending with how the new direction differs from the revised one's), a direction, and the class in full (D31) | The class in full: the reply's first code block |
| How many | One strategy per replacement, up to 3 attempts (D29, D34) | The same |
| Does the run wait? | With $K = 1$, yes, as in EvoX. With $K > 1$, strategies are written in the background while the others run (D22) | Yes, always: between two iterations (§4) |

### A8. Checking and repairing a new strategy

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Where | In a container like the strategy's worker (D32) | In the main process, in a thread with a 3,600 s timeout that cannot stop it (§10.1, §13.9) |
| What is checked | The reply's three parts, the direction within 1,500 characters and the code within 20,000; the code compiles and defines the class with both methods; then a trial on a copy of the real population: the whole history replayed, then `select` called several times, each within its time limit, each answer valid (D32) | The file loads; class names and base classes; construction; `add()` and `sample()` on up to 13 synthetic programs, metrics left unchanged; error strings in metrics; migration from base-class programs; the number of context programs (§10.1) |
| What it misses | A strategy that picks the same parent in every trial call is logged, not rejected (D32) | Speed on a real population, and a strategy that always picks the same program (§13.9). A strategy that reads `EvoxDatabaseConfig`'s fields fails, though it would work when deployed (§13.10) |
| After a failed attempt | The error is sent back in the same conversation: "Your strategy failed: {error}. Reply again in the same format." (D34) | The same prompt again, without the error; the guide summaries are written again (§13.3) |
| When all 3 attempts fail | $K = 1$: the stagnated strategy keeps running until the next attempt. $K > 1$: the slot is filled later (D34) | The current strategy keeps running, and is never scored again (§8.3) |

### A9. Several strategies at once

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Active strategies | Up to $K$, sharing one pool of solutions, each judged and replaced on its own; $K = 1$ by default, EvoX's scheme (D19) | One |
| Scheduling | Strategies in warm-up first, taking turns; after warm-up, round-robin or a discounted UCB bandit (discount 0.9), rewarded by each child's rank among the working solutions (D20) | — |
| Filling slots | One strategy written at a time, and only once no active strategy is in its warm-up, so that each warms up before the next is written (D21) | — |
| A child that ends after its strategy retired | Credited to its strategy (D9) | — |

---

## Part B: the solution level

### B1. Defining a problem

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Files | An initial program, an evaluator folder (skydiscover's container protocol: a `Dockerfile` and an `evaluate.sh` that prints JSON), and a YAML problem file (D3, D45) | An initial program, an evaluator (`evaluator.py` with `evaluate(path)`, or a folder with a `Dockerfile` and `evaluate.sh`), and a YAML config |
| The experiments' problems | skydiscover's benchmarks, unchanged: initial programs, problem descriptions and the evaluators the paper's runs used, the old `evaluate()` ones bridged into containers by skydiscover's own `wrapper.py` (D3) | The originals |
| Problem description | `description` in the problem file | `prompt.system_message` in the config |
| Languages | Python and C++, by file extension; strategies always Python (D2) | Any, set by `language`; strategies Python |
| Evolve blocks | Enforced: the prompt says to change only the code between the markers; the code outside them is put back as the initial program's, and a child whose markers are broken is rejected (D33). C++ keeps skydiscover's `# EVOLVE-BLOCK-START` markers, removed before compiling (D2) | In the benchmarks' programs, but no prompt mentions them and nothing enforces them: a diff may change any line |
| Packages | Listed in the problem file, named in the solution prompt's rules and in the operator texts' prompt (D14) | Named in the operator texts' prompt only (§7.2) |
| The initial program | Must pass the checks and evaluate `ok`, or the run does not start; evaluated up to 3 times until it scores, since ALE-Bench-Lite's programs are timed (D3) | Evaluated once, and added whatever its result |
| Entry functions | Python problems may list them, and a child without them is rejected; C++ problems name none (D2, D33) | None |

### B2. The solution prompt

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Messages | A system message fixed for the run (the role, the problem, how to use the guidance, the rules, the reply format) and a user message per iteration (Appendix A) | The problem description as the system message; the rest in the user message (§5) |
| User message | The direction, the inspirations, the parent, the failed attempts on a retry, then the change to make and the request, last (D38) | The parent's metrics and "focus areas", "Previous Attempts", the context programs, the operator text, the parent's code and feedback, the task (§5) |
| Other solutions | Only those the strategy chose | The strategy's context programs, plus "Previous Attempts": the 3 best of the last 100 solutions, chosen by the prompt builder, not by the strategy (§5) |
| Results shown | Each program's score, description, and the evaluator's metrics and artifacts, each cut to 2,000 characters; the parent's line also gives the run's best score (D38) | The parent's metrics and artifacts; the context programs' scores and code |
| Descriptions | Every reply describes its program for a reader who has never seen another version, and the description is shown wherever the program is (D38) | A summary of the diff (the first line of each change) is kept in the child's metadata |
| Failed attempts | On a retry, each failed attempt's status, error and code, cut as skydiscover cuts them (800 and 1,500 characters) (D35) | On a retry, the attempts that failed so far (§5) |
| Size | 60,000 characters in all; over it, inspirations lose their code, the last ones first (D38) | No limit |
| Hints | None | "Focus areas": the score's trend, and "consider simplifying" for a long parent |

### B3. Edits

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Format | SEARCH/REPLACE diffs, as in the paper's runs; full rewrites a setting (`prompt.edit_format`) (D37) | SEARCH/REPLACE diffs in the benchmarks (`diff_based_generation: true`); full rewrites a setting |
| Matching | Line by line, ignoring the spaces at each line's end, and in C++ those at its start too; the REPLACE text is used as written (D37) | Line by line, exactly; only the end of each SEARCH block is stripped. The first occurrence |
| A SEARCH text not found | The child is rejected unevaluated, with the likely cause: the parent holds it with other indentation, or another solution of the prompt holds it (D38) | The block is skipped silently; the child is refused only when no block matched (`code_utils.py`) |
| Code length | No limit | 60,000 characters (`max_solution_length`) |

### B4. Checks, failures and retries

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Before evaluation | Some code; the evolve blocks intact; the code compiles (Python's parser; for C++, ALE-Bench's compiler command at `-O0`, in a container of its judge image); the entry functions; no duplicate of an evaluated solution (D33) | Diffs found, at least one matched, the length within its limit |
| Duplicates | Rejected before evaluation: a SHA-256 of the code after a language-neutral normalization, compared with every evaluated solution and those being evaluated (D9, D40) | Only a child identical to its parent is refused; other duplicates are evaluated and stored |
| Statuses | `ok`, `rejected`, `failed`, `timeout`, `invalid`, `error` (D33) | Works or fails: a child fails when `validity` is 0 or −1, on a timeout without a `validity`, or with score 0 and an error (§5) |
| Failed children | Stored with their status, credited to their strategy, seen by every strategy's `observe`, counted in the statistics; never parents or inspirations (D35) | Dropped: neither strategies nor the statistics see them (§13.8) |
| Retries | Up to 3 attempts per selection, with the same parent, inspirations, direction and change size, each attempt an iteration. An `error` (the infrastructure's fault) or a failed model call ends the selection (D35) | Up to 3 attempts, each an iteration (§4) |
| Stagnation during retries | Tested once a selection is over, so that a strategy is never replaced in the middle of one (D35) | Tested after each pass of the loop |
| An ALE program the judge does not accept on every case | Keeps the evaluator's score, its failed cases counting 0, where higher is better. Where lower is better (ahc025, ahc027), the evaluator gives it $-2^{63}$, and my-evox makes it `invalid` (D3) | Stored as a working child with the evaluator's score, $-2^{63}$ included, which swamps the population's statistics |

### B5. Evaluation

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Where | One long-lived container per run, from the evaluator folder's image, tagged with a hash of the folder; each child is copied into its `/tmp` and evaluated by `evaluate.sh` (D3) | In the paper's runs, `evaluate(path)` imported into skydiscover's own process and run in a thread: the math problems' top-level `evaluator.py`, and ALE-Bench-Lite's (D3). A folder with a `Dockerfile` and `evaluate.sh` gets one long-lived container per run |
| Isolation | No network; a read-only file system except a 512 MB `/tmp`; 2 GB of memory without swap; 256 processes; no capabilities; user `nobody` (`containers.py`) | None in its process. Its container has none of these limits, the network, and the image's user |
| ALE-Bench-Lite | The evaluator runs in its own Linux container, given the Docker socket, root, the network, and a folder shared at the same path on Docker's machine; ALE-Bench judges each case in containers of its own (D3) | The evaluator runs in skydiscover's process, on the host, and ALE-Bench judges each case in containers of its own |
| Time limit | The problem file's, skydiscover's values (360 s for circle packing, 10,000 s for ALE-Bench-Lite), enforced in the container by `timeout`, which kills the evaluation's processes | The same values. In a thread, `asyncio.wait_for` stops waiting but the evaluation goes on; in a container, the `docker exec` client is stopped, not the evaluation inside |
| Retries of evaluations | None, except the initial program (B1) | An evaluation that raises is retried up to 3 more times (`max_retries`) |
| Leftover containers | Every container is labelled with the run's id, removed when the run stops and at the next start of the same run | The evaluation container is stopped when its evaluator is closed |

### B6. The loop and the budget

| | my-evox | skydiscover's EvoX |
|---|---|---|
| One iteration | One call to the solution model, whatever becomes of its child (D6) | One LLM attempt (§4) |
| The strategy model's calls | Outside the budget | Outside the budget |
| Parallelism | `--workers` threads (default 1), running iterations of one strategy or several at once; the main thread alone touches the store and the files (D8, D9) | None: `max_parallel_iterations` has no effect under EvoX (§4) |
| Stop conditions | The iterations, `--target-score`, `--patience`, a role left without a model, 3 `error`s in a row, Ctrl+C | The iterations, Ctrl+C |
| A failure of the strategy level | A failed strategy-model call is a failed attempt; 3 failures in a row of a model with no alternative stop the run (D39) | Logged and counted; the current strategy stays (§4) |

---

## Part C: the engineering around them

### C1. Models

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Roles | Solution and strategy, each a weighted list of models, each model with its endpoint and key variable (D5) | Solution (`llm.models`), meta and guide (`search.yaml`), each a weighted pool |
| In the experiments | GPT-5 in both roles (`experiments/gpt5.yaml`) | GPT-5 for solutions and strategies, `gpt-5-mini` as guide |
| Parameters | 32,000 tokens per reply and 600 s per call, as skydiscover's benchmarks; OpenAI's reasoning models (GPT-5 among them) get `max_completion_tokens`; no temperature; the provider's default reasoning effort (D5) | The same, plus a temperature of 0.7 for models that are not OpenAI reasoning models |
| Retries of a failed call | The `openai` package's 2 | Its own 3, 5 s apart, each around the `openai` package's 3: up to 16 tries |
| Start-up check | A test request to every model; any failure stops the run; recorded as calls at iteration 0 (D39) | A 1-token probe of the guide and meta pools; a pool that fails silently turns its part of EvoX off (§7.2, §8.1) |
| A model that keeps failing | Dropped after 3 failures in a row when its role has another; otherwise the run stops (D39) | Keeps being drawn |
| Tokens and cost | Every call's tokens and cost, with its role, in `llm_calls.jsonl`; the costs per role and model at the end of the run (D6) | Not recorded |

### C2. Configuration

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Files | One YAML problem file per problem, holding everything about it and its runs (D45); overlays merged over it with `--overlay`, each over the ones before: the experiments' model and the ablations (`experiments/`) | The user's YAML config for the solution level; `search.yaml`, inside the package, for the strategy level |
| Validation | Every value checked when loaded; an unknown key is an error | An unknown key is an error, except under `search.database`, where it is warned of and kept |
| API keys | Named by environment variable, `${VARIABLE}`; a key written in the file is refused | `${VARIABLE}`, or the key itself in the file |
| Command line | `scripts/run.py INITIAL_PROGRAM EVALUATOR_FOLDER --config --iterations --overlay --output --seed --target-score --patience --workers --verbose`, and two `--unsafe-local-*` flags for the tests | `skydiscover optimize PATHS --config --output --iterations --log-level --checkpoint --api-base --model --search --agentic` |

### C3. The run folder, and continuing a run

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Solutions | `programs.jsonl`, appended as each is stored, failed ones included, with the strategy and change size that made it (D41) | `checkpoints/checkpoint_N/`, a complete copy every 10 iterations and at the end |
| Strategies | `strategies.jsonl`, every strategy, rejected ones included, appended again when its status or score changes; `strategies/strategy_NNNN.py`, a readable copy of each | `search/iteration_k/`: the code, `metadata.json`, and each failed attempt with its prompt and reply (§11.1); the initial strategy gets no folder |
| LLM calls | `llm_calls.jsonl`: every call, failed ones included, with its role, messages, reply, tokens, time and cost | The solution prompts, saved with each program (`log_prompts`); the prompts of strategies that passed are not saved |
| The rest | `history.csv` (one row per iteration), `run.json` (id, seed, fingerprints, $W$, warm-up, and each session's command, models and system messages), copies of the problem file and overlays, `operator_texts.json`, `best_program`, `best/` every 10 iterations, `log.txt`, `run.lock` | `logs/`, `best/`, and the best program in each checkpoint |
| Continuing | The same command and `--output`; `--iterations` is a total. The store and the archive are rebuilt, active strategies are rebuilt by replay, the operator texts reused, the scheduler and judges restored: the run goes on as if it had not stopped (D42) | `--checkpoint`: the solutions come back; the strategy level starts again with the initial strategy, an empty archive and new operator texts (§11.2) |
| A changed problem | Detected by fingerprints of its files and settings, and refused; changed models are allowed, with a warning | Not detected |
| Lost on an abrupt stop | The iterations in progress; a cut-off last line is dropped | Everything since the last checkpoint |

### C4. Watching and stopping a run

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Console and log | One line per iteration and per change of strategy; `log.txt` holds every detail; `--verbose` shows them | The `logging` module, to the console and `logs/`; `--log-level` |
| After a run | `scripts/report.py`: the best score against iterations with each deployment marked, and a table of strategies, as the paper's Figure 2 and Tables A7 to A9 (D43). `scripts/summary.py`: several runs' best scores, metrics and costs. `scripts/private_eval.py`: ALE-Bench-Lite's private cases | ALE-Bench-Lite's `private_eval.py` |
| During a run | `report.py` works on a running run | A live monitor, with human feedback, when `monitor.enabled` (off by default) |
| First Ctrl+C | Nothing new starts; the iterations in progress finish and are saved | The loop stops after its current pass; the best program is saved |
| Second Ctrl+C | Stops within seconds, killing the run's containers | `sys.exit` |
| SIGTERM | As a second Ctrl+C (Linux and macOS) | As Ctrl+C |

### C5. Randomness

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Seed | `--seed`, or one drawn and saved in `run.json`; reseeded when the run continues, so that draws go on instead of repeating (D44) | `search.database.random_seed`, unset by default |
| What it controls | The framework's draws (the scheduler, the strategies shown to the strategy model, the models) and each strategy's own generator | The strategies' and the archive's `self.rng`; models are drawn by an unseeded generator |
| Repeatable | The draws, with one worker; not the models' replies | The draws of a seeded strategy; not the models' replies |

### C6. The project

| | my-evox | skydiscover's EvoX |
|---|---|---|
| Code | About 8,800 lines in 35 modules (`src/my_evox/`), plus 400 in `scripts/` | About 3,650 lines of Python in EvoX's own files (§2.1), inside a framework of about 38,000 that also holds AdaEvolve, GEPA, OpenEvolve-native, beam search and others |
| Tests | 451 `unittest` tests in 43 files, among them whole runs with fake models; Docker tests skipped without Docker | 4 files touch EvoX; none runs the co-evolution loop (§2.3) |
| Tools | ruff (lint and format), mypy in strict mode, plain-English docstrings and comments | black, isort, mypy settings, pytest |
| Python | 3.11 or later; Linux and Windows (D46) | 3.10 to 3.13 |
| Documentation | README, the design (D1 to D46 with "As built" notes), the plan, a note on how skydiscover implements EvoX, and this file | READMEs, and the paper |

---

## Part D: what exists in only one of them

### Only in my-evox

- A direction written with each strategy and shown to the solution model, and the settings to turn it
  off or freeze it (A2).
- Several strategies active at once, scheduled by round-robin or a bandit, written in the background
  (A7, A9).
- A strategy score made of the strategy's own records, measured against the best of each child's
  moment, with near misses ranking strategies without records (A5).
- Stagnation judged per strategy on its own children, with a relative threshold, and starvation (A4).
- Strategies that cannot touch the solutions, run in containers with time limits, and strikes
  instead of rolling back (A1, A3).
- A trial of each new strategy on a copy of the real population, and repair with its error shown
  (A8).
- A strategy prompt written entirely by the framework: numbers instead of summaries, the champion's
  code, an analysis required of the strategy model (A7).
- The strategy to revise drawn by rank, the initial strategy excluded (A6).
- Failed children stored and visible to strategies, with six statuses (B4).
- Enforced evolve blocks, duplicates rejected before evaluation, C++ compiled before evaluation
  (B1, B4).
- Evaluations isolated in containers, with hard time limits (B5).
- Iterations in parallel; target-score and patience stops (B6).
- Token and cost accounting; a test request to every model; failing models dropped (C1).
- Complete continuation of a run, and refusal of a changed problem (C3).
- Overlays for experiments; a report, a summary across runs (C2, C4).

### Only in skydiscover's EvoX

- A second, cheaper model for summaries and operator texts (A7).
- A multiobjective mode, with a Pareto front (A1, §11.4).
- A "Previous Attempts" block chosen by the prompt builder, and "focus areas" hints (B2).
- A limit on a solution's length (B3).
- Retries of evaluations that raise (B5).
- A live monitor with human feedback (C4).
- Any language for solutions, and the framework's other search methods beside EvoX (B1, C6).

---

## Part E: weak spots

### skydiscover's, and how my-evox answers them

evox-in-code.md lists 21 weak spots (§13). How each is answered:

| § | Weak spot | In my-evox |
|---|---|---|
| 13.1 | The window's length is lost: prompts say every strategy ran 0 iterations, statistics are never cut to a window | Statistics cut to the run's last $K \cdot W$ iterations, or to the strategy's own children; deployments shown with their iterations (D30, D31) |
| 13.2 | Meaningless "focus areas" | No hints at all (D38) |
| 13.3 | Blind retries of a failed strategy | Repair with the error shown (D34) |
| 13.4 | Empty operators when the guide model fails | The run stops (D14) |
| 13.5 | Small gains count as stagnation | A window over the strategy's own children (D25) |
| 13.6 | $J$ ignores how long a strategy ran | Divided by $\sqrt{n_s}$ (D24) |
| 13.7 | The fallback fires on LLM errors | Only the strategy's own errors are strikes (D36) |
| 13.8 | Failures are invisible | Failed children are stored and seen (D35) |
| 13.9 | Strategy code unsandboxed, without time limits; tests on synthetic programs | Containers, time limits, a trial on the real population (D10, D32) |
| 13.10 | Validation and deployment configs differ | Strategies get no config; the trial is the deployment's replay (D32) |
| 13.11 | A dead "gap to SOTA" line | Not copied |
| 13.12 | Bulky records | Change sizes by name; statistics saved as numbers and ids (D41) |
| 13.13 | No resume of the strategy level | Complete continuation (D42) |
| 13.14 | Two thresholds, 0.10 and 0.01 | One $\tau$ (D25) |
| 13.15 | Inconsistent summary instructions | No summaries (D31) |
| 13.16 | Documentation drift | — |
| 13.17 | No parallel iterations | `--workers` (D9) |
| 13.18 | The strategy models ignore `--model` | Both roles in the problem file (D5) |
| 13.19 | An absolute threshold | A relative one (D25) |
| 13.20 | Strategies cannot forget | The framework keeps the solutions; a strategy keeps in its own state whatever it wants (D11) |
| 13.21 | A self-contradicting refinement text | Kept verbatim, for comparability (D14); the direction carries what to pursue |

Found while writing this comparison, beyond §13:

1. **SEARCH blocks that match nothing are skipped silently**, and lines are matched exactly, spaces at
   their ends included: a fifth of the lines of ALE-Agent's programs end with spaces, which models
   rarely copy. A change can thus be applied in part, and the child evaluated as if whole (B3).
2. **An ALE program not accepted on every case scores $-2^{63}$** where lower is better, and is stored
   as a working child: it enters the population, its statistics and the strategies' choices (B4).
3. **Evaluation time limits do not stop evaluations**: in a thread, the evaluation goes on after the
   run stops waiting for it; in a container, only the `docker exec` client is stopped (B5).
4. **Retries multiply**: skydiscover's own 3 retries, each around the `openai` package's 3, make up
   to 16 tries of one call (C1).
5. **The evaluator runs with the network and every file of the host** in the paper's runs, and its
   container, when there is one, has the network and no limits (B5).

### my-evox's own

1. **Strategies deployed at different moments are not compared fairly**: gains get harder as the best
   score rises, and $w(b_\text{start})$ grows too slowly to make up for it. The paper's $J$ has the
   same limit; keeping the initial strategy out of the parent draw removes the worst case (D24, D27).
2. **ALE-Bench-Lite's scores are noisy**: ALE-Agent's ahc025 program scored from −2.75 to −4.72 million
   on its public cases, while a record needs a gain of 1%, so records there partly reflect luck. Kept
   as the paper does: one evaluation per child, no averaging.
3. **ALE-Bench-Lite's scores depend on the machine**: its programs run against wall-clock limits, and
   on the machine of Phase 7 three of the ten initial programs exceed theirs (D3).
4. **C++ duplicates can slip through**: the fingerprint's normalization does not recognize raw string
   literals (D40).
5. **A strategy that always picks the same parent passes its checks**: the trial cannot tell it from
   one that would rightly repeat itself, since no child arrives between its calls (D32).
6. **A run repeats exactly only with one worker** and deterministic models (D44).
