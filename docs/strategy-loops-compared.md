# The strategy loop: skydiscover's EvoX and my-evox

The strategy loop is EvoX's outer loop, its meta-evolution. It watches the solution loop, decides
when the active search strategy has stopped helping, scores it, and has the strategy model write a
new one from the earlier strategies and the state of the population. The new strategy is checked
and takes the old one's place; the solutions carry over. This file follows that loop in each
implementation: under what conditions a strategy is replaced, how the replacement is written,
checked and deployed, and what happens when that fails. How a strategy chooses each iteration is in
[solution-loops-compared.md](solution-loops-compared.md); the differences in brief are in
[differences.md](differences.md).

Part A is skydiscover's EvoX at `0d932b6`, Part B my-evox at `42c551d`, with one strategy active at
a time ($K = 1$), EvoX's scheme. Each part describes the loop, then follows an example through it.

**The example.** Circle packing, in my-evox's Milestone 5 run (`runs/m5_circle_packing`, not in the
repository): 50 iterations, Claude Haiku 5.5 in both roles, 3 workers, $W = 5$. Part B follows the
replacement of strategy 2 by strategy 3 after iteration 39, from the run's files. skydiscover was
never run: Part A puts the same run's best scores, iteration by iteration, through skydiscover's
stagnation test and strategy score, computed with its formulas, and follows its code from there by
hand. A score is circle packing's `combined_score`: the sum of the radii divided by 2.635,
AlphaEvolve's result. In the prompts shown, code is replaced by `[... N lines of code ...]` and
long lines are cut with `...`.

---

## Part A: skydiscover's EvoX

### A1. The pipeline

`CoEvolutionController` (`controller.py`) runs both loops in one process. Its strategy level, around
the solution loop's passes:

```text
start of the run
  probe the guide and meta models (one token each); remember which answered
  open the scoring window at the best score (the initial program's)
  the guide model writes the operator texts, once (DIVERGE_LABEL, REFINE_LABEL)

after every pass of the solution loop, except the last
  1. test      the best score rose by more than 0.01 since the last pass? count = 0
               else count += 1. count reaches W? count = 0, and go on
  2. score     the outgoing strategy: S₀ the first time, added to the archive H as its first
               entry; afterwards the pending strategy, scored over its window and added to H
  3. reset     the scoring window, at the best score now
  4. write     one iteration of a second controller: H.sample() gives the best strategy and
               0 to 2 others; the guide model writes three summaries; the meta model writes the
               class; the validator tests it. Up to 3 attempts, each with the same prompt
  5. deploy    load the class; replay every solution through its add(); keep the old
               strategy as a fallback; the new one is pending, its window opened now
  on failure   log it, and keep the current strategy, which is no longer pending

at the end of the run: score the pending strategy and add it to H
```

### A2. When a strategy is replaced

`_should_evolve_search` (`controller.py:252`) runs after every pass of the solution loop, a pass
being one choice of the strategy with its 1 to 3 attempts:

```text
current = the best score
if the last pass's best is unknown:     count = 0
elif current - last > 0.01:             count = 0
else:                                   count += 1
last = current
if count >= W:                          count = 0; replace the strategy
```

- **$W$** is `switch_interval`, by default 10% of the iterations: 5 in a run of 50.
- **The threshold is absolute**, 0.01. It means 1% only for scores near 1, as the math benchmarks'
  are; with scores in the millions, as on ALE-Bench-Lite, almost any gain resets the count.
- **Consecutive passes are compared**: many small gains, each 0.01 or less, never reset the count.
- **The count belongs to the run**, not to a strategy: it is reset when the test fires, so a new
  strategy, or the old one after a failed replacement, gets $W$ more passes.
- **It counts passes**, while the budget counts attempts: a pass of 3 attempts counts once.
- **It never fires** if the meta model did not answer the probe at the start: the initial strategy
  then runs the whole run.
- **It can fire at any iteration** but the last, even when too few remain for the new strategy to
  run $W$ passes.

### A3. Scoring the outgoing strategy

- **The window** (`LogWindowScorer`, `search_scorer.py`) holds a start score and the best score
  after every attempt. It is opened at the start of the run, before each strategy is written, and
  again when one is deployed.
- **The score**:

  $$J = \frac{\left(\max(\text{start}, \text{recorded bests}) - \text{start}\right) \cdot
  \left(1 + \ln(1 + \max(0, \text{start}))\right)}{\sqrt{W}}$$

  divided by $\sqrt{W}$ however long the strategy ran, and 0 when the best did not rise.
- **The initial strategy**, S₀, is scored at the first replacement, over the window opened at the
  start of the run, wrapped as a strategy record with the population statistics at the start and
  now, and added to the archive H as its first entry (`_initialize_first_search_program`, `:307`).
- **A deployed strategy** is *pending*: it is scored at the next replacement, before its successor
  is written, or at the end of the run (`_finalize_pending_search`, `:288`). Its record gets $J$,
  the window's start and end scores, the statistics at the end, and joins H.
- **Strategies that never enter H**: one that failed its tests, one rolled back by the fallback,
  and one whose replacement failed to be written. That last one keeps running, but is no longer
  pending, so the rest of its run is never scored.

### A4. Writing the new strategy

`_generate_and_validate_search_algorithm` (`:412`) gathers the window's facts (where the new
strategy starts, the run's iterations, $W$, the threshold), the problem description, the
evaluator's path, and the solution database's statistics. Then it runs one iteration of a second
`DiscoveryController`, whose "solutions" are strategies, with its own config, `search.yaml`:

- **The strategy to revise and the others** (`SearchStrategyDatabase.sample`,
  `search_strategy_db.py:37`): the parent is always the strategy with the highest $J$. The others
  are `min(2, |H|)` strategies drawn uniformly from all of H, the parent removed if drawn: 0 to 2.
- **The prompt** (`EvoxContextBuilder`, `context_builder/evox/builder.py:136`):
  - **System message**: `evox_search_sys_prompt.txt`, 171 lines: the role, the formula of $J$, the
    contract of the two classes, the operator labels and when to use them, design ideas, rules.
  - **User message** (`search_evolution_user_message.txt`): a summary of the problem, under 100
    words, by the guide model, from the problem description and the evaluator's source; the window
    the new strategy will run in; a summary of the population statistics by the guide model, from
    the last 100 iterations; the strategy to revise, with "Focus areas", its $J$, the iterations it
    ran, the best score at its start and end, and its code; the other strategies, each with its $J$
    and a summary by the guide model instead of its code; the task.
  - The three guide calls run at once; one that fails leaves its slot empty.
- **The meta model** writes the strategy: its reply's first code block is the new file.
- **The validator** (`search_strategy_evaluator.py`), run in a thread of skydiscover's process with
  a 3,600 s timeout, tests the file on up to 13 synthetic programs: it loads and defines both
  classes, `add()` keeps every program with its metrics unchanged, `sample()` returns one parent and
  at most `num_context_programs` context programs from the database, error strings and base-class
  programs do not break it.
- **Up to 3 attempts.** A failed one is followed by the same prompt: the error is not shown, and the
  guide summaries are written again.

### A5. Deploying: the hot swap

`_switch_to_new_search_algorithm` (`:482`):

1. The code is written to a temporary file and imported; the run's config builds the new database.
2. The operator texts are assigned to it, as `DIVERGE_LABEL` and `REFINE_LABEL`.
3. Every solution, in order of the iteration that found it, is converted to the new program class
   and passed to the new `add()`: the new strategy rebuilds its state from the whole history.
4. `add()` is wrapped so that the best program is always updated after it.
5. The old database and its code are kept as the fallback, and the new database becomes the run's.

An exception at any step is a failed deployment, and the old strategy stays. Once deployed, the new
strategy is pending, its window opened at this iteration.

**The fallback.** From deployment until it is used, the old strategy is kept. When a pass fails
before its prompt exists (the new `sample()` raises, but also the solution model's call fails), or
the new `add()` raises, the old strategy comes back with the solutions the new one stored, the new
one is dropped without a score, and the pass runs again.

**Files** (`coevolve_logging.py`): `search/iteration_k/` holds each strategy's `code.py` and
`metadata.json`, written with `pending_score: true` and completed when it is scored; a failed
generation's attempts, with their prompts and replies; and `labels.yaml`, the operator texts, in
`iteration_1/` only.

### A6. The example

**The test.** Take each of the run's iterations as one pass, with its best score as in my-evox's
run, and $W = 5$:

| Iteration | Child's score | Best | Rise | Count |
|---|---|---|---|---|
| 1 | 0.787136 | 0.787136 | +0.422900 | 0 (first pass) |
| 2 | rejected | 0.787136 | 0 | 1 |
| 3 | 0.364237 | 0.787136 | 0 | 2 |
| 4 | 0.948767 | 0.948767 | +0.161630 | 0 |
| 5 to 7 | 0.813213 to 0.812706 | 0.948767 | 0 | 1, 2, 3 |
| 8 | 0.981968 | 0.981968 | +0.033202 | 0 |
| 9 | rejected | 0.981968 | 0 | 1 |
| 10 | 0.993617 | 0.993617 | +0.011648 | 0 |
| 11 | rejected | 0.993617 | 0 | 1 |
| 12 | 0.998070 | 0.998070 | +0.004453 | 2 |
| 13 | 0.997326 | 0.998070 | 0 | 3 |
| 14 | 0.998188 | 0.998188 | +0.000118 | 4 |
| 15 | 0.993617 | 0.998188 | 0 | 5: **replace** |

After iteration 10 the best was 0.993617, and the score cannot exceed about 1.0003 (the best known
sum of radii, 2.6359, over 2.635): no later rise can be above 0.01. So from then on, the test
replaces every strategy after exactly 5 passes, whatever it does: after iterations 15, 20, 25, 30,
35, 40 and 45. Seven strategies are written in a run of 50 iterations.

**After iteration 15: scoring S₀.** H is empty, so S₀ is scored over the window opened at the start
of the run, from the initial program's 0.364237 to 0.998188:

$$J_{S_0} = \frac{(0.998188 - 0.364237)(1 + \ln 1.364237)}{\sqrt{5}} = \frac{0.633951 \times 1.310595}{2.236068} = 0.3716$$

S₀ joins H, and the window is opened again at 0.998188.

**Writing S₁.** H holds S₀ only: it is the strategy to revise, with no other. The guide model writes
two summaries, of the problem and of the population (there is no other strategy to summarize), and
the prompt reads:

````text
[system] evox_search_sys_prompt.txt, the same for every strategy:
You are an expert coder evolving a search algorithm for program optimization.
Your task is to improve the EvolvedProgramDatabase class, which implements a search algorithm ...
...
    Search Algorithm Score = ((best_score - initial_score) * (1 + log(1 + initial_score))) / sqrt(iterations)
...

[user]
# DOWNSTREAM PROBLEM CONTEXT
Your search algorithm evolves solutions for the downstream problem. Use this to inform your search strategy.

**Task:** ... **Scoring:** combined_score = ... **Goal:** ...      <- the guide model's summary

---------------------------

# Search Algorithm Information

## Your Algorithm's Search Window
- Your newly designed search algorithm will start at iteration 15 out of 50. It will run for at least 5 iterations (potentially more if improving), but will be cut to just 5 iterations if it fails to improve the solution score by more than 0.0100.
- If your algorithm fails to improve the solution score by more than 0.0100 during this window, it will be replaced.
- Goal: Design a better search strategy (e.g. how to select and manage solution programs) to improve the downstream solution score.
- NOTE: Exactly one program is generated per iteration. Keep the population size in mind when designing your search algorithm.

## Solution Population Statistics
This describes the current state of the solution database your algorithm will work with.

📊 **State:** ...                                                     <- the guide model's summary
**Key Numbers:** ...
**Patterns Observed:** ...

# What You Are Writing

## Current Search Program

### Metrics
Focus areas:
- Search algorithm score declined: 0.9936 → 0.3716. Consider revising.     <- J against the latest
- Consider simplifying - solution length exceeds 500 characters               solution's score

Search Algorithm Score = 0.3716
This search algorithm ran from iteration 0 to 0 (0 iterations)              <- the window's length
This search algorithm changed the downstream solution combined_score by: 0.3642 -> 0.9982 (+0.6340)

### Solution
```python
[... the 89 lines of initial_search_strategy.py ...]
```

---------------------------
# Task

Rewrite the program to improve search algorithm score based on the population state.
...
Keep things SIMPLE.

IMPORTANT: Make sure your rewritten program maintains the same inputs and outputs
as the original program, but with improved internal implementation.

```python
# Your rewritten search algorithm here
```
````

Two lines mislead the meta model. "Declined" compares S₀'s $J$ with the score of the latest
solution, iteration 15's 0.993617. And "0 iterations": the scorer stores the window's length as
`search_horizon`, while the prompt reads `search_window_horizon`, which nothing sets.

The meta model's file passes the validator (or a repeat of the same prompt does), is loaded, and
receives every solution through its `add()`. S₁ is pending, its window opened at 0.998188.

**After iteration 20: scoring S₁ and writing S₂.** The test fires again. S₁ is scored over its
window: even had it reached the ceiling, its $J$ would be at most

$$\frac{(1.0003 - 0.998188)(1 + \ln 1.998188)}{\sqrt{5}} = 0.0016$$

and it joins H. Now H holds S₀ (0.3716) and S₁ (0.0016 at most): the strategy to revise is S₀
again, the highest $J$; the other is drawn from both, S₀ removed, so S₁ is shown, by its $J$ and a
guide summary instead of its code.

**And so on.** No later strategy can come near 0.3716: from a best of 0.998188, about 0.002 is
left to gain. So
every strategy written in this run, the seventh included, revises S₀, the random strategy, and each
is replaced after 5 passes, whatever it achieves. The last, written after iteration 45, runs to the
end; it is scored then and added to H.

---

## Part B: my-evox

### B1. The pipeline

With one strategy active ($K = 1$), as `Run` in `src/my_evox/loop.py` runs it:

```text
start of the run
  every model gets a test request; one that fails stops the run
  the strategy model writes the operator texts' examples; a failure stops the run
  the initial strategy (random) is deployed: archive entry 0, its judge opened at the
  initial program's score

after every child, rejected ones included
  its strategy's judge records the child's gain g = s - b over the best b of its moment:
  a record if g > tau. The strategy's score J is recomputed and its archive entry updated

after every selection (a working child, an error, a failed call, or the third attempt)
  1. judge     struck out (3 strikes)? stagnated (a trial of W children, none of its last W a
               record)? Not when fewer than n_min iterations are left to start
  2. write     the run waits. The archive draws the strategy to revise and up to 2 others;
               the prompt is written by the framework; the strategy model replies with an
               analysis, a direction and the class; the checks run in a container: lengths,
               loading, the whole history replayed, 5 trial selections. A failed attempt is
               sent back with its error, 3 attempts in all
  3. deploy    the old strategy retired with its reason, its worker closed; the new one in its
               slot, its judge opened at the best score now, entered in the archive as active
  on failure   the old strategy keeps running for another trial of W children
               (a struck-out one gives way to the random built-in)
```

With $K > 1$ the same steps run per strategy, but a retired strategy leaves its slot at once, and
its replacement is written in the background while the others keep choosing iterations.

### B2. When a strategy is replaced

`Run.judge_active` (`loop.py:806`), once each selection is over, so that a strategy is never
replaced in the middle of its own selection:

- **Stagnated** (`Judge.stagnated`, `judge.py:184`): the strategy has had a trial of $W$ children
  of its own, and none of its last $W$ children set a record. A record is a gain above
  $\tau = \max(\tau_\text{rel} \cdot |b|, \tau_\text{floor})$ over the best score $b$ just before the
  child, here 0.01% of it, since 1% was out of reach near 1 (Milestone 4). A gain within rounding
  noise of the best is 0.
- **Struck out**: its code failed 3 times while it ran (a `select` or `observe` that raised, ran
  over its time limit, or gave an invalid answer). Each failure had the random rule choose instead.
- **Starved**, with $K > 1$ only: it set no record during the run's last $K \cdot W$ iterations.
- **Not too late**: when fewer iterations are left to start than a new strategy's warm-up
  ($n_\min = W$), none is written, since it could never be judged. A stagnated strategy runs to the
  end; a struck-out one gives way to the random built-in.
- **$W$** is 10% of the run's iterations, set by its first session: 5 here.
- **What counts** is the strategy's own children, one per iteration, failed ones included. The
  strategy sees the count itself: `view.strategy.children_until_retired`.

### B3. Scoring strategies

`Judge.strategy_score` (`judge.py:145`), after every child of the strategy:

$$J_s = \frac{1 + \ln(1 + \max(0, b_\text{start}))}{\sqrt{n_s}} \times
\begin{cases}
\sum g_i \text{ over its records} & \text{if it set any,} \\
\max g_i & \text{otherwise: negative, how close it came,}
\end{cases}$$

where $b_\text{start}$ is the best score when it was deployed and $n_s$ its number of iterations.
Its archive entry is updated after each child: $J_s$, its champion (the best of its own children),
each child's gain and whether it set a record, and the history of its score.

### B4. Choosing what to revise

`Archive.draw_origins` (`archive.py:56`):

1. **The candidates**, ranked: the strategies that set a record, by $J_s$, best first; then those
   that set none, newest first, since their $J_s$ is only how close they came. The built-ins,
   numbered 0, are left out once a generated strategy is an entry: the initial strategy ran while
   gains were cheapest, and would outrank every later one.
2. **The strategy to revise** is drawn with probability proportional to $e^{-\text{rank}/T}$,
   $T = 1$.
3. **The others shown**, up to 2: the strategy that just ended, with why, if it is not the one to
   revise; then draws by the same weights among the rest.

### B5. The prompt

`strategy_prompt.build` (`strategy_prompt.py`), Appendix B of the design. Every word is written by
the framework: no other model summarizes anything.

- **System message**, the same for the whole run: the role; how the search works (one strategy at
  a time, $W$, $\tau$, the strikes, what the solution model sees, the three change-size texts in
  full); how strategies are scored, $J_s$ in words; what to write (an analysis, a direction of at
  most 1,500 characters, and the class, with every field of the view it reads); the constraints
  (standard library only, 20,000 characters, 5 s per `select`); the reply format.
- **User message**:
  1. `# Problem`: the problem description, verbatim, and "Higher scores are better."
  2. `# The run so far`: the iteration, the best score, every record (its iteration, score, gain
     and strategy), the solutions by status.
  3. `# Population statistics`: the whole population's numbers, then those of the run's last
     $K \cdot W$ iterations: the execution trace (each iteration's strategy, change size, parent,
     inspirations and outcome), the scores, the parents reused, the outcomes per change size, the
     failures by status.
  4. `# Best solutions`: the 5 best, by score, description and results, without code.
  5. `# Active strategies`, with $K > 1$ only.
  6. `# Strategy to revise`: its direction; its score, iterations and how it ended; its records and
     near misses; its outcomes per change size; its champion's score and description; a summary of
     its deployment; its champion's code; its own code.
  7. `# Other past strategies`: the same, without the champion's code.
  8. `# Task`.

### B6. Checking and repairing

`Writer.write` (`writing.py:105`), for each of up to 3 attempts:

1. **The call**: a strategy model drawn with a generator seeded from the run's seed and the
   strategy's number. A failed call is a failed attempt, followed by the same request.
2. **The reply**: an `<ANALYSIS>`, a `<DIRECTION>` within its 1,500 characters, and a Python block
   within 20,000 characters.
3. **The trial**, in a Docker container like the one it will run in: the class loads and has its
   methods; every solution so far is replayed through `observe`, within 60 s; then `select` is
   asked 5 times, from the view of the next iteration, each answer within 5 s and valid. A strategy
   that picks the same parent all 5 times is logged, not rejected.
4. **A failure** is sent back in the same conversation: "Your strategy failed: {error}. Reply again
   in the same format."

Every attempt is saved in `strategies.jsonl`, failed ones with their error, and every call in
`llm_calls.jsonl`.

### B7. Deploying

`Run.replace_strategy` and `Run.deploy` (`loop.py:1312`, `:1444`):

1. The old strategy's archive entry is marked retired, with its reason, and its worker is closed.
2. The new strategy takes its slot. Its worker is the one its trial ran in, already holding every
   solution: with $K = 1$ the run waited, so nothing was stored meanwhile.
3. A new judge opens at the best score now, $b_\text{start}$; the strikes are 0; the deployment
   starts at the next iteration. The archive gets the new entry, marked active, with the population's
   state vector of that moment.

Children of the old strategy still being made finish afterwards. They are credited to it and update
its entry, without moving the end of its deployment. The new strategy observes them like any child.

When every attempt fails, a stagnated strategy keeps running for another trial of $W$ children,
judged again only after them; a struck-out one gives way to the random built-in, deployed as a new
strategy.

### B8. The example

**The state.** Strategy 2 was deployed after strategy 1 stagnated, its first iteration 34, when the
best score was 0.998517. Its direction began "Explore a structurally different basin from the
current best", and its children fell well below the best:

| Iteration | Change | Score | Gain over the best of its moment | Record |
|---|---|---|---|---|
| 34 | diverge | 0.992072 | −0.006446 | no |
| 35 | diverge | 0.990126 | −0.008392 | no |
| 36 | diverge | 0.984930 | −0.013587 | no |
| 38 | refine | 0.990254 | −0.008264 | no |
| 39 | diverge | 0.992542 | −0.005975 | no |

Its score, with no record, is its closest approach:

$$J_2 = \frac{1 + \ln 1.998517}{\sqrt{5}} \times (-0.005975) = -0.004522$$

**1. The test.** Iteration 39's child works, so its selection is over, and strategy 2 is judged. Its
trial of 5 children is complete and none set a record: it stagnated. 40 iterations have started, so
10 are left, more than the 5 a new strategy needs:

```text
strategy 2 stagnated: none of its last 5 children set a record (J = -0.004522); writing a new strategy
```

With $K = 1$ the run now waits: no new iteration starts. Iterations 37 and 40, chosen by strategy 2
and still being made on the other workers, go on.

**2. The strategies to show.** The archive holds strategies 0 (the initial one), 1 and 2. Strategy
0 is left out. Strategy 1 set a record (+0.000249, at iteration 27), so it ranks first, with weight
$e^0 = 1$; strategy 2 set none, and ranks second, with weight $e^{-1} = 0.37$. The draw, a 27%
chance, chose strategy 2 as the strategy to revise. It is also the strategy that just ended, so the
other shown is drawn from the rest: strategy 1.

**3. The prompt.** The system message (9,242 characters), in part:

```text
You design search strategies for an evolutionary system that improves solutions to a problem.
...
# How the search works
- Each iteration, the active strategy picks a parent, inspirations and a change size; the
  solution LLM writes one child from them; the child is evaluated and stored.
- One strategy is active at a time, and every solution of the run is in one pool.
- A new strategy is judged once it has 5 children. It is replaced when none of its last
  5 children sets a record: a new best score, above the best before it by more than
  0.01% of that best score's size (and by more than 1e-06). A new best by
  less is not a record. It is replaced too when its code fails 3 times while it
  runs.
...
# How strategies are scored
Your score is the sum of the gains of the records your children set, each gain measured
against the run's best score at the moment the child was made. If you set no record, it is
the gain of your best child instead: negative or near 0, how close you came. ...
```

The user message (32,789 characters):

````text
# Problem
You are an expert mathematician specializing in circle packing problems and computational geometry. ...
Higher scores are better.

# The run so far
Iteration 40 of 50. Best score: 0.998517.
Records: iteration 1, 0.787136 (+0.422900), strategy 0; iteration 4, 0.948767 (+0.135554), strategy 0; ...
Solutions: 39 (35 ok, 4 rejected)

# Population statistics
- Population size: 39
- Scores: best 0.998517, 75th percentile 0.998229, median 0.993617, 25th percentile 0.987528, worst 0.364237
...
The run's last 5 iterations:
- Execution trace:
  - Iteration 36, strategy 2, diverge: parent 0.998070, inspirations 0.998517, 0.364237, 0.998269, 0.813213 -> 0.984930, below its parent
  - Iteration 38, strategy 2, refine: parent 0.998188, inspirations 0.998517, 0.787136, 0.992072, 0.998269 -> 0.990254, below its parent
  - Iteration 39, strategy 2, diverge: parent 0.998188, inspirations 0.998070, 0.998269, 0.998517, 0.998188 -> 0.992542, below its parent
- Children's scores, in order: 0.984930, 0.990254, 0.992542
- Their parents' scores: 0.998070, 0.998188, 0.998188
- Iterations since the last record: 13
- Most reused parent: 67% of them, score 0.998188, rank 10; most reused inspiration: 100% of them, score 0.998517, rank 1
- Outcomes per change size: free: none; refine: children 1, mean rank 25.0, records 0; diverge: children 2, mean rank 25.0, records 0
- Failures: none

# Best solutions
- 0.998517: The program places 26 centres in staggered row layouts, with and without seeded jitter. ...
  Results: sum_radii 2.63109; target_ratio 0.998517; validity 1; eval_time 36.3836
...                                                                <- 5 in all, without code

# Strategy to revise
Direction: Explore a structurally different basin from the current best. ...
Score: -0.004522; iterations: 5; ended: stagnated
Records: none; near misses: -0.005975 (-0.60%), -0.006446 (-0.65%), -0.008264 (-0.83%)
Outcomes per change size: free: none; refine: children 1, mean rank 25.0, records 0; diverge: children 4, mean rank 25.0, records 0
Champion: score 0.992542; The constructor now starts from new layout families rather than only staggered rows: ...
Deployment: iterations 34 to 39, 5 children (5 ok), records 0; the run's best score went from 0.998517 to 0.998517
```python
[... the champion's 545 lines of code ...]
```
```python
[... strategy 2's 62 lines of code ...]
```

# Other past strategies

## Strategy 1
Direction: Keep the working pipeline: staggered or jittered row/grid starts, an LP for the optimal radii of fixed centres, ...
Score: 0.000121; iterations: 12; ended: stagnated
Records: +0.000249 (+0.02%); near misses: +0.000081 (+0.01%), +0.000000 (+0.00%), +0.000000 (+0.00%)
Outcomes per change size: free: children 4, mean rank 6.7, records 0; refine: children 2, mean rank 7.0, records 0; diverge: children 6, mean rank 6.8, records 1
Champion: score 0.998517, a new best for the run; The program places 26 centres in staggered row layouts, ...
Deployment: iterations 23 to 33, 12 children (11 ok, 1 rejected), records 1; the run's best score went from 0.998269 to 0.998517
```python
[... strategy 1's 56 lines of code ...]
```

# Task
Analyse the run, then write a new direction and the class that serves it.
````

The execution trace shows 3 of the last 5 iterations: 37 and 40 were not finished. Strategy 1's
deployment line has a mistake: it began at iteration 22, when the best was 0.998188. With several
workers, children finish out of order, and the summary took the first child to finish (iteration
23's) as its start. It now takes the lowest iteration, and would say "iterations 22 to 33" and
"from 0.998188".

**4. The reply** came in 13.5 s: 16,746 tokens in, 3,023 out, $0.0032. Its analysis, in part:

```text
The run has plateaued at 0.998517. Eight records were set, but only one after iteration 14, and the
last 13 iterations produced no record. ... The strategy I am revising (strategy 2) went 0 for 5: its
new families (4,5,4,5,4,4 rows, a 12+14 ring, heavy jitter) and its large-perturbation starts
produced children at 0.985 to 0.992, all below their parents. ...
My direction differs from the revised strategy's direction. That one pushed new families and large
perturbations, which failed. This one stays inside the proven staggered-row basin, uses small
perturbations and a stronger polish, and lets a few lower-tier layouts stay in play as secondary
bases.
```

Then its direction, "Stay in the proven staggered-row basin of the best layouts (scores 0.998188 to
0.998517). ...", and a class of 62 lines, whose `select` is in
[solution-loops-compared.md](solution-loops-compared.md), Part B.

**5. The checks** passed at the first attempt: within the length limits, the class loaded in its
container, the 39 solutions were replayed through its `observe`, and its 5 trial selections were
valid and in time:

```text
strategy 3 passed its checks: 39 solutions replayed, 5 selections in its trial
```

**6. The deployment.** Strategy 2 was retired as stagnated and its worker closed. Strategy 3 took its
slot, its judge opened at 0.998517, its first iteration 41:

```text
strategy 3 deployed; its direction: Stay in the proven staggered-row basin of the best layouts (scores 0.998188 to 0.998517). ...
```

No iteration started for about 15 s, from 21:49:16 to 21:49:31, while the other two workers kept
going. Iterations
37 and 40 then finished, at 0.989222 and 0.984930. They were credited to strategy 2, whose final
score, over 7 children, became $-0.003822$; strategy 3 observed them.

**7. The end of the run.** Strategy 3 chose iterations 41 to 50 and set no record: its best children
equalled the best score, 0.998517. By the time it had its trial of 5 children, fewer than 5
iterations were left to start, so it could not be replaced, and it was still active when the run
ended. Under skydiscover's test, in Part A, a strategy written at this point would have been
replaced after 5 passes, at iteration 45.

### B9. What differs from Part A, step by step

| Step | skydiscover's EvoX (Part A) | my-evox (Part B) |
|---|---|---|
| What is watched | The run's best score, from one pass to the next | Each strategy's own children, each against the best of its moment |
| Threshold | 0.01, absolute | A share of the best score: 1% by default, 0.01% on the math problems |
| Many small gains | Replaced anyway | Each record keeps the strategy going |
| When it fires | After $W$ passes without a rise above 0.01 | After $W$ children of its own, none a record; or 3 strikes |
| Near the end | Can fire at any iteration but the last | Not when a new strategy could not be judged |
| Score | The run's gain over the window, over $\sqrt{W}$; 0 without a gain | Its own records, or its closest approach, over $\sqrt{n_s}$ |
| When it is scored | When it is replaced, or at the end | After each of its children |
| Strategy to revise | The highest $J$: in the example, S₀ every time | Drawn by rank, S₀ left out: in the example, strategy 2 (27%) |
| Others shown | 0 to 2, drawn uniformly | The one that just ended, then draws by rank |
| Prompt | Guide-model summaries; the others without code | Numbers written by the framework; code of every strategy shown and the champion's |
| Reply | A class | An analysis, a direction and a class |
| Checks | Synthetic tests in skydiscover's process | A trial on the real population, in a container |
| A failed attempt | The same prompt again | The error, in the same conversation |
| Deployment | Every solution replayed through the new `add()`; the old database kept as a fallback | Every solution replayed through `observe` during the trial; the old strategy retired |
| In the example | 7 strategies written in 50 iterations, each revising the random S₀ | 3 written; strategy 1 kept going 12 iterations thanks to one record |
