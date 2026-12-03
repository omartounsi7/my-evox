# The solution loop: skydiscover's EvoX and my-evox

The solution loop is EvoX's inner loop. The active search strategy chooses a parent, the solutions to
show beside it (the inspirations; skydiscover calls them context programs) and a variation operator
(my-evox calls it the change size). Then the solution model writes a child, which is checked,
evaluated and stored, and the strategy level learns of it. This file follows that loop in each
implementation, from the strategy's choice until the next iteration can start. How strategies are
replaced is in [strategy-loops-compared.md](strategy-loops-compared.md); the differences in brief
are in [differences.md](differences.md).

Part A is skydiscover's EvoX at `0d932b6`, Part B my-evox at `42c551d`. Each part describes the
loop, then follows the same example through it.

**The example.** Circle packing (26 circles in the unit square), in my-evox's Milestone 5 run
(`runs/m5_circle_packing`, not in the repository): 50 iterations, Claude Haiku 5.5 in both roles,
3 workers, $W = 5$. At iteration 43, strategy 3 chose a parent, four inspirations and a refinement;
the model's reply failed, and iteration 44 tried the same choice again, successfully. Part B shows
what my-evox did, from the run's files. skydiscover was never run: Part A puts the same population,
the same choice and the same two replies through skydiscover's code. The replies were applied with
skydiscover's own `apply_diff` and `format_diff_summary`, run on them; the rest follows its code by
hand. In the prompts shown, code is replaced by `[... N lines of code ...]` and long lines are cut
with `...`.

A score is circle packing's `combined_score`: the sum of the radii divided by 2.635, AlphaEvolve's
result.

---

## Part A: skydiscover's EvoX

### A1. The pipeline

One pass of `CoEvolutionController.run_discovery` (`controller.py:153`), which calls skydiscover's
generic iteration, `DiscoveryController._run_iteration` (`default_discovery_controller.py:444`):

```text
pass starting at iteration i (one pass at a time: nothing runs in parallel)
 1. sample     database.sample(num_context_programs=4), the active strategy's own code
               -> ({label: parent}, {"": [context programs]})
 2. prompt     system message: the problem description
               user message: diff_user_message.txt, filled by DefaultContextBuilder
 3. call       one model of llm.models, drawn by weight
 4. parse      SEARCH/REPLACE blocks applied to the parent; refused if none matches, or too long
 5. evaluate   evaluate(path), in a thread of skydiscover's own process (the paper's runs)
 6. retry      a failed attempt: steps 2 to 5 again, with it added to the prompt; 3 attempts at most
 7. store      database.add(child), the strategy's own add(); a child that failed 3 times is dropped
 8. advance    i += attempts used (1 to 3); the strategy score records the best score once per
               attempt; the stagnation test runs once per pass (strategy-loops-compared.md)
```

### A2. Choosing the parent, the context programs and the operator

- **The strategy is the database.** The active strategy is a Python class, `EvolvedProgramDatabase`,
  that holds every solution in its `self.programs`. Its `sample()` is called in skydiscover's own
  process, without a time limit.
- **What it returns.** Two dicts: `{label: parent}` and `{"": [context programs]}`. The label is the
  operator: `""` (free-form), `self.DIVERGE_LABEL` or `self.REFINE_LABEL`. Those two attributes hold
  the operator texts themselves, written once per run by the guide model, so the parent's key is
  several kilobytes of text.
- **What is checked.** Only that the parent dict holds exactly one entry. `_run_iteration` records
  `parent_info = (label, parent id)` and the context programs' ids. Any program the strategy holds
  can be the parent, and the context any list of them.
- **The initial strategy**, S₀ (`initial_search_strategy.py:47`), draws the parent uniformly among
  all programs, then draws 5 programs at random, removes the parent and keeps 4. Its label is always
  `""`.
- **What a strategy knows** is what its `add()` kept: every stored solution, with its metrics, its
  parent, its context programs and its `parent_info`. Failed children never reach it. Anything else,
  such as how many children a program has or when the best score last rose, it must count itself.

### A3. The prompt

`_build_prompt` (`:756`) gathers the parent's metrics, the context programs, the attempts that failed
so far in this pass, and `database.get_statistics()`, whose `previous_programs` are the last 100
solutions. `DefaultContextBuilder.build_prompt` (`context_builder/default/builder.py:69`) fills the
template `diff_user_message.txt`:

- **System message**: the config's `prompt.system_message`, the benchmark's problem description,
  verbatim.
- **User message**, in this order:
  1. `# Current Solution Information`: the parent's `combined_score` and metrics, and "Focus areas".
     These compare the parent's score with the most recent solution's ("improved", "declined" or
     "unchanged"). They also say "Solution is long (>500 chars); consider simplifying" for any
     parent over 500 characters, that is, every one.
  2. `## Previous Attempts`: the 3 best of the last 100 solutions, worst first, chosen by the prompt
     builder, not by the strategy. Each has its diff summary (`metadata["changes"]`), its metrics,
     and whether it beat its own parent; no code.
  3. `## Other Context Solutions`: the strategy's context programs, each with its score, metrics and
     code. On a retry, the failed attempts follow them (A5).
  4. `# Current Solution`: the operator text, when the label is not `""`, then the parent's score,
     metrics and code, and the evaluator's feedback (its artifacts).
  5. `# Task`: the SEARCH/REPLACE rules with an example; "If an instruction header of "## IMPORTANT:
     ..." is given below the "# Current Solution", you MUST follow it"; the evaluator's time limit.
- The prompt has no size limit. It does not show the run's best score or describe any program.

### A4. The call, the reply and the evaluation

- **The call.** One model is drawn from the solution pool by weight, with an unseeded generator. A
  failed call is tried again 3 times, 5 s apart, each try with the `openai` package's own 3 retries.
  A call that still fails ends the pass with an error and no prompt. If the active strategy replaced
  another, which it keeps as its fallback, that restores the other strategy, and the pass is run
  again (strategy-loops-compared.md).
- **The reply** (`_parse_llm_response`, `:786`). Every `<<<<<<< SEARCH ... ======= ... >>>>>>>
  REPLACE` block is extracted. Each SEARCH text is looked for in the parent line for line, exactly
  (only the end of the whole block is stripped), and its first occurrence is replaced. A block that
  matches nothing is skipped without a word. The attempt fails only when the reply has no block ("No
  valid diffs found in response"), when no block matched ("Diff SEARCH blocks did not match parent
  solution - no changes applied"), or when the child is longer than `max_solution_length` (60,000
  characters). Nothing else is checked: not the evolve blocks, not the syntax, not duplicates.
- **The evaluation.** In the paper's runs, `evaluate(program_path)` of the benchmark's
  `evaluator.py`, run in a thread of skydiscover's process. After the config's timeout (360 s for
  circle packing) `asyncio.wait_for` stops waiting, but the evaluation goes on. An evaluation that
  raises is run again, up to 3 more times. The child fails when its `validity` is 0 or −1, when it
  timed out without a `validity`, or when its score is 0 with an error.

### A5. Retries

A failed attempt, at parsing, length or evaluation, is added to the next attempt's prompt, under
`## ❌ Previous Failed Attempts (this retry):`, after the context programs and before the parent.
When the error mentions SEARCH, the attempt is shown as the model's whole reply, cut to 1,500
characters; otherwise as the failed program, cut to 1,500 characters, and its traceback, cut to 800.
The parent, the context programs and the operator stay the same. After 3 failed attempts the pass
returns an error, and the child is dropped: it is never stored.

### A6. Storing the child, and what the strategy level learns

- **The child** (`_create_child_program`, `:845`) carries `parent_id`, `other_context_ids`,
  `parent_info` (with the operator's whole text), `metrics`, `iteration_found`, `metadata` (`changes`,
  the diff summary, and `parent_metrics`) and `artifacts`.
- **Storing** (`_process_iteration_result`, `:914`): the child is converted to the strategy's program
  class and given to the strategy's `add(child, iteration=i)`, wrapped so that the best program is
  always updated after it. The prompt is logged, and a checkpoint written every `checkpoint_interval`
  iterations.
- **The strategy level**: the strategy score's window records the best score once per attempt used,
  `i` advances by the attempts used, and the stagnation test runs once for the whole pass.

### A7. The example

**The state.** The database holds the run's 37 working solutions; skydiscover would have dropped the
4 rejected ones. The best scores 0.998517; the last gain above 0.01 was at iteration 10.

**The strategy.** my-evox's strategy 3 (Part B), written as a skydiscover strategy for this document.
It was not run. Where my-evox's view gives it a solution's children and the iterations since the
last record, here it must count them itself in `add()`, and it uses the 0.01 that skydiscover's
system message suggests as a meaningful gain:

```python
from dataclasses import dataclass
from typing import Dict, Optional

from skydiscover.optimize.config import DatabaseConfig
from skydiscover.optimize.search.base_database import Program, ProgramDatabase


@dataclass
class EvolvedProgram(Program):
    pass


class EvolvedProgramDatabase(ProgramDatabase):
    def __init__(self, name: str, config: DatabaseConfig):
        super().__init__(name, config)
        self.children: Dict[str, int] = {}  # parent id -> children stored
        self.last_seen = 0  # the latest iteration added
        self.last_gain_at = 0  # the iteration of the last gain above 0.01

    def _score(self, p: Optional[Program]) -> float:
        s = p.metrics.get("combined_score") if p else None
        return float(s) if isinstance(s, (int, float)) else 0.0

    def add(self, program: EvolvedProgram, iteration: Optional[int] = None, **kwargs) -> str:
        before = self._score(self.get_best_program())
        self.programs[program.id] = program
        if program.parent_id:
            self.children[program.parent_id] = self.children.get(program.parent_id, 0) + 1
        self.last_seen = max(self.last_seen, program.iteration_found)
        if self._score(program) - before > 0.01:
            self.last_gain_at = program.iteration_found
        self._update_best_program(program)
        return program.id

    def sample(self, num_context_programs: Optional[int] = 4, **kwargs):
        ranked = sorted(self.programs.values(), key=self._score, reverse=True)
        distinct, seen = [], set()
        for p in ranked:  # one program per distinct score, best first
            if round(self._score(p), 7) not in seen:
                seen.add(round(self._score(p), 7))
                distinct.append(p)
        stalled = self.last_seen - self.last_gain_at >= 4
        pool = distinct[:4]
        if stalled and self.rng.random() < 0.25 and len(distinct) > 4:
            pool = distinct[4:12]
        weights = [1.0 / (1 + self.children.get(p.id, 0)) for p in pool]
        parent = self.rng.choices(pool, weights=weights)[0]
        u = self.rng.random()
        if stalled:
            label = self.REFINE_LABEL if u < 0.6 else self.DIVERGE_LABEL
        else:
            label = self.REFINE_LABEL if u < 0.55 else ("" if u < 0.85 else self.DIVERGE_LABEL)
        context = [ranked[0]] if ranked[0].id != parent.id else []
        others = [p for p in distinct[1:6] if p.id not in {parent.id, ranked[0].id}]
        if others:
            context.append(self.rng.choice(others))
        taken = {p.id for p in context} | {parent.id}
        rest = [p for p in ranked if p.id not in taken]
        need = min(num_context_programs or 0, len(ranked) - 1) - len(context)
        context += self.rng.sample(rest, max(0, min(need, len(rest))))
        return {label: parent}, {"": context[:num_context_programs]}
```

**1. The choice.** The strategy is stalled: its last gain above 0.01 was at iteration 10. Say its draws fall as my-evox's did: the
4 best distinct scores, weighted by how few children each has, give the parent `818de18e` (0.998188;
3 children, weight 1/4). The label is `REFINE_LABEL`. The context programs are the best, `d86b0ef9`
(0.998517); another of the best scores, `458fbd02` (0.998070); and two at random, `f5cc2550`
(0.990126) and `a9ea275a` (0.992647). One count differs from my-evox's: `80ec2c5a` has 2 children
here, not 3, since its rejected child was never stored.

**2. The prompt.** The system message is circle packing's problem description, the same text as the
"# Problem" section of my-evox's system message. The user message, from the template and the
formatting code:

````text
# Current Solution Information
- Main Metrics:
- combined_score: 0.9982

Metrics:
  - sum_radii: 2.6302
  - target_ratio: 0.9982
  - validity: 1.0000
  - eval_time: 14.9714
- Focus areas: - Combined score improved: 0.9849 → 0.9982          <- against the latest solution
- Solution is long (>500 chars); consider simplifying while preserving quality

# Program Generation History
## Previous Attempts

### Attempt 3                                                      <- the 3 best, worst first
- Changes: Change 1: Renamed function `construct_packing` → `_joint_terms`
Change 2: Modified function `_parent_construct_packing` (4→11 lines)
- Metrics: combined_score: 0.9985, sum_radii: 2.6311, target_ratio: 0.9985, validity: 1.0000, eval_time: 12.7275
- Outcome: No change in combined_score

### Attempt 2
- Changes: Change 1: Renamed function `construct_packing` → `_refine_pack`
- Metrics: combined_score: 0.9985, sum_radii: 2.6311, target_ratio: 0.9985, validity: 1.0000, eval_time: 20.9568
- Outcome: Improvement in combined_score

### Attempt 1
- Changes: Change 1: 'options={"maxiter": 400, "ftol": 1e-11},' → 'options={"maxiter": 1000, "ftol": 1e-13},'
Change 2: Near `for _ in range(30):...` (3→3 lines)
Change 3: Near `best_r = _best_radii(best_c)...` (3→10 lines)
- Metrics: combined_score: 0.9985, sum_radii: 2.6311, target_ratio: 0.9985, validity: 1.0000, eval_time: 36.3836
- Outcome: Improvement in combined_score

## Other Context Solutions
These programs represent diverse approaches and creative solutions that may be relevant to the current task:

### Program 1 (combined_score: 0.9985)
Score breakdown:  - sum_radii: 2.6311  - target_ratio: 0.9985  - validity: 1.0000  - eval_time: 36.3836

```python
[... 410 lines of code ...]
```

### Program 2 (combined_score: 0.9981)
...                                                                <- the same for 458fbd02,
### Program 3 (combined_score: 0.9901)                                f5cc2550 and a9ea275a,
...                                                                    each with all its code
### Program 4 (combined_score: 0.9926)
...

# Current Solution

## IMPORTANT: YOU MUST FOLLOW THE FOLLOWING IN YOUR GENERATION, OTHERWISE THE SOLUTION WILL BE REJECTED.

### Goal
You should keep the same fundamental approach and algorithm structure.
...                                                                <- the refine text, as in Part B
## Program Information
combined_score: 0.9982
Score breakdown:
  - sum_radii: 2.6302
  - target_ratio: 0.9982
  - validity: 1.0000
  - eval_time: 14.9714

```python
[... 349 lines of code ...]
```

# Task
Suggest improvements to the program that will improve its COMBINED_SCORE.
The system maintains diversity across these dimensions: score, complexity.
...                                                                <- the SEARCH/REPLACE rules
IMPORTANT: If an instruction header of "## IMPORTANT: ..." is given below the "# Current Solution", you MUST follow it. ...
- Time limit: Programs should complete execution within 360 seconds; otherwise, they will timeout.
````

Some things to notice:

- The "Previous Attempts" summaries come from `format_diff_summary`, run on the real replies that
  made those programs. Two of them read an inserted function as a renaming of `construct_packing`.
- The context programs' metrics run together on one line, as `_format_single_context_program` joins
  them without line breaks.
- All four context programs are shown with their code, about 1,500 lines in all. my-evox's budget
  showed the fourth by its score and description only.

**3. The first reply.** Given the model's first reply (iteration 43's in Part B), `extract_diffs`
finds two blocks. Block 1's SEARCH line has 8 spaces of indentation where the parent's line 123 has
12, and block 2's lines are not in the parent at all. `apply_diff` returns the parent unchanged, and
the attempt fails with "Diff SEARCH blocks did not match parent solution - no changes applied". It
is not evaluated.

**4. The retry.** The same prompt, with this after the context programs:

````text
## ❌ Previous Failed Attempts (this retry):
The following attempts failed. Avoid these errors:

### Attempt 1:
**Error:** Diff SEARCH blocks did not match parent solution - no changes applied
**Your response that failed:**
```
<DESCRIPTION>
The program places 26 centres in staggered row layouts and refines them. ...
...                                                <- the reply's first 1,500 characters
... (truncated)
```
````

The error does not say which block failed or why. The model sees its own reply again and must find
the mistake.

**5. The second reply.** Given the second reply (iteration 44's in Part B), both blocks match
exactly. The child is 13 lines longer than its parent, under 60,000 characters, and its diff
summary, kept in its metadata, reads:

```text
Change 1: 'options={"maxiter": 300, "ftol": 1e-10},' → 'options={"maxiter": 600, "ftol": 1e-12},'
Change 2: Near `out = _refine_joint(c0, r0)...` (7→20 lines)
```

It is evaluated by the same `evaluator.py` that my-evox's container runs. The program seeds its
random draws, so it should score as it did in Part B, 0.998269.

**6. Storing.** The strategy's `add()` counts a child for `818de18e` and finds no gain above 0.01.
The child is stored with `parent_info` holding the whole refine text. The pass used 2 attempts: the
scorer records the best score, 0.998517, twice; `i` goes from 43 to 45, so there is no separate
iteration 44; and the stagnation counter rises by 1, as the best did not rise.

---

## Part B: my-evox

### B1. The pipeline

`Run.step` (`src/my_evox/loop.py:691`) keeps up to `--workers` iterations in flight. The main thread
does everything but the two slow steps, which run on worker threads:

```text
main thread                                                  worker threads
 1. schedule   the scheduler picks an active strategy
               (with K = 1, the only one)
 2. select     the strategy's worker container: select(view)
               -> Selection(parent_id, change, inspiration_ids)
               checked; a failure is a strike, and the
               random rule chooses instead
 3. prompt     solution_prompt.build: the system message,
               fixed for the run, and the user message
 4. model      drawn by weight with the run's generator  ->   5. call      model.complete(prompt)
 6. parse      the description; every SEARCH/REPLACE
               change must apply to the parent
 7. check      code; evolve blocks; it parses; its entry
               functions; not a duplicate. A child that
               fails is stored as rejected, not evaluated
                                                        ->   8. evaluate  evaluate.sh in the
                                                                          run's container
 9. finish     status; store (programs.jsonl); every active
               strategy observes the child; its strategy's
               judge records its gain; strategies.jsonl,
               history.csv, the console line
10. next       a failed child and attempts left: back to 3,
               the same selection, a new iteration. Else the
               selection is over: strategies are judged
               (strategy-loops-compared.md)
```

Every iteration, a retry included, is one call to the solution model: the budget counts the same
thing as skydiscover's.

### B2. Choosing the parent, the inspirations and the change size

- **The scheduler** (`scheduler.py`) picks the active strategy that chooses. With $K = 1$ there is
  one; with more, strategies in their warm-up first, then round-robin or the bandit.
- **The strategy owns no solution.** The run's store holds them. Each strategy lives in a Docker
  container of its own, where a worker keeps a copy of every solution, sent to it by `observe` as each
  is stored. So a `select` request carries only two small sets of facts: the run's (the iteration
  about to be made, the iterations left, the best score, the iterations since the last record, the
  number of active strategies) and the strategy's own (its iterations, whether it is in its warm-up,
  its records, how many more children without a record would retire it).
- **What a strategy reads** (`view.py`): every solution, failed ones included, with its code,
  description, status, score, metrics, origins, and facts computed by the framework. Those are its
  gain over its parent, its gain over the best score of its moment, its rank among the working
  solutions, and its number of children.
- **What it returns**: `Selection(parent_id, change, inspiration_ids)`, where `change` is `"free"`,
  `"refine"` or `"diverge"`, within 5 s.
- **The check** (`strategy_handle.py:179`): the parent and the inspirations must be working
  solutions, the inspirations at most 4, the change one of the three. A selection that fails, raises
  or times out gives the strategy a strike, and the random strategy chooses this iteration instead.

### B3. The prompt

`solution_prompt.build` (`solution_prompt.py:116`), Appendix A of the design:

- **System message**, the same for the whole run, so that providers can cache it: the role; the
  problem description, verbatim; how to use the guidance (the problem and its rules first, the
  direction second, the change size third); the rules (change only the evolve blocks; the language
  and the packages programs may import; higher scores are better; how to write the description); the
  reply format.
- **User message**, in this order:
  1. `# Direction of the search`: the active strategy's direction, left out for the initial
     strategy, which has none.
  2. `# Other solutions`: the inspirations, in the strategy's order, each with its score,
     description, results (the evaluator's metrics and artifacts, each cut to 2,000 characters) and
     code.
  3. `# Program to improve (the parent)`: its score, the run's best score, its description, results
     and code.
  4. `# Failed attempts`, on a retry only: each failed attempt's status, error (its last 800
     characters) and code (its first 1,500), as skydiscover cuts them.
  5. `# Change to make`: the change size's text. Refine and diverge are skydiscover's templates with
     the run's examples; free is "Any change that improves the score."
  6. `Write the new program.`
- **The budget**: 60,000 characters for the whole prompt. Over it, inspirations lose their results
  and code, the last one first.

### B4. The call, the reply and the checks

- **The call.** The model is drawn by weight with the run's seeded generator, and called on a worker
  thread, with the `openai` package's 2 retries. A failed call records the iteration as skipped (it
  still counts) and ends the selection. A model that fails 3 calls in a row is dropped if its role
  has another.
- **The reply** (`replies.py`, `diffs.py`). The description is taken from between `<DESCRIPTION>`
  tags; a reply without one is accepted. Every change must apply, or the child is rejected. A SEARCH
  text matches the parent line for line, the spaces at each line's end ignored, and in C++ those at
  its start too. A change that does not apply is reported with its likely cause: the parent holds the
  text with other indentation, or another solution of the prompt holds it.
- **The checks** (`checks.py`), in order: the reply has code; the evolve blocks are intact, and the
  code outside them is put back as the initial program's; the code parses (Python) or compiles and
  links (C++, in a container of ALE-Bench's judge image); it defines the problem's entry functions;
  its fingerprint matches no evaluated solution and none being evaluated. A child that fails a check
  is stored as `rejected`, and not evaluated.

### B5. The evaluation

On a worker thread, in the run's evaluator container: the code is copied into `/tmp`, and
`evaluate.sh` runs under `timeout`, which kills the evaluation's processes at the problem's time
limit (360 s for circle packing). The JSON it prints gives a status (`evaluator.py`): `ok`,
`failed` (the evaluator reports an error of the program), `invalid` (validity 0, or a score that is
not a finite number), `timeout`, or `error` (the evaluator itself broke).

### B6. Finishing the iteration

`Run.finish` (`loop.py:1071`), on the main thread, for every child, rejected ones included:

1. **The gain**: the run's best score just before the child joined the store, $b$; the child's
   gain is $g = s - b$, or $-\infty$ if it failed.
2. **The scheduler's reward**: the child's rank among the working solutions, from 0 to 1.
3. **Storing**: the child joins the store and is appended to `programs.jsonl`, tagged with the
   strategy that chose its parent and its change size; `best_program.py` is rewritten if it is the
   new best.
4. **Observing**: every active strategy's worker receives `observe(child)`, within 1 s.
5. **Judging**: the judge of the strategy that chose the selection records $g$. A record is a gain
   above $\tau$, here 0.01% of the best score. The strategy's score $J_s$ is recomputed, and its line
   of `strategies.jsonl` appended.
6. **Writing**: the row of `history.csv`, a snapshot of the best every 10 iterations, and the
   console line.

### B7. Retries and the end of a selection

After the child is finished (`Run.after_attempt`, `loop.py:740`):

- If it was `rejected`, `failed`, `timeout` or `invalid`, and fewer than 3 attempts were made, the
  same selection starts again: the same parent, inspirations, direction and change size, the failed
  attempts added to the prompt. It is a new iteration, with the next free number: with several
  workers, others may have been taken meanwhile.
- Otherwise the selection is over: a working child, an `error` (the infrastructure's fault), a failed
  call, or the third attempt. Only then are the active strategies judged for stagnation and strikes,
  so that a strategy is never replaced in the middle of its own selection.

### B8. The example

**The state.** Iteration 40 has just finished. The store holds 41 solutions: 37 working, 4 rejected.
The best, `d86b0ef9` from iteration 32, scores 0.998517; the last record was set at iteration 27.
Iterations 41 and 42 are in flight on the other two workers. The active strategy is strategy 3,
deployed while iterations 37 and 40 were still running, which has chosen every iteration since 41
(strategy-loops-compared.md shows how it was written). Its direction:

```text
Stay in the proven staggered-row basin of the best layouts (scores 0.998188 to 0.998517). Do not
start from new row families or large perturbations; those gave 0.985 to 0.992 and never recovered.
Work on the final geometry with small, controlled moves:
- Perturb only the centres of the best layout, with Gaussian sigma 0.004 to 0.01, and re-run the
  joint SLSQP with analytic Jacobians, maxiter 600 and ftol 1e-12.
- Add an active-set polish: ...
- Move one of the three or four smallest circles to the largest clearance point, then re-optimize. ...
Keep every returned radius set LP-feasible, within the 1e-6 overlap and boundary tolerances, and
inside the unit square.
```

Its `select`, as the strategy model wrote it:

```python
def select(self, view: View) -> Selection:
    working = view.working()
    ranked = sorted(working, key=lambda s: -s.score)
    # One representative per distinct score, best first.
    seen = set()
    distinct = []
    for s in ranked:
        key = round(s.score, 7)
        if key in seen:
            continue
        seen.add(key)
        distinct.append(s)
    top = distinct[:4] if distinct else ranked[:1]
    stalled = view.run.iterations_since_record >= 4
    # Parent: favour the top distinct layouts with fewer children so far.
    if stalled and self.rng.random() < 0.25 and len(distinct) > 4:
        pool = distinct[4:12]
    else:
        pool = top
    weights = [1.0 / (1.0 + s.children) for s in pool]
    ...                                       # a draw by these weights
    # Change size: mostly refine; diverge is kept rare and only when stalled.
    u = self.rng.random()
    if stalled:
        change = "refine" if u < 0.6 else "diverge"
    else:
        ...
    # Inspirations: the best layout, one other distinct top layout, and random others.
    ...
    return Selection(parent.id, change, tuple(s.id for s in chosen[:MAX_INSPIRATIONS]))
```

**1. The choice.** The view says iteration 43, 8 iterations left, best score 0.998517, and 15
iterations since the last record (43 − 1 − 27). So the strategy is stalled. With probability 3/4
it draws the parent among the 4 best distinct scores, weighted by `1 / (1 + children)`:

| Solution | Score | Children | Weight |
|---|---|---|---|
| `d86b0ef9` | 0.998517 | 0 | 1 |
| `80ec2c5a` | 0.998269 | 3 | 0.25 |
| `818de18e` | 0.998188 | 3 | 0.25 |
| `458fbd02` | 0.998070 | 2 | 0.33 |

It drew `818de18e`, a chance of about 1 in 10. Stalled, it asked for `refine` (60%). The
inspirations: the best, `d86b0ef9`; one other of the best scores, `458fbd02`; and two at random,
`f5cc2550` (0.990126) and `a9ea275a` (0.992647). The selection passed its check, and the log says:

```text
iteration 43: parent 818de18e (score 0.998188), change refine, inspirations: 0.998517, 0.998070, 0.990126, 0.992647
```

**2. The prompt.** The system message ends with the rules and the reply format:

```text
# Rules
- Change only the code between the EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers, and
  keep the markers; the code outside them is kept as it is.
- The program is written in Python; besides its standard library, it may import numpy, scipy.
- Higher scores are better.
- In the description, say what the program does, for a reader who has never seen any
  other version of it. Never compare it with another program: ...

# Reply format
Your reply must contain these two parts. You may write anything else around them.
<DESCRIPTION>
What the program does and how, in a few sentences.
</DESCRIPTION>
One or more changes, each in this form:
<<<<<<< SEARCH
code copied exactly from the parent, inside the evolve blocks
=======
the code that replaces it
>>>>>>> REPLACE
```

The user message, 53,220 characters (24,103 tokens with the system message):

````text
# Direction of the search
Stay in the proven staggered-row basin of the best layouts (scores 0.998188 to 0.998517). ...

# Other solutions
## Solution 1: score 0.998517
Description: The program places 26 centres in staggered row layouts, with and without seeded jitter. For fixed centres, a linear program gives the radii that maximize their sum ...
Results: sum_radii 2.63109; target_ratio 0.998517; validity 1; eval_time 36.3836
```python
[... 410 lines of code ...]
```

## Solution 2: score 0.998070
Description: The program starts from a staggered five-row layout of 26 centers and runs a seeded random local search. ...
Results: sum_radii 2.62991; target_ratio 0.99807; validity 1; eval_time 4.65601
```python
[... 267 lines of code ...]
```

## Solution 3: score 0.990126
Description: The program builds several explicit 26-centre starts from different families: ...
Results: sum_radii 2.60898; target_ratio 0.990126; validity 1; eval_time 14.1697
```python
[... 552 lines of code ...]
```

## Solution 4: score 0.992647                                      <- over the 60,000-character
Description: The program starts from a staggered five-row layout of 26 centres ...   budget: no code

# Program to improve (the parent): score 0.998188; best score so far in this run: 0.998517
Description: The program builds several starting layouts of 26 centers: staggered rows (5,4,5,4,4,4) and a 5,5,6,5,5 staggered grid, with seeded random jitter. ...
Results: sum_radii 2.63023; target_ratio 0.998188; validity 1; eval_time 14.9714
```python
[... 349 lines of code ...]
```

# Change to make
## IMPORTANT: YOU MUST FOLLOW THE FOLLOWING IN YOUR GENERATION, OTHERWISE THE SOLUTION WILL BE REJECTED.

### Goal
You should keep the same fundamental approach and algorithm structure.
DO NOT switch to a different problem formulation.
Focus on REFINING / EXPLOITING the current approach: better inputs, additional polish, etc.
...
### Examples                                                      <- written by the strategy model
- **Libraries / tools for refinement**: `scipy.optimize: minimize(method='SLSQP') ↔ minimize(method='trust-constr')` for polishing; ...
- **Computational budget**: raise SLSQP iteration limits and tighten `ftol`; ...
- **Active-set polish**: identify circles touching walls or neighbors, then re-solve only those contact constraints to push radii up.
...
### Output
Your solution MUST still be VALID / CORRECT for the same problem. A broken solution is worthless.
...

Write the new program.
````

**3. The first reply** came in 17.3 s, with 4,780 tokens, for $0.0048. It held a description, a
paragraph on what changed, and two changes. The first:

```text
<<<<<<< SEARCH
        options={"maxiter": 300, "ftol": 1e-10},
=======
        options={"maxiter": 600, "ftol": 1e-12},
>>>>>>> REPLACE
```

The parent has that line at 12 spaces of indentation, not 8, and in Python indentation matters. The
child (`b1cd4349`) was rejected without being evaluated, stored with no code, observed by strategy
3, and judged: a gain of $-\infty$, no record. The console:

```text
iteration 43/50: rejected: change 1 of 2 does not apply: its SEARCH text 'options={"maxiter": 300, "ftol": 1e-10},' is in the parent, but with other indentation: copy its lin...; best 0.998517; strategy 3, J = none
```

**4. The retry.** The selection had attempts left, so it started again at once, as iteration 44:
41 and 42 were already taken. The prompt was the same, with this block before the change to make
(the attempt has no code to show, since its changes did not apply):

```text
# Failed attempts
## Attempt 1: rejected
Error: change 1 of 2 does not apply: its SEARCH text 'options={"maxiter": 300, "ftol": 1e-10},' is in the parent, but with other indentation: copy its lines exactly
Avoid these errors.
```

**5. The second reply** came in 7.3 s, with 1,858 tokens. Its two changes both applied, the first
now with the parent's 12 spaces. The checks passed: evolve blocks intact, the code parses, it defines
`run_packing` and `construct_packing`, and no earlier solution has its fingerprint. Evaluated in 37.1
s, it was `ok`: a score of 0.998269, a sum of radii of 2.630439.

**6. Finishing.** The best before it was 0.998517, so its gain was −0.000249: not a record. It was
stored as `503fd8ef` and observed by strategy 3. Strategy 3's judge now holds three children
(iterations 43, 42 and 44, in the order they finished), the best gain −0.000249, so
$J_3 = (1 + \ln 1.998517) \times (-0.000249) / \sqrt{3} = -0.000243$:

```text
iteration 44/50: score 0.998269; best 0.998517; strategy 3, J = -0.000243
```

The child works, so the selection is over. Strategy 3 has 3 children of the 5 it needs before it is
judged, so it keeps running, and the next selection starts.

### B9. What differs from Part A, step by step

| Step | skydiscover's EvoX (Part A) | my-evox (Part B) |
|---|---|---|
| Who chooses | The strategy, which holds the solutions | The strategy, in its container, reading a view of the run's solutions |
| What it can count on | What its own `add()` counted; no failed child | Children, gains, ranks and records computed by the framework; failed children included |
| Checks on the choice | One parent | A working parent, at most 4 working inspirations, a known change size, in 5 s |
| Operator | A label holding the operator's whole text | A change size by name; its text added by the prompt |
| Direction | None | The strategy's, first in the user message |
| Other programs shown | The strategy's 4, plus the 3 best of the last 100 | Only the strategy's, within a 60,000-character budget |
| Prompt hints | "Focus areas", "consider simplifying" | None |
| A SEARCH text not found | Skipped; fails only if none matched, with a generic error | Rejects the child, saying which change and why |
| Checks before evaluation | Length | Evolve blocks, parsing or compiling, entry functions, duplicates |
| Evaluation | In skydiscover's process; a time limit that only stops the waiting | In a container; a time limit that kills the evaluation |
| A failed child | Retried, then dropped after 3 attempts | Retried, and every attempt stored with its status |
| In the example | Iterations 43 and 44 are one pass; nothing of the failed attempt is kept | Two iterations; the rejected child is stored, observed and judged |
