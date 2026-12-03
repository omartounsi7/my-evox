# The experiments (Phase 8)

Overlays, merged over a problem's own file with `--overlay`, so that every problem keeps one
problem file (D45):

| File | What it sets |
|---|---|
| `gpt5.yaml` | GPT-5 in both roles, with skydiscover's benchmark settings (D5): every experiment |
| `no_direction.yaml` | D4's first ablation: strategies write no direction |
| `static_direction.yaml` | D4's second ablation: one direction, written at the start |
| `score_clipping.yaml` | D4's third ablation: skydiscover's strategy score |
| `two_strategies.yaml` | D4's fourth ablation: $K = 2$, round-robin |
| `bandit.yaml` | D4's fourth ablation: $K = 2$, the bandit |

Overlays apply in order, each over the ones before. A continued run needs the same ones, its llm
section aside (ME-D50). Each run folder keeps a copy of them, `overlay_1.yaml` and on.

Before any run: Docker running, `OPENAI_API_KEY` set, and, for ALE-Bench-Lite, its images
(`problems/ale/README.md`). Check GPT-5's prices in `gpt5.yaml`: they only compute the costs
reported. Every run is 100 iterations, target score and patience off (D4). The commands below
run from the my-evox folder, in PowerShell.

## 8.1. Cost pilot

```powershell
.venv\Scripts\python.exe scripts\run.py problems\circle_packing\initial_program.py problems\circle_packing\evaluator --config problems\circle_packing\problem.yaml --overlay experiments\gpt5.yaml --iterations 10 --workers 3 --output runs\p8_pilot_circle_packing
```

```powershell
.venv\Scripts\python.exe scripts\run.py problems\ale\ahc025\initial_program.cpp problems\ale\ahc025\evaluator --config problems\ale\ahc025\problem.yaml --overlay experiments\gpt5.yaml --iterations 10 --workers 1 --output runs\p8_pilot_ahc025
```

Each run's log ends with its cost per role; `llm_calls.jsonl` has every call's.

## 8.2. The math problems

Three runs of each, the full method with $K = 1$, each with a seed drawn and kept in its
`run.json`:

```powershell
foreach ($n in 1..3) { .venv\Scripts\python.exe scripts\run.py problems\circle_packing\initial_program.py problems\circle_packing\evaluator --config problems\circle_packing\problem.yaml --overlay experiments\gpt5.yaml --iterations 100 --workers 3 --output runs\p8_circle_packing_$n }
```

```powershell
foreach ($n in 1..3) { .venv\Scripts\python.exe scripts\run.py problems\min_max_min_dist_3\initial_program.py problems\min_max_min_dist_3\evaluator --config problems\min_max_min_dist_3\problem.yaml --overlay experiments\gpt5.yaml --iterations 100 --workers 3 --output runs\p8_min_max_min_dist_$n }
```

Then each problem's summary, to compare with the paper's Table 2 (D4):

```powershell
.venv\Scripts\python.exe scripts\summary.py runs\p8_circle_packing_1 runs\p8_circle_packing_2 runs\p8_circle_packing_3
```

The paper's numbers are metrics of the best solutions: circle packing's is `sum_radii`;
MinMaxMinDist's is the inverse of `min_max_ratio` (lower is better).

## 8.3. ALE-Bench-Lite

Three runs of each of the ten problems, one worker each (`problems/ale/README.md` says why),
then each run's best program scored on the private cases (about 80 minutes each), whose
average performance compares with the paper's 1958.2 (Figure 3a):

```powershell
foreach ($p in "ahc008","ahc011","ahc015","ahc016","ahc024","ahc025","ahc026","ahc027","ahc039","ahc046") { foreach ($n in 1..3) { .venv\Scripts\python.exe scripts\run.py problems\ale\$p\initial_program.cpp problems\ale\$p\evaluator --config problems\ale\$p\problem.yaml --overlay experiments\gpt5.yaml --iterations 100 --workers 1 --output runs\p8_${p}_$n } }
```

```powershell
foreach ($p in "ahc008","ahc011","ahc015","ahc016","ahc024","ahc025","ahc026","ahc027","ahc039","ahc046") { foreach ($n in 1..3) { .venv\Scripts\python.exe scripts\private_eval.py runs\p8_${p}_$n\best_program.cpp --problem-id $p } }
```

On the machine of Phase 7 (an 8-core laptop processor), three of the ten initial programs exceed
their time limits (`problems/ale/README.md`): ALE-Bench-Lite's runs need a faster machine to be
the paper's.

## 8.4. The ablations

The same commands with one more overlay after `gpt5.yaml`, and another output folder. For
example, without directions:

```powershell
foreach ($n in 1..3) { .venv\Scripts\python.exe scripts\run.py problems\circle_packing\initial_program.py problems\circle_packing\evaluator --config problems\circle_packing\problem.yaml --overlay experiments\gpt5.yaml --overlay experiments\no_direction.yaml --iterations 100 --workers 3 --output runs\p8_circle_packing_no_direction_$n }
```
