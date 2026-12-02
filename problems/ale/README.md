# ALE-Bench-Lite

Ten problems of AtCoder's heuristic contests (AHC), solved in C++ and judged by
[ALE-Bench](https://github.com/SakanaAI/ALE-Bench), as in the paper (D3). Each problem's folder is
named after its contest, such as `ahc025/`.

| Problem | Time limit per case | Better scores | ALE-Agent's program | Its evaluation here (step 7.4) |
|---|---|---|---|---|
| ahc008 | 3 s | higher | 20 KB | accepted, 3,669,081; longest case 0.15 s |
| ahc011 | 3 s | higher | 24 KB | time limit on a case (3.1 s), 142,154 |
| ahc015 | 2 s | higher | 18 KB | time limits (2.1 s), 0 |
| ahc016 | 5 s | higher | 20 KB | accepted, 13,411,534; 0.66 s |
| ahc024 | 2 s | higher | 18 KB | accepted, 1,874; 2.0 s |
| ahc025 | 2 s | lower | 30 KB | accepted, -3,223,699; 1.88 s |
| ahc026 | 2 s | higher | 24 KB | accepted, 9,248; 1.97 s |
| ahc027 | 2 s | lower | 27 KB | time limit on a case (2.06 s): `invalid` |
| ahc039 | 2 s | higher | 43 KB | accepted, 3,608; 1.95 s |
| ahc046 | 2 s | higher | 44 KB | accepted, 1,446; 1.97 s |

This machine (an 8-core laptop processor, AMD Ryzen 7 4800H, through Docker Desktop) is slower
than AtCoder's judges: three of ALE-Agent's programs, which fit their time limits there, exceed
them here. ahc015's searches no time of its own: it takes about 2.1 s per case. ahc027's stops at
1.95 s, but is measured at 2.06 s. Judging fewer cases at a time does not help: with 8 or 4 at a
time instead of skydiscover's 13, ahc015 scored 28,299 and 649,037, still exceeding 2 s on some
cases, and ahc027 still exceeded it. So these problems' scores here are not the paper's; a run of
ahc027 may even fail to start, its initial program getting no score in 3 evaluations. The paper's
experiments need a faster machine for them (ALE-Bench recommends an AWS c6i.32xlarge).

Everything here comes from skydiscover's `benchmarks/ale_bench/` at commit `0d932b6` (Apache-2.0,
see `LICENSE`), so that scores are the paper's:

| File | From skydiscover |
|---|---|
| `ahcXXX/initial_program.cpp` | `ale-bench-lite-problems/ahcXXX/initial_program.cpp`, unchanged: ALE-Agent's solution, the same as `ale_agent_best/ahcXXX.cpp` |
| `ahcXXX/evaluator/evaluator.py` | `ale-bench-lite-problems/ahcXXX/evaluator.py`, unchanged: it scores a program on the problem's 50 public cases |
| `ahcXXX/evaluator/wrapper.py` | `skydiscover/optimize/evaluation/wrapper.py`, unchanged: it turns the dictionary `evaluate()` returns into the container protocol's JSON |
| `ahcXXX/problem.yaml` | its `description` is `config.yaml`'s `prompt.system_message`, verbatim; its time limit is `config.yaml`'s `evaluator.timeout`, and it asks for SEARCH/REPLACE changes as `config.yaml` does; the rest is my-evox's |
| `private_eval.py` | `private_eval.py`, unchanged: it scores a program on a problem's private cases |

my-evox's own files, the same for every problem:

| File | Contents |
|---|---|
| `ahcXXX/evaluator/evaluate.sh` | runs `evaluate()` through `wrapper.py`, as for circle packing |
| `ahcXXX/evaluator/Dockerfile` | the evaluator's image: Python 3.12 with ALE-Bench |
| `ahcXXX/evaluator/requirements.txt` | ALE-Bench with its `eval` extra, pinned to one commit, and `tenacity`, which its evaluation package imports without listing |

## How ALE-Bench judges programs here

skydiscover's evaluator calls ALE-Bench, which compiles and runs each program in containers of its
own: one per public case, from the image `ale-bench:cpp20-202301` (AtCoder's 2023 C++20 compiler),
each with 1 CPU, 2 GiB of memory and no network. It starts them through the Docker SDK, and builds
each problem's input generator and tester once, in the image `rust:1.79.0-buster`.

So the evaluator's container is not isolated as the other problems' are: the problem file says
`starts_containers: true`, and my-evox gives the container the Docker socket, runs it as root (the
socket's owner), with the network (ALE-Bench fetches a problem's data from Hugging Face the first
time), and with the folder `/var/lib/my-evox-shared` of Docker's machine mounted at the same path.
ALE-Bench mounts its temporary folders into its containers, and Docker looks for them on its own
machine, not in the evaluator's container: they must be in that shared folder, which also holds
ALE-Bench's cache (each problem's data and built tools), kept from one run to the next. Not under
`/tmp`: Docker Desktop's machine mounts it without the right to run programs. The programs the
model writes never run in the evaluator's container, only in ALE-Bench's.

This works with Docker Desktop on Windows, without WSL: ALE-Bench calls `os.getuid()`, which
Windows' Python lacks, but it runs in the evaluator's Linux container.

## Setting up, once

ALE-Bench looks for its judge's image under a name of its own. Pull it and name it so (about
4 GB once unpacked), and the Rust image it builds its tools in (about 2 GB):

```powershell
docker pull yimjk/ale-bench:cpp20-202301
```

```powershell
docker tag yimjk/ale-bench:cpp20-202301 ale-bench:cpp20-202301
```

```powershell
docker pull rust:1.79.0-buster
```

ALE-Bench's own build script also gives the image's `/workdir` to the user's ids; the evaluator
runs ALE-Bench as root, so the image is used as pulled. my-evox builds the evaluator's image
(about 1.1 GB) the first time a run or a test needs it.

## Running a problem

From the my-evox folder, with Docker running and `ANTHROPIC_API_KEY` set, for ahc025:

```powershell
.venv\Scripts\python.exe scripts\run.py problems\ale\ahc025\initial_program.cpp problems\ale\ahc025\evaluator --config problems\ale\ahc025\problem.yaml --iterations 30 --workers 1
```

One worker: each evaluation already judges 13 cases at a time, each on a CPU of its own, and
ALE-Bench asks that its workers, all evaluations together, not outnumber the CPUs. More would
leave the programs, which search until a time limit, less CPU time, and lower their scores.

## Private evaluation

The paper reports a run's best program on each problem's private cases (D4), as skydiscover's
`private_eval.py` scores it: 3 evaluations on the full private set, and their average rank,
performance and score. `scripts/private_eval.py` runs that script, unchanged, in a container of the
problem's evaluator image:

```powershell
.venv\Scripts\python.exe scripts\private_eval.py runs\RUN_FOLDER\best_program.cpp --problem-id ahc025
```

## Scores

A problem's score is skydiscover's: the sum of the absolute scores of the 50 public cases over 50,
negated for a problem whose lower scores are better (ahc025's, for one), so that higher is always
better. A program the judge does not accept on every case (a wrong answer, a time limit, a crash or
a compile error) keeps that score, its failed cases counting 0, where higher scores are better;
where lower ones are (ahc025, ahc027), skydiscover gives it the lowest 64-bit integer, and my-evox
makes it `invalid`, with the judge's result and message as its reason. A C++ child is compiled
before it is evaluated, so that code that does not compile is rejected without an evaluation.

ALE-Agent's solutions seed their random numbers from the clock and search until a time limit, so
one program scores differently from one evaluation to the next: ahc025's scored -3,223,699 and
-4,715,251 on two evaluations in a row. They also miss a case's time limit now and then: ahc025's
failed 27, 74 and 27 of its 5,000 private cases in the 3 private evaluations, so the initial
program is evaluated up to 3 times, until it scores. Its average private performance was 1358
(rank 416), in 81 minutes.
