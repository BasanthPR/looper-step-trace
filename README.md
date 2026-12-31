# looper-step-trace

A Code RL run on Goaly's Looper, traced to show what each training step waits for, what it costs, and whether its result can
be believed. It builds on the Looper cookbook's `code_rl` recipe: GRPO with LoRA on Qwen3.5-9B, DeepCoder problems, Docker sandboxes.

## What I found

1. **Half of each step is idle.** Sampling and training take turns: 58% and 42% of a step after the first. Letting
   the next batch sample while the last one trains made steps **1.78 times faster**, 53 s to 30 s, in a four-arm test with the
   forecast (1.6) committed first. Whether the model learns as well that way is not tested. ([overlap test](results/overlap.md))
2. **The benchmark gain is mostly about limits.** After 20 steps LiveCodeBench went from 84 to 111 of 279. Given more room, the
   lead goes away: +11.5 points at 2,048 tokens, +3.2 at 6,144, -2.5 at 16,384. There is no evidence of better programming.
   ([the run and its checks](results/long_run/README.md))
3. **The coding agent stopped testing its code.** Attempts that called its tool fell from 53% to 1%. With the recipe's two-turn
   limit, attempts that ran out of turns were right 3 times in 87. ([details](results/long_run/README.md#the-model-stopped-using-its-tool))
4. **Temperature 0 does not repeat** on the hosted sampler: 5 of 16 prompts gave the same reply twice.
   ([raw replies](results/repeat.json))

Finding 2 is a known effect, reported in November 2026 as [Budget Internalization](https://arxiv.org/abs/2611.26172). This is one
small case of it. Each forecast and rule was committed before its run, and the misses are kept in
[the experiment log](docs/experiments.md).


*Step 2 of the two-step trial. The step cannot train until the bottom row is done.*

## Run it

Python 3.12, `uv` and Docker. The tests are free; everything after them spends Looper credit.

    uv sync
    uv run python -m unittest discover -s tests

Set `LOOPER_API_KEY` in your shell, never in a file here, then:

    uv run python train.py --steps 2 --save-every 2          # two-step trial, about $0.50
    uv run python -m lab.screen select                       # keep problems the model sometimes solves, about $1
    uv run python train.py --train-file problems/train-mixed.json --steps 20 --token-budget 14000000      # about $3
    uv run python -m step_trace.waits runs/<time>            # what each step waited for, free
    uv run python -m lab.recheck runs/<time>/report.json --out results/my_recheck.json     # is a gain only a limit? about $1

A run writes `runs/<time>/`: one trace a step, `steps.csv`, `report.json` and `trace.html`, which opens in a browser. The first run
downloads the problems, including LiveCodeBench's 2.4 GB of tests.

## What it adds to the recipe

- **A trace of every attempt,** and `step_trace.waits`, which turns a run's traces into the split above.
- **A check on the gain:** 279 held-out problems before and after, a leak check, a paired interval, and `lab.recheck` at other limits.
- **A guard on the reward.** A busy machine can fail a right answer. A known program runs beside the graders, and if it slows too
  much, answers that scored 0 are graded again. It never had to act in the training runs.
- **A fix for `from __future__`,** which the recipe's grader would fail even in a right program.
- **A token budget and `--resume`.**
- **512 connections instead of the SDK's 100.** This matters only past 100 requests in flight, which these training runs never reached.
- **Tool sandboxes that start on first use.** No measurable gain so far.

## Limits

- One training run and one seed. Everything is seen from the client: Looper's SDK returns no server timings for a request, so queueing and
  decoding can't be told apart.
- Nothing here touches GPU kernels, the serving engine or multi-node training. Those are behind Looper's API.

## Files

| path | purpose |
|---|---|
| `train.py` | the training loop and its flags |
| `step_trace/` | trace, step-time report, page, reward guard and fixes |
| `results/` | forecasts, raw rows and write-ups |
| `lab/` | the experiments, one script each |
| `docs/` | [experiment log](docs/experiments.md), [practices applied and not](docs/practices.md) |
| `tests/` | offline tests with a stand-in trainer, sampler and grader |

Apache 2.0, like the cookbook.
