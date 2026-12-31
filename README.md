# looper-step-trace

A coding agent trained on Goaly's Looper, with every step traced to answer two questions: what is a step waiting for, and
can the result be believed?

It builds on the Looper cookbook's `code_rl` recipe: GRPO with LoRA on Qwen3.5-9B, DeepCoder problems, Docker sandboxes. The
main run is 20 steps and 1,256 attempts.

## Steps ran 1.78 times faster when sampling overlapped training

The recipe samples a batch, then trains on it. In the 20-step run, finishing the attempts took 58% of a step and training 42%,
one after the other. Letting the next batch sample while the last one trains:

| Mean of steps 3 to 7, two runs each | In turns (the recipe) | Overlapped |
|---|---|---|
| Seconds a step | 53.1 | 29.8 |
| Trainer waiting for attempts | 30.2 s | 4.0 s |
| Training and publishing weights | 22.9 s | 25.8 s |
| Problems with mixed scores, which GRPO learns from (all 7 steps) | 98 of 112 | 98 of 112 |

The overlapped loop is Looper's own `train_rl_async` with a policy lag of 1. What is mine is the measurement, the
forecast and the test. Replaying the long run's traces said 1.9 times; I expected less, and committed 1.6 (1.3 to 1.9) before running. Counting the slow first step, a whole 7-step run was
1.47 times faster. Whether the model learns as well this way is not tested. ([overlap test](results/overlap.md))

## The benchmark gain was mostly at the recipe's token limit

After 20 steps LiveCodeBench went from 84 to 111 of 279. That was far above my forecast, so I ran both models again at three limits:

| Token limit | Base | Trained | Difference in points (95% interval) |
|---|---|---|---|
| 2,048 (the recipe's) | 79 | 111 | +11.5 (6.8 to 16.5) |
| 6,144 | 107 | 116 | +3.2 (-2.2 to 8.2) |
| 16,384 | 121 | 114 | -2.5 (-7.9 to 2.9) |

These are fresh answers, and the sampler does not repeat itself, which is why the base model has 79 here and 84 in the run. Of
the 41 problems the trained model gained at 2,048, the base model had been cut off on 29. The model learned to finish inside the
limit; I have no evidence that it programs better. This effect was published in November 2026 as
[Budget Internalization](https://arxiv.org/abs/2611.26172), and this is one small case of it. ([the run and its checks](results/long_run/README.md))

## Two smaller findings

- **The agent stopped testing its code.** Attempts that called the recipe's testing tool fell from 53% to 1%, and the score didn't show it.
  The two-turn limit is a suspect, not a proven cause. ([details](results/long_run/README.md#the-model-stopped-using-its-tool))
- **Temperature 0 did not repeat.** 5 of 16 prompts gave the same tokens twice. ([comparison](results/repeat.json))

## Limits

- One training run and one seed. The speed test is two runs a side.
- Every time is measured from the client. It can't show whether Looper's GPUs were busy, or tell queueing from decoding.
- Nothing here touches GPU kernels, the serving engine or multi-node training. Those are behind Looper's API.

Forecasts and rules were committed before the runs they are about, and the misses are kept in the [experiment log](docs/experiments.md).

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

- **A trace of every attempt,** and `step_trace.waits`, which says what each step waited for.
- **Checks on a gain:** a leak check, a paired interval, and `lab.recheck` at other limits.
- **A fix for `from __future__`,** which the recipe's grader would fail even in a right program.
- **A token budget and `--resume`.**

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
