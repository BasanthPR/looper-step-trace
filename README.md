# looper-step-trace

For each Code RL training step on Goaly's Looper: what it waited for, what it cost, and whether its rewards can be trusted.
It builds on the Looper cookbook's `code_rl` recipe (GRPO with LoRA, DeepCoder problems, Docker sandboxes).

**Status:** the loop, the trace and the reward guard are built and tested offline. Nothing has run on Looper yet.

## Before you begin

Python 3.12, `uv`, and Docker. Looper calls spend credit.

    uv sync
    uv run python -m unittest discover -s tests      # free, no Docker needed

## Run

Set `LOOPER_API_KEY` in your shell (never in a file in this repo), then:

    uv run python train.py --steps 2                 # a paid two-step trial

## What it adds to the recipe

- **Step trace.** Every attempt's request, sampling, tool, grader wait, grading and cleanup, with token counts.
- **Reward guard.** At most `--graders` sandboxes run tests at once. A canary program that needs a fixed amount of CPU time
  runs beside them; if it slowed past `--canary-slowdown`, every answer that scored 0 is graded again, one at a time,
  before the step trains.
- **On-demand tool sandboxes**, compared with the recipe's own start in alternating steps.
- **A token budget** that stops the run early.

## Why the guard exists

The cookbook gives each test 6 s and a timeout scores 0. `lab/grader_load.py` (free, Docker only) graded a correct program
that needs 2 s of CPU on an 8-CPU machine:

| graders at once | correct answers failed, two rounds |
|---|---|
| 8, 16 | 0 |
| 24 | 15 of 23, 14 of 23 |
| 32 | 31 of 31, 30 of 31 |
| 48 | 46 of 47, 47 of 47 |

The forecast (`results/grader_load_forecast.md`) was committed before the run. This is one synthetic CPU-bound program; how
many real solutions are slow enough to be exposed is not measured yet.

## Limits

Looper returns no server timings, so a client cannot separate queueing from decoding.

## Files

| path | purpose |
|---|---|
| `train.py` | the training loop and its flags |
| `step_trace/` | trace, summary, canary, on-demand sandbox, Docker VM monitor |
| `lab/` | experiments |
| `tests/` | offline tests with a stand-in trainer, sampler and grader |
