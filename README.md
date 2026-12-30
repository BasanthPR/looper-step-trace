# looper-step-trace

For each Code RL training step on Goaly's Looper: what it waited for, what it cost, and whether its rewards can be trusted.
It builds on the Looper cookbook's `code_rl` recipe (GRPO with LoRA, DeepCoder problems, Docker sandboxes).

**Status:** a 20-step run on Looper is done. LiveCodeBench went from 84 to 111 of 279, but a check showed that is mostly the
model learning to answer within the 2,048-token limit, not better programming. It does write much shorter answers at about
the same accuracy. Start with [the run write-up](results/long_run/README.md); every paid run is in
[the experiment log](docs/experiments.md).

## Before you begin

Python 3.12, `uv`, and Docker. Looper calls spend credit.

    uv sync
    uv run python -m unittest discover -s tests      # free, no Docker needed

## Run

Set `LOOPER_API_KEY` in your shell (never in a file in this repo), then:

    uv run python train.py --steps 2 --save-every 2      # a paid two-step trial
    uv run python -m lab.screen select                   # keep training problems solved sometimes (about $1)
    uv run python train.py --train-file problems/train-mixed.json --steps 20 --token-budget 14000000
    uv run python -m lab.recheck results/long_run/report.json   # is a gain only shorter answers? (about $1)

Each run writes `runs/<time>/`: one trace a step, `steps.csv`, `report.json` and `trace.html`.

## What it adds to the recipe

The Code RL docs list a run log and a pass/fail check among what the recipe does not have yet.

- **Step trace.** Every attempt's request, sampling, tool, grader wait, grading and cleanup, on one page per run, with
  latency percentiles, requests in flight, sampling cost and cost per group that can teach.
- **Pass/fail check.** 279 held-out LiveCodeBench problems before and after, a leak check against the training problems,
  and a paired interval on the change.
- **Reward guard.** At most `--graders` sandboxes run tests at once. A canary program that needs a fixed amount of CPU time
  runs beside them; if it slowed past `--canary-slowdown`, every answer that scored 0 is graded again, one at a time.
- **`from __future__` fix.** The recipe writes imports above each program, so such a program scored 0 even when right (also
  listed in the docs).
- **Room for a whole step's requests.** The SDK's HTTP client has no limit set, so 100 connections apply; the recipe
  passes a 512-connection transport.
- **On-demand tool sandboxes**, compared with the recipe's own start in alternating steps.
- **A token budget** that stops the run early, and `--resume`.
- **Two published changes, off by default:** `--loss dapo|dr-grpo` and `--length-penalty`. See `docs/practices.md`.

The loop is synchronous, as the recipe's is. For long-tailed tasks the Looper docs point to `train_rl_async`; the trace is
how to tell whether this task is one.

## Measured so far

Forecasts were committed before the runs they predict, and the misses are recorded beside them.

- **Sampler** (`results/sampler.md`, `results/sampler_forecast.md`): 256 requests at once gave 3.2 to 4.2 times the
  tokens a second of 16.
- **Steady arrivals** (`results/steady.md`): at 12 a second, acceptance took up to 12.8 s at p95.
- **Connection pool** (`results/steady_pool.md`, `results/pool_forecast.md`): at 12 a second, 512 connections instead of the
  SDK's 100 cut acceptance p95 from 13 to 16 s down to 2.3 to 3.7 s and raised tokens a second by about 23%.
- **Answer length** (`results/lengths.md`): at the recipe's 2,048-token limit, 28 of 48 first answers were cut off and 8
  of 21 right answers were lost. Higher limits cost about 40% more tokens per right answer.
- **Reward load** (`results/grader_load_forecast.md`, free): on 8 CPUs, a correct program needing 2 s of CPU never failed
  at 16 graders at once, failed about 63% of the time at 24, and almost always at 32. A synthetic program.
- **Prices** (`results/prices.md`): dollars a million tokens for Qwen3.5-9B. Training tokens are $0.75 a million, from the Billing page.

- **The long run** (`results/long_run/README.md`): 84 to 111 of 279 at 2,048 tokens; at 6,144, 107 against 116, which is not
  distinguishable from no change. Replies got much shorter.
- **Repeatability** (`results/repeat.json`): at temperature 0, 5 of 16 identical prompts gave identical replies.

## Limits

The SDK returns no per-request server timings and no stream, so a client cannot separate queueing from decoding, or
report time to first token. Looper's Performer page gives server queue percentiles for a whole run.

## Files

| path | purpose |
|---|---|
| `train.py` | the training loop and its flags |
| `step_trace/` | trace, summary, page, canary, reward fix, connections, on-demand sandbox |
| `lab/` | experiments |
| `results/` | forecasts, raw rows and reports |
| `docs/practices.md` | which inference and RL practices are applied, and which are not |
| `tests/` | offline tests with a stand-in trainer, sampler and grader |
