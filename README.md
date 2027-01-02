# looper-step-trace

I trained a small coding agent with reinforcement learning on [Looper](https://looper.goaly.ai/wiki/index.html), Goaly's hosted
post-training service, and recorded what every training step was waiting for. I wanted to answer two questions:

1. Where does the time in a step go, and can I predict what a change will save before paying to try it?
2. When the benchmark goes up, what did the model learn?

What I found, in short:

- **Steps ran 1.78 times faster** when the next batch was sampled while the last one trained. I had forecast 1.6. Training itself got 13%
  slower with the two running side by side. ([test](results/overlap.md))
- **The benchmark went from 84 to 111 of 279, and the gain depended on the token limit.** With more room to answer, I could no longer show
  that the trained model was better. ([check](results/long_run/README.md#the-check))
- **The agent almost stopped calling its testing tool,** from 53% of attempts in steps 1 to 9 to 1% in steps 16 to 20, while its score went up.
  ([details](results/long_run/README.md#the-model-stopped-using-its-tool))

It is one training run and a four-run speed test, for about $16 of Looper credit. [What it doesn't show](#what-it-doesnt-show) matters as much
as the list above.

## The setup

The base is the [Looper cookbook](https://github.com/goalyinc/looper-cookbook)'s `code_rl` recipe. A model gets a programming problem and
two turns. It can run its program with a testing tool, then it answers, and hidden tests decide whether the answer earns 1 or 0. Eight attempts
at each of eight problems make a step. GRPO then raises the odds of whatever the better attempts in each group of eight did.

![One training step: sampling and training on Looper, testing and grading in local Docker](docs/figures/training_step.svg)

| Part | What I used |
|---|---|
| Model and method | Qwen3.5-9B, LoRA rank 32, GRPO, 2,048 tokens a turn, thinking off |
| Training problems | 93 from [DeepCoder](https://www.together.ai/blog/deepcoder), [screened](results/screen_select.md) for ones the base model solves sometimes |
| Main run | 20 steps, 1,256 attempts, about 24 minutes, about $2.90 |
| Benchmark | 279 LiveCodeBench problems, one greedy answer each, before and after |

**Looper and its cookbook provide** the model, GRPO, the training service, the rollout and both training loops, including the one that overlaps.
**This project adds** the per-attempt trace, the replay that predicts step time, the test of that prediction, the checks on the benchmark
result, and some guards around the recipe.

## 1. What was a step waiting for?

I started with a trace: for every attempt, when it was sent, accepted, answered, run and graded. Each step becomes
[one timeline](results/long_run/trace.html) (download it and open it in a browser).

In the main run, the rollout and the training took turns. After the first step, 58% of the time went on finishing the 64 attempts and 42% on
training and publishing the new weights. Within a rollout, the wait was mostly for the slowest answers: half the attempts were done
9.4 s (median) before the last one. ([breakdown](results/long_run/README.md#what-each-step-waited-for))

The obvious fix is to sample the next batch while the last one trains. It isn't a new idea. [AReaL](https://arxiv.org/abs/2505.24298) is built
on it, Goaly has [written about it](https://goaly.ai/blog/post-training-rl-infra), and the cookbook ships it as `train_rl_async`. What I didn't
know was how much it would save on this workload.

## 2. Predict, then test

I replayed the recorded times through the asynchronous loop's rules, and it said 1.93 times faster. The replay assumes that two batches never
get in each other's way, which seemed optimistic, so the [forecast I committed](results/overlap_forecast.md) was 1.6, with a range of 1.3 to
1.9. I also wrote down the rule: claim a speedup only if both overlapped runs beat both of the others.

![Timeline of steps 3 to 7 at policy lag 0 and 1](docs/figures/overlap.svg)

*The first run at each setting. The table has both.*

| Mean of steps 3 to 7, two runs each | Policy lag 0 | Policy lag 1 |
|---|---|---|
| Seconds a step | 53.1 | 29.8 |
| Trainer waiting for attempts | 30.1 s | 4.0 s |
| Training and publishing weights | 22.9 s | 25.8 s |
| Groups GRPO can learn from, all 7 steps | 98 of 112 | 98 of 112 |

A policy lag of 1 lets a batch be sampled with weights one update old. Both columns ran in `train_rl_async`, so only the lag differs. The
stock `train_rl` loop also takes turns, but I didn't time it in this test.

The speedup was 1.78 times. Two caveats belong next to it. The first step took about 130 s either way, so a whole seven-step run was 1.47
times faster. And training took 13% longer when it shared the service with sampling. Slightly longer batches explain some
of that, not all. From outside I can't tell whether the update, the weight publication or the sampler is what they compete for.
([full result](results/overlap.md))

After this change a step is about 87% training. Making sampling faster still would gain very little.

## 3. The benchmark went up. Was the model better?

After 20 steps LiveCodeBench went from 84 to 111 of 279. I had forecast a change of no more than 3 points either way and got 9.7. I had also
written down what I would do with a surprise like that: rerun before believing it.

The recipe stops an answer at 2,048 tokens and scores it 0. So I had both models answer everything again, at that limit and at two larger ones.

![Problems solved by each model at three token limits](docs/figures/token_limits.svg)

| Tokens a turn | Base | Trained | Difference in points (95% interval) | Base answers cut off |
|---|---|---|---|---|
| 2,048 (the recipe's) | 79 | 111 | +11.5 (6.8 to 16.5) | 172 |
| 6,144 | 107 | 116 | +3.2 (-2.2 to 8.2) | 129 |
| 16,384 | 121 | 114 | -2.5 (-7.9 to 2.9) | 77 |

Of the 41 problems the trained model gained at 2,048 tokens, the base model had been cut off on 29. The training did something useful: with a
2,048-token budget, this model solves more problems. But most of what I can see is a model that learned to finish in time. I can't claim
that it programs better, and with 279 problems I can't rule out a small real gain or loss at the larger limits.

This has a name. *Budget Internalization* ([Zavidnyi et al., November 2026](https://arxiv.org/abs/2611.26172)) reports the same shape on smaller
models. I found the paper after seeing the result. Mine is one small case of it, on a 9B model trained through a hosted service.

## 4. What the score didn't show

![Share of attempts that called the testing tool at each training step](docs/figures/tool_use.svg)

By the end the agent had almost stopped calling the tool that runs its code. I missed this in my first write-up. The score was going up, and
my training loop had dropped `turns`, a number the stock recipe prints that would have hinted at it. My first explanation, that the
reward had punished the tool all along, was wrong too. In steps 1 to 9 the attempts that used the tool scored better than the rest of their groups.

I don't know the cause. The two-turn limit is my main suspect, because an attempt that spends its last turn on a tool call can't answer
afterwards. A run with a third turn would test that. `used_tool` is now printed at every step.

## 5. Do the same checks work on other recipes?

I ran them on the other three in Goaly's Recipe Hub.

- **Translation** ([`translation-sft`](results/transfer/translation_what_happened.md)). The five example pairs took the training loss to 0.0007 and made the
  translations worse, on 500 everyday and 500 news sentences.
- **2048** ([`openenv-2048`](results/transfer/game2048_what_happened.md)). 40 steps of the recipe raised the 24-move score and whole games too. I had
  doubted the second, and I was wrong.
- **2048 with my own reward.** I added the value of the last board, so the 24-move cap wouldn't cut the game off. The reward climbed and the 24-move score fell
  from 112 to 17: the model had learned that not moving costs nothing. A player that never moves scores as well as a good one under that reward. I had left
  out the discount that the [method I cited](https://arxiv.org/abs/1712.00378) relies on. A charge for each missed move fixed the collapse, checked for free
  first. Whole games then rose to 2,115 against the recipe's 1,892, too small a gap to call, while the 24-move score stayed clearly below the recipe's. I'd
  keep the recipe's reward.
- **2048 with a shorter board** ([result](results/transfer/game2048_what_happened.md#a-shorter-board)). The recipe resends every earlier board on every move.
  Dropping the fields its prompt never names cut prompt tokens by 31% and the cost of playing by 29%, with no clear change in score on 64 boards.
- **Health** ([`healthbench`](results/transfer/health_what_happened.md)). It needs graders from outside Goaly, so I asked whether a model on Looper could
  grade instead. On 1,000 physician-graded rubric checks, a 35B agreed with physicians about as well as they agree with each other (macro F1 0.652 and
  0.655). On strict factual accuracy it passed 9% of answers where physicians passed 85%.
- **Health, trained** ([forecasts and result](results/transfer/health_rl_what_happened.md)). I then ran the recipe's training with its judge on Looper. After
  60 steps the HealthBench score on 200 held-out conversations rose 1.4 points, within noise. A second grader from another model family scored the same
  answers 11 points lower than the first, before and after training alike. Here the choice of grader moved the score more than the training did.

## What broke along the way

| What happened | What I did |
|---|---|
| The grader's sampler was gone from a live session before its first request | Open it at the first request, and again if it is dropped |
| Three attempts at the shorter-board test lost their session before any result was saved | Save each game as it ends, so a rerun plays only what is missing |
| A Looper session expired during a 15-minute final test, and weights I had not yet saved were lost | Save the weights before the test, with a check that holds the order |
| In the first trial 81% of the generated tokens went to groups where every attempt scored the same, which teach GRPO nothing | Screened 300 problems and kept the 93 the base model solves sometimes. The main run wasted 17%, though it differed in other ways as well |
| Past 100 requests in flight, requests waited up to 16.5 s (p95) just to be accepted | Traced it to the HTTP client's default of [100 connections](https://www.python-httpx.org/advanced/resource-limits/). With 512 it was 2.3 to 3.7 s. This was a separate [load test](results/pool_what_happened.md); the main run never had more than 64 in flight |
| With 24 or more graders on 8 CPUs, [correct programs timed out and scored 0](results/grader_load_forecast.md) | Grade 8 at a time, with a known-good program running beside them. If it slows past 1.5 times, that step is graded again |
| Correct programs that begin with `from __future__` fail in the grader, a gap the recipe's own README lists | Moved those lines to the top before grading ([fix](step_trace/future.py)) |
| At temperature 0, only 5 of 16 prompts [gave the same answer twice](results/repeat.json) | Stopped treating one benchmark score as exact. [Batching](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) causes this on other systems; I don't know the cause here |

## What it doesn't show

- **Whether a policy lag of 1 is safe.** The overlapped runs had fewer correct attempts, 410 of 896 against 455. Older weights would explain some
  of that while the model is improving fast. Seven steps can't separate it from real harm.
- **Anything about seeds.** One training run, one seed. The speed test is two runs a side on a shared service.
- **What Looper's GPUs were doing.** Every time here was measured from the client.
- **Kernels, the serving engine or multi-node training.** Those are on Looper's side of the API.

## What I'd do next

1. Run lags 0 and 1 for long enough to compare what the models learn, scored at two token limits. Speed only counts if the learning holds.
2. Find what slows training beside sampling. That needs server timings for the update, the publication and the samples in flight.
3. Repeat the main run with a third turn and see whether the agent keeps testing its code.
4. Score the 2048 recipe over whole games at each check, not only its 24 moves. With the fixed reward, the two ranked the trained models differently.
5. Score the health model on about 700 conversations, which is what a 1.4-point gain needs, before training it longer.
6. Give grading its own queue. [SandWeaver](https://arxiv.org/abs/2612.11230) separates the tool calls an agent waits on from the grading that can wait.
   In my traces grading mattered more as the answers got shorter.

## How I worked

I treated the training step as one system: find what it waits for, change one thing, and check that the result means what it seems to mean.

- **Measure first.** I traced whole steps before trying to speed anything up. Sampling and training were taking turns, so that is what I changed, and the
  speed test changes only that.
- **Forecast before paying.** Where I had a prediction, I committed it, and the rule for judging it, before the paid run. The misses are in the
  [experiment log](docs/experiments.md).
- **Doubt good news.** LiveCodeBench went from 84 to 111 of 279. I ran both models again with more room to answer, and the lead was gone.
- **Fail for free.** The training loop and the comparison experiments also run start to finish in the tests, against stand-ins for Looper.
  Spending caps are in the code.
- **Keep the evidence.** The figures are drawn from the recorded rows, and a test fails if they stop matching.
- **Ask to be proven wrong.** I directed coding agents on the build and set separate ones to attack it. Those reviews caught the drop in tool use, a wrong
  explanation and a mislabelled baseline. The corrections are written where the mistakes were.

The choices that shaped the project, and what I gave up for each, are in [design decisions](docs/decisions.md).

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Docker. The tests and the analysis of the saved results are free and need no account:

```bash
uv sync
uv run python -m unittest discover -s tests
uv run python -m step_trace.waits results/long_run    # what each step waited for
uv run python -m lab.overlap forecast                 # the replay behind the forecast
uv run python -m lab.figures                          # redraw the figures
```

The rest spends Looper credit. Set `LOOPER_API_KEY` in your shell, never in a file here.

```bash
uv run python train.py --steps 2 --save-every 2                         # two-step trial, about $0.50
uv run python -m lab.screen select                                      # pick training problems, about $1
uv run python train.py --train-file problems/train-mixed.json \
    --steps 20 --token-budget 14000000                                  # the main run, about $3
uv run python -m lab.recheck runs/<time>/report.json --out results/my_recheck.json    # at other limits, about $1
```

A run writes one trace per step, `steps.csv`, `report.json` and `trace.html` to `runs/<time>/`. The first run downloads the problems, including
2.4 GB of LiveCodeBench tests. `--resume` continues from a checkpoint and refuses if the problems have changed.

## Where things are

| Path | What it is |
|---|---|
| [`train.py`](train.py) | The training loop, with the trace, the guards and the before-and-after benchmark |
| [`step_trace/`](step_trace) | Recording, the step-time breakdown, the timeline page and the fixes to the recipe |
| [`lab/`](lab) | One script per experiment |
| [`results/`](results) | Forecasts, raw rows and write-ups |
| [`docs/`](docs) | [Experiment log](docs/experiments.md), [design decisions](docs/decisions.md), [practices used and not used](docs/practices.md) |
| [`tests/`](tests) | Offline tests |

## Sources

- Looper cookbook: [recipes and training loops](https://github.com/goalyinc/looper-cookbook). Goaly: [Beyond Async RL](https://goaly.ai/blog/post-training-rl-infra)
- Fu et al., [AReaL](https://arxiv.org/abs/2505.24298), 2025. Yao et al., [SandWeaver](https://arxiv.org/abs/2612.11230), 2026
- Zavidnyi et al., [Budget Internalization](https://arxiv.org/abs/2611.26172), 2026. Yu et al., [DAPO](https://arxiv.org/abs/2503.14476), 2025
- Thinking Machines, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), 2025
- Arora et al., [HealthBench](https://arxiv.org/abs/2505.08775), 2025
- Chip Huyen, *AI Engineering*, 2025. Dean and Barroso, *The Tail at Scale*, 2013

Apache 2.0, like the cookbook it builds on.
