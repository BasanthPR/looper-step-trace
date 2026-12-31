# Inference and RL practices: what is applied here, and what is not

Sources: Chip Huyen, *AI Engineering* (2025), chapters 9 and 10, checked against the author's published
[chapter summaries](https://github.com/chiphuyen/aie-book/blob/main/chapter-summaries.md);
[DAPO](https://arxiv.org/abs/2503.14476) (Yu et al., 2025); Dean and Barroso, *The Tail at Scale* (CACM, 2013);
Little's law.

## Measuring

| Practice | Here |
|---|---|
| Separate latency, throughput and utilization; report percentiles (Huyen ch. 9) | Request p50 and p95, time to be accepted, tokens a second, most requests in flight, per step |
| Time to first token and time per output token (ch. 9) | **Not measurable:** the SDK returns a finished answer, with no stream and no server timings |
| Cost per useful result, not per token (ch. 9: throughput ties to cost) | Dollars per group that can teach |
| Traces that make failures traceable (ch. 10) | One trace a step, one row an attempt, one page |
| Load arrives at its own rate, and time counts from when a request was due | `lab/steady.py`: random arrivals, up then down |
| Little's law: requests in flight = arrival rate x time each takes | At 12 a second and about 20 s each, roughly 240 in flight, past a 100-connection client |
| Check client measurements against the server's | Looper's Performer page: queue p95 0.64 s, where the client saw 12.8 s to be accepted |

## Serving (the parts a client controls)

| Practice | Here |
|---|---|
| Prompt caching (ch. 9) | Measured: shared prefixes are cached and billed at a fifth of the price |
| Ask for n answers in one request | Measured: an eighth of the prompt tokens; 2x faster with 512-token answers, 1.25x with 2,048. **Not yet in the recipe** |
| Size the client's connection pool to its concurrency | Matters past 100 requests in flight. The 20-step run peaked at 64; an overlapped run sends 128. A-B-B-A at 12 arrivals a second: acceptance p95 13.0 and 16.5 s on the SDK's pool, 2.3 and 3.7 s on 512 (`results/steady_pool.md`) |
| Hedge slow requests (*The Tail at Scale*) | **Not used:** it pays for duplicate generation; one 60 s stall in all runs |
| Quantization, distillation, speculative decoding, batching, parallelism (ch. 9) | **The provider's side.** A hosted sampler gives no control over them |

## RL with verifiable rewards

| Practice | Here |
|---|---|
| GRPO learns only from groups whose rewards differ | Counted every step; cost is reported per such group |
| Check the reward before trusting it | Known-answer canaries every step; `from __future__` fix; answers regraded when the machine slows |
| Watch truncation: a cut-off answer scored 0 rewards brevity, not skill (DAPO's overlong filtering and soft penalty) | Measured (58% of first answers at 2,048) and counted per step. `--length-penalty` turns on the cookbook's soft penalty |
| DAPO's wider upper clip; Dr. GRPO's undivided advantage | `--loss dapo`, `--loss dr-grpo`, from Looper's SDK |
| DAPO's dynamic sampling: resample until every group can teach | Looper has it as `drop_tied_groups` in `train_rl_async`, and the Health RL recipe turns it on. **Not used here:** the problems were screened once instead. Tokens in groups that can't teach were 81% in the two-step trial and 17% in the main run, but the runs differ in length and in how far the model had trained, so the screen can't take all the credit |
| Leave cut-off answers out of the loss (DAPO, DeepCoder) | **Not done:** the recipe scores them 0, and the long run shows what that teaches |
| Overlap sampling with training (`train_rl_async`) | Tested at a policy lag of 0 and 1 in `results/overlap.md` |
| Held-out set with a leak check, and an interval on the change | 279 LiveCodeBench problems, shingle overlap with a planted-copy control, paired bootstrap |

## Rule for changes

`--loss` and `--length-penalty` are off by default. One change at a time, a forecast committed before the run, and the same problems either side. Twenty
steps will not show which loss is better; they can show whether the trace moves as forecast.

## Before believing a gain (learned from the 20-step run)

- Score both models at a token limit neither should hit. A limit that cuts one of them more than the other measures length,
  not skill.
- Write the forecast and the rule for a surprising result before the run, and commit them.
- Repeat one measurement. The hosted sampler does not repeat at temperature 0.
- Look at what the model does, not only its score. Tool use fell from 53% to 1% of attempts while the score rose. The stock recipe prints `turns`,
  which would have hinted at it, and my loop had left it out.
- Compare all the attempts before naming a cause. Leaving out the cut-off ones made the tool look bad when it was ahead.
- Search for the finding before writing it up. The shorter-answers effect had been published a month earlier.
