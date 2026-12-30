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
| Size the client's connection pool to its concurrency | Fixed in the recipe. A-B-B-A at 12 arrivals a second: acceptance p95 13 to 16 s on the SDK's pool, 2.3 to 3.7 s on 512 (`results/steady_pool.md`) |
| Hedge slow requests (*The Tail at Scale*) | **Not used:** it pays for duplicate generation; one 60 s stall in all runs |
| Quantization, distillation, speculative decoding, batching, parallelism (ch. 9) | **The provider's side.** A hosted sampler gives no control over them |

## RL with verifiable rewards

| Practice | Here |
|---|---|
| GRPO learns only from groups whose rewards differ | Counted every step; cost is reported per such group |
| Check the reward before trusting it | Known-answer canaries every step; `from __future__` fix; answers regraded when the machine slows |
| Watch truncation: a cut-off answer scored 0 is noise (DAPO, overlong filtering and soft penalty) | Measured (58% of first answers at 2,048) and counted per step. `--length-penalty` turns on the cookbook's soft penalty |
| DAPO's wider upper clip; Dr. GRPO's undivided advantage | `--loss dapo`, `--loss dr-grpo`, from Looper's SDK |
| DAPO's dynamic sampling: resample until every group can teach | **Not used:** costs more sampling; the informative share is measured first |
| Held-out set with a leak check, and an interval on the change | 279 LiveCodeBench problems, shingle overlap with a planted-copy control, paired bootstrap |

## Rule for changes

Both flags are off. One change at a time, a forecast committed before the run, and the same problems either side. Twenty
steps will not show which loss is better; they can show whether the trace moves as forecast.

## Before believing a gain (learned from the 20-step run)

- Score both models at a token limit neither should hit. A limit that cuts one of them more than the other measures length,
  not skill.
- Write the forecast and the rule for a surprising result before the run, and commit them.
- Repeat one measurement. The hosted sampler does not repeat at temperature 0, so one pass has noise that an interval over
  problems does not show.
