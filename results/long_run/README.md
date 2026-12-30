# The 20-step run, and why its headline number is not what it looks like (29 Dec 2026)

LiveCodeBench went from 84 to 111 of 279. Most of that is the model learning to finish inside the 2,048-token limit.
When both models get 6,144 tokens, the gap shrinks to 107 against 116, and I can't tell that apart from no change.

## The run

20 GRPO steps of 8 problems x 8 attempts on Qwen3.5-9B with LoRA rank 32, training on the 93 problems that passed the
[screen](../screen_select.md). 1,256 attempts. LiveCodeBench, one greedy answer per problem, before and after. About $2.90.

    python train.py --train-file problems/train-mixed.json --steps 20 --token-budget 14000000

## Against the forecast

The forecast is in [long_run_forecast.md](../long_run_forecast.md), committed before the run.

| | Forecast | Got |
|---|---|---|
| Problems with mixed scores per step (of 8) | 5 | 6.05 |
| Attempts cut off | about 35% | 11% (32 of 64 in step 1, none in step 20) |
| Time per step | 70 to 90 s | 46 s median, 125 s for the first |
| Whole run | 40 to 60 minutes | about 24 minutes |
| Cost | about $6 | about $2.90 |
| LiveCodeBench before | 25% to 40% | 30% |
| LiveCodeBench change | -3 to +3 points | +9.7 (95% interval 5.0 to 14.3): wrong |
| Same problem, second visit (64 problems) | up 0 to 5 points | up 15.8 (10.5 to 21.3): wrong |

The canaries stayed under the guard (1.05 and 1.11 during the benchmarks, at most 1.3 in training), nothing was graded
again, and no training problem repeats a held-out one.

## The check

A greedy answer that hits the limit is scored wrong without being run, and cut-offs had all but vanished during training.
So both models were graded again at 2,048 and at 6,144 tokens, with the rule written first
([recheck_forecast.md](../recheck_forecast.md)): no claim of better programming unless the trained model is clearly ahead at
6,144.

| Of 279 problems | 2,048 base | 2,048 trained | 6,144 base | 6,144 trained |
|---|---|---|---|---|
| Solved | 79 | 111 | 107 | 116 |
| Cut off | 172 | 59 | 129 | 23 |
| Mean generated tokens | 1,718 | 1,042 | 4,008 | 1,465 |

At 2,048 the change is +11.5 points (6.8 to 16.5). At 6,144 it is +3.2 points (-2.2 to +8.2). The interval includes zero,
so the rule says: the model learned to answer within the limit. Of the 41 problems newly solved at 2,048, 29 were ones
where the base model had been cut off.

The check was not as clean as I planned. I expected 6,144 to cut almost nothing, but the base model still hit it on 129
problems. Some of the remaining 3 points may be brevity too.

## What did change, noticed after the fact

This was not forecast, so treat it as a lead to test, not a result.

At 6,144 the trained model generated 37% as many tokens as the base model (95% interval 32% to 41%) and solved at least as
many problems, within the interval above (which allows a loss of up to 2 points). Solved problems per million generated
tokens went from 96 to 284. On the 149 problems where both models finished, mean length fell from 2,105 to 714 tokens,
though choosing problems by outcome makes that last figure descriptive only.

For serving, shorter answers at about the same accuracy would matter: sampled tokens cost $0.41 a million here against
$0.15 for prompt tokens, and a shorter answer also returns sooner.

## Greedy decoding does not repeat

Temperature 0 did not give the same reply twice. [repeat.json](../repeat.json): 16 prompts sent twice to the base model, one
turn and no tools, gave 5 identical replies, and one pair differed from the first token.

It moves the benchmark. Grading the same models again at 2,048 gave the same verdict on 256 of 279 problems (base) and 243
(trained), and the base total went from 84 to 79. A single pass carries a few problems of noise that the intervals above,
which only resample problems, do not include. I don't know the cause. In other serving systems, results that depend on what
else is in the batch can do this.

## Limits

- One run and one seed. No control run with the unscreened problems, so nothing here is credited to the screen.
- Training problems were chosen by the base model's own results.
- LiveCodeBench answers are one greedy sample each.
- "Better" at 2,048 is still true in the narrow sense: more problems solved for someone who serves this model with that limit.

## Files

`report.json`, `steps.csv`, `trace.html` and one `stepNNN.json` a step. The check is `lab/recheck.py` and
`results/recheck.json`.
