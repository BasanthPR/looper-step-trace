# The 20-step run, and why its headline number is not what it looks like (29 Dec 2026)

LiveCodeBench went from 84 to 111 of 279. The gain depends on the token limit. At the recipe's 2,048 tokens a turn the
base model is often cut off, and the trained model leads by 32 problems. With more room the lead shrinks: 9 at 6,144 tokens, and 7 behind at
16,384. Solving more within a real budget is an improvement. I have no clear evidence of better programming beyond that.

## The run

20 GRPO steps of 8 problems x 8 attempts on Qwen3.5-9B with LoRA rank 32, training on the 93 problems that passed the
[screen](../screen_select.md). 1,256 attempts, not 1,280: 93 does not divide by 8, so step 12 had 5 problems. LiveCodeBench, one greedy answer per problem, before and after. About $2.90.

    python train.py --train-file problems/train-mixed.json --steps 20 --token-budget 14000000

## What each step waited for

From the traces, with `python -m step_trace.waits results/long_run`. Means over five steps:

| Steps | Rollout | Median attempt done | Train and publish | Last attempt: sampling | Last attempt: grading, with its queue |
|---|---|---|---|---|---|
| 1-5 | 32.2 s | 20.9 s | 36.8 s | 30.6 s | 0.4 s |
| 6-10 | 30.7 s | 17.8 s | 19.8 s | 25.2 s | 5.2 s |
| 11-15 | 22.3 s | 13.8 s | 17.3 s | 20.5 s | 1.3 s |
| 16-20 | 24.0 s | 15.8 s | 18.0 s | 16.4 s | 7.1 s |

- **The two halves take turns.** Rollouts took 546 s and training 460 s. After the first step it is 58% and 42%, and in this
  loop neither starts until the other is done. These are the client's times: they don't show whether Looper's GPUs were idle. It is the largest thing to fix. [Overlapping them](../overlap.md) made steps 1.78 times faster.
- **Then the slowest answer.** Half the attempts were done 9.4 s (median) before the last one, about 40% of a rollout. In 18
  of 20 steps the last attempt spent longer sampling than being graded.
- **Then this machine.** As answers got shorter they finished closer together, and the wait for one of 8 graders grew.
- **The first step's training took about 90 s**, later ones about 20. I don't know why.
- **Training time follows the tokens:** 12 s plus 128 s per million generated tokens. Fitted on steps 2 to 10, it is off by
  8% (median) on steps 11 to 20. The same kind of line from the longest attempt to the rollout is off by 21%, too rough to use.
  Steps 5, 10, 15 and 20 also save a checkpoint inside the timed call. They took 1 to 4 s more than a line through the other steps gives,
  and that line is 9 s plus 164 s per million.

Starting tool sandboxes on demand, in alternating steps, showed no gain: rollouts averaged 27.9 s with it and 25.8 s without.
That comparison was not fair. Those steps drew longer answers, and a sandbox started on demand held one of the 8 graders and was
counted as tool time (median 0.32 s against 0.22 s). The code now starts it outside the grader queue and times it as a start; it has not been measured again.

## The model stopped using its tool

The recipe gives the model a tool that runs its program. By the end it had almost stopped calling it.

| | Steps 1-9 | 10-12 | 13-15 | 16-20 |
|---|---|---|---|---|
| Attempts that called the tool | 305 of 576 (53%) | 67 of 168 (40%) | 14 of 192 (7%) | 4 of 320 (1%) |
| Right, with the tool | 202 of 305 (66%) | 41 of 67 (61%) | 10 of 14 | 3 of 4 |
| Right, without it | 120 of 271 (44%) | 70 of 101 (69%) | 129 of 178 (72%) | 234 of 316 (74%) |
| Cut off by the token limit, without it | 115 of 271 | 6 of 101 | 5 of 178 | 6 of 316 |
| Ran out of turns, and of those right | 87, 3 | 22, 2 | 3, 0 | 1, 0 |

It is not the choice of problems: on the 31 problems seen both early and late, use fell from 140 of 248 attempts to 3 of 248.

**At first the reward favoured the tool.** In steps 1 to 9, tool users scored above their group's mean (+0.17 standard deviations) and
the others below it (-0.18), largely because direct answers were often cut off. By steps 10 to 12 answers were shorter, few were cut off, and
that advantage was gone (-0.03 against +0.03).

**What was left against the tool may be the two-turn limit.** An attempt that spends its last turn on a tool call can't answer
afterwards, and those were right 5 times in 113. In step 12, 12 of the 18 tool attempts ended that way, and use fell from 18 of 40
attempts to 8 of 64 in the next step. That is suggestive, no more: step 12 had only 5 problems, and use was already falling by step 10. Shorter answers in
general, or less exploration, could do the same. A run with a third turn would test it; I have not done one.

These are averages over groups with mixed scores, the only ones GRPO learns from, using the sample standard deviation as Looper does.

*Corrected twice.* I missed the drop when I first wrote the run up, and a review found it in the traces. The stock recipe prints `turns`, which would have hinted at it, but my loop did not. I then wrote that the reward had
taught the agent to skip testing from the start. That compared only some of the attempts, and the table shows it is wrong for steps 1 to 9.
`used_tool` is now printed every step.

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

I should have seen it coming. Scoring cut-off answers 0 at 2,048 tokens rewards short answers directly.
[DAPO](https://arxiv.org/abs/2503.14476) and [DeepCoder](https://www.together.ai/blog/deepcoder) leave cut-off answers out of
the loss, and DeepCoder trains with 16,000 tokens or more.

The canaries stayed under the guard (1.05 and 1.11 during the benchmarks, at most 1.3 in training), nothing was graded
again, and no training problem repeats a held-out one. Groups that could teach nothing held 17% of the generated tokens,
against 81% in the two-step trial with unscreened problems.

## The check

Both models wrote fresh answers at 2,048 and at 6,144 tokens, with the rule written first
([recheck_forecast.md](../recheck_forecast.md)): no claim of better programming unless the trained model is clearly ahead at
6,144.

| Of 279 problems | 2,048 base | 2,048 trained | 6,144 base | 6,144 trained |
|---|---|---|---|---|
| Solved | 79 | 111 | 107 | 116 |
| Cut off | 172 | 59 | 129 | 23 |
| Mean generated tokens | 1,718 | 1,042 | 4,008 | 1,465 |

At 2,048 the change is +11.5 points (6.8 to 16.5). At 6,144 it is +3.2 (-2.2 to +8.2). The gain is 8.2 points smaller with
more room (2.5 to 14.0, same problems), which is the direct evidence that it depends on the limit. Of the 41 problems the trained
model gained at 2,048, the base model had been cut off on 29. On the 105 where neither was cut off, it won 12 and lost 9. An interval that includes
zero does not show there is no gain: 279 problems would usually miss a true gain of 3 points.

**All of the +9 at 6,144 comes from problems the base model still could not finish:**

| Problems, at 6,144 tokens | Base solved | Trained solved |
|---|---|---|
| 150 where the base model finished | 107 | 100 |
| 129 where the base model was cut off | 0 | 16 |

Choosing problems by whether the base model finished favours it, so 100 against 107 does not prove harm (15 gained, 22 lost).
But it means "about as accurate" holds only up to 6,144 tokens. I had expected 6,144 to cut almost nothing, against my own
earlier [length study](../lengths.md), where 17 of 48 answers reached it.

A longer turn needs a longer episode, so the turn limit is not the only thing that moves. The episode limit was 8,192, 12,288 and 22,528 tokens
in the three checks.

### With 16,384 tokens

Run a day later, forecast and rule first ([recheck_16k_forecast.md](../recheck_16k_forecast.md)), about $1.24:

| Of 279 problems | 2,048 | 6,144 | 16,384 |
|---|---|---|---|
| Base solved (cut off) | 79 (172) | 107 (129) | 121 (77) |
| Trained solved (cut off) | 111 (59) | 116 (23) | 114 (16) |
| Trained minus base, points | +11.5 (6.8 to 16.5) | +3.2 (-2.2 to +8.2) | -2.5 (-7.9 to +2.9) |
| Mean tokens, base and trained | 1,718 and 1,042 | 4,008 and 1,465 | 7,716 and 2,455 |

By the rule this is **undecided**: the interval reaches below -5 and above 0, so I can claim neither a loss nor "as good". What is
clear is the trend. From 2,048 to 16,384 tokens the trained model's lead falls by 14.0 points (8.2 to 20.1). More room helped
the base model at each step (79, 107, 121) and stopped helping the trained one after 6,144.

The forecast held: base 121 (forecast 118 to 130), trained 114 (114 to 120), change -2.5 (-2), base cut off 77 (50 to 90). It wrote
32% as many tokens, where I expected about a quarter.

The two-turn limit shows here too. Of the base model's answers, 41 ended by running out of turns, one of them right. The
trained model had 2. So part of what the base model loses, even with this much room, is the turn limit and not its programming, and
the comparison may still flatter the trained model.

## Shorter answers

At 6,144 the trained model generated 37% as many tokens as the base model (95% interval 32% to 41%). That figure leans on the
base model's cut-off answers. On the 85 problems both solved, mean length went from 1,251 to 530 tokens and the median from
780 to 471. At 16,384 the share was 32% (26% to 38%), and on the 88 problems both solved, 1,600 against 574 tokens. The
6,144 figures were noticed afterwards; all of it is one training run.

This is a known effect. *Budget Internalization* ([arXiv 2611.26172](https://arxiv.org/abs/2611.26172), November 2026)
trained three small models, one of them Qwen3.5-4B, under a fixed limit: they beat the base model near that limit and fell
behind it with more room. This run has the same shape and is one small case of it, on a 9B model, trained on code with thinking off, through a hosted service.

## Greedy decoding does not repeat

[repeat.json](../repeat.json): 16 prompts sent twice to the base model at temperature 0, one turn and no tools, gave 5
identical replies, and one pair differed from the first token.

Running the benchmark again at 2,048 changed the verdict on 36 of 279 problems for the trained model (18 up, 18 down, so still 111) and on
23 for the base model (9 up, 14 down, so 84 became 79). For the base model the setup differed too: the run served it
through the trainer with an untrained LoRA, and the check served it as a plain base model. The intervals above cover noise that is independent from answer to answer. They do not cover
another training seed, or anything that shifts a whole batch together. I don't know the cause here; in other serving
systems, results that depend on [what else is in the batch](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) do this.

## Limits

- One run and one seed. No control run with the unscreened problems, so nothing here is credited to the screen.
- Training problems were chosen by the base model's own results.
- LiveCodeBench answers are one greedy sample each.
- The run did not save the trainer's own diagnostics (KL, clipping, gradient norm). `train.py` does now.
- "Better" at 2,048 is still true in the narrow sense: more problems solved for someone who serves this model with that limit.

## Files

`report.json`, `steps.csv`, `trace.html`, `waits.md`, `waits.json` and one `stepNNN.json` a step. The check is
`lab/recheck.py`, `results/recheck.json` and `results/recheck_16k.json`.
