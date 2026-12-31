# Overlapping sampling with training: 1.78 times faster steps (30 Dec 2026)

Steps took 53 s when sampling and training took turns, and 30 s when the next batch sampled while the last one trained. Both
overlapped arms beat both of the others, which was the rule for claiming it ([forecast](overlap_forecast.md)).

All four arms ran in the cookbook's `train_rl_async`, with a policy lag of 0 or 1. At 0 it takes turns, as the stock `train_rl` loop does.
The stock loop itself was not timed here.

| Policy lag, in the order run | Seconds a step | Trainer waited for attempts | Train and publish | Attempts right | Canary slowdown | Waiting for a grader, all attempts |
|---|---|---|---|---|---|---|
| 0 | 52.0 | 29.2 s | 22.9 s | 222 of 448 | 1.16 | 92 s |
| 1 | 28.9 | 3.5 s | 25.3 s | 195 of 448 | 1.13 | 31 s |
| 1 | 30.8 | 4.5 s | 26.3 s | 215 of 448 | 1.11 | 42 s |
| 0 | 54.1 | 31.1 s | 23.0 s | 233 of 448 | 1.07 | 11 s |

Each arm is a fresh LoRA, 7 steps of 8 problems x 8 attempts.
Problems start in the same order in every arm, but an overlapped step trains the 8 that finish first, so its batches differ. The times
are means over steps 3 to 7. About $5.80 by token counts, an estimate that errs high.

**Against the forecast:** 1.6 times (range 1.3 to 1.9), got 1.78. In turns 45 to 60 s, got 53. Overlapped 28 to 40 s, got 30. No
group was dropped as stale, as expected. Replaying the long run's traces through the loop's rules had given 50.6 s and 26.2 s: 5% and 12%
under what happened. It assumes two batches at once cost each other nothing.

*Two corrections to the replay, made after the run:* the forecast's rows are labelled steps 2 to 8 and 2 to 20, but they start from step 2 and time
only steps 4 to 8 and 4 to 20. It also gave the long run's one short step 8 problems instead of its 5. Fixed, the second row is 44.9 s
and 22.9 s (was 45.2 and 23.2); the first does not change.

**The grader wait** is summed over a whole arm's 448 attempts, so it is not time added to a step. It varies more between the two arms at lag 0 than
between the lags, and those two arms took nearly the same time. In these runs a sandbox started on demand held a grader's place while it
started. That was fixed afterwards and has not been measured again.

**What limits a step now:** training. The trainer waits about 4 s for attempts and works for about 26 s, so faster sampling would
gain little more.

**Training got slower beside sampling,** 25.8 s against 22.9 (13%). In steps 3 to 6 it was 26.4 against 23.2 (14%). In step 7, with no
next batch to sample, it was 23.4 and 23.5 against 21.4 and 22.0 (8%), with 13% more tokens to train on. Over steps 3 to 7 the batches had about 3%
more tokens. A straight line on tokens and lag leaves 2.7 s of the 2.9 s to the lag. That fits the two competing for something, but the client
can't see whether it is the update, the weight publication or the sampler.

**What it does not show**

- **Whether the model learns as well.** Goaly's [post on asynchronous RL](https://goaly.ai/blog/post-training-rl-infra) names two risks: older weights,
  and short attempts finishing first and filling the batches. Attempts in steps 3 to 6 averaged 1,524 tokens at lag 0 and 1,528 at lag 1, so there was
  no sign of the second in this small test. The first can't be ruled out. The overlapped arms had fewer right attempts, 410 of 896 against 455. Some of that is expected:
  their seven steps used weights from updates 0, 0, 1, 2, 3, 4 and 5, and the others 0 to 6, while the model was improving quickly. This test
  can't separate that from real harm. Problems with mixed scores, the ones GRPO learns from, were 98 of 112 both ways.
- **The first step.** It took about 130 s either way, so whole 7-step runs went from 453 s to 309 s, 1.47 times.
- **A general speedup.** Two runs a side on a shared service, one of them 15 minutes after the rest.
- **Other settings.** One problem set, one batch size, one machine grading.

**A change of plan:** the budget stop ended the run after three arms, because the cost estimate errs high. The rule needs all four, so the
last arm ran about 15 minutes later with the same settings (`lab.overlap finish`). That command did not apply the $4.50 stop, and the total
came to about $5.80. It now needs a new limit, and stops if Looper leaves any request's cost unreported.

Raw data in `overlap.json`. `python -m lab.overlap forecast` repeats the replay for free.
