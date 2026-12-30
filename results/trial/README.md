# Two-step trial, 29 Dec 2026 (run 1229-181457, Looper job 9c776e98)

Two GRPO steps of 8 problems x 8 attempts, the recipe's defaults, 16 held-out problems before and after. About $0.47 by
token counts: training about $0.28, sampling about $0.17. Open `trace.html` for each step's timeline.

| | step 1 | step 2 |
|---|---|---|
| Rollout | 29.5 s | 39.6 s |
| Train and publish | 102 s | 30 s |
| Attempts right (of 64) | 6 | 15 |
| Cut off by the token limit | 57 | 40 |
| Problems that can teach (of 8) | 1 | 3 |
| Generated tokens in groups that cannot teach | 93% | 68% |
| Canary slowdown (guard trips at 1.5) | 1.17 | 1.03 |

## Gates for going on

| Gate | Result |
|---|---|
| Each step has a group that can teach | Yes, but only 1 of 8 in step 1 |
| Canaries pass | Yes; nothing graded again |
| Trace covers at least 95% of rollout time | Yes, 100%. Training is timed as one block, outside the trace |

## What it showed

- **Cut-off answers are the main problem.** 56 of 64 attempts in step 1 and 39 in step 2 hit 2,048 tokens on the first
  turn, so they never reached a test.
- **81% of generated tokens went to groups that cannot teach** (every attempt scored the same). Training tokens are billed
  at $0.75 a million, and 374,325 were billed against 420,413 sampled, so those groups are paid for in training too.
- **Looper's own `reward_group_nonzero_std_fraction` read 0.125 and 0.375**, the same as the trace's 1 of 8 and 3 of 8.
- Sampling was nearly all of each rollout. Grading and tools took little.
- The updates were very small: sampler KL about 0.0004, clip fraction under 0.03%.

## What it does not show

Anything about learning. Held-out went from 7 to 6 of 16 (one problem, interval -18.8 to 0 points), and the two steps
used different problems, so 6 and then 15 right is not improvement. No `__future__` program appeared.
