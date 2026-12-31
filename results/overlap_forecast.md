# Forecast: does overlapping sampling with training make steps faster? (30 Dec 2026, before the run)

**Why.** In the long run, training and publishing took 460 s and rollouts 546 s, in turns. Each side sat idle while the
other worked. The cookbook's `train_rl_async` lets one more batch sample while a step trains.

**What runs.** `lab.overlap run`: the same loop with a policy lag of 0 (the recipe's order) and 1, in the order 0, 1, 1, 0.
Each arm is a fresh LoRA, 7 steps of 8 problems x 8 attempts, same problems, same order. Seconds a step are counted from
the end of step 2, because the first step pays a start-up cost. Budget: stops before an arm that could pass $4.50.

**From the replay** (`lab.overlap forecast`, the long run's recorded times put through the loop's rules):

| Steps replayed | In turns | Overlapped | Speedup |
|---|---|---|---|
| 2 to 8 | 50.6 s | 26.2 s | 1.93 |
| 2 to 20 | 45.2 s | 23.2 s | 1.95 |

The replay assumes two batches at once cost each other nothing. They share 8 graders and one sampler, so I expect less.

**Forecast:** 1.6 times faster, range 1.3 to 1.9. In turns 45 to 60 s a step, overlapped 28 to 40 s. No group dropped as
stale. The mean policy lag about 1 step.

**Rule.** I claim faster steps only if both overlapped arms beat both arms in turns. If a canary slows past 1.5, the
rewards in that arm are suspect and I say so. Seven steps say nothing about how well the model learns from attempts one step
old, so there is no claim about quality either way.
