# Forecast: is the benchmark gain real? (written 29 Dec 2026, before the check)

The 20-step run moved LiveCodeBench from 84 to 111 of 279. Over the same steps, training attempts cut off at 2,048
tokens fell from 32 of 64 to none. A greedy answer that hits the limit is scored wrong without running, so a model that
only learned to be brief would score higher.

**Check.** Base model and final checkpoint on the same 279 problems, greedy, at 2,048 and at 6,144 tokens a turn.

| Solved of 279 | Forecast |
|---|---|
| Base at 2,048 (repeat of the run's first measurement) | 80 to 88 |
| Trained at 2,048 (repeat of the second) | 107 to 115 |
| Base at 6,144 | about 120 |
| Trained at 6,144 | about 118 |

**Rule, fixed now.** If trained minus base at 6,144 has a 95% interval that includes zero or lies below it, the result is
reported as "learned to answer within the limit", with no claim of better programming. Only an interval wholly above
zero counts as a gain that survives the limit.
