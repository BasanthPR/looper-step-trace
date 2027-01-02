# Forecast: nine training runs (1 January 2027, before any of them started)

Three things in this repo rest on a single run. This experiment repeats them.

| Setup | Policy lag | Turns | What it isolates |
|---|---|---|---|
| in-turns | 0 | 2 | the recipe's schedule |
| overlap | 1 | 2 | against in-turns, only the lag differs |
| third | 1 | 3 | against overlap, only the turn limit differs |

Three runs of each, 20 steps a run, on the same 93 problems. Each setup runs first, second and third once. All nine use `train_rl_async`, so the loop is the
same code. Each final model answers all 279 LiveCodeBench problems at 2,048 and at 16,384 tokens a turn, with the turns it was trained with. The seed sets
the order of the training problems. Looper's sampling has no seed here, so two runs would differ even with the same one.

**1. Does training on weights one step old cost anything?** The overlapped runs in the speed test had fewer correct attempts, 410 of 896 against 455. I think most
of that is old weights being graded while the model improves. I forecast a final difference within 3 points either way at both limits.

Rule: I call the lag safe here only if the whole 95% interval at 2,048 tokens is above -5 points. If the interval crosses -5, the answer is "I can't tell",
even if the two means are equal.

**2. Does the token-limit result repeat?** I forecast that every in-turns run beats the base model by at least 5 points at 2,048 tokens, and that at 16,384
the interval for the three together holds 0.

Rule: if any in-turns run gains less than 5 points at 2,048, the README's headline becomes the range over runs, not the first run's number.

**3. Does a third turn keep the agent testing its code?** With two turns, an attempt that tests its program must get the answer right on the next turn. With three it
can test, fix and answer. I forecast tool use in the last 320 attempts below 10% in both two-turn setups and above 20% with three turns. This is the forecast
I trust least.

Rule: I call the turn limit a cause only if all three third-turn runs use the tool more, in their last 320 attempts, than all three overlap runs.

**4. Is the faster loop still faster over 20 steps?** 1.5 to 1.9 times, from seconds a step after the second.

**Limits known in advance.** Three runs a side is few. [Henderson et al.](https://arxiv.org/abs/1709.06560) show how far seeds alone can move a reinforcement
learning result, and [Agarwal et al.](https://arxiv.org/abs/2108.13264) argue for intervals over point scores when runs are few, so every run is printed next to
the interval. A third turn also gives an attempt more tokens, so a higher score for it would not be a like-for-like gain. Only its tool use is tested here.

Expected cost: about $35, stopped before a new run once $60 is spent.
