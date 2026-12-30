# Forecast: cut-off answers (written 29 Dec 2026, before the run)

**Problem.** In the two-step trial most first replies hit 2,048 tokens and never reached a test, so only 1 and 3 of 8
problems had attempts that scored differently. GRPO learns nothing from the rest.

**Why not just raise the limit.** It was measured: at 4,096 or 6,144 tokens each right answer costs about 40% more
(`lengths.md`), and the recipe silently drops problems whose prompt no longer fits.

**What is being tried instead.**
1. One line added to each problem saying a reply is cut off at 2,048 tokens. The model is never told this today.
2. Training only on problems the base model solves in some attempts and not all.

## Test 1: the added line

24 training problems, 4 attempts each, with and without the line, side by side. Base Qwen3.5-9B, no training.

| | Forecast without | Forecast with |
|---|---|---|
| Attempts cut off (of 96) | about 60 | about 40 |
| Attempts right (of 96) | about 25 | 25 or more |

**Rule, fixed now:** use the line if cut-offs fall by at least a third *and* right answers do not fall. Otherwise keep the
stock prompt. 24 problems can show a large change in cut-offs; they cannot show a small change in right answers.

## Test 2: which problems to train on

Screen training problems with 4 attempts each and keep those with 1 to 3 right. Forecast: about 30% are kept, so about
320 screened gives the 96 needed, for about $1. Held-out LiveCodeBench problems are never screened.
