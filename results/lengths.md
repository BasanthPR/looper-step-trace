# How long are first answers, and what does each token limit lose? (about $0.07)

24 DeepCoder training problems, 2 answers each, base Qwen3.5-9B, thinking off, temperature 1, sampled with a 6,144 limit.
Graded in Docker: the last code block, else the last complete `check_solution` call. A lower limit counts longer answers
as wrong, as the recipe does.

| max tokens per turn | cut off (of 48) | right | right answers lost | right per 1M generated tokens | problems solved (of 24) |
|---|---|---|---|---|---|
| 1,024 | 34 | 8 | 13 | 188 | 5 |
| 2,048 (recipe default) | 28 | 13 | 8 | 176 | 8 |
| 3,072 | 25 | 13 | 8 | 129 | 8 |
| 4,096 | 21 | 16 | 5 | 129 | 10 |
| 6,144 (the sampling limit) | 17 | 21 | 0 | 129 | 13 |

Median length 3,561 tokens; 17 of 48 reached 6,144. 35 of 48 first answers called the tool.

**Decision:** keep 2,048 for the trial. It loses 8 of 21 right answers, but each right answer costs about 40% less, and
48 answers are too few to choose a new limit. Raising it is a candidate for a later controlled change, on a fixed problem
set, because the recipe also drops problems whose prompt exceeds (episode limit - turn limit).

**Limits:** first turns only; prompts under 2,048 tokens only; a tool call's program may differ from the final answer.
