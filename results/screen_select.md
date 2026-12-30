# Which training problems can a group learn from? (29 Dec 2026, $1.00)

4 attempts at each of 300 DeepCoder training problems on base Qwen3.5-9B, stock prompt. Every problem that fits and does
not repeat a held-out one was screened.

| Right out of 4 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Problems | 177 | 36 | 30 | 27 | 30 |

**93 problems (31%) are kept**: those with 1 to 3 right. The forecast was about 30%. The other 207 would mostly have
produced groups that all fail or all pass.

The indices are in `screen_select.json`, and `lab.screen select` rebuilds `problems/train-mixed.json`, though sampling is
random, so a rerun keeps a somewhat different set. Held-out LiveCodeBench problems were not screened. Choosing problems by
the base model's own results means the training set is not a sample of DeepCoder.
