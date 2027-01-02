# Forecast: 800 more health conversations (1 January 2027, before any was answered)

The first 200 gave +1.4 points under both graders, with intervals that held 0. At that spread, telling 1.4 from nothing takes about 700
conversations under Qwen3.6-35B-A3B and more under Muse-Glimmer-30B, whose scores vary more from one conversation to the next.

**What runs.** The same two models, untrained and after the same 60 steps, answer 800 conversations the first sample left out, drawn by the recipe's own
sampler. The same two graders score them. Nothing else changes.

**The 800 are the test.** The first 200 suggested the question, so they can't also answer it. All 1,000 together are reported as an estimate.

1. Under the 35B, which graded training, the change on the 800 is between +0.5 and +2.5 points, and its 95% interval stays above 0.
2. Under Muse, which never graded training, it is between 0 and +2.5, and the interval holds 0.
3. The two graders stay 8 to 14 points apart on the same answers.
4. Under the 35B, the gain at equal length is smaller than the raw gain.

**Rule.** I say training helped only if the interval on the 800 is above 0 under Muse. A gain that only the training grader sees could be the model
learning that grader ([Gao et al., 2022](https://arxiv.org/abs/2210.10760)).
