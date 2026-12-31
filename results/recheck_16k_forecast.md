# Forecast: both models with 16,384 tokens (30 Dec 2026, before the run)

**Why.** The check at 6,144 tokens still cut off 129 of the base model's 279 answers, so "about the same accuracy" was
only shown for limits up to 6,144. Of the 150 problems where the base model finished, it solved 107 and the trained one
100. A paper from November (arXiv 2611.26172) reports that training under a fixed limit makes models better near that limit
and worse than the base model above it.

**What runs.** `lab.recheck` with `--limits 16384`: the same 279 problems and checkpoint, one greedy answer each. It now also
records how each answer stopped and how many turns it used. Stops at $2.80.

**Forecast.** Base solves 118 to 130 (107 at 6,144). Trained solves 114 to 120. Change -2 points, with an interval that includes
zero. Base cut off on 50 to 90. The trained model writes about a quarter of the tokens.

**Rule, on the 95% paired interval for trained minus base:**
- upper end below 0: training cost accuracy once there is room to think, and the write-up says so first;
- lower end above -5 points: far fewer tokens for at most a 5-point loss, at every limit tested;
- otherwise undecided, and I report the range.
