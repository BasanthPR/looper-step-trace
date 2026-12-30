# Does stating the limit cut fewer answers off? Not by enough (29 Dec 2026, about $0.13)

24 training problems, 4 attempts each, with and without the line, side by side. Base Qwen3.5-9B through the recipe's own
rollout. The forecast and the rule are in [screen_forecast.md](screen_forecast.md). Raw attempts: `screen_compare.json`.

| | Stock prompt | With the line | Change, 95% interval |
|---|---|---|---|
| Attempts cut off (of 96) | 38 | 31 | -7 (-17 to +2) |
| Attempts right (of 96) | 40 | 46 | +6 (-2 to +16) |
| Problems with mixed scores (of 24) | 8 | 13 | |
| Right answers per million generated tokens | 273 | 390 | |

The intervals resample problems, keeping each problem's two arms together. Both include no change.

**Decision: keep the stock prompt.** The rule asked for cut-offs to fall by a third and they fell by 18%. The other rows
favour the line, but they were not the test, and 24 problems cannot separate them from chance. It deserves its own run on
more problems.

**Forecast against result.** Cut-offs: forecast about 60 and 40, got 38 and 31. Right: forecast about 25, got 40 and 46.
The model did better on both than I expected, which also left less for the line to fix.
