# Experiment log

Every paid run, in order. A forecast is committed before the run it is about, so the git history shows which came first.

| # | Question | Forecast | Result | What was decided |
|---|---|---|---|---|
| 1 | What does Looper charge? | | [prices](../results/prices.md) | Budget by tokens; training price found later on the Billing page |
| 2 | How does the sampler behave under load? | [forecast](../results/sampler_forecast.md) | [sampler](../results/sampler.md) | First design was flawed and is marked as such |
| 3 | What happens at a steady arrival rate? | [forecast](../results/steady_forecast.md) | [what happened](../results/steady_what_happened.md) | Accepting requests was the slow part; my forecast was wrong |
| 4 | Is the 100-connection default the cause? | [forecast](../results/pool_forecast.md) | [what happened](../results/pool_what_happened.md) | Use a 512-connection pool |
| 5 | What does each token limit lose? | | [lengths](../results/lengths.md) | Keep 2,048 for the trial |
| 6 | Does the whole loop work? | | [two-step trial](../results/trial/README.md) | Fix cut-off answers before the long run |
| 7 | Does stating the limit cut fewer answers off? | [forecast](../results/screen_forecast.md) | [comparison](../results/screen_compare.md) | Not by enough: stock prompt kept |
| 8 | Which training problems can a group learn from? | [forecast](../results/screen_forecast.md) | [screen](../results/screen_select.md) | Train on the 93 of 300 solved sometimes |
| 9 | What do 20 steps change? | [forecast](../results/long_run_forecast.md) | [the run](../results/long_run/README.md) | 84 to 111 of 279, far above forecast, so checked before believing |
| 10 | Is that gain better programming, or shorter answers? | [forecast and rule](../results/recheck_forecast.md) | [the check](../results/long_run/README.md#the-check) | Mostly finishing within the limit. No claim of better programming |
| 11 | Does temperature 0 repeat? | | [16 prompts twice](../results/repeat.json) | No: 5 of 16 identical. Report it to Goaly |
| 12 | Are steps faster when sampling overlaps training? | [forecast and rule](../results/overlap_forecast.md) | [overlap](../results/overlap.md) | Yes: 1.78 times over steps 3 to 7, 1.47 over whole runs. Learning quality untested |
| 13 | Does the trained model fall behind with 16,384 tokens? | [forecast and rule](../results/recheck_16k_forecast.md) | [the check](../results/long_run/README.md#with-16384-tokens) | Undecided: 114 against 121. The lead does shrink with room |
| 14 | What does supervised training add to a model that already translates? | [forecast](../results/transfer/forecast.md) | [translation](../results/transfer/translation_what_happened.md) | The recipe's five pairs made it worse |
| 15 | Do 40 steps of the 2048 recipe help beyond its 24 moves? | [forecast](../results/transfer/forecast.md) | [2048](../results/transfer/game2048_what_happened.md) | Yes, against my worry: whole games 1,444 to 1,892 |
| 16 | Does also valuing the last board make a better reward? | [forecast](../results/transfer/worth_forecast.md) | [2048](../results/transfer/game2048_what_happened.md#my-reward-taught-the-model-not-to-move) | No. The model learned not to move |
| 17 | Can a model on Looper grade the health recipe? | [forecast](../results/transfer/health_forecast.md) | [health](../results/transfer/health_what_happened.md) | On average yes. Not on factual accuracy |
| 18 | Does charging for missed moves fix that reward? | [forecast](../results/transfer/fixed_forecast.md) | [2048](../results/transfer/game2048_what_happened.md#the-fix-run) | It stopped the collapse. 3 of 4 forecasts wrong |
| 19 | Does the health recipe gain with its judge on Looper? | [forecast](../results/transfer/health_rl_forecast.md) | [health](../results/transfer/health_rl_what_happened.md) | Not clearly. The grader moved the score more than the training |
| 20 | Does a shorter 2048 board cost less without losing score? | [forecast](../results/transfer/compact_forecast.md) | [2048](../results/transfer/game2048_what_happened.md#a-shorter-board) | 31% fewer prompt tokens a move, no clear change in score |

Experiments 12 and 13 came out of a review of the first eleven, and so did the free connection test in `lab/pool_local.py`. Reviews on
31 December corrected how several results were explained. They changed no raw data.

Commit messages, author details and some wording of the write-ups have been tidied, and working notes
were removed from the history. The dates, the order of the commits and the contents of the forecasts are as
they were.
