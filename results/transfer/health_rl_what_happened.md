# Health: the recipe trained and scored on Looper alone

[Forecasts](health_rl_forecast.md), committed before any run. Code: [`transfer/healthrl.py`](../../transfer/healthrl.py).

Goaly's `healthbench` recipe trains Qwen3.5-9B on medical questions, rewarded by a grader that checks each answer against a rubric. It asks an outside
provider for gpt-oss-120B to grade training and OpenAI's GPT-4.1 to score the result. I only had Goaly credits, so I pointed the recipe's own judge client
at models on Looper. Its prompts, retries and scoring are unchanged; only the sending is.

**No clear gain after 60 steps.** On 200 held-out conversations the score rose 1.4 points under both graders, within noise. The larger effect was which
grader scored: on identical answers, the two were 11 points apart.

## First, can these models grade?

1,000 rubric lines that physicians had already judged, compared by macro F1. Physicians score 0.655 against each other on the same rows.

| Grader | Question it was asked | Macro F1 (95%) | Lines it passes |
|---|---|---|---|
| Qwen3.6-35B-A3B, grades training | The recipe's training question | 0.635 (0.607 to 0.662) | 68% |
| Muse-Glimmer-30B, scores only | HealthBench's question | 0.618 (0.592 to 0.645) | 56% |

Muse is from another model family and never grades training, so the model cannot learn to suit it. The training question marks a whole rubric in one
reply; to compare with physicians it was given one line at a time.

## Training

60 steps of 8 prompts by 8 answers, 3,840 answers in all, about 3% of the recipe's default of 500 steps at 32 prompts. LoRA 32, thinking off, answers up to
2,048 tokens. It ran in 26 minutes. The training reward averaged 0.573 over the first 10 steps and 0.600 over the last 10, against a step-to-step standard
deviation of 0.046.

## Before and after

200 HealthBench conversations, drawn by the recipe's own sampler. None appears word for word in the training prompts.

| Grader | Model | Score | Change (95%) | Rubric lines met | Penalty lines met |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | untrained | 46.3 | | 56% | 27% |
| Qwen3.6-35B-A3B | trained | 47.8 | +1.4 (-1.1 to +4.0) | 59% | 28% |
| Muse-Glimmer-30B | untrained | 35.4 | | 51% | 35% |
| Muse-Glimmer-30B | trained | 36.7 | +1.4 (-2.7 to +5.4) | 54% | 36% |

Answers grew from 825 to 984 tokens on average.

## What I take from it

- **The grader moves the score more than this training did.** Muse scored the same answers 11.0 points below the 35B (95% 7.7 to 14.4), before and after
  training alike, though the two agree on 85% of rubric lines. Muse credits fewer positive lines and finds more penalties. A HealthBench score needs its
  grader's name beside it, and a change of grader means scoring the baseline again. The cookbook already says scores from another grader don't compare
  with published ones; for these two the gap is 11 points.
- **200 conversations were too few for a gain this small.** At this spread it would take roughly 700 to tell 1.4 points from zero under the 35B.
- **I can't say how much of it is length.** Fitting the change in score against the change in length ([Dubois et al., 2024](https://arxiv.org/abs/2404.04475))
  leaves +1.0 under the 35B and +5.9 under Muse (-0.2 to +12.2). The two graders treat length differently, and the fit is a correction on observed
  lengths, not a controlled test.

## Against the forecasts

| Forecast | What happened | Verdict |
|---|---|---|
| The 35B, asked the training question: macro F1 at least 0.60 | 0.635 | Right |
| Muse: macro F1 between 0.60 and 0.70 | 0.618 | Right |
| Training reward higher in the last 10 steps than the first 10 | 0.600 against 0.573 | Right, and within step noise |
| Training grader: up at least 3 points | +1.4, not clear | Wrong |
| Held-out grader: up too, by less | +1.4, the same | Not shown |
| Answers at least 20% longer, and less gain at equal length | 19% longer; less under the 35B, more under Muse | Wrong |
| Share of penalty lines met does not fall | Up 1 point under each | Right |

## Cost, and what went wrong

About $22 on the bill: roughly $9 to train, $10 to score, $2 to check the graders and $1 lost to failed attempts. At the training rate I measured, 500 steps
of 32 prompts, the recipe's default, would cost roughly $290 with the judge on Looper and my shorter answers. That is a straight-line estimate, not a run.

Three early attempts at the 2-step probe died on the judge's sampler. The first found it gone before its first use. The other two were told it was
stopping, while other jobs of mine were holding samplers and my connection was dropping. I haven't established either cause. The judge sampler is now
opened at the first request and again if it is gone, which covers the first case; for the other I ran one job at a time, and nothing died after that.
Training saves its state every 10 steps, though I never had to resume from a real lost session, and grades are written as they arrive. A rehearsal with made-up verdicts caught a bug in the score table before any paid grading.

## What this doesn't show

One run, one seed, 60 steps, a LoRA and not the full weights Goaly's runs trained. Thinking off and a 2,048-token cap, where the recipe thinks with a
12,288-token cap. Neither grader is HealthBench's GPT-4.1, so these scores don't compare with the paper's or Goaly's. The recipe's check for a model
talking to itself also ran on the 35B and I did not test it against anything. No physician read these answers.
