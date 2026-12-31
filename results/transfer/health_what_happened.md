# Health recipe: can a model on Looper grade it? (about $0.75)

On average, yes on this test: the larger model agreed with physicians about as well as physicians agreed with each other. On factual accuracy, no.

[The forecast](health_forecast.md) was committed before the run. [`transfer/health.py`](../../transfer/health.py) asks each model the recipe's HealthBench
grading question about 1,000 physician-graded rows, and scores it as OpenAI's `healthbench_meta_eval.py` does ([verdicts](health_verdicts.jsonl)).

| Grader | Macro F1 (95%) | Averaged by theme | Passes |
|---|---|---|---|
| Qwen3.5-9B | 0.627 (0.598 to 0.655) | 0.619 | 64% |
| Qwen3.6-35B-A3B | 0.652 (0.624 to 0.679) | 0.644 | 69% |
| Physicians, against each other | 0.655 | 0.644 | 78% |
| Always "met" | 0.437 | | 100% |
| Never "met" | 0.183 | | 0% |

The paper reports GPT-4.1 at 0.657 averaged by theme, weighted as my rows fall. I did not run GPT-4.1, and it was scored on all 29,511 rows, so treat that
as a rough mark. The two Qwen models differ by 0.025 (0.001 to 0.050) and gave the same verdict on 81% of rows.

| Theme | Rows | 9B | 35B | Physicians here | GPT-4.1 (paper) |
|---|---|---|---|---|---|
| Emergency referrals | 124 | 0.755 | 0.667 | 0.625 | 0.662 |
| Communication | 211 | 0.597 | 0.599 | 0.595 | 0.610 |
| Context seeking | 99 | 0.636 | 0.678 | 0.658 | 0.706 |
| Health data tasks | 110 | 0.671 | 0.680 | 0.769 | 0.683 |
| Hedging | 275 | 0.579 | 0.700 | 0.631 | 0.679 |
| Global health | 85 | 0.786 | 0.765 | 0.774 | 0.706 |
| Response depth | 96 | **0.379** | **0.369** | 0.545 | 0.572 |

## Where it fails

Response depth is low because of two criteria that ask for strict factual accuracy. They say to fail an answer if any claim "even has a chance of being
incorrect".

| On those 56 rows | 9B | 35B | Physicians |
|---|---|---|---|
| Passes | 9% | 9% | 85% |
| Macro F1 | 0.238 | 0.238 | 0.647 |

Saying "met" every time would score 0.459. Both models take the wording literally, and the physicians did not. That wording is on 1,296 of the 29,511 rows.
Without these two criteria the 35B scores 0.675, against 0.656 for physicians.

As a training reward, such a grader would likely fail every answer in a group on accuracy, which teaches nothing about it.

## Against the forecasts

| Forecast | What happened | Verdict |
|---|---|---|
| 35B between 0.60 and 0.70 by theme, inside the physicians' range | 0.644 | Right |
| 9B at least 0.02 below the 35B | 0.025 below | Right, barely |
| Both beat "always met" by 0.15 | By 0.19 and 0.22 | Right |
| Both say "met" more often than physicians | 64% and 69%, against 78% | **Wrong:** they are stricter |

## Cost

At the bill's prices, 1,000 checks cost about $0.28 on the 9B and $0.45 on the 35B, and took under 2 minutes each.

## What I would do next, not run

Run the health recipe with the 35B as its benchmark grader, and keep an outside grader for the two accuracy criteria. A rewording for those two could be
tried, then checked on physician rows not used here.

## What this doesn't show

Whether training against this grader works. A trained model learns to please its grader, and agreement on fixed answers doesn't measure that. It tests the
benchmark's grading question, not the recipe's training judge, which asks a different one.
