# Forecasts: the health recipe with its grader on Looper

Written before any run of `transfer/healthrl.py`. Not edited afterwards.

The recipe asks two paid outside graders. Here a Looper model answers both calls. A score that
rises under the grader that trained it can mean better answers or answers that suit that grader
(Gao et al., 2022, reward over-optimization, arXiv 2210.10760). So a second model from another
family, which never grades training, scores the same answers.

## Grader check, against physicians' verdicts on 1,000 rubric lines

1. Qwen3.6-35B-A3B asked training's rubric question: macro F1 at least 0.60. With HealthBench's
   own question it scored 0.652 and physicians 0.655 against each other.
2. Muse-Glimmer-30B asked HealthBench's question: macro F1 between 0.60 and 0.70.

If either is below 0.60, I stop and choose another grader before training.

## Training

Qwen3.5-9B, DAPO, LoRA 32, 8 prompts by 8 answers a step, thinking off. The number of steps is set
by a 2-step probe to keep training near $12.

3. The training reward's mean over the last 10 steps is above its mean over the first 10.

## 200 held-out HealthBench conversations, before and after

4. Scored by the training grader, the score rises by at least 3 points.
5. Scored by the held-out grader, it rises too, by less than under the training grader.
6. Answers get at least 20% longer, and the gain at equal length is smaller than the raw gain.
7. The share of penalty lines met does not fall.
