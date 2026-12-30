# Forecast: 20 training steps (written 29 Dec 2026, before the run)

**Run.** `python train.py --train-file problems/train-mixed.json --steps 20 --token-budget 14000000`. Qwen3.5-9B, LoRA rank
32, GRPO as the recipe ships it, 8 problems x 8 attempts a step, 2,048 tokens a turn, LiveCodeBench (279 problems, one
greedy attempt) before and after. One change from the trial: training problems are the 93 that survived the screen. There
is no control run, so nothing here can be credited to that choice except by comparison with the trial's two steps.

| What | Forecast | Trial, for comparison |
|---|---|---|
| Problems with mixed scores per step (of 8) | 5 on average | 1 and 3 |
| Attempts cut off | about 35% | 89% and 63% |
| Time per step, rollout plus training | 70 to 90 s | 132 s and 70 s |
| Whole run, with both benchmarks | 40 to 60 minutes | |
| Cost | about $6, under $14 at worst | $0.47 |
| LiveCodeBench before training | 25% to 40% solved | 7 of 16 |
| LiveCodeBench change after 20 steps | between -3 and +3 points, interval includes zero | -6 on 16 problems |
| Same problem, second visit against first (64 problems) | up by 0 to 5 points of attempts right | |

**What would change my mind.** A LiveCodeBench gain whose 95% interval stays above zero, from 1,256 training attempts,
would be a surprise, and I would rerun before believing it. Mixed groups under 3 a step would mean the screen did not work.
