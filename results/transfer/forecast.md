# Two more recipes: what I expect (written 31 December 2026, before any paid run)

Known already, for free: how simple players score at 2048 ([players.md](players.md)), and what is in the translation data. Everything below is a guess.

## 2048 (Goaly's openenv-2048, Qwen3.5-4B, GRPO)

The recipe scores 4 held-out boards after 24 moves. I score 64 other boards after 24 moves and again when the game ends. Boards are the same before and after.

1. **Sampler size.** The recipe asks for room for 16 sequences while its loop can have 32 games in flight. I expect 16 and 32 to take the same time, within 15%,
   because I think the number sizes the hardware and does not cap it. If it is a cap, 32 should be nearly twice as fast.
2. **Untrained model, 24 moves.** 95 to 120 points, so no better than random moves.
3. **After 40 steps, 24 moves.** Up by 5 to 20 points, with more moves that take the biggest merge on offer.
4. **After 40 steps, whole game.** No change I can tell from noise, and a mean below the player that keeps to a corner.
5. **The coding model** (Qwen3.5-9B, which had stopped calling its test tool) makes a legal first move as often as the untrained 9B, within 5 points of 100.

How I will read 3 and 4, by the 95% interval of the change over boards:

| 24 moves | Whole game | I will say |
|---|---|---|
| Up | Up | The short score was a fair guide here, and my worry was wrong |
| Up | Not clear, or down | It got better at what was scored. I can't say it plays better |
| Not clear | Either | 40 steps were too few to see. This says nothing about the recipe's 200 |

## Translation (Goaly's translation-sft, Qwen3.5-9B, SFT)

500 everyday sentences (Tatoeba, like the training data) and 500 news sentences (NTREX-128, unlike it). chrF compares letters with a reference; COMET is a model
trained on human ratings. COMET decides when they disagree.

6. **Five pairs, 10 steps.** Loss under 0.2 by the last step, and no gain on either set.
7. **4,096 pairs, one pass.** Everyday chrF up 2 to 5 points. News chrF and COMET down.
8. **The coding model.** Within 0.5 chrF of the untrained model on both sets.

## Spending

Stop at $9 for 2048 and $1.50 for translation, counted at Qwen3.5-9B prices, which I expect to be the higher of the two models'.
