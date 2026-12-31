# A different reward for 2048: what I expect (written 31 December 2026, before either training run had a result)

The recipe's reward is the points earned in 24 moves, but a game goes on for longer than that. [players.md](players.md) shows what that can do: always taking the biggest merge beats keeping to a corner at 24 moves and loses to it over a whole game.

[Pardo et al. (2018)](https://arxiv.org/abs/1712.00378) separate two kinds of time limit. If the limit is part of the task, the agent should know the time left. If it is only there to make training practical, the value of the last state belongs in the learning target. I read the 24-move cap as the second kind. I estimate that value the way [Tesauro and Galperin (1996)](https://arxiv.org/abs/2501.05407) did for backgammon: play the last board to the end many times with a simple player and take the mean. Here that is 400 games by the player that keeps to a corner, about 0.1 s of CPU a board.

## The free check

`python -m transfer.playouts`: 24 boards, 6 games a player on each. Whole numbers are mean rewards.

| Reward | Random moves | Keeps to a corner | Biggest merge | Looks two moves ahead | Corner beats biggest merge |
|---|---|---|---|---|---|
| 24 moves | 115 | 119 | 137 | 154 | 27% of pairs |
| 24 moves, plus the board's worth | 2,125 | 2,532 | 2,180 | 2,589 | 85% of pairs |

Over whole games the corner player is the better of the two, so the second reward prefers the right one. It has a bias I can't remove: the playouts are by the corner player, so boards that suit it score higher.

## The run

The recipe's training with only the reward changed: same model, boards, seeds, 40 steps and settings. Looper's GRPO divides each reward by its group's spread, so the larger numbers don't change the step size.

1. **24 moves.** Lower than after the recipe's training, or no different.
2. **Whole game, against the untrained model.** Up, but I give only one chance in three that 64 boards show it clearly after 40 steps.
3. **Whole game, against the recipe's training.** Higher on average, not clearly.
4. **Moves that take the biggest merge.** No rise, where the recipe's training raises them.

If the recipe's training shows no clear change even at 24 moves, 40 steps were too few to compare the two, and I may continue both by the same number of steps. I would report that as a second round, next to this one. All 2048 and translation runs together stop at $30.
