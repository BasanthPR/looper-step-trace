# 2048: a charge for waiting. Forecast, written before the run

My reward that also counts the last board taught the model not to move ([what happened](game2048_what_happened.md)). The fix takes 50 points for each of
the 24 moves not made while the game is alive. Nothing else changes: the same model, boards, 40 steps and settings.

**Checked first, for free** (`uv run python -m transfer.playouts`):

| Reward | A random player beats one that never moves |
|---|---|
| 24 moves plus the last board | on 12% of pairs |
| The same with a 0.99 discount a move, which I had proposed | on 12% of pairs |
| Plus the last board, less 50 a missed move | on 99% of pairs |

The discount fails because the random player's moves cost the board about 17 points each, more than waiting loses to discounting.

**Forecast**, on the same 64 boards, against the untrained model and the two earlier runs:

1. **Refused moves per whole game:** under 1. Untrained 3.5, the recipe's reward 0.27, my first reward 202.
2. **After 24 moves:** above untrained (112), and not clearly different from the recipe's reward (131), between 115 and 135.
3. **Whole game:** above untrained (1,444), and no clear difference from the recipe's reward (1,892).
4. **In training,** refused moves fall from the first 8-step block to the last.

If 2 and 3 hold, valuing the last board adds nothing I can show over the recipe's reward in 40 steps, and the recipe's simpler one is the better choice.

**Cost:** about $6. The script stops training if its estimate passes $7.
