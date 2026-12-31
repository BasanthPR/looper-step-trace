# 2048: against its forecasts

Forecasts: [the recipe's run](forecast.md) and [the new reward](worth_forecast.md), both committed before any result. Goaly's `openenv-2048` recipe trains
Qwen3.5-4B to play 2048 with GRPO. Its reward is the points earned in 24 moves. I ran 40 of its 200 steps twice, changing only the reward:

- **The recipe's reward:** points in 24 moves.
- **My reward:** those points, plus what the last board is still worth, estimated from 400 quick games played on from it.

Each model then played 64 boards that nothing trained on, once for 24 moves and again until the game ended. The simple players use the same boards.

| Player | After 24 moves | Whole game | Takes the biggest merge | Refused moves a game |
|---|---|---|---|---|
| Untrained model | 112 | 1,444 | 53% | 3.5 |
| After the recipe's training | 131 | 1,892 | 76% | 0.3 |
| After training on my reward | **17** | 1,903 | 36% | **202** |
| Keeps to a corner (no model) | 119 | 2,582 | 41% | |
| Biggest merge (no model) | 137 | 1,876 | 100% | |
| Looks two moves ahead (no model) | 157 | 16,213 | 83% | |

The biggest-merge share for my reward covers the 50 boards where the model made a move with a choice.

## My reward taught the model not to move

A move that the game refuses leaves the board as it was. Under my reward that costs nothing: points not earned yet are still counted as the worth of the
board. In training, refused moves rose from about 1 of every 24 to 11, while the reward climbed from about 2,140 to 2,450. The score in the same games fell
from 101 to 50. The training curve looked like success.

I checked this without a model. **A player that never moves scores 2,531 under my reward, against 2,532 for keeping to a corner**, the best of the simple
players apart from looking ahead (2,589). My free check before the run compared only players that always move, so it couldn't see this. I have added the
idle player to that check, and a test that pins the flaw down.

The mistake was in how I applied the method. [Pardo et al. (2018)](https://arxiv.org/abs/1712.00378), whom I cited for it, define the return with a discount, so
a point earned later is worth less. They also note that without one an agent can learn to stay in place. I used no discount.

It also cost more to run. Over whole games the model was asked for moves in 1,044 conversations against 491, to reach the same score.

## Against the forecasts

| Forecast | What happened | Verdict |
|---|---|---|
| Recipe: 24 moves up 5 to 20, with more biggest merges | +19 (10 to 27). Biggest merge 53% to 76% | Right |
| Recipe: whole game no different from noise, and below the corner player | +448 (183 to 706), and 1,892 against 2,582 | Half wrong: the gain was clear |
| Coding model: legal first move within 5 points of the untrained 9B | 98% and 98% ([rows](game2048_habit.json)) | Right |
| My reward: 24 moves lower or no different | -95 (-104 to -87) | Right in direction. I did not foresee the size or the reason |
| My reward: whole game up against untrained, one chance in three of showing it | +460 (139 to 790) | Right in direction, and clear |
| My reward: whole game higher than the recipe's training, not clearly | +12 (-331 to 357) | Right |
| My reward: no rise in biggest merges | 51% to 36% on the 50 boards | Right |

Intervals are 95%, over boards.

My worry that the 24-move score would mislead was **wrong at 40 steps**: the recipe's training improved both. It moved the model towards taking the biggest merge,
and over whole games it now scores about what that simple player does, well below keeping to a corner. Whether 200 steps get past that, I don't know.

The coding model scored 111 after 24 moves against 112 untrained, so the coding training neither helped nor hurt here.

## The fix

I first suggested adding a 0.99 discount a move. **That doesn't work**, and the free check shows it: the random player still beats not moving on only 12% of
pairs. Its moves cost the board about 17 points each, far more than waiting loses to the discount.

Charging 50 points for each move not made does work in the same check (99%). [Its forecast](fixed_forecast.md) was committed before the paid run.

## The fix, run

The same model, boards, 40 steps and settings, on the same 64 boards. The run cost about $4.60 at the 4B's billed prices, worked out from its token counts.

| Player | After 24 moves | Whole game | Moves | Takes the biggest merge | Refused moves a game |
|---|---|---|---|---|---|
| Untrained model | 112 | 1,444 | 144 | 53% | 3.5 |
| After the recipe's training | 131 | 1,892 | 173 | 76% | 0.3 |
| After the last board, less 50 a missed move | 109 | **2,115** | 195 | 46% | 4.4 |

The model did not stop moving, and its whole games beat the untrained model by 672 points (345 to 1,008). The forecasts did less well:

| Forecast | What happened | Verdict |
|---|---|---|
| Refused moves under 1 a game | 4.4 | Wrong |
| 24 moves above untrained, and near the recipe's | 109, which is 22 below the recipe (15 to 29) | Wrong |
| Whole game above untrained, no clear difference from the recipe | +672 on untrained, +224 on the recipe (-136 to 587) | Right |
| Refused moves fall during training | 0.85 a game in steps 1 to 8, 0.90 in steps 33 to 40 | Wrong |

The two measures rank the trained models differently. At 24 moves the recipe's reward is clearly ahead. Over whole games the fixed reward is 224 points ahead,
too little to tell apart on 64 boards. It also takes the biggest merge less often than before training, closer to the corner player's 41%. Whether more steps
would make that pay, I don't know.

**I would keep the recipe's reward.** It is ahead at 24 moves, not clearly behind over whole games, refuses far fewer moves, and needs no playouts.

## What went wrong along the way

The first run of the recipe's training finished its 40 steps, then its Looper session expired during the final games. My script saved the weights only after
those games, so they were lost. It now saves them first, and a test holds that order. [The lost run](game2048_train_expired.json) is kept; the numbers
above are from the repeat. A session expires when a program's heartbeats stop for a minute. I don't know why they stopped.

## What this doesn't show

One run for each reward, one seed, 40 of 200 steps, a 4B model, and greedy play. The playouts are by one simple player, so boards that suit it score higher.
