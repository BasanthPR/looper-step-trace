# 2048: against its forecasts (about $17 for everything on the two recipes)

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

## What I would try next, not run

Add the discount back: each move's points times 0.99 per turn before it, plus the last board's worth times 0.99 to the power 24. I tried that in the simulator:
keeping to a corner then beats waiting on 22 of 24 boards, but only by about 87 points in roughly 2,000, not far above the playouts' noise of about 60. So I
would also end the game, with nothing for the board, at the first refused move. Either change should be checked against the idle player before any paid run.

## What went wrong along the way

The first run of the recipe's training finished its 40 steps, then its Looper session expired during the final games. My script saved the weights only after
those games, so they were lost. It now saves them first, and a test holds that order. [The lost run](game2048_train_expired.json) is kept; the numbers
above are from the repeat. A session expires when a program's heartbeats stop for a minute. I don't know why they stopped.

## What this doesn't show

One run for each reward, one seed, 40 of 200 steps, a 4B model, and greedy play. The playouts are by one simple player, so boards that suit it score higher.
