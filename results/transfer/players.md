# Simple players at 2048

Written by `transfer/players.py`, on OpenSpiel's game, the one the recipe serves.

| player | boards | after 24 moves | whole game | moves | takes the biggest merge |
|---|---|---|---|---|---|
| random moves | 384 | 115 | 1,138 | 121 | 55% |
| keeps to a corner | 384 | 117 | 2,540 | 224 | 42% |
| biggest merge | 384 | 137 | 1,983 | 179 | 100% |
| looks two moves ahead | 64 | 157 | 16,213 | 890 | 83% |

Taking the biggest merge wins over 24 moves. Keeping to a corner wins over a whole game.
