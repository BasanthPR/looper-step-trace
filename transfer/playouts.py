"""What a 2048 board is still worth: the points simple players go on to earn from it.

The recipe's reward stops at 24 moves. Pardo et al. (2018) argue that a limit used only for
training should not end the reward: the value of the last state belongs in it. Here that value is
the mean of many cheap playouts, the Monte Carlo estimate of Tesauro and Galperin (1996).

    uv run python -m transfer.playouts      free, 10 s: whom does each reward prefer?
"""

import asyncio
import dataclasses
import json
import random
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path

from looper_cookbook.verifiers.base import Score, Verifier

from transfer.players import CAP, DOWN, LEFT, LINES, PLAYERS, RIGHT, UP

PLAYOUTS = 400
CORNER = (UP, LEFT, RIGHT, DOWN)  # the player that keeps to a corner plays the boards out
BOARDS, REPEATS = 24, 6
OUT = Path("results/transfer/playouts.json")


@cache
def slid(tiles):
    """One line after its tiles slide, and the points earned."""
    left, out, points = [t for t in tiles if t], [], 0
    while left:
        tile = left.pop(0)
        if left and left[0] == tile:
            tile += left.pop(0)
            points += tile
        out.append(tile)
    return (*out, *[0] * (4 - len(out))), points


def push(board, action):
    after, total = [0] * 16, 0
    for a, b, c, d in LINES[action]:
        (after[a], after[b], after[c], after[d]), points = slid(
            (board[a], board[b], board[c], board[d])
        )
        total += points
    return after, total


def drop(board, rng):
    """Adds the new tile: a 2 nine times in ten, or a 4."""
    empty = [i for i, tile in enumerate(board) if not tile]
    board[rng.choice(empty)] = 2 if rng.random() < 0.9 else 4


def legal_moves(board):
    return [a for a in range(4) if push(board, a)[0] != board]


def advance(board, choose, rng, most=None):
    """Plays on from a board. Returns the last board, the points earned and the moves made."""
    earned = made = 0
    while most is None or made < most:
        action = choose(board, rng)
        if action is None:
            break
        board, points = push(board, action)
        drop(board, rng)
        earned += points
        made += 1
    return board, earned, made


def corner(board, rng):
    for action in CORNER:
        if push(board, action)[0] != board:
            return action
    return None


def worth(board, playouts=PLAYOUTS, seed=0):
    """The mean points earned from here to the end, and its standard error."""
    board = [int(tile) for tile in board]
    rng = random.Random(seed)
    ends = [advance(board[:], corner, rng)[1] for _ in range(playouts)]
    return st.fmean(ends), st.stdev(ends) / playouts**0.5


def fresh(rng):
    board = [0] * 16
    drop(board, rng)
    drop(board, rng)
    return board


class BoardWorth(Verifier):
    """The recipe's score, plus what the board the model leaves behind is still worth."""

    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        seed: int = 0

        async def build(self):
            return BoardWorth(self.seed)

    def __init__(self, seed):
        self.seed = seed

    async def verify(self, messages, environment):
        board = environment.result.observation.info_state
        value, error = await asyncio.to_thread(worth, board, PLAYOUTS, self.seed)
        return Score(
            reward=environment.total_reward + value,
            metrics={"board_worth": value, "board_worth_error": error},
        )


def trial(job):
    name, seed, repeat = job
    start, rng = fresh(random.Random(seed)), random.Random(f"{seed} {repeat}")

    def choose(board, rng):
        legal = legal_moves(board)
        return PLAYERS[name](board, legal, rng) if legal else None

    board, short, _ = advance(start, choose, rng, most=CAP)
    return dict(player=name, board=seed, repeat=repeat, short=short, worth=worth(board)[0])


def idle(seed):
    """What a game with no moves earns under BoardWorth: the whole worth of the opening board.

    This is the player the first check left out. Nothing in the reward charges for waiting, so
    it does as well as the best one here, and GRPO found that before I did.
    """
    return worth(fresh(random.Random(seed)))[0]


def preferred(rows, player, other, reward):
    """How often a game by one player scores above a game by the other on the same board."""
    pairs = [
        (reward(a), reward(b))
        for a, b in product(rows, rows)
        if a["board"] == b["board"] and (a["player"], b["player"]) == (player, other)
    ]
    return st.fmean((a > b) + 0.5 * (a == b) for a, b in pairs)


def main():
    jobs = list(product(PLAYERS, range(BOARDS), range(REPEATS)))
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(trial, jobs, chunksize=4))
        waiting = list(pool.map(idle, range(BOARDS)))
    OUT.write_text(json.dumps(rows))
    rewards = {
        "24 moves": lambda row: row["short"],
        "24 moves, plus the board's worth": lambda row: row["short"] + row["worth"],
    }
    print("| reward | " + " | ".join(PLAYERS) + " | corner beats biggest merge |")
    print("|---" * (len(PLAYERS) + 2) + "|")
    for name, reward in rewards.items():
        means = [st.fmean(reward(r) for r in rows if r["player"] == p) for p in PLAYERS]
        share = preferred(rows, "keeps to a corner", "biggest merge", reward)
        print(f"| {name} | " + " | ".join(f"{m:,.0f}" for m in means) + f" | {share:.0%} |")
    print(f"never moving, under the second reward: {st.fmean(waiting):,.0f}")


if __name__ == "__main__":
    main()
