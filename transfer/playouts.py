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
CHARGE = 50  # for each of the 24 moves not made; the weakest player loses about 17 a move
CORNER = (UP, LEFT, RIGHT, DOWN)  # the player that keeps to a corner plays the boards out
BOARDS, REPEATS = 24, 6
OUT = Path("results/transfer/playouts.json")
WAITS = "never moving"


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
    """The recipe's score, plus what the board the model leaves behind is still worth.

    `charge` is taken for each of the 24 moves not made while the game is still alive. Without it,
    waiting costs nothing, and a weak player does better to wait than to move.
    """

    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        seed: int = 0
        charge: float = 0.0

        async def build(self):
            return BoardWorth(self.seed, self.charge)

    def __init__(self, seed, charge=0.0):
        self.seed = seed
        self.charge = charge

    async def verify(self, messages, environment):
        board = environment.result.observation.info_state
        value, error = await asyncio.to_thread(worth, board, PLAYOUTS, self.seed)
        missed = 0 if environment.result.done else CAP - environment.steps
        return Score(
            reward=environment.total_reward + value - self.charge * missed,
            metrics={
                "board_worth": value,
                "board_worth_error": error,
                "missed_moves": float(missed),
            },
        )


def trial(job):
    name, seed, repeat = job
    start, rng = fresh(random.Random(seed)), random.Random(f"{seed} {repeat}")

    def choose(board, rng):
        legal = legal_moves(board)
        return PLAYERS[name](board, legal, rng) if legal else None

    board, points = start, []
    for _ in range(CAP):
        board, earned, made = advance(board, choose, rng, most=1)
        if not made:
            break
        points.append(earned)
    return dict(player=name, board=seed, repeat=repeat, points=points, worth=worth(board)[0])


def idle(seed):
    """The worth of an opening board: all that a game with no moves leaves behind.

    The first check left this player out. Nothing in that reward charged for waiting, so it did
    as well as the best player here, and GRPO found that before I did.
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
    rows += [
        dict(player=WAITS, board=seed, repeat=0, points=[], worth=value)
        for seed, value in enumerate(waiting)
    ]
    OUT.write_text(json.dumps(rows))
    print(table(rows))


def rewards():
    def total(row):
        return sum(row["points"])

    def discounted(row):
        earned = sum(0.99**turn * points for turn, points in enumerate(row["points"]))
        return earned + 0.99**CAP * row["worth"]

    return {
        "24 moves": total,
        "plus the board's worth": lambda row: total(row) + row["worth"],
        "the same, discounted 0.99 a move": discounted,
        f"plus worth, less {CHARGE} a missed move": lambda row: (
            total(row) + row["worth"] - CHARGE * (CAP - len(row["points"]))
        ),
    }


def table(rows):
    """Each player's mean reward, and whether even the weakest one does better than not moving."""
    names = [*PLAYERS, WAITS]
    columns = [*names, "corner beats biggest merge", "weakest beats never moving"]
    lines = ["| reward | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for label, reward in rewards().items():
        means = {p: st.fmean(reward(r) for r in rows if r["player"] == p) for p in names}
        weakest = min(PLAYERS, key=means.get)
        shares = [
            preferred(rows, "keeps to a corner", "biggest merge", reward),
            preferred(rows, weakest, WAITS, reward),
        ]
        cells = [f"{means[p]:,.0f}" for p in names] + [f"{share:.0%}" for share in shares]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
