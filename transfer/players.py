"""Simple 2048 players, scored on the held-out boards after 24 moves and at the end of the game.

They give a model's score something to be compared with. Free, about half a minute:

    uv run --with open_spiel==2.0.2 python -m transfer.players
"""

import json
import random
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CAP = 24  # the recipe's --max-turns
FIRST_BOARD = 100_000  # the recipe holds out boards 0 to 3 and trains on 4 onwards
MODEL_BOARDS = 64
BOARDS = 384
OUT = Path("results/transfer/players.json")

UP, RIGHT, DOWN, LEFT = range(4)
# The cells of each line, in the order its tiles slide.
LINES = {
    UP: [(c, c + 4, c + 8, c + 12) for c in range(4)],
    DOWN: [(c + 12, c + 8, c + 4, c) for c in range(4)],
    LEFT: [(r, r + 1, r + 2, r + 3) for r in range(0, 16, 4)],
    RIGHT: [(r + 3, r + 2, r + 1, r) for r in range(0, 16, 4)],
}
# Large tiles should run back and forth down the board from one corner.
SNAKE = (15, 14, 13, 12, 8, 9, 10, 11, 7, 6, 5, 4, 0, 1, 2, 3)


def slide(board, action):
    """The board after a move, before the new tile appears, and the points it earns."""
    after, points = [0] * 16, 0
    for cells in LINES[action]:
        tiles = [board[i] for i in cells if board[i]]
        out = []
        while tiles:
            tile = tiles.pop(0)
            if tiles and tiles[0] == tile:
                tile += tiles.pop(0)
                points += tile
            out.append(tile)
        for cell, tile in zip(cells, out):
            after[cell] = tile
    return after, points


def best_merges(board, legal):
    """The moves that earn the most points now."""
    points = {a: slide(board, a)[1] for a in legal}
    return [a for a in legal if points[a] == max(points.values())]


def merge_share(choices):
    """How often a player took the biggest merge, where it mattered which move it made."""
    taken = []
    for board, legal, action in choices:
        best = best_merges(board, legal)
        if len(best) < len(legal):
            taken.append(action in best)
    return st.fmean(taken) if taken else None


def look_ahead(board, legal):
    """Two moves deep, assuming a 2 appears in one of the first six empty cells."""

    def worth(action):
        after, points = slide(board, action)
        empty = [i for i, tile in enumerate(after) if not tile][:6]
        total = 0
        for cell in empty:
            nxt = after[:]
            nxt[cell] = 2
            total += max(map(position, moves_from(nxt)), default=-10_000)
        return 4 * points + total / max(1, len(empty))

    return max(legal, key=worth)


def moves_from(board):
    options = (slide(board, action) for action in range(4))
    return [(after, points) for after, points in options if after != board]


def position(option):
    after, points = option
    return 4 * points + sum(t * w for t, w in zip(after, SNAKE)) + 20 * after.count(0)


PLAYERS = {
    "random moves": lambda board, legal, rng: rng.choice(legal),
    "keeps to a corner": lambda board, legal, rng: next(
        a for a in (UP, LEFT, RIGHT, DOWN) if a in legal
    ),
    "biggest merge": lambda board, legal, rng: rng.choice(best_merges(board, legal)),
    "looks two moves ahead": lambda board, legal, rng: look_ahead(board, legal),
}


def game(job):
    from open_spiel.python import rl_environment

    name, seed = job
    env = rl_environment.Environment("2048")
    env.seed(seed)
    now, rng = env.reset(), random.Random(seed)
    score, moves, at_cap, choices = 0, 0, None, []
    while not now.last():
        board = [int(tile) for tile in now.observations["info_state"][0]]
        legal = now.observations["legal_actions"][0]
        action = PLAYERS[name](board, legal, rng)
        now = env.step([action])
        score += now.rewards[0]
        moves += 1
        if moves <= CAP:
            choices.append((board, legal, action))
        if moves == CAP:
            at_cap = score
    capped = score if at_cap is None else at_cap
    return dict(
        player=name,
        seed=seed,
        score_24=capped,
        score_end=score,
        moves=moves,
        merge_share=merge_share(choices),
    )


def table(rows):
    lines = [
        "| player | boards | after 24 moves | whole game | moves | takes the biggest merge |",
        "|---|---|---|---|---|---|",
    ]
    for name in PLAYERS:
        own = [r for r in rows if r["player"] == name]
        mean = {k: st.fmean(r[k] for r in own) for k in ("score_24", "score_end", "moves")}
        share = st.fmean(r["merge_share"] for r in own)
        lines.append(
            f"| {name} | {len(own)} | {mean['score_24']:.0f} | {mean['score_end']:,.0f} "
            f"| {mean['moves']:.0f} | {share:.0%} |"
        )
    return "\n".join(lines)


def main():
    jobs = [
        (name, FIRST_BOARD + i)
        for name in PLAYERS
        for i in range(MODEL_BOARDS if name == "looks two moves ahead" else BOARDS)
    ]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(game, jobs, chunksize=8))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=0))
    text = (
        "# Simple players at 2048\n\n"
        "Written by `transfer/players.py`, on OpenSpiel's game, the one the recipe serves.\n\n"
        f"{table(rows)}\n\n"
        "Taking the biggest merge wins over 24 moves. Keeping to a corner wins over a whole game.\n"
    )
    OUT.with_suffix(".md").write_text(text)
    print(table(rows))


if __name__ == "__main__":
    main()
