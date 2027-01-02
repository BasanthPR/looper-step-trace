"""Does the faster loop learn as well, and does a third turn keep the agent testing its code?

Three setups, three runs each, 20 steps a run:

    in-turns   policy lag 0, two turns     the recipe's schedule
    overlap    policy lag 1, two turns     against in-turns, only the lag differs
    third      policy lag 1, three turns   against overlap, only the turn limit differs

Each setup runs first, second and third once, so a drift at the service favours none of them. Every
final model answers LiveCodeBench at the recipe's token limit and at one eight times larger.

    uv run python -m lab.seeds run      about $35 and four hours; continues where it stopped
    uv run python -m lab.seeds score    free: the saved results against each other

`run` needs Docker, LOOPER_API_KEY and problems/.
"""

import asyncio
import json
import random
import statistics as st
import sys
from pathlib import Path

from lab.common import canary_load, chat_formatter, connect, docker_sandbox, now, require_key
from lab.common import STUCK_S, stop_sampler
from lab.overlap import TRAIN_FILE, dollars, pace, run_arm
from lab.recheck import CHUNK, PROBLEMS, ROOM, base_sampler, served, trained_sampler
from step_trace.summarize import PRICE, cut_off

SETUPS = {"in-turns": (0, 2), "overlap": (1, 2), "third": (1, 3)}  # policy lag, turns
SEEDS = (1, 2, 3)
STEPS = 20
LIMITS = (2048, 16384)
LAST = 320  # attempts in the last five steps
STOP_USD = 60.0
REUSE_S = 15 * 60  # wait for a sampler on the client that trained, before asking for a new one
UNPRICED_USD = 5.0  # counted for a run whose usage could not be read, about twice the estimate
OUT = Path("results/seeds")


def order():
    """Every (setup, seed), with the setups rotated by one place for each seed."""
    names = list(SETUPS)
    return [
        (names[(i + shift) % len(names)], seed)
        for shift, seed in enumerate(SEEDS)
        for i in range(len(names))
    ]


def episode_tokens(limit, turns):
    """An attempt's token budget. A third turn brings its own 2,048 tokens."""
    return limit + ROOM + 2048 * (turns - 2)


def settings(limit, turns, seed=0):
    import train

    return train.arguments(
        [
            *("--sandbox-start", "on-demand", "--seed", str(seed)),
            *("--max-turn-tokens", str(limit)),
            *("--max-episode-tokens", str(episode_tokens(limit, turns))),
        ]
    )


def tasks_for(problems, limit, turns, sandbox):
    import train

    return [
        train.hoisting(
            train.deepcoder.task(
                problem,
                sandbox=sandbox,
                max_turns=turns,
                max_episode_tokens=episode_tokens(limit, turns),
            )
        )
        for problem in problems
    ]


def graded(episodes):
    """One row a problem, in the order the problems were asked."""
    rows = []
    for episode in episodes:
        stop = str(episode.stop_reason.value)
        rows.append(
            dict(
                reward=episode.reward,
                turns=len(episode.turns),
                tokens=sum(len(turn.sequence.token_ids) for turn in episode.turns),
                cut_off=cut_off(dict(stop=stop)),
            )
        )
    return rows


def answer_dollars(episodes):
    """At most what the answers cost: every prompt token at the uncached price."""
    import train

    made = sum(len(turn.sequence.token_ids) for e in episodes for turn in e.turns)
    read = train.spent(episodes) - made
    return (PRICE["prompt"] * read + PRICE["generated"] * made) / 1e6


async def benchmark(sampler, turns, held_out, formatter, sandbox, load):
    """Both token limits at once, four graders each."""
    import train
    from looper_cookbook import train_rl

    async def at(limit):
        runtime = train_rl.eval_runtime(train.loop_config(settings(limit, turns)), formatter)
        tasks = tasks_for(held_out, limit, turns, sandbox)
        return await train.measure(tasks, runtime, sampler, CHUNK, 4, load, 1.5)

    made = await asyncio.gather(*(at(limit) for limit in LIMITS))
    return dict(
        usd_at_most=round(sum(answer_dollars(episodes) for episodes, _ in made), 3),
        scores={
            str(limit): dict(**health, rows=graded(episodes))
            for limit, (episodes, health) in zip(LIMITS, made)
        },
    )


def run_dollars(made):
    """A training run's cost. A finished run is kept even if Looper did not report its usage."""
    try:
        return dollars(made)
    except SystemExit as unread:
        print(unread, flush=True)
        return UNPRICED_USD


def spent_so_far(out):
    return sum(json.loads(path.read_text())["usd_at_most"] for path in out.glob("*.json"))


def keep(path, found):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(dict(at=now(), **found)))
    part.replace(path)
    print(path.stem, "saved", flush=True)


async def run(session, train_problems, held_out, formatter, sandbox, load, out=OUT, steps=STEPS):
    """Runs whatever is not saved yet. A run's training is kept before its benchmark starts.

    `session` opens a Looper session. Every piece gets its own, so an expired one costs one piece.
    """
    from looper_sdk import LooperError

    import train

    longest = max(episode_tokens(limit, 3) for limit in LIMITS)

    async def score_with(sampler, path, turns):
        try:
            async with asyncio.timeout(STUCK_S):
                found = await benchmark(sampler, turns, held_out, formatter, sandbox, load)
        finally:
            await stop_sampler(sampler)
        keep(path, dict(turns=turns, **found))

    async def measured(path, opening, turns):
        if path.exists():
            return
        async with await session() as service:
            await score_with(await opening(service), path, turns)

    for turns in (2, 3):
        model = settings(2048, turns).model
        await measured(
            out / f"score-base-{turns}.json",
            lambda s, model=model: base_sampler(s, model, longest),
            turns,
        )
    for setup, seed in order():
        lag, turns = SETUPS[setup]
        trained = out / f"train-{setup}-{seed}.json"
        scored = out / f"score-{setup}-{seed}.json"
        if not trained.exists():
            if spent_so_far(out) > STOP_USD:
                raise SystemExit(f"stopping before {trained.stem}: ${STOP_USD:.0f} is spent")
            args = settings(2048, turns, seed)
            tasks = tasks_for(train_problems, 2048, turns, sandbox)
            tasks = [train.on_demand(task) for task in tasks]
            trainers = []
            async with await session() as service:
                made = await run_arm(
                    service,
                    lag,
                    tasks,
                    formatter,
                    load,
                    args,
                    steps=steps,
                    save=True,
                    opened=trainers.append,
                )
                keep(trained, dict(setup=setup, seed=seed, usd_at_most=run_dollars(made), **made))
                try:  # the client that trained already has its GPUs
                    sampler = await served(trainers[-1], longest, wait_s=REUSE_S)
                    await score_with(sampler, scored, turns)
                except (LooperError, TimeoutError) as error:
                    print(f"scoring from the checkpoint instead: {error!r}", flush=True)
        checkpoint = json.loads(trained.read_text())["checkpoint"]
        await measured(
            scored,
            lambda s, checkpoint=checkpoint, turns=turns: trained_sampler(
                s, checkpoint, longest, episode_tokens(2048, turns)
            ),
            turns,
        )


def tool_use(attempts):
    """The share that used a turn on the tool, in the first and the last attempts to start."""
    ordered = sorted(attempts, key=lambda a: a["start"])

    def share(some):
        return st.fmean(len(a["turn_tokens"]) > 1 for a in some)

    return share(ordered[:LAST]), share(ordered[-LAST:])


def difference(after, before, draws=10_000, seed=0):
    """The mean change in points and a 95% interval that covers the problems and the runs.

    `after` and `before` hold one list of rewards a run. Runs are drawn with replacement on each
    side and problems once for both, because both sides answered the same ones. Three runs a side
    say little about how much runs vary, so the runs are also printed one by one.
    """
    rng, n = random.Random(seed), len(after[0])

    def points(some_after, some_before, problems):
        a = st.fmean(run[i] for run in some_after for i in problems)
        return 100 * (a - st.fmean(run[i] for run in some_before for i in problems))

    drawn = sorted(
        points(
            rng.choices(after, k=len(after)),
            rng.choices(before, k=len(before)),
            rng.choices(range(n), k=n),
        )
        for _ in range(draws)
    )
    low, high = drawn[int(0.025 * draws)], drawn[int(0.975 * draws) - 1]
    return points(after, before, range(n)), low, high


def score(out=OUT, draws=2_000):
    def load(name):
        return json.loads((out / f"{name}.json").read_text())

    def rewards(name, limit):
        return [row["reward"] for row in load(f"score-{name}")["scores"][str(limit)]["rows"]]

    print(
        "| setup | seed | s a step | tool, first 320 | tool, last 320 | 2,048 | 16,384 | slowdown |"
    )
    print("|---" * 8 + "|")
    for turns in (2, 3):
        solved = [f"{sum(rewards(f'base-{turns}', limit)):.0f}" for limit in LIMITS]
        print(f"| base, {turns} turns | | | | | {solved[0]} | {solved[1]} | |")
    for setup in SETUPS:
        for seed in SEEDS:
            run = load(f"train-{setup}-{seed}")
            first, last = tool_use(run["attempts"])
            solved = [f"{sum(rewards(f'{setup}-{seed}', limit)):.0f}" for limit in LIMITS]
            print(
                f"| {setup} | {seed} | {pace(run['step_ends']):.1f} | {first:.0%} | {last:.0%} "
                f"| {solved[0]} | {solved[1]} | {run['canary_slowdown']:.2f} |"
            )
    print()
    pairs = [("in-turns", "base-2"), ("overlap", "base-2"), ("third", "base-3")]
    for a, b in [*pairs, ("overlap", "in-turns"), ("third", "overlap")]:
        for limit in LIMITS:
            sides = [
                [rewards(name, limit)]
                if name.startswith("base")
                else [rewards(f"{name}-{seed}", limit) for seed in SEEDS]
                for name in (a, b)
            ]
            change, low, high = difference(*sides, draws=draws)
            print(f"{a} against {b} at {limit:,}: {change:+.1f} ({low:+.1f} to {high:+.1f})")


async def main():
    import train
    from step_trace.connections import roomy

    require_key()
    formatter, sandbox = chat_formatter(settings(2048, 2).model), docker_sandbox()
    held_out = train.saved(Path("problems/livecodebench.json"), None)
    train_problems = train.fitting(train.saved(TRAIN_FILE, None), formatter, room=ROOM)
    held_out = train.fitting(held_out, formatter, room=ROOM)[:PROBLEMS]
    load = await canary_load(sandbox)

    async def session():
        return await connect("seeds", roomy())

    await run(session, train_problems, held_out, formatter, sandbox, load, steps=STEPS)


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        score()
    elif sys.argv[1:] == ["run"]:
        asyncio.run(main())
    else:
        raise SystemExit(__doc__)
