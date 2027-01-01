"""Does the 2048 recipe's 24-move score hold over a whole game?

Runs on a clone of Goaly's openenv-2048 recipe and in its environment, so the prompt, the game and
the rules are the recipe's own. RECIPE is the path of the clone.

    export RECIPE=../openenv-2048 PYTHONPATH=../openenv-2048
    uv run --project $RECIPE python -m transfer.game2048 rehearse   free: a scripted player
    uv run --project $RECIPE python -m transfer.game2048 slots      about $1
    uv run --project $RECIPE python -m transfer.game2048 train      about $6
    uv run --project $RECIPE python -m transfer.game2048 worth      about $5, after train
    uv run --project $RECIPE python -m transfer.game2048 fixed      about $6, after train
    uv run --project $RECIPE python -m transfer.game2048 habit      about $1
    uv run --project $RECIPE python -m transfer.game2048 compact    about $4, after fixed

`worth` is `train` with one change: the reward adds what the last board is still worth
(transfer/playouts.py). `fixed` also charges for each move not made. All but `rehearse` need LOOPER_API_KEY.
"""

import asyncio
import contextlib
import dataclasses
import json
import statistics as st
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from lab.common import chat_formatter, connect, now, refuse_to_overwrite, require_key
from transfer.players import CAP, FIRST_BOARD, MODEL_BOARDS, merge_share
from transfer.playouts import CHARGE, BoardWorth
from transfer.samplers import Reopening

MODEL = "Qwen/Qwen3.5-4B"
CODE_MODEL = "Qwen/Qwen3.5-9B"
CODE_CHECKPOINT = "278cc96b-b3aa-4e47-acab-ced1635fe6bc"
BOARDS = range(FIRST_BOARD, FIRST_BOARD + MODEL_BOARDS)
RECIPE_BOARDS = range(4)
OUT = Path("results/transfer")

# The recipe's defaults.
BATCH, GROUP, LAG = 4, 4, 1
TURN_TOKENS, EPISODE_TOKENS = 512, 32_768
LEARNING_RATE = 2e-5

CODE_SEQ_LEN = 8192  # its checkpoint resumes only at this length; 24 moves take about 4,000

STEPS = 40  # of the recipe's 200
SLOTS = (16, 32, 32, 16)  # the recipe's 16 against one for every game in flight
STOP_USD = 7.0
AT_ONCE = 96  # games in flight, under the HTTP client's default of 100 connections
MOST_MOVES = 2_000
# Qwen3.5-9B's prices per token, used to estimate every run. The bill later showed the 4B charges
# more than this for prompt, cached and generated tokens, and about half for training.
PRICE = dict(prompt=0.15e-6, cached=0.03e-6, generated=0.41e-6, trained=0.75e-6)


class Meter:
    """Counts the tokens of every request, and how long each took to answer."""

    def __init__(self):
        self.tokens = Counter()
        self.seconds = []
        self.reading = set()

    def watch(self, sampler):
        return _Watched(sampler, self)

    def read(self, operation):
        task = asyncio.ensure_future(self._read(operation))
        self.reading.add(task)
        task.add_done_callback(self.reading.discard)

    async def _read(self, operation):
        used = await operation.usage()
        self.tokens["prompt"] += used.num_prompt_tokens
        self.tokens["cached"] += used.num_cached_tokens
        self.tokens["generated"] += used.num_generated_tokens

    async def settle(self):
        await asyncio.gather(*self.reading)

    def usd(self):
        t = self.tokens
        fresh = t["prompt"] - t["cached"]
        return fresh * PRICE["prompt"] + sum(
            t[kind] * PRICE[kind] for kind in ("cached", "generated", "trained")
        )


class _Watched:
    def __init__(self, sampler, meter):
        self.sampler = sampler
        self.meter = meter

    async def sample(self, prompt, params):
        began = time.monotonic()
        return _Operation(await self.sampler.sample(prompt, params=params), self.meter, began)


class _Operation:
    def __init__(self, operation, meter, began):
        self.operation = operation
        self.meter = meter
        self.began = began

    async def result(self):
        result = await self.operation.result()
        self.meter.seconds.append(time.monotonic() - self.began)
        self.meter.read(self.operation)
        return result


class MeteredTask:
    """A training task whose games sample through the meter."""

    def __init__(self, task, meter):
        self.task = task
        self.meter = meter

    async def build(self, runtime):
        return _MeteredSession(await self.task.build(runtime), self.meter)


class _MeteredSession:
    def __init__(self, session, meter):
        self.session = session
        self.meter = meter

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.session.close()

    async def run(self, sampler):
        episode = await self.session.run(self.meter.watch(sampler))
        self.meter.tokens["trained"] += sum(
            len(turn.context) + len(turn.sequence.token_ids) for turn in episode.turns
        )
        return episode

    async def close(self):
        await self.session.close()


def choices(messages):
    """The board, the legal moves and the move made, for each move the game accepted."""
    from looper_cookbook.message_formatters.base import call_arguments

    seen, action, made = None, None, []
    for message in messages:
        if calls := message.get("tool_calls"):
            action = call_arguments(calls[0])[1].get("action_id")
            continue
        try:
            shown = json.loads(message.get("content") or "")
            board = [int(tile) for tile in shown["info_state"]]
        except (ValueError, KeyError, TypeError):
            continue  # the instructions, or the reply to a move that was refused
        if seen and message["role"] == "tool":
            made.append((*seen, action))
        seen = (board, shown["legal_actions"])
    return made


async def play(task, runtime, sampler, whole):
    """One game. A whole game is a run of 24-move conversations, each opening on the last board.

    The model never sees a longer conversation than it was trained on, and the first conversation
    is the recipe's own evaluation.
    """
    from game import GameSession

    verifier = await task.verifier.build()
    board = await task.environment.build()
    talks = []
    try:
        while True:
            before = board.steps
            talks.append(await GameSession(task, runtime, verifier, board).run(sampler))
            stuck = board.steps == before
            if not whole or board.result.done or stuck or board.steps >= MOST_MOVES:
                break
    finally:
        await board.close()

    first = talks[0]
    versions = {turn.sequence.version for talk in talks for turn in talk.turns}
    return dict(
        seed=task.environment.seed,
        score_24=first.metrics["game_score"],
        score_end=board.total_reward if whole else None,
        moves=board.steps,
        finished=board.result.done,
        max_tile=int(max(board.result.observation.info_state)),
        first_move_legal=first.metrics["first_valid_move"],
        refused_moves=sum(talk.metrics["invalid_action"] for talk in talks),
        merge_share=merge_share(choices(first.messages)),
        conversations=[talk.stop_reason.value for talk in talks],
        weights=sorted({getattr(version, "step", None) or 0 for version in versions}),
    )


async def play_all(tasks, runtime, sampler, meter, whole):
    began = time.monotonic()
    meter.seconds = []
    watched = meter.watch(sampler)
    rows = await asyncio.gather(*(play(task, runtime, watched, whole) for task in tasks))
    await meter.settle()
    return dict(
        wall_s=round(time.monotonic() - began, 1),
        turn_s=round(st.median(meter.seconds), 2),
        rows=rows,
    )


def told(label, played):
    rows = played["rows"]
    end = [r["score_end"] for r in rows if r["score_end"] is not None]
    print(
        f"{label}: {len(rows)} boards, {st.fmean(r['score_24'] for r in rows):.1f} at 24 moves"
        + (f", {st.fmean(end):,.0f} at the end" if end else "")
        + f", first move legal {st.fmean(r['first_move_legal'] for r in rows):.0%}"
        + f", {played['wall_s']} s, {played['turn_s']} s a turn",
        flush=True,
    )


def shorter(observation):
    """The two fields the prompt names, the tiles as whole numbers."""
    shown = json.loads(observation)
    board = [int(tile) for tile in shown["info_state"]]
    kept = dict(info_state=board, legal_actions=shown["legal_actions"])
    return json.dumps(kept, separators=(",", ":"))


class Compact:
    """A board that describes itself in fewer tokens. The game under it is unchanged."""

    def __init__(self, board):
        self.board = board
        self.seed = board.seed

    async def build(self):
        game = await self.board.build()
        full = game.render
        game.render = lambda: shorter(full())
        return game


class Table:
    """The recipe's server, and tasks for boards on it."""

    def __init__(self, url, schema):
        self.url = url
        self.schema = schema

    def tasks(self, seeds):
        from game import task

        return [
            task(
                self.url,
                seed=seed,
                max_turns=CAP,
                max_episode_tokens=EPISODE_TOKENS,
                action_schema=self.schema,
            )
            for seed in seeds
        ]


@asynccontextmanager
async def table(games=2 * MODEL_BOARDS):
    from local_server import local_server
    from looper_cookbook.environments.openenv import fetch_action_schema

    async with local_server(games) as url:
        yield Table(url, await fetch_action_schema(url))


def greedy(formatter):
    from looper_cookbook.episode_sessions.base import EpisodeSession
    from looper_sdk import SamplingParams

    params = SamplingParams(max_tokens=TURN_TOKENS, temperature=0.0)
    return EpisodeSession.Runtime(formatter=formatter, params=params)


async def base_sampler(service, model, slots, longest=EPISODE_TOKENS):
    from looper_sdk import SamplerConfig

    config = SamplerConfig(
        checkpoint_name=f"base:{model}",
        max_seq_len=longest,
        max_concurrent_sequences=slots,
    )
    return await service.create_sampling_client(config, timeout_s=1800)


def save(path, meter, **found):
    found = dict(at=now(), usd_at_most=round(meter.usd(), 2), tokens=dict(meter.tokens), **found)
    path.write_text(json.dumps(found, indent=1))


async def slots(service, games, meter, out):
    """32 games at once, on a sampler asked for 16 sequences and on one asked for 32."""
    runtime = greedy(chat_formatter(MODEL))
    tasks = games.tasks(BOARDS[:32])
    samplers = {n: await base_sampler(service, MODEL, n) for n in sorted(set(SLOTS))}
    arms = []
    try:
        for n in SLOTS:
            played = await play_all(tasks, runtime, samplers[n], meter, whole=False)
            told(f"{n} slots", played)
            arms.append(dict(slots=n, **played))
            save(out, meter, model=MODEL, arms=arms)
    finally:
        await asyncio.gather(*(sampler.stop() for sampler in samplers.values()))


async def untrained(service, runtime, boards, meter):
    base = await base_sampler(service, MODEL, MODEL_BOARDS)
    try:
        return await play_all(boards, runtime, base, meter, whole=True)
    finally:
        await base.stop()


async def keep_then_play(trainer, sampler, runtime, boards, meter, out, found):
    """Saves the trained weights before playing the boards with them.

    Whole games take about 15 minutes, and a session that expires in that time takes unsaved
    weights with it.
    """
    saved = await (await trainer.save_weights(f"{out.stem}-{STEPS}-steps")).result(timeout_s=300)
    found = dict(found, checkpoint=str(saved.id))
    save(out, meter, **found)
    after = await play_all(boards, runtime, sampler, meter, whole=True)
    told("trained", after)
    save(out, meter, **found, after=after)


async def train(service, games, meter, out, worth=False, charge=0.0):
    """The recipe's training, for 40 steps, with whole games on 64 boards before and after."""
    from looper_cookbook import train_rl_async
    from looper_cookbook.datasets.tasks import TaskDataset
    from looper_sdk import AdamW, Lora, SamplingParams, TrainingConfig

    formatter = chat_formatter(MODEL)
    runtime, boards = greedy(formatter), games.tasks(BOARDS)
    at_once = BATCH * GROUP
    # The same untrained model on the same boards: no need to pay for it twice.
    played = OUT / ("game2048_train.json" if worth else "game2048_train_expired.json")
    if played.exists():
        before = json.loads(played.read_text())["before"]
    else:
        before = await untrained(service, runtime, boards, meter)
        told("untrained", before)
    save(out, meter, model=MODEL, before=before)

    trainer = await service.create_training_client(
        TrainingConfig(
            model=MODEL,
            kind=Lora(rank=32),
            max_seq_len=EPISODE_TOKENS,
            tokens_per_step=at_once * EPISODE_TOKENS,
            optimizer=AdamW(learning_rate=LEARNING_RATE, max_grad_norm=1.0),
        ),
        timeout_s=1800,
    )
    sampler = await trainer.create_sampling_client(
        max_seq_len=EPISODE_TOKENS, max_concurrent_sequences=MODEL_BOARDS, timeout_s=1800
    )
    first = len(RECIPE_BOARDS)
    learning = games.tasks(range(first, first + STEPS * BATCH))
    if worth:
        learning = [
            dataclasses.replace(
                task, verifier=BoardWorth.Config(seed=task.environment.seed, charge=charge)
            )
            for task in learning
        ]
    dataset = TaskDataset([MeteredTask(task, meter) for task in learning], batch_size=BATCH)
    reports = []

    def on_step(report):
        m = report.metrics
        reports.append(dict(step=report.step, metrics=dict(m)))
        shown = {k: round(m[k], 1) for k in ("reward", "eval/game_score") if k in m}
        print(f"step {report.step} {shown} at most ${meter.usd():.2f}", flush=True)
        save(out, meter, model=MODEL, before=before, reports=reports)
        if meter.usd() > STOP_USD:
            raise SystemExit(f"stopping: the estimate passed ${STOP_USD}")

    await train_rl_async.train(
        trainer,
        sampler,
        dataset,
        train_rl_async.Config(
            params=SamplingParams(max_tokens=TURN_TOKENS, temperature=1.0),
            group_size=GROUP,
            max_policy_lag=LAG,
            eval_every=10,
        ),
        formatter=formatter,
        steps=STEPS,
        eval_tasks=[MeteredTask(task, meter) for task in games.tasks(RECIPE_BOARDS)],
        on_step=on_step,
    )
    found = dict(model=MODEL, before=before, reports=reports)
    await keep_then_play(trainer, sampler, runtime, boards, meter, out, found)
    await sampler.stop()


async def habit(service, games, meter, out):
    """Does the coding model, which had stopped calling its test tool, still play by tool calls?"""
    from looper_sdk import AdamW, Lora, TrainingConfig

    runtime, boards = greedy(chat_formatter(CODE_MODEL)), games.tasks(BOARDS)
    trainer = await service.create_training_client(
        TrainingConfig(
            init_checkpoint_id=CODE_CHECKPOINT,
            kind=Lora(rank=32),
            max_seq_len=CODE_SEQ_LEN,
            tokens_per_step=2 * EPISODE_TOKENS,
            optimizer=AdamW(learning_rate=LEARNING_RATE),
        ),
        timeout_s=1800,
    )
    code = await trainer.create_sampling_client(
        max_seq_len=CODE_SEQ_LEN, max_concurrent_sequences=MODEL_BOARDS, timeout_s=1800
    )
    await (await trainer.publish_weights()).result()
    base = await base_sampler(service, CODE_MODEL, MODEL_BOARDS, CODE_SEQ_LEN)
    found = {}
    try:
        for name, sampler in (("untrained", base), ("coding", code)):
            found[name] = await play_all(boards, runtime, sampler, meter, whole=False)
            told(name, found[name])
            save(out, meter, model=CODE_MODEL, checkpoint=CODE_CHECKPOINT, **found)
    finally:
        await asyncio.gather(base.stop(), code.stop())


async def compact(service, games, meter, out):
    """The same boards with the full observation and the short one, before and after training.

    The trained model learned from the full one, so its short arm is also a check that the weights
    hold when the prompt they were trained on changes.

    Each game is written as it ends, and a dropped sampler is opened again, so a run that fails
    costs only the games in flight. Running it again plays only what is missing.
    """
    from looper_sdk import SamplerConfig
    from looper_sdk.errors import NotFound, SamplerFailed

    runtime, boards = greedy(chat_formatter(MODEL)), games.tasks(BOARDS)
    short = [dataclasses.replace(t, environment=Compact(t.environment)) for t in boards]
    fixed = json.loads((OUT / "game2048_fixed.json").read_text())
    saved = f"game2048_fixed-{STEPS}-steps"
    assert fixed["after"], "the fixed run has not finished"
    models = dict(untrained=f"base:{MODEL}", trained=saved)
    partial_out = out.with_suffix(".partial")
    lines = partial_out.read_text().splitlines() if partial_out.exists() else []
    done = {(row["arm"], row["seed"]): row for row in map(json.loads, lines)}
    in_flight = asyncio.Semaphore(AT_ONCE)

    async def one(arm, sampler, task):
        key = (arm, task.environment.seed)
        if key in done:
            return
        async with in_flight:
            for tries_left in (2, 1, 0):
                own = Meter()
                try:
                    row = await play(task, runtime, own.watch(sampler), whole=True)
                    await own.settle()
                    break
                except (NotFound, SamplerFailed):
                    if not tries_left:
                        raise
        meter.tokens.update(own.tokens)
        done[key] = dict(row, arm=arm, tokens=dict(own.tokens))
        with partial_out.open("a") as f:
            f.write(json.dumps(done[key]) + "\n")

    for name, checkpoint in models.items():
        config = SamplerConfig(
            checkpoint_name=checkpoint,
            max_seq_len=EPISODE_TOKENS,
            max_concurrent_sequences=AT_ONCE,
        )
        sampler = Reopening(partial(service.create_sampling_client, config, timeout_s=1800))
        try:
            await asyncio.gather(
                *(
                    one(f"{name}, {form}", sampler, task)
                    for form, tasks in (("full", boards), ("short", short))
                    for task in tasks
                )
            )
        finally:
            with contextlib.suppress(NotFound):
                await sampler.stop()

    found = {}
    for arm in (f"{name}, {form}" for name in models for form in ("full", "short")):
        rows = [done[arm, task.environment.seed] for task in boards]
        tokens = Counter()
        for row in rows:
            tokens.update(row["tokens"])
        found[arm] = dict(rows=rows, tokens=dict(tokens))
        print(
            f"{arm}: {len(rows)} boards, {st.fmean(r['score_24'] for r in rows):.1f} at 24 moves, "
            f"{st.fmean(r['score_end'] for r in rows):,.0f} at the end",
            flush=True,
        )
    save(out, meter, model=MODEL, checkpoint=saved, arms=found)
    partial_out.unlink()


class Scripted:
    """A sampler that always makes the first legal move. For the free rehearsal."""

    def __init__(self, formatter):
        self.formatter = formatter

    async def sample(self, prompt, params):
        from types import SimpleNamespace

        from looper_sdk import FinishReason, SamplingUsage

        text = self.formatter.tokenizer.decode(prompt)
        legal = json.loads("[" + text.rsplit('"legal_actions":[', 1)[1].split("]", 1)[0] + "]")
        call = (
            "<tool_call>\n<function=step>\n<parameter=action_id>\n"
            f"{legal[0]}\n</parameter>\n</function>\n</tool_call><|im_end|>"
        )
        tokens = tuple(self.formatter.tokenizer.encode(call, add_special_tokens=False))
        sequence = SimpleNamespace(
            token_ids=tokens,
            logprobs=(0.0,) * len(tokens),
            finish_reason=FinishReason.STOP,
            version=None,
        )
        usage = SamplingUsage(
            num_prompt_tokens=len(prompt), num_generated_tokens=len(tokens), num_cached_tokens=0
        )

        async def result():
            return SimpleNamespace(sequences=[sequence])

        async def used():
            return usage

        return SimpleNamespace(result=result, usage=used)


async def rehearse(games, meter):
    formatter = chat_formatter(MODEL)
    tasks = games.tasks(BOARDS[:8])
    played = await play_all(tasks, greedy(formatter), Scripted(formatter), meter, whole=True)
    told("first legal move", played)
    for row in played["rows"][:3]:
        print({k: v for k, v in row.items() if k != "conversations"}, len(row["conversations"]))
    print(dict(meter.tokens), f"${meter.usd():.3f} if it were sampled, uncached")


PAID = dict(
    slots=slots,
    train=train,
    worth=partial(train, worth=True),
    fixed=partial(train, worth=True, charge=CHARGE),
    habit=habit,
    compact=compact,
)


async def main(command):
    meter = Meter()
    at_once = 4 if command == "compact" else 2
    async with table(at_once * MODEL_BOARDS) as games:
        if command == "rehearse":
            await rehearse(games, meter)
            return
        out = OUT / f"game2048_{command}.json"
        if command != "compact":  # it keeps the arms a lost session had finished
            refuse_to_overwrite(out)
        require_key()
        async with await connect(f"game2048-{command}") as service:
            await PAID[command](service, games, meter, out)
    print(f"at most ${meter.usd():.2f}", dict(meter.tokens))


if __name__ == "__main__":
    if sys.argv[1:] not in [["rehearse"], *([name] for name in PAID)]:
        raise SystemExit(__doc__)
    asyncio.run(main(sys.argv[1]))
