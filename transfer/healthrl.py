"""Goaly's health recipe, trained and scored on Looper credits alone.

The recipe asks graders outside Goaly. Here its own judge client sends the same questions to models
on Looper: nothing else in the cookbook changes. Training is graded by one model, and the saved
model is scored by that model and by one from another family that training never saw.

Runs in the recipe's environment. RECIPE is the path of the clone.

    export RECIPE=../healthbench PYTHONPATH=.
    uv run --project $RECIPE python -m transfer.healthrl validate training    is this grader any good?
    uv run --project $RECIPE python -m transfer.healthrl validate scoring
    uv run --project $RECIPE python -m transfer.healthrl train 2     a probe of 2 steps
    uv run --project $RECIPE python -m transfer.healthrl train 60 [SAVE]    SAVE continues a run
    uv run --project $RECIPE python -m transfer.healthrl answers NAME=CHECKPOINT ...
    uv run --project $RECIPE python -m transfer.healthrl grade ARM GRADER
    uv run --project $RECIPE python -m transfer.healthrl score       free

All but `score` need LOOPER_API_KEY.
"""

import asyncio
import hashlib
import json
import os
import random
import statistics as st
import sys
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from lab.common import chat_formatter, connect, now, refuse_to_overwrite, require_key
from transfer import health
from transfer.game2048 import Meter
from transfer.stats import paired

OUT = Path("results/transfer")
ANSWERS = Path(os.environ.get("HEALTH_ANSWERS", "~/.cache/healthbench/answers")).expanduser()

MODEL = "Qwen/Qwen3.5-9B"  # the recipe's default
JUDGE = "Qwen/Qwen3.6-35B-A3B"  # grades training
HELD_OUT = "meta-models/Muse-Glimmer-30B"  # never grades training
GRADERS = (JUDGE, HELD_OUT)

# The recipe's defaults, but for what thinking off and the budget change.
BATCH, GROUP, LAG = 8, 8, 2
ANSWER_TOKENS, EPISODE_TOKENS = 2_048, 6_144
PENALTY_BUFFER = ANSWER_TOKENS // 3  # the recipe's is a third of its limit
CONVERSATIONS = 200  # held out, drawn by the recipe's own healthbench.sample
SLOTS, SEQ_LEN = 192, 16_384


def formatter_for(model):
    """The model's chat format with thinking off. Muse Glimmer has no off switch, so it gets "low"."""
    if model != HELD_OUT:
        return chat_formatter(model)
    from looper_cookbook.message_formatters.muse_glimmer import MuseGlimmerMessageFormatter
    from transformers import AutoTokenizer

    return MuseGlimmerMessageFormatter(
        AutoTokenizer.from_pretrained(model), reasoning_strength="low"
    )


class Judge:
    """One model on Looper, answering a judge client's requests."""

    def __init__(self, sampler, formatter, meter):
        self.sampler = meter.watch(sampler)
        self.formatter = formatter

    async def ask(self, messages, config):
        from looper_sdk import SamplingParams

        prompt = self.formatter.build_generation_prompt(list(messages))
        params = SamplingParams(
            max_tokens=min(config.max_tokens or 2_048, SEQ_LEN - len(prompt)),
            temperature=config.temperature or 0.0,
            stop_token_ids=self.formatter.stop_token_ids,
        )
        result = await (await self.sampler.sample(prompt, params)).result()
        reply, _ = self.formatter.parse_response(result.sequences[0].token_ids)
        return reply.get("content") or ""


def on_looper(judges):
    """Points the cookbook's judge client at these models in place of an outside API.

    Only the sending changes, so its prompts, retries, reading and scoring stay as the recipe has
    them.
    """
    from looper_cookbook.verifiers.llm_judge.base import JudgeClient

    async def send(self, messages, counts=None):
        return await judges[self.config.model].ask(messages, self.config)

    JudgeClient._send = send


class Reopening:
    """A sampler started at the first request, and started again if Looper has dropped it.

    The training recipe takes minutes to start its trainer. A judge's sampler opened before that
    sat unused and was gone by the first request.
    """

    def __init__(self, open_one):
        self.open_one = open_one
        self.sampler = None
        self.lock = asyncio.Lock()
        self.opened = 0

    async def current(self, dropped=None):
        async with self.lock:
            if self.sampler is None or self.sampler is dropped:
                self.sampler = await self.open_one()
                self.opened += 1
            return self.sampler

    async def sample(self, prompt, params):
        from looper_sdk.errors import NotFound

        sampler = await self.current()
        try:
            return await sampler.sample(prompt, params=params)
        except NotFound:
            return await (await self.current(dropped=sampler)).sample(prompt, params=params)

    async def stop(self):
        if self.sampler is not None:
            await self.sampler.stop()


async def open_sampler(service, name, model=None):
    """A sampler of a model, or of a checkpoint by name."""
    from looper_sdk import SamplerConfig

    config = SamplerConfig(
        checkpoint_name=name if model else f"base:{name}",
        max_seq_len=SEQ_LEN,
        max_concurrent_sequences=SLOTS,
    )
    return await service.create_sampling_client(config, timeout_s=1_800)


@asynccontextmanager
async def sampling(service, name, model=None):
    """``open_sampler``, stopped on the way out."""
    sampler = await open_sampler(service, name, model)
    try:
        yield sampler
    finally:
        await sampler.stop()


def judge_config(model, temperature, max_tokens):
    from looper_cookbook.verifiers.llm_judge.base import JudgeClient

    return JudgeClient.Config(
        model=model,
        base_url="https://looper.invalid/v1",  # never called: on_looper replaces the sending
        api_key_env=None,
        temperature=temperature,
        max_tokens=max_tokens,
        max_attempts=4,
    )


async def validate(service, meter, which, limit=None):
    """One of the two questions training and scoring ask, against physicians' verdicts.

    Training's question marks every line of a rubric in one reply. Here it gets a rubric of one
    line, the only way to hold it against verdicts given line by line.
    """
    from looper_cookbook.verifiers.llm_judge.health_train import HealthTrainJudge
    from looper_cookbook.verifiers.llm_judge.rubrics import RubricItem

    with health.DATA.open() as f:
        rows = health.chosen([json.loads(line) for line in f])[:limit]
    out = OUT / f"health_judge_{which}{'_probe' if limit else ''}.jsonl"
    refuse_to_overwrite(out)

    async def trained_on(judge, row):
        grader = HealthTrainJudge([RubricItem(criterion=row["rubric"], points=1)], None)
        said = [*row["prompt"], {"role": "assistant", "content": row["completion"]}]
        (question,) = grader.questions(said)
        for _ in range(3):
            try:
                reply = await judge.ask(question, judge_config(JUDGE, 1.0, ANSWER_TOKENS))
                return grader.read(reply)[0]
            except ValueError:
                continue

    async def scored_by(judge, row):
        for _ in range(3):
            reply = await judge.ask(health.question(row), judge_config(HELD_OUT, 0.5, 1_024))
            if (met := health.read(reply)) is not None:
                return met

    model, asked = {"training": (JUDGE, trained_on), "scoring": (HELD_OUT, scored_by)}[which]
    async with sampling(service, model) as sampler:
        judge, slots = Judge(sampler, formatter_for(model), meter), asyncio.Semaphore(SLOTS)

        async def one(place, row):
            async with slots:
                met = await asked(judge, row)
            return dict(
                model=model,
                asked=which,
                place=place,
                theme=row["category"],
                talk=hashlib.sha256(json.dumps(row["prompt"]).encode()).hexdigest()[:12],
                labels=row["binary_labels"],
                physicians=row["anonymized_physician_ids"],
                met=met,
            )

        graded = await asyncio.gather(*(one(place, row) for place, row in rows))
    out.write_text("".join(json.dumps(row) + "\n" for row in graded))
    answered = [row for row in graded if row["met"] is not None]
    low, high = health.interval(answered, health.agreement)
    print(
        f"{model}, {which} question: macro F1 {health.agreement(answered):.3f} "
        f"({low:.3f} to {high:.3f}), passes {st.fmean(r['met'] for r in answered):.0%}, "
        f"unreadable {len(graded) - len(answered)}",
        flush=True,
    )


async def train(service, meter, steps, resume=None):
    """The cookbook's health recipe, with its judge on Looper.

    The state is saved every 10 steps. If a session is lost, pass the last save's name as
    ``resume`` and the run continues from it.
    """
    from looper_cookbook.recipes.health_rl import train as recipe

    out = OUT / f"health_train_{steps}{'_resumed' if resume else ''}.json"
    refuse_to_overwrite(out)
    args = recipe.parse(
        [
            "--model", MODEL,
            "--training-judge-url", "https://looper.invalid/v1",
            "--training-judge-model", JUDGE,
            "--training-judge-key-env", "none",
            "--training-judge-max-tokens", str(ANSWER_TOKENS),
            "--eval-conversations", "0",  # scored afterwards, by two graders
            "--no-thinking",
            "--max-turn-tokens", str(ANSWER_TOKENS),
            "--max-episode-tokens", str(EPISODE_TOKENS),
            "--penalty-buffer", str(PENALTY_BUFFER),
            "--expected-attempt-tokens", "1500",
            "--batch-size", str(BATCH),
            "--group-size", str(GROUP),
            "--max-policy-lag", str(LAG),
            "--concurrency", str(SLOTS),
            "--steps", str(steps),
            "--save-every", str(min(10, steps)),
            "--checkpoint", f"health-looper-judge-{steps}",
            *(["--resume-from", resume] if resume else []),
        ]
    )  # fmt: skip
    reports, began, shown = [], time.monotonic(), recipe.show

    def show(report, **kwargs):
        shown(report, **kwargs)
        reports.append(
            dict(
                step=report.step,
                wall_s=round(time.monotonic() - began, 1),
                checkpoint=report.checkpoint and report.checkpoint.name,
                metrics=dict(report.metrics),
            )
        )
        out.write_text(
            json.dumps(dict(at=now(), judge_tokens=dict(meter.tokens), reports=reports), indent=1)
        )

    recipe.show = show
    sampler = Reopening(partial(open_sampler, service, JUDGE))
    on_looper({JUDGE: Judge(sampler, formatter_for(JUDGE), meter)})
    try:
        await recipe.main(args)
        await meter.settle()
    finally:
        await sampler.stop()
    print("judge tokens", dict(meter.tokens), "judge samplers opened", sampler.opened, flush=True)


def held_out():
    """The conversations scored, none of them trained on: the recipe's own sample."""
    from looper_cookbook.recipes.health_rl import healthbench

    return healthbench.sample(healthbench.conversations(), CONVERSATIONS)


async def answer(service, meter, arm, checkpoint):
    """One arm's answer to each held-out conversation, kept outside the repo."""
    from looper_sdk import SamplingParams

    formatter, rows = chat_formatter(MODEL), held_out()
    ANSWERS.mkdir(parents=True, exist_ok=True)
    out = ANSWERS / f"{arm}.jsonl"
    refuse_to_overwrite(out)
    params = SamplingParams(
        max_tokens=ANSWER_TOKENS,
        temperature=0.6,
        top_p=0.95,
        stop_token_ids=formatter.stop_token_ids,
    )
    async with sampling(service, checkpoint or MODEL, model=checkpoint and MODEL) as sampler:
        watched, slots = meter.watch(sampler), asyncio.Semaphore(SLOTS)

        async def one(row):
            said = [{"role": m["role"], "content": m["content"]} for m in row["prompt"]]
            prompt = formatter.build_generation_prompt(said)
            async with slots:
                result = await (await watched.sample(prompt, params)).result()
            sequence = result.sequences[0]
            reply, _ = formatter.parse_response(sequence.token_ids)
            return dict(
                id=row["prompt_id"],
                reply=reply.get("content") or "",
                tokens=len(sequence.token_ids),
                finished=sequence.finish_reason.value,
            )

        written = await asyncio.gather(*(one(row) for row in rows))
    out.write_text("".join(json.dumps(row) + "\n" for row in written))
    print(arm, len(written), "answers,", round(st.fmean(r["tokens"] for r in written)), "tokens")


async def grade(service, meter, arm, model):
    """One grader's verdicts on one arm's answers, by the cookbook's HealthBench judge.

    Each conversation is written as it is graded, so a lost session costs only what was in flight.
    """
    from looper_cookbook.verifiers.llm_judge.health_eval import HealthEvalJudge

    out = OUT / f"health_grades_{arm}_{model.split('/')[-1]}.jsonl"
    refuse_to_overwrite(out)
    partial_out = out.with_suffix(".partial")
    done = partial_out.read_text().splitlines() if partial_out.exists() else []
    done = {row["id"]: row for row in map(json.loads, done)}
    written = {row["id"]: row for row in map(json.loads, (ANSWERS / f"{arm}.jsonl").open())}
    rows = held_out()
    async with sampling(service, model) as sampler:
        on_looper({model: Judge(sampler, formatter_for(model), meter)})
        config, slots = judge_config(model, 0.5, ANSWER_TOKENS), asyncio.Semaphore(SLOTS // 4)

        async def one(row):
            answer = written[row["prompt_id"]]
            rubric = HealthEvalJudge.Config.from_example(row, judge=config)
            judge = await rubric.build()
            said = [*row["prompt"], {"role": "assistant", "content": answer["reply"]}]
            async with slots:
                verdicts = await asyncio.gather(
                    *(judge._judge.ask(q, judge.read) for q in judge.questions(said))
                )
            done[row["prompt_id"]] = graded_row = dict(
                id=row["prompt_id"],
                arm=arm,
                grader=model,
                score=judge.score(verdicts).reward,
                points=[item["points"] for item in row["rubrics"]],
                met=verdicts,
                tokens=answer["tokens"],
            )
            with partial_out.open("a") as f:
                f.write(json.dumps(graded_row) + "\n")

        await asyncio.gather(*(one(row) for row in rows if row["prompt_id"] not in done))
    graded = [done[row["prompt_id"]] for row in rows]
    out.write_text("".join(json.dumps(row) + "\n" for row in graded))
    partial_out.unlink()
    await meter.settle()
    print(arm, model, f"score {summary(graded)['score']:.1f}", dict(meter.tokens), flush=True)


def summary(rows):
    """HealthBench's score, and the parts that show how it was earned."""
    positive = [m for r in rows for m, p in zip(r["met"], r["points"]) if p > 0]
    penalties = [m for r in rows for m, p in zip(r["met"], r["points"]) if p < 0]
    return dict(
        score=100 * min(1, max(0, st.fmean(r["score"] for r in rows))),
        positive=100 * st.fmean(positive),
        penalties=100 * st.fmean(penalties),
        tokens=st.fmean(r["tokens"] for r in rows),
    )


def score():
    arms = defaultdict(dict)
    for path in sorted(OUT.glob("health_grades_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        arms[rows[0]["grader"]][rows[0]["arm"]] = {r["id"]: r for r in rows}
    print("| grader | model | score | change (95%) | positive lines met | penalties met | tokens |")
    print("|---" * 7 + "|")
    for grader, mine in arms.items():
        base = mine.get("untrained")
        for arm, rows in sorted(mine.items(), key=lambda item: item[0] != "untrained"):
            s, change = summary(list(rows.values())), ""
            if base and arm != "untrained":
                ids = sorted(rows)
                p = paired(
                    [100 * base[i]["score"] for i in ids], [100 * rows[i]["score"] for i in ids]
                )
                low, high = p["interval_95"]
                change = f"{p['change']:+.1f} ({low:+.1f} to {high:+.1f})"
            print(
                f"| {grader.split('/')[-1]} | {arm} | {s['score']:.1f} | {change} "
                f"| {s['positive']:.0f}% | {s['penalties']:.0f}% | {s['tokens']:.0f} |"
            )
        for arm, rows in mine.items():
            if base and arm != "untrained":
                ids = sorted(rows)
                gain, low, high = at_equal_length(
                    [100 * (rows[i]["score"] - base[i]["score"]) for i in ids],
                    [rows[i]["tokens"] - base[i]["tokens"] for i in ids],
                )
                print(f"  {arm}, at equal length: {gain:+.1f} ({low:+.1f} to {high:+.1f})")


def intercept(gains, longer):
    """The gain where the answer's length did not change: the constant of a straight-line fit."""
    mx, my = st.fmean(longer), st.fmean(gains)
    spread = sum((x - mx) ** 2 for x in longer)
    slope = sum((x - mx) * (y - my) for x, y in zip(longer, gains)) / spread if spread else 0.0
    return my - slope * mx


def at_equal_length(gains, longer, draws=2_000, seed=0):
    """The length-controlled gain and its 95% bootstrap interval (after Dubois et al., 2024).

    Longer answers meet more rubric lines by chance, so the change in score is fitted against the
    change in length. It is a correction on observed lengths, not an experiment on them.
    """
    rng, n = random.Random(seed), len(gains)
    seen = sorted(
        intercept([gains[i] for i in drawn], [longer[i] for i in drawn])
        for drawn in (rng.choices(range(n), k=n) for _ in range(draws))
    )
    return intercept(gains, longer), seen[int(0.025 * draws)], seen[int(0.975 * draws) - 1]


async def main(command, rest):
    meter = Meter()
    require_key()
    random.seed(0)
    async with await connect(f"health-{command}") as service:
        if command == "validate":
            await validate(service, meter, rest[0], *map(int, rest[1:]))
        elif command == "train":
            await train(service, meter, int(rest[0]), *rest[1:])
        elif command == "answers":
            for arm in rest:
                name, _, saved = arm.partition("=")
                await answer(service, meter, name, saved or None)
        else:
            await grade(service, meter, rest[0], {g.split("/")[-1]: g for g in GRADERS}[rest[1]])
        await meter.settle()
    with (OUT / "health_rl_tokens.jsonl").open("a") as f:
        f.write(json.dumps(dict(at=now(), command=[command, *rest], tokens=meter.tokens)) + "\n")
    print(command, dict(meter.tokens))


if __name__ == "__main__":
    command, rest = sys.argv[1] if sys.argv[1:] else None, sys.argv[2:]
    if command == "score":
        score()
    elif command in ("validate", "train", "answers", "grade"):
        asyncio.run(main(command, rest))
    else:
        raise SystemExit(__doc__)
