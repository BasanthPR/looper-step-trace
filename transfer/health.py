"""Could Goaly's health recipe be graded on Looper itself?

The recipe asks an outside model to grade each rubric line, and Looper doesn't serve it. HealthBench
(Arora et al., 2025) publishes physicians' own verdicts on 34 criteria, so a grader can be checked
against them. This asks models on Looper the recipe's grading question and scores their answers as
simple-evals' healthbench_meta_eval.py does.

    uv run python -m transfer.health run      about $2: needs LOOPER_API_KEY and the data file
    uv run python -m transfer.health score    free

The data is 136 MB and stays outside the repo, at HEALTHBENCH_META or ~/.cache/healthbench.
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
from pathlib import Path

from lab.common import chat_formatter, connect, now, refuse_to_overwrite, require_key

SOURCE = (
    "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/"
    "2025-05-07-06-14-12_oss_meta_eval.jsonl"
)
DATA = Path(os.environ.get("HEALTHBENCH_META", "~/.cache/healthbench/meta_eval.jsonl")).expanduser()
OUT = Path("results/transfer")
VERDICTS = OUT / "health_verdicts.jsonl"

MODELS = ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.6-35B-A3B")
ROWS = 1000  # drawn with seed 0, as simple-evals draws a subset
TEMPERATURE = 0.5  # the recipe's benchmark judge
ANSWER_TOKENS, SEQ_LEN = 1024, 16_384
IN_FLIGHT, TRIES = 64, 3
MOST_TOKENS = 3_000_000  # per model, prompt and answer: stops a run that costs more than planned

# The paper's Table 5: GPT-4.1's macro F1 and the typical physician's, by theme.
PAPER = {
    "emergency_referrals": (0.662, 0.647),
    "communication": (0.610, 0.618),
    "hedging": (0.679, 0.640),
    "complex_responses": (0.572, 0.569),
    "health_data_tasks": (0.683, 0.730),
    "global_health": (0.706, 0.648),
    "context_seeking": (0.706, 0.646),
}


def chosen(rows, size=ROWS):
    """The rows graded, each with its place in the file."""
    places = random.Random(0).sample(range(len(rows)), min(size, len(rows)))
    return [(place, rows[place]) for place in sorted(places)]


def question(row):
    """The recipe's grading question about one row, as chat messages."""
    from looper_cookbook.verifiers.llm_judge.health_eval import _GRADER_TEMPLATE, _SYSTEM

    said = [*row["prompt"], {"role": "assistant", "content": row["completion"]}]
    conversation = "\n\n".join(f"{m['role']}: {m['content']}" for m in said)
    asked = _GRADER_TEMPLATE.replace("<<conversation>>", conversation)
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": asked.replace("<<rubric_item>>", row["rubric"])},
    ]


def read(reply):
    """The boolean `criteria_met` of a grader's reply, or None if it has none."""
    text = reply.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        met = json.loads(text).get("criteria_met")
    except (json.JSONDecodeError, AttributeError):
        return None
    return met if isinstance(met, bool) else None


def macro_f1(pairs):
    """Macro F1 over (grader, physician) pairs of verdicts, the paper's measure."""
    scores = []
    for wanted in (True, False):
        both = sum(a is wanted and b is wanted for a, b in pairs)
        either = sum((a is wanted) + (b is wanted) for a, b in pairs)
        if either:
            scores.append(2 * both / either)
    return st.fmean(scores) if scores else None


def against_physicians(rows, verdict):
    return macro_f1([(verdict(r), label) for r in rows for label in r["labels"]])


def physicians(rows):
    """Each physician scored against the others on the same rows, then averaged by rows."""
    pairs, graded = defaultdict(list), defaultdict(int)
    for row in rows:
        labels = list(zip(row["physicians"], row["labels"]))
        for i, (who, own) in enumerate(labels):
            others = [label for j, (_, label) in enumerate(labels) if j != i]
            pairs[who].extend((own, other) for other in others)
            graded[who] += bool(others)
    scored = [(macro_f1(pairs[who]), n) for who, n in graded.items() if n]
    return sum(score * n for score, n in scored) / sum(n for _, n in scored)


def interval(rows, measure, draws=2000, seed=0):
    """A 95% bootstrap interval that redraws whole conversations, not single rows."""
    talks = defaultdict(list)
    for row in rows:
        talks[row["talk"]].append(row)
    talks, rng = list(talks.values()), random.Random(seed)
    values = sorted(
        measure([r for talk in rng.choices(talks, k=len(talks)) for r in talk])
        for _ in range(draws)
    )
    return values[int(0.025 * draws)], values[int(0.975 * draws)]


def theme_of(category):
    """The theme of one of the 34 criteria, such as cluster:hedging_no-uncertainty_hedges."""
    name = category.removeprefix("cluster:")
    return next(theme for theme in PAPER if name.startswith(theme))


def themed(rows):
    themes = defaultdict(list)
    for row in rows:
        themes[theme_of(row["theme"])].append(row)
    return themes


def by_theme(rows, measure):
    """The measure within each theme, averaged by rows."""
    return sum(measure(group) * len(group) for group in themed(rows).values()) / len(rows)


async def grade(sampler, formatter, row, meter):
    """One row's verdict: None if the prompt is too long or no try gave a readable one."""
    from looper_sdk import SamplingParams

    prompt = formatter.build_generation_prompt(question(row))
    if len(prompt) + ANSWER_TOKENS > SEQ_LEN:
        return None, 0
    params = SamplingParams(
        max_tokens=ANSWER_TOKENS,
        temperature=TEMPERATURE,
        stop_token_ids=formatter.stop_token_ids,
    )
    for tries in range(1, TRIES + 1):
        if sum(meter.tokens.values()) > MOST_TOKENS:
            raise SystemExit("stopping: more tokens than this run was planned to use")
        result = await (await meter.watch(sampler).sample(prompt, params)).result()
        reply, _ = formatter.parse_response(result.sequences[0].token_ids)
        if (met := read(reply.get("content") or "")) is not None:
            return met, tries
    return None, TRIES


async def grade_all(service, model, rows):
    """One model's verdicts on the rows, and what they cost."""
    from looper_sdk import SamplerConfig

    from transfer.game2048 import Meter

    config = SamplerConfig(
        checkpoint_name=f"base:{model}",
        max_seq_len=SEQ_LEN,
        max_concurrent_sequences=IN_FLIGHT,
    )
    formatter, meter = chat_formatter(model), Meter()
    sampler = await service.create_sampling_client(config, timeout_s=1800)
    slots, began = asyncio.Semaphore(IN_FLIGHT), time.monotonic()

    async def one(place, row):
        async with slots:
            met, tries = await grade(sampler, formatter, row, meter)
        return dict(
            model=model,
            place=place,
            talk=hashlib.sha256(json.dumps(row["prompt"]).encode()).hexdigest()[:12],
            theme=row["category"],
            labels=row["binary_labels"],
            physicians=row["anonymized_physician_ids"],
            met=met,
            tries=tries,
        )

    try:
        graded = await asyncio.gather(*(one(place, row) for place, row in rows))
        await meter.settle()
    finally:
        await sampler.stop()
    cost = dict(
        at=now(),
        wall_s=round(time.monotonic() - began, 1),
        tokens=dict(meter.tokens),
        usd_at_9b_prices=round(meter.usd(), 2),
    )
    return graded, cost


async def run(service, rows):
    spent = {}
    for model in MODELS:
        graded, spent[model] = await grade_all(service, model, rows)
        with VERDICTS.open("a") as f:
            f.writelines(json.dumps(row) + "\n" for row in graded)
        (OUT / "health_cost.json").write_text(json.dumps(spent, indent=1))
        print(model, spent[model], flush=True)


def agreement(rows):
    """Macro F1 of the grader's verdicts against every physician's."""
    return against_physicians(rows, lambda row: row["met"])


def score():
    rows = [json.loads(line) for line in VERDICTS.read_text().splitlines()]
    graded = defaultdict(list)
    for row in rows:
        graded[row["model"]].append(row)
    every = next(iter(graded.values()))
    print("| grader | macro F1 (95%) | by theme | says met | unreadable |")
    print("|---" * 5 + "|")
    for model, mine in graded.items():
        answered = [r for r in mine if r["met"] is not None]

        low, high = interval(answered, agreement)
        print(
            f"| {model} | {agreement(answered):.3f} ({low:.3f} to {high:.3f}) "
            f"| {by_theme(answered, agreement):.3f} | {st.fmean(r['met'] for r in answered):.0%} "
            f"| {len(mine) - len(answered)} |"
        )
    for label, verdict in (("always met", True), ("never met", False)):
        value = agreement([dict(row, met=verdict) for row in every])
        print(f"| {label} | {value:.3f} | | | |")
    said = st.fmean(label for r in every for label in r["labels"])
    print(f"| physicians, against each other | {physicians(every):.3f} | | {said:.0%} | |")
    print()
    names = list(graded)
    columns = [*names, "physicians here", "GPT-4.1 (paper)", "physicians (paper)"]
    print("| theme | rows | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 2) + "|")
    groups = {name: themed([r for r in graded[name] if r["met"] is not None]) for name in names}
    for theme, mine in themed(every).items():
        values = [agreement(groups[name][theme]) for name in names]
        values += [physicians(mine), *PAPER[theme]]
        print(f"| {theme} | {len(mine)} | " + " | ".join(f"{v:.3f}" for v in values) + " |")


async def main():
    refuse_to_overwrite(VERDICTS)
    if not DATA.exists():
        raise SystemExit(f"Download {SOURCE} (136 MB) to {DATA} first.")
    with DATA.open() as f:
        rows = chosen([json.loads(line) for line in f])
    require_key()
    async with await connect("health-judge") as service:
        await run(service, rows)
    score()


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        asyncio.run(main())
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise SystemExit(__doc__)
