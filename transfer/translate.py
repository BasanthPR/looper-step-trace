"""What does supervised training add when the model can already translate?

Goaly's translation-sft recipe trains on five sentence pairs to show the workflow. This trains on
the same five and on 4,096, then scores everyday sentences like the training data and news unlike
it.

    uv run python -m transfer.translate data     free: downloads and checks the sentences
    uv run python -m transfer.translate run      about $0.70; needs LOOPER_API_KEY
    uv run python -m transfer.translate export   free: the texts for COMET, in runs/
    uv run --with sacrebleu python -m transfer.translate score

COMET runs in between, in an environment of its own (transfer/comet_scores.py).
"""

import asyncio
import json
import random
import re
import statistics as st
import sys
import urllib.request
from pathlib import Path

from lab.common import chat_formatter, connect, now, refuse_to_overwrite, require_key
from transfer.stats import paired, verdict

MODEL = "Qwen/Qwen3.5-9B"
CODE_CHECKPOINT = "278cc96b-b3aa-4e47-acab-ced1635fe6bc"
ASK = "Translate into Spanish: {}"  # the recipe's words

TATOEBA = "sentence-transformers/parallel-sentences-tatoeba"
TATOEBA_REVISION = "cec1343ab5a7a8befe99af4a2d0ca847b6c84743"  # the recipe's
NTREX = (
    "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/"
    "468c6b69c7f6a75d31d4743d9daba2af566cc18d/NTREX-128/newstest2019-{}.txt"
)
TESTED = 500
PAIRS = 4096
RECIPE_ANSWER_TOKENS = 16  # the most the recipe lets its example answer run to
ANSWER_TOKENS = 512
SEQ_LEN = 1024
CODE_SEQ_LEN = 8192  # a checkpoint resumes only at the length it was trained with
PRICE = dict(prompt=0.15e-6, generated=0.41e-6, trained=0.75e-6)

DATA = Path("problems/translation.json")
OUT = Path("results/transfer/translation.json")
TEXTS = Path("runs/translation_texts.json")
COMET = Path("results/transfer/comet.json")
SETS = ("everyday", "news")


def plain(sentence):
    """The sentence without case or punctuation, to find copies that differ only in those."""
    return re.sub(r"\W+", " ", sentence.lower()).strip()


def everyday(dev, train_sentences):
    """The recipe's five pairs, and test sentences that nothing here trains on."""
    references = {}
    for english, spanish in dev:
        references.setdefault(english, []).append(spanish)
    five = [(english, references[english][0]) for english in list(references)[:5]]
    seen = {plain(sentence) for sentence in train_sentences} | {plain(e) for e, _ in five}
    tests = [
        dict(english=english, references=spanish)
        for english, spanish in references.items()
        if plain(english) not in seen
    ]
    return five, tests


def training_pairs(train, tests, seed):
    """One Spanish sentence for each English one, with no test sentence among them."""
    tested = {plain(test["english"]) for test in tests}
    unique = {}
    for english, spanish in train:
        if plain(english) not in tested:
            unique.setdefault(plain(english), (english, spanish))
    return random.Random(seed).sample(sorted(unique.values()), PAIRS)


def lines(name):
    with urllib.request.urlopen(NTREX.format(name), timeout=60) as reply:
        return reply.read().decode("utf-8-sig").splitlines()


def data():
    from datasets import load_dataset

    def pairs(split):
        rows = load_dataset(TATOEBA, "en-es", revision=TATOEBA_REVISION, split=split)
        return list(zip(rows["english"], rows["non_english"], strict=True))

    train, dev = pairs("train"), pairs("dev")
    five, tests = everyday(dev, [english for english, _ in train])
    copies = len({english for english, _ in dev}) - len(five) - len(tests)
    english, spanish = lines("src.eng"), lines("ref.spa")
    news = [dict(english=e, references=[s]) for e, s in zip(english, spanish, strict=True)]
    pick = random.Random(0)
    tests, news = pick.sample(tests, TESTED), pick.sample(news, TESTED)
    made = dict(
        everyday=tests,
        news=news,
        five=five,
        many=[training_pairs(train, tests + news, seed) for seed in (0, 1)],
    )
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_text(json.dumps(made, ensure_ascii=False))

    tokenizer = chat_formatter(MODEL).tokenizer
    for name in SETS:
        lengths = [len(tokenizer.encode(t["references"][0])) for t in made[name]]
        over = st.fmean(n > RECIPE_ANSWER_TOKENS for n in lengths)
        print(
            f"{name}: {len(lengths)} sentences, median {st.median(lengths):.0f} tokens, longest "
            f"{max(lengths)}, {over:.0%} over the recipe's {RECIPE_ANSWER_TOKENS}"
        )
    print(f"left out {copies} everyday sentences whose words match a training sentence's")


def conversations(pairs):
    return [
        dict(
            messages=[
                dict(role="user", content=ASK.format(english)),
                dict(role="assistant", content=spanish),
            ]
        )
        for english, spanish in pairs
    ]


# Each arm: which pairs, conversations a step, steps, learning rate, schedule. The first is the
# recipe's settings. The others are the cookbook's defaults for supervised LoRA training.
ARMS = {
    "five pairs": dict(pairs="five", batch=5, steps=10, rate=4e-4, schedule="constant"),
    "4,096 pairs": dict(pairs=0, batch=64, steps=PAIRS // 64, rate=5e-4, schedule="linear"),
    "4,096 pairs, again": dict(pairs=1, batch=64, steps=PAIRS // 64, rate=5e-4, schedule="linear"),
}


async def translate(sampler, formatter, sentences, tokens):
    from looper_sdk import FinishReason, SamplingParams

    params = SamplingParams(
        max_tokens=ANSWER_TOKENS, temperature=0.0, stop_token_ids=formatter.stop_token_ids
    )

    async def one(sentence):
        prompt = formatter.build_generation_prompt(
            [dict(role="user", content=ASK.format(sentence["english"]))]
        )
        result = await (await sampler.sample(prompt, params=params)).result()
        (answer,) = result.sequences
        tokens["prompt"] += len(prompt)
        tokens["generated"] += len(answer.token_ids)
        message, _ = formatter.parse_response(answer.token_ids)
        cut = answer.finish_reason is FinishReason.LENGTH
        return dict(text=message["content"].strip(), tokens=len(answer.token_ids), cut_off=cut)

    return await asyncio.gather(*map(one, sentences))


async def answers(sampler, formatter, sentences, tokens):
    return {name: await translate(sampler, formatter, sentences[name], tokens) for name in SETS}


async def untrained(service, formatter, sentences):
    from looper_sdk import SamplerConfig

    tokens = dict(prompt=0, generated=0, trained=0)
    config = SamplerConfig(
        checkpoint_name=f"base:{MODEL}", max_seq_len=SEQ_LEN, max_concurrent_sequences=64
    )
    sampler = await service.create_sampling_client(config, timeout_s=1800)
    try:
        return dict(tokens=tokens, answers=await answers(sampler, formatter, sentences, tokens))
    finally:
        await sampler.stop()


async def from_run(service, formatter, sentences, training, dataset=None, loop=None, steps=0):
    """Trains if there is a dataset, then answers with the run's weights."""
    from looper_cookbook import train_sft

    tokens = dict(prompt=0, generated=0, trained=0)
    trainer = await service.create_training_client(training, timeout_s=1800)
    losses = []
    if dataset:
        results = await train_sft.train(trainer, dataset, loop, steps=steps)
        losses = [round(r.loss_sum / r.weighted_targets, 4) for r in results]
        tokens["trained"] = sum(len(d.tokens) for i in range(steps) for d in dataset.batch(i))
    sampler = await trainer.create_sampling_client(
        max_seq_len=SEQ_LEN, max_concurrent_sequences=64, timeout_s=1800
    )
    await (await trainer.publish_weights()).result()
    try:
        made = await answers(sampler, formatter, sentences, tokens)
    finally:
        await sampler.stop()
    return dict(losses=losses, tokens=tokens, answers=made)


async def run():
    from looper_cookbook import train_sft
    from looper_cookbook.datasets.conversations import ChatDataset
    from looper_sdk import AdamW, Lora, TrainingConfig

    refuse_to_overwrite(OUT)
    require_key()
    given = json.loads(DATA.read_text())
    formatter = chat_formatter(MODEL)
    found = {}

    async def keep(name, work):
        found[name] = await work
        spent = sum(PRICE[k] * n for arm in found.values() for k, n in arm["tokens"].items())
        OUT.write_text(
            json.dumps(
                dict(at=now(), usd=round(spent, 3), arms=found), ensure_ascii=False, indent=1
            )
        )
        print(f"{name}: last loss {(found[name].get('losses') or ['-'])[-1]}, ${spent:.2f} so far")

    async with await connect("translation") as service:
        jobs = [
            keep("untrained", untrained(service, formatter, given)),
            keep(
                "coding model",
                from_run(
                    service,
                    formatter,
                    given,
                    TrainingConfig(
                        init_checkpoint_id=CODE_CHECKPOINT,
                        kind=Lora(rank=32),
                        max_seq_len=CODE_SEQ_LEN,
                        tokens_per_step=64 * 256,
                        optimizer=AdamW(learning_rate=1e-5),
                    ),
                ),
            ),
        ]
        for name, arm in ARMS.items():
            pairs = given["five"] if arm["pairs"] == "five" else given["many"][arm["pairs"]]
            seed = 0 if arm["pairs"] == "five" else arm["pairs"]
            dataset = ChatDataset(
                conversations(pairs),
                formatter,
                batch_size=arm["batch"],
                max_seq_len=SEQ_LEN,
                seed=seed,
            )
            training = TrainingConfig(
                model=MODEL,
                kind=Lora(rank=32),
                max_seq_len=SEQ_LEN,
                tokens_per_step=64 * 256,
                optimizer=AdamW(learning_rate=arm["rate"]),
            )
            loop = train_sft.Config(learning_rate=arm["rate"], schedule=arm["schedule"])
            work = from_run(service, formatter, given, training, dataset, loop, arm["steps"])
            jobs.append(keep(name, work))
        failed = [e for e in await asyncio.gather(*jobs, return_exceptions=True) if e]
    for error in failed:
        print("failed:", type(error).__name__, error)


def export():
    """Source, translation and reference for each answer, in the shape COMET reads."""
    given, arms = json.loads(DATA.read_text()), json.loads(OUT.read_text())["arms"]
    texts = {
        f"{arm}/{name}": [
            dict(src=test["english"], mt=answer["text"], ref=test["references"][0])
            for test, answer in zip(given[name], made["answers"][name], strict=True)
        ]
        for arm, made in arms.items()
        for name in SETS
    }
    TEXTS.parent.mkdir(exist_ok=True)
    TEXTS.write_text(json.dumps(texts, ensure_ascii=False))


def score():
    from sacrebleu.metrics import CHRF

    given, arms = json.loads(DATA.read_text()), json.loads(OUT.read_text())["arms"]
    comet, chrf = json.loads(COMET.read_text()), CHRF()

    def letters(arm, name):
        return [
            chrf.sentence_score(answer["text"], test["references"]).score
            for test, answer in zip(given[name], arms[arm]["answers"][name], strict=True)
        ]

    rows = []
    for name in SETS:
        base = dict(chrF=letters("untrained", name), COMET=comet[f"untrained/{name}"])
        for arm in arms:
            own = dict(chrF=letters(arm, name), COMET=comet[f"{arm}/{name}"])
            for metric in ("chrF", "COMET"):
                scale = 100 if metric == "COMET" else 1
                found = paired([scale * x for x in base[metric]], [scale * x for x in own[metric]])
                rows.append(dict(set=name, arm=arm, metric=metric, **found, reads=verdict(found)))
    Path("results/transfer/translation_scores.json").write_text(json.dumps(rows, indent=1))
    print(table(rows))
    for name in SETS:
        found = {arm: exclaims(given[name], made["answers"][name]) for arm, made in arms.items()}
        print(f"{name}, exclamation marks added (of plain sentences): {found}")


def exclaims(tests, answers):
    """How many translations exclaim when the English doesn't, and how many could have."""
    plain_ones = [a["text"] for t, a in zip(tests, answers, strict=True) if "!" not in t["english"]]
    return sum("!" in text or "¡" in text for text in plain_ones), len(plain_ones)


def table(rows):
    lines = [
        "| sentences | trained on | chrF | change | COMET | change |",
        "|---|---|---|---|---|---|",
    ]
    of = {(r["set"], r["arm"], r["metric"]): r for r in rows}
    for name in SETS:
        for arm in dict.fromkeys(r["arm"] for r in rows):
            cells = []
            for metric in ("chrF", "COMET"):
                r = of[name, arm, metric]
                low, high = r["interval_95"]
                change = f"{r['change']:+.1f} ({low:+.1f} to {high:+.1f})"
                cells += [f"{r['after']:.1f}", "" if arm == "untrained" else change]
            lines.append(f"| {name} | {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    commands = dict(data=data, run=lambda: asyncio.run(run()), export=export, score=score)
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()
