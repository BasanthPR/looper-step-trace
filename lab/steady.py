"""The recipe's own prompts, sent at a steady rate to the kind of sampler training uses.

lab/sampler.py sends bursts, which hide how a queue builds. Here requests arrive at random (Poisson)
at a set rate whether or not the earlier ones are done, and every time counts from when a request
was due. The rates run up and then down. The n=8 comparison is repeated here with real prompts.

    uv run python -m lab.steady             paid; needs problems/train-100.json
    uv run python -m lab.steady --pool      paid: the busiest rate on 100 and on 512 connections
    uv run python -m lab.steady --report    free
"""

import argparse
import asyncio
import random
import time
from pathlib import Path

from lab import sampler as load
from lab.common import chat_formatter, connect, read_rows, refuse_to_overwrite, require_key
from step_trace.connections import CONNECTIONS

ROWS = Path("results/steady.jsonl")
RATES = (2, 6, 12)
SECONDS = 15
LONGEST = 2048


def due(rate, count, seed):
    """Arrival times in seconds, with exponential gaps of mean 1/rate."""
    rng = random.Random(seed)
    at, times = 0.0, []
    for _ in range(count):
        at += rng.expovariate(rate)
        times.append(at)
    return times


async def window(sampler, params, longest, prompts, rate, seed):
    """Sends each prompt when it is due and reports how long acceptance and answers took."""
    times = due(rate, len(prompts), seed)
    start = time.monotonic()

    async def arrive(prompt, at):
        await asyncio.sleep(max(0.0, start + at - time.monotonic()))
        late = time.monotonic() - (start + at)
        call = await load.one_call(sampler, params, prompt, 1)
        return dict(
            call,
            late=late,
            accept=call["accepted"] - (start + at),
            latency=call["done"] - (start + at),
        )

    calls = await asyncio.gather(*(arrive(prompt, at) for prompt, at in zip(prompts, times)))
    wall = max(call["done"] for call in calls) - start
    lengths = [load.answer_tokens(call) for call in calls]

    def median_and_p95(key):
        values = [call[key] for call in calls]
        return [round(load.percentile(values, q), 2) for q in (0.5, 0.95)]

    return dict(
        test="steady",
        rate=rate,
        requests=len(calls),
        wall_s=round(wall, 2),
        done_per_s=round(len(calls) / wall, 2),
        generated_per_s=round(sum(lengths) / wall),
        accept_s=median_and_p95("accept"),
        latency_s=median_and_p95("latency"),
        sent_late_s=median_and_p95("late"),
        length=[load.percentile(lengths, 0.5), load.percentile(lengths, 0.95)],
        at_limit=sum(n >= longest for n in lengths),
        **await load.usage_of(calls),
        calls=[[round(c["accept"], 3), round(c["latency"], 3), n] for c, n in zip(calls, lengths)],
    )


async def fan(sampler, params, prompts, mode):
    """Eight answers to each prompt, in one request or in eight."""
    if mode == "one request":
        requests = [(prompt, 8) for prompt in prompts]
    else:
        requests = [(prompt, 1) for prompt in prompts for _ in range(8)]
    start = time.monotonic()
    calls = await asyncio.gather(*(load.one_call(sampler, params, p, n) for p, n in requests))
    return dict(
        test="fanout",
        mode=mode,
        requests=len(calls),
        wall_s=round(max(call["done"] for call in calls) - start, 2),
        **await load.usage_of(calls),
        answers=sum(len(call["result"].sequences) for call in calls),
    )


def plan():
    rates = load.there_and_back(RATES)
    steady = [dict(test="steady", rate=r, count=r * SECONDS, seed=r) for r in rates]
    return steady + [dict(test="fanout", mode=m) for m in load.there_and_back(load.FANOUT)]


def pool_plan(rate=12):
    """The busiest rate on the SDK's own connections and on more, with the same arrival times."""
    return [
        dict(test="steady", rate=rate, count=rate * SECONDS, seed=rate, pool=pool)
        for pool in load.there_and_back(("sdk", "wide"))
    ]


async def run_all(sampler, params, longest, render, out=ROWS, trials=None, cap=1.0, switch=None):
    """Runs the trials in order. `render(trial, i)` is a trial's i-th prompt.

    Each trial's prompts are its own, so none of them reuses another's cache.
    """
    spent = load.CLIENT
    for order, trial in enumerate(trials or plan()):
        if "pool" in trial:
            switch(trial["pool"])
        if trial["test"] == "steady":
            prompts = [render(order, i) for i in range(trial["count"])]
            row = await window(sampler, params, longest, prompts, trial["rate"], trial["seed"])
        else:
            prompts = [render(order, i) for i in range(8)]
            row = await fan(sampler, params, prompts, trial["mode"])
        if "pool" in trial:
            row["pool"] = trial["pool"]
        spent = load.add_to_bill(spent, row, order, out, cap)
    return spent


def report(rows):
    def pair(values):
        return f"{values[0]}, {values[1]}"

    lines = [
        "## steady arrivals on the adapter sampler",
        "",
        "Seconds are median, p95, counted from when the request was due.",
        "",
    ]
    lines += load.markdown_table(
        [
            "run",
            "arrivals/s",
            "requests",
            "answered/s",
            "tokens/s",
            "accepted after",
            "answered after",
            "answer length",
            "at the limit",
            "sent late",
        ],
        [
            [
                f"{r['order']} {r.get('pool', '')}".strip(),
                r["rate"],
                r["requests"],
                r["done_per_s"],
                f"{r['generated_per_s']:,}",
                pair(r["accept_s"]),
                pair(r["latency_s"]),
                pair(r["length"]),
                r["at_limit"],
                pair(r["sent_late_s"]),
            ]
            for r in rows
            if r["test"] == "steady"
        ],
    )
    fanout = [r for r in rows if r["test"] == "fanout"]
    if fanout:
        title = "eight answers to 8 problems: one request or eight, adapter sampler"
        lines += ["", f"## {title}", ""]
        lines += load.markdown_table(
            [
                "run",
                "mode",
                "wall",
                "requests",
                "prompt tokens billed",
                "cached",
                "generated",
            ],
            [
                [
                    r["order"],
                    r["mode"],
                    f"{r['wall_s']} s",
                    r["requests"],
                    f"{r['prompt_tokens']:,}",
                    f"{r['cached_tokens']:,}",
                    f"{r['generated_tokens']:,}",
                ]
                for r in fanout
            ],
        )
    return "\n".join(lines) + "\n"


async def measure(out, trials):
    from looper_cookbook.environments.coding import TOOLS
    from looper_sdk import AdamW, Lora, SamplingParams, TrainingConfig

    import train

    require_key()
    refuse_to_overwrite(out)
    formatter = chat_formatter(load.MODEL)
    problems = train.saved(
        Path("problems/train-100.json"), lambda: train.data.problems("train", limit=100)
    )
    stamp = time.strftime("%H%M%S")

    def render(trial, i):
        question = f"[{stamp}-{trial}-{i}]\n{problems[i % len(problems)].question}"
        return formatter.build_generation_prompt([dict(role="user", content=question)], TOOLS)

    optimizer = AdamW(
        learning_rate=train.LEARNING_RATES["lora"], betas=(0.9, 0.95), max_grad_norm=1.0
    )
    config = TrainingConfig(
        model=load.MODEL,
        kind=Lora(rank=32),
        max_seq_len=8192,
        tokens_per_step=64 * 8192,
        optimizer=optimizer,
    )
    params = SamplingParams(
        max_tokens=LONGEST, temperature=1.0, stop_token_ids=tuple(formatter.stop_token_ids)
    )
    async with await connect("steady-rate") as service:
        began = time.monotonic()
        trainer = await service.create_training_client(config, timeout_s=1800)
        sampler = await trainer.create_sampling_client(
            max_seq_len=8192, max_concurrent_sequences=256, timeout_s=1800
        )
        # Looper refuses to publish weights before a sampler exists.
        await (await trainer.publish_weights()).result(timeout_s=600)
        print(f"run and adapter sampler ready after {time.monotonic() - began:.0f} s", flush=True)
        await fan(sampler, params, [render(99, i) for i in range(2)], "one request")  # a warm-up
        pools = dict(sdk=sampler.transport, wide=load.widened(sampler.transport, CONNECTIONS))

        def switch(name):
            sampler.transport = pools[name]

        try:
            spent = await run_all(
                sampler, params, LONGEST, render, out=out, trials=trials, switch=switch
            )
            print(f"done; about ${spent:.2f} by token counts", flush=True)
        finally:
            switch("sdk")
            await pools["wide"].client.aclose()
            await sampler.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--pool", action="store_true", help="only the connection pool comparison")
    args = parser.parse_args()
    out = ROWS.with_name("steady_pool.jsonl") if args.pool else ROWS
    if not args.report:
        asyncio.run(measure(out, pool_plan() if args.pool else None))
    text = report(read_rows(out))
    out.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
