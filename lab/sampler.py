"""Black-box load tests of Looper's hosted sampler, as one client sees it.

The SDK returns no per-request server timings, so each test changes one thing and runs in both
orders.

    pool     does a short request wait while 90 or 110 long ones are outstanding?
    ladder   throughput and latency from 1 to 256 requests at once
    fanout   16 prompts x 8 answers: eight answers in one request (n=8), or eight requests
    prefix   do requests that share the start of a prompt get it from the cache?

    uv run python -m lab.sampler              paid; the forecast is results/sampler_forecast.md
    uv run python -m lab.sampler --report     free: tables from results/sampler.jsonl
"""

import argparse
import asyncio
import statistics
import time
from pathlib import Path

from lab.common import append_row, connect, read_rows, refuse_to_overwrite, require_key

MODEL = "Qwen/Qwen3.5-9B"
ROWS = Path("results/sampler.jsonl")
SENTENCE = "The quick brown fox jumps over the lazy dog. "  # about 10 tokens

# Dollars per token and per client (results/prices.md).
PROMPT, SAMPLE, CLIENT = 0.15e-6, 0.41e-6, 0.01

# Every list runs up and then back down, so a drift at the service favours no setting.
POOL = [(90, "shipped"), (110, "shipped"), (110, "wide"), (90, "wide")]
AT_ONCE = (1, 16, 64, 128, 256)
FANOUT = ("one request", "eight requests")
PREFIX = ("shared", "distinct")


def there_and_back(items):
    return [*items, *reversed(items)]


TRIALS = (
    [dict(test="pool", fill=fill, arm=arm) for fill, arm in there_and_back(POOL)]
    + [dict(test="ladder", at_once=n, arm="wide") for n in there_and_back(AT_ONCE)]
    + [dict(test="fanout", mode=mode, arm="wide") for mode in there_and_back(FANOUT)]
    + [dict(test="prefix", mode=mode, arm="wide") for mode in there_and_back(PREFIX)]
)


def counting(tag):
    """A prompt a base model answers by counting on, so its answer runs to max_tokens.

    The tag comes first, so that two prompts share nothing the cache could reuse.
    """
    return f"{tag}: 1, 2, 3, 4, 5, 6, 7,"


def build(trial, tag, encode):
    """A trial's requests as (prompt tokens, longest answer, answers).

    The "first" requests go before the rest. The "main" ones are measured.
    """
    if trial["test"] == "pool":
        return dict(
            first=[(encode(counting(f"{tag}-{i}")), 2048, 1) for i in range(trial["fill"])],
            main=[(encode(counting(f"{tag}-short")), 16, 1)],
        )
    if trial["test"] == "ladder":
        main = [(encode(counting(f"{tag}-{i}")), 512, 1) for i in range(trial["at_once"])]
        return dict(first=[], main=main)
    if trial["test"] == "fanout":
        prompts = [encode(f"{tag}-{i}. " + SENTENCE * 80 + "1, 2, 3, 4,") for i in range(16)]
        if trial["mode"] == "one request":
            return dict(first=[], main=[(p, 512, 8) for p in prompts])
        return dict(first=[], main=[(p, 512, 1) for p in prompts for _ in range(8)])

    def head(i):
        start = tag if trial["mode"] == "shared" else f"{tag}-{i}"
        return f"{start}. " + SENTENCE * 150

    return dict(
        first=[(encode(head("warm") + "Now: 0,"), 16, 1)],
        main=[(encode(head(i) + f"Item {i}: 1, 2, 3,"), 16, 1) for i in range(16)],
    )


def worst_case(trials, encode):
    """Dollars if every answer runs to its limit."""
    total = CLIENT
    for t, trial in enumerate(trials):
        requests = build(trial, f"w{t}", encode)
        for prompt, longest, n in requests["first"] + requests["main"]:
            total += len(prompt) * PROMPT + longest * n * SAMPLE
    return total


async def send(sampler, params, prompt, n):
    """Sends one request and returns once it is accepted."""
    began = time.monotonic()
    operation = await sampler.sample(prompt, params=params, n=n)
    return dict(operation=operation, began=began, accepted=time.monotonic())


async def finish(call):
    call["result"] = await call["operation"].result(timeout_s=1200)
    call["done"] = time.monotonic()
    return call


async def one_call(sampler, params, prompt, n):
    return await finish(await send(sampler, params, prompt, n))


async def usage_of(calls):
    """The tokens those calls are billed for, as the service counts them."""
    reading = asyncio.Semaphore(32)

    async def used(call):
        async with reading:
            return await call["operation"].usage()

    usage = await asyncio.gather(*(used(call) for call in calls))
    return {
        f"{kind}_tokens": sum(getattr(u, f"num_{kind}_tokens") for u in usage)
        for kind in ("prompt", "generated", "cached")
    }


def answer_tokens(call):
    return sum(len(s.token_ids) for s in call["result"].sequences)


def pool_columns(first, probe, all_in):
    """How the short request fared while the long ones were outstanding."""
    long_times = [call["done"] - call["began"] for call in first]
    return dict(
        all_long_accepted_s=all_in,
        short_submit_s=round(probe["accepted"] - probe["began"], 2),
        short_total_s=round(probe["done"] - probe["began"], 2),
        long_unread=sum(call["done"] > probe["began"] for call in first),
        long_first_done_s=round(min(long_times), 2),
        long_median_done_s=round(statistics.median(long_times), 2),
    )


async def run_trial(sampler, params_for, trial, tag, encode, settle=2.0):
    async def submit(request):
        prompt, longest, n = request
        return await send(sampler, params_for(longest), prompt, n)

    async def complete(request):
        return await finish(await submit(request))

    requests = build(trial, tag, encode)
    began = time.monotonic()
    # All the "first" requests are accepted before anything else is sent, because submissions queue
    # behind one another. An earlier version waited a fixed 2 s and measured that queue instead.
    submitted = await asyncio.gather(*map(submit, requests["first"]))
    all_in = round(time.monotonic() - began, 2)
    waiting = [asyncio.create_task(finish(call)) for call in submitted]
    if trial["test"] == "pool":
        await asyncio.sleep(settle)  # by now every long request is being waited for
    else:
        await asyncio.gather(*waiting)
    main = await asyncio.gather(*map(complete, requests["main"]))
    first = await asyncio.gather(*waiting)
    wall = max(call["done"] for call in first + main) - began

    answers = [tuple(s.token_ids) for call in main for s in call["result"].sequences]
    row = dict(
        trial,
        wall_s=round(wall, 2),
        requests=len(first) + len(main),
        **await usage_of(first + main),
        calls=[
            [
                round(call["accepted"] - call["began"], 3),
                round(call["done"] - call["began"], 3),
                answer_tokens(call),
            ]
            for call in main
        ],
        distinct_answers=len(set(answers)),
        answers=len(answers),
    )
    if trial["test"] == "pool":
        row.update(pool_columns(first, main[0], all_in))
    return row


def add_to_bill(spent, row, order, out, cap):
    """Saves a finished row with the running cost, and stops the run past the cap."""
    spent += row["prompt_tokens"] * PROMPT + row["generated_tokens"] * SAMPLE
    row.update(order=order, spent_so_far=round(spent, 4))
    append_row(out, row)
    print({k: v for k, v in row.items() if k != "calls"}, flush=True)
    if spent > cap:
        raise SystemExit(f"Stopped: ${spent:.2f} is over the ${cap:.2f} cap.")
    return spent


async def run_all(
    sampler, params_for, encode, use, stamp, out=ROWS, trials=TRIALS, cap=2.0, settle=2.0
):
    """Runs the trials in order. `use(arm)` picks the connection pool."""
    spent = CLIENT
    for order, trial in enumerate(trials):
        use(trial["arm"])
        row = await run_trial(sampler, params_for, trial, f"{stamp}-{order}", encode, settle)
        spent = add_to_bill(spent, row, order, out, cap)
    return spent


def widened(shipped, connections=1024):
    """The sampler's transport with a larger connection pool."""
    import httpx

    client = httpx.AsyncClient(
        base_url=shipped.client.base_url,
        headers=shipped.client.headers,
        timeout=shipped.client.timeout,
        limits=httpx.Limits(max_connections=connections, max_keepalive_connections=connections),
    )
    return type(shipped)(client, retry_timeout_s=shipped.retry_timeout_s)


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def markdown_table(columns, rows):
    lines = [columns, [], *rows]
    text = [f"| {' | '.join(map(str, cells))} |" for cells in lines]
    text[1] = "|---" * len(columns) + "|"
    return text


FLAWED = (
    "**Not a test of the connection limit.** The short request was sent while the long ones were"
    " still being submitted,",
    "so it waited behind them. Kept as the record of a flawed design; pool_retest.jsonl is the"
    " corrected run.",
    "",
)


def report(rows):
    pool, ladder, fanout, prefix = (
        [r for r in rows if r["test"] == test] for test in ("pool", "ladder", "fanout", "prefix")
    )
    lines = ["## pool: a short request while long ones are outstanding", ""]
    if any("all_long_accepted_s" not in r for r in pool):
        lines += FLAWED
    lines += markdown_table(
        [
            "run",
            "long requests",
            "connections",
            "short: accepted after",
            "short: answered after",
            "long: median",
            "long not yet read",
        ],
        [
            [
                r["order"],
                r["fill"],
                r["arm"],
                f"{r['short_submit_s']} s",
                f"{r['short_total_s']} s",
                f"{r['long_median_done_s']} s",
                r["long_unread"],
            ]
            for r in pool
        ],
    )
    lines += ["", "## ladder: requests at once, 512-token answers", ""]
    cells = []
    for r in ladder:
        accepted = [call[0] for call in r["calls"]]
        answered = [call[1] for call in r["calls"]]
        cells.append(
            [
                r["order"],
                r["at_once"],
                f"{r['wall_s']} s",
                f"{r['generated_tokens'] / r['wall_s']:.0f}",
                f"{percentile(answered, 0.5):.1f} s, {percentile(answered, 0.95):.1f} s",
                f"{percentile(accepted, 0.95):.2f} s",
            ]
        )
    lines += markdown_table(
        [
            "run",
            "at once",
            "wall",
            "generated tokens/s",
            "per request: median, p95",
            "submit p95",
        ],
        cells,
    )
    for title, some in (
        ("fanout: 16 prompts x 8 answers", fanout),
        ("prefix: one warm-up, then 16 requests", prefix),
    ):
        lines += ["", f"## {title}", ""]
        lines += markdown_table(
            [
                "run",
                "mode",
                "wall",
                "requests",
                "prompt tokens billed",
                "cached",
                "generated",
                "distinct answers",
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
                    f"{r['distinct_answers']}/{r['answers']}",
                ]
                for r in some
            ],
        )
    return "\n".join(lines) + "\n"


async def measure(cap):
    from looper_sdk import SamplerConfig, SamplingParams
    from transformers import AutoTokenizer

    require_key()
    refuse_to_overwrite(ROWS)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def encode(text):
        return tokenizer(text)["input_ids"]

    def params_for(longest):
        return SamplingParams(max_tokens=longest, temperature=1.0)

    worst = worst_case(TRIALS, encode)
    print(f"{len(TRIALS)} trials, at most ${worst:.2f}; cap ${cap:.2f}", flush=True)
    if worst > cap:
        raise SystemExit("Over the cap before starting.")
    config = SamplerConfig(
        checkpoint_name=f"base:{MODEL}", max_seq_len=4096, max_concurrent_sequences=256
    )
    async with await connect("sampler-load") as service:
        sampler = await service.create_sampling_client(config, timeout_s=1800)
        pools = dict(shipped=sampler.transport, wide=widened(sampler.transport))

        def use(arm):
            sampler.transport = pools[arm]

        await one_call(sampler, params_for(64), encode(counting("warm-up")), 1)
        try:
            stamp = time.strftime("%H%M%S")
            spent = await run_all(sampler, params_for, encode, use, stamp, cap=cap)
            print(f"done; about ${spent:.2f} by token counts", flush=True)
        finally:
            use("shipped")
            await pools["wide"].client.aclose()
            await sampler.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--cap", type=float, default=2.0)
    args = parser.parse_args()
    if not args.report:
        asyncio.run(measure(args.cap))
    text = report(read_rows(ROWS))
    ROWS.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
