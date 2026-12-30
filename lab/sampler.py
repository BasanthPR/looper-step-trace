"""Black-box load tests of Looper's hosted sampler, as one client sees it.

The SDK returns no per-request server timings, so each test changes one thing and runs both orders.

  pool     does a short request wait when 90 or 110 long ones are outstanding, with the SDK's connections and with more?
  ladder   throughput and latency from 1 to 256 requests at once
  fanout   16 prompts x 8 answers: eight answers in one request (n=8), or eight requests
  prefix   do requests that share the start of a prompt get it from the cache?

    uv run python -m lab.sampler              paid; the forecast is results/sampler_forecast.md
    uv run python -m lab.sampler --report     free: tables from results/sampler.jsonl
"""
import argparse, asyncio, json, os, statistics, time
from pathlib import Path

MODEL = "Qwen/Qwen3.5-9B"
PROMPT, SAMPLE, CLIENT = 0.15e-6, 0.41e-6, 0.01     # dollars per token and per client, results/prices.md
ROWS = Path("results/sampler.jsonl")
SENTENCE = "The quick brown fox jumps over the lazy dog. "  # about 10 tokens

POOL = [(90, "shipped"), (110, "shipped"), (110, "wide"), (90, "wide")]
TRIALS = ([dict(test="pool", fill=f, arm=a) for f, a in POOL + POOL[::-1]]
          + [dict(test="ladder", at_once=c, arm="wide") for c in (1, 16, 64, 128, 256, 256, 128, 64, 16, 1)]
          + [dict(test="fanout", mode=m, arm="wide") for m in ("one request", "eight requests", "eight requests", "one request")]
          + [dict(test="prefix", mode=m, arm="wide") for m in ("shared", "distinct", "distinct", "shared")])


def counting(tag):
    """A base model carries on counting, so the answer runs to max_tokens. The tag comes first, so nothing is shared."""
    return f"{tag}: 1, 2, 3, 4, 5, 6, 7,"


def build(trial, tag, encode):
    """The trial's requests as (prompt tokens, longest answer, answers): 'first' go before the rest, 'main' are measured."""
    if trial["test"] == "pool":
        return dict(first=[(encode(counting(f"{tag}-{i}")), 2048, 1) for i in range(trial["fill"])],
                    main=[(encode(counting(f"{tag}-short")), 16, 1)])
    if trial["test"] == "ladder":
        return dict(first=[], main=[(encode(counting(f"{tag}-{i}")), 512, 1) for i in range(trial["at_once"])])
    if trial["test"] == "fanout":
        prompts = [encode(f"{tag}-{i}. " + SENTENCE * 80 + "1, 2, 3, 4,") for i in range(16)]
        if trial["mode"] == "one request":
            return dict(first=[], main=[(p, 512, 8) for p in prompts])
        return dict(first=[], main=[(p, 512, 1) for p in prompts for _ in range(8)])
    shared = trial["mode"] == "shared"
    head = lambda i: f"{tag if shared else f'{tag}-{i}'}. " + SENTENCE * 150
    return dict(first=[(encode(head("warm") + "Now: 0,"), 16, 1)], main=[(encode(head(i) + f"Item {i}: 1, 2, 3,"), 16, 1) for i in range(16)])


def worst_case(trials, encode):
    """Dollars if every answer runs to its limit."""
    total = CLIENT
    for t, trial in enumerate(trials):
        for prompt, longest, n in sum(build(trial, f"w{t}", encode).values(), []):
            total += len(prompt) * PROMPT + longest * n * SAMPLE
    return total


async def submit_call(sampler, params, prompt, n):
    began = time.monotonic()
    operation = await sampler.sample(prompt, params=params, n=n)
    return dict(operation=operation, began=began, accepted=time.monotonic())


async def finish(call):
    call["result"] = await call["operation"].result(timeout_s=1200)
    call["done"] = time.monotonic()
    return call


async def one_call(sampler, params, prompt, n):
    return await finish(await submit_call(sampler, params, prompt, n))


async def usage_of(calls):
    """The tokens those calls are billed for, as the service counts them."""
    reading = asyncio.Semaphore(32)

    async def used(call):
        async with reading:
            return await call["operation"].usage()

    usage = await asyncio.gather(*(used(c) for c in calls))
    return {f"{k}_tokens": sum(getattr(u, f"num_{k}_tokens") for u in usage) for k in ("prompt", "generated", "cached")}


def submit(sampler, params_for, request):
    prompt, longest, n = request
    return submit_call(sampler, params_for(longest), prompt, n)


async def one(sampler, params_for, request):
    return await finish(await submit(sampler, params_for, request))


async def run_trial(sampler, params_for, trial, tag, encode, settle=2.0):
    requests = build(trial, tag, encode)
    began = time.monotonic()
    # Every 'first' request is accepted before anything else is sent: submissions queue behind one another, and a
    # first version that only waited 2 s measured that queue instead of the connection pool.
    submitted = await asyncio.gather(*(submit(sampler, params_for, r) for r in requests["first"]))
    all_in = round(time.monotonic() - began, 2)
    first = [asyncio.create_task(finish(c)) for c in submitted]
    if trial["test"] == "pool":
        await asyncio.sleep(settle)                 # every long request is now being waited for
    else:
        await asyncio.gather(*first)                # the warm-up is done before the cache is asked for
    main = await asyncio.gather(*(one(sampler, params_for, r) for r in requests["main"]))
    first = await asyncio.gather(*first)
    wall = max(c["done"] for c in first + main) - began
    used = await usage_of(first + main)
    sequences = [s for c in main for s in c["result"].sequences]
    row = dict(trial, wall_s=round(wall, 2), requests=len(first) + len(main),
               **used,
               calls=[[round(c["accepted"] - c["began"], 3), round(c["done"] - c["began"], 3), sum(len(s.token_ids) for s in c["result"].sequences)] for c in main],
               distinct_answers=len({tuple(s.token_ids) for s in sequences}), answers=len(sequences))
    if trial["test"] == "pool":
        probe = main[0]
        row.update(all_long_accepted_s=all_in, short_submit_s=round(probe["accepted"] - probe["began"], 2), short_total_s=round(probe["done"] - probe["began"], 2),
                   long_unread=sum(c["done"] > probe["began"] for c in first),
                   long_first_done_s=round(min(c["done"] - c["began"] for c in first), 2),
                   long_median_done_s=round(statistics.median(c["done"] - c["began"] for c in first), 2))
    return row


async def run_all(sampler, params_for, encode, use, stamp, out=ROWS, trials=TRIALS, cap=2.0, settle=2.0):
    """`use(arm)` picks the connection pool. Rows are written as they finish, so a failure keeps what was paid for."""
    spent = CLIENT
    for t, trial in enumerate(trials):
        use(trial["arm"])
        row = await run_trial(sampler, params_for, trial, f"{stamp}-{t}", encode, settle)
        spent += row["prompt_tokens"] * PROMPT + row["generated_tokens"] * SAMPLE
        row.update(order=t, spent_so_far=round(spent, 4))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print({k: v for k, v in row.items() if k != "calls"}, flush=True)
        if spent > cap:
            raise SystemExit(f"Stopped: ${spent:.2f} is over the ${cap:.2f} cap.")
    return spent


def widened(shipped, connections=1024):
    """The sampler's transport with more connections. The SDK builds its pool without limits, so httpx's 100 applies."""
    import httpx
    client = httpx.AsyncClient(base_url=shipped.client.base_url, headers=shipped.client.headers, timeout=shipped.client.timeout,
                               limits=httpx.Limits(max_connections=connections, max_keepalive_connections=connections))
    return type(shipped)(client, retry_timeout_s=shipped.retry_timeout_s)


def report(rows):
    pct = lambda values, q: sorted(values)[min(len(values) - 1, int(q * len(values)))]
    lines = ["## pool: a short request while long ones are outstanding", "",
             "| run | long requests | connections | short: accepted after | short: answered after | long: median | long not yet read |",
             "|---|---|---|---|---|---|---|"]
    if any(r["test"] == "pool" and "all_long_accepted_s" not in r for r in rows):
        lines[2:2] = ["**Not a test of the connection limit.** The short request was sent while the long ones were still being submitted,",
                      "so it waited behind them. Kept as the record of a flawed design; pool_retest.jsonl is the corrected run.", ""]
    lines += [f"| {r['order']} | {r['fill']} | {r['arm']} | {r['short_submit_s']} s | {r['short_total_s']} s | {r['long_median_done_s']} s | {r['long_unread']} |"
              for r in rows if r["test"] == "pool"]
    lines += ["", "## ladder: requests at once, 512-token answers", "",
              "| run | at once | wall | generated tokens/s | per request: median, p95 | submit p95 |", "|---|---|---|---|---|---|"]
    for r in (r for r in rows if r["test"] == "ladder"):
        total = [c[1] for c in r["calls"]]
        lines.append(f"| {r['order']} | {r['at_once']} | {r['wall_s']} s | {r['generated_tokens'] / r['wall_s']:.0f} | "
                     f"{pct(total, .5):.1f} s, {pct(total, .95):.1f} s | {pct([c[0] for c in r['calls']], .95):.2f} s |")
    for test, title in (("fanout", "fanout: 16 prompts x 8 answers"), ("prefix", "prefix: one warm-up, then 16 requests")):
        lines += ["", f"## {title}", "", "| run | mode | wall | requests | prompt tokens billed | cached | generated | distinct answers |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['order']} | {r['mode']} | {r['wall_s']} s | {r['requests']} | {r['prompt_tokens']:,} | {r['cached_tokens']:,} | "
                  f"{r['generated_tokens']:,} | {r['distinct_answers']}/{r['answers']} |" for r in rows if r["test"] == test]
    return "\n".join(lines) + "\n"


async def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--report", action="store_true"); parser.add_argument("--cap", type=float, default=2.0)
    args = parser.parse_args()
    if not args.report:
        from looper_sdk import SamplerConfig, SamplingParams, ServiceClient
        from transformers import AutoTokenizer
        if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
        if ROWS.exists(): raise SystemExit(f"{ROWS} exists; move it away before paying for another run.")
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        encode = lambda text: tokenizer(text)["input_ids"]
        worst = worst_case(TRIALS, encode)
        print(f"{len(TRIALS)} trials, at most ${worst:.2f}; cap ${args.cap:.2f}", flush=True)
        if worst > args.cap: raise SystemExit("Over the cap before starting.")
        async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="sampler-load").build() as service:
            sampler = await service.create_sampling_client(SamplerConfig(checkpoint_name=f"base:{MODEL}", max_seq_len=4096, max_concurrent_sequences=256), timeout_s=1800)
            pools = dict(shipped=sampler.transport, wide=widened(sampler.transport))
            params_for = lambda longest: SamplingParams(max_tokens=longest, temperature=1.0)
            await one(sampler, params_for, (encode(counting("warm-up")), 64, 1))
            try:
                spent = await run_all(sampler, params_for, encode, lambda arm: setattr(sampler, "transport", pools[arm]), time.strftime("%H%M%S"), cap=args.cap)
                print(f"done; about ${spent:.2f} by token counts", flush=True)
            finally:
                sampler.transport = pools["shipped"]
                await pools["wide"].client.aclose()
                await sampler.stop()
    text = report([json.loads(line) for line in ROWS.read_text().splitlines()])
    ROWS.with_suffix(".md").write_text(text); print(text)


if __name__ == "__main__":
    asyncio.run(main())
