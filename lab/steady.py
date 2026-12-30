"""The recipe's own prompts, sent to an adapter sampler (the one training uses) at a steady rate.

lab/sampler.py sends bursts, which hide how a queue builds. Here requests arrive at random (Poisson) at a set rate,
whether or not the earlier ones are done, and every time is counted from when a request was due, not from when it could
be sent. The rates run up and then down. It also repeats the n=8 comparison on this sampler with real prompts.

    uv run python -m lab.steady             paid; needs problems/train-100.json
    uv run python -m lab.steady --report    free
"""
import argparse, asyncio, json, os, random, time
from pathlib import Path

from lab import sampler as load
from step_trace.connections import CONNECTIONS

ROWS = Path("results/steady.jsonl")
RATES, SECONDS, LONGEST = (2, 6, 12), 15, 2048


def due(rate, count, seed):
    """Arrival times in seconds: exponential gaps with mean 1/rate, the same for the same seed."""
    rng, at, times = random.Random(seed), 0.0, []
    for _ in range(count):
        at += rng.expovariate(rate)
        times.append(at)
    return times


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


async def window(sampler, params, longest, prompts, rate, seed):
    times, start = due(rate, len(prompts), seed), time.monotonic()

    async def arrive(prompt, at):
        await asyncio.sleep(max(0.0, start + at - time.monotonic()))
        sent = time.monotonic()
        call = await load.one_call(sampler, params, prompt, 1)
        return dict(call, late=sent - (start + at), accept=call["accepted"] - (start + at), latency=call["done"] - (start + at))

    calls = await asyncio.gather(*(arrive(p, at) for p, at in zip(prompts, times)))
    wall = max(c["done"] for c in calls) - start
    lengths = [sum(len(s.token_ids) for s in c["result"].sequences) for c in calls]
    spread = lambda key: [round(percentile([c[key] for c in calls], q), 2) for q in (0.5, 0.95)]
    used = await load.usage_of(calls)
    return dict(test="steady", rate=rate, requests=len(calls), wall_s=round(wall, 2), done_per_s=round(len(calls) / wall, 2),
                generated_per_s=round(sum(lengths) / wall), accept_s=spread("accept"), latency_s=spread("latency"), sent_late_s=spread("late"),
                length=[percentile(lengths, 0.5), percentile(lengths, 0.95)], at_limit=sum(n >= longest for n in lengths), **used,
                calls=[[round(c["accept"], 3), round(c["latency"], 3), n] for c, n in zip(calls, lengths)])


async def fan(sampler, params, prompts, mode):
    """len(prompts) problems, eight answers each: in one request, or in eight."""
    start = time.monotonic()
    requests = [(p, 8) for p in prompts] if mode == "one request" else [(p, 1) for p in prompts for _ in range(8)]
    calls = await asyncio.gather(*(load.one_call(sampler, params, p, n) for p, n in requests))
    return dict(test="fanout", mode=mode, requests=len(calls), wall_s=round(max(c["done"] for c in calls) - start, 2), **await load.usage_of(calls),
                answers=sum(len(c["result"].sequences) for c in calls))


def plan():
    return ([dict(test="steady", rate=r, count=r * SECONDS, seed=r) for r in RATES + RATES[::-1]]
            + [dict(test="fanout", mode=m) for m in ("one request", "eight requests", "eight requests", "one request")])


async def run_all(sampler, params, longest, render, out=ROWS, trials=None, cap=1.0, switch=None):
    """`render(tag, i)` is the i-th prompt of a trial. Each trial gets its own tag, so none reuses another's cache."""
    spent = load.CLIENT
    for t, trial in enumerate(trials or plan()):
        if "pool" in trial:
            switch(trial["pool"])
        if trial["test"] == "steady":
            row = await window(sampler, params, longest, [render(t, i) for i in range(trial["count"])], trial["rate"], trial["seed"])
        else:
            row = await fan(sampler, params, [render(t, i) for i in range(8)], trial["mode"])
        spent += row["prompt_tokens"] * load.PROMPT + row["generated_tokens"] * load.SAMPLE
        row.update(order=t, spent_so_far=round(spent, 4), **({"pool": trial["pool"]} if "pool" in trial else {}))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print({k: v for k, v in row.items() if k != "calls"}, flush=True)
        if spent > cap:
            raise SystemExit(f"Stopped: ${spent:.2f} is over the ${cap:.2f} cap.")
    return spent


def pool_plan(rate=12):
    """The busiest rate on the SDK's own connections and on more, A-B-B-A. Same arrival times every time."""
    return [dict(test="steady", rate=rate, count=rate * SECONDS, seed=rate, pool=pool) for pool in ("sdk", "wide", "wide", "sdk")]


def report(rows):
    lines = ["## steady arrivals on the adapter sampler", "",
             "Seconds are median, p95, counted from when the request was due.", "",
             "| run | arrivals/s | requests | answered/s | tokens/s | accepted after | answered after | answer length | at the limit | sent late |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    both = lambda pair, unit="": f"{pair[0]}{unit}, {pair[1]}{unit}"
    lines += [f"| {r['order']} {r.get('pool', '')} | {r['rate']} | {r['requests']} | {r['done_per_s']} | {r['generated_per_s']:,} | {both(r['accept_s'])} | "
              f"{both(r['latency_s'])} | {both(r['length'])} | {r['at_limit']} | {both(r['sent_late_s'])} |" for r in rows if r["test"] == "steady"]
    if not any(r["test"] == "fanout" for r in rows):
        return "\n".join(lines) + "\n"
    lines += ["", "## eight answers to 8 problems: one request or eight, adapter sampler", "",
              "| run | mode | wall | requests | prompt tokens billed | cached | generated |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['order']} | {r['mode']} | {r['wall_s']} s | {r['requests']} | {r['prompt_tokens']:,} | {r['cached_tokens']:,} | {r['generated_tokens']:,} |"
              for r in rows if r["test"] == "fanout"]
    return "\n".join(lines) + "\n"


async def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--report", action="store_true")
    parser.add_argument("--pool", action="store_true", help="only the busiest rate, with and without more connections")
    args = parser.parse_args()
    out = ROWS.with_name("steady_pool.jsonl") if args.pool else ROWS
    if not args.report:
        import train
        from looper_cookbook.environments.coding import TOOLS
        from looper_cookbook.message_formatters.models import message_formatter
        from looper_cookbook.recipes.code_rl.train import LEARNING_RATES
        from looper_sdk import AdamW, Lora, SamplingParams, ServiceClient, TrainingConfig
        from step_trace import data
        from transformers import AutoTokenizer
        if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
        if out.exists(): raise SystemExit(f"{out} exists; move it away before paying for another run.")
        formatter = message_formatter(load.MODEL, AutoTokenizer.from_pretrained(load.MODEL), enable_thinking=False)
        problems = train.saved(Path("problems") / "train-100.json", lambda: data.problems("train", limit=100))
        stamp = time.strftime("%H%M%S")
        render = lambda t, i: formatter.build_generation_prompt([dict(role="user", content=f"[{stamp}-{t}-{i}]\n{problems[i % len(problems)].question}")], TOOLS)
        config = TrainingConfig(model=load.MODEL, kind=Lora(rank=32), max_seq_len=8192, tokens_per_step=64 * 8192,
                                optimizer=AdamW(learning_rate=LEARNING_RATES["lora"], betas=(0.9, 0.95), max_grad_norm=1.0))
        async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="steady-rate").build() as service:
            began = time.monotonic()
            trainer = await service.create_training_client(config, timeout_s=1800)
            sampler = await trainer.create_sampling_client(max_seq_len=8192, max_concurrent_sequences=256, timeout_s=1800)
            await (await trainer.publish_weights()).result(timeout_s=600)          # only after the sampler exists
            print(f"run and adapter sampler ready after {time.monotonic() - began:.0f} s", flush=True)
            params = SamplingParams(max_tokens=LONGEST, temperature=1.0, stop_token_ids=tuple(formatter.stop_token_ids))
            await fan(sampler, params, [render(99, i) for i in range(2)], "one request")          # warm-up, not recorded
            pools = dict(sdk=sampler.transport, wide=load.widened(sampler.transport, CONNECTIONS))
            try:
                spent = await run_all(sampler, params, LONGEST, render, out=out, trials=pool_plan() if args.pool else None,
                                      cap=1.0, switch=lambda name: setattr(sampler, "transport", pools[name]))
                print(f"done; about ${spent:.2f} by token counts", flush=True)
            finally:
                sampler.transport = pools["sdk"]
                await sampler.stop()
    text = report([json.loads(line) for line in out.read_text().splitlines()])
    out.with_suffix(".md").write_text(text); print(text)


if __name__ == "__main__":
    asyncio.run(main())
