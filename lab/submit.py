"""Follow-up to lab/sampler.py, which left two questions.

1. Requests are accepted at only 10 to 17 a second. Is that this client opening connections, or the
   service? 128 calls at once: free status reads against one-token submissions, on new connections
   and on open ones.
2. Once every long request has been accepted, does a short one still wait when more than 100 are
   outstanding?

    uv run python -m lab.submit    paid, about $0.70; the forecast is in results/sampler_forecast.md
"""

import asyncio
import statistics
import time
from pathlib import Path

from lab import sampler as load
from lab.common import append_row, connect, refuse_to_overwrite, require_key

BURSTS = [("status", "new"), ("status", "open"), ("submit", "open"), ("submit", "new")]
BURST_ROWS = Path("results/admission.jsonl")
POOL_ROWS = Path("results/pool_retest.jsonl")


async def burst(call, count=128):
    """Makes `count` calls at once. Returns their results and when they came back."""
    began = time.monotonic()
    ended = []

    async def timed():
        value = await call()
        ended.append(time.monotonic() - began)
        return value

    values = await asyncio.gather(*(timed() for _ in range(count)))
    return values, dict(
        calls=count,
        first_s=round(min(ended), 2),
        median_s=round(statistics.median(ended), 2),
        last_s=round(max(ended), 2),
        per_s=round(count / max(ended), 1),
    )


async def admission(sampler, params_for, prompt, fresh, out):
    """Times each kind of burst. `fresh()` points the sampler at a pool with nothing open yet."""

    async def status():
        return await sampler.status()

    async def submit():
        return await sampler.sample(prompt, params=params_for(1), n=1)

    for order, (kind, connections) in enumerate(BURSTS + BURSTS[::-1]):
        fresh()
        if connections == "open":
            await burst(status)
        values, times = await burst(status if kind == "status" else submit)
        if kind == "submit":
            await asyncio.gather(*(operation.result(timeout_s=600) for operation in values))
        row = dict(test="admission", order=order, kind=kind, connections=connections, **times)
        append_row(out, row)
        print(row, flush=True)


async def main():
    from looper_sdk import SamplerConfig, SamplingParams
    from transformers import AutoTokenizer

    require_key()
    refuse_to_overwrite(BURST_ROWS, POOL_ROWS)
    tokenizer = AutoTokenizer.from_pretrained(load.MODEL)

    def encode(text):
        return tokenizer(text)["input_ids"]

    def params_for(longest):
        return SamplingParams(max_tokens=longest, temperature=1.0)

    trials = [trial for trial in load.TRIALS if trial["test"] == "pool"]
    print(f"at most ${load.worst_case(trials, encode):.2f}", flush=True)
    config = SamplerConfig(
        checkpoint_name=f"base:{load.MODEL}", max_seq_len=4096, max_concurrent_sequences=256
    )
    async with await connect("sampler-admission") as service:
        sampler = await service.create_sampling_client(config, timeout_s=1800)
        shipped, opened = sampler.transport, []

        def fresh():
            opened.append(load.widened(shipped))
            sampler.transport = opened[-1]

        def use(arm):
            sampler.transport = shipped if arm == "shipped" else opened[-1]

        try:
            await load.one_call(sampler, params_for(64), encode(load.counting("warm-up")), 1)
            await admission(sampler, params_for, encode("Count: 1, 2, 3,"), fresh, BURST_ROWS)
            fresh()
            stamp = time.strftime("%H%M%S")
            await load.run_all(
                sampler, params_for, encode, use, stamp, out=POOL_ROWS, trials=trials
            )
        finally:
            sampler.transport = shipped
            for transport in opened:
                await transport.client.aclose()
            await sampler.stop()


if __name__ == "__main__":
    asyncio.run(main())
