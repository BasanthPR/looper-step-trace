"""Follow-up to lab/sampler.py.

1. Requests are accepted at only 10 to 17 a second. Is that this client opening connections, or the service?
   128 calls at once: free status reads against one-token submissions, on new connections against open ones.
2. With every long request accepted first, does a short request still wait when more than 100 are outstanding?

    uv run python -m lab.submit        paid, about $0.70; the forecast is in results/sampler_forecast.md
"""
import asyncio, json, os, statistics, time
from pathlib import Path

from lab import sampler as load

BURSTS = [("status", "new"), ("status", "open"), ("submit", "open"), ("submit", "new")]


async def burst(call, count=128):
    began, at = time.monotonic(), []

    async def timed():
        value = await call()
        at.append(time.monotonic() - began)
        return value

    values = await asyncio.gather(*(timed() for _ in range(count)))
    return values, dict(calls=count, first_s=round(min(at), 2), median_s=round(statistics.median(at), 2), last_s=round(max(at), 2),
                        per_s=round(count / max(at), 1))


async def admission(sampler, params_for, prompt, fresh, out):
    """`fresh()` points the sampler at a new pool, with no connection open yet."""
    async def status():
        return await sampler.status()

    async def submit():
        return await sampler.sample(prompt, params=params_for(1), n=1)

    for order, (kind, connections) in enumerate(BURSTS + BURSTS[::-1]):
        fresh()
        if connections == "open":
            await burst(status)                              # opens the connections, then they are reused
        values, row = await burst(status if kind == "status" else submit)
        if kind == "submit":
            await asyncio.gather(*(v.result(timeout_s=600) for v in values))
        row = dict(test="admission", order=order, kind=kind, connections=connections, **row)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)


async def main():
    from looper_sdk import SamplerConfig, SamplingParams, ServiceClient
    from transformers import AutoTokenizer
    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    bursts, pool = Path("results/admission.jsonl"), Path("results/pool_retest.jsonl")
    if bursts.exists() or pool.exists(): raise SystemExit("Results exist; move them away before paying for another run.")
    tokenizer = AutoTokenizer.from_pretrained(load.MODEL)
    encode = lambda text: tokenizer(text)["input_ids"]
    trials = [t for t in load.TRIALS if t["test"] == "pool"]
    print(f"at most ${load.worst_case(trials, encode):.2f}", flush=True)
    async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="sampler-admission").build() as service:
        sampler = await service.create_sampling_client(SamplerConfig(checkpoint_name=f"base:{load.MODEL}", max_seq_len=4096, max_concurrent_sequences=256), timeout_s=1800)
        shipped, opened = sampler.transport, []
        params_for = lambda longest: SamplingParams(max_tokens=longest, temperature=1.0)

        def fresh():
            opened.append(load.widened(shipped))
            sampler.transport = opened[-1]

        try:
            await load.one(sampler, params_for, (encode(load.counting("warm-up")), 64, 1))
            await admission(sampler, params_for, encode("Count: 1, 2, 3,"), fresh, bursts)
            fresh()
            pools = dict(shipped=shipped, wide=opened[-1])
            await load.run_all(sampler, params_for, encode, lambda arm: setattr(sampler, "transport", pools[arm]), time.strftime("%H%M%S"), out=pool, trials=trials, cap=2.0)
        finally:
            sampler.transport = shipped
            for transport in opened:
                await transport.client.aclose()
            await sampler.stop()


if __name__ == "__main__":
    asyncio.run(main())
