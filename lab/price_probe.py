"""What does Looper charge? The docs list token counts but no price, so spend a little with a known mix and read the bill.

Two mixes that differ, so the price of reading and of writing can be told apart. At most about 60,000 tokens.
Usage: uv run python -m lab.price_probe      then read the Billing page
"""
import asyncio, json, os, time
from pathlib import Path

MODEL = "Qwen/Qwen3.5-9B"
# name, prompts, repeats of the filler sentence (about 10 tokens each), answers per prompt, longest answer
MIXES = (("mostly_reading", 8, 300, 1, 16), ("mostly_writing", 4, 1, 8, 1024))


async def probe(sampler, tokenizer, params_for, mixes=MIXES):
    rows = []
    for name, prompts, repeats, n, longest in mixes:
        texts = [f"Request {name} {i}. " + "The quick brown fox jumps over the lazy dog. " * repeats + "Now count upward from one, without stopping." for i in range(prompts)]
        began = time.monotonic()
        operations = [await sampler.sample(tokenizer(t)["input_ids"], params=params_for(longest), n=n) for t in texts]
        await asyncio.gather(*(op.result(timeout_s=1800) for op in operations))
        used = [await op.usage() for op in operations]
        rows.append(dict(mix=name, requests=prompts, answers_each=n, seconds=round(time.monotonic() - began, 2),
                         prompt_tokens=sum(u.num_prompt_tokens for u in used), generated_tokens=sum(u.num_generated_tokens for u in used),
                         cached_tokens=sum(u.num_cached_tokens for u in used)))
        print(rows[-1], flush=True)
    return rows


async def main():
    from looper_sdk import SamplerConfig, SamplingParams, ServiceClient
    from transformers import AutoTokenizer
    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="price-probe").build() as service:
        began = time.monotonic()
        sampler = await service.create_sampling_client(SamplerConfig(checkpoint_name=f"base:{MODEL}", max_seq_len=4096, max_concurrent_sequences=32), timeout_s=1800)
        ready_s = round(time.monotonic() - began, 1)
        rows = await probe(sampler, tokenizer, lambda longest: SamplingParams(max_tokens=longest, temperature=1.0))
    out = Path("results") / "price_probe.json"; out.write_text(json.dumps(dict(model=MODEL, sampler_ready_s=ready_s, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), mixes=rows), indent=1))
    print("sampler ready after", ready_s, "s; wrote", out)


if __name__ == "__main__":
    asyncio.run(main())
