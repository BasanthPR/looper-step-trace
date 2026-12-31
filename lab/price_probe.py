"""What does Looper charge?

I found token counts in the docs but no prices, so this spends a little on two known mixes and
compares them with the bill. One mix mostly reads and the other mostly writes, so the two prices can
be told apart. At most about 60,000 tokens.

    uv run python -m lab.price_probe    then read the Billing page
"""

import asyncio
import json
import time
from pathlib import Path

from lab.common import connect, now, require_key

MODEL = "Qwen/Qwen3.5-9B"
SENTENCE = "The quick brown fox jumps over the lazy dog. "  # about 10 tokens

# Name, prompts, repeats of the sentence, answers per prompt, longest answer.
MIXES = (("mostly_reading", 8, 300, 1, 16), ("mostly_writing", 4, 1, 8, 1024))


async def probe(sampler, tokenizer, params_for, mixes=MIXES):
    rows = []
    for name, prompts, repeats, n, longest in mixes:
        began = time.monotonic()
        operations = []
        for i in range(prompts):
            ending = "Now count upward from one, without stopping."
            text = f"Request {name} {i}. {SENTENCE * repeats}{ending}"
            tokens = tokenizer(text)["input_ids"]
            operations.append(await sampler.sample(tokens, params=params_for(longest), n=n))
        await asyncio.gather(*(op.result(timeout_s=1800) for op in operations))
        used = [await op.usage() for op in operations]
        rows.append(
            dict(
                mix=name,
                requests=prompts,
                answers_each=n,
                seconds=round(time.monotonic() - began, 2),
                prompt_tokens=sum(u.num_prompt_tokens for u in used),
                generated_tokens=sum(u.num_generated_tokens for u in used),
                cached_tokens=sum(u.num_cached_tokens for u in used),
            )
        )
        print(rows[-1], flush=True)
    return rows


async def main():
    from looper_sdk import SamplerConfig, SamplingParams
    from transformers import AutoTokenizer

    require_key()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    config = SamplerConfig(
        checkpoint_name=f"base:{MODEL}", max_seq_len=4096, max_concurrent_sequences=32
    )

    def params_for(longest):
        return SamplingParams(max_tokens=longest, temperature=1.0)

    async with await connect("price-probe") as service:
        began = time.monotonic()
        sampler = await service.create_sampling_client(config, timeout_s=1800)
        ready_s = round(time.monotonic() - began, 1)
        rows = await probe(sampler, tokenizer, params_for)
    out = Path("results/price_probe.json")
    result = dict(model=MODEL, sampler_ready_s=ready_s, at=now(), mixes=rows)
    out.write_text(json.dumps(result, indent=1))
    print("sampler ready after", ready_s, "s; wrote", out)


if __name__ == "__main__":
    asyncio.run(main())
