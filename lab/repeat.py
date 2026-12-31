"""Does the sampler give the same reply twice at temperature 0?

One turn and no tools, so nothing but the sampler can differ. The same 16 prompts go out in two
rounds, and the token ids are compared.

    uv run python -m lab.repeat    about $0.02; needs the key and problems/livecodebench.json
"""

import asyncio
import json
from pathlib import Path

from lab import sampler as load
from lab.common import chat_formatter, connect, now, require_key

PROMPTS = 16
TOKENS = 512


def first_difference(one, other):
    for i, (a, b) in enumerate(zip(one, other)):
        if a != b:
            return i
    return min(len(one), len(other))


def compare(first, second):
    """How many replies are identical, and where the others first differ."""
    parted = sorted(first_difference(a, b) for a, b in zip(first, second) if a != b)
    return dict(prompts=len(first), identical=len(first) - len(parted), first_difference_at=parted)


async def main():
    from looper_cookbook.environments.coding import TOOLS
    from looper_sdk import SamplerConfig, SamplingParams

    import train

    require_key()
    formatter = chat_formatter(load.MODEL)
    held_out = train.saved(Path("problems/livecodebench.json"), None)
    prompts = [
        formatter.build_generation_prompt([dict(role="user", content=problem.question)], TOOLS)
        for problem in train.fitting(held_out, formatter, room=6144)[:PROMPTS]
    ]
    config = SamplerConfig(
        checkpoint_name=f"base:{load.MODEL}", max_seq_len=8192, max_concurrent_sequences=PROMPTS
    )
    params = SamplingParams(
        max_tokens=TOKENS, temperature=0.0, stop_token_ids=tuple(formatter.stop_token_ids)
    )
    rounds = []
    async with await connect("repeat") as service:
        sampler = await service.create_sampling_client(config, timeout_s=1800)
        try:
            for _ in range(2):
                calls = await asyncio.gather(
                    *(load.one_call(sampler, params, prompt, 1) for prompt in prompts)
                )
                rounds.append([list(call["result"].sequences[0].token_ids) for call in calls])
        finally:
            await sampler.stop()
    found = compare(*rounds)
    result = dict(at=now(), max_tokens=TOKENS, temperature=0.0, **found)
    Path("results/repeat.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(found))


if __name__ == "__main__":
    asyncio.run(main())
