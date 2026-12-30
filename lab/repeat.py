"""Does the sampler give the same reply twice at temperature 0?

One turn, no tools run, so nothing but the sampler can differ: the same 16 prompts are sent in two rounds and the token
ids compared.

    uv run python -m lab.repeat          about $0.02; needs the key and problems/livecodebench.json
"""
import asyncio, json, os, time
from pathlib import Path

from lab import sampler as load

PROMPTS, TOKENS = 16, 512


def compare(first, second):
    """How many replies are identical, and where the others first differ."""
    parted = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) for a, b in zip(first, second) if a != b]
    return dict(prompts=len(first), identical=len(first) - len(parted), first_difference_at=sorted(parted))


async def main():
    import train
    from looper_cookbook.environments.coding import TOOLS
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_sdk import SamplerConfig, SamplingParams, ServiceClient
    from transformers import AutoTokenizer
    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    formatter = message_formatter(load.MODEL, AutoTokenizer.from_pretrained(load.MODEL), enable_thinking=False)
    held = train.saved(Path("problems") / "livecodebench.json", None)
    prompts = [formatter.build_generation_prompt([dict(role="user", content=p.question)], TOOLS) for p in train.fitting(held, formatter, room=6144)[:PROMPTS]]
    async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="repeat").build() as service:
        sampler = await service.create_sampling_client(SamplerConfig(checkpoint_name=f"base:{load.MODEL}", max_seq_len=8192, max_concurrent_sequences=PROMPTS), timeout_s=1800)
        params = SamplingParams(max_tokens=TOKENS, temperature=0.0, stop_token_ids=tuple(formatter.stop_token_ids))
        try:
            rounds = []
            for _ in range(2):
                calls = await asyncio.gather(*(load.one_call(sampler, params, p, 1) for p in prompts))
                rounds.append([list(c["result"].sequences[0].token_ids) for c in calls])
        finally:
            await sampler.stop()
    found = compare(*rounds)
    Path("results/repeat.json").write_text(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), max_tokens=TOKENS, temperature=0.0, **found), indent=1))
    print(json.dumps(found))


if __name__ == "__main__":
    asyncio.run(main())
