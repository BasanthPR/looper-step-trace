"""How long are the model's first answers if nothing cuts them off, and what does each token limit lose?

The recipe scores a turn that reaches --max-turn-tokens as 0 without grading it. This samples with a high limit,
grades every program in Docker, and then applies lower limits to the same answers: an answer longer than the limit
counts as wrong, as the recipe would count it.

    uv run python -m lab.lengths          paid, about $0.15; needs Docker and problems/train-100.json
"""
import asyncio, json, os, random, re, sys, time
from pathlib import Path

from lab import sampler as load

LIMITS, HIGH, PROBLEMS, EACH = (1024, 2048, 3072, 4096, 6144), 6144, 24, 2


def table(rows, limits=LIMITS):
    """Per limit: answers cut off, answers right, and right answers the limit would throw away."""
    right = sum(r["reward"] == 1 for r in rows)
    return [dict(limit=n, cut_off=sum(r["tokens"] > n or r["tokens"] >= HIGH for r in rows), right=sum(r["reward"] == 1 and r["tokens"] <= n for r in rows),
                 right_lost=right - sum(r["reward"] == 1 and r["tokens"] <= n for r in rows)) for n in limits]


def submitted(text):
    """What the recipe would end up grading: the last code block, else the program sent to check_solution in a complete call."""
    calls = re.findall(r"<parameter=code>\n?(.*?)\n?</parameter>", text, re.S)
    return f"```python\n{calls[-1]}\n```" if calls and "```" not in text else text


async def graded(chosen, answers):
    """One reward per (problem index, decoded text), graded in Docker."""
    from looper_cookbook.recipes.code_rl import tasks as deepcoder
    from looper_cookbook.sandboxes.docker import DockerSandbox
    from step_trace.future import Hoisting
    sandbox = DockerSandbox.Config(image="python:3.12-slim", memory_mb=1024, cpus=1.0)
    grading = asyncio.Semaphore(4)          # well under the 8 CPUs, so no answer fails for want of a core

    async def grade(problem, text):
        task = deepcoder.task(problem, sandbox=sandbox, max_episode_tokens=8192)
        async with grading:
            verifier = await Hoisting.Config(inner=task.verifier).build()
            score = await verifier.verify([dict(role="user", content=problem.question), dict(role="assistant", content=submitted(text))], None)
        return score.reward

    return await asyncio.gather(*(grade(chosen[i], text) for i, text in answers))


def chosen_problems(formatter, TOOLS):
    """The same problems every time: prompts short enough to leave room for the highest limit."""
    import train
    prompt = lambda p: formatter.build_generation_prompt([dict(role="user", content=p.question)], TOOLS)
    pool = [p for p in train.saved(Path("problems") / "train-100.json", None) if len(prompt(p)) <= 8192 - HIGH]
    return random.Random(0).sample(pool, PROBLEMS), prompt


async def regrade():
    """Grades the saved answers again, free. Token counts stay as measured."""
    from looper_cookbook.environments.coding import TOOLS
    from looper_cookbook.message_formatters.models import message_formatter
    from transformers import AutoTokenizer
    formatter = message_formatter(load.MODEL, AutoTokenizer.from_pretrained(load.MODEL), enable_thinking=False)
    chosen, _ = chosen_problems(formatter, TOOLS)
    out = Path("results") / "lengths.json"; saved = json.loads(out.read_text())
    texts = json.loads((Path("runs") / "lengths_answers.json").read_text())
    rows = saved["answers"]
    for row, reward in zip(rows, await graded(chosen, [(r["problem"], text) for r, text in zip(rows, texts)])):
        row["reward"] = reward
    saved.update(limits=table(rows), graded="last code block, else the last complete check_solution call")
    out.write_text(json.dumps(saved, indent=1)); print(json.dumps(saved["limits"]))


async def main():
    from looper_cookbook.environments.coding import TOOLS
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_sdk import SamplerConfig, SamplingParams, ServiceClient
    from transformers import AutoTokenizer
    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    tokenizer = AutoTokenizer.from_pretrained(load.MODEL)
    formatter = message_formatter(load.MODEL, tokenizer, enable_thinking=False)
    chosen, prompt = chosen_problems(formatter, TOOLS)
    async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="answer-lengths").build() as service:
        sampler = await service.create_sampling_client(SamplerConfig(checkpoint_name=f"base:{load.MODEL}", max_seq_len=8192, max_concurrent_sequences=64), timeout_s=1800)
        params = SamplingParams(max_tokens=HIGH, temperature=1.0, stop_token_ids=tuple(formatter.stop_token_ids))
        try:
            calls = await asyncio.gather(*(load.one_call(sampler, params, prompt(p), EACH) for p in chosen))
            used = await load.usage_of(calls)
        finally:
            await sampler.stop()
    answers = [(i, tokenizer.decode(s.token_ids), len(s.token_ids)) for i, call in enumerate(calls) for s in call["result"].sequences]
    rewards = await graded(chosen, [(i, text) for i, text, _ in answers])
    rows = [dict(problem=i, tokens=n, reward=reward, code_block="```" in text, tool_call="<tool_call>" in text) for (i, text, n), reward in zip(answers, rewards)]
    out = Path("results") / "lengths.json"
    out.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), high=HIGH, usage=used, answers=rows, limits=table(rows)), indent=1))
    Path("runs").mkdir(exist_ok=True)
    (Path("runs") / "lengths_answers.json").write_text(json.dumps([text for _, text, _ in answers]))   # kept out of git, to read
    print(json.dumps(table(rows)), "| tokens", used, "| wrote", out)


if __name__ == "__main__":
    asyncio.run(regrade() if "--regrade" in sys.argv else main())
