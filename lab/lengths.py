"""How long are the model's first answers if nothing cuts them off, and what does each limit lose?

The recipe scores a turn that reaches --max-turn-tokens as 0 without grading it. This samples with
a high limit, grades every program in Docker, and then applies lower limits to the same answers.

    uv run python -m lab.lengths              paid, about $0.15; needs Docker and problems/
    uv run python -m lab.lengths --regrade    free: grades the saved answers again
"""

import asyncio
import json
import random
import re
import sys
from pathlib import Path

from lab import sampler as load
from lab.common import chat_formatter, connect, docker_sandbox, now, require_key

HIGH = 6144
LIMITS = (1024, 2048, 3072, 4096, HIGH)
PROBLEMS = 24
EACH = 2
OUT = Path("results/lengths.json")
ANSWERS = Path("runs/lengths_answers.json")  # the full text, kept out of git


def table(rows, limits=LIMITS):
    """For each limit: answers cut off, answers right, and right answers the limit throws away."""
    right = [r["tokens"] for r in rows if r["reward"] == 1]
    found = []
    for limit in limits:
        kept = sum(tokens <= limit for tokens in right)
        cut = sum(r["tokens"] > limit or r["tokens"] >= HIGH for r in rows)
        found.append(dict(limit=limit, cut_off=cut, right=kept, right_lost=len(right) - kept))
    return found


def submitted(text):
    """What the recipe would grade: the last code block, or else the last complete tool call."""
    calls = re.findall(r"<parameter=code>\n?(.*?)\n?</parameter>", text, re.S)
    if calls and "```" not in text:
        return f"```python\n{calls[-1]}\n```"
    return text


async def graded(problems, answers):
    """One reward for each (problem index, text)."""
    from looper_cookbook.recipes.code_rl import tasks as deepcoder

    from step_trace.future import Hoisting

    sandbox = docker_sandbox()
    grading = asyncio.Semaphore(4)  # well under the 8 CPUs, so no answer fails for want of one

    async def grade(problem, text):
        task = deepcoder.task(problem, sandbox=sandbox, max_episode_tokens=8192)
        messages = [
            dict(role="user", content=problem.question),
            dict(role="assistant", content=submitted(text)),
        ]
        async with grading:
            verifier = await Hoisting.Config(inner=task.verifier).build()
            return (await verifier.verify(messages, None)).reward

    return await asyncio.gather(*(grade(problems[i], text) for i, text in answers))


def chosen_problems(formatter):
    """The same problems every time, with prompts that leave room for the highest limit."""
    from looper_cookbook.environments.coding import TOOLS

    import train

    def prompt(problem):
        messages = [dict(role="user", content=problem.question)]
        return formatter.build_generation_prompt(messages, TOOLS)

    problems = train.saved(Path("problems/train-100.json"), None)
    fitting = [problem for problem in problems if len(prompt(problem)) <= 8192 - HIGH]
    return random.Random(0).sample(fitting, PROBLEMS), prompt


async def regrade():
    """Grades the saved answers again. Token counts stay as measured."""
    problems, _ = chosen_problems(chat_formatter(load.MODEL))
    saved = json.loads(OUT.read_text())
    rows, texts = saved["answers"], json.loads(ANSWERS.read_text())
    rewards = await graded(problems, [(r["problem"], text) for r, text in zip(rows, texts)])
    for row, reward in zip(rows, rewards):
        row["reward"] = reward
    saved["limits"] = table(rows)
    saved["graded"] = "last code block, else the last complete check_solution call"
    OUT.write_text(json.dumps(saved, indent=1))
    print(json.dumps(saved["limits"]))


async def main():
    from looper_sdk import SamplerConfig, SamplingParams
    from transformers import AutoTokenizer

    require_key()
    tokenizer = AutoTokenizer.from_pretrained(load.MODEL)
    formatter = chat_formatter(load.MODEL)
    problems, prompt = chosen_problems(formatter)
    config = SamplerConfig(
        checkpoint_name=f"base:{load.MODEL}", max_seq_len=8192, max_concurrent_sequences=64
    )
    params = SamplingParams(
        max_tokens=HIGH, temperature=1.0, stop_token_ids=tuple(formatter.stop_token_ids)
    )
    async with await connect("answer-lengths") as service:
        sampler = await service.create_sampling_client(config, timeout_s=1800)
        try:
            calls = await asyncio.gather(
                *(load.one_call(sampler, params, prompt(problem), EACH) for problem in problems)
            )
            used = await load.usage_of(calls)
        finally:
            await sampler.stop()

    answers = [(i, s.token_ids) for i, call in enumerate(calls) for s in call["result"].sequences]
    texts = [tokenizer.decode(tokens) for _, tokens in answers]
    rewards = await graded(problems, [(i, text) for (i, _), text in zip(answers, texts)])
    rows = [
        dict(
            problem=i,
            tokens=len(tokens),
            reward=reward,
            code_block="```" in text,
            tool_call="<tool_call>" in text,
        )
        for (i, tokens), text, reward in zip(answers, texts, rewards)
    ]
    result = dict(at=now(), high=HIGH, usage=used, answers=rows, limits=table(rows))
    OUT.write_text(json.dumps(result, indent=1))
    ANSWERS.parent.mkdir(exist_ok=True)
    ANSWERS.write_text(json.dumps(texts))
    print(json.dumps(result["limits"]), "| tokens", used, "| wrote", OUT)


if __name__ == "__main__":
    asyncio.run(regrade() if "--regrade" in sys.argv else main())
