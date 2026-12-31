"""Which prompt, and which problems, give GRPO something to learn from?

GRPO learns only from a problem whose attempts scored differently. This runs the recipe's own
rollout (two turns, the check_solution tool, grading in Docker) on the base model, without
training.

    uv run python -m lab.screen compare    the stock prompt against one that states the token limit
    uv run python -m lab.screen select     keeps training problems solved sometimes, not always

About $0.20 and $1. Needs Docker, LOOPER_API_KEY and problems/, which train.py downloads.
"""

import argparse
import asyncio
import dataclasses
import json
import random
from pathlib import Path

from lab.common import canary_load, chat_formatter, connect, docker_sandbox, now, require_key
from step_trace.prompt import stating_limit
from step_trace.summarize import cost, cut_off

EACH = 4  # attempts a problem
CHUNK = 64  # attempts in flight
PROMPTS = ("stock", "limit_stated")


def arm_row(attempts):
    """What one prompt's attempts came to."""
    groups = {}
    for a in attempts:
        groups.setdefault(a["task"], []).append(a["reward"])
    generated = sum(sum(a["turn_tokens"]) for a in attempts)
    right = sum(a["reward"] == 1 for a in attempts)
    return dict(
        attempts=len(attempts),
        problems=len(groups),
        cut_off=sum(map(cut_off, attempts)),
        right=right,
        mixed=sum(len(set(scores)) > 1 for scores in groups.values()),
        generated=generated,
        right_per_million=round(right / generated * 1e6) if generated else 0,
    )


def keep(rewards):
    """Whether some attempts solved the problem and some did not."""
    return 0 < sum(r == 1 for r in rewards) < len(rewards)


async def attempted(tasks, runtime, sampler, load):
    """Makes EACH attempts at every (name, task). Returns the trace records and token counts."""
    import train
    from step_trace.record import Recorder, Traced

    records, used = [], {}
    at_once = CHUNK // EACH
    for i in range(0, len(tasks), at_once):
        recorder = Recorder(8)
        attempts = [
            Traced(task, recorder, name)
            for name, task in tasks[i : i + at_once]
            for _ in range(EACH)
        ]
        await train.guarded(attempts, runtime, sampler, recorder, load, 1.5)
        await recorder.usage()
        records += recorder.attempts
        for kind, count in recorder.tokens.items():
            used[kind] = used.get(kind, 0) + count
        print(f"{min(i + at_once, len(tasks))} of {len(tasks)} problem arms attempted", flush=True)
    return records, used


async def compare_prompts(chosen, task, attempt, out):
    # The two prompts run next to each other, so a change at the service hits both.
    named = []
    for n, i in enumerate(chosen):
        named += [(2 * n, task(i, stated=False)), (2 * n + 1, task(i, stated=True))]
    records, used = await attempt(named)
    arms = {
        name: arm_row([a for a in records if a["task"] % 2 == stated])
        for stated, name in enumerate(PROMPTS)
    }
    result = dict(at=now(), problems=chosen, each=EACH, arms=arms, usd=cost(used), attempts=records)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(arms), "| usd", cost(used))


async def select_problems(candidates, problems, task, attempt, args, out):
    kept, right_of_each, dollars = [], {}, 0.0
    at_once = CHUNK // EACH
    for start in range(0, len(candidates), at_once):
        batch = candidates[start : start + at_once]
        records, used = await attempt([(i, task(i, args.state_limit)) for i in batch])
        dollars += cost(used) or 0.0
        for i in batch:
            rewards = [a["reward"] for a in records if a["task"] == i]
            right_of_each[i] = sum(r == 1 for r in rewards)
            if keep(rewards):
                kept.append(i)
        chosen = [dataclasses.asdict(problems[i]) for i in kept]
        Path("problems/train-mixed.json").write_text(json.dumps(chosen))
        result = dict(
            at=now(),
            state_limit=args.state_limit,
            each=EACH,
            screened=len(right_of_each),
            kept=kept,
            usd=round(dollars, 3),
            right_of_each=right_of_each,
        )
        out.write_text(json.dumps(result, indent=1))
        print(f"kept {len(kept)} of {len(right_of_each)} screened, ${dollars:.2f}", flush=True)
        if len(kept) >= args.want:
            break


def arguments():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_argument("what", choices=("compare", "select"))
    cli.add_argument("--state-limit", action="store_true", help="select with the limit stated")
    cli.add_argument("--problems", type=int, default=24, help="compare: how many problems")
    cli.add_argument("--want", type=int, default=96, help="select: stop once this many are kept")
    cli.add_argument("--most", type=int, default=320, help="select: screen at most this many")
    return cli.parse_args()


async def main():
    import train
    from looper_cookbook.environments.coding import TOOLS
    from looper_cookbook.episode_sessions.base import EpisodeSession
    from looper_sdk import SamplerConfig

    from step_trace.connections import roomy

    args = arguments()
    require_key()
    recipe = train.arguments([])
    formatter = chat_formatter(recipe.model)
    sandbox = docker_sandbox(recipe.image)
    runtime = EpisodeSession.Runtime(formatter=formatter, params=train.loop_config(recipe).params)
    problems = train.saved(Path("problems/train-100.json"), None)
    held_out = train.saved(Path("problems/livecodebench.json"), None)
    leaked = set(train.data.leaks(problems, held_out))
    room = recipe.max_episode_tokens - recipe.max_turn_tokens

    def stated_problem(i):
        return stating_limit(problems[i], recipe.max_turn_tokens)

    def fits(i):
        # Measured with the longer prompt, so both prompts are asked about the same problems.
        messages = [dict(role="user", content=stated_problem(i).question)]
        return len(formatter.build_generation_prompt(messages, TOOLS)) <= room

    def task(i, stated):
        problem = stated_problem(i) if stated else problems[i]
        made = train.deepcoder.task(
            problem, sandbox=sandbox, max_episode_tokens=recipe.max_episode_tokens
        )
        return train.on_demand(train.hoisting(made))

    candidates = [i for i in range(len(problems)) if i not in leaked and fits(i)]
    random.Random(1).shuffle(candidates)
    out = Path(f"results/screen_{args.what}.json")
    async with await connect(f"screen-{args.what}", roomy()) as service:
        sampler = await service.create_sampling_client(
            SamplerConfig(
                checkpoint_name=f"base:{recipe.model}",
                max_seq_len=recipe.max_episode_tokens,
                max_concurrent_sequences=CHUNK,
            ),
            timeout_s=1800,
        )
        load = await canary_load(sandbox)

        async def attempt(tasks):
            return await attempted(tasks, runtime, sampler, load)

        try:
            if args.what == "compare":
                await compare_prompts(candidates[: args.problems], task, attempt, out)
            else:
                await select_problems(candidates[: args.most], problems, task, attempt, args, out)
        finally:
            await sampler.stop()


if __name__ == "__main__":
    asyncio.run(main())
