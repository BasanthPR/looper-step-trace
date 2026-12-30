"""Which prompt, and which problems, give GRPO something to learn from?

GRPO learns only from a problem whose attempts scored differently. This runs the recipe's own rollout (two turns, the
check_solution tool, grading in Docker) on the base model and trains nothing.

    uv run python -m lab.screen compare             the stock prompt against one that states the token limit (about $0.20)
    uv run python -m lab.screen select --state-limit    keep training problems solved sometimes, not always (about $1)

Both need Docker, LOOPER_API_KEY and problems/train-100.json (train.py downloads it).
"""
import argparse, asyncio, dataclasses, json, os, random, time
from pathlib import Path

from step_trace.prompt import stating_limit
from step_trace.summarize import cost

EACH, CHUNK = 4, 64                      # attempts a problem, attempts in flight


def arm_row(attempts):
    """What one arm's attempts came to. `attempts` are trace records: task, reward, stop, turn_tokens."""
    groups = {}
    for a in attempts: groups.setdefault(a["task"], []).append(a["reward"])
    generated, right = sum(sum(a["turn_tokens"]) for a in attempts), sum(a["reward"] == 1 for a in attempts)
    return dict(attempts=len(attempts), problems=len(groups), cut_off=sum(a["stop"] in ("max_turn_tokens", "max_episode_tokens") for a in attempts),
                right=right, mixed=sum(len(set(g)) > 1 for g in groups.values()), generated=generated,
                right_per_million=round(right / generated * 1e6) if generated else 0)


def keep(rewards):
    """Solved by some attempts and not by all: the problems a group can learn from."""
    return 0 < sum(r == 1 for r in rewards) < len(rewards)


async def attempted(tasks, runtime, sampler, load):
    """EACH attempts at every (name, task), CHUNK at a time. Returns the trace records and the sampling cost."""
    import train
    from step_trace.record import Recorder, Traced
    records, used = [], {}
    for i in range(0, len(tasks), CHUNK // EACH):
        recorder = Recorder(8)
        attempts = [Traced(train.on_demand(task), recorder, name) for name, task in tasks[i:i + CHUNK // EACH] for _ in range(EACH)]
        await train.guarded(attempts, runtime, sampler, recorder, load, 1.5)
        await recorder.usage(); trace = recorder.trace()
        records += trace["attempts"]
        for kind, count in (trace.get("tokens") or {}).items(): used[kind] = used.get(kind, 0) + count
        print(f"{min(i + CHUNK // EACH, len(tasks))} of {len(tasks)} problem arms attempted", flush=True)
    return records, used


async def main():
    import train
    from looper_cookbook.environments.coding import TOOLS
    from looper_cookbook.episode_sessions.base import EpisodeSession
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_cookbook.sandboxes.docker import DockerSandbox
    from looper_sdk import SamplerConfig, ServiceClient
    from step_trace.canary import metered, timed
    from step_trace.connections import roomy
    from transformers import AutoTokenizer

    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("what", choices=("compare", "select"))
    cli.add_argument("--state-limit", action="store_true", help="select with the line that states the limit")
    cli.add_argument("--problems", type=int, default=24, help="compare: how many problems")
    cli.add_argument("--want", type=int, default=96, help="select: stop once this many are kept")
    cli.add_argument("--most", type=int, default=320, help="select: screen at most this many")
    args = cli.parse_args()
    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")

    base = train.arguments([])
    formatter = message_formatter(base.model, AutoTokenizer.from_pretrained(base.model), enable_thinking=False)
    sandbox = DockerSandbox.Config(image=base.image, memory_mb=1024, cpus=1.0)
    runtime = EpisodeSession.Runtime(formatter=formatter, params=train.loop_config(base).params)
    train_all = train.saved(Path("problems") / "train-100.json", None)
    held = train.saved(Path("problems") / "livecodebench.json", None)
    leaked, room = set(train.data.leaks(train_all, held)), base.max_episode_tokens - base.max_turn_tokens
    # both prompts must fit, so that the two arms are asked about the same problems
    fits = [i for i, p in enumerate(train_all) if i not in leaked
            and len(formatter.build_generation_prompt([dict(role="user", content=stating_limit(p, base.max_turn_tokens).question)], TOOLS)) <= room]
    random.Random(1).shuffle(fits)
    task = lambda i, stated: train.hoisting(train.deepcoder.task(stating_limit(train_all[i], base.max_turn_tokens) if stated else train_all[i],
                                                                 sandbox=sandbox, max_episode_tokens=base.max_episode_tokens))
    out = Path("results") / f"screen_{args.what}.json"
    async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name=f"screen-{args.what}").build(runtime=roomy()) as service:
        sampler = await service.create_sampling_client(SamplerConfig(checkpoint_name=f"base:{base.model}", max_seq_len=base.max_episode_tokens,
                                                                     max_concurrent_sequences=CHUNK), timeout_s=1800)
        load = metered(sandbox, sorted([await timed(sandbox) for _ in range(3)])[1])
        try:
            if args.what == "compare":
                chosen = fits[:args.problems]        # the two arms sit next to each other, so service drift hits both
                records, used = await attempted([(2 * n + stated, task(i, stated)) for n, i in enumerate(chosen) for stated in (0, 1)], runtime, sampler, load)
                rows = {name: arm_row([a for a in records if a["task"] % 2 == stated]) for stated, name in enumerate(("stock", "limit_stated"))}
                out.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), problems=chosen, each=EACH, arms=rows,
                                               usd=cost(used), attempts=records), indent=1))
                print(json.dumps(rows), "| usd", cost(used))
            else:
                kept, screened, dollars = [], {}, 0.0
                for start in range(0, min(args.most, len(fits)), CHUNK // EACH):
                    batch = fits[start:start + CHUNK // EACH]
                    records, used = await attempted([(i, task(i, args.state_limit)) for i in batch], runtime, sampler, load)
                    dollars += cost(used) or 0.0
                    for i in batch:
                        screened[i] = [a["reward"] for a in records if a["task"] == i]
                        if keep(screened[i]): kept.append(i)
                    chosen = [dataclasses.asdict(train_all[i]) for i in kept]
                    Path("problems/train-mixed.json").write_text(json.dumps(chosen))
                    out.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), state_limit=args.state_limit, each=EACH,
                                                   screened=len(screened), kept=kept, usd=round(dollars, 3),
                                                   right_of_each={i: int(sum(r == 1 for r in v)) for i, v in screened.items()}), indent=1))
                    print(f"kept {len(kept)} of {len(screened)} screened, ${dollars:.2f}", flush=True)
                    if len(kept) >= args.want: break
        finally:
            await sampler.stop()


if __name__ == "__main__":
    asyncio.run(main())
