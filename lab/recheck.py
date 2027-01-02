"""Did the model learn to program better, or to finish inside the token limit?

Grades the base model and a saved checkpoint on the same held-out problems, greedy, at the limit
the run trained with (2,048 tokens a turn) and at a larger one (6,144). The episode limit moves
with the turn limit, so the same problems fit every time.

    uv run python -m lab.recheck results/long_run/report.json
    uv run python -m lab.recheck results/long_run/report.json --limits 16384 \
        --out results/recheck_16k.json

Costs about $1. Needs Docker, LOOPER_API_KEY and problems/.
"""

import argparse
import asyncio
import json
from pathlib import Path

from lab.common import canary_load, chat_formatter, connect, docker_sandbox, now
from lab.common import QUEUE_S, refuse_to_overwrite, require_key, stop_sampler
from step_trace.summarize import cost, cut_off

LIMITS = (2048, 6144)
PROBLEMS = 279
ROOM = 6144  # tokens kept for the prompt
CHUNK = 64  # problems in flight for each model
GRADERS = 4  # for each model, so 8 in all, one for each CPU


def by_problem(rows, model, limit):
    found = {}
    for row in rows:
        if (row["model"], row["limit"]) == (model, limit):
            if row["problem"] in found:
                raise ValueError(f"problem {row['problem']} is there twice for {model} at {limit}")
            found[row["problem"]] = row
    return found


def compare(rows, limit):
    """Trained against base at one limit. Both must have attempted the same problems."""
    import train

    base, trained = by_problem(rows, "base", limit), by_problem(rows, "trained", limit)
    if base.keys() != trained.keys():
        missing = sorted(base.keys() ^ trained.keys())
        raise ValueError(f"only one model attempted problems {missing} at {limit}")
    problems = sorted(base)
    before = [base[i]["reward"] for i in problems]
    after = [trained[i]["reward"] for i in problems]
    found = train.outcome(before, after)
    return dict(
        limit=limit,
        problems=len(problems),
        base=sum(before),
        trained=sum(after),
        base_cut_off=sum(row["cut_off"] for row in base.values()),
        trained_cut_off=sum(row["cut_off"] for row in trained.values()),
        change_points=found["change_points"],
        interval_95=found["change_interval_95"],
        newly_solved=found["newly_solved"],
        newly_failed=found["newly_failed"],
        p_value=found["p_value"],
    )


def checkpoint_of(report):
    """The checkpoint of the weights the report's final benchmark measured."""
    if report.get("checkpoint_step") != report.get("steps"):
        raise SystemExit(
            f"The report's checkpoint is from step {report.get('checkpoint_step')}, "
            f"but its benchmark measured step {report.get('steps')}."
        )
    return report["checkpoint"]


def arguments():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_argument("report", type=Path)
    cli.add_argument("--limits", type=int, nargs="+", default=LIMITS)
    cli.add_argument("--out", type=Path, default=Path("results/recheck.json"))
    cli.add_argument("--stop-usd", type=float, default=4.0)
    return cli.parse_args()


async def trained_sampler(service, checkpoint, longest, trained_len=8192):
    """A sampler that serves a saved LoRA. Looper loads it only at the length it was trained with."""
    from looper_sdk import AdamW, Lora, TrainingConfig

    import train

    config = TrainingConfig(
        init_checkpoint_id=checkpoint,
        kind=Lora(rank=32),
        max_seq_len=trained_len,
        tokens_per_step=64 * trained_len,
        optimizer=AdamW(learning_rate=train.LEARNING_RATES["lora"]),
    )
    trainer = await service.create_training_client(config, timeout_s=QUEUE_S)
    return await served(trainer, longest)


async def served(trainer, longest, wait_s=QUEUE_S):
    """A sampler that serves the weights a training client holds now."""
    sampler = await trainer.create_sampling_client(
        max_seq_len=longest, max_concurrent_sequences=CHUNK, timeout_s=wait_s
    )
    # Looper refuses this before a sampler exists.
    await (await trainer.publish_weights()).result(timeout_s=600)
    return sampler


async def base_sampler(service, model, longest):
    from looper_sdk import SamplerConfig

    return await service.create_sampling_client(
        SamplerConfig(
            checkpoint_name=f"base:{model}", max_seq_len=longest, max_concurrent_sequences=CHUNK
        ),
        timeout_s=QUEUE_S,
    )


async def samplers(service, model, checkpoint, longest):
    """Samplers for the base model and for the trained checkpoint."""
    trained = await trained_sampler(service, checkpoint, longest)
    return dict(base=await base_sampler(service, model, longest), trained=trained)


async def main():
    import train
    from looper_cookbook import train_rl

    from step_trace.connections import roomy
    from step_trace.record import Recorder, Traced

    given = arguments()
    require_key()
    refuse_to_overwrite(given.out)
    report = json.loads(given.report.read_text())
    checkpoint = checkpoint_of(report)

    model = train.arguments([]).model
    formatter = chat_formatter(model)
    sandbox = docker_sandbox()
    held_out = train.saved(Path("problems/livecodebench.json"), None)
    fingerprints = train.made_with([], held_out)
    train.check_same_problems(report, fingerprints, keys=("held_out_sha256",))
    problems = train.fitting(held_out, formatter, room=ROOM)[:PROBLEMS]

    tasks, runtimes = {}, {}
    for limit in given.limits:
        episode = limit + ROOM
        flags = ["--max-turn-tokens", str(limit), "--max-episode-tokens", str(episode)]
        loop = train.loop_config(train.arguments(flags))
        runtimes[limit] = train_rl.eval_runtime(loop, formatter)
        tasks[limit] = []
        for problem in problems:
            task = train.deepcoder.task(problem, sandbox=sandbox, max_episode_tokens=episode)
            tasks[limit].append(train.on_demand(train.hoisting(task)))

    rows, used = [], {}

    async def graded(name, sampler, limit, start, load):
        recorder = Recorder(GRADERS)
        some = tasks[limit][start : start + CHUNK]
        attempts = [Traced(task, recorder, i) for i, task in enumerate(some, start)]
        _, health = await train.guarded(attempts, runtimes[limit], sampler, recorder, load, 1.5)
        await recorder.usage()
        for kind, count in recorder.tokens.items():
            used[kind] = used.get(kind, 0) + count
        return [
            dict(
                model=name,
                limit=limit,
                problem=a["task"],
                reward=a["reward"],
                tokens=sum(a["turn_tokens"]),
                turns=len(a["turn_tokens"]),
                stop=a["stop"],
                cut_off=cut_off(a),
                slowdown=health["canary_slowdown"],
            )
            for a in recorder.attempts
        ]

    async with await connect("recheck", roomy()) as service:
        models = await samplers(service, model, checkpoint, max(given.limits) + ROOM)
        load = await canary_load(sandbox)
        try:
            for start in range(0, len(problems), CHUNK):
                for limit in given.limits:
                    # Both models at once, so a slow spell at the service hits them alike.
                    made = await asyncio.gather(
                        *(graded(name, s, limit, start, load) for name, s in models.items())
                    )
                    rows += [row for some in made for row in some]
                    saved = dict(
                        at=now(),
                        checkpoint=checkpoint,
                        made_with=fingerprints,
                        rows=rows,
                        usd=cost(used),
                    )
                    given.out.write_text(json.dumps(saved, indent=1))
                dollars = cost(used)
                if dollars is None or used.get("unread"):
                    print("stopping: Looper did not say what every request cost; see Billing")
                    break
                done = min(start + CHUNK, len(problems))
                print(f"{done} of {len(problems)} problems, ${dollars:.2f}", flush=True)
                if dollars > given.stop_usd:
                    print("stopping: budget")
                    break
        finally:
            for sampler in models.values():
                await stop_sampler(sampler)
    for limit in given.limits:
        print(json.dumps(compare(rows, limit)))


if __name__ == "__main__":
    asyncio.run(main())
