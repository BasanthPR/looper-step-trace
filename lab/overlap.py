"""Do steps get faster when the next batch samples while the last one trains?

With a policy lag of 0, the cookbook's train_rl_async samples and trains in turns, as the recipe's
own loop does. A lag of 1 lets one more batch run ahead, at the price of training on attempts from
weights one step old. Arms run in the order 0, 1, 1, 0, each a fresh LoRA on the same problems.

    uv run python -m lab.overlap forecast    free: replays the long run's traces by the loop's rules
    uv run python -m lab.overlap run         about $5; needs Docker, the key and problems/
    uv run python -m lab.overlap finish 6    the arms a budget stop left out, up to $6 in total
"""

import asyncio
import dataclasses
import heapq
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

from lab.common import QUEUE_S, STUCK_S, again, canary_load, chat_formatter, connect
from lab.common import docker_sandbox, now, require_key, stop_sampler
from step_trace.summarize import cost

ORDER = (0, 1, 1, 0)
STEPS = 7
WARM = 2  # step times count from the end of this step
STOP_USD = 4.5
TRAIN_USD_PER_TOKEN = 0.75e-6
OUT = Path("results/overlap.json")
TRAIN_FILE = Path("problems/train-mixed.json")


def replay(steps, lag):
    """When each step would end under the loop's rules, given recorded times.

    `steps` lists (seconds each group took, seconds the step trained). A group starts when there is
    room for it. A step trains the first groups to finish, oldest weights first, and drops any
    more than `lag` steps old. Recorded durations are used as they are, so whatever two batches
    cost each other by running at once is missing. Returns the end times and how many groups were
    dropped.
    """
    durations = iter([seconds for groups, _ in steps for seconds in groups] * 3)
    counts = [len(groups) for groups, _ in steps]
    clock = 0.0
    version = 0  # the weights a group samples from
    started = dropped = 0
    sampling = []  # a heap of (end time, order started, version)
    ready = []  # (version, order started)
    ends = []

    def start_groups(step):
        nonlocal started
        room = sum(counts[step : step + lag + 1])
        while len(sampling) + len(ready) < room:
            heapq.heappush(sampling, (clock + next(durations), started, version))
            started += 1

    start_groups(0)
    for step, (_, train_s) in enumerate(steps):
        while True:
            fresh = [group for group in ready if step - group[0] <= lag]
            dropped += len(ready) - len(fresh)
            ready = fresh
            start_groups(step)
            if len(ready) >= counts[step]:
                break
            end, order, made_by = heapq.heappop(sampling)
            clock = max(clock, end)
            ready.append((made_by, order))
        ready = sorted(ready)[counts[step] :]
        clock += train_s
        version = step + 1
        ends.append(clock)
        if step + 1 < len(steps):
            start_groups(step + 1)
    return ends, dropped


def recorded(folder="results/long_run"):
    """Each step's group times and training time. A group is done when its last attempt is."""
    steps = []
    for path in sorted(Path(folder).glob("step[0-9]*.json")):
        trace = json.loads(path.read_text())
        task = {a["attempt"]: a["task"] for a in trace["attempts"]}
        ends = defaultdict(float)
        for span in trace["spans"]:
            if span["stage"] != "cleanup":
                group = task[span["attempt"]]
                ends[group] = max(ends[group], span["end"])
        steps.append((list(ends.values()), trace["about"]["train_and_publish_s"]))
    return steps


def pace(ends, warm=WARM):
    """Seconds a step, after the first `warm` steps."""
    return (ends[-1] - ends[warm - 1]) / (len(ends) - warm)


def forecast():
    steps = recorded()
    for last in (8, 20):
        some = steps[1:last]  # step 1 paid a start-up cost, so the replay begins at step 2
        in_turns, _ = replay(some, lag=0)
        overlapped, dropped = replay(some, lag=1)
        paces = {0: round(pace(in_turns), 1), 1: round(pace(overlapped), 1)}
        speedup = round(pace(in_turns) / pace(overlapped), 2)
        print(f"steps {2 + WARM} to {last}", paces, "speedup", speedup, "stale", dropped)


def compare(arms):
    """Seconds a step by policy lag.

    The split is clean only if every overlapped arm beat every arm that took turns.
    """
    paces = {lag: [pace(a["step_ends"]) for a in arms if a["lag"] == lag] for lag in (0, 1)}
    return dict(
        seconds_a_step={lag: [round(p, 1) for p in values] for lag, values in paces.items()},
        speedup=round(st.mean(paces[0]) / st.mean(paces[1]), 2),
        clean_split=max(paces[1]) < min(paces[0]),
    )


def dollars(arm):
    """An arm's estimated cost.

    Training is charged on every token read or written, which overstates it a little.
    """
    used = arm["tokens"]
    sampling = cost(used)
    if sampling is None or used.get("unread"):
        raise SystemExit(
            "Looper did not say what every request cost, so the budget can't be checked. "
            "Look at the Billing page before going on."
        )
    return sampling + TRAIN_USD_PER_TOKEN * (used["prompt"] + used["generated"])


def affordable(arms, spent, limit):
    """Whether one more arm fits the limit, if it costs the mean of those before it.

    This is an estimate made before the arm runs. It does not stop an arm that costs more.
    """
    expected = spent / len(arms) if arms else 0
    return spent + expected <= limit


def refuse_unpriced(out=OUT):
    """Stops if an arm was paid for but never priced, because running on could pay for it twice."""
    part = out.with_suffix(".part")
    if part.exists():
        raise SystemExit(
            f"{part} holds a finished arm whose cost could not be read. "
            f"Check the Billing page, then add it to {out} or move it away."
        )


def keep(made, arms, spent, out=OUT):
    """Adds a finished arm to the results and returns the new total.

    The arm goes to a .part file first, so it is not lost if its cost can't be read.
    """
    part = out.with_suffix(".part")
    part.write_text(json.dumps(made))
    spent += dollars(made)
    arms.append(made)
    out.write_text(json.dumps(dict(at=now(), usd_estimate=round(spent, 2), arms=arms), indent=1))
    part.unlink()
    return spent


async def run_arm(
    service, lag, tasks, formatter, load, args, steps=STEPS, save=False, opened=lambda trainer: None
):
    """Trains one fresh LoRA for `steps` steps. Step times come from the loop's own reports.

    `save` keeps the final weights as a checkpoint, named in the result. `opened` is given the
    training client, so a benchmark can use it afterwards.
    """
    from looper_cookbook import train_rl_async
    from looper_cookbook.datasets.tasks import TaskDataset
    from looper_sdk import AdamW, LooperError, Lora, TrainingConfig

    import train
    from step_trace.record import Recorder, Traced, lagging

    attempts = args.batch_size * args.group_size
    recorder = Recorder(args.graders)
    ends, reports, kept = [], [], {}
    optimizer = AdamW(
        learning_rate=train.LEARNING_RATES["lora"], betas=(0.9, 0.95), max_grad_norm=1.0
    )
    config = TrainingConfig(
        model=args.model,
        kind=Lora(rank=32),
        max_seq_len=args.max_episode_tokens,
        tokens_per_step=attempts * args.max_episode_tokens,
        optimizer=optimizer,
    )
    trainer = await service.create_training_client(config, timeout_s=QUEUE_S)
    opened(trainer)
    sampler = await trainer.create_sampling_client(
        max_seq_len=args.max_episode_tokens,
        max_concurrent_sequences=2 * attempts,
        timeout_s=QUEUE_S,
    )
    recipe = train.loop_config(args)
    settings = {field.name: getattr(recipe, field.name) for field in dataclasses.fields(recipe)}
    settings["save_every"] = None
    loop = train_rl_async.Config(**settings, max_policy_lag=lag)
    traced = [Traced(task, recorder, i) for i, task in enumerate(tasks)]
    dataset = TaskDataset(traced, batch_size=args.batch_size, seed=args.seed)
    began = time.monotonic()

    def on_step(result):
        ends.append(time.monotonic() - began)
        reports.append(dict(result.metrics))
        times = {k: round(v, 2) for k, v in result.metrics.items() if "time" in k or "lag" in k}
        print(f"lag {lag} step {result.step}: {ends[-1]:.0f} s", times, flush=True)

    try:
        async with load() as slowdowns, lagging(recorder):
            async with asyncio.timeout(STUCK_S):
                await train_rl_async.train(
                    trainer,
                    sampler,
                    dataset,
                    loop,
                    formatter=formatter,
                    steps=steps,
                    on_step=on_step,
                )

        async def saved():
            saving = await trainer.save_state(f"{trainer.run_id}-step-{steps}")
            state = await saving.result(timeout_s=600)
            await service.wait_checkpoint(state.id, timeout_s=1800)
            return dict(checkpoint=state.id)

        if save:
            kept = await again(saved, (LooperError, TimeoutError))
    finally:
        usage = asyncio.wait_for(recorder.usage(), 300)
        await asyncio.gather(usage, return_exceptions=True)
        await stop_sampler(sampler)

    waits = [s["end"] - s["start"] for s in recorder.spans if s["stage"] == "grade_wait"]
    return dict(
        lag=lag,
        **kept,
        step_ends=ends,
        reports=reports,
        canary_slowdown=max(slowdowns),
        loop_lag_max_s=max(recorder.lags),
        tokens=recorder.tokens,
        attempts=recorder.attempts,
        generated=sum(n for a in recorder.attempts for n in a["turn_tokens"]),
        grader_wait_s=sum(waits),
        ended=time.strftime("%H:%M"),
    )


async def run_arms(arms, spent, limit):
    """Runs the arms still missing from `arms`, for as long as the next one looks affordable."""
    import train
    from step_trace.connections import roomy

    args = train.arguments(["--sandbox-start", "on-demand"])
    formatter = chat_formatter(args.model)
    sandbox = docker_sandbox(args.image)
    room = args.max_episode_tokens - args.max_turn_tokens
    problems = train.fitting(train.saved(TRAIN_FILE, None), formatter, room=room)
    tasks = []
    for problem in problems:
        task = train.deepcoder.task(
            problem, sandbox=sandbox, max_episode_tokens=args.max_episode_tokens
        )
        tasks.append(train.on_demand(train.hoisting(task)))

    async with await connect("overlap", roomy()) as service:
        load = await canary_load(sandbox)
        for lag in ORDER[len(arms) :]:
            if not affordable(arms, spent, limit):
                print(f"stopping: the next arm could pass ${limit:.2f}")
                break
            made = await run_arm(service, lag, tasks, formatter, load, args)
            spent = keep(made, arms, spent)
            print(f"arm done, about ${spent:.2f}", flush=True)
    if len(arms) == len(ORDER):
        print(json.dumps(compare(arms)))


def main(words):
    if words == ["forecast"]:
        forecast()
        return
    if words == ["run"]:
        if OUT.exists():
            raise SystemExit(f"{OUT} exists. Move it away before paying for another run.")
        arms, spent, limit = [], 0.0, STOP_USD
    elif len(words) == 2 and words[0] == "finish":
        earlier = json.loads(OUT.read_text())
        arms, spent, limit = earlier["arms"], earlier["usd_estimate"], float(words[1])
    else:
        raise SystemExit(__doc__)
    refuse_unpriced()
    require_key()
    asyncio.run(run_arms(arms, spent, limit))


if __name__ == "__main__":
    main(sys.argv[1:])
