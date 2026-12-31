"""Do steps get faster when the next batch samples while the last one trains?

The recipe's loop samples, then trains, and each half waits for the other. The cookbook's train_rl_async keeps sampling
while a step trains, at the price of attempts from weights one step old. Here the same loop runs both ways: a policy lag of
0 is the recipe's order, 1 lets one more batch run ahead. Arms go 0, 1, 1, 0, each a fresh LoRA on the same problems in the same order.

    uv run python -m lab.overlap forecast      free: replays the long run's traces through the loop's rules
    uv run python -m lab.overlap run           about $5; needs Docker, the key and problems/
    uv run python -m lab.overlap finish        the arms a budget stop left out, added to the same file
"""
import asyncio, dataclasses, heapq, json, os, statistics as st, sys, time
from collections import defaultdict
from pathlib import Path

from step_trace.summarize import cost
from step_trace.waits import step as waits

ORDER, STEPS, WARM, STOP_USD, OUT = (0, 1, 1, 0), 7, 2, 4.5, Path("results/overlap.json")    # step times count from the end of step WARM


def replay(steps, lag, count=8):
    """The loop's rules on recorded times. steps: [(seconds each group took, seconds the step trained)]. Returns when each step ended.

    A group starts when there is room, trains with the first `count` finished ones, oldest weights first, and is dropped if
    more than `lag` steps old. Durations are taken as recorded, so what two batches at once cost each other is not in here."""
    durations = iter([d for groups, _ in steps for d in groups] * 3)
    now, started, flying, ready, ends, stale = 0.0, 0, [], [], [], 0
    def admit(room):
        nonlocal started
        while len(flying) + len(ready) < room: heapq.heappush(flying, (now + next(durations), started, version)); started += 1
    version = 0; room = lambda k: count * (min(k + lag + 1, len(steps)) - k); admit(room(0))
    for k, (_, train) in enumerate(steps):
        while True:
            fresh = [g for g in ready if k - g[0] <= lag]; stale += len(ready) - len(fresh); ready = fresh; admit(room(k))
            if len(ready) >= count: break
            end, order, made = heapq.heappop(flying); now = max(now, end); ready.append((made, order))
        ready = sorted(ready)[count:]; now += train; version = k + 1; ends.append(now)
        if k + 1 < len(steps): admit(room(k + 1))
    return ends, stale


def recorded(folder="results/long_run"):
    """Each step's group times and training time. A group is done when its last attempt is."""
    out = []
    for path in sorted(Path(folder).glob("step[0-9]*.json")):
        trace = json.loads(path.read_text()); task = {a["attempt"]: a["task"] for a in trace["attempts"]}; ends = defaultdict(float)
        for s in trace["spans"]:
            if s["stage"] != "cleanup": ends[task[s["attempt"]]] = max(ends[task[s["attempt"]]], s["end"])
        out.append((list(ends.values()), trace["about"]["train_and_publish_s"]))
    return out


def pace(ends, warm=WARM): return (ends[-1] - ends[warm - 1]) / (len(ends) - warm)


def compare(arms):
    """Seconds a step, per arm and per setting. Only a clean split counts: every overlapped arm faster than every other one."""
    paces = {lag: [round(pace(a["step_ends"]), 1) for a in arms if a["lag"] == lag] for lag in (0, 1)}
    return dict(seconds_a_step=paces, speedup=round(st.mean(paces[0]) / st.mean(paces[1]), 2), clean_split=max(paces[1]) < min(paces[0]))


async def arm(service, lag, tasks, formatter, load, args, train):
    """One fresh LoRA trained for STEPS steps. Times come from the loop's own reports."""
    from looper_cookbook import train_rl_async
    from looper_cookbook.datasets.tasks import TaskDataset
    from looper_sdk import AdamW, Lora, TrainingConfig
    from step_trace.record import Recorder, Traced, lagging
    attempts, recorder, ends, reports = args.batch_size * args.group_size, Recorder(args.graders), [], []
    config = TrainingConfig(model=args.model, kind=Lora(rank=32), max_seq_len=args.max_episode_tokens, tokens_per_step=attempts * args.max_episode_tokens,
                            optimizer=AdamW(learning_rate=train.LEARNING_RATES["lora"], betas=(0.9, 0.95), max_grad_norm=1.0))
    trainer = await service.create_training_client(config, timeout_s=1200)
    sampler = await trainer.create_sampling_client(max_seq_len=args.max_episode_tokens, max_concurrent_sequences=2 * attempts, timeout_s=1200)
    base = train.loop_config(args); shared = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)} | dict(save_every=None)
    dataset = TaskDataset([Traced(t, recorder, i) for i, t in enumerate(tasks)], batch_size=args.batch_size, seed=args.seed)
    began = time.monotonic()
    def on_step(r):
        ends.append(time.monotonic() - began); reports.append(dict(r.metrics)); print(f"lag {lag} step {r.step}: {ends[-1]:.0f} s", {k: round(v, 2) for k, v in r.metrics.items() if "time" in k or "lag" in k or "stale" in k}, flush=True)
    try:
        async with load() as slowdowns, lagging(recorder):
            await train_rl_async.train(trainer, sampler, dataset, train_rl_async.Config(**shared, max_policy_lag=lag), formatter=formatter, steps=STEPS, on_step=on_step)
    finally:
        with_usage = asyncio.wait_for(recorder.usage(), 60); await asyncio.gather(with_usage, return_exceptions=True); await sampler.stop()
    turns = [n for a in recorder.attempts for n in a["turn_tokens"]]
    return dict(lag=lag, step_ends=ends, reports=reports, canary_slowdown=max(slowdowns), loop_lag_max_s=max(recorder.lags), tokens=recorder.tokens, attempts=recorder.attempts,
                generated=sum(turns), grader_wait_s=sum(s["end"] - s["start"] for s in recorder.spans if s["stage"] == "grade_wait"))


def dollars(made):
    """Sampling from the counts Looper gave, and training at $0.75 a million on every token read or written, which overstates it a little."""
    t = made["tokens"]; return (cost(t) or 0) + 0.75e-6 * (t.get("prompt", 0) + t.get("generated", 0))


async def main():
    if sys.argv[1:] == ["forecast"]:
        steps = recorded()
        for name, some in (("steps 2 to 8", steps[1:8]), ("steps 2 to 20", steps[1:])):
            found = {lag: replay(some, lag) for lag in (0, 1)}
            print(name, {lag: round(pace(e), 1) for lag, (e, _) in found.items()}, "speedup", round(pace(found[0][0]) / pace(found[1][0]), 2), "stale", found[1][1])
        return
    if sys.argv[1:] not in (["run"], ["finish"]): raise SystemExit(__doc__)
    kept = json.loads(OUT.read_text()) if sys.argv[1] == "finish" else None
    if kept is None and OUT.exists(): raise SystemExit(f"{OUT} exists; move it first.")
    import train
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_cookbook.sandboxes.docker import DockerSandbox
    from looper_sdk import ServiceClient
    from step_trace.canary import metered, timed
    from step_trace.connections import roomy
    from transformers import AutoTokenizer
    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    args = train.arguments(["--sandbox-start", "on-demand"])
    formatter = message_formatter(args.model, AutoTokenizer.from_pretrained(args.model), enable_thinking=False); sandbox = DockerSandbox.Config(image=args.image, memory_mb=1024, cpus=1.0)
    found = train.fitting(train.saved(Path("problems/train-mixed.json"), None), formatter, room=args.max_episode_tokens - args.max_turn_tokens)
    tasks = [train.on_demand(train.hoisting(train.deepcoder.task(p, sandbox=sandbox, max_episode_tokens=args.max_episode_tokens))) for p in found]
    arms, spent = (kept["arms"], kept["usd_estimate"]) if kept else ([], 0.0)
    async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="overlap").build(runtime=roomy()) as service:
        load = metered(sandbox, sorted([await timed(sandbox) for _ in range(3)])[1])
        for lag in ORDER[len(arms):]:
            if not kept and spent + (spent / len(arms) if arms else 0) > STOP_USD: print("stopping: the next arm could pass the budget"); break
            arms.append(await arm(service, lag, tasks, formatter, load, args, train) | dict(ended=time.strftime("%H:%M"))); spent += dollars(arms[-1])
            OUT.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), usd_estimate=round(spent, 2), arms=arms), indent=1)); print(f"arm done, about ${spent:.2f}", flush=True)
    if len(arms) == len(ORDER): print(json.dumps(compare(arms)))


if __name__ == "__main__": asyncio.run(main())
