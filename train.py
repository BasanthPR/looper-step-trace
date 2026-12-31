"""Train a model to write programs that pass tests, and record what every step waited for.

GRPO with LoRA on DeepCoder's training problems, measured on LiveCodeBench's held-out ones before
and after. The loop, the loss and the grading are Goaly's Code RL recipe. This script adds a trace
of every attempt, a check that a busy machine is not failing right answers, tool sandboxes that
start when the model first uses them, and a token budget.
"""

import argparse
import asyncio
import csv
import dataclasses
import hashlib
import json
import math
import os
import random
import time
from importlib.metadata import version
from pathlib import Path

from looper_cookbook import train_rl
from looper_cookbook.algorithms.length_penalty import LengthPenalty
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.environments.coding import TOOLS, CodeTest
from looper_cookbook.episode_sessions.base import EpisodeSession, rollout
from looper_cookbook.recipes.code_rl import tasks as deepcoder
from looper_cookbook.recipes.code_rl.train import LEARNING_RATES, fitting
from looper_sdk import Dapo, Grpo, SamplingParams

from step_trace import data, view
from step_trace.canary import metered, regrade, timed, unmetered
from step_trace.connections import roomy
from step_trace.future import Hoisting, needs_hoisting
from step_trace.lazy import LazyEnvironment
from step_trace.prompt import stating_limit
from step_trace.record import Recorder, Traced, lagging
from step_trace.summarize import summary
from step_trace.vm import watch
from step_trace.waits import GRADING

# What each step prints. steps.csv has every column.
SHOWN = (
    "rollout_s",
    "train_s",
    "last_stage",
    "last_first_request_s",
    "correct",
    "used_tool",
    "mixed_groups",
    "truncated",
    "canary_slowdown",
    "regraded",
    "tokens",
    "cached_prompt_share",
    "future_imports",
    "request_p95_s",
    "peak_in_flight",
    "cut_off_scored_wrong",
    "sampling_usd",
)

# Settings a resumed run must share with the run it continues.
SAME = (
    "model",
    "batch_size",
    "group_size",
    "seed",
    "problems",
    "eval_problems",
    "max_turn_tokens",
    "max_episode_tokens",
    "loss",
    "length_penalty",
    "state_limit",
    "train_file",
)


def on_demand(task):
    """The same task, with its tool's sandbox started at the first tool call."""
    if task.environment is None:
        return task
    return dataclasses.replace(task, environment=LazyEnvironment.Config(task.environment, TOOLS))


def hoisting(task):
    """The same task, graded with any `from __future__` lines moved above the recipe's imports."""
    return dataclasses.replace(task, verifier=Hoisting.Config(inner=task.verifier))


def starts_on_demand(step, mode):
    """Whether a step starts sandboxes on demand.

    "alternate" goes no, yes, yes, no, so a drift over the run favours neither side.
    """
    return mode == "on-demand" or (mode == "alternate" and step % 4 in (1, 2))


def spent(episodes):
    """Tokens the sampler read and wrote. Each turn sends the whole conversation so far again."""
    total = 0
    for episode in episodes:
        conversation = 0
        for turn in episode.turns:
            conversation += len(turn.context) + len(turn.sequence.token_ids)
            total += conversation
    return total


def longest_stage(stages):
    """What an attempt spent most of its time on, counting all grading as one stage."""
    merged = {stage: s for stage, s in stages.items() if stage not in GRADING}
    merged["grading"] = sum(stages.get(stage, 0.0) for stage in GRADING)
    return max(merged, key=merged.get)


def diagnostics(result):
    """What the trainer reported about a step, for the fields this SDK version has."""
    found = {}
    for key in ("metrics", "grad_norm", "clipped", "lr", "loss_sum"):
        value = getattr(result, key, None)
        if value is not None:
            found[key] = dict(value) if key == "metrics" else value
    return found


def sign_test(wins, losses):
    """The two-sided chance of a split at least this uneven if training changed nothing."""
    n, k = wins + losses, max(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n)


def interval(after, before, draws=10_000, seed=0):
    """A 95% paired bootstrap interval for the change in problems solved, in percentage points.

    It covers the choice of problems. It does not cover another training seed.
    """
    gains = [a - b for a, b in zip(after, before, strict=True)]
    rng = random.Random(seed)
    means = sorted(100 * sum(rng.choices(gains, k=len(gains))) / len(gains) for _ in range(draws))
    return [round(means[int(0.025 * draws)], 1), round(means[int(0.975 * draws) - 1], 1)]


def resumption(run_dir, args):
    """The report of an earlier run that saved a checkpoint, checked against these settings."""
    old = json.loads((Path(run_dir) / "report.json").read_text())
    if "checkpoint" not in old:
        raise SystemExit(f"{run_dir} saved no checkpoint to resume from.")
    changed = []
    for key in SAME:
        wanted = str(getattr(args, key))
        if old["settings"].get(key, wanted) != wanted:
            changed.append(key)
    if changed:
        raise SystemExit(f"Cannot resume with different {', '.join(changed)}.")
    return old


def made_with(train, held_out):
    """Fingerprints of the problems and the package versions, which the settings don't show."""

    def digest(problems):
        text = json.dumps([dataclasses.asdict(p) for p in problems], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    packages = ("goaly-looper", "goaly-looper-cookbook", "transformers")
    return dict(
        train_sha256=digest(train),
        held_out_sha256=digest(held_out),
        **{name: version(name) for name in packages},
    )


def check_same_problems(earlier, now, keys=("train_sha256", "held_out_sha256")):
    """Stops if the problem files are not the ones an earlier report was made with."""
    recorded = earlier.get("made_with")
    if recorded is None:
        print("the earlier report has no problem fingerprints, so they can't be compared")
        return
    changed = [key for key in keys if recorded[key] != now[key]]
    if changed:
        raise SystemExit(f"The problem files changed since that report: {', '.join(changed)}.")


async def guarded(attempts, runtime, sampler, recorder, load, limit):
    """A rollout with the canary beside it.

    If the machine slowed past `limit`, every answer that scored 0 is graded again once the
    rollout is over. The trace then keeps both rewards.
    """
    async with load() as slowdowns, lagging(recorder):
        episodes = list(await rollout(attempts, runtime, sampler))
    slowdown = max(slowdowns)
    began = time.monotonic()
    repaired = 0
    if slowdown > limit:
        repaired = await regrade(episodes, recorder.graded, recorder.attempt_of)
    if repaired:
        rewards = {recorder.attempt_of.get(id(e)): e.reward for e in episodes}
        for attempt in recorder.attempts:
            reward = rewards.get(attempt["attempt"], attempt["reward"])
            if reward != attempt["reward"]:
                attempt["first_reward"] = attempt["reward"]
                attempt["reward"] = reward
    return episodes, dict(
        canary_slowdown=slowdown,
        regraded=repaired,
        regrade_s=time.monotonic() - began,
        loop_lag_max_s=max(recorder.lags, default=0.0),
    )


async def measure(tasks, runtime, sampler, at_once, graders, load, limit):
    """One greedy attempt at each held-out problem, `at_once` at a time."""
    episodes, checks = [], []
    for start in range(0, len(tasks), at_once):
        recorder = Recorder(graders)
        some = tasks[start : start + at_once]
        attempts = [Traced(on_demand(t), recorder, i) for i, t in enumerate(some, start)]
        made, health = await guarded(attempts, runtime, sampler, recorder, load, limit)
        episodes += made
        checks.append(health)
    return episodes, dict(
        canary_slowdown=max(h["canary_slowdown"] for h in checks),
        regraded=sum(h["regraded"] for h in checks),
    )


def loop_config(args):
    """The recipe's GRPO, or with one published change to the loss or the length penalty."""
    losses = {"grpo": Grpo(), "dapo": Dapo(), "dr-grpo": Grpo(scale_by_std=False)}
    penalty = None
    if args.length_penalty:
        penalty = LengthPenalty(
            max_tokens=args.max_turn_tokens,
            buffer_tokens=args.max_turn_tokens // 4,
            factor=args.length_penalty,
        )
    return train_rl.Config(
        params=SamplingParams(max_tokens=args.max_turn_tokens, temperature=1.0),
        group_size=args.group_size,
        save_every=args.save_every,
        loss=losses[args.loss],
        length_penalty=penalty,
    )


class Report:
    """The run's report, written after every change so that a crash keeps what was measured."""

    def __init__(self, path, args):
        self.path = path
        self.values = dict(settings={k: str(v) for k, v in vars(args).items()})

    def update(self, **values):
        self.values.update(values)
        self.path.write_text(json.dumps(self.values, indent=1))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def show(row):
    values = (row[key] for key in SHOWN)
    shown = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in values]
    pairs = ", ".join(f"{key} {value}" for key, value in zip(SHOWN, shown))
    print(f"step {row['step']}: {pairs}", flush=True)


def outcome(before, after):
    """How the held-out rewards changed, problem by problem."""
    wins = sum(b > a for a, b in zip(before, after, strict=True))
    losses = sum(b < a for a, b in zip(before, after, strict=True))
    return dict(
        change_points=round(100 * (sum(after) - sum(before)) / len(before), 1),
        change_interval_95=interval(after, before),
        solved_after=sum(after),
        rewards_after=after,
        newly_solved=wins,
        newly_failed=losses,
        p_value=sign_test(wins, losses),
    )


async def run(
    args,
    trainer,
    sampler,
    formatter,
    train_tasks,
    eval_tasks,
    out,
    watching=watch,
    load=unmetered,
    resumed=None,
    facts=None,
):
    """Measures, trains for `args.steps` steps, and measures again. Returns the run's report."""
    out.mkdir(parents=True, exist_ok=True)
    report = Report(out / "report.json", args)
    loop = loop_config(args)
    runtime = EpisodeSession.Runtime(formatter=formatter, params=loop.params)
    greedy = train_rl.eval_runtime(loop, formatter)
    names = {id(task): i for i, task in enumerate(train_tasks)}
    dataset = TaskDataset(train_tasks, batch_size=args.batch_size, seed=args.seed)
    at_once = args.batch_size * args.group_size
    await (await trainer.publish_weights()).result()

    async def benchmark():
        limits = (args.graders, load, args.canary_slowdown)
        episodes, health = await measure(eval_tasks, greedy, sampler, at_once, *limits)
        return [e.reward for e in episodes], health, spent(episodes)

    async def rollout_step(step, lazy):
        """Samples and grades one step's attempts. Returns the episodes, their trace and checks."""
        recorder = Recorder(args.graders)
        attempts = [
            Traced(on_demand(task) if lazy else task, recorder, names[id(task)])
            for task in dataset.batch(step)
            for _ in range(args.group_size)
        ]
        async with watching(recorder):
            episodes, health = await guarded(
                attempts, runtime, sampler, recorder, load, args.canary_slowdown
            )
        return episodes, recorder, health

    if resumed:
        # The run that saved the checkpoint measured the model before training. This one can't.
        done, used = resumed["checkpoint_step"], resumed["checkpoint_tokens_used"]
        before, health = resumed["rewards_before"], resumed["grading_before"]
        benchmark_tokens = resumed["before_tokens"]
        report.update(
            resumed_from=resumed["checkpoint"],
            checkpoint=resumed["checkpoint"],
            checkpoint_step=done,
            checkpoint_tokens_used=used,
        )
    else:
        before, health, benchmark_tokens = await benchmark()
        done, used = 0, benchmark_tokens
    report.update(
        **(facts or {}),
        stopped="unfinished",
        held_out=len(before),
        solved_before=sum(before),
        rewards_before=before,
        grading_before=health,
        before_tokens=benchmark_tokens,
        tokens_used=used,
    )
    print(
        f"held-out before: {sum(before):.0f} of {len(before)} solved, {benchmark_tokens:,} tokens",
        flush=True,
    )

    rows = []
    stopped = "finished"
    offset = done - (await trainer.status()).step  # a resumed run may count from 0 again
    for step in range(done, args.steps):
        # Leaves a quarter to spare, because answers can grow as the model trains.
        largest = max((row["tokens_used"] for row in rows), default=0)
        if used + 1.25 * (largest + benchmark_tokens) > args.token_budget:
            stopped = f"token budget, before step {step + 1}"
            break

        lazy = starts_on_demand(step, args.sandbox_start)
        episodes, recorder, health = await rollout_step(step, lazy)
        groups = [
            episodes[i : i + args.group_size] for i in range(0, len(episodes), args.group_size)
        ]
        began = time.monotonic()
        result, state = await train_rl.train_step(trainer, groups, loop, step=step - offset)
        train_s = time.monotonic() - began

        await recorder.usage()
        recorder.save(
            out / f"step{step + 1:03}.json",
            step=step + 1,
            on_demand=lazy,
            train_and_publish_s=train_s,
            saved_state=state is not None,
            trainer=diagnostics(result),
            **health,
        )
        step_tokens = spent(episodes)
        used += step_tokens
        if state is not None:
            report.update(
                checkpoint=state.id, checkpoint_step=step + 1, checkpoint_tokens_used=used
            )

        found = summary(recorder.trace(), limits=(1024,))
        replies = [messages for _, messages, _ in recorder.graded.values()]
        rows.append(
            dict(
                step=step + 1,
                future_imports=sum(needs_hoisting(m) is not None for m in replies),
                on_demand=lazy,
                train_s=train_s,
                **health,
                last_stage=longest_stage(found["last_attempt_stages"]),
                tokens_used=step_tokens,
                **{key: v for key, v in found.items() if not isinstance(v, dict)},
                instant=json.dumps(found["saved_if_instant_s"]),
            )
        )
        write_csv(out / "steps.csv", rows)
        show(rows[-1])

    steps = done + len(rows)
    if rows and report.values.get("checkpoint_step") != steps:
        # The benchmark below measures these weights, so the report must name their checkpoint.
        saving = await trainer.save_state(f"{trainer.run_id}-step-{steps - offset}")
        state = await saving.result(timeout_s=300)
        report.update(checkpoint=state.id, checkpoint_step=steps, checkpoint_tokens_used=used)

    after = before
    if steps:
        after, health, benchmark_tokens = await benchmark()
        used += benchmark_tokens
    report.update(
        **outcome(before, after),
        stopped=stopped,
        steps=steps,
        tokens_used=used,
        grading_after=health,
    )
    view.write(out)
    shown = {
        key: value
        for key, value in report.values.items()
        if key != "settings" and not key.startswith("rewards")
    }
    print(json.dumps(shown), flush=True)
    return report.values


def arguments(given=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    add = cli.add_argument
    add("--project", default=os.environ.get("LOOPER_PROJECT", "my-first-project"))
    add("--model", default="Qwen/Qwen3.5-9B")
    add("--steps", type=int, default=20)
    add("--batch-size", type=int, default=8, help="problems a step")
    add("--group-size", type=int, default=8, help="attempts a problem")
    add(
        "--problems",
        type=int,
        default=100,
        help="training problems read from each of the three subsets",
    )
    add(
        "--eval-problems",
        type=int,
        default=279,
        help="LiveCodeBench problems held out; 279 is all of them",
    )
    add("--max-turn-tokens", type=int, default=2048)
    add("--max-episode-tokens", type=int, default=8192)
    add(
        "--sandbox-start",
        choices=("alternate", "on-demand", "before"),
        default="alternate",
        help="when the tool's sandbox starts; before is Goaly's recipe, alternate compares both",
    )
    add(
        "--token-budget",
        type=int,
        default=12_000_000,
        help="stop before a step expected to pass this many tokens, read and written",
    )
    add("--save-every", type=int, default=5, help="steps between saved checkpoints")
    add("--loss", choices=("grpo", "dapo", "dr-grpo"), default="grpo")
    add(
        "--length-penalty",
        type=float,
        default=0.0,
        help="largest penalty for a turn near the length limit (DAPO); 0 is off",
    )
    add(
        "--state-limit",
        action="store_true",
        help="tell the model about the turn limit, in training and in both measurements",
    )
    add(
        "--train-file",
        help="train on this file's problems (lab.screen select writes one)",
    )
    add("--resume", help="a runs/ directory whose last checkpoint to continue from")
    add(
        "--graders",
        type=int,
        default=8,
        help="sandboxes running tests at once; match the Docker machine's CPUs, 0 is no limit",
    )
    add(
        "--canary-slowdown",
        type=float,
        default=1.5,
        help="grade zeros again after a rollout in which the canary slowed past this",
    )
    add("--image", default="python:3.12-slim")
    add("--seed", type=int, default=0)
    args = cli.parse_args(given)
    if args.group_size < 2:
        cli.error("use --group-size 2 or higher: attempts learn by comparison")
    if args.max_turn_tokens >= args.max_episode_tokens:
        cli.error("a turn must be shorter than an attempt")
    return args


def saved(path, read):
    """The problems read() gives, kept on disk because LiveCodeBench alone is a 2.4 GB download."""
    if not path.exists():
        found = [dataclasses.asdict(problem) for problem in read()]
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # a stopped download leaves no half-written file
        part.write_text(json.dumps(found))
        part.replace(path)
    problems = []
    for fields in json.loads(path.read_text()):
        tests = tuple(CodeTest(**test) for test in fields.pop("tests"))
        problems.append(deepcoder.Problem(**fields, tests=tests))
    return problems


def load_problems(args):
    """The training and held-out problems, without training problems that repeat a held-out one."""
    if args.train_file and not Path(args.train_file).exists():
        raise SystemExit(f"{args.train_file} is missing: run lab.screen select first.")
    train = saved(
        Path(args.train_file or f"problems/train-{args.problems}.json"),
        lambda: data.problems("train", limit=args.problems),
    )
    held_out = saved(
        Path("problems/livecodebench.json"),
        lambda: data.problems("test", subsets=["lcbv5"]),
    )
    leaked = set(data.leaks(train, held_out))
    print(f"{len(leaked)} training problems repeat a held-out one and are left out", flush=True)
    facts = dict(
        leaked_training_problems=len(leaked),
        training_problems_checked=len(train),
        made_with=made_with(train, held_out),
    )
    kept = [problem for i, problem in enumerate(train) if i not in leaked]
    return kept, held_out[: args.eval_problems], facts


async def main():
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_cookbook.sandboxes.docker import DockerSandbox
    from looper_sdk import AdamW, Lora, ServiceClient, TrainingConfig
    from transformers import AutoTokenizer

    args = arguments()
    resumed = resumption(args.resume, args) if args.resume else None
    if not os.getenv("LOOPER_API_KEY"):
        raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    formatter = message_formatter(args.model, tokenizer, enable_thinking=False)
    sandbox = DockerSandbox.Config(image=args.image, memory_mb=1024, cpus=1.0)

    def tasks(problems):
        if args.state_limit:
            problems = [stating_limit(p, args.max_turn_tokens) for p in problems]
        room = args.max_episode_tokens - args.max_turn_tokens
        return [
            hoisting(deepcoder.task(p, sandbox=sandbox, max_episode_tokens=args.max_episode_tokens))
            for p in fitting(problems, formatter, room=room)
        ]

    train_problems, held_out, facts = load_problems(args)
    if resumed:
        check_same_problems(resumed, facts["made_with"])
    train_tasks, eval_tasks = tasks(train_problems), tasks(held_out)
    attempts = args.batch_size * args.group_size
    print(
        f"{len(train_tasks)} training problems, {len(eval_tasks)} held out, "
        f"{args.steps * attempts} training attempts at most"
    )

    start_from = dict(model=args.model)
    if resumed:
        start_from = dict(init_checkpoint_id=resumed["checkpoint"])
    config = TrainingConfig(
        **start_from,
        kind=Lora(rank=32),
        max_seq_len=args.max_episode_tokens,
        tokens_per_step=attempts * args.max_episode_tokens,
        optimizer=AdamW(learning_rate=LEARNING_RATES["lora"], betas=(0.9, 0.95), max_grad_norm=1.0),
    )
    client = ServiceClient.Config(project=args.project, display_name="code-rl-traced")
    # Leaving this block closes the session, which retires its run and its sampler.
    async with await client.build(runtime=roomy()) as service:
        trainer = await service.create_training_client(config, timeout_s=1200)
        sampler = await trainer.create_sampling_client(
            max_seq_len=args.max_episode_tokens, max_concurrent_sequences=attempts, timeout_s=1200
        )
        idle = sorted([await timed(sandbox) for _ in range(3)])[1]
        report = await run(
            args,
            trainer,
            sampler,
            formatter,
            train_tasks,
            eval_tasks,
            Path("runs") / time.strftime("%m%d-%H%M%S"),
            load=metered(sandbox, idle),
            resumed=resumed,
            facts=facts,
        )
        if "checkpoint" in report:
            # A save returns before its upload ends.
            ready = await service.wait_checkpoint(report["checkpoint"], timeout_s=900)
            print("checkpoint", ready.state.value)


if __name__ == "__main__":
    asyncio.run(main())
