"""Train a model to write programs that pass tests, and see what every step waited for.

Reinforcement learning (GRPO, LoRA) on DeepCoder's training problems, measured on LiveCodeBench's held-out ones before and
after. Built on Goaly's Code RL recipe, with four additions: a trace of every attempt, a guard that keeps a busy machine from
failing right answers, tool sandboxes that start only when the model first uses them, and a token budget.
"""
import argparse, asyncio, csv, dataclasses, hashlib, json, math, os, random, time
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from looper_cookbook import train_rl
from looper_cookbook.algorithms.length_penalty import LengthPenalty
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.environments.coding import TOOLS, CodeTest
from looper_cookbook.episode_sessions.base import EpisodeSession, rollout
from looper_cookbook.recipes.code_rl import tasks as deepcoder
from looper_cookbook.recipes.code_rl.train import LEARNING_RATES, fitting
from looper_sdk import Dapo, Grpo, SamplingParams
from step_trace import data, view
from step_trace.connections import roomy
from step_trace.future import Hoisting, needs_hoisting
from step_trace.canary import metered, regrade, timed, unmetered
from step_trace.lazy import LazyEnvironment
from step_trace.prompt import stating_limit
from step_trace.record import Recorder, Traced, lagging
from step_trace.summarize import summary
from step_trace.vm import watch
from step_trace.waits import GRADING

SHOWN = ("rollout_s", "train_s", "last_stage", "last_first_request_s", "correct", "used_tool", "mixed_groups", "truncated", "canary_slowdown", "regraded", "tokens", "cached_prompt_share", "future_imports", "request_p95_s", "peak_in_flight", "cut_off_scored_wrong", "sampling_usd")


def on_demand(task):
    """The same task, with its tool's sandbox started at the first tool call."""
    return task if task.environment is None else dataclasses.replace(task, environment=LazyEnvironment.Config(task.environment, TOOLS))


def hoisting(task):
    """The same task, graded with any `from __future__` lines moved above the recipe's imports."""
    return dataclasses.replace(task, verifier=Hoisting.Config(inner=task.verifier))


def late(step, mode):
    """Whether a step starts sandboxes on demand. "alternate" goes no, yes, yes, no, so a drift over the run favours neither."""
    return mode == "on-demand" or (mode == "alternate" and step % 4 in (1, 2))


def spent(episodes):
    """The tokens the sampler read and wrote: each turn sends the whole conversation so far again."""
    total = 0
    for e in episodes:
        held = 0
        for turn in e.turns: held += len(turn.context) + len(turn.sequence.token_ids); total += held
    return total


def longest_stage(stages):
    """What an attempt spent most of its time on. The tool, the tests and the wait for a grader are one queue, so they count together."""
    merged = {k: v for k, v in stages.items() if k not in GRADING} | dict(grading=sum(stages.get(k, 0.0) for k in GRADING))
    return max(merged, key=merged.get)


def diagnostics(result):
    """What the trainer said about a step: its loss metrics, the gradient norm and whether it was clipped."""
    return {k: dict(v) if k == "metrics" else v for k in ("metrics", "grad_norm", "clipped", "lr", "loss_sum") if (v := getattr(result, k, None)) is not None}


def sign_test(wins, losses):
    """The chance of a split at least this uneven if training changed nothing. Problems scored the same both times say nothing."""
    n, k = wins + losses, max(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n) if n else 1.0


def interval(after, before, draws=10_000, seed=0):
    """A 95% bootstrap interval for the change in problems solved, in percentage points, drawing problems with their two
    scores together. It says how much the choice of problems could move the result, not another training seed."""
    gains, rng = [a - b for a, b in zip(after, before, strict=True)], random.Random(seed)
    means = sorted(100 * sum(rng.choices(gains, k=len(gains))) / len(gains) for _ in range(draws))
    return [round(means[int(0.025 * draws)], 1), round(means[int(0.975 * draws) - 1], 1)]


# What must be the same for a resumed run to continue the one it saved.
SAME = ("model", "batch_size", "group_size", "seed", "problems", "eval_problems", "max_turn_tokens", "max_episode_tokens", "loss", "length_penalty", "state_limit", "train_file")


def resumption(run_dir, args):
    """The report of an earlier run that saved a checkpoint, checked against these settings."""
    old = json.loads((Path(run_dir) / "report.json").read_text())
    if "checkpoint" not in old: raise SystemExit(f"{run_dir} saved no checkpoint to resume from.")
    changed = [k for k in SAME if old["settings"].get(k, str(getattr(args, k))) != str(getattr(args, k))]
    if changed: raise SystemExit(f"Cannot resume with different {', '.join(changed)}.")
    return old


async def guarded(attempts, runtime, sampler, recorder, load, limit):
    """A rollout with the canary beside it. If the machine slowed past limit, every answer that scored 0 is graded again."""
    async with load() as slowdowns, lagging(recorder): episodes = list(await rollout(attempts, runtime, sampler))
    slowdown, began = max(slowdowns), time.monotonic()
    repaired = await regrade(episodes, recorder.graded, recorder.attempt_of) if slowdown > limit else 0
    if repaired:   # the trace keeps both: what the busy machine said, and what the quiet one did
        now = {recorder.attempt_of.get(id(e)): e.reward for e in episodes}
        for a in recorder.attempts:
            if now.get(a["attempt"], a["reward"]) != a["reward"]: a["first_reward"], a["reward"] = a["reward"], now[a["attempt"]]
    return episodes, dict(canary_slowdown=slowdown, regraded=repaired, regrade_s=time.monotonic() - began, loop_lag_max_s=max(recorder.lags, default=0.0))


async def measure(tasks, runtime, sampler, at_once, graders, load, limit):
    """One greedy attempt at each held-out problem, a few at a time so that one machine can hold the sandboxes."""
    episodes, seen = [], []
    for i in range(0, len(tasks), at_once):
        recorder = Recorder(graders)
        made, health = await guarded([Traced(on_demand(t), recorder, i + j) for j, t in enumerate(tasks[i:i + at_once])], runtime, sampler, recorder, load, limit)
        episodes += made; seen.append(health)
    return episodes, dict(canary_slowdown=max(h["canary_slowdown"] for h in seen), regraded=sum(h["regraded"] for h in seen))


def loop_config(args):
    """GRPO as the recipe ships it, or with one published change: DAPO's clip-higher, Dr. GRPO's undivided advantage,
    or DAPO's soft penalty on turns near the length limit (which the cookbook applies only to groups that can teach)."""
    loss = dict(grpo=Grpo(), dapo=Dapo(), **{"dr-grpo": Grpo(scale_by_std=False)})[args.loss]
    penalty = LengthPenalty(max_tokens=args.max_turn_tokens, buffer_tokens=args.max_turn_tokens // 4, factor=args.length_penalty) if args.length_penalty else None
    return train_rl.Config(params=SamplingParams(max_tokens=args.max_turn_tokens, temperature=1.0), group_size=args.group_size, save_every=args.save_every,
                           loss=loss, length_penalty=penalty)


async def run(args, trainer, sampler, formatter, train_tasks, eval_tasks, out, watching=watch, load=unmetered, resumed=None, facts=None):
    """The loop: measure, then sample, grade and train for each step, then measure again. Returns the run's report."""
    out.mkdir(parents=True, exist_ok=True)
    loop = loop_config(args)
    runtime, greedy = EpisodeSession.Runtime(formatter=formatter, params=loop.params), train_rl.eval_runtime(loop, formatter)
    names = {id(task): i for i, task in enumerate(train_tasks)}; dataset = TaskDataset(train_tasks, batch_size=args.batch_size, seed=args.seed)
    at_once, used, rows, report = args.batch_size * args.group_size, 0, [], dict(settings={k: str(v) for k, v in vars(args).items()})
    await (await trainer.publish_weights()).result()
    check = (args.graders, load, args.canary_slowdown)
    note = lambda **more: (report.update(more), (out / "report.json").write_text(json.dumps(report, indent=1)))   # kept up to date, in case the run dies
    if resumed:     # the model before training was measured by the run that saved the checkpoint, not by this one
        done, used = resumed["checkpoint_step"], resumed["checkpoint_tokens_used"]
        before = [argparse.Namespace(reward=r) for r in resumed["rewards_before"]]
        health, reserve = resumed["grading_before"], resumed["before_tokens"]
        note(resumed_from=resumed["checkpoint"], checkpoint=resumed["checkpoint"], checkpoint_step=done, checkpoint_tokens_used=used)
    else:
        before, health = await measure(eval_tasks, greedy, sampler, at_once, *check); done, reserve = 0, spent(before); used += reserve
    note(**(facts or {}), stopped="unfinished", held_out=len(before), solved_before=sum(e.reward for e in before), rewards_before=[e.reward for e in before], grading_before=health, before_tokens=reserve, tokens_used=used)
    print(f"held-out before: {sum(e.reward for e in before):.0f} of {len(before)} solved, {reserve:,} tokens", flush=True)
    ended = "finished"
    offset = done - (await trainer.status()).step     # a resumed run may count its own steps from 0 again
    for step in range(done, args.steps):
        # An estimate with a quarter to spare: answers can grow as the model trains.
        largest = max((r["tokens_used"] for r in rows), default=0)
        if used + 1.25 * (largest + reserve) > args.token_budget: ended = f"token budget, before step {step + 1}"; break
        recorder, on = Recorder(args.graders), late(step, args.sandbox_start); batch = dataset.batch(step)
        attempts = [Traced(on_demand(t) if on else t, recorder, names[id(t)]) for t in batch for _ in range(args.group_size)]
        async with watching(recorder): episodes, health = await guarded(attempts, runtime, sampler, recorder, load, args.canary_slowdown)
        groups = [episodes[i:i + args.group_size] for i in range(0, len(episodes), args.group_size)]
        began = time.monotonic(); result, state = await train_rl.train_step(trainer, groups, loop, step=step - offset); train_s = time.monotonic() - began
        await recorder.usage(); recorder.save(out / f"step{step + 1:03}.json", step=step + 1, on_demand=on, train_and_publish_s=train_s, saved_state=state is not None, trainer=diagnostics(result), **health)
        s = summary(recorder.trace(), limits=(1024,)); cost = spent(episodes); used += cost
        if state is not None: note(checkpoint=state.id, checkpoint_step=step + 1, checkpoint_tokens_used=used)
        hoisted = sum(needs_hoisting(messages) is not None for _, messages, _ in recorder.graded.values())   # would have failed unfixed
        rows.append(dict(step=step + 1, future_imports=hoisted, on_demand=on, train_s=train_s, **health, last_stage=longest_stage(s["last_attempt_stages"]), tokens_used=cost, **{k: v for k, v in s.items() if not isinstance(v, dict)}, instant=json.dumps(s["saved_if_instant_s"])))
        with open(out / "steps.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
        print(f"step {step + 1}:", ", ".join(f"{k} {rows[-1][k]:.2f}" if isinstance(rows[-1][k], float) else f"{k} {rows[-1][k]}" for k in SHOWN), flush=True)
    after, health = await measure(eval_tasks, greedy, sampler, at_once, *check) if rows or done else (before, health); used += spent(after) if rows or done else 0
    wins, losses = (sum(a.reward > b.reward for a, b in zip(x, y, strict=True)) for x, y in ((after, before), (before, after)))
    change = 100 * (sum(e.reward for e in after) - sum(e.reward for e in before)) / len(before)
    note(change_points=round(change, 1), change_interval_95=interval([e.reward for e in after], [e.reward for e in before]))
    note(stopped=ended, steps=done + len(rows), tokens_used=used, solved_after=sum(e.reward for e in after), rewards_after=[e.reward for e in after], grading_after=health, newly_solved=wins, newly_failed=losses, p_value=sign_test(wins, losses))
    view.write(out)
    print(json.dumps({k: v for k, v in report.items() if k != "settings" and not k.startswith("rewards")}), flush=True)
    return report


def arguments(given=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    cli.add_argument("--project", default=os.environ.get("LOOPER_PROJECT", "my-first-project"))
    cli.add_argument("--model", default="Qwen/Qwen3.5-9B")
    cli.add_argument("--steps", type=int, default=20)
    cli.add_argument("--batch-size", type=int, default=8, help="problems a step")
    cli.add_argument("--group-size", type=int, default=8, help="attempts a problem")
    cli.add_argument("--problems", type=int, default=100, help="training problems read of each of the three subsets")
    cli.add_argument("--eval-problems", type=int, default=279, help="LiveCodeBench problems held out; 279 is all of them")
    cli.add_argument("--max-turn-tokens", type=int, default=2048)
    cli.add_argument("--max-episode-tokens", type=int, default=8192)
    cli.add_argument("--sandbox-start", choices=("alternate", "on-demand", "before"), default="alternate", help="when the tool's sandbox starts; before is Goaly's recipe, alternate compares the two")
    cli.add_argument("--token-budget", type=int, default=12_000_000, help="stop before a step expected to pass this many tokens, read and written; judged by the largest step so far")
    cli.add_argument("--save-every", type=int, default=5, help="steps between saved checkpoints")
    cli.add_argument("--loss", choices=("grpo", "dapo", "dr-grpo"), default="grpo", help="one published change to the loss at a time")
    cli.add_argument("--length-penalty", type=float, default=0.0, help="largest penalty for a turn near the length limit (DAPO); 0 is off")
    cli.add_argument("--state-limit", action="store_true", help="tell the model that a reply longer than --max-turn-tokens is cut off, in training and in both measurements")
    cli.add_argument("--train-file", help="train on the problems in this file (lab.screen select writes one) instead of downloading the three subsets")
    cli.add_argument("--resume", help="a runs/ directory whose last checkpoint to continue from")
    cli.add_argument("--graders", type=int, default=8, help="sandboxes that run tests at once; match the Docker machine's CPUs, 0 is no limit")
    cli.add_argument("--canary-slowdown", type=float, default=1.5, help="grade zeros again after a rollout in which the canary slowed past this")
    cli.add_argument("--image", default="python:3.12-slim")
    cli.add_argument("--seed", type=int, default=0)
    args = cli.parse_args(given)
    if args.group_size < 2: cli.error("use --group-size 2 or higher: attempts learn by comparison")
    if args.max_turn_tokens >= args.max_episode_tokens: cli.error("a turn must be shorter than an attempt")
    return args


def saved(path, read):
    """The problems read() gives, read once and kept on disk: LiveCodeBench's tests alone are a 2.4 GB download."""
    if not path.exists():
        found = [dataclasses.asdict(p) for p in read()]; path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part"); part.write_text(json.dumps(found)); part.replace(path)   # a stopped download leaves no half file
    return [deepcoder.Problem(**{**p, "tests": tuple(CodeTest(**t) for t in p["tests"])}) for p in json.loads(path.read_text())]


def made_with(train, held):
    """What a later run must match to be comparable, and what the settings alone don't say."""
    digest = lambda problems: hashlib.sha256(json.dumps([dataclasses.asdict(p) for p in problems], sort_keys=True).encode()).hexdigest()[:16]
    return dict(train_sha256=digest(train), held_out_sha256=digest(held), **{name: version(name) for name in ("goaly-looper", "goaly-looper-cookbook", "transformers")})


async def main():
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_cookbook.sandboxes.docker import DockerSandbox
    from looper_sdk import AdamW, Lora, ServiceClient, TrainingConfig
    from transformers import AutoTokenizer
    args = arguments()
    resumed = resumption(args.resume, args) if args.resume else None
    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    formatter = message_formatter(args.model, AutoTokenizer.from_pretrained(args.model), enable_thinking=False)
    sandbox, room = DockerSandbox.Config(image=args.image, memory_mb=1024, cpus=1.0), args.max_episode_tokens - args.max_turn_tokens
    ask = (lambda p: stating_limit(p, args.max_turn_tokens)) if args.state_limit else (lambda p: p)
    make = lambda found: [hoisting(deepcoder.task(p, sandbox=sandbox, max_episode_tokens=args.max_episode_tokens)) for p in fitting([ask(p) for p in found], formatter, room=room)]
    if args.train_file and not Path(args.train_file).exists(): raise SystemExit(f"{args.train_file} is missing: run lab.screen select first.")
    train = saved(Path(args.train_file or f"problems/train-{args.problems}.json"), lambda: data.problems("train", limit=args.problems))
    held = saved(Path("problems") / "livecodebench.json", lambda: data.problems("test", subsets=["lcbv5"]))
    leaked = set(data.leaks(train, held))     # no problem we train on may be one we measure on
    print(f"{len(leaked)} training problems repeat a held-out one and are left out", flush=True)
    facts = dict(leaked_training_problems=len(leaked), training_problems_checked=len(train), made_with=made_with(train, held))
    train_tasks, eval_tasks = make([p for i, p in enumerate(train) if i not in leaked]), make(held[:args.eval_problems])
    attempts = args.batch_size * args.group_size; print(f"{len(train_tasks)} training problems, {len(eval_tasks)} held out, {args.steps * attempts} training attempts at most")
    config = TrainingConfig(**(dict(init_checkpoint_id=resumed["checkpoint"]) if resumed else dict(model=args.model)), kind=Lora(rank=32), max_seq_len=args.max_episode_tokens, tokens_per_step=attempts * args.max_episode_tokens,
        optimizer=AdamW(learning_rate=LEARNING_RATES["lora"], betas=(0.9, 0.95), max_grad_norm=1.0))
    # Leaving this block closes the session, which retires its run and its sampler.
    async with await ServiceClient.Config(project=args.project, display_name="code-rl-traced").build(runtime=roomy()) as service:
        trainer = await service.create_training_client(config, timeout_s=1200)
        sampler = await trainer.create_sampling_client(max_seq_len=args.max_episode_tokens, max_concurrent_sequences=attempts, timeout_s=1200)
        idle = sorted([await timed(sandbox) for _ in range(3)])[1]
        await run(args, trainer, sampler, formatter, train_tasks, eval_tasks, Path("runs") / time.strftime("%m%d-%H%M%S"), load=metered(sandbox, idle), resumed=resumed, facts=facts)
        state = await (await trainer.save_state(f"code-rl-traced-{uuid4().hex[:8]}")).result(timeout_s=300)
        print("checkpoint", (await service.wait_checkpoint(state.id, timeout_s=900)).state.value)


if __name__ == "__main__": asyncio.run(main())
