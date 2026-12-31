"""Did the model learn to program better, or only to finish inside the token limit?

Grades the base model and a saved checkpoint on the same held-out problems, greedy, at the limit the run trained with
(2,048) and at one that should rarely cut anything off (6,144). The episode limit moves with the turn limit, so the same
279 problems fit both times.

    uv run python -m lab.recheck results/long_run/report.json        about $1; needs Docker, the key and problems/
    uv run python -m lab.recheck results/long_run/report.json --limits 16384 --out results/recheck_16k.json
"""
import argparse, asyncio, json, os, time
from pathlib import Path

from step_trace.summarize import cost

LIMITS, ROOM, CHUNK = (2048, 6144), 6144, 64    # turn limits; tokens kept for the prompt; problems in flight per model


def compare(rows, limit):
    """Trained against base at one limit, on the problems both attempted."""
    import train
    side = lambda model: {r["problem"]: r for r in rows if r["model"] == model and r["limit"] == limit}
    base, trained = side("base"), side("trained")
    shared = sorted(base.keys() & trained.keys())
    b, t = [base[i]["reward"] for i in shared], [trained[i]["reward"] for i in shared]
    wins, losses = sum(y > x for x, y in zip(b, t)), sum(x > y for x, y in zip(b, t))
    cut = lambda side_: sum(side_[i]["cut_off"] for i in shared)
    return dict(limit=limit, problems=len(shared), base=sum(b), trained=sum(t), base_cut_off=cut(base), trained_cut_off=cut(trained),
                change_points=round(100 * (sum(t) - sum(b)) / len(shared), 1), interval_95=train.interval(t, b),
                newly_solved=wins, newly_failed=losses, p_value=train.sign_test(wins, losses))


async def main():
    import train
    from looper_cookbook import train_rl
    from looper_cookbook.episode_sessions.base import EpisodeSession
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_cookbook.sandboxes.docker import DockerSandbox
    from looper_sdk import AdamW, Lora, SamplerConfig, ServiceClient, TrainingConfig
    from step_trace.canary import metered, timed
    from step_trace.connections import roomy
    from step_trace.record import Recorder, Traced
    from transformers import AutoTokenizer

    if not os.getenv("LOOPER_API_KEY"): raise SystemExit("Set LOOPER_API_KEY in your shell first.")
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("report"); cli.add_argument("--limits", type=int, nargs="+", default=LIMITS); cli.add_argument("--out", type=Path, default=Path("results/recheck.json"))
    cli.add_argument("--stop-usd", type=float, default=4.0)
    given = cli.parse_args(); limits, out = given.limits, given.out
    if out.exists(): raise SystemExit(f"{out} exists; pass another --out.")
    report = json.loads(Path(given.report).read_text()); checkpoint = report["checkpoint"]
    base_args = train.arguments([])
    formatter = message_formatter(base_args.model, AutoTokenizer.from_pretrained(base_args.model), enable_thinking=False)
    sandbox = DockerSandbox.Config(image=base_args.image, memory_mb=1024, cpus=1.0)
    held = train.saved(Path("problems") / "livecodebench.json", None)
    fitted = train.fitting(held, formatter, room=ROOM)[:279]
    settings = {n: train.arguments(["--max-turn-tokens", str(n), "--max-episode-tokens", str(n + ROOM)]) for n in limits}
    tasks = {n: [train.hoisting(train.deepcoder.task(p, sandbox=sandbox, max_episode_tokens=n + ROOM)) for p in fitted] for n in limits}
    runtimes = {n: train_rl.eval_runtime(train.loop_config(a), formatter) for n, a in settings.items()}
    longest = max(limits) + ROOM
    rows, spent = [], {}
    async with await ServiceClient.Config(project=os.environ.get("LOOPER_PROJECT", "step-trace"), display_name="recheck").build(runtime=roomy()) as service:
        trainer = await service.create_training_client(TrainingConfig(init_checkpoint_id=checkpoint, kind=Lora(rank=32), max_seq_len=8192,
                       tokens_per_step=64 * 8192, optimizer=AdamW(learning_rate=train.LEARNING_RATES["lora"])), timeout_s=1200)
        trained = await trainer.create_sampling_client(max_seq_len=longest, max_concurrent_sequences=CHUNK, timeout_s=1200)
        await (await trainer.publish_weights()).result()         # after the sampler exists, or Looper refuses
        base = await service.create_sampling_client(SamplerConfig(checkpoint_name=f"base:{base_args.model}", max_seq_len=longest,
                                                                  max_concurrent_sequences=CHUNK), timeout_s=1800)
        load = metered(sandbox, sorted([await timed(sandbox) for _ in range(3)])[1])

        async def graded(model, sampler, limit, start):
            recorder = Recorder(4)          # two models at once: 8 graders in all, one for each CPU
            attempts = [Traced(train.on_demand(t), recorder, start + j) for j, t in enumerate(tasks[limit][start:start + CHUNK])]
            _, health = await train.guarded(attempts, runtimes[limit], sampler, recorder, load, 1.5)
            await recorder.usage(); trace = recorder.trace()
            for kind, count in (trace.get("tokens") or {}).items(): spent[kind] = spent.get(kind, 0) + count
            return [dict(model=model, limit=limit, problem=a["task"], reward=a["reward"], tokens=sum(a["turn_tokens"]), turns=len(a["turn_tokens"]), stop=a["stop"],
                         cut_off=a["stop"] in ("max_turn_tokens", "max_episode_tokens"), slowdown=health["canary_slowdown"]) for a in trace["attempts"]]

        try:
            for start in range(0, len(fitted), CHUNK):
                for limit in limits:
                    pair = await asyncio.gather(graded("base", base, limit, start), graded("trained", trained, limit, start))
                    rows += pair[0] + pair[1]
                    out.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), checkpoint=checkpoint, rows=rows, usd=cost(spent)), indent=1))
                print(f"{min(start + CHUNK, len(fitted))} of {len(fitted)} problems, ${cost(spent) or 0:.2f}", flush=True)
                if not spent or spent.get("unread"): print("stopping: Looper did not say what every request cost; look at the Billing page"); break
                if cost(spent) > given.stop_usd: print("stopping: budget"); break
        finally:
            await base.stop(); await trained.stop()
    for limit in limits: print(json.dumps(compare(rows, limit)))


if __name__ == "__main__":
    asyncio.run(main())
