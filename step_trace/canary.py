"""Guards the reward against a busy machine.

The cookbook gives each test a few seconds and counts a timeout as a fail. When too many graders share a machine, a right
answer runs out of time and reads as a wrong one, and nothing in the reward says so. The canary is a program that needs a
fixed amount of CPU time, so how long it takes says how slowed down everything graded beside it was.
"""
import asyncio, contextlib, dataclasses, time

PROGRAM = "import time\nend = time.process_time() + {cpu_s}\nwhile time.process_time() < end: pass\n"


async def timed(sandbox_config, cpu_s=1.0, limit_s=60.0):
    """Seconds one canary takes, not counting its sandbox's start. Infinite if it did not finish."""
    async with await sandbox_config.build() as sandbox:
        await sandbox.write_file("canary.py", PROGRAM.format(cpu_s=cpu_s))
        began = time.monotonic(); result = await sandbox.run("python3 canary.py", timeout_s=limit_s)
        return time.monotonic() - began if result.exit_code == 0 else float("inf")


@contextlib.asynccontextmanager
async def meter(sandbox_config, cpu_s=1.0, pause_s=2.0, read=timed):
    """Reads the canary again and again while the block runs, at least once. Yields the list of readings."""
    readings, done = [], asyncio.Event()
    async def loop():
        while True:
            readings.append(await read(sandbox_config, cpu_s))
            if done.is_set(): return
            with contextlib.suppress(TimeoutError): await asyncio.wait_for(done.wait(), pause_s)
    task = asyncio.create_task(loop())
    try: yield readings
    finally:
        done.set(); await task


async def regrade(episodes, graded, attempt_of):
    """Grades every answered attempt that scored 0 again, one at a time on a quiet machine. Returns how many changed.

    graded maps an attempt to (verifier config, messages, answered); attempt_of maps id(episode) to its attempt.
    """
    repaired = 0
    for i, episode in enumerate(episodes):
        found = graded.get(attempt_of.get(id(episode)))
        if episode.reward != 0 or found is None or not found[2]: continue
        score = await (await found[0].build()).verify(found[1], None)
        if score.reward > episode.reward:
            episodes[i] = dataclasses.replace(episode, reward=score.reward); attempt_of[id(episodes[i])] = attempt_of[id(episode)]; repaired += 1
    return repaired


def metered(sandbox_config, idle, **more):
    """A block's load meter. Yields a list that holds, once the block ends, each canary's time over its idle time."""
    @contextlib.asynccontextmanager
    async def load():
        slowdowns = []
        async with meter(sandbox_config, **more) as readings: yield slowdowns
        slowdowns.extend(r / idle for r in readings)
    return load


@contextlib.asynccontextmanager
async def unmetered():
    yield [1.0]
