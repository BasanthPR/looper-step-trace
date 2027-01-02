"""Setup the paid experiments share. The imports are inside the functions so that the free commands
do not need the SDK."""

import asyncio
import json
import os
import time


def require_key():
    if not os.getenv("LOOPER_API_KEY"):
        raise SystemExit("Set LOOPER_API_KEY in your shell first.")


def refuse_to_overwrite(*paths):
    for path in paths:
        if path.exists():
            raise SystemExit(f"{path} exists. Move it away before paying for another run.")


# A new client can sit in Looper's queue. Giving up and asking again joins the back of it.
QUEUE_S = 3 * 3600


# A run or a benchmark takes 10 to 20 minutes once its clients are ready. Past this, it is stuck.
STUCK_S = 90 * 60
PAUSE_S = 30


async def again(make, wrong, tries=3):
    """Awaits `make()`, and asks again after one of the errors in `wrong`, up to `tries` times."""
    for left in reversed(range(tries)):
        try:
            return await make()
        except wrong as error:
            if not left:
                raise
            print(f"trying again after {type(error).__name__}", flush=True)
            await asyncio.sleep(PAUSE_S)


async def stop_sampler(sampler):
    """Stops a sampler whose work is done. A failed stop is reported, not raised: raising here
    would throw away the results the sampler was used for."""
    try:
        await sampler.stop()
    except Exception as error:
        print(f"a sampler did not stop: {error!r}", flush=True)


async def connect(name, runtime=None):
    """Opens a Looper session. Use as `async with await connect(...) as service`."""
    from looper_sdk import ServiceClient

    project = os.environ.get("LOOPER_PROJECT", "step-trace")
    return await ServiceClient.Config(project=project, display_name=name).build(runtime=runtime)


def chat_formatter(model):
    from looper_cookbook.message_formatters.models import message_formatter
    from transformers import AutoTokenizer

    return message_formatter(model, AutoTokenizer.from_pretrained(model), enable_thinking=False)


def docker_sandbox(image="python:3.12-slim"):
    from looper_cookbook.sandboxes.docker import DockerSandbox

    return DockerSandbox.Config(image=image, memory_mb=1024, cpus=1.0)


async def canary_load(sandbox):
    """A load meter for this machine, scaled by the canary's time while nothing else runs."""
    from step_trace.canary import metered, timed

    idle = sorted([await timed(sandbox) for _ in range(3)])[1]
    return metered(sandbox, idle)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def append_row(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
