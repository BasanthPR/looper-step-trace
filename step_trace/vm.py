"""Reads the Docker VM's CPU and memory once a second while a rollout runs.

The readings come through colima. With another Docker the trace has no machine readings.
"""

import asyncio
import contextlib
import os
import shutil
import signal


async def read_vmstat(stream, recorder):
    names = None
    first = True
    async for line in stream:
        fields = line.split()
        if b"free" in fields:
            names = [field.decode() for field in fields]
            continue
        if names is None or not fields or not fields[0].isdigit():
            continue
        if first:  # vmstat's first row is the average since boot
            first = False
            continue
        row = dict(zip(names, map(int, fields)))
        recorder.vm.append(
            dict(
                at=recorder.now(),
                cpu=100 - row["id"],
                free_mb=(row["free"] + row["buff"] + row["cache"]) // 1024,
                swapped_mb=row["swpd"] // 1024,
            )
        )


@contextlib.asynccontextmanager
async def watch(recorder, command=("colima", "ssh", "--", "vmstat", "-n", "1")):
    if shutil.which(command[0]) is None:
        yield
        return
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    reader = asyncio.create_task(read_vmstat(process.stdout, recorder))
    try:
        yield
    finally:
        # Stop the whole group. colima's child would otherwise hold the pipe open, and wait()
        # would never return.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        await process.wait()
        reader.cancel()
