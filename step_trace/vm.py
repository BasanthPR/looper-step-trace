"""Reads the Docker VM's CPU and memory once a second while a rollout runs, to show whether this machine was the limit.
It reads through colima; with another Docker the trace simply has no machine readings."""
import asyncio, contextlib, os, shutil, signal

@contextlib.asynccontextmanager
async def watch(recorder, command=("colima", "ssh", "--", "vmstat", "-n", "1")):
    if shutil.which(command[0]) is None:      # Docker without colima: the run goes on, only without these readings
        yield; return
    process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
    async def read():
        names, first = None, True
        async for line in process.stdout:
            fields = line.split()
            if b"free" in fields: names = [f.decode() for f in fields]; continue
            if names is None or not fields or not fields[0].isdigit(): continue
            if first: first = False; continue   # vmstat's first row is the average since boot
            row = dict(zip(names, map(int, fields)))
            recorder.vm.append(dict(at=recorder.now(), cpu=100 - row["id"], free_mb=(row["free"] + row["buff"] + row["cache"]) // 1024, swapped_mb=row["swpd"] // 1024))
    reader = asyncio.create_task(read())
    try: yield
    finally:
        # The whole group: colima's child would otherwise hold the pipe open, and wait() would never return.
        with contextlib.suppress(ProcessLookupError): os.killpg(process.pid, signal.SIGTERM)
        await process.wait(); reader.cancel()
