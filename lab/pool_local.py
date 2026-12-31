"""Is it the connection limit, or the number kept alive? The paid pool test changed both. This one separates them, for free.

A server on this machine accepts a request at once and holds its answer for as long as sampling would take, with time sped
up. Whatever wait is left before a request is accepted comes from the client. Run it alone: other work shows up as waiting.

    uv run python -m lab.pool_local        free, about a minute and a half
"""
import asyncio, json, random, time
from pathlib import Path

import httpx

ARMS = ((100, 20), (100, 100), (512, 20), (512, 512))       # (connections, kept alive)


async def serve(reader, writer):
    """POST /<seconds> is answered at once, GET /<seconds> after that long."""
    try:
        while line := await reader.readline():
            method, path, _ = line.decode().split()
            while (await reader.readline()).strip(): pass
            if method == "GET": await asyncio.sleep(float(path[1:]))
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok"); await writer.drain()
    except (ConnectionError, ValueError, asyncio.CancelledError): pass
    finally: writer.close()


async def trial(connections, kept, starts, holds, scale=10):
    """Sends each request at its time. Returns seconds until accepted, one per request, in real-time units."""
    server = await asyncio.start_server(serve, "127.0.0.1", 0, backlog=1024); url = "http://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=connections, max_keepalive_connections=kept), timeout=60, trust_env=False) as client:
        began = time.monotonic()
        async def one(start, hold):
            await asyncio.sleep(start / scale); sent = time.monotonic()
            await client.post(f"{url}/0"); accepted = time.monotonic() - sent
            await client.get(f"{url}/{hold / scale}"); return accepted * scale
        accepted = await asyncio.gather(*(one(s, h) for s, h in zip(starts, holds))); wall = (time.monotonic() - began) * scale
    server.close(); return accepted, wall


async def main():
    rng, rows = random.Random(0), []
    holds = [min(28.0, max(2.0, rng.gauss(18, 6))) for _ in range(480)]           # seconds a request samples, as in the steady test
    loads = (("12 a second for 40 s", [i / 12 for i in range(480)], 10, ARMS), ("64 at once", [0.0] * 64, 4, (ARMS[0], ARMS[3])), ("128 at once", [0.0] * 128, 4, (ARMS[0], ARMS[3])))
    for name, starts, scale, arms in loads:
        for connections, kept in arms:
            accepted, wall = await trial(connections, kept, starts, holds[:len(starts)], scale); accepted.sort()
            rows.append(dict(load=name, connections=connections, kept_alive=kept, accept_p50_s=round(accepted[len(accepted) // 2], 2), accept_p95_s=round(accepted[int(.95 * len(accepted))], 2), all_done_s=round(wall, 1)))
            print(rows[-1], flush=True)
    Path("results/pool_local.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__": asyncio.run(main())
