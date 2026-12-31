# Connection pool: against its forecast (about $0.65)

This is a load test of the sampler, separate from the training recipe. Same 180 arrivals at 12 a second each time, order sdk, wide, wide, sdk.
Every time is what the client saw. Table in `steady_pool.md`.

| Forecast | SDK's pool (two runs) | 512 connections (two runs) | Verdict |
|---|---|---|---|
| Accepted after, p95: at least 8 s against at most 3 s | 16.5 s, 13.0 s | 3.7 s, 2.3 s | Right on the SDK's pool; **one wide run missed 3 s** |
| Answered after, p95: at least 4 s lower | 33.5 s, 31.0 s | 27.3 s, 25.7 s | Right: 6.2 s and 5.2 s lower |
| Tokens and answers at the limit unchanged (within 5%) | 327k generated, 146 at limit | 325k, 141 | Right |

Tokens a second rose from about 6,800 to 8,300 (23%). Median acceptance time did not clearly change; the tail did.

**Reading it:** the connection limit caused most of the slow acceptance. The wide arm raises the connections kept alive
(20 by default) as well as the limit (100), so this does not separate the two.

**Separated later, for free** (`lab/pool_local.py`, `results/pool_local.json`, one run an arm): against a server on this machine that
accepts at once, the same arrivals waited 16 s at p95 with 100 connections and 20 kept alive, 30 s with 100 and 100, and
about 0.02 s with 512, whichever number was kept alive. That reproduces the waiting without Looper, and points to the limit
and not the number kept alive.

**When it matters:** only past 100 requests in flight. The 20-step run peaked at 64, so it gained nothing from this. The
overlapped arms sent 128 at once, already with 512 connections, so what the default would have cost them is not known. With the
recipe's own 128 attempts sent at once, the local test finished in 41 s with 100 connections and 36 s with 512, one run each,
and it has not been measured on Looper.

**Limits:** a larger pool may only move the queue to the server. Two runs an arm, one rate, 15 s of arrivals, so no steady state. The recipe sets the same limits through
`ServiceClient.Runtime`. The training runs since then used it and worked.
