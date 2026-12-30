# Connection pool: against its forecast (about $0.65)

Same 180 arrivals at 12 a second each time, order sdk, wide, wide, sdk. Table in `steady_pool.md`.

| Forecast | SDK's pool (two runs) | 512 connections (two runs) | Verdict |
|---|---|---|---|
| Accepted after, p95: at least 8 s against at most 3 s | 16.5 s, 13.0 s | 3.7 s, 2.3 s | Right on the SDK's pool; **one wide run missed 3 s** |
| Answered after, p95: at least 4 s lower | 33.5 s, 31.0 s | 27.3 s, 25.7 s | Right: 6.2 s and 5.2 s lower |
| Tokens and answers at the limit unchanged (within 5%) | 327k generated, 146 at limit | 325k, 141 | Right |

Tokens a second rose from about 6,800 to 8,300 (23%). Median acceptance time did not clearly change; the tail did.

**Reading it:** the connection limit caused most of the slow acceptance. The wide arm raises the connections kept alive
(20 by default) as well as the limit (100), so this does not separate the two.

**Limits:** two runs an arm, one rate, 15 s of arrivals, so no steady state. The recipe sets the same limits through
`ServiceClient.Runtime`, which has not yet run against Looper; the first training run will exercise it.
