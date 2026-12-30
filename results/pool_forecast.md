# Connection pool: forecast, committed before the run

**What the steady test showed.** At 12 arrivals a second a request took up to 12.8 s (p95) to be accepted. Looper's
Performer page reports the server's queue p95 as 637 ms for that run, so most of the wait was not the server's queue.
Requests sent with 100 or more already outstanding waited 5.8 to 9.4 s (median) against 1.5 to 2.0 s for the rest. The
SDK sets no connection limit, so httpx's 100 applies.

**Test.** The same 180 arrivals at 12 a second, on the SDK's connections and on 512, in the order sdk, wide, wide, sdk.

**Forecast.**
1. Accepted after, p95: at least 8 s on the SDK's pool; at most 3 s with 512.
2. Answered after, p95: at least 4 s lower with 512.
3. Tokens billed and answers at the limit: unchanged (within 5%).

If the wide pool is not much faster, the connection limit is not the cause and I will say so.
