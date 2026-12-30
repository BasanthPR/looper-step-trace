# Sampler load test: forecast, committed before the run

From the code: the SDK builds its HTTP clients without limits, `httpx` 0.29 allows 100 connections, and every pending
`result()` holds one for up to 30 s. From the price probe: about 3,500 generated tokens/s with 32 requests at once.

1. **pool.** With 110 long requests outstanding on the SDK's connections, a short request is not accepted for at least 5 s.
   With 90 outstanding, or with a larger pool, it is accepted within 1 s.
2. **ladder.** Generated tokens/s still rises at 256 at once: at least 3x the figure at 16. The median request takes less
   than 2x as long at 256 as at 16.
3. **fanout.** One request with n=8 is billed an eighth of the prompt tokens of eight requests; wall time within 20%.
4. **prefix.** Requests sharing the start of a prompt report cached tokens; distinct ones report none. (Least sure.)

Cost: at most $1.04, stops at $2.
