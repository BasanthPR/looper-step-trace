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

## What happened (first run, $0.92)

1. **pool: not tested.** The short request waited 3.8 to 6.1 s in every cell. It was sent 2 s after the long ones, while
   they were still being submitted, so it waited behind them. The design was wrong, not only the prediction.
2. **ladder: half right.** 256 at once gave 3.2x to 4.2x the tokens/s of 16 (predicted at least 3x). The median request
   took about 3.8x as long (predicted under 2x); much of it was waiting to be accepted.
3. **fanout: billing right, time wrong.** One request with n=8 was billed exactly an eighth of the prompt tokens. It also
   took half the time (6.4 to 6.7 s against 12.7 to 14.0 s).
4. **prefix: right.** Shared starts reported 16,192 to 17,664 cached tokens of 25,889; distinct ones none.

## Follow-up forecast, committed before the run

1. Submissions of one-token requests on already-open connections are still accepted at under 30 a second, while status
   reads on the same connections finish 128 calls within 2 s: the limit is in how submissions are accepted, not in this
   client's connections.
2. With all long requests accepted first: 110 outstanding on the SDK's connections delays the short request's acceptance
   by at least 5 s; with 90, or with a larger pool, it is accepted within 1 s.

## What happened (follow-up, $0.58)

1. **Submission rate: partly right.** 128 one-token submissions on open connections took 5.3 to 7.2 s (18 to 24 a second),
   as predicted under 30. 128 status reads took 2.2 to 2.8 s, not under 2 s. Submissions are about 2.5x slower than status
   reads on the same connections, but the reads are not instant either, so client and service are not fully separated.
   Open and new connections made no clear difference. One burst of 128 had a submission that took 60.8 s, about the SDK's
   60 s request deadline; the other three did not.
2. **Connection limit: wrong.** With 110 outstanding on the SDK's connections the short request was accepted after 2.46 s
   and 0.96 s, not 5 s or more. The other six trials took 0.33 to 0.81 s. The direction fits the limit, the size is small,
   and two trials do not show it. Long answers finish at different times, so a connection frees soon.
