# Steady-rate test: against its forecast ($0.77)

1. **Time to be accepted:** p95 0.6 to 1.0 s at 2 and 6 a second (predicted under 1 s), but 12.4 to 12.8 s at 12 a second
   (predicted under 3 s). **Wrong at 12.**
2. **Time to be answered, p95:** 30.9 s at 12 a second against 16.9 to 17.4 s at 2 (1.8x; predicted at least 1.3x). Right.
3. **n=8 on the adapter sampler:** exactly an eighth of the prompt tokens, but only 1.23x to 1.27x faster than eight
   requests (predicted at least 1.3x). With 2,048-token answers, generation dominates; the 2x seen in the burst test
   with 512-token answers does not carry over.
4. **Cached prompt tokens:** 12% to 26% of prompt tokens, billed at $0.03 per million against $0.15.

**Limit of this test:** arrivals lasted 15 s and answers took about 20 s, so it never reached a steady state. "answered/s"
and "tokens/s" include the drain at the end and understate capacity.

**Not expected:** about 80% of answers ran to the 2,048-token limit, which the recipe scores as 0.
