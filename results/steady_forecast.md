# Steady-rate test on the adapter sampler: forecast, committed before the run

Real recipe prompts, Poisson arrivals at 2, 6 and 12 a second for 15 s each, up then down. From the burst tests:
submissions are accepted at 18 to 24 a second, and 256 requests at once gave about 6,000 generated tokens/s.

1. Time to be accepted, p95 from when due: under 1 s at 2 and 6 a second, under 3 s at 12.
2. Time to be answered, p95: at 12 a second at least 1.3x the figure at 2.
3. n=8 on the adapter sampler: an eighth of the prompt tokens again, and at least 1.3x faster than eight requests.
4. Requests share the system prompt and tool description, so most report cached prompt tokens.

Cost: about $0.40, stops at $1.
