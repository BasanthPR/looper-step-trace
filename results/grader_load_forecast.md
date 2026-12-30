# Forecast, written before the first run of lab/grader_load.py

Machine: Docker VM with 8 CPUs. Each grader may use 1. A right answer needs 2 s of CPU; a test may take 6 s.

If n graders run at once they share the CPUs, so a test takes about 2 × max(1, n / 8) s. It passes while n ≤ 8 × 6 / 2 = 24.

| graders at once | forecast: right answers failed |
|---|---|
| 8, 16 | none |
| 24 | on the edge: some |
| 32, 48 | most or all |

The wrong answer must fail at every level. Containers start a few at a time, so true overlap may be below n.

## What happened (results/grader_load.csv, two rounds, up then down)

| graders at once | right answers failed | canary slowdown |
|---|---|---|
| 8 | 0 of 7, 0 of 7 | 1.07, 1.13 |
| 16 | 0 of 15, 0 of 15 | 2.07, 1.96 |
| 24 | 15 of 23, 14 of 23 | 3.19, 2.94 |
| 32 | 31 of 31, 30 of 31 | 3.46, 3.79 |
| 48 | 46 of 47, 47 of 47 | 3.61, 3.58 |

The forecast held, and the wrong answer failed at every level. Limit: this is one synthetic CPU-bound program. How many real
solutions need enough CPU to be exposed is not measured yet.
