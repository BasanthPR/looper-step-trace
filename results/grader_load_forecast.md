# Forecast, written before the first run of lab/grader_load.py

Machine: Docker VM with 8 CPUs. Each grader may use 1. A right answer needs 2 s of CPU; a test may take 6 s.

If n graders run at once they share the CPUs, so a test takes about 2 × max(1, n / 8) s. It passes while n ≤ 8 × 6 / 2 = 24.

| graders at once | forecast: right answers failed |
|---|---|
| 8, 16 | none |
| 24 | on the edge: some |
| 32, 48 | most or all |

The wrong answer must fail at every level. Containers start a few at a time, so true overlap may be below n.
