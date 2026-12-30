## pool: a short request while long ones are outstanding

**Not a test of the connection limit.** The short request was sent while the long ones were still being submitted,
so it waited behind them. Kept as the record of a flawed design; pool_retest.jsonl is the corrected run.

| run | long requests | connections | short: accepted after | short: answered after | long: median | long not yet read |
|---|---|---|---|---|---|---|
| 0 | 90 | shipped | 4.92 s | 5.37 s | 17.61 s | 90 |
| 1 | 110 | shipped | 4.84 s | 6.51 s | 19.49 s | 110 |
| 2 | 110 | wide | 5.19 s | 5.74 s | 19.44 s | 110 |
| 3 | 90 | wide | 3.75 s | 4.61 s | 16.75 s | 90 |
| 4 | 90 | wide | 4.5 s | 5.13 s | 18.05 s | 90 |
| 5 | 110 | wide | 4.46 s | 4.98 s | 18.53 s | 110 |
| 6 | 110 | shipped | 6.14 s | 6.54 s | 18.33 s | 110 |
| 7 | 90 | shipped | 4.09 s | 4.81 s | 17.46 s | 90 |

## ladder: requests at once, 512-token answers

| run | at once | wall | generated tokens/s | per request: median, p95 | submit p95 |
|---|---|---|---|---|---|
| 8 | 1 | 3.05 s | 168 | 3.0 s, 3.0 s | 0.16 s |
| 9 | 16 | 4.22 s | 1858 | 3.7 s, 4.2 s | 0.75 s |
| 10 | 64 | 7.83 s | 4017 | 6.0 s, 7.5 s | 4.11 s |
| 11 | 128 | 12.36 s | 5169 | 8.6 s, 9.7 s | 6.47 s |
| 12 | 256 | 18.44 s | 6949 | 13.8 s, 18.1 s | 14.85 s |
| 13 | 256 | 21.56 s | 5893 | 14.7 s, 18.9 s | 15.52 s |
| 14 | 128 | 12.47 s | 5221 | 9.2 s, 10.2 s | 6.96 s |
| 15 | 64 | 9.41 s | 3356 | 6.8 s, 8.0 s | 5.42 s |
| 16 | 16 | 4.39 s | 1653 | 3.8 s, 4.4 s | 0.94 s |
| 17 | 1 | 2.92 s | 175 | 2.9 s, 2.9 s | 0.07 s |

## fanout: 16 prompts x 8 answers

| run | mode | wall | requests | prompt tokens billed | cached | generated | distinct answers |
|---|---|---|---|---|---|---|---|
| 18 | one request | 6.7 s | 16 | 13,190 | 12,288 | 61,374 | 123/128 |
| 19 | eight requests | 12.7 s | 128 | 105,520 | 8,448 | 60,651 | 121/128 |
| 20 | eight requests | 13.97 s | 128 | 105,520 | 23,040 | 59,938 | 124/128 |
| 21 | one request | 6.38 s | 16 | 13,190 | 12,288 | 61,724 | 121/128 |

## prefix: one warm-up, then 16 requests

| run | mode | wall | requests | prompt tokens billed | cached | generated | distinct answers |
|---|---|---|---|---|---|---|---|
| 22 | shared | 1.89 s | 17 | 25,889 | 17,664 | 272 | 7/16 |
| 23 | distinct | 2.14 s | 17 | 25,929 | 0 | 272 | 3/16 |
| 24 | distinct | 2.6 s | 17 | 25,929 | 0 | 272 | 5/16 |
| 25 | shared | 1.7 s | 17 | 25,889 | 16,192 | 272 | 10/16 |
