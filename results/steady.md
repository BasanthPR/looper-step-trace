## steady arrivals on the adapter sampler

Seconds are median, p95, counted from when the request was due.

| run | arrivals/s | requests | answered/s | tokens/s | accepted after | answered after | answer length | at the limit | sent late |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 30 | 0.92 | 1,837 | 0.49, 0.95 | 16.98, 17.4 | 2048, 2048 | 27 | 0.0, 0.0 |
| 1 | 6 | 90 | 2.59 | 4,789 | 0.55, 1.01 | 19.8, 20.98 | 2048, 2048 | 72 | 0.0, 0.0 |
| 2 | 12 | 180 | 3.95 | 7,116 | 2.62, 12.42 | 25.56, 30.75 | 2048, 2048 | 138 | 0.0, 0.0 |
| 3 | 12 | 180 | 3.86 | 7,053 | 2.87, 12.79 | 26.07, 30.95 | 2048, 2048 | 140 | 0.0, 0.0 |
| 4 | 6 | 90 | 2.59 | 4,895 | 0.54, 0.92 | 20.01, 21.21 | 2048, 2048 | 73 | 0.0, 0.0 |
| 5 | 2 | 30 | 0.92 | 1,697 | 0.34, 0.6 | 16.44, 16.9 | 2048, 2048 | 25 | 0.0, 0.0 |

## eight answers to 8 problems: one request or eight, adapter sampler

| run | mode | wall | requests | prompt tokens billed | cached | generated |
|---|---|---|---|---|---|---|
| 6 | one request | 19.76 s | 8 | 8,084 | 7,808 | 122,719 |
| 7 | eight requests | 24.41 s | 64 | 64,672 | 16,384 | 122,923 |
| 8 | eight requests | 23.86 s | 64 | 64,672 | 16,384 | 121,238 |
| 9 | one request | 19.27 s | 8 | 8,084 | 7,808 | 115,608 |
