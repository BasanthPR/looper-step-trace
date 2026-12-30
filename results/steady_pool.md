## steady arrivals on the adapter sampler

Seconds are median, p95, counted from when the request was due.

| run | arrivals/s | requests | answered/s | tokens/s | accepted after | answered after | answer length | at the limit | sent late |
|---|---|---|---|---|---|---|---|---|---|
| 0 sdk | 12 | 180 | 3.63 | 6,632 | 2.24, 16.49 | 24.96, 33.5 | 2048, 2048 | 147 | 0.0, 0.0 |
| 1 wide | 12 | 180 | 4.53 | 8,173 | 2.55, 3.72 | 25.8, 27.3 | 2048, 2048 | 142 | 0.0, 0.0 |
| 2 wide | 12 | 180 | 4.71 | 8,480 | 0.98, 2.31 | 24.8, 25.73 | 2048, 2048 | 139 | 0.0, 0.0 |
| 3 sdk | 12 | 180 | 3.83 | 6,941 | 0.95, 12.95 | 24.17, 30.96 | 2048, 2048 | 145 | 0.0, 0.0 |
