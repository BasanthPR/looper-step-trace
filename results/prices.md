# Looper prices, as billed (29 December 2026)

Read from the Billing page, "Usage this month", after one run of `lab/price_probe.py` (token counts in `price_probe.json`).

| line | quantity | price | amount |
|---|---|---|---|
| Qwen3.5-9B prefill (prompt) tokens | 24,224 | $0.15 per 1M | $0.0036 |
| Qwen3.5-9B sample (generated) tokens | 26,119 | $0.41 per 1M | $0.0107 |
| client base fee | 1 client | $0.01 each | $0.0100 |
| total | | | $0.0243 |

- The billed token counts equal the counts the SDK's `usage()` returned.
- The balance moved from $50.00 to $49.98. Each line is charged rounded to the cent.
- Token lines appeared a few minutes after the run; the client fee appeared first.
- This probe did not cover training or cached prompt tokens. Later bills showed $0.75 and $0.03 per million for the 9B.
- Same run: the base sampler was ready after 117 s.
