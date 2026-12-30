# Trial set F1 results: perpetual futures

Run 29 December 2026 under `PREREG_F1_futures.md`. Research period only (ends 2024-07-05); the holdout is untouched.

**Outcome: fails two of five checks. Not validated.**

| Check | Value | Need | Result |
|---|---:|---:|---|
| PBO across the 12 variants | 0.58 | <= 0.05 | **fail** |
| Deflated Sharpe (54 trials) | 0.74 | >= 0.95 | **fail** |
| Return at twice the costs | 0.14 | > 0 | pass |
| No liquidation | none | none | pass |
| Largest year's share of profit | 0.43 | <= 0.60 | pass |

## Aggressiveness on the primary variant (from 2020-05-19)

| Level | CAGR | Sharpe | Max drawdown | Worst day | Avg. position | Highest position |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.7% | 0.97 | 1.8% | -0.7% | 0.02x | 0.12x |
| 3 | 3.4% | 0.95 | 3.7% | -1.5% | 0.04x | 0.23x |
| 5 | 6.8% | 0.96 | 7.2% | -3.0% | 0.08x | 0.46x |
| 7 | 11.9% | 0.96 | 12.3% | -5.2% | 0.14x | 0.83x |
| 10 | 24.9% | 0.98 | 24.9% | -10.1% | 0.29x | 1.67x |

Holding BTC over the same period: total return 486.2%, Sharpe 1.00, max drawdown 76.7%.

## Grid at aggressiveness 3 (common start 2020-09-08)

| Candles | Trend | Direction | CAGR | Sharpe | Max drawdown |
|---|---|---|---:|---:|---:|
| 1d | fast | both | 3.6% | 1.09 | 3.5% |
| 1d | fast | long_only | 5.0% | 1.24 | 5.0% |
| 1d | normal | both | 3.3% | 1.02 | 3.6% |
| 1d | normal | long_only | 4.4% | 1.12 | 4.7% |
| 1d | slow | both | 6.0% | 1.40 | 5.2% |
| 1d | slow | long_only | 6.1% | 1.39 | 5.4% |
| 4h | fast | both | 3.0% | 0.96 | 3.3% |
| 4h | fast | long_only | 4.1% | 1.13 | 5.5% |
| 4h | normal | both | 2.9% | 0.98 | 3.7% |
| 4h | normal | long_only | 3.6% | 1.07 | 4.2% |
| 4h | slow | both | 6.1% | 1.45 | 4.4% |
| 4h | slow | long_only | 6.0% | 1.44 | 4.6% |

## Reading the results

- At fast and normal speeds, long only beat long and short; at slow speed they were about equal. Shorts did not add return, although they turned the small 2022 losses into small gains.
- The realized position size is far below the caps, because size scales with signal strength and is divided among the active coins.
- The best grid variant is not promoted: with PBO this high, picking the winner is unreliable.
