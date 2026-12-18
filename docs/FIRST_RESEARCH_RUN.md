# Engine 1 research run 20261218T025945Z

**Status: research backtest only. Not a promise of future returns. No real capital.**

- Venue: bitstamp; symbols: ADA/USD, BCH/USD, BTC/USD, DOGE/USD, ETH/USD, LINK/USD, LTC/USD, SOL/USD, XLM/USD, XRP/USD
- Research period: 2014-09-13 to 2024-07-05; holdout 2024-07-06 to 2026-12-18 (not touched)
- Config hash `6750f6d4f3f980e1`; data hash `fbc9b41e4651d7d9`; trials logged for this dataset: 12
- Survivorship: static present-day symbol list, so results are an upper bound (plan 7).

## Research-period metrics (net of modeled costs)

| series | cagr | ann_vol | sharpe | sortino | max_drawdown | calmar |
|---|---:|---:|---:|---:|---:|---:|
| engine1 | 0.090 | 0.062 | 1.432 | 2.340 | 0.065 | 1.396 |
| voltarget_bh | 0.106 | 0.108 | 0.987 | 1.449 | 0.193 | 0.550 |
| hist_mean_null | 0.075 | 0.094 | 0.822 | 1.210 | 0.179 | 0.421 |
| equal_weight_bh | 0.455 | 0.810 | 0.870 | 1.274 | 0.933 | 0.488 |
| btc_bh | 0.628 | 0.710 | 1.045 | 1.537 | 0.834 | 0.753 |
| cash | 0.000 | 0.000 | nan | nan | 0.000 | nan |

## Walk-forward OOS and overfitting statistics

- Folds: 14; OOS bars: 2520
- OOS Sharpe (ann.): 1.544; PSR(0): 1.000; DSR (N=12): 1.000
- PBO (CSCV): 0.526; WFE: 0.741; MinTRL: 385 bars; OOS MDD: 0.051
- Haircut Sharpe (Harvey-Liu, N=12): 1.306

## Cost stress (research period)

| scenario | sharpe | cagr | max_drawdown | turnover_annual |
|---|---:|---:|---:|---:|
| 1x | 1.432 | 0.090 | 0.065 | 1.6 |
| 2x | 1.297 | 0.070 | 0.063 | 1.0 |
| 3x | 1.066 | 0.051 | 0.062 | 0.7 |
| delayed_fill_close | 1.369 | 0.087 | 0.083 | 1.6 |
| missed_10pct | 1.413 | 0.089 | 0.065 | 1.6 |

## Exposure vs timing

- Average gross exposure 0.058; mean daily return 0.00024 = static 0.00011 + timing 0.00013

## Subperiods

- pre_2021: Sharpe 1.744, CAGR 0.129, MDD 0.065
- post_2021: Sharpe 0.623, CAGR 0.024, MDD 0.051

## Yearly returns (Engine 1)

| year | return |
|---|---:|
| 2014 | 0.000 |
| 2015 | 0.122 |
| 2016 | 0.240 |
| 2017 | 0.355 |
| 2018 | -0.025 |
| 2019 | 0.035 |
| 2020 | 0.128 |
| 2021 | 0.027 |
| 2022 | -0.023 |
| 2023 | 0.052 |
| 2024 | 0.030 |

## Gates

- **G1: FAIL** (sha256 `fc93dde3fd00e5c5`)
  - ✅ net Sharpe > 0: 1.432 (need > 0)
  - ✅ beats vol-targeted buy-and-hold: SR 1.432 vs 0.987; MDD 0.065 vs 0.193 (need Sharpe higher, or MDD lower with Sharpe >= VT-0.1 and signed trade-off)
  - ✅ beats historical-mean null on Sharpe: 0.822 (need < 1.432)
  - ✅ net Sharpe > 0 at 2x costs: 1.297 (need > 0)
  - ✅ max single-year PnL share: 0.370 (need <= 0.5)
  - ❌ max single-asset PnL share: 0.860 (need <= 0.5)
- **G2: FAIL** (sha256 `a24c6aa9509d8ba7`)
  - ✅ OOS net Sharpe: 1.544 (need >= 0.5)
  - ✅ walk-forward efficiency: 0.741 (need >= 0.5)
  - ✅ DSR (raw N): 1.000 (need >= 0.95)
  - ❌ PBO (CSCV): 0.526 (need <= 0.05)
  - ✅ MinTRL <= OOS length: 385 vs 2520 (need MinTRL <= T_oos)
  - ✅ OOS max drawdown: 0.051 (need <= 0.30)
  - ✅ net return at 2x costs: 0.070 (need > 0)
  - ✅ trial count within budget: 12.000 (need <= 45)
- **G3: not evaluated** (earlier gate failed; holdout untouched)

Risk events: {'R1': 72, 'R2': 1}
