# Engine 1 research run 20261218T032538Z

**Status: research backtest only. Not a promise of future returns. No real capital.**

- Venue: coinbase; symbols: ADA/USD, BCH/USD, BTC/USD, DOGE/USD, ETH/USD, LINK/USD, LTC/USD, SOL/USD, XLM/USD, XRP/USD
- Research period: 2016-03-31 to 2024-07-05; holdout 2024-07-06 to 2026-12-18 (not touched)
- Config hash `b0b41437ed010501`; data hash `e0a83143a74d80e5`; trials logged for this dataset: 36
- Survivorship: static present-day symbol list, so results are an upper bound (plan 7).

## Research-period metrics (net of modeled costs)

| series | cagr | ann_vol | sharpe | sortino | max_drawdown | calmar |
|---|---:|---:|---:|---:|---:|---:|
| engine1 | 0.092 | 0.054 | 1.652 | 2.741 | 0.072 | 1.277 |
| voltarget_bh | 0.055 | 0.060 | 0.914 | 1.389 | 0.206 | 0.264 |
| hist_mean_null | 0.082 | 0.092 | 0.907 | 1.297 | 0.194 | 0.423 |
| equal_weight_bh | 0.831 | 0.850 | 1.141 | 1.675 | 0.885 | 0.939 |
| btc_bh | 0.813 | 0.718 | 1.190 | 1.775 | 0.838 | 0.970 |
| cash | 0.000 | 0.000 | nan | nan | 0.000 | nan |

## Walk-forward segments and overfitting statistics

> Engine 1 fits no parameters on training windows, so these walk-forward test segments are **not independent out-of-sample data**: they are slices of the research period that was also used during development (review #4). WFE here measures decay over time, not fitting. The only genuine out-of-sample test is the sealed holdout (G3).

- Folds: 11; segment bars: 1980
- OOS Sharpe (ann.): 1.324; PSR(0): 0.999; DSR (N=36): 0.998
- PBO (CSCV): 0.598; WFE: 0.887; MinTRL: 557 bars; OOS MDD: 0.072
- Haircut Sharpe (Harvey-Liu, N=36): 0.776

## Cost stress (research period)

| scenario | sharpe | cagr | max_drawdown | turnover_annual |
|---|---:|---:|---:|---:|
| 1x | 1.652 | 0.092 | 0.072 | 1.4 |
| 2x | 1.385 | 0.059 | 0.050 | 0.7 |
| 3x | 1.245 | 0.046 | 0.049 | 0.5 |
| delayed_fill_close | 1.622 | 0.094 | 0.077 | 1.4 |
| missed_10pct | 1.588 | 0.090 | 0.074 | 1.4 |

## Exposure vs timing

- Average gross exposure 0.049; mean daily return 0.00025 = static 0.00013 + timing 0.00011

## Subperiods

- pre_2021: Sharpe 1.942, CAGR 0.124, MDD 0.072
- post_2021: Sharpe 1.165, CAGR 0.051, MDD 0.037

## Yearly returns (Engine 1)

| year | return |
|---|---:|
| 2016 | 0.223 |
| 2017 | 0.260 |
| 2018 | -0.017 |
| 2019 | 0.040 |
| 2020 | 0.104 |
| 2021 | 0.030 |
| 2022 | -0.016 |
| 2023 | 0.152 |
| 2024 | 0.019 |

## Gates

- **G1: PASS** (sha256 `af7e08047d049e3a`)
  - ✅ net Sharpe > 0: 1.652 (need > 0)
  - ✅ beats vol-targeted buy-and-hold: SR 1.652 vs 0.914; MDD 0.072 vs 0.206 (need Sharpe higher, or MDD lower with Sharpe >= VT-0.1 and signed trade-off)
  - ✅ beats historical-mean null on Sharpe: 0.907 (need < 1.652)
  - ✅ net Sharpe > 0 at 2x costs: 1.385 (need > 0)
  - ✅ max single-year PnL share: 0.298 (need <= 0.5)
  - ✅ max single-asset PnL share: 0.409 (need <= 0.5)
- **G2: FAIL** (sha256 `29a2d1641efe67df`)
  - ✅ OOS net Sharpe: 1.324 (need >= 0.5)
  - ✅ walk-forward efficiency: 0.887 (need >= 0.5)
  - ✅ DSR (raw N): 0.998 (need >= 0.95)
  - ❌ PBO (CSCV): 0.598 (need <= 0.05)
  - ✅ MinTRL <= OOS length: 557 vs 1980 (need MinTRL <= T_oos)
  - ✅ OOS max drawdown: 0.072 (need <= 0.30)
  - ✅ net return at 2x costs: 0.135 (need > 0)
  - ✅ trial count within budget: 36.000 (need <= 45)
- **G3: not evaluated** (earlier gate failed; holdout untouched)

Risk events: {'R1': 67}
