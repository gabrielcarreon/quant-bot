# Pre-registration: trial set T2, venue change to Coinbase

**Written:** 18 Dec 2026, before any Coinbase-based Engine 1 result was computed.
**Authorized by:** Gabriel ("do all", 18 Dec 2026), following the G1 failure of trial set T1 (Bitstamp).

## Motivation (from T1, not from T2 data)

T1 failed G1 on the single-asset PnL share (0.86 > 0.5). On Bitstamp, BTC was the only coin to pass the USD 1M/day liquidity filter before 2018. The concentration therefore comes from the venue's thin altcoin history.

## The single change

| Item | T1 | T2 |
|---|---|---|
| `data.venue` | bitstamp | **coinbase** (public candles via ccxt, read-only) |
| `data.since` | 2014-01-01 | 2015-07-01 (earliest Coinbase daily history) |

Everything else is frozen at the T1 default config:
- the symbol list
- the horizons {14, 28, 56, 112, 224}
- the sizing (kept conservative, decision 18 Dec 2026)
- the costs
- the risk rules
- the liquidity threshold
- the 12-variant grid in `research.py`
- every gate threshold, including PBO ≤ 0.05 (decision 18 Dec 2026)

## Why Coinbase

- It is a regulated US venue, which fits evidence point E12: avoid unregulated-venue volume inflated by wash trading.
- It has deep BTC and ETH spreads (Brauneis et al. 2021).

## Known limitations

- The altcoin listings start late: XRP in 2019, ADA, SOL and DOGE in 2021.
- XRP/USD was suspended in 2021–2023, which makes it a real survivorship and delisting case. The cleaning rules mark it untradable during the gap.
- Before 2017, the universe may still be BTC-only.

## Trial accounting

- T2 adds 12 logged trials on a new dataset key.
- Gates use the **raw** count of all Engine 1 rows in `trials_log.csv`, including T1 and the two early pipeline-debug runs. This is the conservative choice (plan 4.3), and the raw count stays within the budget of 45.

## Holdout (amended 18 Dec 2026, still before any T2 result)

- The holdout starts on the **frozen calendar date 2024-07-06**, the same date as for T1. This follows Gabriel's decision to stop at July 2024, and review finding #1: a "last 20%" rule moves whenever data is refreshed.
- The one-look guard is keyed by window (`coinbase|1d|holdout>=2024-07-06`).
- The holdout is read only if G1 and G2 both pass, and only once.

## Decision rule

| Outcome | Action |
|---|---|
| T2 passes G1 and G2 | Proceed to G3 on the T2 holdout |
| T2 fails | Report honestly. Per plan Section 6 Phase 4, stop Engine 1 or propose a mathematically justified change, counted as new trials. Do not iterate on venue or universe choices to find a pass. |
