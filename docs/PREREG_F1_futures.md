# Trial set F1: perpetual futures, long and short

Written 29 December 2026, before any futures backtest was run. Owner request: a futures bot using the
Engine 1 trend signal, with adjustable aggressiveness and time settings. Paper trading only; live trading
stays disabled in code. The spot strategy (Engine 1, trial set T2) is unchanged.

## What stays the same as Engine 1

Volatility-normalized momentum score over several horizons, volatility targeting, entry threshold 0.10,
volatility-ratio regime multiplier, trailing 3-ATR stop, drawdown scaling, kill switch, no-trade band,
decision at a bar close and fill at the next bar's open.

## What is new

- Shorts: a score below -0.10 opens a short. The stop and the band are mirrored.
- Funding: actual historical funding rates are charged to every open position.
- Liquidation: in every bar, all positions are marked at that bar's worst price at the same time
  (longs at the low, shorts at the high). If equity falls to 2% of position value, the account is counted
  as fully lost. This is deliberately pessimistic.
- Leverage: total position value may exceed equity, up to a cap set by the aggressiveness level.
- Costs per side: 0.05% taker fee + half of a 0.02% spread + 0.05% slippage = 0.11%.

## Data

Binance USDT-margined perpetuals, public candles and funding (no API key), same ten coins as T2.
This is a data source, not a recommendation of a place to trade. The coins were chosen from those that are
large today, so results carry survivorship bias.

## Settings

- Aggressiveness 1-10 changes size only: volatility target, leverage cap, per-coin cap, kill switch.
  Level 3 uses the spot bot's 20% volatility target.
- Time: candle size (1h, 4h, 1d), trend speed (fast, normal, slow), hours between decisions (1-168).
  All windows are defined in days, so changing the candle size does not change the trend length.
- Direction: both, long only, short only.

## Fixed trial grid (12 variants, all at aggressiveness 3, one decision per day)

Candle size {1d, 4h} x trend speed {fast, normal, slow} x direction {both, long only}.
**Primary variant, chosen in advance: 1d, normal, both.** The other eleven measure overfitting; the best of
them is not promoted.

Reported checks: PBO <= 0.05 across the 12 variants, DSR >= 0.95 counting every row in the trials log,
return still positive at twice the costs, no liquidation, largest single-year share of profit <= 0.60.

After the grid, aggressiveness 1, 5, 7 and 10 are run on the primary variant to show the risk trade-off.
These runs, and every backtest started from the settings page, are also logged as trials.

## Holdout

Research ends 2024-07-05. Data from 2024-07-06 is sealed for futures too, because the underlying prices are
the same as for spot. No futures backtest may run past that date. The paper account starts on the day it is
switched on and never simulates earlier profit or loss.
