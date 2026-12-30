# Trial set L1: the strategy lab

Written 30 December 2026, before any lab backtest was run. Owner request: trade more often, journal every trade,
review what worked and learn from it. Paper money only.

## Common rules

- Ten Binance USDT perpetuals (as in F1), 1-hour candles. Decide at a candle's close, enter at the next open.
- Volatility: 1-hour EWMA volatility (72-hour half-life) x sqrt(24) = one day's typical move, "D".
- Every player uses the same exits: stop at 1.0 D, target at 1.5 D, otherwise close after 24 hours.
  If stop and target are both touched in one candle, the stop counts. A gap through the stop fills at the open.
- Results are measured in R: net profit divided by the stop distance. Costs are 0.11% per side plus actual funding.
- Each player has its own 10,000 USD book and risks 0.25% of it per trade.
- At most 4 new trades per player per UTC day (20 in total), one open position per coin per player.
  If more signals appear at once, the strongest are taken. This is a ceiling, not a target.
- A coin needs 90 days of history and a median daily volume of at least 10 million USD.

## Players (all parameters fixed here; one variant each)

1. **Breakout.** The close is beyond the previous 48 hours' high or low, and that 48-hour range (relative to
   price and D) is below its own 30-day median. Trade in the direction of the break.
2. **Snapback.** The 4-hour move exceeds 3 times its expected size (hourly volatility x 2). Trade against it.
3. **Funding.** At a funding settlement: rate at or above 0.03% and its 90-day 95th percentile -> short;
   rate below zero and at or below its 90-day 5th percentile -> long.
4. **Relative strength.** Once a day at 00:00 UTC, rank coins by 7-day return divided by D.
   Long the top two, short the bottom two.
5. **Random (control).** Random coin, side and hour, 4 trades a day.

## Survival test on the research period (to 2024-07-05)

A player survives only if all four hold:

1. mean R after costs > 0 with a day-clustered t-statistic of at least 2.24 (5% two-sided, corrected for four players);
2. mean R above the 95th percentile of 500 random players that make the same number of trades on the same days;
3. mean R > 0 in both halves of the period;
4. mean R > 0 with costs 50% higher.

All five runs are logged as trials. Data from 2024-07-06 stays sealed: the lab may not be backtested on it.

## Learning rules for the paper lab

- The weekly review reports every player and says plainly when there is too little data.
- Position size changes only after a player has at least 200 closed paper trades: t >= 2 -> 1.5x, t <= -1 -> 0.5x,
  t <= -2 -> stopped. Random always stays at 1x.
- A changed rule is a new player with a new name running beside the old one. It is logged as a trial and replaces
  the old one only after 200 trades and a better mean R with t >= 2 on the difference.
- No language model picks trades or predicts prices.

---

# Amendment L2 (30 December 2026, after seeing the L1 results)

**L1 outcome: no player survived.** Before costs, snapback lost 0.071R per trade, which suggests the opposite trade.

- New player **follow**: identical to snapback with the side reversed. It is a hypothesis taken from the L1 data, so
  its result on that same data is not evidence. It gets one logged run there, for reference. Only new paper trades count.
- Paper roster: breakout, follow, funding, strength, random. Snapback is retired. The ceiling stays at 20 trades a day.
- The paper lab runs although no player passed: it is a no-money experiment to collect new data, not a promotion.

---

# Amendment L3: RSI (30 December 2026, written before any RSI backtest was run)

Owner request: add RSI. Relative Strength Index, Wilder's formula, 14 hourly candles, levels 30 and 70. These are the
textbook settings; no other value is tried. Common rules, exits, costs and data period are those of L1.

- **rsi_reversal:** long when RSI crosses back above 30, short when it crosses back below 70. If several coins signal
  at once, the one whose RSI was furthest from 50 one candle earlier goes first.
- **rsi_trend:** long when RSI crosses above 70, short when it crosses below 30. RSI furthest from 50 goes first.

Survival needs the same four checks as L1, with a stricter t-statistic: at least 2.69 instead of 2.24 (5% two-sided,
corrected for the seven strategies tried in L1 to L3). Both runs are logged as trials.

Expectation: rsi_reversal is close in spirit to snapback, which lost money before costs, so it will probably fail.
The paper roster does not change unless a variant survives or the owner decides otherwise.
