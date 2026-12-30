# E1: the self-improving lab

Written 30 December 2026, before the engine was built or any challenger was tested. Approved by the owner ("Build it").
Paper money only.

## The loop

1. **Propose.** Once per ISO week, one challenger per strategy family (breakout, follow, funding, strength). It is the
   family's current champion with exactly one setting moved one step on the fixed grid below. The choice among untested
   neighbours is a hash of the week and family, so it is reproducible and nobody picks it. Nothing is tested twice.
   A family with a challenger already competing waits.
2. **Screen.** The challenger is backtested on the research period only (to 2024-07-05). It must pass all five checks:
   1. mean R after costs > 0 and day-clustered t at or above the rising bar (below);
   2. mean R above the 95th percentile of 500 random players with the same exits, trading as often on the same days;
   3. mean R > 0 in both halves;
   4. mean R > 0 with costs 50% higher;
   5. mean R above its parent's on the same data.
3. **Compete.** A survivor trades simulated money on live prices in a separate test book, beside a fresh copy of its
   parent. Both always risk the standard 0.25%. These trades do not count toward the main lab's 20 a day.
4. **Decide, once.** At the first weekly check where both have at least 200 closed trades: promote if the challenger's
   mean R is positive and its lead over the parent has a day-clustered t of at least max(2, z(0.025 / k)), where k is the
   number of challengers that ever reached this stage. Otherwise it is dropped. One look only, so a lucky week cannot
   be waited for. After 52 weeks without 200 trades each, it is dropped.
5. **Repeat.** A promoted challenger replaces its parent in the main lab under its own name with standard size, and
   becomes the parent of later challengers.

## The rising bar

t must be at least z(0.025 / n), where n is every distinct lab strategy ever tried on this data, read from the
hash-chained trials log (7 before this engine: L1 to L3, without the random control) and including the current batch.
Examples: n = 11 -> 2.84, n = 50 -> 3.29. If the log's chain is broken, the engine refuses to run.

## Settings it may change (start value in bold)

| Setting | Steps |
|---|---|
| Breakout: range length, hours | 24, 36, **48**, 72, 96 |
| Breakout: how tight the range must be (quantile of its own 30 days) | 0.3, 0.4, **0.5**, 0.6, 0.7 |
| Follow: length of the move, hours | 2, 3, **4**, 6, 8 |
| Follow: size of the move, multiples of normal | 2, 2.5, **3**, 3.5, 4 |
| Funding: how extreme versus its own 90 days | 0.90, 0.925, **0.95**, 0.975 |
| Funding: minimum rate to short | 0.0001, 0.0002, **0.0003**, 0.0005 |
| Strength: ranking period, days | 3, 5, **7**, 10, 14 |
| Strength: coins on each side | 1, **2** |
| All: stop, in D | 0.5, 0.75, **1.0**, 1.5, 2.0 |
| All: target, in D | 1.0, **1.5**, 2.0, 3.0 |
| All: time limit, hours | 12, **24**, 48 |

## What it can never change

The checks, the bar, costs, risk per trade, trade ceilings, the sealed data, the trials log's history and the paper-only
restriction. It does not edit code and no language model proposes, picks or judges anything. Settings outside the grid
are rejected when loaded.

## Expectation

The best strategy so far reached t = 0.71 and the bar starts at 2.84, so most or all challengers should fail the screen.
From the starting champions there are 39 one-step neighbours, about ten weeks of proposals. If none survives, the engine
stops proposing and says so. That is a valid result, not a fault; widening the grid needs a new, dated amendment.
