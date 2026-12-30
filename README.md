# quant-bot: Engine 1 (paper-first, formula-only trend following)

This is a research and paper-trading system implementing `docs/DEVELOPER-AGENT-PLAN.md` (v2). Every trading decision comes from a formula in plan Sections 3–4. **Live trading is hard-disabled in this build** (`execution/live_guard.py`). No real capital is used.

## Setup and run

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv numpy pandas scipy pyyaml ccxt pytest hypothesis
.venv\Scripts\python -m pytest            # 66 tests
$env:PYTHONPATH="src"; .venv\Scripts\python -m quantbot.research   # Phase 4 run -> runs/<timestamp>/report.md
```

`research` downloads public daily bars from the venue in `configs/engine1_default.yaml` (Bitstamp; read-only, no keys) and caches them in `data/bars.sqlite`. It logs every trial to the hash-chained `data/trials_log.csv` and writes signed gate reports. The final holdout is read only if G1 and G2 pass, and only once per dataset (`data/holdout_access.json`).

## Traceability (plan section → module → tests)

| Plan | Module | Tests |
|---|---|---|
| 3.1 data rules 1–10 | `data/cleaning.py`, `data/universe.py`, `data/sources_ccxt.py`, `data/storage.py` | `tests/unit/test_data.py` |
| 3.2 EWMA, Rogers–Satchell, floor, Wilder ATR | `math_core/volatility.py` | `test_math_core.py`, `test_engine1.py` |
| 3.3 TSMOM, overlay, hysteresis | `strategies/tsmom.py`, `strategies/xsec.py`, `portfolio/sizing.py` | lookahead-invariance (incl. hypothesis), scale, time-shift, bounds |
| 3.4 regime Option A | `strategies/regime.py` | via engine tests |
| 3.5 sizing, caps, Kelly cap, port-vol | `portfolio/sizing.py` | no-leverage property test, Kelly, port-vol |
| 3.6 band (v2 sign fix) | `portfolio/rebalance.py` | `test_band_moves_to_nearest_edge` |
| 3.7 R1–R8 | `risk/limits.py`, `backtest/engine.py` | kill switch, stale asset, risk functions |
| 3.8 costs | `backtest/costs.py` | cost monotonicity, cash/fee conservation |
| 4.1 metrics + benchmarks | `validation/metrics.py`, `backtest/runner.py` | metrics, benchmark run |
| 4.2–4.3 PSR, DSR, MinTRL, haircut, trials log | `validation/psr_dsr.py`, `validation/trials_log.py` | DSR and Harvey–Liu paper fixtures, append-only chain |
| 4.3 PBO (CSCV) | `validation/pbo.py` | noise ≈ 0.5, real edge ≈ 0 |
| 4.4 walk-forward, bootstrap | `validation/walkforward.py`, `validation/bootstrap.py` | embargo, no overlap, determinism |
| 4.6 gates + holdout guard | `validation/gates.py` | signatures, PBO gating, holdout once |
| 5.4 state machine, idempotency, lock | `execution/state_machine.py`, `execution/paper_internal.py` | `tests/integration/test_execution.py` |
| 5.6 live guard | `execution/live_guard.py` | blocks even with all approvals present |
| Phase 4 pipeline | `research.py` | end-to-end run on real data |
| Phase 5 paper cycle | `paper_runner.py` (shares the backtester's decision code via `plan_last`) | `tests/integration/test_paper_runner.py` |

## Daily paper run and dashboard

- **Schedule:** `setup_schedule.ps1` registers the Windows task "QuantBot Paper Cycle". It runs `run_paper.ps1` daily at 08:20 local (00:20 UTC) and writes output to `logs/paper.log`.
- **Dashboard:** `$env:PYTHONPATH="src"; .venv\Scripts\python -m quantbot.dashboard` serves http://127.0.0.1:8050, on this machine only.
  - It shows the paper account, today's signals, the research-period backtests and the gates.
  - It places no orders. The spot page is read-only; the futures page can save the futures bot's paper settings.
  - Research series stop at 2024-07-05, so the holdout stays sealed.

## Futures bot (paper only)

Same trend signal on ten perpetual futures, long and short, with funding and liquidation modelled. It is separate from the spot bot. It has **not** passed validation: see `docs/F1_FUTURES_RUN.md` and `docs/PREREG_F1_futures.md`.

- **Settings:** `configs/futures.yaml`, or http://127.0.0.1:8050/futures while the dashboard is running. Aggressiveness (1-10), candle size, trend speed, hours between decisions, direction.
- **Backtest:** `.venv\Scripts\python -m quantbot.futures backtest --aggressiveness 5 --timeframe 4h`. Stops at 2024-07-05 and is logged as a trial.
- **One paper run:** `.venv\Scripts\python -m quantbot.futures paper`. Repeating a run on the same candle does not trade again.
- **Schedule:** `setup_futures_schedule.ps1` registers an hourly paper run without a visible window. Log: `logs/futures_paper.log`.
- **Missed runs:** funding and liquidation are applied for the missed time, then one decision is made at the current price.
- **After the kill switch or a liquidation** the account stays flat. To start again, rename `runs/futures_paper`.
- **Code:** `src/quantbot/futures/`. The backtest and the paper account share one engine. There is no order-sending code.

## Self-improving lab (paper only)

Once a week the lab changes one setting of each strategy, tests the result on old data against a bar that rises with every try, and lets survivors duel their parent on live paper prices. A clear winner replaces its parent and becomes the base for the next change. The checks, costs, risk and sealed data are fixed in code. Rules: `docs/PREREG_E1_evolution.md`.

- Runs from `run_lab.ps1`. By hand: `.venv\Scripts\python -m quantbot.lab evolve` (does nothing if this week is done).
- State: `runs/lab_paper/evolve.sqlite`. Each test adds a row to `data/trials_log.csv`, so commit that file from time to time.

## Strategy lab (paper only)

Four simple hourly strategies and a random control compete with 10,000 USD of simulated money each, at most 20 new trades a day in total. Rules: `docs/PREREG_L1_lab.md`. No strategy passed on old data: `docs/L1_LAB_RUN.md`.

- **One cycle:** `.venv\Scripts\python -m quantbot.lab paper`. **Schedule:** `setup_lab_schedule.ps1` (hourly, no window). Log: `logs/lab.log`.
- **Journal and weekly review:** http://127.0.0.1:8050/lab while the dashboard is running. Sizes change only after 200 closed trades.
- **Missed hours:** open trades are settled from the candles; new trades are opened only within 30 minutes of a candle's close.

## Online dashboard (Vercel)

`setup_online_dashboard.ps1` signs in to your own Vercel account, creates the site from `site/` and walks you through locking it to your login. After that, `run_lab.ps1` refreshes it every hour. The publisher uploads nothing unless it confirms that an anonymous visitor is turned away. The bots run on this PC, not on Vercel, so the page stops updating while the PC is off.

## Not built yet

- Alpaca paper adapter is built and tested against a fake; it has not been run with real paper keys.
- No scheduler: the paper cycle runs once per manual invocation (run it daily after 00:00 UTC).
- HMM regime (Option B).
- Engine 2.
