# RUNBOOK: Engine 1 paper operations

**Scope:** paper trading only. Live trading is not compiled into this build (`execution/live_guard.py`). Paper trading on the internal broker started before G3 by explicit decision (Gabriel, 18 Dec 2026; plan 6.2). It is a forward test, not a gate. Uses `configs/engine1_t2_coinbase.yaml`; state in `runs/paper/`; the replay never starts before `runs/paper/paper_start.txt`.

## Daily cycle (after the 00:00 UTC daily close, i.e. 08:00 Manila)

```powershell
$env:PYTHONPATH="src"; .venv\Scripts\python -m quantbot.paper_runner --broker internal
```

Each cycle:
1. Takes the single-instance lock `runs/paper.lock`. If another runner holds it, the cycle exits.
2. Walks the persisted state machine: DATA_READY → SIGNAL_COMPUTED → TARGETS_COMPUTED → RISK_CHECKED → ORDERS_PLANNED → ORDERS_SUBMITTED → FILLS_RECONCILED → SNAPSHOT_SAVED.
3. Builds orders with deterministic `client_order_id`s, so a crashed and restarted cycle never duplicates an order.
4. Captures order-book spreads into `data/spreads.sqlite` (input for G4's "realized costs ≤ 1.5× modeled").

The scheduling (Windows Task Scheduler or cron) is deliberately **not** set up by the code. The owner creates it.

## Halts

| Trigger | Rule | What the runner does | How to resume |
|---|---|---|---|
| Drawdown ≥ 30% | R4 | Flattens to cash, state = HALTED | Owner investigates, then `manual_reset` |
| ≥ 3 consecutive API errors, unknown rejection, or reconciliation mismatch | R6 | No orders, state = HALTED | Reconcile broker vs. internal positions by hand, then `manual_reset` |
| Last bar older than 2 intervals, or invalid data on a held asset | R5 | Blocks new orders and keeps positions | Clears automatically when fresh, valid data arrives |
| Daily loss > limit | R2 | No new buys this cycle | Clears automatically next cycle |

Manual reset (owner only):

```powershell
$env:PYTHONPATH="src"; .venv\Scripts\python -c "from quantbot.execution.state_machine import StateMachine; StateMachine('runs/paper_state.sqlite').manual_reset('Gabriel')"
```

## Secrets

- Alpaca paper keys go only in `.env` (gitignored) or environment variables: `ALPACA_PAPER_API_KEY`, `ALPACA_PAPER_API_SECRET`.
- Keys must have **no withdrawal permission**.
- Logs redact any environment value whose name contains KEY, SECRET, TOKEN, PASSWORD or PASSPHRASE.

## Evidence to keep for G4

Keep the following for 60–90 calendar days:
- `runs/paper_state.sqlite` (state log)
- `data/spreads.sqlite`
- daily snapshots
- a parallel backtest replay over the same dates, to measure tracking error
