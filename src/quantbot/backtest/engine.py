"""Event-driven backtester: decision at the close of bar t, fill at the open of bar t+1.

Bar loop for t = 0..n-2:
  1. Mark to market at close_t; update risk state (R4, R2, R3, R1).
  2. Signal (with hysteresis) -> sizing -> risk multipliers -> band -> planned weights.
  3. Execute at P_ref = open_{t+1} (or close_{t+1} in the delayed-execution stress) with costs.
The final bar is marked but never traded. Every quantity that enters a decision at t is a
row-t value of causal inputs, so no future data reaches a decision.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..portfolio.rebalance import band_rebalance, band_width
from ..portfolio.sizing import apply_hysteresis, select_top, target_weights
from ..risk.limits import (RiskParams, drawdown, r1_trailing_stop, r2_daily_loss_limit,
                           r2_triggered, r3_multiplier, r4_kill, r7_exposure_ok, r8_order_ok)
from ..math_core.volatility import lambda_from_halflife
from ..strategies.panel import Panel
from .costs import CostModel


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    weights: pd.DataFrame           # post-trade weights marked at close
    turnover: pd.Series             # one-way traded notional / equity, per bar
    exposure: pd.Series
    fees: pd.Series
    slippage: pd.Series
    market_pnl: pd.Series
    trades: pd.DataFrame
    risk_events: pd.DataFrame
    halted_at: pd.Timestamp | None = None
    meta: dict = field(default_factory=dict)


class Backtester:
    def __init__(self, cfg: dict, A: int, costs: CostModel | None = None):
        self.cfg = cfg
        self.A = A
        self.costs = costs or CostModel.from_cfg(cfg)
        self.risk = RiskParams.from_cfg(cfg)

    def run(
        self,
        panel: Panel,
        scores: pd.DataFrame,
        sigma_ann: pd.DataFrame,
        regime: pd.Series,
        atr: pd.DataFrame,
        log_ret: pd.DataFrame,
        start: int = 0,
        end: int | None = None,
        use_hysteresis: bool = True,
        use_r1: bool = True,
        max_positions: int | None = None,
        plan_last: bool = False,
    ) -> BacktestResult:
        """plan_last=True: at the final bar, compute the decision (planned weights) exactly as
        on every other bar but do not execute it. The paper runner uses this so that paper and
        backtest share ONE decision implementation."""
        cfg, costs, rp = self.cfg, self.costs, self.risk
        sz, rb, bt = cfg["sizing"], cfg["rebalance"], cfg["backtest"]
        syms = panel.symbols
        N = len(syms)
        idx = panel.index
        end = len(idx) if end is None else end

        close = panel.close.ffill().to_numpy(float)
        ref_px = (panel.open if bt.get("fill", "open") == "open" else panel.close).to_numpy(float)
        tradable = panel.tradable.to_numpy(bool) & np.isfinite(panel.close.to_numpy(float))
        filled = panel.is_filled.to_numpy(bool)
        eligible = panel.eligible.to_numpy(bool)
        S = scores.reindex(index=idx, columns=syms).to_numpy(float)
        sig = sigma_ann.reindex(index=idx, columns=syms).to_numpy(float)
        reg = regime.reindex(idx).fillna(1.0).to_numpy(float)
        atr_v = atr.reindex(index=idx, columns=syms).to_numpy(float)
        lr = log_ret.reindex(index=idx, columns=syms).to_numpy(float)

        delta = band_width(costs.c_side, rb["delta_min"], rb["k_delta"])
        l_day = r2_daily_loss_limit(sz["sigma_target"], self.A, rp)
        lam_cov = lambda_from_halflife(sz["cov_halflife"])
        rng = np.random.default_rng(int(bt.get("seed", 0)))
        miss_p = float(bt.get("missed_rebalance_frac", 0.0))
        min_notional = float(rb["min_notional"])

        cash = float(bt["initial_equity"])
        q = np.zeros(N)
        peak_close = np.full(N, np.nan)
        cov = np.zeros((N, N))
        cov_n = 0
        peak_eq = cash
        prev_eq = cash
        prev_risk_mult = 1.0
        halted_at = None
        planned = None

        n_out = end - start
        eq_hist = np.full(n_out, np.nan)
        w_hist = np.zeros((n_out, N))
        to_hist = np.zeros(n_out)
        fee_hist = np.zeros(n_out)
        slip_hist = np.zeros(n_out)
        mkt_hist = np.zeros(n_out)
        trades: list[dict] = []
        events: list[dict] = []

        def px_at(arr, t):
            p = arr[t].copy()
            bad = ~np.isfinite(p)
            p[bad] = close[t][bad] if t < len(close) else np.nan
            return np.nan_to_num(p, nan=0.0)

        for k, t in enumerate(range(start, end)):
            pc = np.nan_to_num(close[t], nan=0.0)
            equity = cash + float(q @ pc)
            eq_hist[k] = equity
            w_cur = q * pc / equity if equity > 0 else np.zeros(N)
            w_hist[k] = w_cur

            # EWMA covariance of daily log returns (for the portfolio-vol check).
            r_t = np.nan_to_num(lr[t], nan=0.0)
            cov = lam_cov * cov + (1 - lam_cov) * np.outer(r_t, r_t)
            cov_n += 1

            last = t == end - 1 or t + 1 >= len(idx)
            if last and not plan_last:
                break

            # ---- risk state at close t
            peak_eq = max(peak_eq, equity)
            dd = drawdown(equity, peak_eq)
            if halted_at is None and r4_kill(dd, rp):
                halted_at = idx[t]
                events.append({"time": idx[t], "rule": "R4", "value": dd, "threshold": rp.dd_max,
                               "action": "flatten and halt; manual restart only"})
            no_new_buys = r2_triggered(equity, prev_eq, l_day)
            if no_new_buys:
                events.append({"time": idx[t], "rule": "R2", "value": 1 - equity / prev_eq,
                               "threshold": l_day, "action": "no new buys this bar"})
            g = r3_multiplier(dd, rp)
            prev_eq = equity

            held = q > 0
            stop = np.zeros(N, bool)
            for i in range(N):
                if held[i]:
                    peak_close[i] = close[t, i] if not np.isfinite(peak_close[i]) else max(peak_close[i], close[t, i])
                    if use_r1 and r1_trailing_stop(close[t, i], peak_close[i], atr_v[t, i], rp.k_stop):
                        stop[i] = True
                        events.append({"time": idx[t], "rule": "R1", "value": close[t, i],
                                       "threshold": peak_close[i] - rp.k_stop * atr_v[t, i],
                                       "action": f"exit {syms[i]}"})
                else:
                    peak_close[i] = np.nan

            # ---- targets
            score_t = np.where(eligible[t], S[t], np.nan)
            s = apply_hysteresis(score_t, held, cfg["signal"]["s_entry"]) if use_hysteresis \
                else np.where(np.isfinite(score_t), np.maximum(score_t, 0.0), 0.0)
            s[stop] = 0.0
            s = select_top(s, int(max_positions or sz["max_positions"]), syms)
            cov_ann = cov * self.A if cov_n >= 30 else None
            w_tgt = target_weights(s, sig[t], reg[t], sz["sigma_target"], sz["w_max"],
                                   sz.get("kelly_c", 0.25), sz.get("kappa"), cov_ann,
                                   sz.get("port_vol_tolerance", 1.25))
            w_tgt = w_tgt * g
            risk_mult = reg[t] * g
            if halted_at is not None:
                w_tgt[:] = 0.0
                risk_mult = 0.0
            risk_reduction = (risk_mult < prev_risk_mult - 1e-12) or no_new_buys  # R2 counts (3.6)
            prev_risk_mult = risk_mult

            w_new = band_rebalance(w_tgt, w_cur, delta, risk_reduction)
            # Stale / untradable assets (R5): keep existing position, no orders.
            stale = ~tradable[t] if last else (~tradable[t] | ~np.isfinite(ref_px[t + 1]) | filled[t + 1])
            w_new[stale] = w_cur[stale]
            if no_new_buys:
                w_new = np.minimum(w_new, w_cur)
            if miss_p > 0 and halted_at is None and rng.random() < miss_p:
                w_new = w_cur.copy()
            if last:  # plan_last: hand the decision back, execute nothing
                planned = {"decision_time": idx[t], "w_cur": dict(zip(syms, w_cur)),
                           "w_target": dict(zip(syms, w_tgt)), "w_planned": dict(zip(syms, w_new)),
                           "halted": halted_at is not None, "equity": equity}
                break

            # ---- execute at t+1 reference price
            pref = px_at(ref_px, t + 1)
            e_ref = cash + float(q @ pref)
            q_before = q.copy()
            fees_t = slip_t = traded = 0.0
            orders = []
            for i in range(N):
                if abs(w_new[i] - w_cur[i]) < 1e-12 or pref[i] <= 0:
                    continue
                if w_new[i] == 0.0:
                    dq = -q[i]
                else:
                    dq = (w_new[i] * e_ref - q[i] * pref[i]) / pref[i]
                notional = dq * pref[i]
                if abs(notional) < min_notional and w_new[i] != 0.0:
                    continue
                # R8 guards against oversized NEW risk; exits and reductions are never blocked.
                if dq > 0 and not r8_order_ok(notional, e_ref, rp):
                    events.append({"time": idx[t], "rule": "R8", "value": notional,
                                   "threshold": rp.max_order_frac * e_ref, "action": f"reject {syms[i]}"})
                    continue
                orders.append((i, dq))
            # sells first, then buys scaled to available cash
            for i, dq in [o for o in orders if o[1] < 0]:
                pf = costs.fill_price(pref[i], -1)
                fee = costs.fee_amount(dq, pf)
                cash += -dq * pf - fee
                q[i] += dq
                if q[i] < 1e-12:
                    q[i] = 0.0
                fees_t += fee
                slip_t += -dq * (pref[i] - pf)
                traded += -dq * pref[i]
                trades.append({"decision_time": idx[t], "fill_time": idx[t + 1], "symbol": syms[i],
                               "side": "sell", "qty": -dq, "ref_price": pref[i], "fill_price": pf, "fee": fee})
            buys = [o for o in orders if o[1] > 0]
            need = sum(dq * costs.fill_price(pref[i], 1) * (1 + costs.fee) for i, dq in buys)
            scale = min(1.0, cash / need) if need > 0 else 1.0
            for i, dq in buys:
                dq *= scale
                pf = costs.fill_price(pref[i], 1)
                fee = costs.fee_amount(dq, pf)
                cash -= dq * pf + fee
                q[i] += dq
                fees_t += fee
                slip_t += dq * (pf - pref[i])
                traded += dq * pref[i]
                trades.append({"decision_time": idx[t], "fill_time": idx[t + 1], "symbol": syms[i],
                               "side": "buy", "qty": dq, "ref_price": pref[i], "fill_price": pf, "fee": fee})
            if cash < -1e-6:
                raise AssertionError("negative cash: leverage invariant violated")
            cash = max(cash, 0.0)

            # R7 invariant after trading (at reference prices)
            e_after = cash + float(q @ pref)
            if not r7_exposure_ok(list(q * pref / e_after)) or (q < 0).any():
                raise AssertionError("R7 exposure invariant violated")

            pc_next = np.nan_to_num(close[t + 1], nan=0.0)
            mkt = float(q_before @ (pref - pc)) + float(q @ (pc_next - pref))
            if k + 1 < n_out:
                to_hist[k + 1] = traded / e_ref if e_ref > 0 else 0.0
                fee_hist[k + 1] = fees_t
                slip_hist[k + 1] = slip_t
                mkt_hist[k + 1] = mkt

        out_idx = idx[start:end]
        equity = pd.Series(eq_hist, index=out_idx, name="equity")
        weights = pd.DataFrame(w_hist, index=out_idx, columns=syms)
        return BacktestResult(
            equity=equity,
            returns=equity.pct_change().iloc[1:].rename("ret"),
            weights=weights,
            turnover=pd.Series(to_hist, index=out_idx, name="turnover"),
            exposure=weights.sum(axis=1).rename("exposure"),
            fees=pd.Series(fee_hist, index=out_idx, name="fees"),
            slippage=pd.Series(slip_hist, index=out_idx, name="slippage"),
            market_pnl=pd.Series(mkt_hist, index=out_idx, name="market_pnl"),
            trades=pd.DataFrame(trades),
            risk_events=pd.DataFrame(events),
            halted_at=halted_at,
            meta={"delta": delta, "l_day": l_day, "c_side": costs.c_side, "planned": planned},
        )
