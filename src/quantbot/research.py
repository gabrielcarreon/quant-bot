"""Phase 4 research pipeline (pre-registered). Run: python -m quantbot.research [--refresh]

Steps: data -> clean -> panel -> pre-registered split -> default + pre-registered variants on the
RESEARCH period only -> trials log -> walk-forward OOS -> DSR / PBO / haircut / MinTRL ->
cost stress -> G1, G2. The holdout is read only if G2 passes, through HoldoutGuard (once).
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from .backtest.costs import CostModel
from .backtest.runner import exposure_timing_decomposition, report, run_engine1, yearly_breakdown
from .config import ROOT, config_hash, load_config
from .data.cleaning import CleaningParams, clean_bars
from .data.sources_ccxt import fetch_ohlcv_history
from .data.storage import data_hash, list_symbols, load_bars, save_bars
from .math_core.returns import simple_returns
from .math_core.volatility import annualization_factor
from .strategies.panel import build_panel
from .validation.gates import HoldoutGuard, evaluate_g1, evaluate_g2, evaluate_g3
from .validation.metrics import max_drawdown, sharpe_per_bar, summarize
from .validation.pbo import pbo_cscv
from .validation.psr_dsr import dsr, haircut_sharpe, min_track_record_length, psr_from_returns
from .validation.trials_log import TrialsLog
from .validation.walkforward import walk_forward_folds

DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"

# Pre-registered variant grid (12 trials incl. the default). Fixed BEFORE any OOS look.
VARIANT_GRID = {
    "volatility.halflife": [20, 30, 60],
    "signal.s_entry": [0.05, 0.10],
    "signal.horizons": [[14, 28, 56, 112, 224], [14, 28, 56, 112]],
}


def set_path(cfg: dict, path: str, value) -> dict:
    out = copy.deepcopy(cfg)
    d = out
    keys = path.split(".")
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value
    return out


def variants(cfg: dict) -> list[dict]:
    keys = list(VARIANT_GRID)
    out = []
    for combo in itertools.product(*(VARIANT_GRID[k] for k in keys)):
        c = cfg
        for k, v in zip(keys, combo):
            c = set_path(c, k, v)
        out.append(c)
    return out


def load_data(cfg: dict, refresh: bool) -> dict[str, pd.DataFrame]:
    db = DATA_DIR / "bars.sqlite"
    venue, tf = cfg["data"]["venue"], cfg["timeframe"]
    have = set(list_symbols(db, venue, tf)) if db.exists() else set()
    raw = {}
    for sym in cfg["data"]["symbols"]:
        if refresh or sym not in have:
            try:
                df = fetch_ohlcv_history(venue, sym, tf, since=cfg["data"]["since"],
                                         limit=int(cfg["data"].get("page_limit", 1000)))
            except Exception as exc:  # symbol not listed on venue, network error, ...
                print(f"  skip {sym}: {type(exc).__name__}: {exc}"[:160])
                continue
            if len(df) == 0:
                print(f"  skip {sym}: no data")
                continue
            save_bars(db, venue, sym, tf, df)
        raw[sym] = load_bars(db, venue, sym, tf)
    return raw


def pnl_shares(res, panel) -> tuple[float, float]:
    """Max share of total PnL from one calendar year and from one asset."""
    eq = res.equity
    total = eq.iloc[-1] - eq.iloc[0]
    if total <= 0:
        return float("inf"), float("inf")
    by_year = eq.diff().groupby(eq.index.year).sum()
    R = simple_returns(panel.close).reindex(eq.index).fillna(0.0)
    w_prev = res.weights.shift(1).fillna(0.0)
    asset_pnl = (w_prev * R).mul(eq.shift(1), axis=0).sum()
    return float(by_year.max() / total), float(asset_pnl.max() / max(asset_pnl.sum(), 1e-12))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    A = annualization_factor(cfg["market"], cfg["timeframe"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/7 data")
    raw = load_data(cfg, args.refresh)
    cp = CleaningParams(**cfg["cleaning"])
    cleaned, dq = {}, {}
    for s, df in raw.items():
        cleaned[s], rep = clean_bars(df, s, cp)
        dq[s] = rep.as_dict()
    l_min = max(cfg["signal"]["horizons"]) + cfg["universe"]["warmup"]
    panel = build_panel(cleaned, cfg["universe"]["v_min_quote"], l_min, cfg["universe"]["vol_window"])
    dhash = data_hash(cleaned)

    print("2/7 pre-registered split")
    first = int(np.argmax(panel.eligible.any(axis=1).to_numpy()))
    n_usable = len(panel.index) - first
    # The holdout start is a FROZEN calendar date (review #1): a data refresh can never move
    # research data into the sealed window. Decision 18 Dec 2026: research ends 2024-07-05.
    holdout_ts = pd.Timestamp(cfg["validation"]["holdout_start"], tz="UTC")
    hold_start = int(panel.index.searchsorted(holdout_ts))
    if hold_start - first < 2 * cfg["validation"]["train_len"]:
        raise RuntimeError("research period too short for walk-forward before the frozen holdout")
    # No research/holdout embargo (review #6): Engine 1 has no labels and every feature is causal,
    # so no research-period decision can see holdout data. The walk-forward embargo still applies.
    embargo = max(cfg["signal"]["horizons"])
    research_end = hold_start - 1
    window_id = f"{cfg['data']['venue']}|{cfg['timeframe']}|holdout>={holdout_ts.date()}"
    research_panel = panel.truncate(panel.index[research_end])

    print("3/7 default + variants on research period")
    log = TrialsLog(DATA_DIR / "trials_log.csv")
    chash = "code:" + code_hash()[:16]
    drange = f"{panel.index[0].date()}..{panel.index[research_end].date()}|data:{dhash[:12]}"
    runs = {}
    base_run = run_engine1(research_panel, cfg)
    s0 = base_run.strategy.returns.index[0]
    for v in variants(cfg):
        h = config_hash(v)
        r = base_run if h == config_hash(cfg) else run_engine1(research_panel, v, benchmarks=False)
        ret = r.strategy.returns
        runs[h] = (v, r)
        # A trial = (config, dataset incl. data hash, code version). Re-running identical inputs
        # does not add a row; any data refresh or result-changing code change does (review #3).
        already = any(row["config_hash"] == h and row["dataset_range"] == drange
                      and row["git_commit"] == chash for row in log.rows())
        if not already:
            log.append(config_hash=h, params={k: _get(v, k) for k in VARIANT_GRID},
                       dataset_range=drange, sharpe_per_bar=sharpe_per_bar(ret.to_numpy()),
                       n_obs=len(ret), git_commit=chash, note="engine1 research variant")
    # Gates use the RAW count of every Engine 1 row ever logged (plan 4.3: conservative).
    n_trials = log.n_trials()

    print("4/7 walk-forward OOS")
    ret = base_run.strategy.returns
    folds = walk_forward_folds(len(ret), cfg["validation"]["train_len"], cfg["validation"]["test_len"],
                               embargo, cfg["validation"]["scheme"])
    oos_idx = np.concatenate([np.arange(f.test_start, f.test_end + 1) for f in folds]) if folds else np.array([], int)
    oos = ret.iloc[oos_idx]
    is_ann = [((1 + ret.iloc[f.train_start:f.train_end + 1]).prod()) ** (A / (f.train_end - f.train_start + 1)) - 1
              for f in folds]
    oos_ann = [((1 + ret.iloc[f.test_start:f.test_end + 1]).prod()) ** (A / (f.test_end - f.test_start + 1)) - 1
               for f in folds]
    wfe = float(np.mean(oos_ann) / np.mean(is_ann)) if folds and np.mean(is_ann) > 0 else float("nan")

    print("5/7 DSR / PBO / haircut / MinTRL")
    oos_mat = np.column_stack([r.strategy.returns.reindex(ret.index).fillna(0.0).to_numpy()[oos_idx]
                               for _, r in runs.values()])
    var_sr = float(np.var([sharpe_per_bar(oos_mat[:, j]) for j in range(oos_mat.shape[1])], ddof=1))
    x = oos.to_numpy()
    sr = sharpe_per_bar(x) if x.size > 2 else float("nan")
    sk = float(sps.skew(x)) if x.size > 3 else 0.0
    ku = float(sps.kurtosis(x, fisher=False)) if x.size > 3 else 3.0
    dsr_val = dsr(sr, x.size, var_sr, n_trials, sk, ku) if x.size > 2 else float("nan")
    S = cfg["validation"]["pbo_partitions"]
    pbo = pbo_cscv(oos_mat, S=S)["pbo"] if oos_mat.shape[0] >= 4 * S else None
    hc = haircut_sharpe(sr, x.size, n_trials, A) if x.size > 2 else {}
    mintrl = min_track_record_length(sr, 0.0, sk, ku) if x.size > 2 else float("inf")

    print("6/7 cost stress")
    base_costs = CostModel.from_cfg(cfg)
    stress = {}
    for name, c, over in [("1x", base_costs, {}), ("2x", base_costs.scaled(2), {}),
                          ("3x", base_costs.scaled(3), {}),
                          ("delayed_fill_close", base_costs, {"backtest.fill": "close"}),
                          ("missed_10pct", base_costs, {"backtest.missed_rebalance_frac": 0.10})]:
            c2 = cfg
            for k, v in over.items():
                c2 = set_path(c2, k, v)
            r = base_run if name == "1x" else run_engine1(research_panel, c2, costs=c, benchmarks=False)
            stress[name] = summarize(r.strategy.returns, A, r.strategy.turnover.iloc[1:], r.strategy.exposure)

    print("7/7 gates")
    tbl = report(base_run, A)
    yshare, ashare = pnl_shares(base_run.strategy, research_panel)
    g1 = evaluate_g1(dict(
        sharpe=tbl.loc["engine1", "sharpe"], sharpe_vt=tbl.loc["voltarget_bh", "sharpe"],
        mdd=tbl.loc["engine1", "max_drawdown"], mdd_vt=tbl.loc["voltarget_bh", "max_drawdown"],
        sharpe_null=tbl.loc["hist_mean_null", "sharpe"], sharpe_2x=stress["2x"]["sharpe"],
        max_year_pnl_share=yshare, max_asset_pnl_share=ashare, tradeoff_signed=False))
    r2x = run_engine1(research_panel, cfg, costs=base_costs.scaled(2), benchmarks=False)
    seg_2x = r2x.strategy.returns.reindex(ret.index).fillna(0.0).iloc[oos_idx]
    seg_ret_2x = float((1 + seg_2x).prod() - 1)  # review #11: walk-forward segments, not full period
    g2 = evaluate_g2(dict(
        oos_sharpe=sr * math.sqrt(A), wfe=wfe if np.isfinite(wfe) else -1.0, dsr=dsr_val,
        pbo=pbo, n_variants=oos_mat.shape[1], mintrl=mintrl, oos_len=int(x.size),
        oos_mdd=max_drawdown(x), ret_2x=seg_ret_2x, n_trials=n_trials,
        trial_budget=cfg["validation"]["trial_budget"]))
    g3 = None
    if g1.passed and g2.passed:
        HoldoutGuard(DATA_DIR / "holdout_access.json").request(window_id, config_hash(cfg), "G3 evaluation")
        # Fresh portfolio and risk state at the holdout start (review #14); features still use
        # all prior bars as causal warm-up.
        full = run_engine1(panel, cfg, start=hold_start, benchmarks=False)
        hr = full.strategy.returns
        g3 = evaluate_g3(dict(holdout_sharpe=summarize(hr, A)["sharpe"], holdout_mdd=max_drawdown(hr),
                              oos_mdd=max_drawdown(x), holdout_psr=psr_from_returns(hr.to_numpy())))

    decomp = exposure_timing_decomposition(base_run.strategy, base_run.benchmarks["equal_weight_bh"])
    pre = ret.loc[:"2020-12-31"]
    post = ret.loc["2021-01-01":]
    result = {
        "timestamp_utc": stamp, "config_hash": config_hash(cfg), "data_hash": dhash,
        "venue": cfg["data"]["venue"], "symbols": sorted(cleaned),
        "panel_range": [str(panel.index[0].date()), str(panel.index[-1].date())],
        "research_range": [str(s0.date()), str(panel.index[research_end].date())],
        "holdout_range": [str(panel.index[hold_start].date()), str(panel.index[-1].date())],
        "holdout_touched": g3 is not None, "holdout_window_id": window_id,
        "n_trials": n_trials, "n_folds": len(folds), "oos_bars": int(x.size),
        "oos": {"sharpe_ann": sr * math.sqrt(A), "skew": sk, "kurt_raw": ku, "dsr": dsr_val,
                "var_sr_trials": var_sr, "pbo": pbo, "mintrl_bars": mintrl, "wfe": wfe,
                "haircut": hc, "psr0": psr_from_returns(x) if x.size > 2 else None,
                "mdd": max_drawdown(x)},
        "subperiods": {"pre_2021": summarize(pre, A) if len(pre) > 30 else None,
                       "post_2021": summarize(post, A) if len(post) > 30 else None},
        "yearly_returns": {str(k): float(v) for k, v in yearly_breakdown(ret).items()},
        "exposure_timing": decomp,
        "stress": stress,
        "pnl_share": {"max_year": yshare, "max_asset": ashare},
        "risk_events": base_run.strategy.risk_events["rule"].value_counts().to_dict()
        if len(base_run.strategy.risk_events) else {},
        "data_quality": dq,
        "gates": {"G1": g1.signed(), "G2": g2.signed(), "G3": g3.signed() if g3 else None},
    }
    tbl.to_csv(out_dir / "metrics_research.csv")
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=_json))
    base_run.strategy.equity.to_csv(out_dir / "equity_engine1.csv")
    (out_dir / "report.md").write_text(render_md(result, tbl), encoding="utf-8")
    print(f"wrote {out_dir}")
    return result


def code_hash() -> str:
    """Hash of all source files, so result-changing code edits create new trial rows."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted((ROOT / "src" / "quantbot").rglob("*.py")):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _get(cfg, path):
    d = cfg
    for k in path.split("."):
        d = d[k]
    return d


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return str(o)


def _f(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def render_md(r: dict, tbl: pd.DataFrame) -> str:
    cols = ["cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar"]
    lines = [f"# Engine 1 research run {r['timestamp_utc']}", "",
             "**Status: research backtest only. Not a promise of future returns. No real capital.**", "",
             f"- Venue: {r['venue']}; symbols: {', '.join(r['symbols'])}",
             f"- Research period: {r['research_range'][0]} to {r['research_range'][1]}; "
             f"holdout {r['holdout_range'][0]} to {r['holdout_range'][1]} "
             f"({'TOUCHED' if r['holdout_touched'] else 'not touched'})",
             f"- Config hash `{r['config_hash'][:16]}`; data hash `{r['data_hash'][:16]}`; "
             f"trials logged for this dataset: {r['n_trials']}",
             "- Survivorship: static present-day symbol list, so results are an upper bound (plan 7).", "",
             "## Research-period metrics (net of modeled costs)", "",
             "| series | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, row in tbl.iterrows():
        lines.append(f"| {name} | " + " | ".join(_f(row.get(c)) for c in cols) + " |")
    o = r["oos"]
    lines += ["", "## Walk-forward segments and overfitting statistics", "",
              "> Engine 1 fits no parameters on training windows, so these walk-forward test segments are "
              "**not independent out-of-sample data**: they are slices of the research period that was also "
              "used during development (review #4). WFE here measures decay over time, not fitting. "
              "The only genuine out-of-sample test is the sealed holdout (G3).", "",
              f"- Folds: {r['n_folds']}; segment bars: {r['oos_bars']}",
              f"- OOS Sharpe (ann.): {_f(o['sharpe_ann'])}; PSR(0): {_f(o['psr0'])}; "
              f"DSR (N={r['n_trials']}): {_f(o['dsr'])}",
              f"- PBO (CSCV): {_f(o['pbo'])}; WFE: {_f(o['wfe'])}; MinTRL: {_f(o['mintrl_bars'], 0)} bars; "
              f"OOS MDD: {_f(o['mdd'])}",
              f"- Haircut Sharpe (Harvey-Liu, N={r['n_trials']}): {_f(o['haircut'].get('haircut_sr_ann'))}", "",
              "## Cost stress (research period)", "", "| scenario | sharpe | cagr | max_drawdown | turnover_annual |",
              "|---|---:|---:|---:|---:|"]
    for k, s in r["stress"].items():
        lines.append(f"| {k} | {_f(s['sharpe'])} | {_f(s['cagr'])} | {_f(s['max_drawdown'])} | "
                     f"{_f(s.get('turnover_annual'), 1)} |")
    et = r["exposure_timing"]
    lines += ["", "## Exposure vs timing", "",
              f"- Average gross exposure {_f(et['avg_exposure'])}; mean daily return {_f(et['strategy_mean_ret'], 5)} "
              f"= static {_f(et['static_exposure_mean_ret'], 5)} + timing {_f(et['timing_mean_ret'], 5)}", "",
              "## Subperiods", ""]
    for k, s in r["subperiods"].items():
        if s:
            lines.append(f"- {k}: Sharpe {_f(s['sharpe'])}, CAGR {_f(s['cagr'])}, MDD {_f(s['max_drawdown'])}")
    lines += ["", "## Yearly returns (Engine 1)", "", "| year | return |", "|---|---:|"]
    lines += [f"| {y} | {_f(v)} |" for y, v in r["yearly_returns"].items()]
    lines += ["", "## Gates", ""]
    for g, doc in r["gates"].items():
        if not doc:
            lines.append(f"- **{g}: not evaluated** (earlier gate failed; holdout untouched)")
            continue
        lines.append(f"- **{g}: {'PASS' if doc['passed'] else 'FAIL'}** (sha256 `{doc['sha256'][:16]}`)")
        for c in doc["criteria"]:
            lines.append(f"  - {'✅' if c['passed'] else '❌'} {c['name']}: {_f(c['value'])} (need {c['threshold']})")
    lines += ["", f"Risk events: {r['risk_events']}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
