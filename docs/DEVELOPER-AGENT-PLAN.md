# Developer Agent Plan: Mathematically Grounded Algorithmic Trading Bot

**Owner:** Gabriel Oliver Carreon
**Prepared:** 18 December 2026 (Asia/Manila)
**Audience:** Developer agent (build), Software Architect (design review), Code Reviewer (review), QA Engineer (independent verification)
**Status:** **v2 (18 Dec 2026)**: revised after a literature review (Section 2.3; full report in `reports/Quant trading literature review.md`) and a math review that found a sign error in the no-trade band (fixed in 3.6). Phases 0–3 and the research harness for Phase 4 are implemented in `quant-bot/` (Section 6.2). Nothing has been traded. No performance numbers in this document are measured results; every performance threshold below is a **proposed gate** that must be earned with evidence. v1 is kept as `DEVELOPER-AGENT-PLAN.v1-backup.md`.

> **Framing.** Earlier research in this conversation scored "trading your own capital with a bot" at 30.5/100 (NO-GO) as a *business*. This plan does not change that verdict. It treats the bot as a **research and paper-trading engineering project** (Python / statistics / AWS portfolio value). Every stage up to and including live paper trading uses **$0 of real capital**. Moving to any real money is a separate decision that requires Gabriel's explicit written approval and a fresh legal/tax/broker-licensing check (not legal advice).

---

## 0. Non-Negotiable Rules for All Agents

1. **Every decision is a formula.** Data cleaning, signals, regime, sizing, rebalancing, risk, costs, and promotion gates are defined by equations in Section 3 and 4. If an agent wants to add a rule that is not a formula (e.g., "looks like a breakout"), it must be rejected or converted into an explicit, testable equation approved by the Software Architect.
2. **No LLM price prediction.** LLMs/agents may write code, tests, and reports. They must never be in the decision path that produces a trade.
3. **No lookahead.** A decision at the close of bar $t$ may use only data timestamped $\le t$, and is executed no earlier than the open of bar $t+1$.
4. **Paper first.** Default run mode is backtest or paper. Live-order code paths are disabled by config and by a compile-time-style guard (Section 5.6) until gates in Section 4.6 pass and Gabriel approves.
5. **Secrets.** API keys only from environment variables / a local untracked `.env`. Never commit, print, log, or include `.env` in reports. `.gitignore` must contain `.env` from the first commit. Keys used for paper must have **no withdrawal permission**.
6. **Role separation.** The Developer never certifies its own work. Code Reviewer reviews code; QA independently runs the acceptance tests. A phase is complete only when evidence (test output, reports, hashes) is attached.
7. **No scope creep.** Engine 2, ML meta-labeling, and any new strategy family are out of scope until Engine 1 has passed its gates.

---

## 1. Executive Summary & Design Philosophy

### 1.1 Goal
Build a modular Python research and execution system that trades **spot crypto (long-only, no leverage)** and optionally **US ETFs via the Alpaca paper API**, where every trading decision is produced by a documented mathematical rule, and where a strategy is promoted only by passing pre-registered statistical gates.

### 1.2 Why pure math, low turnover, and paper-first
- **Pure math** makes behavior reproducible, unit-testable, and auditable, and removes discretion and hindsight from the loop.
- **Low turnover (daily / 4h bars, weekly-ish effective holding)** is required by fees. Retail crypto fees are large relative to short-horizon edges (Section 1.3).
- **Paper-first** because backtests are optimistic: selection bias from trying many variants inflates Sharpe ratios (Bailey & López de Prado, 2014), and paper trading itself ignores market impact, latency slippage, and queue position (Alpaca paper-trading documentation).

### 1.3 Market and fee-hurdle math
Verified Coins.ph spot fees (Help Center, "Tier Level" fee table, updated 29 Sep 2026): Tier 0 (lowest volume) **maker 0.10%, taker 0.15%**; fees fall with 30-day volume down to 0.03% / 0.05% at Tier 9. A small account is Tier 0.

One-way cost and round-trip cost:

$$
c_{\text{side}} = f + \tfrac{1}{2}s + \eta, \qquad
c_{rt} = 2f + s + 2\eta
$$

where $f$ = exchange fee rate, $s$ = quoted bid-ask spread as a fraction of mid, $\eta$ = slippage/impact allowance.

| Execution style (Tier 0) | Fees | Spread + slippage (assumption, measure per pair) | $c_{rt}$ |
|---|---:|---:|---:|
| Taker / taker (market orders) | 0.15% + 0.15% = 0.30% | e.g. 0.05% | **0.35%** |
| Maker / maker (post-only limits, if filled) | 0.10% + 0.10% = 0.20% | ~0 (earns spread, but fill not guaranteed) | **0.20%** |

**Evidence on spreads (v2).** Brauneis et al. (2021, *J. Banking & Finance*; 2017–2019 data) measured BTC/USD quoted and effective spreads below 1.2 bps on Bitfinex and Coinbase Pro, and ETH effective spreads below 2.2 bps. Spreads were much wider on smaller venues (ETH about 13 bps on Bitstamp). At retail size, the **exchange fee dominates** cost for majors, so the 0.05% spread-plus-slippage allowance above is conservative for BTC/ETH on a deep venue but may be too low for alts or thin PHP books. Spread estimators built from daily bars (Corwin–Schultz, Abdi–Ranaldo) track *changes* in spreads but not their *levels* (Brauneis et al.), so do not use them as level inputs. Use **measured order-book snapshots** (Phase 5), or a fixed conservative value per pair: 5 bps for majors and 30–100 bps for alts. Then stress-test at 2× and 3×.

**Hurdle condition.** A trade with expected gross log-return $\mathbb{E}[r_{\text{trade}}]$ is worth taking only if

$$
\mathbb{E}[r_{\text{trade}}] > c_{rt} + \text{safety margin}.
$$

**Cost drag per year** for a portfolio with annual one-way turnover $\tau$ (sum of absolute weight changes, buys + sells):

$$
\text{Drag}_{\text{annual}} \approx \tau \cdot c_{\text{side}}.
$$

Illustrative arithmetic (assumptions stated, not measured): at $c_{\text{side}} = 0.175\%$, daily full-portfolio turnover ($\tau \approx 2 \times 365 = 730$) costs $\approx 128\%$/yr, weekly turnover ($\tau \approx 104$) costs $\approx 18\%$/yr, and monthly turnover ($\tau \approx 24$) costs $\approx 4\%$/yr. This is why the design uses daily bars, a no-trade band, and slow signals.

**Volatility context.** Per-bar volatility scales with the square root of time. For an asset with annualized volatility $\sigma_{\text{ann}}$, the $h$-bar volatility is $\sigma_{\text{ann}}\sqrt{h/A}$ with $A = 365$ (crypto daily) or $252$ (equities). The **cost-to-volatility ratio** $c_{rt} / \sigma_h$ falls as the holding horizon $h$ grows, which is the mathematical reason to avoid intraday scalping. The Developer must compute $\sigma_h$ from real data per asset and report $c_{rt}/\sigma_h$; do not hardcode assumed volatilities.

### 1.4 Infrastructure budget
Target **$0/month**: open-source Python stack, free public OHLCV endpoints, local SQLite/DuckDB, Alpaca paper account (free; paper-only accounts are available globally by email signup per Alpaca docs). Optional later: a small VPS, only with Gabriel's approval and within the $0–$50/month cap.

---

## 2. Research Synthesis: Quant Strategy Taxonomy

### 2.1 Comparison of five mathematically grounded families

| Family | Mathematical foundation | Source of edge (as documented in literature) | Turnover / fee sensitivity | Long-only spot compatible? | Data needed | Primary failure modes |
|---|---|---|---|---|---|---|
| **Time-series momentum (TSMOM)** | Sign/strength of an asset's own past excess return, scaled by inverse ex-ante volatility (Moskowitz, Ooi & Pedersen, 2012) | Trend persistence over roughly 1–12 months across futures markets | Low–medium (monthly rebalance in the original paper) | **Yes** (map negative signal to cash) | Daily OHLCV | Whipsaw in sideways markets; sharp V-shaped reversals |
| **Cross-sectional momentum / ranking** | Rank assets by past risk-adjusted return; hold relative winners | Relative strength across assets | Medium | Partly: long-only version holds top-ranked assets | Daily OHLCV for a universe | Crowding; universe/survivorship bias; few assets in crypto |
| **Statistical arbitrage / OU mean reversion** | Cointegration (Engle & Granger, 1987), Ornstein–Uhlenbeck dynamics, z-score of spread | Spread reverts to equilibrium | Medium–high | **No** in pure form: needs a short leg | Daily prices of related assets | Cointegration breakdown; structural regime change; borrow/short constraints |
| **Volatility-managed portfolios** | Exposure $\propto c / \widehat{RV}_{t-1}$ (Moreira & Muir, 2017) | Risk is more forecastable than returns; cutting exposure in high-vol periods improves risk-adjusted returns | Low | **Yes** | Daily returns | Vol spikes after exposure was raised; does not predict direction |
| **Meta-labeling / ML probability filter** | Secondary classifier estimates $P(\text{primary trade succeeds})$; bet size from probability (López de Prado, *Advances in Financial Machine Learning*, 2018) | Filtering false positives of a simple primary rule | Depends on primary rule | Yes | Features + labels; enough samples | Overfitting, leakage, small sample sizes; needs purged CV |

### 2.2 Choice of engines

**MVP = Engine 1: Volatility-targeted, multi-horizon Time-Series Momentum with a cross-sectional ranking overlay, a volatility-regime multiplier, and a no-trade band.**

Rationale:
1. **Long-only spot compatible.** Negative TSMOM maps to cash; no shorting, borrowing, or leverage is needed.
2. **Low turnover.** Signals are computed on multi-week to multi-month horizons, matching the fee math in Section 1.3.
3. **Few free parameters.** Horizons, volatility half-life, target volatility, and band width: all can be fixed *a priori* or chosen on training folds only, which keeps the trial count $N$ (needed for DSR) small and honest.
4. **Volatility scaling is shared machinery.** The same volatility estimator serves sizing, regime, and risk, reducing code and parameters.
5. **Crypto-specific support.** Liu & Tsyvinski (2021) document time-series momentum in cryptocurrency returns; this is evidence of a historical effect, **not** a guarantee it persists after costs.

The cross-sectional overlay is used only as a **tilt** among assets that already have positive TSMOM, not as a separate long-short book.

**Phase 2 = Engine 2: Cointegrated pairs / OU mean reversion with a Kalman-filter hedge ratio.** Deferred because classic pairs trading requires shorting one leg. A long-only spot adaptation (rotate between the two legs, or hold the relatively cheap leg) is possible but changes the payoff and must be specified and validated separately. It also adds cointegration-stability risk.

**Not in scope:** meta-labeling (requires more data, features, and leakage controls), deep learning, LLM signals, intraday strategies, leverage, derivatives.

### 2.3 Evidence update (v2 literature review, 18 Dec 2026)

Verification tags: **[V]** = read in full text; **[A]** = abstract or indexing page only; **[S]** = secondary summary. Details and gaps are in the review report.

| # | Finding | Source | Design consequence (where applied) |
|---|---|---|---|
| E1 | 12-month TSMOM is positive in all 58 futures. However, against a **vol-scaled always-long** position, its alpha is significant in only 26% of instruments. | Moskowitz, Ooi & Pedersen 2012 [V] | The primary benchmark is vol-targeted buy-and-hold built with the **same** estimator, sizing and cost machinery (4.1, G1) |
| E2 | TSMOM returns come mainly from volatility scaling. Unscaled TSMOM is about the same as buy-and-hold. | Kim, Tse & Wald 2016 [A] | Same as E1. Also decompose returns into average exposure versus timing (4.1) |
| E3 | Per-asset predictability is statistically weak. A simple historical-mean rule does about as well as TSMOM. | Huang, Li, Wang & Zhou 2020, JFE [A] | Add a **historical-mean null strategy** as a benchmark (4.1) |
| E4 | The gap between time-series and cross-sectional momentum is mostly time-varying net long exposure. | Goyal & Jegadeesh 2018, RFS [A] | Report exposure separately from timing (4.1) |
| E5 | An equal-weight blend of 1-, 3- and 12-month horizons is positive in every decade since 1880. Lagging the signal hurts short horizons most. | Hurst, Ooi & Pedersen 2017 [V] | Keep a multi-horizon blend. Execute at the t+1 open, never later (3.1) |
| E6 | Moving-average crossovers and return-based TSMOM are equivalent linear filters. | Levine & Pedersen 2016 [A] | Use one signal family (vol-normalized returns), not MA and returns as two "independent" signals (3.3) |
| E7 | A continuous signal with an efficient volatility estimator cuts turnover by more than a third with no significant loss. | Baltas & Kosowski [A] | Keep the continuous tanh signal (3.3) |
| E8 | Crypto cross-sectional momentum works only at 1–4 week lookbacks (2.5–4.1% a week long-short) and only among **large** coins. Small coins earn an insignificant 0.6% a week. | Liu, Tsyvinski & Wu 2022, JF (WP version) [V] | Large-cap universe only (3.1). The cross-sectional overlay is **off by default** (α = 0, 3.3) |
| E9 | Crypto momentum reverses after about a month (cross-sectional). | Dobrynskaya 2023 [A] | Do not use cross-sectional lookbacks longer than 4 weeks |
| E10 | 5–100 day moving-average signals predict BTC in and out of sample. Crypto TSMOM is robust under frictions; cross-sectional momentum is weak. | Detzel et al. 2021, Fin. Mgmt [A]; Han, Kang & Ryu (WP) [A] | Horizons revised to a geometric ladder {14, 28, 56, 112, 224} days (3.3) |
| E11 | Of about 15,000 technical rules, most break even well above actual crypto costs, yet BTC shows no out-of-sample predictability. | Hudson & Urquhart 2021 [A] | The trial count must be small and logged. Expect weak OOS results (4.3) |
| E12 | Wash trading averages over 70% of reported volume on unregulated exchanges. | Cong, Li, Tang & Yang 2023, Mgmt Sci [A] | Take liquidity filters and signals from **one reputable venue**. Never use aggregator volume (3.1) |
| E13 | Large cross-exchange price deviations exist, mostly across countries. | Makarov & Schoar 2020, JFE [A] | Signals come from the traded venue, or a documented proxy whose basis is monitored in paper trading (3.1) |
| E14 | Survivorship bias is about 0.93% a year for value-weighted crypto portfolios but 62% a year for equal-weighted ones. | Liebi & Stöckl (WP) [S] | Use a point-in-time universe that keeps delisted coins. Disclose bias when a static list is used (3.1, 7) |
| E15 | One BTC-linked factor explains most crypto variance. | Smales 2020 [S] | Limit concurrent positions (`max_positions`), keep the portfolio-vol check active, and keep the market-level regime multiplier (3.5) |
| E16 | Out of sample, vol management **loses** to buy-and-hold in 72 of 103 cases once the scaling constant is known only in real time. | Cederburg et al. 2020, JFE [V]; Liu, Tang & Zhou 2019 [A] | Fix σ_target ex-ante. No data-estimated scaling constants; gross exposure ≤ 1 (3.5) |
| E17 | Vol targeting reduces vol-of-vol and left tails for all assets tested; the Sharpe gain appears only for equity-like assets. Default estimator: zero-mean EWMA with a 20-day half-life. | Harvey et al. 2018, JPM [V] | Treat vol targeting as **risk control**, not alpha. Keep half-life in 20–60 (3.2) |
| E18 | Garman–Klass assumes no drift. Rogers–Satchell and Yang–Zhang are drift-independent. | Yang & Zhang 2000 [A] | Replace GK with a **Rogers–Satchell** cross-check (3.2) |
| E19 | Errors in means matter about 20× more than errors in covariances. Telling a better strategy from a worse one can take 157 years. Use fractional Kelly at ≤ ½. | MacLean, Thorp & Ziemba 2010 [V] | The Kelly cap is **inactive unless κ is reliably estimated**, with c ≤ 0.5. Vol-parity sizing stays primary (3.5) |
| E20 | Out of sample, an HMM regime overlay improved S&P 500 Sharpe from 0.48 to 0.54 and MDD from −55% to −29%, but at 141–290% annual turnover. A jump model gave 0.68 at 44% turnover. | Shu, Yu & Mulvey 2024 [V] | Option A (continuous, no fitting) stays the default. Any HMM must be smoothed or hysteretic (3.4) |
| E21 | With proportional costs: do nothing inside the band; outside it, trade to the **nearest edge**. With fixed per-ticket costs, trade to an interior point instead. | Donohue & Yip 2003; Dybvig [A]; Gârleanu & Pedersen 2013 [V] | v1 band formula sign error fixed (3.6) |
| E22 | A buy/hold spread (stricter entry than exit) is the best simple way to reduce trading costs. | Novy-Marx & Velikov 2016, RFS [A] | Add an **entry hysteresis** s_entry (3.3) |
| E23 | DSR worked example: SR 2.5, T = 1250, V = 0.5, skew −3, kurtosis 10, N = 100 gives DSR = 0.9004; N = 46 gives 0.9505. | Bailey & López de Prado 2014 [V, recomputed] | Used as a unit-test fixture (Phase 3) |
| E24 | Reject strategies with PBO > 0.05. Use S = 16 partitions and well over 10 trials. | Bailey, Borwein, López de Prado & Zhu 2017 [V] | PBO gate added to G2 (4.6) |
| E25 | Minimum backtest length: 5 years of data supports at most about 45 independent trials at a target SR of 1. | Bailey et al. 2014, Notices AMS [recomputed] | **Trial budget ≤ 45** for Engine 1 research (4.3) |
| E26 | Haircut Sharpe: for T = 240 months, SR 0.75 and N = 200, the haircut Sharpe is 0.32 (about 60% off). | Harvey & Liu 2015 [V] | Report the haircut Sharpe next to DSR (4.3) |
| E27 | CPCV gives lower PBO and higher DSR than walk-forward on synthetic data. | Arian, Norouzi Mobarekeh & Seco 2024, KBS [A] | Walk-forward stays primary because there are no fitted labels. CSCV-PBO serves as the combinatorial diagnostic (4.4) |
| E28 | Anomaly returns fall 26% out of sample and 58% after publication (US stock anomalies). | McLean & Pontiff 2016 [A] | Report pre- and post-2021 subperiods. Planning should assume a 30–60% Sharpe haircut; this figure is an inference |

---

## 3. Complete Mathematical Specification

Notation: asset $i$, bar index $t$, $N$ = number of assets in the tradable universe, $A$ = annualization factor in bars per year.

### 3.1 Data and returns

**Log return**
$$
r_{i,t} = \ln\!\left(\frac{P_{i,t}}{P_{i,t-1}}\right)
$$
Use closes for signal computation; simple returns $R_{i,t} = P_{i,t}/P_{i,t-1} - 1$ are used for portfolio accounting.

**Timestamp convention.** Bars are stored by **close time** in UTC. Crypto daily bars close at 00:00 UTC (08:00 Manila). Decision time $t$ = close of bar $t$; order submission at the first opportunity after $t$; simulated fill at the **open of bar $t+1$**.

**Data-quality rules (all deterministic):**
1. **Duplicate timestamps:** keep the last record; log the duplicate.
2. **Missing bars:** if gap $\le g_{\max}$ bars (default $g_{\max}=2$ for daily), forward-fill the close and set $O=H=L=C=$ previous close with volume 0, and flag `is_filled=True`. If gap $> g_{\max}$, mark the asset **untradable** until $W_{\text{warm}}$ consecutive real bars exist. Never interpolate using future bars.
3. **OHLC validity:** require $L \le \min(O,C) \le \max(O,C) \le H$ and prices $>0$; otherwise flag the bar invalid.
4. **Outliers:** flag bar $t$ if $|r_{i,t} - \operatorname{median}_{W}(r)| > k \cdot 1.4826 \cdot \operatorname{MAD}_{W}(r)$ (robust z-score, default $k=10$, $W=90$). Flagged bars are **not deleted**; they are quarantined for review, because real crashes are informative. Only bars that also fail rule 3 or are exchange errors are replaced.
5. **Survivorship:** the universe at time $t$ is built from assets that were listed and liquid **at $t$**, using point-in-time listing dates; delisted assets remain in history.
6. **Liquidity filter (point-in-time):** asset $i$ is eligible at $t$ if median daily quote volume over the trailing 30 bars $\ge V_{\min}$ and it has $\ge L_{\min}$ bars of history ($L_{\min} = \max$ lookback + warm-up).
7. **Single reputable venue (v2, E12–E13).** Volume and prices for signals and the liquidity filter come from **one** exchange: the traded venue, or a documented major-venue proxy with a monitored basis to the traded venue. Never mix venues inside one series, and never use aggregator volume, because wash trading inflates unregulated-venue volume by more than 70% on average.
8. **Large caps only (v2, E8, E14).** The candidate list contains large-cap coins only. A static, present-day list carries **survivorship bias** (E14): every backtest made on one must say so in its report, and the bias is listed in Section 7.
9. **Accounting currency.** Backtests are kept in the quote currency of the data venue (USD/USDT). Moves between PHP and USD are **out of scope** for the strategy and reported separately if Coins.ph PHP pairs are used.
10. **Filled bars do not update volatility** (v2). Forward-filled bars (zero return, zero range) are skipped by the EWMA recursions so they do not artificially lower $\hat{\sigma}$.

**Lookahead invariance property (test):** for any $t$, features computed on data truncated at $t$ equal features computed on the full dataset at index $t$.

### 3.2 Volatility estimation

**EWMA variance** (RiskMetrics-style recursion; MOP use an exponentially weighted estimator of daily squared returns):
$$
\hat{\sigma}^{2}_{i,t} = \lambda\,\hat{\sigma}^{2}_{i,t-1} + (1-\lambda)\,r_{i,t}^{2}
$$
Initialization: $\hat{\sigma}^{2}_{i,t_0} =$ sample variance of the first $W_0$ returns (default $W_0 = 30$).
Decay: parameterize by half-life $h_{1/2}$: $\lambda = 2^{-1/h_{1/2}}$. Default $h_{1/2} = 30$ bars ($\lambda \approx 0.977$). RiskMetrics uses $\lambda = 0.94$ for daily data (shorter memory); MOP choose $\delta \approx 0.984$ (center of mass 60 days). Make $\lambda$ a config value and count every value tried in $N_{\text{trials}}$.

**Rogers–Satchell OHLC variance (per bar; v2 replaces Garman–Klass, E18):**
$$
\hat{\sigma}^{2}_{RS,i,t} = \ln\!\frac{H_{i,t}}{C_{i,t}}\,\ln\!\frac{H_{i,t}}{O_{i,t}} + \ln\!\frac{L_{i,t}}{C_{i,t}}\,\ln\!\frac{L_{i,t}}{O_{i,t}}
$$
Smoothed with the same EWMA recursion applied to $\hat{\sigma}^{2}_{RS,i,t}$. RS is **drift-independent**, which matters for trending assets. Garman–Klass ($\tfrac12[\ln(H/L)]^2 - (2\ln2-1)[\ln(C/O)]^2$) assumes zero drift and is kept only as a diagnostic. Neither estimator handles opening jumps (Yang–Zhang does). Crypto trades 24/7, so the opening gap is about 0; for ETFs, use close-to-close EWMA only. Default: **close-to-close EWMA is the primary estimator and RS is a cross-check**. The sizing volatility is $\hat{\sigma}_{i,t} = \max(\hat{\sigma}^{\text{EWMA}}_{i,t}, \hat{\sigma}^{RS}_{i,t})$, which is conservative. Half-life stays in the 20–60 bar range supported by Harvey et al. (2018) (E17).

**Annualization:**
$$
\hat{\sigma}^{\text{ann}}_{i,t} = \hat{\sigma}_{i,t}\sqrt{A}, \qquad
A = \begin{cases} 365 & \text{crypto daily} \\ 365 \times 6 = 2190 & \text{crypto 4h} \\ 252 & \text{US equities/ETFs daily} \end{cases}
$$

**Floor:** $\hat{\sigma}_{i,t} \leftarrow \max(\hat{\sigma}_{i,t}, \sigma_{\min})$ to avoid division by ~0 (default $\sigma_{\min,t}$ = 5th percentile of the asset's own sizing volatility over an **expanding window ending at $t$**, minimum 60 bars. This is point-in-time, so it is valid in any fold without refitting).

### 3.3 Signal generation — Engine 1

**Horizons (v2).** Daily bars: $\mathcal{H} = \{14, 28, 56, 112, 224\}$ bars. This geometric ladder runs from 2 weeks to about 7.5 months, so each horizon doubles the previous one. The slow 224-bar leg reflects the strongest TSMOM evidence, which is at about 12 months (MOP 2012; Hurst et al. 2017 blend 1-, 3- and 12-month signals). It also lowers turnover. The short legs sit inside the 5–100+ day range where per-coin trend signals have published support in crypto (Detzel et al. 2021; Han, Kang & Ryu, E10). The longest leg stays below 12 months because crypto histories are short. It is still a design choice to validate, not a literature result. For 4h bars, multiply by 6. Levine & Pedersen (2016, E6) show moving-average and return filters are equivalent, so **no separate MA-crossover signal** is added.

**Risk-adjusted horizon momentum** (volatility-normalized log return):
$$
m_{i,t}(h) = \frac{\ln(P_{i,t} / P_{i,t-h})}{\hat{\sigma}_{i,t}\,\sqrt{h}}
$$
This is a t-statistic-like quantity: cumulative move divided by the volatility expected over $h$ bars.

**Bounded horizon score:**
$$
u_{i,t}(h) = \tanh\!\big(m_{i,t}(h)\big) \in (-1, 1)
$$

**Composite time-series score** (equal weights by default; any other weights are trials and count toward $N_{\text{trials}}$):
$$
S^{\text{TS}}_{i,t} = \sum_{h \in \mathcal{H}} \omega_h\, u_{i,t}(h), \qquad \sum_h \omega_h = 1,\ \omega_h \ge 0
$$

**Cross-sectional overlay.** Among eligible assets at $t$, compute the cross-sectional z-score of a ranking statistic $q_{i,t} = \frac{1}{|\mathcal{H}|}\sum_h m_{i,t}(h)$:
$$
z_{i,t} = \frac{q_{i,t} - \operatorname{median}_j q_{j,t}}{1.4826 \cdot \operatorname{MAD}_j q_{j,t}}, \qquad
\tilde{z}_{i,t} = \operatorname{clip}(z_{i,t}, -3, 3)/3
$$
Median/MAD are used for robustness. **Degenerate cases:** with fewer than 4 eligible assets, or $\operatorname{MAD}_j q_{j,t} < 10^{-12}$, the overlay is neutral ($\tilde z = 0$). **v2:** in crypto, cross-sectional momentum works only at 1–4 week lookbacks, only among large coins, and reverses after about a month (E8–E10). So if the overlay is used, $q$ uses only $h \le 28$, and it is a pre-registered **trial**, not the default.

**Combined score and long-only mapping:**
$$
S_{i,t} = (1-\alpha)\,S^{\text{TS}}_{i,t} + \alpha\,\tilde{z}_{i,t}, \qquad \alpha \in [0, 0.5]\ (\text{v2 default } \alpha = 0)
$$
**Entry hysteresis (buy/hold spread, v2, E22).** Let $H_{i,t^-}$ indicate that asset $i$ is held going into $t$.
$$
s_{i,t} = \begin{cases} \max(0, S_{i,t}) & H_{i,t^-} = 1 \\ S_{i,t} & H_{i,t^-} = 0 \text{ and } S_{i,t} > s_{\text{entry}} \\ 0 & \text{otherwise} \end{cases}, \qquad s_{\text{entry}} = 0.10
$$
A held asset is kept while $S > 0$, and a new position needs $S > s_{\text{entry}}$. An asset with $S_{i,t} \le 0$ gets zero target weight and is held as cash.

**Optional market-level cash filter (mathematical, not discretionary):** if the equal-weight universe index has $\ln(I_t/I_{t-90}) < 0$ and its 30-bar realized vol is above its trailing median, multiply all $s_{i,t}$ by 0.5. Include only if it is pre-registered; otherwise it is an extra trial.

### 3.4 Regime filter

Two mathematically defined options; implement **Option A first** (no fitting), Option B as a research comparison.

**Option A — volatility-ratio multiplier (parameter-light):**
$$
\rho_t = \frac{\hat{\sigma}^{\text{short}}_{M,t}}{\hat{\sigma}^{\text{long}}_{M,t}},
$$
where $M$ is the equal-weight universe index return, short = EWMA half-life 10 bars, long = EWMA half-life 90 bars.
$$
m^{\text{regime}}_t = \operatorname{clip}\!\left(\frac{1}{\rho_t},\ m_{\min},\ 1\right), \qquad m_{\min} = 0.25
$$
When short-term volatility exceeds its long-run level ($\rho_t > 1$), exposure scales down smoothly; otherwise $m = 1$. It never scales **above** 1 (no leverage).

**Option B — 2-state Gaussian Hidden Markov Model** (Hamilton, 1989):
States $k \in \{1,2\}$ with $r_{M,t} \mid s_t = k \sim \mathcal{N}(\mu_k, \sigma_k^2)$, transition matrix $P$. Compute the **filtered** (not smoothed) posterior
$$
\pi_{k,t} = P(s_t = k \mid r_{M,1:t})
$$
using the forward recursion only. Label the state with larger $\sigma_k$ and lower $\mu_k$ as the stress state. Then
$$
m^{\text{regime}}_t = 1 - (1 - m_{\min})\,\pi_{\text{stress},t}.
$$
**Rules:** fit HMM parameters only on the training window of each walk-forward fold; re-fit at most monthly; verify state labels after each refit (label switching); the smoothed probability (which uses future data) is forbidden.

**v2 evidence (E20).** Out of sample, HMM overlays mainly improve drawdowns rather than Sharpe, and they cost 141–290% annual turnover. Option B therefore must apply an EWMA smoother (half-life ≥ 5 bars) to $\pi_{\text{stress},t}$ before use, and it counts as a trial. Option A is continuous, needs no fitting and is already smooth, so it remains the default.

### 3.5 Position sizing

**Inverse-volatility, volatility-targeted weights:**
$$
w^{\text{raw}}_{i,t} = \frac{\sigma_{\text{target}}}{N_{\text{active},t}\,\hat{\sigma}^{\text{ann}}_{i,t}} \cdot m^{\text{regime}}_t \cdot s_{i,t}
$$
where $N_{\text{active},t} = \max\!\big(1,\ \#\{i : s_{i,t} > 0\}\big)$, and $\sigma_{\text{target}}$ is the annualized portfolio volatility target (default 20% for crypto, 10% for ETFs; config values, counted as trials).

**Fixed ex-ante target (v2, E16).** $\sigma_{\text{target}}$ is a pre-registered constant. Moreira–Muir-style scaling constants estimated on the full sample are look-ahead and are forbidden.

**Concentration limit (v2, E15).** Keep at most $K_{\max}$ positions (default 5), chosen by highest $S_{i,t}$. Ties are broken by symbol name so the result is deterministic. Crypto has one dominant factor, so more names add little diversification.

**Per-asset cap:**
$$
w'_{i,t} = \min\!\big(w^{\text{raw}}_{i,t},\ w_{\max}\big), \qquad w_{\max} = 0.35 \text{ (default)}
$$

**No-leverage / gross-exposure constraint** (spot, long-only):
$$
w^{\text{tgt}}_{i,t} = w'_{i,t} \cdot \min\!\left(1,\ \frac{1}{\sum_j w'_{j,t}}\right), \qquad
\sum_i w^{\text{tgt}}_{i,t} \le 1,\quad w^{\text{tgt}}_{i,t} \ge 0
$$
Cash weight $= 1 - \sum_i w^{\text{tgt}}_{i,t}$.

**Fractional Kelly upper bound (cap, not the primary sizer).** For a single asset, continuous-time Kelly is $f^* = \mu / \sigma^2$ (Thorp, 2006), where $\mu$ is the expected **excess** return. Estimating $\mu$ is very noisy: errors in means matter about 20× more than errors in covariances (MacLean, Thorp & Ziemba 2010, E19). So use a shrunk estimate and a fraction $c = 0.25$, never above 0.5. **v2 default: the cap is inactive** (`kappa: null`) until κ is estimated on a training fold with a 95% CI that excludes 0.
$$
\hat{\mu}_{i,t} = \kappa \cdot \hat{\sigma}^{\text{ann}}_{i,t} \cdot S_{i,t}, \qquad
f^{\text{Kelly}}_{i,t} = c \cdot \frac{\max(0, \hat{\mu}_{i,t})}{(\hat{\sigma}^{\text{ann}}_{i,t})^2} = c\,\kappa\,\frac{\max(0,S_{i,t})}{\hat{\sigma}^{\text{ann}}_{i,t}}
$$
$\kappa$ is the assumed annual excess return at full signal strength; set it conservatively from **training-fold** data only (e.g., slope of next-period excess return on $S$ estimated in-sample), never from the full sample. Final weight:
$$
w^{\text{tgt}}_{i,t} \leftarrow \min\!\big(w^{\text{tgt}}_{i,t},\ f^{\text{Kelly}}_{i,t}\big)
$$
If $\kappa$ cannot be estimated reliably (e.g., confidence interval includes 0), the Kelly cap is inactive and this is logged.

**Correlation sanity check (portfolio vol):** estimated portfolio volatility $\hat{\sigma}_p = \sqrt{\mathbf{w}^\top \hat{\Sigma} \mathbf{w}}$ using an EWMA covariance (or a shrunk covariance). If $\hat{\sigma}_p > 1.25\,\sigma_{\text{target}}$, scale all weights by $\sigma_{\text{target}} / \hat{\sigma}_p \times 1.25$. Crypto assets are highly correlated, so naive $1/N$ diversification underestimates risk.

### 3.6 Turnover control and no-trade band

Rebalance on a fixed schedule (default: once per day at the daily close; weekly schedule as a variant) **and** only when the deviation is large enough.

**Per-asset band rule:**
$$
\text{trade } i \iff \big|w^{\text{tgt}}_{i,t} - w^{\text{cur}}_{i,t}\big| > \delta_i
$$
If traded, move to the **nearest edge of the band**, not all the way to target. This reduces overtrading and is optimal under proportional costs (E21). **v2 corrects a sign error in v1**, which moved to the *far* edge and overshot the target:
$$
w^{\text{new}}_{i,t} = \begin{cases}
w^{\text{tgt}}_{i,t} - \delta_i & w^{\text{cur}} < w^{\text{tgt}} - \delta_i \quad(\text{buy up to the lower edge}) \\
w^{\text{tgt}}_{i,t} + \delta_i & w^{\text{cur}} > w^{\text{tgt}} + \delta_i \quad(\text{sell down to the upper edge}) \\
w^{\text{cur}}_{i,t} & \text{otherwise}
\end{cases}
$$
Exceptions: **exits to zero and risk-driven reductions are never blocked by the band**, because risk rules override cost rules. Both go **all the way** to target. A risk-driven reduction is any bar where the combined risk multiplier ($m^{\text{regime}} \cdot g(DD)$, R2 or R4) is lower than on the previous bar. If $w^{\text{tgt}}_{i,t} < \delta_i$ and the asset is not held, no entry is made, since the nearest edge would be $\le 0$.

**Band width from cost vs. signal.** Motivation: transaction costs make it optimal to trade partially toward an "aim" portfolio rather than fully (Gârleanu & Pedersen, 2013). Practical default:
$$
\delta_i = \max\!\Big(\delta_{\min},\ k_\delta \cdot c_{\text{side}} \Big), \qquad \delta_{\min} = 0.02,\ k_\delta = 10
$$
i.e., for $c_{\text{side}} = 0.175\%$, $k_\delta c_{\text{side}} = 1.75\%$, so $\delta_i = 2\%$ of portfolio value. $k_\delta$ is a config value tuned only on training folds and counted in $N_{\text{trials}}$. Alternative principled form: trade only if the expected benefit exceeds cost,
$$
\big|\mathbb{E}[\Delta \text{PnL from moving to target}]\big| > c_{\text{side}} \cdot |\Delta w| \cdot E,
$$
with $E$ = portfolio equity.

**Minimum order size:** skip orders whose notional is below the exchange minimum notional or below $k_{\min} c_{\text{side}}$ economics; log skips.

### 3.7 Risk management and circuit breakers

All thresholds are config values stored in a versioned YAML file; defaults below are **proposed starting values** to be validated, not optimized claims.

| # | Rule | Mathematical definition | Action |
|---|---|---|---|
| R1 | Per-asset trailing ATR stop (v2: fully specified) | Exit asset $i$ if $C_{i,t} \le \max_{t_e \le u \le t} C_{i,u} - k_{\text{stop}} \cdot \text{ATR}^{W}_{14,i,t}$, where $t_e$ = entry bar and ATR is **Wilder**-smoothed over 14 bars; $k_{\text{stop}} = 3$ | Set $s_{i,t}=0$; re-entry only through the entry hysteresis ($S_{i,t} > s_{\text{entry}} = 0.10$), and not on the same bar |
| R2 | Daily loss limit | $L_{\text{day},t} = 1 - E_t / E_{t-1}$; trigger if $L_{\text{day},t} > \ell_{\text{day}}$ (default $3 \times$ daily $\sigma_{\text{target}}/\sqrt{A}$, floor 3%) | No new buys until next scheduled review; log |
| R3 | Rolling drawdown de-risking curve | $DD_t = 1 - E_t / \max_{u \le t} E_u$; multiplier $g(DD_t) = \operatorname{clip}\!\big(1 - \frac{DD_t - DD_1}{DD_2 - DD_1}, g_{\min}, 1\big)$ with defaults $DD_1 = 10\%$, $DD_2 = 25\%$, $g_{\min} = 0.25$ | Multiply all target weights by $g(DD_t)$ |
| R4 | Max drawdown kill switch | $DD_t \ge DD_{\max}$ (default 30%) | Cancel open orders, move to cash (spot) / flatten, halt; **manual restart by Gabriel only** |
| R5 | Data staleness halt | If $\text{now} - t_{\text{last bar close}} > \Delta_{\text{stale}}$ (default 2 bar intervals) or any held asset has invalid data | Block new orders; keep existing positions; alert |
| R6 | API / execution error halt | If $\ge n_{\text{err}}$ consecutive API errors (default 3), or order rejected for unknown reason, or position reconciliation mismatch $> \epsilon$ | Halt trading; alert; require reconciliation |
| R7 | Exposure invariants | $\sum_i w_i \le 1 + \epsilon$, $w_i \ge -\epsilon$, no margin/borrow flags | Reject violating order before submission |
| R8 | Fat-finger guard | Single order notional $\le$ 50% of equity; price deviation from last close $\le$ 10% for limit orders | Reject order |

ATR (Average True Range), with $\text{TR}_t = \max(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|)$, uses **Wilder smoothing** (fixed in v2): $\text{ATR}_t = \text{ATR}_{t-1} + (\text{TR}_t - \text{ATR}_{t-1})/14$, initialized with the simple mean of the first 14 TR values.

**Priority order:** R4 > R6 > R5 > R2 > R1 > R3 > strategy targets > band (3.6). Risk reductions bypass the no-trade band.

### 3.8 Execution cost model (backtest and paper reconciliation)

Fill price for a marketable order:
$$
P^{\text{fill}} = P^{\text{ref}} \cdot \big(1 + \text{side} \cdot (\tfrac{1}{2}s + \eta)\big), \qquad \text{side} = +1 \text{ buy},\ -1 \text{ sell}
$$
$$
\text{fee} = f \cdot |Q| \cdot P^{\text{fill}}
$$
- $P^{\text{ref}}$ = open of bar $t+1$.
- $s$: if bid/ask history is unavailable, estimate the spread from daily highs and lows with the Corwin–Schultz (2012) estimator, or use a fixed conservative per-pair value measured from live order-book snapshots during paper trading.
- $\eta$: slippage allowance; for retail-size orders relative to liquid pairs, impact is small, but must be stressed (Section 4.4). Square-root impact models (Almgren et al., 2005) matter only for large orders.
- Maker orders: model fill probability conservatively — a post-only limit fills only if the next bar trades **through** the limit price; otherwise it is converted to taker after a timeout or cancelled. Never assume maker fills.

### 3.9 Phase 2 specification — Engine 2 (statistical arbitrage), for later

**Step 1: Candidate pairs.** For each pair $(Y, X)$ in the universe, on log prices over a formation window (default 252 daily bars), estimate the hedge ratio by OLS:
$$
\ln Y_t = a + \beta \ln X_t + \varepsilon_t
$$

**Step 2: Cointegration test.** Engle–Granger two-step: run ADF on residuals $\hat{\varepsilon}_t$ (use `statsmodels.tsa.stattools.coint`, which applies cointegration-specific critical values). Candidate passes if $p < 0.05$. Because $\binom{N}{2}$ pairs are tested, apply a multiple-testing correction (Bonferroni: $p < 0.05 / \binom{N}{2}$, or Benjamini–Hochberg FDR at 5%). Re-test each formation period; drop pairs that fail.

**Step 3: OU fit and half-life.** Fit the discrete AR(1):
$$
\Delta \varepsilon_t = a + b\,\varepsilon_{t-1} + u_t
$$
Mean reversion requires $-1 < b < 0$. Continuous speed $\theta = -\ln(1+b)/\Delta t$ and
$$
t_{1/2} = \frac{-\ln 2}{\ln(1+b)} \quad (\text{in bars}), \qquad t_{1/2} = \frac{\ln 2}{\theta}.
$$
Keep pairs with $2 \le t_{1/2} \le 60$ bars (outside this range the spread is noise-like or too slow to be practical; bounds are design choices to validate).

**Step 4: Dynamic hedge ratio via Kalman filter.** State $\mathbf{x}_t = [\alpha_t, \beta_t]^\top$ as a random walk:
$$
\mathbf{x}_t = \mathbf{x}_{t-1} + \boldsymbol{\omega}_t,\quad \boldsymbol{\omega}_t \sim \mathcal{N}(0, Q); \qquad
\ln Y_t = \mathbf{h}_t^\top \mathbf{x}_t + v_t,\quad \mathbf{h}_t = [1, \ln X_t]^\top,\ v_t \sim \mathcal{N}(0, R)
$$
Predict: $\hat{\mathbf{x}}_{t|t-1} = \hat{\mathbf{x}}_{t-1}$, $P_{t|t-1} = P_{t-1} + Q$.
Innovation: $e_t = \ln Y_t - \mathbf{h}_t^\top \hat{\mathbf{x}}_{t|t-1}$, $S_t = \mathbf{h}_t^\top P_{t|t-1}\mathbf{h}_t + R$.
Gain: $K_t = P_{t|t-1}\mathbf{h}_t / S_t$.
Update: $\hat{\mathbf{x}}_t = \hat{\mathbf{x}}_{t|t-1} + K_t e_t$, $P_t = (I - K_t \mathbf{h}_t^\top) P_{t|t-1}$.
Spread: $\varepsilon_t = e_t$ (innovation), standardized by $\sqrt{S_t}$. Choose $Q = \delta/(1-\delta) I$ with small $\delta$ (e.g., $10^{-4}$); $\delta$ is a trial parameter.

**Step 5: Z-score and thresholds.**
$$
z_t = \frac{\varepsilon_t - \mu_\varepsilon}{\sigma_\varepsilon}
$$
with $\mu_\varepsilon, \sigma_\varepsilon$ from a trailing window or the OU equilibrium sd $\sigma_{eq} = \sigma_\varepsilon / \sqrt{1 - (1+b)^2}$.
- Enter long-spread when $z_t < -z_{\text{in}}$; enter short-spread when $z_t > z_{\text{in}}$ (default $z_{\text{in}} = 2.0$).
- Exit when $|z_t| < z_{\text{out}}$ (default 0.5) or $z$ crosses 0.
- Stop when $|z_t| > z_{\text{stop}}$ (default 4.0) or holding time $> 3\, t_{1/2}$ or cointegration re-test fails.
- Optimal thresholds as a function of costs can be derived analytically for OU processes (Bertram, 2010); use as a research reference, not a requirement.

**Long-only spot adaptation (must be specified before build):** since the short leg is unavailable, hold the relatively cheap leg (rotate between $Y$ and $X$) with volatility-targeted size; this is a relative-value rotation, and its benchmark is buy-and-hold of the pair basket. Cost hurdle applies to **both** legs' rotations.

Classical reference for the distance-based pairs approach: Gatev, Goetzmann & Rouwenhorst (2006). Factor-residual OU approach: Avellaneda & Lee (2010).

---

## 4. Statistical Validation & Anti-Overfitting Protocol (Mandatory Gates)

### 4.1 Performance metrics (net of all modeled costs)

Let $R_t$ be portfolio simple returns per bar, $r_f$ the per-bar risk-free rate (0 for crypto cash in stablecoin is an approximation; state it).

- **CAGR:** $\left(\prod_t (1+R_t)\right)^{A/T} - 1$
- **Sharpe:** $\widehat{SR} = \dfrac{\bar{R} - r_f}{\sigma_R}\sqrt{A}$. Report also Lo (2002) autocorrelation-adjusted Sharpe if lag-1 autocorrelation $|\hat{\rho}_1| > 0.1$.
- **Sortino:** $\dfrac{\bar{R} - r_f}{\sigma_{\text{down}}}\sqrt{A}$, $\sigma_{\text{down}} = \sqrt{\frac{1}{T}\sum_t \min(R_t - r_f, 0)^2}$
- **Max drawdown:** $MDD = \max_t \left(1 - \dfrac{E_t}{\max_{u\le t} E_u}\right)$
- **Calmar:** $\text{CAGR} / MDD$
- **Profit factor (per bar):** $\sum_t \max(R_t, 0) \big/ \big|\sum_t \min(R_t, 0)\big|$. This is computed on bar returns, not trades, so do not compare it with trade-level profit factors.
- **Turnover:** $\tau = \frac{A}{T}\sum_t \sum_i |w_{i,t} - w_{i,t^-}|$ (annualized)
- **Exposure:** average $\sum_i w_i$; **time in market**.
- **Benchmarks:**
  - (a) Buy-and-hold BTC (crypto) or SPY (ETFs).
  - (b) Equal-weight buy-and-hold of the universe.
  - (c) **Volatility-targeted buy-and-hold** of the universe, run through the **same backtester** as Engine 1 with $s_{i,t} \equiv 1$ for every eligible asset. It uses the same estimator, $\sigma_{\text{target}}$, caps, band, risk rules and costs. This is the **primary benchmark (v2, E1–E2)**, because it isolates whether the *signal* adds value beyond volatility scaling.
  - (d) **Historical-mean null strategy** (v2, E3): $s_{i,t} = 1$ if the expanding mean of $r_{i,\le t} > 0$, else 0, through the same machinery.
  - (e) Cash.
- **Exposure vs. timing decomposition (v2, E4):** report average gross exposure $\bar{X}$. Also report the "static exposure" return, which holds $\bar{X}$ in benchmark (c)'s portfolio. Timing value = strategy − static exposure.
- **Subperiods (v2, E28):** report metrics per calendar year, and before and after 2021-01-01.

### 4.2 Probabilistic Sharpe Ratio (PSR)

Bailey & López de Prado (2012). Probability that the true Sharpe exceeds a benchmark $SR^*$:
$$
\widehat{PSR}(SR^*) = Z\!\left[\frac{(\widehat{SR} - SR^*)\sqrt{T - 1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{SR} + \frac{\hat{\gamma}_4 - 1}{4}\widehat{SR}^{\,2}}}\right]
$$
where $Z$ is the standard normal CDF, $T$ = number of return observations, $\hat{\gamma}_3$ = skewness, $\hat{\gamma}_4$ = kurtosis (**non-excess**, so normal returns give $\hat{\gamma}_4 = 3$). **All Sharpe inputs must be in the same periodicity** (per-bar, not annualized).

### 4.3 Deflated Sharpe Ratio (DSR)

Bailey & López de Prado (2014). DSR is PSR evaluated at a benchmark equal to the expected maximum Sharpe from $N$ trials:
$$
SR_0 = \sqrt{V[\widehat{SR}_n]}\left[(1-\gamma)\,Z^{-1}\!\left(1 - \tfrac{1}{N}\right) + \gamma\, Z^{-1}\!\left(1 - \tfrac{1}{Ne}\right)\right]
$$
$$
DSR = \widehat{PSR}(SR_0)
$$
where $\gamma \approx 0.5772$ (Euler–Mascheroni), $V[\widehat{SR}_n]$ is the variance of Sharpe estimates **across the trials**, and $N$ is the number of **effectively independent** trials. The formula is defined for $N \ge 2$; for $N = 1$, DSR reduces to PSR against 0.

**Trial accounting rules (mandatory):**
1. Maintain an append-only `trials_log.csv`: timestamp, git commit, config hash, parameters, dataset range, resulting per-bar Sharpe.
2. Every parameter set, horizon set, universe change, cost assumption change, and "quick experiment" counts.
3. Because variants are correlated, report $N$ as the raw count (conservative) **and** an effective count via clustering; gates use the raw count unless the Architect approves otherwise.
4. Harvey, Liu & Zhu (2016) argue multiple testing in factor research calls for a higher significance hurdle (t-statistic above 3.0); treat $t > 3$ on out-of-sample returns as supporting evidence.
5. **Trial budget (v2, E25).** By the minimum-backtest-length result, about 5 years of data supports at most about 45 independent trials at a target annual SR of 1. Engine 1 research is therefore capped at **$N \le 45$ logged trials**. Going past it requires the Architect's approval and a longer dataset.
6. **Haircut Sharpe (v2, E26; Harvey & Liu 2015).** With $t = \widehat{SR}_{\text{per bar}}\sqrt{T}$, two-sided $p_S$ and Bonferroni-style $p_M = 1 - (1-p_S)^N$, invert $p_M$ to the haircut $t$ and then to the haircut Sharpe. Report it next to DSR. Test fixture: $T=240$ months, $SR_{\text{ann}}=0.75$, $N=200$ gives $p_S \approx 0.0008$, $p_M \approx 0.15$ and haircut $SR \approx 0.32$.
7. **Minimum track record length** (Bailey & López de Prado 2012): $\text{MinTRL} = 1 + \big(1 - \hat\gamma_3 \widehat{SR} + \tfrac{\hat\gamma_4 - 1}{4}\widehat{SR}^2\big)\big(Z_{1-\alpha}/(\widehat{SR} - SR^*)\big)^2$ bars. Report it, and require MinTRL ≤ the available OOS length (G2).
8. **DSR test fixture (v2, E23):** per-bar SR $= 2.5/\sqrt{250}$, $T=1250$, $V = 0.5/250$, $\hat\gamma_3=-3$, $\hat\gamma_4=10$, $N=100$ gives $SR_0 = 0.113172$ and DSR $= 0.9004$. With $N = 46$, DSR $= 0.9505$.

Also report the **Probability of Backtest Overfitting** via combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado & Zhu 2017), computed over the matrix of per-bar returns for all logged variants. Use $S = 16$ blocks, which gives $\binom{16}{8} = 12{,}870$ splits; the paper misprints this as 12,780. With $\omega$ = OOS rank of the in-sample-best variant / $(N+1)$, $\lambda = \operatorname{logit}\omega$, and PBO = the share of splits with $\lambda \le 0$. v2 makes PBO a **gate** (G2) once at least 10 variants exist (E24).

### 4.4 Walk-forward design, purging, embargo, and cost stress

**Data split (pre-register before running):**
- **Research/development period:** first ~60% of history (used for design and walk-forward training).
- **Walk-forward out-of-sample (OOS):** concatenated test segments.
- **Final holdout:** last ~20% of history (or the most recent 18–24 months), **touched exactly once**, after all choices are frozen. Log the access.

**Walk-forward schemes:**
- *Anchored:* train $[0, t_k]$, test $(t_k + E,\ t_k + E + L_{\text{test}}]$.
- *Rolling:* train $[t_k - L_{\text{train}}, t_k]$, test $(t_k + E,\ t_k + E + L_{\text{test}}]$.
- Defaults (daily): $L_{\text{train}} \ge 730$ bars, $L_{\text{test}} = 90$–180 bars, step = $L_{\text{test}}$.
- **Embargo $E$:** at least the maximum lookback overlap between labels/horizons and the longest holding period; default $E = \max(\mathcal{H}) = 224$ bars (v2) is conservative; minimum $E =$ max holding horizon of any label. Warm-up bars for indicators inside a test segment may use pre-segment data only as *inputs available at that time* (never future values).

**CPCV (v2 note, E27).** Combinatorial purged CV produced lower PBO and higher DSR than walk-forward on synthetic data (Arian et al. 2024). Engine 1 has no fitted labels: its only adaptive quantities are point-in-time, so walk-forward stays the primary OOS evaluation and CSCV-PBO is the combinatorial diagnostic. CPCV becomes mandatory if any supervised model is added.

**Purged and embargoed CV** (López de Prado, 2018, Ch. 7) is required **only if** supervised labels are introduced (e.g., meta-labeling): drop training samples whose label interval overlaps the test interval, and embargo samples immediately after each test block.

**Parameter selection rule inside each fold:** choose parameters by a **stability criterion**, not the single best Sharpe: select the configuration whose neighborhood (adjacent grid values) has the highest median OOS-in-train score, and reject configurations whose neighbors collapse. Prefer the pre-registered defaults unless training evidence is strong.

**Walk-forward efficiency:** $WFE = \dfrac{\text{annualized OOS return}}{\text{annualized in-sample return}}$; report it; low WFE indicates overfitting.

**Cost stress matrix:** rerun the frozen strategy at $1\times, 2\times, 3\times$ the base $(f, s, \eta)$, plus a delayed-execution scenario (fill at close of $t+1$ instead of open) and a missed-rebalance scenario (skip 10% of rebalances at random, fixed seed).

**Robustness checks:** per-year and per-regime breakdown; block bootstrap (block length $\approx$ max horizon) confidence intervals for Sharpe and MDD; start-date sensitivity; universe perturbation (drop each asset once).

### 4.5 Statistical power note
Short samples limit certainty: detecting a modest Sharpe needs years of data. Report the PSR alongside every Sharpe and never present a point estimate alone.

### 4.6 Graduation gates (Go / No-Go)

| Stage | Entry condition | Pass criteria (all required, net of costs) | Fail action |
|---|---|---|---|
| **G0 → Backtest** | Data pipeline passes QA; lookahead test passes | — | Fix data |
| **G1: Backtest → Walk-forward OOS** | Engine 1 implemented, trial log active | Net Sharpe $> 0$ vs cash; **beats vol-targeted buy-and-hold (benchmark c) on Sharpe**, or on MDD with Sharpe no more than 0.1 lower and a trade-off Gabriel has signed off on (v2, E1–E2); beats the historical-mean null (benchmark d) on Sharpe; survives $2\times$ costs with net Sharpe $> 0$; no single year or single asset contributes $> 50\%$ of total PnL | Redesign or stop; log trial |
| **G2: Walk-forward OOS → Final holdout** | Concatenated OOS results | OOS net Sharpe $\ge 0.5$; $WFE \ge 0.5$; $DSR \ge 0.95$ (using raw $N$); **PBO $\le 0.05$ if $\ge 10$ variants (v2, E24)**; **MinTRL ≤ OOS length (v2)**; OOS $MDD \le 30\%$; positive net return at $2\times$ costs; trial count $\le 45$ | Stop / return to research; do not touch holdout |
| **G3: Final holdout → Live paper** | Parameters frozen, config hash recorded | Holdout net Sharpe $\ge 0.5$; holdout $MDD \le$ 1.5 × OOS $MDD$; holdout PSR($SR^*=0$) $\ge 0.90$ | Stop; any change after seeing holdout requires new unseen data |
| **G4: Live paper (60–90 days) → Micro-capital review** | Paper runner deployed | $\ge 60$ calendar days (prefer 90); zero unresolved reconciliation breaks; realized costs within 1.5× modeled; tracking error vs. a parallel backtest replay within pre-set tolerance; no kill-switch triggered by software faults; live paper Sharpe not significantly worse than backtest (bootstrap CI) | Extend paper or stop |
| **G5: Micro-capital** | **Gabriel's explicit written approval** + broker/legal/tax check | Separate decision; small fixed amount he can afford to lose | — |

Gate thresholds are proposed and conservative; the Architect may tighten them, never loosen them without Gabriel's approval. **Passing gates does not prove future profit.**

---

## 5. System Architecture & Python Repository Blueprint

### 5.1 Repository tree
```
quant-bot/
├── README.md
├── pyproject.toml
├── .gitignore                  # includes .env, data/, *.sqlite, logs/
├── .env.example                # variable NAMES only, no values
├── configs/
│   ├── engine1_default.yaml    # all parameters, versioned; hash recorded in runs
│   ├── costs_coinsph.yaml
│   └── risk_limits.yaml
├── data/                       # local, gitignored: raw/ and processed/
├── docs/
│   ├── MATH_SPEC.md            # Section 3 of this plan, kept in sync
│   ├── VALIDATION_PROTOCOL.md  # Section 4
│   ├── DECISIONS.md            # architecture decision records
│   └── RUNBOOK.md              # operations, halts, restart procedure
├── src/quantbot/
│   ├── config.py               # pydantic settings; loads env, never logs secrets
│   ├── data/
│   │   ├── sources_ccxt.py     # public OHLCV via ccxt (read-only)
│   │   ├── sources_alpaca.py   # Alpaca market data (paper keys)
│   │   ├── storage.py          # SQLite/DuckDB read/write
│   │   ├── cleaning.py         # 3.1 rules
│   │   └── universe.py         # point-in-time eligibility
│   ├── math_core/
│   │   ├── returns.py
│   │   ├── volatility.py       # EWMA, Garman–Klass
│   │   ├── stats.py            # robust z, MAD
│   │   ├── hmm.py              # optional, Phase 4+
│   │   └── ou.py               # Engine 2
│   ├── strategies/
│   │   ├── base.py             # interface: compute_signals(data_up_to_t) -> scores
│   │   ├── tsmom.py
│   │   ├── xsec.py
│   │   ├── regime.py
│   │   └── pairs_ou.py         # Engine 2
│   ├── portfolio/
│   │   ├── sizing.py           # 3.5
│   │   ├── constraints.py      # caps, gross <= 1
│   │   └── rebalance.py        # 3.6 band
│   ├── risk/
│   │   ├── limits.py           # R1–R8
│   │   └── killswitch.py
│   ├── backtest/
│   │   ├── engine.py           # event loop: t close -> t+1 open
│   │   ├── costs.py            # 3.8
│   │   ├── broker_sim.py
│   │   └── report.py
│   ├── execution/
│   │   ├── broker_base.py
│   │   ├── paper_alpaca.py
│   │   ├── paper_internal.py   # internal simulator for crypto using live public prices
│   │   ├── live_guard.py       # blocks live orders unless gates + approval flag
│   │   └── state_machine.py
│   ├── validation/
│   │   ├── metrics.py
│   │   ├── psr_dsr.py
│   │   ├── walkforward.py
│   │   ├── bootstrap.py
│   │   ├── trials_log.py
│   │   └── gates.py
│   └── monitoring/
│       ├── logging.py          # structured logs, secret redaction
│       ├── reconcile.py
│       └── alerts.py           # local log/file first; external alerts only if approved
└── tests/
    ├── unit/
    ├── property/               # hypothesis
    ├── integration/
    └── fixtures/               # small deterministic OHLCV samples
```

### 5.2 Python stack ($0/month)
Python 3.11+; `numpy`, `scipy`, `pandas` (or `polars`), `statsmodels` (ADF, Engle–Granger `coint`), `pydantic` / `pydantic-settings`, `duckdb` or `sqlite3`, `ccxt` (unified public OHLCV; `fetch_ohlcv`), `alpaca-py` (paper trading; paper trading also simulates crypto per Alpaca docs), `pyyaml`, `pytest`, `hypothesis`, `ruff`, `mypy`. Optional: `hmmlearn` for Option B (or implement the forward recursion directly for full control and testability). Pin versions in a lock file.

### 5.3 Data schemas

| Table | Key fields |
|---|---|
| `bars` | venue, symbol, timeframe, open_time_utc, close_time_utc, open, high, low, close, volume, quote_volume, is_filled, is_valid, ingested_at |
| `universe_membership` | as_of_date, symbol, eligible, reason, median_quote_volume_30 |
| `features` | close_time_utc, symbol, ewma_vol, rs_vol, m_h14, m_h28, m_h56, m_h112, m_h224, s_ts, z_xsec, s_combined, s_long |
| `signals` | decision_time_utc, symbol, score, regime_multiplier, run_id, config_hash |
| `target_weights` | decision_time_utc, symbol, w_raw, w_capped, w_target, w_current, band, trade_flag, reason |
| `orders` | client_order_id (idempotency key), run_id, decision_time_utc, symbol, side, type, qty, limit_price, status, submitted_at, updated_at |
| `fills` | fill_id, client_order_id, qty, price, fee, fee_asset, filled_at, liquidity (maker/taker) |
| `portfolio_snapshots` | timestamp_utc, equity, cash, positions_json, gross_exposure, drawdown, peak_equity |
| `risk_events` | timestamp_utc, rule_id (R1–R8), value, threshold, action |
| `audit_log` | timestamp_utc, event_type, payload_json (secrets redacted), prev_hash, hash (hash chain) |
| `trials_log` | Section 4.3 |
| `runs` | run_id, git_commit, config_hash, data_hash, mode (backtest/paper), started_at, ended_at |

### 5.4 Idempotent execution state machine
```
IDLE -> DATA_READY -> SIGNAL_COMPUTED -> TARGETS_COMPUTED -> RISK_CHECKED
     -> ORDERS_PLANNED -> ORDERS_SUBMITTED -> FILLS_RECONCILED -> SNAPSHOT_SAVED -> IDLE
Any state -> HALTED (R4/R5/R6) ; HALTED -> IDLE only by manual reset
```
- `client_order_id = hash(run_id, decision_time_utc, symbol, side, sequence)`. Before submitting, check whether an order with that ID already exists (locally and at the broker). Retries never create duplicates.
- Persist state transitions in SQLite within a transaction so a crash mid-cycle can resume safely.
- After every cycle, **reconcile** internal positions/cash with broker balances; mismatch beyond tolerance triggers R6.
- Single-instance lock (file lock) to prevent two runners trading the same account.

### 5.5 Determinism
Fixed random seeds; sorted iteration orders; pinned library versions; store `data_hash`. Replaying the same inputs must produce byte-identical signals, weights, and orders.

### 5.6 Live-order guard
`live_guard.py` permits real-money order submission only if **all** hold: `MODE=live`, a signed gate report for G4 exists, and an approval file created by Gabriel exists. Default builds ship with live mode removed or hard-disabled. Paper keys and live keys are different environment variables.

---

## 6. Phased Implementation Roadmap for the Developer Agent

Each phase ends with: Developer self-check → **Code Reviewer** review → **QA** independent verification → evidence attached (commands run, outputs, hashes). A phase is not "done" without QA evidence. Time estimates are rough planning aids, not commitments.

### Phase 0 — Foundations and data (≈ 3–5 days of agent work)
**Deliverables:** repo skeleton, `pyproject.toml`, `.gitignore` with `.env`, config loading, data downloaders (ccxt public OHLCV for spot crypto; Alpaca for ETFs), storage, cleaning (3.1), point-in-time universe, data-quality report.
**Tests:** OHLC validity; duplicate handling; gap filling never uses future bars; timezone/UTC close-time alignment; universe eligibility uses only past data; secret-redaction test (logs never contain env values).
**Exit gate:** QA reproduces the data-quality report from raw data; Reviewer confirms no secrets in repo (`git log -p` scan).

### Phase 1 — Math core and Engine 1 signals (≈ 4–6 days)
**Deliverables:** `returns.py`, `volatility.py`, `stats.py`, `tsmom.py`, `xsec.py`, `regime.py` (Option A), `MATH_SPEC.md`.
**Tests:**
- EWMA vs. explicit weighted-sum computation on a fixture (tolerance 1e-12).
- Garman–Klass hand-computed example.
- Annualization factors per market/timeframe.
- Signal bounds: $u \in (-1,1)$, $s \in [0,1]$.
- **Lookahead invariance:** features on truncated data == features on full data at each $t$ (hypothesis over random cut points).
- **Scale test:** multiplying all prices by a constant leaves log-return-based signals and volatility estimates unchanged. (v1 listed a separate "shift test" that was the same multiplicative test; an additive shift *does* change log returns, so that test is dropped.)
- **Time-shift test (v2):** prepending $k$ bars of history and re-indexing produces the same signals at the same timestamps once warm-up is complete.
**Exit gate:** Reviewer checks formulas against `MATH_SPEC.md` line by line; QA reruns tests.

### Phase 2 — Portfolio construction, risk, and backtester (≈ 5–7 days)
**Deliverables:** sizing (3.5), constraints, no-trade band (3.6), risk rules R1–R8, cost model (3.8), event-driven backtester with $t$ close → $t+1$ open execution, reporting.
**Tests:**
- **Cash/fee conservation:** equity change = PnL − fees − slippage, to 1e-9, for every bar.
- **No leverage / long-only invariants:** $\sum w \le 1 + \epsilon$, $w \ge -\epsilon$ always (hypothesis, random signals).
- **Execution lag:** an artificially injected perfect-foresight signal must not profit from same-bar returns (detects lookahead).
- **Band behavior:** deviations within $\delta$ produce no orders; risk exits bypass band.
- **Kill-switch:** synthetic crash triggers R4, cancels orders, halts, and stays halted.
- **Staleness/API-error halts:** simulated missing data and repeated errors trigger R5/R6.
- **Deterministic replay:** two runs produce identical outputs.
- **Zero-cost sanity:** with zero costs and constant weights, backtest equals buy-and-hold accounting.
- **Cost monotonicity:** higher costs never increase net equity for identical trades.
**Exit gate:** QA independently recomputes equity curve for a sample period from orders/fills.

### Phase 3 — Validation suite (≈ 4–6 days)
**Deliverables:** metrics, PSR, DSR, walk-forward (anchored + rolling, embargo), block bootstrap, cost-stress matrix, trials log, gate evaluator producing a signed (hashed) report.
**Tests:**
- PSR/DSR against worked examples from the literature/implementations (document source of expected values); DSR decreases as $N$ increases; PSR handles skew/kurtosis.
- Sharpe periodicity consistency test (per-bar inputs).
- Walk-forward splits: no overlap between train and test after embargo; test segments contiguous and non-overlapping.
- Holdout access logged; gate evaluator refuses G3 if holdout was accessed more than once without a new dataset.
- Trials log append-only.
**Exit gate:** QA confirms gate report is reproducible from stored runs.

### Phase 4 — Research runs for Engine 1 (≈ 3–5 days, plus compute)
**Deliverables:** pre-registered experiment plan (universe, dates, default parameters, trial budget), walk-forward results, stress results, benchmark comparison, gate G1/G2/G3 reports.
**Rules:** freeze defaults before looking at OOS; every run logged in trials; holdout touched once.
**Exit gate:** Gabriel reviews results. If gates fail, report honestly and stop or propose a mathematically justified change (counted as trials).

### Phase 5 — Paper trading runner (60–90 days)
**Deliverables:** scheduler (daily after 00:00 UTC close), internal paper simulator for crypto using live public prices and order books (records real spreads), Alpaca paper adapter for ETFs/crypto, reconciliation, monitoring, alerts (local), `RUNBOOK.md`.
**Tests:** integration tests against Alpaca paper (order submit, cancel, idempotent retry); restart-after-crash recovery; duplicate-run lock; reconciliation mismatch halt.
**Exit gate:** G4 criteria after 60–90 days; Code Reviewer + QA sign-off; **no real capital** without Gabriel's explicit approval.

### Phase 6 (optional, later) — Engine 2
Only after Engine 1 completes Phase 5. Implement OU/Kalman modules with tests: recover known $\beta$ and half-life on simulated cointegrated series; Kalman filter converges on simulated data; cointegration test false-positive rate on independent random walks near nominal; multiple-testing correction applied.

### 6.2 Implementation status (v2, 18 Dec 2026)

**Built and tested** in `quant-bot/` (66 passing tests; traceability table in its `README.md`):
- Phase 0: config with hashing, secret-redacting logs, ccxt public OHLCV, SQLite storage, cleaning rules 1–10, point-in-time universe.
- Phase 1: EWMA, Rogers–Satchell, Wilder ATR, TSMOM, overlay, regime Option A.
- Phase 2: sizing, the v2 band, R1–R8, the cost model, and an event-driven t-close → t+1-open backtester.
- Phase 3: metrics, PSR, DSR, MinTRL, haircut Sharpe, PBO/CSCV, walk-forward, bootstrap, hash-chained trials log, signed gate reports, one-shot holdout guard.
- Phase 5 groundwork: hard-disabled live guard, idempotent state machine, paper broker, run lock.

**Not built:**
- Alpaca paper adapter (needs paper keys).
- Live paper scheduler and its 60–90 day run.
- Order-book spread capture.
- HMM Option B.
- Engine 2.

**Phase 1 QA note:** the PSR/DSR, haircut Sharpe and Wilder ATR tests are pinned to published or hand-computed values. QA must still rerun them independently (Section 0, rule 6).

**First Phase 4 run (Bitstamp, 10 USD pairs, research period 2014-09-13 to 2024-07-05; holdout 2024-07-06 to 2026-12-18 not touched).** Numbers are from a backtest with a survivorship-biased static list; they are not a forecast.

| Gate | Result | Failing criteria |
|---|---|---|
| G1 | **FAIL** | Max single-asset PnL share 0.86 > 0.5. Only BTC passed the Bitstamp liquidity filter before 2018. |
| G2 | **FAIL** | PBO 0.53 > 0.05: the 12 pre-registered variants are statistically indistinguishable out of sample. |
| G3 | Not run | Holdout correctly left untouched |

- Research Sharpe was 1.43 against 0.99 for vol-targeted buy-and-hold, but the post-2021 Sharpe was only 0.62, consistent with decay (E28).
- OOS Sharpe was 1.54 with DSR ≈ 1.00, and Sharpe held at 1.07 at 3× costs.
- **Average gross exposure was only 5.8%, and realized volatility was 6.2% against a 20% target.**

**Open design question for the Architect / Gabriel:** the Section 3.5 formula multiplies each weight by $s_{i,t}$. Its median is about 0.39, so the portfolio reaches $\sigma_{\text{target}}$ only at full signal strength and normally uses about a third of its risk budget. Options:
- (a) Accept it as conservative.
- (b) Rescale, for example $s/\text{median}(s)$ capped at 1.
- (c) Use $\mathbb{1}[s>0]$ for sizing and keep $s$ only for selection.

Any change is a new logged trial on the *same* research data. It must not be judged on the holdout.

**Decision (Gabriel, 18 Dec 2026): (a) keep the conservative sizing.** The Section 3.5 formula stays as written. No new trial is logged and the config hash is unchanged. Consequences to carry forward:
- Expect realized volatility well below $\sigma_{\text{target}}$, about 6% in the first run.
- Judge Engine 1 on risk-adjusted gates (Sharpe, DSR, PBO, MDD), not on CAGR versus buy-and-hold.
- $\sigma_{\text{target}}$ is effectively a ceiling, not an operating level.

Revisiting this later counts as a new trial.

**Decision (Gabriel, 18 Dec 2026): keep PBO ≤ 0.05 as written.** The PBO criterion in G2 applies to every Engine 1 configuration, whether or not it was selected by in-sample performance. Engine 1 keeps failing G2 until its variants show real out-of-sample differences.

**Decision (Gabriel, 18 Dec 2026): the holdout stays sealed.** Ad-hoc backtests requested before G3 may run only up to the end of the research period (2024-07-05 for the Bitstamp dataset). A request to backtest into the holdout window was answered by stopping at that date.

#### Independent review, fixes, T2 and BTC backtest (18 Dec 2026, later the same day)

**Review.** A separate reviewer agent found no critical bugs, no engine-level lookahead and sound accounting. The fixes for its findings, all covered by tests (81 tests pass):

- **Holdout boundary:** frozen at the calendar date `validation.holdout_start: 2024-07-06`. A data refresh can no longer move it.
- **HoldoutGuard:** keyed by window (venue|timeframe|start date) instead of data hash, so a refresh cannot reopen a used holdout.
- **Trial count:**
  - Gates use the raw count of all Engine 1 rows in the trials log.
  - A trial row's key now includes a hash of the source code.
- **Walk-forward segments:** now labelled honestly as *not* independent out-of-sample data, since nothing is fitted. Only G3 is a true out-of-sample test.
- **Benchmarks (c) and (d):** hold the whole eligible universe and use R1. Before the fix, top-K by symbol name was a hidden bias.
- **Gap cleaning:** now causal.
  - The first g_max missing bars of a gap are filled; the rest are long-gap.
  - Filled bars are never tradable.
  - ATR skips filled bars.
- **R8 and R2:** R8 no longer blocks exits. R2 counts as a risk-driven reduction.
- **G3:** starts from fresh portfolio and risk state at the holdout start.
- **`ret_2x`:** measured on the walk-forward segments.
- **Embargo:** no research/holdout embargo, because features are causal and there are no labels.
- **New tests:**
  - an engine-level truncation lookahead test on data with gaps and staggered listings
  - a non-vacuous stale-asset test
  - gap-causality tests

**Paper runner (Phase 5, internal broker).**
- `quantbot.paper_runner` replays the backtester to the latest closed bar with `plan_last=True` and trades toward the planned weights. Paper and backtest therefore share one decision implementation.
- The cycle runs under the state machine, run lock, idempotent client order IDs, R5 stale-data blocking, R6 reconciliation halt and spread capture.
- It is not scheduled. It must not run "for real" before G3.

**Trial set T2: Coinbase venue** (pre-registered in `docs/PREREG_T2_coinbase_venue.md`). Research period 2016-03-31 to 2024-07-05. Raw trial count N = 36 at evaluation time.

| Series | Sharpe | CAGR | MDD |
|---|---:|---:|---:|
| Engine 1 | 1.65 | 9.2% | 7.2% |
| Vol-targeted B&H (c) | 0.91 | 5.5% | 20.6% |
| Historical-mean null (d) | 0.91 | 8.2% | 19.4% |
| BTC B&H | 1.19 | 81% | 84% |

- **G1 PASS.** Max single-asset PnL share fell from 0.86 to 0.41; max single-year share is 0.30.
- **G2 FAIL, on PBO alone:** PBO = 0.60 against a required ≤ 0.05. Every other G2 item passed:
  - segment Sharpe 1.32
  - DSR 0.998 at N = 36
  - WFE 0.89
  - MinTRL 557 ≤ 1980
  - net return at 2× costs > 0
- **Holdout untouched.** Per the pre-registered decision rule, no further venue or universe iteration. A PBO near 0.5–0.6 means the 12 variants are statistically interchangeable: no variant is reliably better out of sample. That is consistent with the absence of fitted parameters. Under the PBO ≤ 0.05 decision, Engine 1 cannot pass G2 with this variant grid.

**Ad-hoc BTC-only backtest, 2022-01-01 to 2024-07-05.**
- Data: Coinbase. Data after 2024-07-05 was never loaded.
- Logged as an informational trial, so the raw count is now 37. It is not a gate evaluation.
- Engine 1:
  - Sharpe 1.13, CAGR 8.2%, MDD 5.6%, total return +21.8%
  - average exposure 9%, in the market 51% of days
  - 243 trades; fees plus slippage $158 on $10k
- BTC B&H: Sharpe 0.43, CAGR 8.8%, MDD 67%, total return +23.4%.
- Vol-targeted B&H: Sharpe 0.47, MDD 19%. With one asset the historical-mean null is identical to it.
- 2022: Engine 1 −0.4% vs BTC −64%. 2023: +9.8% vs +154%.
- Bootstrap 95% CI of the per-bar Sharpe includes zero ([−0.015, 0.123]); PSR(0) = 0.97.

**Decision (Gabriel, 18 Dec 2026): start paper trading before G3.** This is an explicit exception to plan 4.6, which put paper trading after G3. The terms:

- **Account:** internal paper broker only, with no real money. Live trading stays compiled out.
- **Config:** the T2 Coinbase config.
- **Track record:** paper results are a forward test, not a gate. They do not replace G2 or G3 and cannot be used to loosen any gate.
- **Holdout:** the holdout stays sealed. The paper replay starts at the paper start date, so no portfolio PnL is ever simulated over the holdout window. Features use earlier bars only as causal warm-up.

### 6.1 Agent hand-off checklist (report at each phase completion)
Per Gabriel's shared multi-agent rules, each completion report lists: changes made, validation performed (with evidence), unresolved issues, next required action; traceability from spec section → module → test → status.

---

## 7. Known Limitations and Honest Caveats
- Historical edges decay; published anomalies often weaken after publication. Passing backtests is necessary, not sufficient.
- Crypto history is short and regime-dependent; samples may not span enough independent regimes.
- Paper trading omits market impact, latency slippage, queue position, and some fees (Alpaca documentation), so paper results overstate live results.
- Cost, spread, and slippage inputs must be **measured**, not assumed, before G4.
- Taxes, broker licensing, and regulatory status in the Philippines are not assessed here (not legal/tax advice).
- **Survivorship (v2, E14):** a backtest on today's large-cap list excludes coins that died. This bias is small for value-weighted portfolios (about 0.9% a year) but very large for equal-weighted ones (about 62% a year, Liebi & Stöckl, working paper). Engine 1 results on a static list must be read as **upper bounds**.
- **Decay (v2, E28):** plan on a 30–60% haircut to any backtested Sharpe. That range is an inference from McLean & Pontiff (2016) and Harvey & Liu (2015), not a published crypto-TSMOM estimate.
- **Evidence quality (v2):** several crypto results come from working papers. Hudson & Urquhart (2021) find no out-of-sample BTC predictability, and a 2026 replication (Pang & Wang, arXiv, not peer-reviewed) reports that a published crypto trend factor can turn net-negative after costs.
- Nothing in this plan is financial advice or a promise of profit.

---

## 8. Verified References

Sources were located via web search on 18 Dec 2026. Formula details for TSMOM (sign of past 12-month excess return × 40%/σ, EWMA with center of mass 60 days) were confirmed from a secondary summary of the paper; PSR/DSR expressions were confirmed from secondary explanations of Bailey & López de Prado. Implementers should check the original papers when accessible.

1. Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). *Time Series Momentum.* Journal of Financial Economics. https://www.sciencedirect.com/science/article/pii/S0304405X11002613 (summary: https://www.trendfollowing.com/resources/time-series-momentum/ ; formula notes: https://tradingstrategies.trade/notes/time-series-momentum.html)
2. Moreira, A., & Muir, T. (2017). *Volatility-Managed Portfolios.* The Journal of Finance. https://doi.org/10.1111/jofi.12513
3. Liu, Y., & Tsyvinski, A. (2021). *Risks and Returns of Cryptocurrency.* The Review of Financial Studies, 34(6). https://academic.oup.com/rfs/article-abstract/34/6/2689/5912024 (NBER w24877: https://www.nber.org/papers/w24877)
4. Bailey, D. H., & López de Prado, M. (2012). *The Sharpe Ratio Efficient Frontier.* Journal of Risk. SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1821643
5. Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality.* SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551 (formula explanation: https://www.marti.ai/qfin/2018/05/30/deflated-sharpe-ratio.html ; https://blckridge.com/deflated-sharpe-ratio-explained)
6. Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. *Backtest Overfitting in Financial Markets.* SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2731886
7. Harvey, C. R., Liu, Y., & Zhu, H. (2016). *… and the Cross-Section of Expected Returns.* The Review of Financial Studies. https://www.nber.org/papers/w20592
8. Lo, A. W. (2002). *The Statistics of Sharpe Ratios.* Financial Analysts Journal. https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios
9. López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley. (Purged/embargoed CV, Ch. 7; meta-labeling. Summary: https://python.financial/concepts/purged-cross-validation/)
10. Garman, M. B., & Klass, M. J. (1980). *On the Estimation of Security Price Volatilities from Historical Data.* Journal of Business. https://www.jstor.org/stable/2352358
11. J.P. Morgan / Reuters (1996). *RiskMetrics Technical Document.* https://www.msci.com/research-and-insights/paper/1996-riskmetrics-technical-document
12. Thorp, E. O. (2006). *The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market.* https://gwern.net/doc/statistics/decision/2006-thorp.pdf
13. Gârleanu, N., & Pedersen, L. H. (2013). *Dynamic Trading with Predictable Returns and Transaction Costs.* The Journal of Finance. https://onlinelibrary.wiley.com/doi/10.1111/jofi.12080
14. Corwin, S. A., & Schultz, P. (2012). *A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices.* The Journal of Finance. https://doi.org/10.1111/j.1540-6261.2012.01729.x
15. Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). *Direct Estimation of Equity Market Impact.* https://scispace.com/papers/direct-estimation-of-equity-market-impact-40xgl1xjq4
16. Engle, R. F., & Granger, C. W. J. (1987). *Co-integration and Error Correction: Representation, Estimation, and Testing.* Econometrica. https://web.archive.org/web/20170808144218if_/http:/www.med.upenn.edu/beat/docs/Engle1987.pdf
17. Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). *Pairs Trading: Performance of a Relative-Value Arbitrage Rule.* Review of Financial Studies. SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=141615
18. Avellaneda, M., & Lee, J.-H. (2010). *Statistical Arbitrage in the US Equities Market.* Quantitative Finance, 10(7). https://www.tandfonline.com/doi/full/10.1080/14697680903124632
19. Bertram, W. K. (2010). *Analytic Solutions for Optimal Statistical Arbitrage Trading.* SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1505073
20. Hamilton, J. D. (1989). *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle.* Econometrica. https://web.archive.org/web/20130810045239if_/http:/belkcollegeofbusiness.uncc.edu:80/ssguo/doc/reference/hamilton1989.pdf
21. OU half-life derivation (practitioner explanation): https://quanterlab.com/articles/stochastic-ou-process
22. Coins.ph Help Center, *How are my trading fees calculated based on the Tier Level setup?* (Tier 0: maker 0.10%, taker 0.15%). https://support.coins.ph/hc/en-us/articles/11620285112217-How-are-my-trading-fees-calculated-based-on-the-Tier-Level-setup
23. Alpaca, *Paper Trading* documentation (free; paper-only accounts available globally; lists simulation limitations). https://alpaca.markets/docs/trading/paper-trading/
24. Alpaca-py SDK, *Trading.* https://alpaca.markets/sdks/python/trading.html
25. CCXT documentation, *Fetch OHLCV (Python).* https://docs.ccxt.com/docs/examples/py/fetch-ohlcv
26. statsmodels, `coint` (Engle–Granger cointegration test). https://www.statsmodels.org/devel/generated/statsmodels.tsa.stattools.coint.html

**Added in v2 (literature review, 18 Dec 2026; verification levels in Section 2.3 and the review report):**

27. Hurst, B., Ooi, Y. H., & Pedersen, L. H. (2017). *A Century of Evidence on Trend-Following Investing.* Journal of Portfolio Management, 44(1).
28. Kim, A. Y., Tse, Y., & Wald, J. K. (2016). *Time series momentum and volatility scaling.* Journal of Financial Markets, 30.
29. Huang, D., Li, J., Wang, L., & Zhou, G. (2020). *Time series momentum: Is it there?* Journal of Financial Economics, 135(3).
30. Goyal, A., & Jegadeesh, N. (2018). *Cross-Sectional and Time-Series Tests of Return Predictability: What Is the Difference?* Review of Financial Studies, 31(5).
31. Levine, A., & Pedersen, L. H. (2016). *Which Trend Is Your Friend?* Financial Analysts Journal, 72(3).
32. Baltas, A.-N., & Kosowski, R. *Demystifying Time-Series Momentum Strategies: Volatility Estimators, Trading Rules and Pairwise Correlations.* SSRN 2140091.
33. Liu, Y., Tsyvinski, A., & Wu, X. (2022). *Common Risk Factors in Cryptocurrency.* The Journal of Finance, 77(2).
34. Dobrynskaya, V. (2023). *Cryptocurrency Momentum and Reversal.* Journal of Alternative Investments.
35. Detzel, A., Liu, H., Strauss, J., Zhou, G., & Zhu, Y. (2021). *Learning and predictability via technical analysis: Evidence from bitcoin and stock markets.* Financial Management, 50(1).
36. Hudson, R., & Urquhart, A. (2021). *Technical trading and cryptocurrencies.* Annals of Operations Research, 297.
37. Cong, L. W., Li, X., Tang, K., & Yang, Y. (2023). *Crypto Wash Trading.* Management Science, 69(11).
38. Makarov, I., & Schoar, A. (2020). *Trading and arbitrage in cryptocurrency markets.* Journal of Financial Economics, 135(2).
39. Brauneis, A., Mestel, R., Riordan, R., & Theissen, E. (2021). *How to measure the liquidity of cryptocurrency markets?* Journal of Banking & Finance, 124.
40. Cederburg, S., O'Doherty, M. S., Wang, F., & Yan, X. (2020). *On the performance of volatility-managed portfolios.* Journal of Financial Economics, 138(1).
41. Harvey, C. R., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M., & Van Hemert, O. (2018). *The Impact of Volatility Targeting.* Journal of Portfolio Management, 45(1).
42. Liu, F., Tang, X., & Zhou, G. (2019). *Volatility-Managed Portfolio: Does It Really Work?* Journal of Portfolio Management, 46(1).
43. Yang, D., & Zhang, Q. (2000). *Drift-Independent Volatility Estimation Based on High, Low, Open, and Close Prices.* Journal of Business, 73(3). Rogers, L. C. G., & Satchell, S. E. (1991). *Estimating Variance from High, Low and Closing Prices.* Annals of Applied Probability, 1(4).
44. MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2010). *Good and bad properties of the Kelly criterion.* Quantitative Finance, 10(7).
45. Shu, Y., Yu, C., & Mulvey, J. M. (2024). *Downside risk reduction using regime-switching signals: a statistical jump model approach.* Journal of Asset Management.
46. Novy-Marx, R., & Velikov, M. (2016). *A Taxonomy of Anomalies and Their Trading Costs.* Review of Financial Studies, 29(1).
47. Donohue, C., & Yip, K. (2003). *Optimal Portfolio Rebalancing with Transaction Costs.* Journal of Portfolio Management, 29(4).
48. Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017). *The Probability of Backtest Overfitting.* Journal of Computational Finance, 20(4).
49. Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2014). *Pseudo-Mathematics and Financial Charlatanism.* Notices of the AMS, 61(5).
50. Harvey, C. R., & Liu, Y. (2015). *Backtesting.* Journal of Portfolio Management, 42(1).
51. Arian, H., Norouzi Mobarekeh, D., & Seco, L. (2024). *Backtest overfitting in the machine learning era.* Knowledge-Based Systems. https://doi.org/10.1016/j.knosys.2024.112477
52. McLean, R. D., & Pontiff, J. (2016). *Does Academic Research Destroy Stock Return Predictability?* The Journal of Finance, 71(1).
53. Liebi, L., & Stöckl, S. *Survivorship bias in cryptocurrency markets* (working paper; figures from secondary summary).
