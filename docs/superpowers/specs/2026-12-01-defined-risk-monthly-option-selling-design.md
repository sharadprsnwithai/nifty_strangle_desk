# Technical Design Specification: Defined-Risk Monthly Option Selling Desk (`NIFTY`, `RELIANCE`, `TCS`, `HDFCBANK`)

**Date:** 2026-12-01  
**Status:** Draft (Pending User Review)  
**Target Workspace:** `d:\code\sharads_intraday_option_selling_desk`  
**Target Capital Tier:** ₹75,00,000 – ₹3,00,00,000 (`₹75L–₹3 Cr`)  
**Product / Holding Horizon:** `NRML` Rolling 5–10 Trading Day Swing inside Monthly Expiry (`15–25 DTE` at entry, exit before `E-5`)

---

## 1. Executive Summary & Core Risk Philosophy

This document specifies a decoupled, defined-risk monthly option-selling platform covering **NIFTY 50** and three index-heavyweight stocks (**RELIANCE**, **TCS**, **HDFCBANK**).

Because large capital is at risk against negatively skewed option-selling payoffs, **downside assurance is enforced structurally—never delegated to ML confidence**:
1. **Defined-Risk Payoff Only:** Every position is either a 4-leg **Iron Condor** (neutral regime) or a 2-leg **Bull Put / Bear Call Credit Spread** (directional regime). Naked monthly strangles or uncovered directional shorts are prohibited.
2. **Worst-Case Loss Sizing:** Sizing uses true worst-case spread loss $(\text{Wing Width} - \text{Net Credit}) \times \text{Lot Size}$, capped at **1.5% default (`2.0%` hard ceiling)** per trade and **5.5% default (`6.0%` hard ceiling)** per directional side across all correlated positions simultaneously.
3. **ML as Edge & Calibration Filter (`Kronos` + Exogenous `LSTM`):** Machine learning predicts 10-day path excursions, directional probabilities, and realized volatility wrapped in rolling **Conformal Calibration**. It must outperform a classical `HAR-RV + IVP` baseline out-of-sample to serve live signals.
4. **NSE Compliance Hard Gates:** Hedge-first entry / short-first exit sequencing (SEBI 4x peak-margin safety), `E-5` auto-exit on stocks prior to compulsory physical-settlement margins (`E-4..E`), strict `T-2` quarterly earnings blackouts, dynamic NSE contract master lot/freeze limits, and `0.15%` STT cost accounting (effective April 1, 2026).

---

## 2. System Architecture & Module Boundaries

The system follows a **Decoupled Two-Stage Pipeline** separating GPU/PyTorch forecasting from deterministic broker execution:

```text
[ Stage A: Nightly Post-Close Pipeline — ml/monthly_forecast/ ] (Runs >= 15:45 IST)
   ├── data_loader.py       -> Daily OHLCV, India VIX, EOD/Live Option Chain IV/Skew, Global/ADR proxies, Events
   ├── kronos_engine.py     -> Kronos Monte Carlo rollouts (pred_len=10, sample_count=64) -> path quantiles & RV
   ├── exog_lstm.py         -> Lightweight 2-layer LSTM + Fusion Head -> excursion quantiles & P(Bull/Range/Bear)
   ├── baseline_har.py      -> HAR-RV + IVP challenger baseline sharing identical forecast interface
   ├── conformal.py         -> Rolling out-of-sample conformal residual calibration (85% & 90% coverage)
   └── pipeline.py          -> Purged walk-forward gate + atomic write -> data/monthly_forecast.json
                                           │
                                           ▼  (Strict JSON Contract + Staleness TTL; zero PyTorch runtime import)
[ Stage B: Daytime NRML Execution Desk — strategy/monthly_desk/ ]
   ├── forecast_reader.py   -> Validates schema, as_of_date, TTL, NaN checks (fail-closed -> NO_NEW_ENTRY)
   ├── blackout_guard.py    -> Extends strategy/event_calendar.py (Earnings T-2, Macro events, NSE F&O Ban, E-5)
   ├── spread_builder.py    -> VRP edge check, option liquidity gate, strike/wing solver & correlation sizing
   ├── spread_executor.py   -> Hedge-first entry / short-first exit via OrderManager + freeze slicing
   ├── desk.py              -> Multi-day NRML state machine, atomic persistence, 60s Kite reconciliation
   └── cli: scripts/run_monthly_desk.py
```

### 2.1 Runtime Isolation & Shared Reuse
* **Zero ML Dependency in Live Execution:** `strategy/monthly_desk/` never imports `torch`, `transformers`, or `Kronos`. Containerized execution (`Dockerfile`) stays lightweight and crash-isolated.
* **Existing Infrastructure Reused:**
  * `kite/auth.py` & `kite/client.py`: Headless RFC 6238 TOTP login, `interprocess_auth_lock`, and `TokenException` recovery.
  * `strategy/holidays.py`: NSE trading calendar and `is_market_open()` zero-hit off-market guards.
  * `strategy/event_calendar.py`: Macro blackout calendar (`Union Budget`, `RBI MPC`, `Elections`) extended with stock quarterly earnings dates and `data/macro_events.json`.
  * `strategy/order_manager.py`: `NRML` product orders, marketable `LIMIT` tick rounding (`0.05`), extended to support long hedge leg orders (`buy_hedge`, `sell_hedge`), per-underlying dynamic freeze-limit slicing, and confirmed-fill leg sequencing.
  * `strategy/costs.py`: Add/parameterize post-April-2026 NSE statutory rates (**0.15% STT** on option sales and exercised options, updated from `0.10%`) without breaking existing intraday regression tests.
  * `notifications/telegram.py`: Real-time entry/exit alerts, partial-fill escalations, reconciliation halts, and daily MTM summaries.

### 2.2 `MonthlyForecastSnapshot` JSON Contract (`data/monthly_forecast.json`)
Atomic write via `.tmp` + `os.replace`. Each ticker record (`NIFTY`, `RELIANCE`, `TCS`, `HDFCBANK`) contains:
* `as_of_date` (`YYYY-MM-DD`, must equal last completed NSE trading day)
* `generated_at_ist` (ISO-8601 timezone-aware timestamp)
* `valid_for_trade_date` (`YYYY-MM-DD`, current trading day; max TTL `18` hours from generation)
* `horizon_days`: `10`
* `spot_ref`: `float`
* `active_model`: `"kronos_exog_lstm"` or `"har_rv_baseline"` (selected automatically by walk-forward promotion gate)
* `model_health`: `"OK" | "DEGRADED" | "FAILED"`
* `excursions`:
  * `e_up_cal_85`, `e_down_cal_85` (conformal-calibrated 85% 10-day max-high / min-low fractional excursions)
  * `e_up_cal_90`, `e_down_cal_90` (conformal-calibrated 90% excursions)
* `probabilities`: `p_bull`, `p_range`, `p_bear` (summing to `1.0`, calibrated via isotonic/temperature scaling)
* `predicted_rv_10`: annualized 10-day realized volatility forecast
* `kronos_features`: `rv_kronos`, `path_dispersion`, `raw_up_q90`, `raw_down_q90`

**Fail-Closed Rule:** If `monthly_forecast.json` is missing, malformed, `valid_for_trade_date != today`, `model_health != "OK"`, or any numeric field is non-finite/non-positive where required, the execution desk sets entry eligibility to `NO_NEW_ENTRY` while continuing normal monitoring and exit management for open `NRML` positions.

---

## 3. Forecasting, Feature Engineering & Conformal Calibration (`ml/monthly_forecast/`)

### 3.1 Prediction Targets ($H = 10$ Trading Days)
Option sellers suffer from **intra-period strike breaches**, not solely expiry-day settlement. For entry close $C_t$ over the next $H = 10$ trading sessions:
* **Upside Excursion:** $E_{\text{up}, t} = \frac{\max_{k=1..10} \text{High}_{t+k} - C_t}{C_t}$
* **Downside Excursion:** $E_{\text{down}, t} = \frac{C_t - \min_{k=1..10} \text{Low}_{t+k}}{C_t}$
* **Realized Volatility:** $\text{RV}_{10, t} = \sqrt{\frac{252}{10} \sum_{k=1}^{10} \ln(C_{t+k}/C_{t+k-1})^2}$
* **Regime Label (`BULL` / `RANGE` / `BEAR`):** Let $\sigma_{10, t} = \text{RV}_{20, t} \sqrt{10 / 252}$ be the trailing 20-day realized 10-day volatility band:
  * `RANGE`: $\max(E_{\text{up}, t}, E_{\text{down}, t}) \le 1.5\,\sigma_{10, t}$ and $|\ln(C_{t+10}/C_t)| \le 0.5\,\sigma_{10, t}$.
  * `BULL`: $\ln(C_{t+10}/C_t) > +0.5\,\sigma_{10, t}$ and $E_{\text{down}, t} \le 1.25\,\sigma_{10, t}$.
  * `BEAR`: $\ln(C_{t+10}/C_t) < -0.5\,\sigma_{10, t}$ and $E_{\text{up}, t} \le 1.25\,\sigma_{10, t}$.
  * *(Any whipsaw session breaching both sides $> 1.25\,\sigma_{10, t}$ is labeled `RANGE_EXCLUDED` / `HIGH_VOL` so directional spread classifiers do not treat violent two-way whipsaws as clean directional trends.)*

### 3.2 Stage 1 — `Kronos` OHLCV Monte Carlo Extractor
* **Model:** `NeoQuasar/Kronos-small` (24.7M params) or `NeoQuasar/Kronos-base` (102.3M params), context length capped at `512` (using `lookback = 252` daily OHLCV bars per ticker).
* **Inference:** `pred_len = 10`, `sample_count = 64` stochastic trajectories per ticker.
* **Extracted Features:** `raw_up_q75`, `raw_up_q90`, `raw_down_q75`, `raw_down_q90`, `median_drift_10d`, `rv_kronos`, and path interquartile dispersion.
* **Zero-Shot First:** Begin with zero-shot inference; evaluate QLoRA fine-tuning on NSE F&O daily bars only as a controlled experiment against the `HAR-RV` baseline.

### 3.3 Stage 2 — Lightweight Exogenous `LSTM` + Fusion Head
* **Architecture Discipline (Anti-Overfitting):** 2-layer LSTM (`hidden_dim = 48`, `dropout = 0.25`, `seq_len = 20` daily steps) concatenated with the `Kronos` summary vector and fed into small MLP heads. Parameter count stays tightly bounded given the limited ~120–180 non-overlapping monthly cycles per ticker in 10–15 years of data.
* **Exogenous Inputs Kronos Lacks:**
  * India VIX close, 5-day VIX change, and VIX term slope (when available).
  * Ticker ATM IV, 60-day & 252-day IV Rank / IV Percentile (`IVP`), and $\text{VRP} = \text{IV}_{\text{ATM}} - \text{RV}_{20}$.
  * 25-delta Put/Call IV skew and Put-Call OI Ratio (`PCR`) + distance to max Call/Put OI walls.
  * Overnight global/ADR cues: prior US session Nasdaq/S&P return (relevant to TCS/NIFTY) and prior ADR move (INFY/HDFCBANK/ICICIBANK context).
  * `days_to_earnings` and `days_to_macro_event` flags.
* **Training Losses:**
  * Quantile **Pinball Loss** at $\tau \in \{0.80, 0.90\}$ for $E_{\text{up}}$ and $E_{\text{down}}$.
  * **Huber Loss** for $\text{RV}_{10}$.
  * Class-weighted **Cross-Entropy** for `(BULL, RANGE, BEAR)` followed by out-of-sample temperature/isotonic calibration.

### 3.4 Stage 3 — Rolling Conformal Calibration & Promotion Gate
* **Conformal Excursion Calibration:** Maintain a rolling window of the most recent $M = 80$ embargoed out-of-sample predictions. For target level $1 - \alpha \in \{0.85, 0.90\}$, compute nonconformity scores $s_i^{\text{up}} = E_{\text{up}, i} - \hat{E}_{\text{up}, 1-\alpha, i}$ and $s_i^{\text{down}} = E_{\text{down}, i} - \hat{E}_{\text{down}, 1-\alpha, i}$, take the empirical $(1-\alpha)(1 + 1/M)$ quantile shift $q_{1-\alpha}$, and emit:
  $$\hat{U}_{\text{cal}, 1-\alpha} = \max(0.005,\ \hat{E}_{\text{up}, 1-\alpha} + q_{1-\alpha}^{\text{up}}), \quad \hat{L}_{\text{cal}, 1-\alpha} = \max(0.005,\ \hat{E}_{\text{down}, 1-\alpha} + q_{1-\alpha}^{\text{down}})$$
* **Purged Walk-Forward CV:** Rolling expanding-window retrain with **10-trading-day purge + 5-trading-day embargo** between train, calibration, and test folds.
* **Mandatory Baseline Promotion Gate:** Every retrain benchmarks: (1) `HAR-RV + IVP`, (2) `Kronos-only`, (3) `Exog LSTM-only`, and (4) `Kronos + Exog LSTM`. `Kronos + LSTM` is promoted to `active_model` **only if** it beats `HAR-RV + IVP` on out-of-sample pinball loss, conformal interval width at equal coverage, and net-of-cost spread Sharpe; otherwise `pipeline.py` emits the `HAR-RV + IVP` baseline forecasts cleanly.

---

## 4. Spread Constructor, VRP Edge Filters & Correlation-Aware Sizing

### 4.1 Regime-to-Structure Rules
All candidate trades target the **current monthly expiry** when **remaining trading DTE is between `15` and `25` days**.
* **`IRON_CONDOR`** (Selected when `p_range >= 0.55` and `max(p_bull, p_bear) < 0.40`):
  * Short Call strike $K_{\text{SC}} \ge \max\big(\text{Spot} \cdot (1 + \hat{U}_{\text{cal}, 85}),\ K_{\text{15–20}\Delta\text{ Call}}\big)$ snapped up to exchange strike step.
  * Short Put strike $K_{\text{SP}} \le \min\big(\text{Spot} \cdot (1 - \hat{L}_{\text{cal}, 85}),\ K_{\text{15–20}\Delta\text{ Put}}\big)$ snapped down to exchange strike step.
  * Long wings $K_{\text{LC}} = K_{\text{SC}} + W_{\text{call}}$ and $K_{\text{LP}} = K_{\text{SP}} - W_{\text{put}}$, where default wing widths $W$ are `250–400 pts` for NIFTY and `~2.5%–4.0%` of spot (snapped to strike grid) for stocks, chosen to satisfy the minimum credit-to-width ratio.
* **`BULL_PUT_SPREAD`** (Selected when `p_bull >= 0.60`):
  * Short Put $K_{\text{SP}} \le \min\big(\text{Spot} \cdot (1 - \hat{L}_{\text{cal}, 90}),\ K_{\text{20}\Delta\text{ Put}}\big)$; Long Put $K_{\text{LP}} = K_{\text{SP}} - W_{\text{put}}$.
* **`BEAR_CALL_SPREAD`** (Selected when `p_bear >= 0.60`):
  * Short Call $K_{\text{SC}} \ge \max\big(\text{Spot} \cdot (1 + \hat{U}_{\text{cal}, 90}),\ K_{\text{20}\Delta\text{ Call}}\big)$; Long Call $K_{\text{LC}} = K_{\text{SC}} + W_{\text{call}}$.
* **`NO_TRADE`**: Returned when probabilities fall below thresholds or any filter below fails.

### 4.2 Mandatory VRP, Reward-to-Risk & Liquidity Gates
A candidate spread is rejected (`SKIP_*`) unless **all** pass:
1. **Volatility Risk Premium (VRP) Edge:**
   * $\text{IV}_{\text{ATM}} / \text{predicted\_rv\_10} \ge 1.10$, AND `IVP_252 >= 30`.
   * Live 10-day ATM implied move must exceed the conformal-calibrated 85% excursion envelope, AND net credit after full 4-leg/2-leg entry+exit costs (`0.15%` STT + slippage + fees) must remain strictly positive.
2. **Minimum Credit-to-Width Ratio:**
   * $\text{Net Credit} / \max(W_{\text{call}}, W_{\text{put}}) \ge 0.18$ (prevents collecting tiny premiums against wide slippage-heavy wings).
3. **Leg Liquidity & Depth Gate:**
   * Every leg (especially protective far-OTM stock wings) must show non-zero bid & ask quotes, `bid_ask_spread <= max(0.025 * mid_price, 1.50)`, strike `OI >= 5 * target_qty`, and top-5 depth sufficient to absorb order quantity without crossing multiple ticks.

### 4.3 Worst-Case Loss Sizing & Directional Correlation Buckets
* **Dynamic Contract Specs:** Query `lot_size` and freeze quantity from live Kite NFO instrument dump each morning (never hardcode lot sizes; e.g., NIFTY `65`, RELIANCE `500`, TCS `225`/`250`, HDFCBANK `650`/`750` adjust periodically per NSE circulars).
* **True Max Loss per Lot:**
  * Spread: $\text{MaxLossPerLot} = (\text{WingWidth} - \text{NetCredit}) \times \text{LotSize}$
  * Iron Condor: $\text{MaxLossPerLot} = (\max(W_{\text{call}}, W_{\text{put}}) - \text{NetCredit}) \times \text{LotSize}$
* **Per-Trade Budget:** `trade_risk_budget = 0.015 * capital` (configurable up to hard cap `0.020`).
* **Directional Correlation Buckets (NIFTY + Heavyweight Beta Protection):**
  Because RELIANCE, HDFCBANK, and TCS account for ~25% of NIFTY 50 weight, track worst-case exposure by **direction**:
  * `downside_bucket_loss` = sum of Put-side worst-case max loss across all open `IRON_CONDOR` and `BULL_PUT_SPREAD` positions.
  * `upside_bucket_loss` = sum of Call-side worst-case max loss across all open `IRON_CONDOR` and `BEAR_CALL_SPREAD` positions.
  * **Hard Ceiling:** Neither `downside_bucket_loss` nor `upside_bucket_loss` may exceed **`0.055 * capital`** (hard cap **`0.060`**).
  * **Lot Calculation:**
    $$\text{Lots} = \left\lfloor \frac{\min(\text{trade\_risk\_budget},\ \text{remaining\_applicable\_bucket\_budget})}{\text{MaxLossPerLot}} \right\rfloor$$
    If $\text{Lots} < 1$, skip cleanly (`SKIP_RISK_CAP_EXCEEDED`).
* **SEBI 50:50 Margin Buffer:** Pre-flight check via Kite `order_margins` / `basket_order_margins` ensures total blocked SPAN + Exposure across all open spreads remains $\le 45\%$ of total capital, leaving $\ge 50\%$ in cash / liquid equivalents for MTM buffer and SEBI collateral compliance.

---

## 5. `NRML` Execution Lifecycle, Partial-Fill Safety & NSE Compliance

### 5.1 Peak-Margin-Safe Sequencing (`spread_executor.py` + `OrderManager`)
SEBI enforces 4 random intraday peak-margin snapshots; holding a momentarily unhedged short leg triggers shortfall penalties.
* **Entry Order (`Hedge-First`):**
  1. Split into freeze-safe matched tranches if total qty exceeds underlying freeze limit (reusing and generalizing `_split_freeze_quantities` in [order_manager.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/order_manager.py#L34) to all NFO underlyings).
  2. For each tranche, place protective **LONG wing BUY order(s)** (`NRML`, marketable `LIMIT` with tick rounding) and poll `orders()` until `COMPLETE` (`filled_quantity == slice_qty`).
  3. Only after long wing fills confirm, submit **SHORT leg SELL order(s)** (`NRML`, marketable `LIMIT`).
  4. **Asymmetric Partial-Fill Rollback:**
     * If a long wing fails/times out with `0` fill $\to$ cancel and abort tranche cleanly (`NO` short placed).
     * If a short leg fills partially (`0 < short_filled < wing_filled`) and remainder times out $\to$ cancel unfilled short remainder and sell back only the excess un-paired wing qty (`wing_filled - short_filled`), keeping the filled spread ratio 1:1 hedged!
     * **Invariant:** Never leave `short_qty > long_qty` on any underlying at any time. If an emergency mismatch occurs, flatten excess short via `MARKET` immediately and send a `CRITICAL` Telegram alert.
* **Exit Order (`Short-First`):**
  1. Submit **BUY-TO-COVER** on SHORT leg(s) first and wait for `COMPLETE`.
  2. Only after short qty reaches `0`, submit **SELL** on LONG wing(s). If short exit partially fills, sell long wings proportionally only up to closed short qty, escalating unfilled short exits to `MARKET` on risk/cutoff triggers.

### 5.2 Entry Filters & Exit Rules
* **Daily Entry Window:** `09:45–14:45 IST` (avoids `09:15–09:44` opening spread instability).
* **No Duplicate Underlying Position:** At most 1 active multi-day spread per ticker (`NIFTY`, `RELIANCE`, `TCS`, `HDFCBANK`) at a time.
* **Exit Conditions (Evaluated every 30s during market hours; risk stops checked continuously):**
  1. **`PROFIT_TARGET`:** Unrealized spread P&L $\ge 55\%$ of initial net credit (range `50%–60%`).
  2. **`SPREAD_STOP_LOSS`:** Unrealized net spread loss $\ge \min(1.25 \times \text{initial\_credit},\ 0.55 \times \text{max\_wing\_loss})$ intraday.
  3. **`SHORT_DELTA_GUARD`:** Optional delta ceiling if short leg $|\Delta| \ge 0.45$ to avoid late-cycle gamma acceleration.
  4. **`PORTFOLIO_KILL_SWITCH`:** Realized MTD loss + live MTM drawdown $\ge 4.5\%$ of capital $\to$ flatten all open spreads short-first and lock new entries until manual reset.
  5. **`MAX_HOLD_TIME_EXIT`:** Auto-close after `10` trading days (`15:00 IST`).
  6. **`PHYSICAL_DELIVERY_E5_CUTOFF`:** Mandatory auto-close of **RELIANCE, TCS, HDFCBANK** spreads by **`14:30 IST` on `E-5`** (5 trading days before monthly last-Tuesday expiry, one full day ahead of NCL’s `E-4` 10% incremental delivery margin). NIFTY spreads exit by **`E-2` `15:00 IST`**.
  7. **`EARNINGS_BLACKOUT_T2_EXIT`:** Mandatory auto-close of any single-stock spread at **`14:30 IST` on `T-2`** before scheduled quarterly results; new entries are blocked if earnings or high-impact macro days (RBI MPC, Union Budget, Election results, FOMC) fall within the next `12` trading days.
  8. **`FO_BAN_REDUCE_ONLY`:** Daily pre-market sync of NSE F&O Security Ban list; if a held stock enters ban, block new entries/increases and permit only short-first closing exits.

### 5.3 Multi-Day State Persistence & Broker Reconciliation
* **Mode Isolation:** `data/paper_monthly_positions.json` (`PAPER` default) vs `data/live_monthly_positions.json` (`LIVE`), written atomically (`.tmp` + `os.replace`).
* **Corrupt State Guard:** Unparseable/corrupt state file raises loudly and halts trading—never silently resets to empty state.
* **Startup & 60s Reconciliation (`LIVE`):** Reconciles all open leg symbols & net quantities against `kite.positions()["net"]` and `kite.orders()`. Any unexpected manual close, broker RMS square-off, or quantity drift transitions desk state to `RECONCILE_HALTED`, sends an urgent Telegram alert, and stops new entries until resolved.

---

## 6. Historical Option-Chain Backtester, Verification & Rollout Gates

### 6.1 Realistic Option-Chain Replay Engine (`strategy/monthly_desk/backtest.py`)
* **Historical Option Chain Source (Mandatory):** Constant-IV Black-76 pricing ([options_model.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/options_model.py)) **shall not** be used for final monthly strategy sign-off because it misses IV smile, crash vega expansion, and illiquid far-OTM wings. The backtester ingests historical NSE Option Chain Bhavcopy / intraday snapshot Parquet tables (`2019–2026`, minimum covering COVID 2020, 2022–23 rate cycle, 2024 elections, and 2025–26 regimes) with actual strike prices, settlement/close/bid-ask quotes, OI, volume, and historical lot sizes.
* **Updated Friction & Costs:** Applies **0.15% STT** on sold option turnover (plus 0.15% exercise STT check if an expiry path simulation occurs), exchange turnover (`0.0495%`), SEBI (`0.0001%`), stamp duty (`0.003%`), `18%` GST, brokerage (`₹20/order × 4 legs` per cycle), and **liquidity-adjusted bid-ask slippage** (half-spread or minimum `1–2 ticks` per leg; wider penalty on single-stock wings).
* **Point-in-Time Discipline & Stress Metrics:** Uses historical earnings announcement dates, historical F&O ban dates, and purged walk-forward forecasts. Output dashboard includes:
  * Net CAGR, Sharpe, Calmar, Profit Factor, Win Rate, Average Days Held
  * **Worst 10-Day Rolling Drawdown** & **Max Simultaneous Gap Stress (-6%, -8%, -10% shock)**
  * **Peak SPAN Margin Utilization** & **Wing-Liquidity Skip Count**
  * **Model Ablation Table:** `HAR-RV + IVP` vs `Kronos-only` vs `Exog LSTM-only` vs `Kronos + Exog LSTM`

### 6.2 Automated Testing Plan (`pytest`)
1. `tests/test_monthly_forecast_contract.py`: JSON schema validation, stale/missing/NaN snapshot fail-closed behavior, zero-leakage purged walk-forward split assertions, conformal empirical coverage calibration checks.
2. `tests/test_monthly_spread_builder.py`: VRP edge rejection, credit/width `< 0.18` rejection, bid-ask/OI gate rejection, `1.5–2%` single-trade sizing, `5.5–6%` directional upside/downside bucket capping across correlated tickers, `Lots < 1` skip, and `45%` SPAN cap.
3. `tests/test_monthly_executor_and_desk.py`: Hedge-first entry / short-first exit ordering, partial-fill rollback maintaining `short_qty <= long_qty` invariant, freeze-limit multi-slice sequencing for NIFTY + stocks, `E-5` physical-settlement cutoff, `T-2` earnings blackout exit, F&O ban reduce-only mode, `4.5%` kill switch, corrupt state fail-loudly guard, and 60s Kite reconciliation mismatch halt.
4. `tests/test_monthly_backtest.py`: Multi-leg historical chain replay, `0.15%` STT accounting, E-5 exit verification, and correlation bucket tracking across all 4 tickers.

### 6.3 Four-Gate Live Capital Rollout
No large capital enters live until all four sequential gates pass:
1. **Gate 1 — Walk-Forward Backtest Approval:** 2019–2026 net-of-cost replay maintains max drawdown $\le 8\%\text{--}10\%$, conformal empirical coverage within $\pm 3\%$ of target, and `active_model` passes baseline gate.
2. **Gate 2 — Live-Quote Paper Shadow (`8–12 Weeks` / `2–3` Cycles):** Runs `PAPER` mode using live Kite bid/ask quotes (buying at ask, selling at bid) with zero unhandled exceptions, clean `E-5` exits, and clean `T-2` blackouts.
3. **Gate 3 — Micro-Live Validation (`1–2 Lots`, `1–2` Cycles):** Confirms real Kite slippage matches backtest assumptions and zero SEBI intraday peak-margin shortfalls or reconciliation mismatches occur.
4. **Gate 4 — Progressive Scale-Up:** Ramp `25% -> 50% -> 100%` of target `₹75L–₹3 Cr` allocation after clean post-cycle audits.

---

## 7. Dependencies & Packaging

* **Live Execution Container (`pyproject.toml` core):** Requires no new heavy ML packages; keeps existing `kiteconnect`, `pyotp`, `numpy`, `pandas`, `scipy`, `pyarrow`, `tzdata`.
* **Optional Forecast Research Group (`[project.optional-dependencies].ml`):** Isolates `torch`, `transformers`, `huggingface_hub`, `scikit-learn`, and `Kronos` dependencies strictly to the offline/nightly signal environment so live execution images remain small and stable.
