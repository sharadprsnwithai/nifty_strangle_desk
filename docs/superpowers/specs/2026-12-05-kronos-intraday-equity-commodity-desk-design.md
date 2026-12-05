# Technical Specification: Hybrid Kronos + Exogenous LSTM Intraday Forecasting & Defined-Risk Option Selling Engine (NSE Equities/Index + MCX Commodities)

**Date:** 2026-12-05  
**Version:** 2.1 (Verified, Commodity-Extended & Hybrid Exogenous LSTM/LightGBM + Conformal Calibration)  
**Status:** Ready for Implementation Review  
**Target Workspace:** `d:\code\sharads_intraday_option_selling_desk`  
**Broker / Data Feed:** Zerodha Kite Connect (`NSE`, `NFO`, `MCX`) + KiteTicker WebSocket  

---

## 1. Objective, Operating Modes & Asset Universe

### 1.1 Goal
Generate probabilistic intraday price trajectory and excursion-envelope forecasts using **Kronos** on `15-minute` OHLCV bars across **NSE Index/Equities** and **MCX Commodities**, and optionally execute **defined-risk directional credit spreads** with strict exchange compliance and portfolio-level risk controls.

### 1.2 Operating Modes (Configurable Independently per Segment)
| Mode | Behavior |
| :--- | :--- |
| `PREDICT_ONLY` | Runs data pipeline + Kronos Monte Carlo inference, writes atomic JSON forecast reports (`prob_up`, `prob_down`, `median_close`, `L10`, `U90`, `regime`, `block_reasons`), and pushes Telegram summary alerts. Places zero orders. |
| `PAPER` | Runs full signal, strike-selection, liquidity, sizing, and simulated order/SL lifecycle against live quotes via `OrderManager(mode="PAPER")`. |
| `LIVE` | Executes live defined-risk credit spreads via Kite Connect (`OrderManager(mode="LIVE")`), gated by pre-flight compliance, peer-desk locks, and startup broker reconciliation. |

*(Recommended rollout: run `MCX` commodities in `PREDICT_ONLY` → `PAPER` before enabling `LIVE` execution.)*

### 1.3 Trading & Forecasting Universe

| Segment | Instruments | Forecasting Input | Execution Vehicle | Default Mode |
| :--- | :--- | :--- | :--- | :--- |
| **NSE Index** | `NIFTY 50` | `NSE:NIFTY 50` spot 15m bars | `NFO` Weekly Credit Spreads (CE/PE) | `PAPER` / `LIVE` |
| **NSE Momentum Equities** | Active F&O constituents of `NIFTY200 MOMENTUM 30` (~23–25 eligible stocks after filtering non-F&O, `fo_secban.csv`, and corporate-action/earnings blackouts on `T`/`T+1`) | `NSE:<SYMBOL>` corporate-action-adjusted 15m bars | `NFO` Monthly Credit Spreads (CE/PE) | `PAPER` / `LIVE` |
| **MCX Liquid Commodities** | **Energy:** `CRUDEOILM` (or `CRUDEOIL`), `NATGASMINI` (or `NATURALGAS`)<br>**Bullion:** `GOLDM` (or `GOLD`), `SILVERM` (or `SILVER`) | Active near-month `MCX` continuous back-adjusted Futures 15m bars | `MCX` Near-Month Options-on-Futures Credit Spreads (`NRML`) | `PREDICT_ONLY` / `PAPER` |
| **MCX Forecast-Only (Optional)** | `COPPER`, `ZINC` | Active near-month `MCX` continuous back-adjusted Futures 15m bars | None (options too illiquid; intraday forecast signal only) | `PREDICT_ONLY` |

---

## 2. Multi-Session Execution Schedule (IST & US DST-Aware)

NSE and MCX have fundamentally different trading hours, liquidity regimes, and global macro catalysts. They **must not** share a single `pred_len` or inference batch.

### 2.1 Session A — NSE Index & Momentum Equities (`09:15–15:30` IST, `25` × 15m bars/day)
| Time (IST) | Action |
| :--- | :--- |
| **08:40 – 09:05** | **Pre-Market Warmup:** Download `NFO` instrument dump, NSE F&O ban list (`https://nsearchives.nseindia.com/content/fo/fo_secban.csv`), Nifty200 Momentum 30 constituents, NSE sector map, earnings/corporate-action calendar (`T`, `T+1`), and check `strategy/holidays.py` + `strategy/event_calendar.py` (Union Budget, RBI MPC, Elections). Pre-fetch and cache `509` historical 15m bars (up to `T-1` close) and prior-completed `ATR_14,daily` for all eligible symbols (respecting Kite's `3 req/s` historical limit). |
| **09:15 – 10:00** | **Open Stabilization:** Aggregate `09:15`, `09:30`, and `09:45` 15m bars live from **KiteTicker WebSocket** (avoiding Kite REST's 5–30s candle-finalization lag at `10:00:05`). |
| **10:00:05** | **NSE Inference & Entry:** Stitch `509 + 3 = 512` bars; run Kronos NSE batch (`pred_len = 21`, timestamps `10:00` through `15:00` covering action up to `15:15` close); publish `data/kronos_forecast_nse.json`; execute passing spreads. |
| **10:00 – 15:15** | **Live Risk Monitoring:** Tick/1s monitoring of net spread MTM SL, resting catastrophe SL-L, 15m candle spot invalidation, trailing cost lock, profit targets, and `-2.0%` portfolio kill-switch. |
| **15:15:00** | **Mandatory NSE Square-Off:** Close all open NSE legs (`short-first` exit sequence). |

### 2.2 Session B — MCX Commodities (Two-Window Intraday Architecture)
MCX non-agri contracts trade **`09:00–23:30` IST** during **US Daylight Saving Time** (Mar–Nov, `58` × 15m bars/day) and **`09:00–23:55` IST** during **US Standard Time** (Nov–Mar, `59` full 15m bars + 10m final bar `23:45–23:55` = `60` bars/day). Forecasting 13+ hours continuously from 10:00 AM across NYMEX/COMEX open and US macro releases degrades accuracy; therefore MCX is split into **two independent intraday sessions**, with US DST detected dynamically via `ZoneInfo("America/New_York")`:

#### Window B1 — MCX Day Session (Asian / European Hours)
| Time (IST) | Action |
| :--- | :--- |
| **08:40 – 08:55** | **Pre-Market Warmup:** Download `MCX` instrument dump, resolve active near-month futures + matching option expiry, load `508` historical 15m bars (back-adjusted across contract rolls) + prior-completed `ATR_14,daily` + US macro/EIA calendar. |
| **09:00 – 10:00** | **Open Stabilization:** Build `4` completed 15m bars (`09:00`, `09:15`, `09:30`, `09:45`) from KiteTicker WebSocket. |
| **10:00:05** | **MCX Day Inference & Entry:** Stitch `508 + 4 = 512` bars (~`8.5–8.8` MCX trading days); run Kronos MCX Day batch (`pred_len = 28`, timestamps `10:00` through `16:45` → `17:00` close); publish `data/kronos_forecast_mcx_day.json`. |
| **17:00:00** | **Mandatory Day-Session Square-Off:** Exit all MCX Day legs **before** NYMEX/COMEX open and US macro data releases. |

#### Window B2 — MCX Evening Session (US Overlap — Primary Commodity Liquidity)
| Regime | US DST (Mar–Nov, close `23:30`) | US Standard Time (Nov–Mar, close `23:55`) |
| :--- | :--- | :--- |
| **Trigger Time (IST)** | **`18:30:05`** | **`19:15:05`** |
| **Lookback / Horizon** | `lookback = 512`, `pred_len = 16` (`18:30`–`22:15` → `22:30` close) | `lookback = 512`, `pred_len = 16` (`19:15`–`23:00` → `23:15` close) |
| **Forecast Output** | `data/kronos_forecast_mcx_eve.json` | `data/kronos_forecast_mcx_eve.json` |
| **Mandatory Square-Off** | **`22:30:00` IST** (50m before Zerodha `23:20` MIS cutoff) | **`23:15:00` IST** (30m before Zerodha `23:45` MIS cutoff) |

#### Mandatory MCX Catalyst / Event Blackouts
- **EIA Weekly Petroleum Status Report** (Wednesdays `10:30 AM ET` = `20:00 IST` DST / `21:00 IST` Std): Block new `CRUDEOIL`/`CRUDEOILM` entries within `±30m` and force-exit open Crude legs `10m` prior.
- **EIA Natural Gas Storage Report** (Thursdays `10:30 AM ET`): Block new `NATURALGAS`/`NATGASMINI` entries within `±30m` and force-exit open NatGas legs `10m` prior.
- **US CPI, Non-Farm Payrolls (NFP), FOMC Rate Decision:** Block new entries across **all MCX Bullion & Energy** contracts for that session window (or exit `15m` prior to release).
- **Special / Truncated Exchange Sessions** (e.g., NSE Muhurat Trading, US Bank Holidays with early COMEX/NYMEX close): Skip live execution (`PREDICT_ONLY` allowed with warning flag).

---

## 3. Data Pipeline, Alignment & Context Window Geometry

### 3.1 Input DataFrame Contract (`x_df`)
Every symbol passed to Kronos must have exact columns:
```text
['open', 'high', 'low', 'close', 'volume', 'amount']
```
and paired timezone-naive IST `pd.Series` timestamps (`x_timestamp`, `y_timestamp`).

| Asset Class | `volume` Handling | `amount` Handling (Not Returned by Kite API) | History Adjustment |
| :--- | :--- | :--- | :--- |
| **NIFTY 50 Spot** | `0.0` (safe: Kronos normalizes with `std + 1e-5`) | `0.0` | Index spot (no splits) |
| **NSE Equities** | Exchange 15m traded volume | Synthesized: `((high + low + close) / 3.0) * volume` | Corporate-action adjusted (splits/bonuses); drop symbol if adjustment discontinuity detected (`> 25%` overnight jump matching corporate action) |
| **MCX Futures** | Active futures 15m contract volume | Synthesized: `((high + low + close) / 3.0) * volume * contract_multiplier` | **Continuous Back-Adjusted Roll Stitching** across monthly/bi-monthly expiry switches using additive or ratio adjustment at the roll bar so contango/backwardation jumps never enter `x_df` |

*(Consistency Rule: the exact `amount` formula above must be used identically in both `finetune_csv` training data and live inference.)*

### 3.2 Equal-Length Batch Hygiene & Missing-Bar Policy
Because Kronos `predict_batch` requires identical lookback lengths across all DataFrames in a batch:
1. Build an exact expected exchange session timestamp grid (`512` bars ending at the trigger bar-start minus 15m).
2. Reindex each symbol's history onto the grid.
3. If `≤ 3` bars are missing (e.g., brief illiquidity/circuit), forward-fill `close` into `open/high/low/close` and set `volume = 0, amount = 0`.
4. If `> 3` bars are missing, or if the final completed bar (`09:45` / `18:15` / `19:00`) is stale/incomplete after a 5-second WebSocket/REST reconciliation retry, **exclude that symbol** from the batch and log `DATA_INCOMPLETE`.

### 3.3 Kite Rate-Limit Compliance Architecture
- Kite Connect enforces **3 req/s** on `historical_data`, **1 req/s** on `quote`, and **10 req/s** on orders.
- All `509` (NSE) / `508` (MCX) historical bars and daily ATRs are **cached pre-market** (throttled at `≤ 2.5 req/s`).
- Live intraday candles are built from **KiteTicker WebSocket** ticks (zero historical API calls at `10:00:05`), reserving REST bandwidth exclusively for option-chain quotes (`kite.quote` batched up to 100–200 symbols/call at `≤ 1 req/s`) and order placement.

---

## 4. Hybrid 3-Stage Forecasting Pipeline (`Kronos` + `Exogenous LSTM` / `LightGBM` + Conformal Calibration)

Kronos is a strong univariate OHLCV sequence backbone, but it cannot see volatility skew, India VIX, option-chain positioning, `USD/INR`, `DXY`, or futures term structure. The forecasting stage therefore uses a **3-stage hybrid pipeline** (matching the architecture in [2026-12-01-defined-risk-monthly-option-selling-design.md](file:///d:/code/sharads_intraday_option_selling_desk/docs/superpowers/specs/2026-12-01-defined-risk-monthly-option-selling-design.md#L76-L113)), gated by an automated **4-way walk-forward promotion test**.

### 4.1 Stage 1 — Kronos OHLCV Trajectory Backbone
- **Tokenizer:** `NeoQuasar/Kronos-Tokenizer-base` (`max_context = 512`)
- **Predictor:** `NeoQuasar/Kronos-small` (24.7M params — recommended default for low-latency multi-sample batching) or `NeoQuasar/Kronos-base` (102.3M params)
- **Batch Separation:** Run **separate GPU batches** per segment/horizon:
  - `NSE`: `lookback = 512, pred_len = 21`
  - `MCX_DAY`: `lookback = 512, pred_len = 28`
  - `MCX_EVE`: `lookback = 512, pred_len = 16`
- **Mandatory Fix for Probabilistic Trajectory Extraction:**
  > **Critical API Constraint:** In upstream `shiyu-coder/Kronos`, `KronosPredictor.predict_batch(..., sample_count=N)` averages the `N` sampled paths internally inside `auto_regressive_inference` and returns **only 1 mean DataFrame per symbol**. Calling it as-is destroys the empirical distribution needed for `Prob_up`, `Prob_down`, `L10`, and `U90`.
  - Implement `predict_paths_batch(...)` in `ml/kronos_intraday/kronos_engine.py` using either:
    1. **(Preferred)** A thin subclass/fork of `auto_regressive_inference` returning the raw inverse-normalized tensor of shape **`(num_symbols, sample_count, pred_len, 6)`** *before* averaging across `sample_count`, OR
    2. **(Fallback)** Replicating each symbol `sample_count` times in `df_list` and calling `predict_batch(..., sample_count=1)` in VRAM-safe mini-batches (128–256 trajectories/chunk).
  - Use **`sample_count = 128`** (configurable `100–200`), `T = 1.0`, `top_p = 0.9`, with deterministic logged RNG seed per session (`seed = YYYYMMDD * 10 + session_id`).
- **Kronos Summary Vector (Passed to Stage 2):** `[raw_prob_up, raw_prob_down, median_return, raw_e_up_q85, raw_e_up_q90, raw_e_down_q85, raw_e_down_q90, kronos_rv, path_dispersion]`.

### 4.2 Stage 2 — Exogenous `LSTM` + `LightGBM` Challenger (Direct Option-Seller Targets)

#### Direct Supervision Targets (Over Intraday Horizon `H = pred_len`)
Never train the LSTM to forecast raw next-bar prices (which collapses to a lagging random walk). Predict the exact quantities that control option-selling P&L:
1. **Intra-Session Fractional Excursions:**
   - `E_up = (max_{t=1..H}(High_t) - S0) / S0`
   - `E_down = (S0 - min_{t=1..H}(Low_t)) / S0`
   - Learned as **residual adjustments** on top of Stage 1 Kronos `raw_e_up_q90` / `raw_e_down_q90` via **Pinball (Quantile) Loss** at `τ ∈ {0.85, 0.90}`.
2. **Session Realized Volatility (`RV_session`):** Annualized realized volatility across the `H` intraday 15m bars via **Huber Loss** (feeds the VRP filter).
3. **3-Class Regime Label (`BULL` / `RANGE` / `BEAR`):** Let `σ_H` be the trailing 20-session realized horizon move:
   - `RANGE`: `max(E_up, E_down) <= 1.4 × σ_H` and `|ln(C_end / S0)| <= 0.45 × σ_H`.
   - `BULL`: `ln(C_end / S0) > +0.45 × σ_H` and `E_down <= 1.2 × σ_H`.
   - `BEAR`: `ln(C_end / S0) < -0.45 × σ_H` and `E_up <= 1.2 × σ_H`.
   - *(Two-way whipsaw sessions breaching both sides `> 1.2 × σ_H` are masked as `WHIPSAW_EXCLUDED` so directional classifiers do not confuse violent reversals with trends.)*
   - Trained with class-weighted **Cross-Entropy** followed by out-of-sample **temperature / isotonic calibration**.

#### Exogenous Inputs Kronos Lacks (Strictly Point-in-Time at Trigger Bar)
| Segment | Exogenous Sequence (`15m` bars) | Static Snapshot Features at Trigger |
| :--- | :--- | :--- |
| **NSE (`seq_len = 28`: prior 25 bars + today's 3 bars)** | `India VIX` 15m level & return, `NIFTY 50` 15m return, symbol relative return vs `NIFTY`, normalized volume ratio, rolling intraday RV | Overnight gap `(open_0915 / prev_close - 1)`, opening-45m range `/ ATR_14,daily`, ATM IV, `VRP = IV_ATM - RV_20`, 25Δ Put/Call skew, PCR & distance to intraday max Call/Put OI walls *(masked cleanly when unavailable)*, prior US `SPX`/`NDX` overnight return |
| **MCX (`seq_len = 32`: last 8 hours of 15m bars)** | **`USD/INR`** 15m return & trend *(critical: MCX is INR-priced while COMEX/NYMEX is USD)*, **`DXY`** & US 10Y yield return, cross-commodity ratios (`GOLD/SILVER`, `CRUDE/NATGAS`), normalized contract volume | Active futures calendar spread `(near - next) / near` (contango/backwardation), ATM IV & `VRP`, cyclical IST time (`sin/cos` minute-of-day), US-overlap flag, `hours_to_EIA`, `days_to_option_expiry` |

#### Model Architectures & Anti-Overfitting Discipline
- **Model A — Lightweight Exogenous `LSTM` + Fusion MLP (`ml/kronos_intraday/exog_lstm.py`):**
  - 2-layer LSTM (`hidden_dim = 48`, `dropout = 0.25`, `LayerNorm`, AdamW `weight_decay = 1e-4`, early stopping) processing the exogenous sequence, concatenated with the Stage 1 Kronos summary vector + static snapshot features, feeding three compact task heads (Quantile Excursion Residual, Huber RV, 3-Class Regime).
  - **Cross-Sectional Pooling:** Train **pooled segment models** (one pooled model across NSE F&O symbols with sector/liquidity features; one pooled model across MCX Energy/Bullion with asset-class embedding) rather than isolated per-stock LSTMs, scaling training rows by `~25–30×`.
  - **Inference Latency:** `< 20 ms` across all ~35 symbols on GPU (`< 100 ms` on CPU) — negligible at `10:00:05`.
- **Model B — Tabular `LightGBM` Fusion Challenger (`ml/kronos_intraday/fusion_lgbm.py`):**
  - Takes the identical Stage 1 Kronos summary vector + engineered rolling exogenous statistics (`1h`, `4h`, `1d` returns, slopes, volatilities) + static snapshot features.
  - Native missing-value handling (robust when option skew or live global feeds hiccup) and strong regularization on limited intraday session counts.

### 4.3 Stage 3 — Rolling Conformal Calibration, Fine-Tuning & 4-Way Promotion Gate
- **Rolling Conformal Calibration (`ml/kronos_intraday/conformal.py`):**
  - Maintain a rolling buffer of the most recent `M = 100` embargoed out-of-sample sessions per window (`NSE`, `MCX_DAY`, `MCX_EVE`).
  - For target coverage `1 - α = 0.90`, compute nonconformity residuals `s_i^up = E_up,i - E_hat_up,90,i` and `s_i^down = E_down,i - E_hat_down,90,i`, apply the empirical `(1 - α)(1 + 1/M)` quantile shift `q_90`, and emit calibrated price boundaries:
    - `U90_cal = S0 × (1 + max(0.002, E_hat_up,90 + q_90^up))`
    - `L10_cal = S0 × (1 - max(0.002, E_hat_down,90 + q_90^down))`
  - Guarantees empirical `≈ 90%` non-breach coverage even when volatility regimes shift faster than retraining cadence.
- **Kronos Fine-Tuning (`finetune_csv`):** Train separate domain checkpoints (`kronos-nse-15m` on 3 years of broad **Nifty 200 F&O** to avoid Momentum-30 survivorship bias; `kronos-mcx-15m` on 3 years of back-adjusted continuous MCX futures). Always compare against zero-shot Kronos first.
- **4-Way Purged Walk-Forward Promotion Gate:** Purged by `1` trading day + `2`-day embargo between train, calibration, and test folds. Every retrain benchmarks all four challengers out-of-sample net of NSE `0.15%` STT / MCX `0.05%` CTT, brokerage, GST, and bid-ask slippage:
  1. `baseline_orb_har` (`ORB + HAR-RV + IVP`)
  2. `kronos_only` (Stage 1 + Conformal)
  3. `kronos_lgbm` (Stage 1 + LightGBM + Conformal)
  4. `kronos_exog_lstm` (Stage 1 + Exogenous LSTM + Conformal)
  - The winner on **out-of-sample Pinball Loss, Brier Score, Conformal Interval Width at equal 90% coverage, and Net Spread Sharpe** is automatically promoted to `active_model`; if no ML model beats `baseline_orb_har`, the pipeline falls back cleanly to `baseline_orb_har`.

---

## 5. Signal Aggregation, Regime Gates & Prediction Contract

For each symbol `i`, let the `N = 128` generated paths be `{P_{i,1}, ..., P_{i,N}}` over `t ∈ [1..pred_len]`, and let `S0` be the completed trigger candle close (`09:45` close for NSE & MCX Day; `18:15` or `19:00` close for MCX Evening).

### 5.1 Distribution Statistics & Calibrated Outputs
1. **Stage 1 Raw Kronos Statistics** (from `N = 128` paths):
   - `raw_prob_up = mean(C_end > S0)`, `raw_prob_down = mean(C_end < S0)`
   - `median_close = percentile(C_end, 50)`, `p10_close = percentile(C_end, 10)`, `p90_close = percentile(C_end, 90)`
   - `MaxHigh_k = max_t(high_{k,t})`, `MinLow_k = min_t(low_{k,t})` → `U90_raw = percentile(MaxHigh, 90)`, `L10_raw = percentile(MinLow, 10)`
2. **Stage 2/3 Final Calibrated Signals (Consumed by Execution Desk):**
   - Calibrated 3-class probabilities `p_bull`, `p_range`, `p_bear` (summing to `1.0`, from `active_model`).
   - Conformal-calibrated boundaries `L10_cal`, `U90_cal` and `predicted_rv` (annualized session RV forecast).
   - *(When `active_model == "kronos_only"`, `L10_cal`/`U90_cal` are conformal-calibrated Stage 1 boundaries and `p_bull`/`p_bear` map directly from `raw_prob_up`/`raw_prob_down`.)*
3. **Prior-Day Volatility Reference (Units-Consistent):**
   - `ATR_14,daily` computed strictly on the **14 prior completed daily candles** (excluding today's forming bar).
   - `atr14_pct = ATR_14,daily / S0`
   - `range_to_atr = (U90_cal - L10_cal) / ATR_14,daily` *(dimensionless on both sides)*.

### 5.2 Session Anchor & Directional Trade Gate
- **Intraday Reference Benchmark (`RefAnchor`):**
  - `NIFTY 50` Spot (zero volume): **Intraday TWAP** (`09:15–10:00` mean typical price `(H+L+C)/3`), consistent with [directional_orb_desk.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/directional_orb_desk.py#L102-L108).
  - `NSE Equities` & `MCX Futures` (real traded volume): **Session VWAP** from session open (`09:15` NSE; `09:00` MCX Day; `18:00/19:00` US open anchor or full-day VWAP for MCX Evening — explicitly configured as `mcx_eve_vwap_anchor: "US_OPEN"`).
- **Regime Classification:**
  - **Volatility Expansion Veto (`NO_TRADE_HIGH_VOL`):** Block if `range_to_atr > k_max`, where default `k_max` is:
    - `1.6` for NSE (`10:00–15:15`)
    - `1.4` for MCX Day (`10:00–17:00`)
    - `1.8` for MCX Evening (`4h` US overlap)
  - **BULLISH (Bull Put Spread):** `p_bull >= 0.65` *(or `raw_prob_up >= 0.70` in `kronos_only` mode)* **AND** `S0 > RefAnchor` **AND** `range_to_atr <= k_max`.
  - **BEARISH (Bear Call Spread):** `p_bear >= 0.65` *(or `raw_prob_down >= 0.70` in `kronos_only` mode)* **AND** `S0 < RefAnchor` **AND** `range_to_atr <= k_max`.
  - **RANGE / NEUTRAL:** Otherwise (`NO_TRADE` for directional spreads; emitted in forecast JSON for analytics and optional future iron-condor extension).
- **Pre-Execution Staleness & Spot-Drift Guard:**
  - Fail closed (`NO_NEW_ENTRY`) if `model_health != "OK"`, `now - forecast_generated_at > 90s`, any numeric field is `NaN`/non-finite, live spot/futures `S_live` drifted `> 0.25 × ATR_14,daily` from `S0`, or `S_live` flipped across `RefAnchor`.

### 5.3 Atomic Forecast JSON Contract (`data/kronos_forecast_<session>.json`)
Both NSE and MCX pipelines write an atomic JSON file (`write tmp → os.replace`) consumed by the execution desk and Telegram notifier:
```json
{
  "schema_version": "2.1",
  "session": "MCX_EVE",
  "generated_at_ist": "2026-12-05T19:15:18+05:30",
  "ttl_seconds": 90,
  "active_model": "kronos_exog_lstm",
  "model_health": "OK",
  "model_checkpoint": "kronos-mcx-15m-v1",
  "sample_count": 128,
  "pred_len": 16,
  "seed": 202612052,
  "forecasts": [
    {
      "symbol": "CRUDEOILM",
      "segment": "MCX",
      "underlying_contract": "MCX:CRUDEOIL26DECFUT",
      "execution_enabled": true,
      "S0": 5842.0,
      "ref_anchor_type": "VWAP",
      "ref_anchor": 5818.5,
      "probabilities": { "p_bull": 0.71, "p_range": 0.17, "p_bear": 0.12 },
      "median_close": 5895.0,
      "L10_cal": 5758.0,
      "U90_cal": 5998.0,
      "predicted_rv": 0.295,
      "kronos_raw": {
        "prob_up": 0.7656,
        "prob_down": 0.2266,
        "L10": 5765.0,
        "U90": 5990.0,
        "rv": 0.285
      },
      "atr14_daily": 165.0,
      "range_to_atr": 1.45,
      "regime": "BULLISH",
      "trade_eligible": true,
      "block_reasons": []
    }
  ]
}
```

---

## 6. Option Strike Selection, Liquidity & Exchange Execution Rules

### 6.1 Expiry Selection & Devolvement / Delivery Avoidance
| Segment | Active Expiry | Mandatory Roll Trigger | Reason |
| :--- | :--- | :--- | :--- |
| **NIFTY 50** | Current weekly expiry (Tuesday; prior trading day if holiday) | **`0 DTE` (Expiry day)** → roll to next weekly expiry | Avoids extreme afternoon gamma (matches [option_chain.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/option_chain.py#L172-L205)) |
| **NSE Momentum Stocks** | Current monthly expiry (last Tuesday) | **`E-5` (≤ 5 trading days to expiry)** → roll to next monthly expiry (skip if next-month fails liquidity) | Avoids NSE/Zerodha `E-4..E` staggered physical delivery margins (`10%→100%`) |
| **MCX Commodities** | Active near-month option contract (mapped to its underlying futures) | **`E-3` (≤ 3 trading days before option expiry)** → roll to next option expiry (skip if next expiry fails liquidity) | Avoids Zerodha `E-2` (25%), `E-1` (50%), `E-0` (100% / 50% CTM) devolvement margins & 7:00 PM auto-square-offs |

### 6.2 Local Greeks & Conflict-Free Strike Selection
Kite Connect does not provide IV or Delta. Extend [options_model.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/options_model.py#L9-L84) with a **Black-76 IV solver (Brent's method) + analytical Delta**, using **active futures / put-call-parity implied forward price** (not cash spot), `r = 0.065`, and continuous trading-minute DTE (`375 min/day` NSE; `870/895 min/day` MCX).

**Resolved Precedence Between `L10_cal`/`U90_cal` and Delta (`[0.10, 0.25]`):**
- **Bullish Setup (Short PE):**
  1. Find `K_env`: nearest standard strike `≤ L10_cal`.
  2. Find `K_delta`: nearest standard strike with `Delta >= -0.25` (i.e., `|Delta| <= 0.25`).
  3. Pick the **safer (further OTM)** strike: `K_short = min(K_env, K_delta)`.
  4. Validate `|Delta(K_short)| ∈ [0.10, 0.25]` and `bid(K_short) >= min_short_premium`. If violated → **`NO_TRADE`**.
- **Bearish Setup (Short CE):**
  1. Find `K_env`: nearest standard strike `≥ U90_cal`.
  2. Find `K_delta`: nearest standard strike with `Delta <= +0.25`.
  3. Pick the **safer (further OTM)** strike: `K_short = max(K_env, K_delta)`.
  4. Validate `|Delta(K_short)| ∈ [0.10, 0.25]` and `bid(K_short) >= min_short_premium`. If violated → **`NO_TRADE`**.
- **Mandatory Protective Wing (`K_long`, Defined Risk):**
  - **NIFTY 50:** `200–300 pts` further OTM (`~1.0–1.5 × ATR_14,daily`).
  - **NSE Stocks:** `3%–5%` further OTM (snapped to standard strike step, capped so wing has non-zero offer depth).
  - **MCX Commodities:** `~1.5–2.0 × ATR_14,daily` further OTM (snapped to MCX strike step).
- **Volatility Edge (VRP) & Minimum Credit Filter:**
  - Require `short_IV / predicted_rv >= 1.05` (do not sell underpriced volatility).
  - Require `net_credit = bid(K_short) - ask(K_long) >= max(0.15 × wing_width, 3 × est_roundtrip_costs_per_unit)` so taxes and slippage never eat the spread edge.

### 6.3 Segmented Liquidity Filters (Checked on Both Short Leg & Wing)
| Filter | NIFTY 50 (`NFO`) | NSE Stocks (`NFO`) | MCX Commodities (`MCX`) |
| :--- | :--- | :--- | :--- |
| **Max Bid-Ask Spread** | `≤ max(1.5%, 2 ticks)` | `≤ max(4.0%, 2 ticks)` | `≤ max(3.5%, 2 ticks)` |
| **Min Absolute OI** | `≥ 500 lots` | `≥ 250 lots` | `≥ 100 contracts` |
| **Intraday Activity** | Today's traded volume `> 0` | Today's traded volume `> 0` | Today's traded volume `> 0` |
| **Order-Book Depth** | Top-5 depth `≥ 2× order qty` | Top-5 depth `≥ 2× order qty` | Top-5 depth `≥ 2× order qty` |
| **Tick Size** | Dynamic from `kite.instruments("NFO")` (`₹0.05`) | Dynamic (`₹0.05`) | Dynamic from `kite.instruments("MCX")` (`₹0.05` Energy; **`₹0.50` Bullion**) |

### 6.4 Order Execution, Product Types & MCX Quantity Safety

1. **Order Types (No `SL-M` / No Unprotected `MARKET`):**
   - `SL-M` is banned on NSE options (`NSE/FAOP/49677`) and blocked on MCX options.
   - All entries and exits use **marketable `LIMIT` orders** (tick-rounded protection buffer, e.g., `2%–5%` or `3–5 ticks`, with a 3-step chase/re-price loop on partial/unfilled orders) via [order_manager.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/order_manager.py#L108-L128).
   - Catastrophe protection on the short leg uses a resting **`SL` (Stop-Loss Limit)** order (`trigger = 2.0 × short_entry`, `limit = trigger + 5% buffer`, tick-rounded).
2. **Product Types:**
   - **NFO (`NIFTY` & Stocks):** `MIS` (or `NRML` if configured).
   - **MCX Options:** **`NRML` uniformly** across all commodities (Zerodha blocks `MIS` on Gold/Silver/Base Metals and charges `₹50 + 18% GST` per auto-squared-off MIS order; our desk enforces mandatory time square-off well before exchange close).
3. **Mandatory Spread Leg Sequencing (Margin & Orphan Protection):**
   - **Entry:** Place & confirm full fill of **BUY protective wing (`K_long`) FIRST** → then **SELL short leg (`K_short`)** (captures exchange spread margin benefit and avoids margin rejections). If short leg fails or partially fills after retries, trim excess long wing quantity so legs stay `1:1`.
   - **Exit:** Place & confirm full fill of **BUY-TO-COVER short leg (`K_short`) FIRST** → cancel resting catastrophe SL-L → then **SELL protective wing (`K_long`)**.
4. **CRITICAL — Kite Connect MCX `quantity` vs. Contract Point Multiplier:**
   - On `NFO`, `kite.place_order(quantity=lots * lot_size)` and `point_multiplier = lot_size` (dynamic from `kite.instruments("NFO")`).
   - On `MCX`, `kite.instruments("MCX")` reports **`lot_size = 1`**, meaning **`quantity = lots`** (passing `quantity=1` trades 1 contract). **Never multiply `quantity` by barrels/grams when placing an MCX order**, but **ALWAYS multiply by the physical contract point multiplier** when computing rupee P&L, margin, and position sizing:

| MCX Contract | Underlying Futures | Kite `place_order` `quantity` per 1 Lot | Rupee Point Multiplier (`₹` per `₹1` option move / lot) | Option Tick Size |
| :--- | :--- | :---: | :---: | :---: |
| `CRUDEOILM` | `CRUDEOIL` | `1` | **`₹10`** (10 bbl) | `₹0.05` |
| `CRUDEOIL` | `CRUDEOIL` | `1` | **`₹100`** (100 bbl) | `₹0.05` |
| `NATGASMINI` | `NATURALGAS` | `1` | **`₹250`** (250 mmBtu) | `₹0.05` |
| `NATURALGAS` | `NATURALGAS` | `1` | **`₹1,250`** (1,250 mmBtu) | `₹0.05` |
| `GOLDM` | `GOLD` | `1` | **`₹10`** (100g, quoted `/10g`) | `₹0.50` |
| `GOLD` | `GOLD` | `1` | **`₹100`** (1 kg, quoted `/10g`) | `₹0.50` |
| `SILVERM` | `SILVER` | `1` | **`₹5`** (5 kg, quoted `/kg`) | `₹0.50` |
| `SILVER` | `SILVER` | `1` | **`₹30`** (30 kg, quoted `/kg`) | `₹0.50` |

*(Always verify `tick_size` and active symbol mappings dynamically from `kite.instruments("MCX")` at warmup and fail closed if an unknown MCX symbol is missing from the multiplier registry.)*

---

## 7. Risk Management, Position Sizing & Exit Rules

### 7.1 Dual-Bound Position Sizing (Exact Formula)
For every candidate credit spread:
- `point_multiplier` = `lot_size` (NFO) or physical contract multiplier (MCX table above)
- `sl_loss_per_lot` = `(0.60 × net_entry_credit + est_roundtrip_cost_per_unit) × point_multiplier`
- `worst_case_loss_per_lot` = `((wing_width - net_entry_credit) + est_roundtrip_cost_per_unit) × point_multiplier`

```text
lots_by_sl   = floor((0.005 × total_capital) / sl_loss_per_lot)        # 0.5% risk to SL
lots_by_wing = floor((0.015 × total_capital) / worst_case_loss_per_lot) # 1.5% worst-case gap cap
lots         = min(lots_by_sl, lots_by_wing, max_lots_by_free_margin)
```
- **Hard Floor Rule:** If `lots < 1`, **SKIP THE TRADE** (never round up to 1 lot above risk limits).
- **Freeze-Quantity Slicing:** Slice orders exceeding exchange per-order freeze limits across both NIFTY (already in [order_manager.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/order_manager.py#L78-L93)), NSE stock options, and MCX contracts, respecting the `10 orders/sec` SEBI API cap.

### 7.2 Portfolio Concurrency, Correlation & Daily Kill-Switch
- **Concurrency Caps:**
  - Max **`1`** `NIFTY 50` spread
  - Max **`3`** `NSE` stock spreads (max `1` per NSE sector)
  - Max **`2`** `MCX` commodity spreads active per window (max `1` Energy + max `1` Bullion)
- **Net Directional Concentration Cap:** Max **`3`** concurrent positions sharing the same directional bias (`BULLISH` or `BEARISH`) across `NIFTY 50 + NSE Momentum Stocks` (prevents correlated momentum-factor drawdowns).
- **Daily Portfolio Kill-Switch:** Compute live **realized + unrealized net P&L** (net of NSE `0.15%` STT / MCX `0.05%` CTT, brokerage, exchange fees, stamp duty, GST, and slippage via an extended [costs.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/costs.py)). If daily net P&L hits **`≤ -2.0%` of capital**, immediately square off all open spreads and halt new entries for the rest of the day.

### 7.3 Stop-Loss, Profit-Taking & Trailing Rules (Credit Spread Basis)
All premium rules are evaluated on **net spread mark-to-market cost** (`ask(K_short) - bid(K_long)`):

| Rule | Weekly NIFTY & Near-Expiry MCX | Monthly NSE Stocks (`6–25 DTE`) |
| :--- | :--- | :--- |
| **Net Spread Hard SL** | Exit spread if MTM spread cost `≥ 1.60 × net_entry_credit` | Exit spread if MTM spread cost `≥ 1.60 × net_entry_credit` |
| **Resting Broker Catastrophe Cap** | Resting `SL-L` on short leg at `2.0 × short_entry` (protects against process/network outage) | Resting `SL-L` on short leg at `2.0 × short_entry` |
| **Underlying Invalidation SL** | Exit immediately if underlying closes past `K_short` on a completed `15m` bar | Exit immediately if underlying closes past `K_short` on a completed `15m` bar |
| **Trailing Cost Lock** | Once net spread decays **`40%`**, move net-spread SL to breakeven (`1.00 × net_entry_credit`) | Once net spread decays **`25%`**, move net-spread SL to breakeven (`1.00 × net_entry_credit`) |
| **Take-Profit Target** | Close spread at **`65%`** net credit decay | Close spread at **`35%`** net credit decay |
| **Mandatory Time Exit** | `15:15:00 IST` (NSE) / `17:00:00 IST` (MCX Day) / `22:30 or 23:15 IST` (MCX Eve) | `15:15:00 IST` |

---

## 8. Workspace Integration, Regulatory Compliance & Reliability

1. **Reuse Existing Desk Modules:**
   - Auth & token auto-refresh: `kite/client.py`, `kite/auth.py`
   - Broker position reconciliation: `kite/positions.py`
   - Order execution, tick rounding & freeze slicing: extend `strategy/order_manager.py` (add `MCX` exchange handling, `SL` limit orders, and generic per-symbol freeze quantities)
   - Black-76 pricing & fractional DTE: extend `strategy/options_model.py` (add IV solver, analytical Delta, MCX trading-minutes calendar)
   - Event & holiday calendars: extend `strategy/event_calendar.py` & `strategy/holidays.py` (add corporate earnings `T`/`T+1` + US EIA/CPI/NFP/FOMC schedules)
   - Cost accounting: extend `strategy/costs.py` (update NSE option sell STT to `0.15%` and add MCX option sell CTT `0.05%` + MCX exchange fees)
   - Notifications: `notifications/telegram.py` (publish intraday NSE & MCX prediction tables + trade/SL alerts)
2. **Peer-Desk Symbol Locking:** Before entering any `NIFTY` spread, check `get_active_orb_symbols()` and `get_active_strangle_symbols()` in [option_chain.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/option_chain.py#L17-L66) (and expose `get_active_kronos_symbols()` back to them) so parallel desks on the same Kite account never collide on the same strike/contract.
3. **Crash Recovery & Atomic State:** Persist every open spread (`legs`, `order_ids`, `entry_prices`, `sl_order_id`, `trailed_to_cost`, `session`) atomically to `data/kronos_desk_state.json`; reconcile against `kite.positions()` and `kite.orders()` on startup and every `60s`.
4. **SEBI / Kite API Compliance:** Run live order placement exclusively from a whitelisted **Static IPv4** configured in the Kite Connect developer console; enforce `≤ 10 orders/sec` pacing and zero unguarded market orders.

---

## 9. Implementation Architecture & Module Checklist

```text
ml/kronos_intraday/                   # Stage A: GPU / PyTorch Forecast Process (zero broker order access)
├── universe_loader.py                # NSE Nifty50 + Momentum30 (F&O + ban + earnings/sector) & MCX contract resolver
├── data_builder.py                   # Pre-market historical cache, WebSocket 15m bar builder, MCX continuous roll stitcher
├── kronos_engine.py                  # Stage 1: Un-averaged N=128 path sampler per session (NSE / MCX_DAY / MCX_EVE)
├── exog_features.py                  # Point-in-time exogenous feature builder (VIX/skew/PCR/gap for NSE; USDINR/DXY/spreads for MCX)
├── exog_lstm.py                      # Stage 2A: Pooled 2-layer Exogenous LSTM + Fusion Head (Pinball/Huber/CE losses)
├── fusion_lgbm.py                    # Stage 2B: LightGBM tabular fusion challenger sharing identical target/feature interface
├── baseline_har.py                   # Classical ORB + HAR-RV + IVP challenger baseline
├── conformal.py                      # Stage 3: Rolling M=100 conformal residual calibration + 4-way walk-forward promotion gate
├── signal_aggregator.py              # TWAP/VWAP + ATR ratio gate + atomic JSON writer (data/kronos_forecast_<session>.json)
└── finetune_prep.py                  # Chronological walk-forward CSV exporter for finetune_csv (separate NSE & MCX pools)

strategy/kronos_intraday_desk/        # Stage B: Deterministic Execution Desk (zero PyTorch runtime import)
├── forecast_reader.py                # Schema validation, TTL & spot-drift staleness guard (fail-closed)
├── greeks_chain.py                   # Local Black-76 IV/Delta solver, conflict-free strike/wing & liquidity filter
├── spread_sizer.py                   # Dual-bound (SL + wing) sizing, MCX multiplier map, sector/direction/concurrency caps
├── spread_executor.py                # Hedge-first entry, short-first exit, SL-L catastrophe leg, orphan/partial-fill recovery
├── mcx_calendar.py                   # US DST session clock + EIA Crude/NatGas + US CPI/NFP/FOMC blackout engine
└── desk.py                           # Multi-session state machine (NSE, MCX_DAY, MCX_EVE), 60s reconciliation, kill-switch

scripts/
├── run_kronos_forecast.py            # CLI for PREDICT_ONLY / scheduled batch forecasting (NSE + MCX)
└── run_kronos_desk.py                # CLI for PAPER / LIVE multi-session desk execution
```

### Verification Gate Before Live Deployment
1. **Unit tests (`pytest`):** Un-averaged path tensor shapes (`(B, 128, pred_len, 6)`), zero-leakage exogenous sequence alignment (no future bar / VIX / USDINR leakage), LSTM & LightGBM forward/loss/missing-feature handling, conformal quantile shift math, `ATR` dimensionless ratio gate, `NIFTY` TWAP vs equity/MCX VWAP, `L10_cal`/`U90_cal` vs Delta conflict precedence, MCX `quantity=lots` vs rupee multiplier math, hedge-first / short-first sequencing, and partial-fill orphan recovery.
2. **4-Way Walk-Forward Backtest:** Minimum 12 months out-of-sample across both NSE and MCX comparing `baseline_orb_har`, `kronos_only`, `kronos_lgbm`, and `kronos_exog_lstm` net of full STT/CTT and bid-ask slippage; confirm conformal `L10_cal`/`U90_cal` empirical breach rate is calibrated near `~10%` and promoted model strictly outperforms baseline.
3. **Shadow / Paper Soak:** Minimum 10 live market sessions in `PREDICT_ONLY` (commodities) and `PAPER` (NSE + MCX) verifying WebSocket bar timing, end-to-end GPU latency (`< 15s` at `10:00:05`, including `< 20ms` LSTM/LightGBM fusion), and zero order-rejection or reconciliation anomalies.
