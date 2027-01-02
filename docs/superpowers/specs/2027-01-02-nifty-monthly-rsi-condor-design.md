# Technical Design Specification: NIFTY 50 Monthly RSI Iron Condor & Spread Strategy

**Date:** 2027-01-02  
**Status:** Draft (Pending User Spec Review)  
**Target Workspace:** `d:\code\sharads_intraday_option_selling_desk`  
**Phase 1 Scope:** Pure strategy core (`strategy/nifty_monthly_rsi/`) + multi-parquet historical backtester (`scripts/backtest_nifty_monthly_rsi.py`) + unit & integration tests  
**Phase 2 Scope (Deferred until backtest sign-off):** Live/Paper `NRML` execution desk (`executor.py`, `desk.py`, CLI runner, Telegram alerts, Docker Compose service)

---

## 1. Executive Summary & Strategy Philosophy

This specification defines a rule-based, defined-risk **NIFTY 50 Monthly Option Selling** strategy governed by **Daily Wilder RSI(14)** and **intraday spot breakeven adjustments**.

* **Defined Risk Only:** Every open state is either a 4-leg **1:1 Risk-Reward Iron Condor** (`IRON_CONDOR`, neutral regime) or a 2-leg **Directional Credit Spread** (`BULL_PUT` when `RSI > 60`, `BEAR_CALL` when `RSI < 40`). Naked short options are never held.
* **Continuous Monthly Roll Cycle:** Rather than sitting idle between expiry and the 1st of the calendar month, fresh cycles enter on **`E+1` (the next NSE trading day after monthly expiry) at `10:00 AM IST`**.
* **Early Roll into Next Month (`trading_dte < 5`):** Whenever an RSI regime change or intraday breakeven breach occurs with **fewer than 5 trading days remaining** (`trading_dte <= 4`) on the currently held expiry, the strategy closes all expiring legs and immediately opens the target position on the **next monthly expiry** (`~22–26` trading DTE).
* **0-DTE Avoidance (`T-1` Exit):** Untouched positions exit on **`T-1` (trading day before monthly expiry) at `15:10 IST`**, avoiding expiry-day gamma risk and SEBI's `+2%` expiry-day ELM spike.
* **Parity-First Architecture:** All domain rules live in `strategy/nifty_monthly_rsi/` behind explicit `typing.Protocol` boundaries so Phase 2 live/paper execution reuses the exact same config, state models, RSI computation, strike solver, and state machine with zero logic duplication.

---

## 2. Exact Strategy Rules

### 2.1 Monthly Expiry & Trading-Day Calendar
* **NSE Monthly Expiry Schedule:**
  * Through `2025-08-28`: **last Thursday** of the calendar month.
  * From `2025-09-01` onward: **last Tuesday** of the calendar month.
  * Holiday adjustment: If the nominal expiry falls on an NSE weekend/holiday ([strategy/holidays.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/holidays.py)), shift backward to the preceding NSE trading day.
* **Trading DTE (`trading_dte`):** Number of NSE trading days strictly after `current_date` up to and including `expiry_date` (`trading_dte == 0` on expiry day `E`, `trading_dte == 1` on `T-1`, `trading_dte == 4` is the upper edge of `trading_dte < 5`).
* **Fresh Cycle Entry (`E+1`):** Let `active_monthly_expiry` be the nearest NIFTY monthly expiry `>= current_date`. On monthly expiry day `E` itself, `trading_dte(E, E) == 0 < 5`, so the strategy stays `FLAT` (no 0-DTE exposure). On `E+1` (the next trading day after `E`), `active_monthly_expiry` advances to the new month's expiry (`~19–24` trading DTE `>= 5`), and when `FLAT` at `10:00 AM IST` the desk opens the fresh monthly cycle.
  * *Startup / First Backtest Day Behavior:* If the backtest begins mid-month while `FLAT` and `trading_dte >= 5`, default behavior waits for the first `E+1` after a completed expiry for clean full-cycle attribution (with an optional `--enter-on-first-day` flag if the caller wants immediate entry on day 1).

### 2.2 Daily 10:00 AM Provisional Wilder RSI(14)
* **Inputs:** Completed prior NSE daily closes `[C_1, ..., C_{t-1}]` (warmed up with at least 60 prior daily bars from [data/nifty_daily_10y.parquet](file:///d:/code/sharads_intraday_option_selling_desk/data/nifty_daily_10y.parquet) when available) plus **today's 10:00 AM NIFTY spot** appended as the provisional daily close `C_t`.
* **Formula:** Standard 14-period Wilder RSI via [compute_rsi14](file:///d:/code/sharads_intraday_option_selling_desk/strategy/indicators.py).
* **Regime Classification:**
  * `NEUTRAL`: `40.0 <= rsi <= 60.0` (boundary values `40.0` and `60.0` are inside the neutral band)
  * `BULL`: `rsi > 60.0`
  * `BEAR`: `rsi < 40.0`
* **Intraday Provisional RSI (for breakeven recentering):** When an intraday breakeven triggers at time `t`, provisional RSI is evaluated identically by appending the current 5m bar's spot close to the prior completed daily closes.

### 2.3 Strike & Wing Construction (`50`-pt NIFTY Grid)

All strikes are snapped to NIFTY's `50`-point strike increment (`round(x / 50) * 50`) on the selected `target_expiry`.

1. **1:1 Risk-Reward Iron Condor (`IRON_CONDOR`):**
   * **Short Strikes:** Symmetric OTM short Call (`short_ce >= spot + 50`) and short Put (`short_pe <= spot - 50`) selected closest to target absolute Black-76 delta **`target_delta = 0.28`** (configurable in `[0.15, 0.40]`; falls back to `±1.25%` OTM if delta cannot be computed).
   * **1:1 Wing Solver:** Search symmetric wing widths `W` in `50`-pt increments across `[min_wing_width, max_wing_width]` (default `100` to `2000` pts):
     * `long_ce = short_ce + W`, `long_pe = short_pe - W`
     * `ce_credit = price(short_ce) - price(long_ce)`
     * `pe_credit = price(short_pe) - price(long_pe)`
     * `net_credit = ce_credit + pe_credit`
     * `max_loss = W - net_credit`
     * Filter to valid positive-credit, positive-max-loss candidates (`net_credit > 0`, `max_loss > 0`, and `long_ce`/`long_pe` prices `>= min_wing_price = 1.0`).
     * Select `W` minimizing `|net_credit / max_loss - 1.0|` (true **1:1 Risk-Reward** where `Max Profit ≈ Max Loss ≈ W / 2`).
   * **Breakevens:**
     * `upper_be = short_ce + net_credit`
     * `lower_be = short_pe - net_credit`

2. **Directional Credit Spread (`BULL_PUT` or `BEAR_CALL`):**
   * **Case A — Conversion from Existing `IRON_CONDOR` (`trading_dte >= 5`):**
     * `RSI > 60` (`BULL_PUT`): Close the Call spread (`buy_to_cover short_ce`, `sell long_ce`) and keep the existing Put spread (`short_pe`, `long_pe`) untouched.
     * `RSI < 40` (`BEAR_CALL`): Close the Put spread (`buy_to_cover short_pe`, `sell long_pe`) and keep the existing Call spread (`short_ce`, `long_ce`) untouched.
     * **Surviving Spread Breakeven:** Re-anchored strictly to the surviving spread's own entry credit:
       * `BULL_PUT`: `lower_be = short_pe - surviving_pe_credit` (no upper breakeven)
       * `BEAR_CALL`: `upper_be = short_ce + surviving_ce_credit` (no lower breakeven)
       *(Keeping the surviving spread's own credit avoids distorting breakeven with the realized loss/gain already booked when closing the opposite side.)*
   * **Case B — Fresh Directional Spread (`FLAT → Spread`, `BULL_PUT ↔ BEAR_CALL` flip, breakeven recenter while outside `40–60`, or `trading_dte < 5` next-month roll):**
     * Short strike selected closest to `target_delta = 0.28` OTM (`short_pe <= spot - 50` for `BULL_PUT`; `short_ce >= spot + 50` for `BEAR_CALL`).
     * Long wing placed at configurable `fresh_spread_width = 400.0` pts away (`long_pe = short_pe - 400` or `long_ce = short_ce + 400`), ensuring realistic defined-risk credit (~25–35% of width) and liquid NSE strikes.
     * Breakeven: `lower_be = short_pe - spread_credit` (`BULL_PUT`) or `upper_be = short_ce + spread_credit` (`BEAR_CALL`).

### 2.4 State Machine & Priority Order

Evaluation order on each completed 5-minute bar (`bar_close_dt = bar_start_dt + 5m`, matching [scripts/backtest_orb_option_seller.py](file:///d:/code/sharads_intraday_option_selling_desk/scripts/backtest_orb_option_seller.py), so the `09:55` bar closes at `10:00` and the `15:05` bar closes at `15:10`):

1. **`T-1` Mandatory Expiry Exit (Highest Priority):**
   * If position is open **and** `trading_dte(bar_date, position.expiry) <= 1` **and** `bar_close_time >= 15:10`:
     * Close all open legs at current market prices → transition to `FLAT` (wait for `E+1` at `10:00 AM`).
2. **Daily `10:00 AM` RSI Check (Once per Trading Day on the `09:55–10:00` bar close):**
   * Compute `rsi = compute_provisional_daily_rsi(prior_daily_closes, spot_10am)`.
   * Determine target regime (`NEUTRAL` / `BULL` / `BEAR`).
   * **If `FLAT`:** Enter on `current_monthly_expiry` if `trading_dte(bar_date, current_monthly_expiry) >= 5` (first triggered on `E+1`).
   * **If `IRON_CONDOR`:**
     * `NEUTRAL` → `HOLD`
     * `BULL` (`rsi > 60`) → if `trading_dte(bar_date, pos.expiry) < 5`: close all 4 legs and open fresh `BULL_PUT` on **next monthly expiry**; else close CE legs only to convert into `BULL_PUT` on current expiry.
     * `BEAR` (`rsi < 40`) → if `trading_dte(bar_date, pos.expiry) < 5`: close all 4 legs and open fresh `BEAR_CALL` on **next monthly expiry**; else close PE legs only to convert into `BEAR_CALL` on current expiry.
   * **If `BULL_PUT` or `BEAR_CALL`:**
     * Matches current regime (`BULL_PUT` with `BULL`, or `BEAR_CALL` with `BEAR`) → `HOLD`.
     * `NEUTRAL` (`40 <= rsi <= 60`) → exit spread; open fresh 1:1 `IRON_CONDOR` on **next monthly expiry** if `trading_dte(bar_date, pos.expiry) < 5`, else on `pos.expiry`.
     * Opposite extreme (`BULL_PUT` with `BEAR`, or `BEAR_CALL` with `BULL`) → exit spread; open opposite fresh spread on **next monthly expiry** if `trading_dte(bar_date, pos.expiry) < 5`, else on `pos.expiry`.
3. **Intraday 5-Minute Breakeven Monitor (Every completed 5m bar `09:20` through `15:10`):**
   * Skip if a breakeven recenter already executed today (`recenter_count_today >= max_daily_recenters`, default `1`, preventing runaway intraday fee churn).
   * Check breach using completed 5m bar close (`spot_close`) — also reflects overnight gap-through at the `09:20` bar honestly at open/bar-close prices (no fantasy fills at exact breakeven):
     * `IRON_CONDOR`: breached if `spot_close >= upper_be` or `spot_close <= lower_be`.
     * `BULL_PUT`: breached if `spot_close <= lower_be`.
     * `BEAR_CALL`: breached if `spot_close >= upper_be`.
   * On breach:
     * Close all open legs at current bar prices.
     * Evaluate current provisional `rsi` using `spot_close`.
     * Choose `next_expiry = next_monthly_expiry(pos.expiry)` if `trading_dte(bar_date, pos.expiry) < 5`, else `pos.expiry`.
     * Immediately open the matching structure (`IRON_CONDOR` if `40 <= rsi <= 60`, `BULL_PUT` if `rsi > 60`, `BEAR_CALL` if `rsi < 40`) on `next_expiry`.

---

## 3. Architecture & Module Design (`strategy/nifty_monthly_rsi/`)

### 3.1 Module Responsibilities

| File | Responsibility | Dependencies |
| --- | --- | --- |
| `strategy/nifty_monthly_rsi/specs.py` | Frozen `NiftyMonthlyRsiConfig` dataclass (validated in `__post_init__`) & NIFTY constants (`STRIKE_STEP=50.0`, `DEFAULT_LOT_SIZE=65`, `FREEZE_QTY=1755`). | stdlib only |
| `strategy/nifty_monthly_rsi/models.py` | Lossless dataclasses (`OptionLeg`, `MonthlyPositionState`, `TransitionRecord`, `BacktestSummary`) with `.from_dict()` / `.to_dict()` preserving unknown `extra` keys. | stdlib only |
| `strategy/nifty_monthly_rsi/signals.py` | Pure functions: NSE monthly expiry calendar, `trading_dte` counter, provisional 10 AM Wilder RSI(14), symmetric CE/PE strike & 1:1 wing solver, breakeven checks, and pure state-transition planner. | `specs`, `models`, `strategy.holidays`, `strategy.indicators` |
| `strategy/nifty_monthly_rsi/pricing.py` | `OptionPriceProvider` `typing.Protocol`, `SkewBlack76PriceProvider` (5m India VIX + NIFTY Put/Call IV skew), and `HybridParquetPriceProvider` (real 1m LTPs from `final_merged_output.parquet` when monthly expiry is present + skew-B76 fallback using parquet live ATM IV). | `strategy.options_model`, `numpy`, `scipy`, `pyarrow` |
| `strategy/nifty_monthly_rsi/backtest.py` | Deterministic 5m simulator, leg-level NSE statutory costs (`calculate_trade_costs` / `calculate_long_option_costs`), defined-risk margin estimator, monthly ROI table, and slippage/skew ablation runners. | `specs`, `models`, `signals`, `pricing`, `strategy.costs` |
| `scripts/backtest_nifty_monthly_rsi.py` | CLI entrypoint supporting `--data data/nifty_vix_5m.parquet`, `--data final_merged_output.parquet`, `--capital`, `--lots`, `--slippage`, `--put-skew`, `--call-skew`, `--out-dir`, and sensitivity report output. | `strategy.nifty_monthly_rsi`, `tabulate` |

### 3.2 Pricing & Skew Calibration (`pricing.py`)
* **Skew-Adjusted IV Surface:**
  $$\text{IV}(K) = \text{clip}\Big(\text{IV}_{\text{ATM}} \cdot \big(1 + \beta_{\text{put}} \cdot \max(0, \tfrac{S - K}{S}) - \beta_{\text{call}} \cdot \max(0, \tfrac{K - S}{S})\big),\ 0.05,\ 1.50\Big)$$
  * Default parameters: `put_skew = 1.5` (a 5% OTM Put trades at `+7.5%` relative IV above ATM, e.g., `14.0%` vs `13.0%` ATM) and `call_skew = 0.5` (a 5% OTM Call trades slightly below ATM IV), plus a `--flat-iv` (`0.0 / 0.0`) ablation flag in CLI so the user can inspect exact skew sensitivity.
* **Hybrid Real-Quote Adapter (`final_merged_output.parquet`):**
  * Streams `final_merged_output.parquet` to build 5m spot bars, daily ATM IV snapshots, and an indexed 1m LTP lookup specifically for **monthly expiry contracts** (automatically present during the final ~10–12 calendar days of every month).
  * Every leg fill tags `price_source = "REAL_CHAIN" | "SKEW_B76"` so the backtest reports exact real-quote coverage %.

### 3.3 Defined-Risk Costs, Margin & ROI Model
* **Statutory Costs ([strategy/costs.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/costs.py)):**
  * Short legs use `calculate_trade_costs(entry, exit, qty, slippage_per_share=slippage)` (`₹40` RT brokerage, `0.1%` STT on sell, `0.0495%` exchange, SEBI, `0.003%` stamp on buyback, `18%` GST, `2 * slippage * qty`).
  * Long hedge legs use `calculate_long_option_costs(entry, exit, qty, slippage_per_share=slippage)` (`₹40` RT brokerage, `0.1%` STT on sell exit, stamp on buy entry, exchange/SEBI/GST, `2 * slippage * qty`).
  * Partial conversions (dropping only the CE or PE spread of an IC) book realized P&L and exact costs for the 2 closed legs immediately while keeping the 2 surviving legs open at their original entry prices.
* **Defined-Risk Margin Formula (Calibrated Against Zerodha SPAN Calculator):**
  * Verified directly on Zerodha's NIFTY monthly SPAN calculator (`NIFTY27JAN`, `650 qty`):
    * 10L Monthly IC (`W=600` / `W=800`): SPAN `₹3.63L` / `₹4.77L` (`~92–93%` of `W × qty`) + Exposure `₹6.24L` (`2%` per short leg = `4%` notional) → Total **`~₹9.9L–₹11.0L`**.
    * 10L Monthly Spread (`W=400`): SPAN `₹2.39L–₹2.45L` (`~93%` of `W × qty`) + Exposure `₹3.12L` (`2%` notional) → Total **`~₹5.5L–₹5.6L`**.
  * Formula used in backtest:
    $$\text{EstMargin} = 0.93 \times (\max(W_{\text{call}}, W_{\text{put}}) \times \text{Qty}) + 0.02 \times N_{\text{short\_legs}} \times (\text{Spot} \times \text{Qty})$$
  * Since `T-1` exits before 0-DTE, no `+2%` expiry-day ELM penalty applies.
  * Backtest reports **Peak Margin Deployed**, **Safe Capital (`Peak Margin + 2 × MaxDD`)**, **Monthly ROI % on Peak Margin**, **Monthly ROI % on Safe Capital**, and **Monthly ROI % on User Capital** (e.g., `₹20L` at safe max lots).

---

## 4. Verification & Testing Plan

### 4.1 Unit & Integration Test Suite (`tests/test_nifty_monthly_rsi_*.py`)
1. `test_nifty_monthly_rsi_specs_and_models.py`: Config validation guards (invalid RSI bounds, widths, lots) and lossless `.from_dict()`/`.to_dict()` round-trip preserving `extra` keys.
2. `test_nifty_monthly_rsi_calendar_and_rsi.py`: Monthly expiry resolution across the Aug 2025 Thu→Tue NSE transition and holiday backward shifts, `E+1` / `T-1` / `trading_dte < 5` boundary tests, and provisional 10:00 AM Wilder RSI(14) parity with `strategy/indicators.py`.
3. `test_nifty_monthly_rsi_signals.py`: 1:1 Iron Condor wing solver accuracy (`Max Profit ≈ Max Loss`), fresh directional spread builder, breakeven math (IC vs converted surviving spread), and every state machine transition:
   * `FLAT → IC` / `FLAT → BULL_PUT` / `FLAT → BEAR_CALL` on `E+1`
   * `IC → BULL_PUT` (drops CE only) and `IC → BEAR_CALL` (drops PE only) when `trading_dte >= 5`
   * `BULL_PUT ↔ IRON_CONDOR` and `BULL_PUT ↔ BEAR_CALL` direct flip
   * Early roll to **next monthly expiry** when RSI flips or breakeven breaches with `trading_dte < 5`
   * `T-1` exit at `15:10` (only when `trading_dte <= 1`, NOT closing an already-rolled next-month position)
   * Gap-through breakeven fill at actual market bar price & same-day anti-whipsaw cap (`max_daily_recenters = 1`).
4. `test_nifty_monthly_rsi_backtest.py`: End-to-end deterministic multi-month synthetic backtest verifying leg-level cost accounting (`calculate_trade_costs` + `calculate_long_option_costs`), partial-conversion P&L conservation (`sum(leg_pnls) == total_pnl`), defined-risk margin calculation, and CLI smoke test.

### 4.2 Quality & Validation Gates
1. `ruff check .` — zero warnings/errors.
2. `mypy strategy/nifty_monthly_rsi scripts/backtest_nifty_monthly_rsi.py` — zero errors.
3. `pytest -q` — full existing + new suite green.
4. Run full backtests on **both** `data/nifty_vix_5m.parquet` (`2023-11`–`2026-12`, 38 months) and `final_merged_output.parquet` (`2024-09`–`2026-03`, 19 months hybrid real-chain), presenting monthly ROI, drawdown, transition diagnostics, slippage stress (`₹0.50 / ₹1.00 / ₹1.50`), and skew ablation before deciding on Phase 2 live/paper desk implementation.
