# Technical Design Specification: MCX Final-5–14-DTE Positional Credit Spreads (`GOLDM` / `SILVERM`)

**Date:** 2026-12-10  
**Status:** Implemented (`PAPER` Mode Default — `GOLDM` `2` Lots, Docker Ready)  
**Target Workspace:** `d:\code\sharads_intraday_option_selling_desk`  
**Product / Holding Horizon:** `NRML` Positional 2-Leg Defined-Risk Credit Spreads (`5–14` Calendar DTE at Entry, Max `1` Spread per Monthly Expiry, Exit at `<= 1` DTE)

---

## 1. Executive Summary & Empirical Rationale

Across multiple intraday backtests on MCX (`GOLDM`, `SILVERM`, `CRUDEM`)—including 1H Supertrend option selling (`-₹4.4k` to `+₹49.3k` with `-₹91.6k` DD), US-open-only option selling (`-₹93.1k` on SilverM), and US-open ORB futures/options breakouts (`-₹38.5k` to `-₹85.0k` on GoldM)—intraday MCX option strategies failed due to slow monthly theta and high turnover/CTT friction.

In contrast, restricting **defined-risk `1%–4%` OTM credit spreads** to the **final 4–10 calendar days before monthly MCX option expiry** aligned with the daily `EMA(20)` trend delivered strong risk-adjusted performance over the trailing 12-month test (`yfinance` `GC=F`/`SI=F` converted to INR, exact MCX fees + spread/impact fills):

| Instrument | Sizing | Trades (12M) | Win Rate | Gross P&L (₹) | Costs (₹) | Net P&L (₹) | PF | Max DD (₹) | Return / DD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`GOLDM`** *(Primary)* | `2 lots` (`200g`) | 19 | **89.47%** | +1,72,100.00 | 2,688.78 | **+1,69,411.22** | **4.22** | -30,137.57 | **5.62x** |
| **`SILVERM`** | `2 lots` (`10 kg`) | 18 | 77.78% | +1,09,840.00 | 3,695.38 | +1,06,144.62 | 2.10 | -32,801.52 | 3.24x |
| **`CRUDEM`** *(Excluded)* | `2 lots` (`20 bbl`) | 20 | 70.00% | +4,560.00 | 2,110.98 | +2,449.02 | 1.19 | -8,763.34 | 0.28x |

### Why Metal Correlation Matters (`GOLDM` vs `SILVERM`)
Empirical trade-log analysis ([`backtest_mcx_goldm_credit_spreads_12m.csv`](file:///d:/code/sharads_intraday_option_selling_desk/data/backtest_mcx_goldm_credit_spreads_12m.csv) vs. [`backtest_mcx_silverm_credit_spreads_12m.csv`](file:///d:/code/sharads_intraday_option_selling_desk/data/backtest_mcx_silverm_credit_spreads_12m.csv)) shows:
- **`30/31` overlapping monthly trades** entered the **same direction** (`PE+PE` or `CE+CE`).
- Monthly P&L correlation is **`0.693`**, causing losses to stack in `2026-04` (`-₹30.1k` + `-₹32.8k` = **`-₹62.9k`**) and `2026-07` (`-₹24.0k`).
- **Default Sizing Policy:** Trade **`GOLDM` alone (`2 lots`)**, OR split `1 lot GOLDM + 1 lot SILVERM` (never `2+2` unadjusted) to prevent doubled metal-reversal drawdowns.

---

## 2. Live MCX Contract Specifications & Liquidity Verification

Verified directly against live Kite Connect `kite.instruments("MCX")` and `kite.quote(...)` on **2026-12-10 at 18:39 IST**:

| Property | `GOLDM` | `SILVERM` |
| --- | --- | --- |
| **Underlying Futures Reference** | Earliest `GOLDM` FUT with `fut_expiry >= opt_expiry` *(e.g. `GOLDM27JANFUT` for `2026-12-29` opt)* | Earliest `SILVERM` FUT with `fut_expiry >= opt_expiry` *(e.g. `SILVERM27FEBFUT` for `2026-12-28` opt)* |
| **Kite Order `lot_size`** | `1` *(1 Kite unit = 1 contract)* | `1` *(1 Kite unit = 1 contract)* |
| **Contract Multiplier (P&L per ₹1 premium)** | **`10`** *(100g contract; price quoted per 10g)* | **`5`** *(5 kg contract; price quoted per 1 kg)* |
| **Option `tick_size`** | `₹0.50` | `₹0.50` |
| **Option `strike_step`** | **`₹500`** | **`₹1,000`** |
| **Next 3 Option Expiries** | `2026-12-29`, `2027-01-29`, `2027-02-26` | `2026-12-28`, `2027-01-25`, `2027-02-19` |
| **Live 1% OTM Bid/Ask Spread** | `0.25% – 0.34%` (`OI: 595–2,423`, `Vol: 2.3k–14.0k`) | `0.34% – 0.35%` (`OI: 801–3,977`, `Vol: 1.8k–14.7k`) |
| **Live 4% OTM Wing Bid/Ask Spread** | `0.33% – 0.43%` (`OI: 1,671–2,173`, `Vol: 4.9k–5.8k`) | `0.39% – 0.45%` (`OI: 389–3,456`, `Vol: 1.2k–9.2k`) |

> **Critical Implementation Guard:** Unlike NSE where `lot_size` equals the P&L multiplier (`65` for NIFTY), Kite's MCX `instruments("MCX")` sets `lot_size = 1` for `GOLDM` and `SILVERM`. Order quantities sent to Kite must use `lots` (e.g., `2`), while rupee P&L and MCX CTT/turnover calculations **must** multiply by `contract_multiplier` (`10` for `GOLDM`, `5` for `SILVERM`).

---

## 3. Exact Trading Rules

### 3.1 Signal Evaluation Schedule
- **MCX Session Hours:** `09:00 – 23:30` IST (`23:55` IST during US Standard Time).
- **Entry Decision Time:** Evaluated once daily at **`18:00 IST`** (after European/early-US price discovery, with deep live MCX liquidity), or any configured daily check window `18:00 – 21:00 IST`.
- **Exit Monitor Cadence:** Polled every **`60` seconds** during MCX market hours (`09:05 – 23:15 IST`) using live option bid/ask mid-prices (with `18:00 IST` daily baseline / intraday breach checks).

### 3.2 Entry Eligibility Gates (All Must Pass)
1. **No Existing Position:** Open positions for the target symbol `== 0` (max `1` active spread per symbol).
2. **DTE Window Gate & 1-Spread-Per-Expiry Policy:** Let `dte_cal = (opt_expiry - today).days`. Require **`5 <= dte_cal <= 14`**, AND `opt_expiry != state.blocked_expiry` (`one_trade_per_expiry = True`, blocking re-entry in the same monthly cycle after any `TP_65`, `SL_100`, or `EXPIRY_T_MINUS_1` exit).
   - *December 2026 live `GOLDM` window:* (`2026-12-29` expiry) → **Dec 15 – Dec 24, 2026** (`14` to `5` DTE).
3. **Metal Clash / Portfolio Cap Gate:** Production deployment runs **`GOLDM` only (`2 lots`)** to avoid `0.693` precious-metal correlation stacking with `SILVERM`.
4. **Liquidity & Spread Gate:** Both short and long strikes must have non-zero top-of-book bid & ask, `ask - bid <= max_allowed_spread_pct * mid` (default **`1.5%`**), and `OI >= 100`.

### 3.3 Trend Filter (`EMA(20)` on Underlying Futures Daily Closes)
Maintain a rolling daily series constructed from historical daily bars of the active underlying futures contract (continuous back-adjusted or rolling front-contract matching `fut_expiry >= opt_expiry`) appended with today's live futures `LTP` at `18:00 IST`:
- Compute `EMA_20` (`span=20, adjust=False`) over `>= 40` prior daily closes.
- **Bullish Signal → `BULL_PUT_SPREAD` (`PE`):**
  $$\text{Spot}_{\text{now}} > \text{EMA}_{20, t} \quad \text{AND} \quad \text{EMA}_{20, t} > \text{EMA}_{20, t-1}$$
- **Bearish Signal → `BEAR_CALL_SPREAD` (`CE`):**
  $$\text{Spot}_{\text{now}} < \text{EMA}_{20, t} \quad \text{AND} \quad \text{EMA}_{20, t} < \text{EMA}_{20, t-1}$$
- **Flat / Transition:** If `Spot` and `EMA(20)` slope disagree → **NO ENTRY**.

### 3.4 Strike Solver & Minimum Credit Gate
Let `step` be the verified instrument strike step (`500` for `GOLDM`, `1000` for `SILVERM`) and `round_strike(x) = round(x / step) * step`:
- **For `BULL_PUT_SPREAD` (`PE`):**
  - `short_strike = round_strike(Spot * 0.99)` *(~1% OTM)*
  - `long_strike  = round_strike(Spot * 0.96)` *(~4% OTM)*
  - Guard: if `long_strike >= short_strike`, set `long_strike = short_strike - step`.
- **For `BEAR_CALL_SPREAD` (`CE`):**
  - `short_strike = round_strike(Spot * 1.01)` *(~1% OTM)*
  - `long_strike  = round_strike(Spot * 1.04)` *(~4% OTM)*
  - Guard: if `long_strike <= short_strike`, set `long_strike = short_strike + step`.
- **Minimum Credit & Risk-Reward Sanity:**
  - `entry_credit = short_fill_price - long_fill_price`
  - Require `entry_credit >= max(10.0, 0.05 * (abs(short_strike - long_strike)))` so fees never dominate the spread.

### 3.5 Exit Rules (First Trigger Wins)
Evaluate current mark-to-market spread buyback cost:
$$\text{spread\_buyback} = \text{short\_ask} - \text{long\_bid}$$
1. **Profit Target (`TP_65`):** Trigger when `spread_buyback <= (1.0 - 0.65) * entry_credit` (`<= 0.35 * entry_credit`, capturing 65% of max credit).
2. **Stop-Loss (`SL_100`):** Trigger when `spread_buyback >= 2.00 * entry_credit` *(caps net spread loss at `~1.0×` initial credit, well below max wing width)*.
3. **Mandatory Pre-Expiry Square-Off (`EXPIRY_T_MINUS_1`):** Trigger at `>= 18:00 IST` when `(opt_expiry - today).days <= 1` (or anytime on expiry day), avoiding MCX expiry-day settlement/devolvement risk onto futures.

---

## 4. Execution Sequencing, Risk & Architecture Boundaries

### 4.1 Margin-Safe Order Sequencing (`NRML`)
1. **Entry Sequencing (Hedge-First):**
   - Place `BUY` marketable `LIMIT` order on the **`long_strike`** (`4%` OTM protective wing) first (`tick = 0.50`, small buffer above ask).
   - **Only after** `kite.order_history(long_order_id)` confirms `COMPLETE` with full filled qty, place `SELL` marketable `LIMIT` order on **`short_strike`** (`1%` OTM short leg).
   - *Failure Recovery:* If the short leg fails/rejects after retries, immediately flatten the long hedge leg (or alert & halt) so no naked directional option exposure remains accidentally—never leave an unhedged short leg.
2. **Exit Sequencing (Short-First):**
   - Place `BUY` marketable `LIMIT` order on **`short_strike`** first to close the margin-consuming short obligation.
   - **Only after** `short_strike` buyback confirms `COMPLETE`, place `SELL` marketable `LIMIT` order on **`long_strike`**.
3. **Partial-Fill & Crash-Safe Reconciliation:**
   - Persist spread state (`status`, `opt_expiry`, `fut_symbol`, `short_tsym`, `long_tsym`, `entry_credit`, `lots`, `long_filled_qty`, `short_filled_qty`, `short_exit_price`, `long_exit_price`, `unresolved_order_id`, `blocked_expiry`, `closed_trades`) atomically via `.tmp` + `os.replace` to `data/mcx_goldm_spread_state.json`.
   - On startup and every `60s`, confirm any `unresolved_order_id` is terminal before retrying, reconcile against `kite.positions()` (`net` `NRML` quantities on `MCX`), and record completed spreads to `data/mcx_goldm_spread_ledger.csv`.

### 4.2 Implemented Module Layout (`strategy/mcx_spreads/`)
- `strategy/mcx_spreads/`
  - `specs.py`: `@dataclass(frozen=True)` `McxSpreadInstrumentSpec` (`GOLDM`, `SILVERM`), `contract_multiplier`, `strike_step`, `tick_size`, and `compute_mcx_spread_leg_charges`.
  - `models.py`: `@dataclass` `McxSpreadConfig`, `SpreadPositionState` with lossless `.from_dict()` / `.to_dict()`.
  - `signals.py`: Pure functions for MCX session hours, active option expiry pairing (`fut_expiry >= opt_expiry`), `EMA(20)` trend, `1%–4%` OTM strike solver, and liquidity/credit gates.
  - `executor.py`: `Protocol`-backed `McxSpreadExecutor` (`NRML` hedge-first entry / short-first exit, `tick = 0.50`, wing rollback, non-terminal deferral, weighted exit fill accounting).
  - `desk.py`: `McxGoldmSpreadDesk` orchestrator + `JsonStateStore` persistence + `append_trade_ledger` + `notifications/formatters.py` Telegram alerts.
- Entrypoint: `scripts/run_mcx_goldm_spread_desk.py` (`--paper` default, `--symbol GOLDM`, `--lots 2`, `--poll 60`).
- Kite API Desk Backtest: `scripts/backtest_goldm_desk_kite.py` (drives actual `McxGoldmSpreadDesk` against continuous Kite `GOLDM` data).

---

## 5. Statutory Cost & Margin Profile

### 5.1 MCX Option Transaction Costs (`GOLDM` `2 lots` example)
- Brokerage: `₹20` per leg order (`₹80` per 2-leg spread round-trip)
- CTT: `0.05%` on **SELL** turnover (`entry_short` + `exit_long`)
- Exchange + Clearing: `0.0418%` on total turnover
- SEBI: `0.0001%` on turnover; Stamp Duty: `0.003%` on **BUY** turnover; GST: `18%` on `(Brokerage + Exchange + SEBI)`
- Across 19 spreads/year in the `GOLDM` backtest, total fees + spread impact were only **`₹2,688.78`** (`1.56%` of gross P&L).

### 5.2 Approximate Margin Requirement (SPAN + Exposure)
- Because the spread is **defined-risk**, MCX SPAN recognizes the long `4%` OTM hedge, reducing margin dramatically vs. naked futures/options:
  - `GOLDM` (`2 lots` = `200g`, `~4%` wing width `~₹4,000–₹4,500` pts): `~₹60,000 – ₹1,00,000` margin blocked (verify exact live requirement via `kite.order_margins()` prior to entry).

---

## 6. Validation Results & Phased Rollout Checklist

1. **Unit, Integration & Static Verification (Passed):**
   - `pytest -q`: **`326 passed`** (including `tests/test_mcx_spreads_*.py` and `tests/test_backtest_goldm_desk_kite.py`).
   - `ruff check .`, `mypy` (`0` errors across 16 source files), `uv lock --check`, and `docker compose config -q` passed.
2. **Actual-Desk Kite & Out-of-Sample Empirical Results (`GOLDM`, `2 lots`, `5–14 DTE`, `TP 65%`, `one_trade_per_expiry=True`):**
   - **Kite 5M (`2026-07-11` – `2026-12-10`):** `5` trades, **`100.0%` win**, **+₹89,501.99** net (`Costs ₹688.01`).
   - **Kite 7M (`2026-05-11` – `2026-12-10`):** `7` trades, **`85.71%` win**, **+₹73,446.81** net (`PF 3.46`).
   - **OOS `yfinance GC=F` (`Dec 2025 – May 2026`):** `5` trades, `80.0%` win, **+₹43,023** (`PF 2.12`).
   - **OOS Prior Year (`Dec 2024 – Dec 2025`, low-vol `19.5%` HV):** `11` trades, `63.6%` win, **+₹4,912** (`PF 1.07`).
3. **Paper / Dry-Run Cycle (December 2026 Expiry):**
   - Run `mcx-goldm-spread-desk` in `--paper` mode during **`2026-12-15` – `2026-12-28`** against live Kite `MCX` option quotes and verify `kite.order_margins()`, actual bid-ask slippage, and `T-1` (`2026-12-28`) exit behavior before considering live capital.
4. **Live Rollout (After Paper Verification):**
   - Start with `1 lot GOLDM` (`NRML`), verify P&L reconciliation & Telegram alerts across 1–2 monthly cycles, then scale to `2 lots GOLDM`.
