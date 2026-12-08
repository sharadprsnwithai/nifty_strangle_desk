# Technical Specification: High-Beta F&O Stock ORB 4-ITM Option Buying Desk

**Date:** 2026-12-08  
**Version:** 1.0  
**Status:** Ready for Implementation Review  
**Branch:** `feature/stock-option-buying`  
**Target Workspace:** `d:\code\sharads_intraday_option_selling_desk`  
**Broker / Data Feed:** Zerodha Kite Connect (`NSE`, `NFO`)

---

## 1. Objective & Operating Modes

### 1.1 Goal
Build a dedicated intraday **Stock ORB Option Buying Desk** (`stock_orb_buyer_desk`) that:
1. Identifies and maintains the **Top 20 high-beta, liquid NSE F&O stocks** (excluding indices).
2. Evaluates each stock using the exact **09:20–09:30 Range-Break + Trend/Momentum** rules from `orb-option-seller-desk` (`strategy/orb_option_seller_desk.py`).
3. On a breakout signal, buys the **4-ITM** (4 strike steps In-The-Money from ATM) monthly option (`CE` on `BULL`, `PE` on `BEAR`).
4. Exits purely on **+50% option premium gain**, **-10% option premium stop-loss**, optional portfolio daily max-loss cap, or **15:10 IST EOD square-off** (max 1 trade per stock per day, no reversal).

### 1.2 Operating Modes
| Mode | Behavior |
| :--- | :--- |
| `PAPER` (default) | Simulates option buys/sells using live Kite `ltp`, `historical_data`, and `instruments("NFO")` via `OrderManager(mode="PAPER")`. Persists state to `data/stock_orb_buyer_paper_state.json`. |
| `LIVE` | Places real `BUY` (entry) and `SELL` (exit) orders on `NFO` via `OrderManager(mode="LIVE")`, with fill verification, timeout cancellation, broker long-position adoption, and periodic net-position reconciliation. Persists state to `data/stock_orb_buyer_state.json`. |

---

## 2. Package Architecture (`stock_orb_buyer_desk/`)

Following `python-solid-architecture` and matching `etf_rotation_desk/`, the desk is decomposed into single-responsibility modules behind a clean orchestrator:

| Module | Responsibility |
| :--- | :--- |
| `stock_orb_buyer_desk/__init__.py` | Public package exports (`StockOrbBuyerDesk`, `HighBetaScreener`, `StockOrbConfig`). |
| `stock_orb_buyer_desk/models.py` | Lossless `@dataclass` models (`StockUniverseEntry`, `UniverseSnapshot`, `StockPositionState`, `StockOrbDeskState`, `StockOrbConfig`) with `.from_dict()` / `.to_dict()` preserving unknown `extra` keys. |
| `stock_orb_buyer_desk/ports.py` | `typing.Protocol` interfaces (`BrokerFeed`, `UniverseRepository`, `StockOrderPort`) decoupling domain logic from concrete Kite/OrderManager implementations. |
| `stock_orb_buyer_desk/screener.py` | Dynamic F&O stock universe builder: intersects `NFO` options with `NSE` equities, filters by 20-day average daily cash turnover and option-chain strike depth, ranks top 20 by 60-day OLS beta vs `NSE:NIFTY 50`, and persists `data/high_beta_fno_stocks.json` (with `pinned`/`excluded` overrides and Yahoo `.NS` offline fallback). |
| `stock_orb_buyer_desk/signals.py` | Per-stock 09:20–09:30 ORB + TWAP + EMA(9/21) + ADX(14) + MTF RSI(5m/15m) evaluator reusing `compute_adx14` and `compute_mtf_rsi` from `strategy.directional_orb_desk`. |
| `stock_orb_buyer_desk/contracts.py` | Monthly expiry selector (`--skip-0-1-dte` aware) and **4-ITM** strike resolver (`ATM - 4` steps for `CE`, `ATM + 4` steps for `PE`) returning `(symbol, strike, expiry, lot_size, tick_size)`. |
| `stock_orb_buyer_desk/engine.py` | `StockOrbBuyerDesk` orchestrator: daily lifecycle, batched `ltp` polling, 5m bar cadence gating, concurrency limit (`max_concurrent`), `+50%` target / `-10%` SL / EOD / max-loss exits, `LIMIT` → `MARKET` exit escalation, long-position broker reconciliation, ledger/diagnostics recording, and token-error propagation. |
| `stock_orb_buyer_desk/formatter.py` | Pure HTML-escaped Telegram formatters (`html.escape`) for universe refresh, event-day skip, entries, targets/SLs, partial fills, failures, and broker reconciliation. |
| `scripts/run_stock_orb_buyer_desk.py` | CLI entrypoint (`--paper`/`--live`, `--refresh-universe`, `--show-universe`, `--once`, sizing/risk/filter flags). |

Shared updates in existing modules:
- `strategy/broker_utils.py`: Parameterize net-position lookup and pre-exit checks into shared side-aware helpers (`get_broker_net_position`, `reconcile_pre_exit_position`) while keeping `get_broker_net_short`, `reconcile_pre_exit_short`, `get_broker_net_long`, and `reconcile_pre_exit_long` as clean wrappers with zero duplicated logic.
- `Dockerfile` & `docker-compose.yml`: Add `stock-orb-buyer` build target and `stock-orb-buyer-desk` service.

---

## 3. Top 20 High-Beta Liquid F&O Stock Screener (`screener.py`)

### 3.1 Candidate Universe
1. Read `NFO` instruments (`instrument_type in ("CE", "PE")`) and extract unique underlying `name` values.
2. Read `NSE` instruments (`instrument_type == "EQ"` and `segment == "NSE"`) and map `tradingsymbol -> instrument_token`.
3. Keep only underlyings present in **both** sets. This automatically excludes index options (`NIFTY`, `BANKNIFTY`, `FINNIFTY`, `MIDCPNIFTY`, `NIFTYNXT50`) and non-F&O equities.
4. Apply user overrides from `data/high_beta_fno_stocks.json` if present:
   - `excluded`: symbols always skipped.
   - `pinned`: symbols forced into the active top 20 (deduplicated; remaining slots filled by highest-ranked non-pinned candidates up to `top_n = 20`).

### 3.2 Liquidity & Option-Chain Depth Gates
For each eligible stock:
1. **Cash Liquidity**: Fetch ~120 calendar days (~80+ trading days) of daily OHLCV bars via Kite `historical_data(..., "day")` (paced safely below Kite's `3 req/s` historical rate limit). Compute 20-day average daily turnover:
   $$\text{AvgTurnover}_{20\text{d}} = \frac{1}{20}\sum_{t=-20}^{-1} (\text{close}_t \times \text{volume}_t)$$
   Require $\text{AvgTurnover}_{20\text{d}} \ge \text{min\_turnover\_cr} \times 10^7$ (default `min_turnover_cr = 100.0`, i.e., ₹100 Cr/day).
2. **Option Chain 4-ITM Feasibility**: For the nearest upcoming `NFO` expiry, verify that both `CE` and `PE` strike ladders have at least 4 ITM strikes on the respective side of the latest spot close (i.e., `atm_idx >= 4` for `CE` and `atm_idx + 4 < len(strikes)` for `PE`).
3. **Optional Live Option Quote Liquidity Check** (when called during market hours or with live quotes): Optionally verify near-ATM option volume/OI > 0 if enabled, without blocking pre-market or after-hours universe generation.

### 3.3 Beta Calculation & Ranking
1. Compute daily log or simple percentage returns $R_{i,t} = \frac{C_{i,t}}{C_{i,t-1}} - 1$ over the trailing `beta_lookback_days = 60` trading days aligned by date against `NSE:NIFTY 50` (`index_token = 256265`).
2. Require at least `40` overlapping return observations and $\text{Var}(R_{\text{NIFTY}}) > 0$.
3. Compute OLS beta:
   $$\beta_i = \frac{\text{Cov}(R_i, R_{\text{NIFTY}})}{\text{Var}(R_{\text{NIFTY}})}$$
4. Sort eligible candidates by `beta` descending (tie-break by `avg_turnover_cr` descending) and select the **Top 20** (incorporating any `pinned` symbols first, up to `top_n = 20`).

### 3.4 Persistence & Refresh Lifecycle
- Saved atomically via `JsonStateStore` to `data/high_beta_fno_stocks.json`:
  ```json
  {
    "updated_at": "2026-12-08T09:05:00+05:30",
    "benchmark": "NSE:NIFTY 50",
    "lookback_days": 60,
    "min_turnover_cr": 100.0,
    "top_n": 20,
    "pinned": [],
    "excluded": [],
    "stocks": [
      {
        "symbol": "TATAMOTORS",
        "nse_token": 884737,
        "beta": 1.68,
        "avg_turnover_cr": 1450.2,
        "last_close": 785.4,
        "lot_size": 550
      }
    ]
  }
  ```
- **Auto-Refresh Policy**: On desk startup (or daily rollover), if `high_beta_fno_stocks.json` is missing, invalid, empty, or older than `universe_max_age_days` (default `7` days), the screener refreshes and saves the updated Top 20 list.
- **Manual Refresh / Inspection**: `--refresh-universe` forces an immediate rebuild and exits (or continues if run without `--once`/inspect flag); `--show-universe` prints the persisted Top 20 table.
- **Offline/Fallback Source**: A Yahoo Finance `.NS` daily-bar adapter is supported in `screener.py` when Kite historical data is unavailable during manual offline refresh, while Kite Connect remains the primary production feed.

---

## 4. Signal Logic (`signals.py`)

Each stock in the active Top 20 universe uses the exact signal rules of `OrbOptionSellerDesk.evaluate_signal`:
1. **Bar Window & Anti-Lookahead**:
   - Fetch recent 5-minute bars (12 calendar days lookback so EMA(21), ADX(14), and 15m RSI(14) are warmed up) for `NSE:<SYMBOL>` (`nse_token`).
   - Drop the currently forming 5-minute candle using IST-naive `cur_bar_start` and enforce `candle_buffer_sec` (default `5s` after bar close; plus up to `20s` wait if Kite REST has not finalized the `cur_bar_start - 5m` bar yet).
2. **Indicators**:
   - `rsi5`, `rsi15` via `compute_mtf_rsi(bars_df, now_dt=cur_bar_start)`
   - `ema9 = close.ewm(span=9, adjust=False).mean()`
   - `ema21 = close.ewm(span=21, adjust=False).mean()`
   - `adx14 = compute_adx14(df)`
   - `twap = ((high + low + close) / 3.0).expanding().mean()` within the target date.
3. **Opening Range (`09:20–09:30` IST)**:
   - Uses exactly the 2 completed 5m bars `[09:20, 09:30)` (`09:15–09:20` is ignored).
   - `range_high = max(high)`, `range_low = min(low)`. If fewer/other than 2 bars exist, no signal is emitted.
4. **Entry Conditions** (on completed post-range bars from `09:30` up to `entry_cutoff_time` default `15:00`):
   - Gate: `min_adx <= 0 or adx14 >= min_adx` (default `20.0`).
   - **`BULL` → Buy `CE`**:
     - `close > range_high`
     - Trend filter (when enabled): `close > twap and ema9 > ema21`
     - RSI filter (when enabled): `rsi5 > rsi15 and rsi5 > 50.0`
   - **`BEAR` → Buy `PE`**:
     - `close < range_low`
     - Trend filter (when enabled): `close < twap and ema9 < ema21`
     - RSI filter (when enabled): `rsi5 < rsi15 and rsi5 < 50.0`

---

## 5. 4-ITM Option Contract Resolution (`contracts.py`)

Unlike NIFTY's uniform 50-point strike intervals, NSE F&O stocks have stock-specific strike ladders and monthly expiries.

1. **Expiry Resolution**:
   - Collect all unique expiry dates $\ge \text{today\_date}$ for `name == stock_symbol` and `instrument_type in ("CE", "PE")`.
   - Select the nearest expiry; if `skip_0_1_dte=True` and `(exp - today_date).days <= 1`, advance to the next monthly expiry.
2. **ATM & 4-ITM Selection**:
   - Collect sorted unique strikes `S = [s_0, s_1, ..., s_{n-1}]` for `(stock_symbol, opt_type, target_expiry)`.
   - Find `atm_idx = min(range(len(S)), key=lambda i: (abs(S[i] - spot), S[i]))`.
   - Compute 4-ITM index:
     - For `CE`: `target_idx = atm_idx - 4`. Require `target_idx >= 0`.
     - For `PE`: `target_idx = atm_idx + 4`. Require `target_idx < len(S)`.
   - If `target_idx` is out of bounds, raise `ValueError` (caught per-stock in the engine so that stock is skipped cleanly without crashing other stocks).
3. **Contract Metadata**:
   - Extract `symbol = f"NFO:{tradingsymbol}"`, `strike`, `expiry`, `lot_size = int(inst.get("lot_size") or fallback_lot_size)`, and `tick_size = float(inst.get("tick_size") or 0.05)`.

---

## 6. Execution, Exits, Concurrency & Reconciliation (`engine.py`)

### 6.1 Multi-Stock Daily State
Each day (`YYYY-MM-DD`, `mode`), `StockOrbDeskState` holds:
- `date`, `mode`, `skipped_event_day`, `event_reason`, `realized_pnl` (portfolio sum for the day)
- `positions: Dict[str, StockPositionState]` keyed by stock symbol (`"TATAMOTORS"`, etc.), where each `StockPositionState` tracks:
  - `status`: `"IDLE"` | `"ENTRY_PENDING"` | `"OPEN"` | `"CLOSED"`
  - `trades_today`: `0` or `1` (max 1 trade per stock per day; once `CLOSED`, the stock does not re-enter)
  - `range_high`, `range_low`
  - `symbol` (`NFO:...`), `strike`, `expiry`, `direction`, `opt_type`, `lots`, `quantity`, `lot_size`, `tick_size`
  - `entry_price`, `target_price` (`entry_price * (1 + target_pct)`), `sl_price` (`entry_price * (1 - sl_pct)`), `current_ltp`, `spot_ltp`
  - `entry_time`, `exit_price`, `exit_time`, `exit_reason`, `realized_pnl`, `exit_pending_reason`
  - `peak_premium`, `trough_premium` (via `observe_premium`)

### 6.2 Poll Loop & API Efficiency
Every `poll_seconds` (default `5s`):
1. **Market Hours & Daily Rollover**: Check `is_market_open` (unless `ignore_holidays=True`). On date change, reset daily state and refresh `NSE`/`NFO` instruments and universe if stale.
2. **Event-Day Gate**: Before scanning entries, if `skip_event_days=True` and `event_day_name(today)` matches, mark `skipped_event_day=True`, send Telegram notice once, and stand aside for the day.
3. **Recovery of `ENTRY_PENDING` Positions**: For any stock in `ENTRY_PENDING`, verify broker net long qty (`get_broker_net_long`):
   - If `long_qty > 0`, promote to `OPEN` with broker qty/avg price (recomputing `target_price` and `sl_price`).
   - If `long_qty == 0`, reset back to `IDLE` (`trades_today = 0`).
   - If broker read raises a non-token error, keep `ENTRY_PENDING` and retry next cycle.
4. **Open Position Monitoring (Every Poll)**:
   - Fetch LTP for all `OPEN` option symbols in **one batched `kite.ltp(open_symbols)` call**.
   - Reconcile live broker net long positions every `DEFAULT_RECONCILE_INTERVAL_SEC` (`60s`); if a symbol is already flat at broker (`broker_qty <= 0`), mark `CLOSED` with `BROKER_RECONCILED` and credit P&L `(last_ltp - entry_px) * qty`.
   - Evaluate exit triggers in strict priority order:
     1. `now_t >= exit_cutoff_time` (default `15:10`) → exit all `OPEN` positions (`EOD_CUTOFF`, `MARKET`).
     2. Portfolio daily max-loss cap (`max_loss_rs > 0` and `portfolio_total_pnl <= -abs(max_loss_rs)`) → exit all `OPEN` positions (`MAX_LOSS_CAP`, `MARKET`) and halt further entries for the day.
     3. Per-stock target (`quote_ok and cur_ltp >= target_price`) → exit that stock (`TARGET_50_PCT`).
     4. Per-stock SL (`quote_ok and cur_ltp <= sl_price`) → exit that stock (`SL_10_PCT`).
     5. Existing `exit_pending_reason` from a failed/partial previous exit attempt → retry exit immediately.
5. **New Entry Scanning (Once Per Completed 5m Bar)**:
   - Skip if `now_t < 09:30`, `now_t >= entry_cutoff_time`, `now_t >= exit_cutoff_time`, `portfolio_halted`, or `open_count >= max_concurrent` (default `5`).
   - Wait until `elapsed_in_bar >= candle_buffer_sec` and `cur_bar_start != last_checked_bar_start`.
   - Fetch 5m bars only for stocks with `status == "IDLE"` and `trades_today == 0` (pacing historical calls gently if needed to stay under `3 req/s`).
   - If any stock produces a `BULL`/`BEAR` signal and `open_count < max_concurrent`, resolve its **4-ITM** option contract and enter via `OrderManager.buy(...)` (1 lot by default, or `--lots` lots, using the contract's `lot_size` and `tick_size`).

### 6.3 Long Order Verification & Exit Escalation
- **Entry (`BUY`)**:
  - Persist `ENTRY_PENDING` *before* calling `order_manager.buy(...)`.
  - Verify fill (`_verify_order_fill`, 15s timeout + cancel on timeout).
  - On incomplete/error fill, call `get_broker_net_long(kite, symbol)` to adopt any exchange-filled quantity before declaring failure.
  - On confirmed fill (`filled_qty > 0`), set `status = "OPEN"`, `entry_price = fill_px`, `target_price = round(fill_px * (1 + target_pct), 2)`, `sl_price = round(fill_px * (1 - sl_pct), 2)`, save state, and send Telegram entry alert.
- **Exit (`SELL`)**:
  - Pre-exit check via `reconcile_pre_exit_long(kite, symbol, qty)`: if already flat at broker (`broker_qty <= 0`), mark `CLOSED` (`*_BROKER_ALREADY_FLAT`) without placing a duplicate sell order!
  - Submit `order_manager.sell(...)` with configured `order_type` (`MARKET` default for SL/EOD exits; configurable for target exits) and escalate any remaining quantity to `MARKET` (`*_MARKET_ESC`).
  - Recover slice fills via `get_broker_net_long` (`confirmed_closed = initial_open_qty - remaining_long`).
  - Handle partial exits (`rem_qty > 0`) by booking partial P&L `(avg_fill_px - entry_px) * total_filled`, keeping `OPEN` with `exit_pending_reason`, and retrying remainder on the next poll.
  - On full close, record `data/trade_ledger.csv` (`desk = "STOCK_ORB_OPTION_BUYER"`), `data/stop_diagnostics.jsonl`, and send Telegram exit summary.

---

## 7. CLI, Docker & Testing Plan

### 7.1 CLI (`scripts/run_stock_orb_buyer_desk.py`)
Key flags:
- `--live` / `--paper` (default `PAPER`)
- `--lots` (default `1` lot per stock)
- `--max-concurrent` (default `5`)
- `--target-pct` (default `0.50` = +50%)
- `--sl-pct` (default `0.10` = -10%)
- `--top-n` (default `20`), `--min-turnover-cr` (default `100.0`), `--beta-lookback` (default `60`)
- `--universe-file` (default `data/high_beta_fno_stocks.json`), `--universe-max-age-days` (default `7`)
- `--refresh-universe`, `--show-universe`
- `--skip-0-1-dte`, `--max-loss` (default `0.0`), `--entry-cutoff` (`15:00`), `--exit-time` (`15:10`)
- `--no-trend-filters`, `--min-adx` (`20.0`), `--no-rsi-filter`, `--candle-buffer` (`5`)
- `--order-type` (`LIMIT`/`MARKET`, default `LIMIT`), `--limit-buffer-pct` (`0.05`), `--product` (`MIS`/`NRML`, default `MIS`)
- `--poll` (`5`), `--skip-event-days`/`--no-skip-event-days`, `--ignore-holidays`, `--once` (PAPER only), `--state-file`, `--log-level`, `--log-dir`

### 7.2 Docker Compose
- `Dockerfile`: add `FROM runtime AS stock-orb-buyer` copying `stock_orb_buyer_desk/` and `scripts/run_stock_orb_buyer_desk.py`.
- `docker-compose.yml`: add `stock-orb-buyer-desk` service defaulting to `--paper` (or explicitly documented `--paper` first until validated) with `./data`, `./logs`, and `./.env` mounted.

### 7.3 Verification & Tests
- **Unit Tests**:
  - `tests/test_stock_orb_buyer_screener.py`: index exclusion, turnover threshold, 4-ITM strike depth filter, beta calculation & ranking, `pinned`/`excluded` overrides, stale/auto-refresh persistence.
  - `tests/test_stock_orb_buyer_contracts.py`: monthly expiry selection, `--skip-0-1-dte` rollover, **4-ITM** strike resolution for both `CE` and `PE`, missing/insufficient ITM strikes guard.
  - `tests/test_stock_orb_buyer_engine.py`: 09:20–09:30 signal parity with `orb-option-seller-desk`, `BULL -> CE` / `BEAR -> PE` buy direction, `+50%` target exit, `-10%` SL exit, EOD square-off, `max_concurrent` cap, max 1 trade/stock/day (no reversal), `max_loss_rs` kill-switch, partial fill recovery, `reconcile_pre_exit_long`, `ENTRY_PENDING` adoption, and `TokenException` propagation.
  - `tests/test_run_stock_orb_buyer_cli.py`: CLI validation (`--once` rejected with `--live`, `--target-pct`/`--sl-pct`/`--max-concurrent` validation, `--show-universe` / `--refresh-universe`).
  - `tests/test_broker_utils.py`: shared long/short reconciliation coverage.
- **Static & Config Gates**:
  - `ruff check .`
  - `mypy` across `stock_orb_buyer_desk`, `strategy/broker_utils.py`, and `scripts/run_stock_orb_buyer_desk.py`
  - `pytest -q`
  - `docker compose config -q`
