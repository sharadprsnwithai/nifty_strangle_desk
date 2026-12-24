# NIFTY MTF Momentum Option-Buying Desk (`nifty-mtf-buyer-desk`) — Design Spec

**Date:** 2026-12-25  
**Status:** Draft for Review  
**Target Service:** `nifty-mtf-buyer-desk` (`--paper` default, `--tp-pct 0.30`, Telegram enabled)

---

## 1. Objective & Empirical Basis

Build a dedicated, containerized intraday **NIFTY 50 option-buying desk** implementing a tuned dual-timeframe (`1H` Parent + `5m` Child) EMA + MACD momentum breakout strategy. Backtesting against full 2025 1-minute NSE option chains (`nifty50_2025.parquet`, 249 trading days, 1 lot = 75 qty, statutory fees + `₹0.25/sh` per-side slippage) and 3-year NIFTY 5m spot data (`2024–2026`) showed:

- Literal slow parameters (`EMA 10/30/100` + `4× MACD 48/104/36`) lost `-₹29,041` (`35.9%` win, `PF 0.54`) due to late entries after impulse exhaustion.
- Standard-speed `EMA(9, 21, 50)` + `MACD(12, 26, 9)` on `1H + 5m`, trading `1-OTM` weekly options and skipping `0-DTE`, turned positive on 2025 real options:
  - `TP +25%`: `90` trades, `45.6%` win, `PF 1.42`, `+₹17,741/lot`, `DD -₹7,290/lot` (`9/12` months profitable)
  - **`TP +30%` (selected default)**: `90` trades, `43.3%` win, `PF 1.55`, `+₹23,701/lot`, `DD -₹6,654/lot`
  - `TP +40%`: `87` trades, `40.2%` win, `PF 1.77`, `+₹32,357/lot`, `DD -₹7,770/lot`
  - Adding a `-17%` option-price stop-loss cut `+25% TP` net profit from `+₹17,741` to `+₹5,248` (`PF 1.11`), so exits rely on **underlying 5-bar structural stops (`SWING_SL`), `EMA(9)/EMA(21)` cross (`MA_TRAIL`), option profit target (`OPT_TP`), and `15:15` EOD exit**.

---

## 2. Architecture & File Layout

Follow the repo's SOLID package structure (`strategy/hb_put_seller/` and `strategy/mcx_spreads/`) without coupling into `strangle_desk.py` or `orb_option_seller_desk.py`:

```text
strategy/nifty_mtf_buyer/
├── __init__.py          # Public exports
├── specs.py             # Frozen dataclass specs & strategy constants
├── models.py            # Lossless @dataclass config, trigger, position & desk state
├── signals.py           # Zero-lookahead 1H+5m EMA/MACD signals & 1-OTM Skip-0DTE lookup
├── executor.py          # OrderExecutionPort wrapper for LONG entries, SELL exits & unwinds
└── desk.py              # NiftyMtfBuyerDesk session loop, broker reconciliation & scheduler
scripts/
└── run_nifty_mtf_buyer_desk.py   # CLI entrypoint & TOTP morning login / daemon wiring
notifications/
└── formatters.py        # Pure HTML Telegram formatters for MTF buyer alerts
strategy/
├── option_chain.py      # Add get_active_nifty_mtf_buyer_symbols() & update cross-desk peers
└── logger.py            # Add nifty_mtf_buyer_desk.log to ACTIVE_LOG_NAMES
Dockerfile               # Copy runner script & add `nifty-mtf-buyer` runtime stage
docker-compose.yml       # Add `nifty-mtf-buyer-desk` service in --paper mode
tests/
├── test_nifty_mtf_buyer_signals.py
├── test_nifty_mtf_buyer_executor.py
├── test_nifty_mtf_buyer_desk.py
└── test_nifty_mtf_buyer_cli.py
```

---

## 3. Strategy Rules & Execution Timeline

### 3.1 Session Gates & Pre-Checks
- **Exchange calendar & market hours**: Skip weekends and NSE holidays via `strategy/holidays.py` (`is_trading_holiday`), respecting `--ignore-holidays` for unit tests. Outside `09:15–15:30` IST in the daemon loop, sleep idly without submitting broker orders.
- **Event day guard**: When `--skip-event-days` (default `True`) is enabled, check `event_day_name(today, extra_file=...)` from `strategy/event_calendar.py`. On NIFTY Budget/Election/RBI MPC event days, save `SKIPPED_EVENT_DAY` state, send one Telegram alert, and stand aside.
- **TOTP morning login**: In daemon mode (`run_scheduler`), perform once-daily `08:00` IST `ensure_kite_session` / morning TOTP renewal safely matching peer desks.

### 3.2 Indicator Computation (`signals.py`)
Fetch NIFTY 50 (`instrument_token=256265`) `5minute` historical bars covering the trailing `35` calendar days (`from_date = now - 35d`, `to_date = now`) so `1H EMA(50)` and `MACD(12, 26, 9)` are fully warmed up (`>140` hourly bars). Historical bars are queried on startup/session entry and once per newly completed 5-minute candle (not every `5s` poll tick).

1. **Completed Candle Filtering (Zero Lookahead)**:
   - Strip/convert timestamps cleanly to naive IST.
   - Determine the latest completed `5m` bar end `cutoff_5m`: `floor_5m(now_ist - timedelta(seconds=candle_buffer_seconds))` (default `candle_buffer_seconds = 5`). Keep only `5m` bars whose close time `bar_dt + 5min <= cutoff_5m`.
2. **Parent `1H` Bars**:
   - Resample completed `5m` bars using `resample("60min", origin="start_day", offset="15min")` matching NSE session boundaries (`09:15, 10:15, 11:15, 12:15, 13:15, 14:15`).
   - Drop the tiny `15:15`–`15:25` closing tail stub (`time >= 15:15`) so all `1H` bars represent full 60-minute periods.
   - A `1H` bar starting at `t` closes at `close_dt = t + 60min`. Align `1H` indicators onto each `5m` bar via `merge_asof(..., left_on="bar_close_dt", right_on="close_dt", direction="backward")` so a `5m` bar can never inspect an in-progress `1H` candle.
   - Compute `EMA(close, 9)`, `EMA(close, 21)`, `EMA(close, 50)`, and `MACD_hist(close, 12, 26, 9)`.
   - **Parent Bull (`CE`)**: `ema9 > ema21 > ema50 and macd_hist > 0`.
   - **Parent Bear (`PE`)**: `ema9 < ema21 < ema50 and macd_hist < 0`.
3. **Child `5m` Bars**:
   - Compute `EMA(close, 9)`, `EMA(close, 21)`, `EMA(close, 50)`, `MACD_hist(close, 12, 26, 9)`, `swing_low5 = low.rolling(5, min_periods=1).min()`, and `swing_high5 = high.rolling(5, min_periods=1).max()`.
   - **Child Bull (`CE`)**: `ema9 > ema21 > ema50 and macd_hist > 0`.
   - **Child Bear (`PE`)**: `ema9 < ema21 < ema50 and macd_hist < 0`.

### 3.3 Signal Arming & Breakout Confirmation Window
1. **Arming Window**: Only evaluate new entry triggers when `status == "IDLE"` and `trades_today < max_trades_per_day` (default `3`), on completed `5m` bars whose start timestamp `t` falls in `[09:55, 14:25]` IST (closing between `10:00` and `14:30` IST), provided:
   - `latest_5m_bar_dt > last_signal_bar_dt` (if `last_signal_bar_dt` is set), and
   - `latest_5m_bar_dt > last_exit_dt` (if `last_exit_dt` is set), preventing re-arming on the same `5m` bar where a position just exited.
2. **Transition Rule**: Arm a pending breakout trigger when:
   - `Parent Bull` AND `Child Bull` AND (`previous_5m_bar` was not `Child Bull` OR `t == 09:55`) -> arm `CE`.
   - `Parent Bear` AND `Child Bear` AND (`previous_5m_bar` was not `Child Bear` OR `t == 09:55`) -> arm `PE`.
   - Record `last_signal_bar_dt = latest_5m_bar_dt` once evaluated so a bar is never re-evaluated twice even if a trade later completes or expires.
   - While `status in ("ENTERING", "OPEN")`, signal scanning/arming is paused. While `status == "ARMED"`, hold the existing trigger until it either breaks out or expires (`now_ist >= expires_at` or `now_ist.time() > breakout_cutoff_time`), at which point reset cleanly back to `IDLE`.
3. **Breakout Confirmation (`5s` Spot Polling)**:
   - Armed `PendingBreakoutSignal` stores: `direction` (`BULL`/`BEAR`), `opt_type` (`CE`/`PE`), `signal_bar_dt`, `signal_close_dt`, `signal_high`, `signal_low`, `swing_low5`, `swing_high5`, `armed_at`, `expires_at = signal_close_dt + 15min`.
   - On each `5s` poll tick (`now_ist < expires_at` and `now_ist.time() <= 14:45` IST), fetch `NSE:NIFTY 50` LTP:
     - For `BULL`/`CE`: trigger entry when `spot_ltp > signal_high`.
     - For `BEAR`/`PE`: trigger entry when `spot_ltp < signal_low`.

### 3.4 Strike Selection (`1-OTM`, Skip `0-DTE`)
When breakout confirmation fires:
1. Resolve target expiry using [`resolve_target_expiry`](file:///d:/code/sharads_intraday_option_selling_desk/strategy/option_chain.py#L214-L247), which selects the nearest upcoming NIFTY weekly expiry when `expiry > today`, and **automatically rolls to the following weekly expiry when `expiry == today` (`Skip 0-DTE`)** to avoid expiry-day gamma/theta decay while remaining active on expiry days.
2. Compute `atm_strike = round(spot_ltp / 50.0) * 50.0`, then select **`1-OTM`**:
   - `CE`: `target_strike = atm_strike + 50.0` (scan outward `+50` steps if excluded/illiquid up to 3 steps).
   - `PE`: `target_strike = atm_strike - 50.0` (scan outward `-50` steps if excluded/illiquid up to 3 steps).
3. **Cross-Desk Collision Exclusion**: Exclude any tradingsymbol currently active in `orb_option_seller_desk` or `strangle_desk` via `get_active_orb_symbols` and `get_active_strangle_symbols`. Conversely, export `get_active_nifty_mtf_buyer_symbols` from `strategy/option_chain.py` so peer desks do not adopt/collide with this desk's contracts.
4. Require `entry_ltp > 1.0` (`min_entry_premium = 1.0`); abort entry cleanly back to `IDLE` with a warning if no liquid `1-OTM` contract quote is available.

### 3.5 Open Position Exit Hierarchy
Once an entry is `OPEN`, track option `current_ltp`, `spot_ltp`, and `observe_premium(position, current_ltp)` every `5s` poll (initializing `last_eval_bar_dt = signal_bar_dt` so only completed `5m` bars closing strictly after `entry_time` are evaluated):

1. **Mandatory EOD Square-Off (`EOD_EXIT`, checked every poll)**: If `now_ist.time() >= exit_time` (default `15:15` IST), exit immediately via marketable `LIMIT` + `MARKET` escalation fallback.
2. **Optional Hard Option SL (`CAP_SL`, checked every poll)**: Only active if `--option-sl-pct > 0` (default `0.0` = disabled per verified backtest). If `current_ltp <= entry_price * (1 - option_sl_pct)`, exit immediately.
3. **Profit Target (`OPT_TP`, checked every poll)**: If `tp_pct > 0` and `current_ltp >= entry_price * (1 + tp_pct)` (default `tp_pct = 0.30`), exit immediately at market bid using marketable `LIMIT` (`min_buffer_rs=1.5`, `MARKET` escalation on retry/timeout).
4. **Underlying Structural & Trailing Stops (evaluated once per newly completed `5m` bar after entry)**:
   - Fetch completed `5m` bars (`bar_close_dt <= cutoff_5m`). When `bar_close_dt > position.entry_time` and `(last_eval_bar_dt is None or latest_5m_bar_dt > last_eval_bar_dt)`:
     - **`SWING_SL`**: If `CE` and `latest_5m.close < position.swing_low5`, OR if `PE` and `latest_5m.close > position.swing_high5` -> exit immediately.
     - **`MA_TRAIL`**: If `CE` and `latest_5m.ema9 < latest_5m.ema21`, OR if `PE` and `latest_5m.ema9 > latest_5m.ema21` -> exit immediately.
     - Update `last_eval_bar_dt = latest_5m_bar_dt`.

After exit completion (`CLOSED`): set `last_exit_dt = exit_time`, increment/update realized day PnL, record one row to `data/trade_ledger.csv` (`desk="DESK5_NIFTY_MTF_BUYER"`, `direction="BULL"` or `"BEAR"`, `realized_pnl=(exit_price - entry_price) * quantity`), write exit evidence to `stop_diagnostics.jsonl` via `record_exit_diagnostic`, send Telegram exit alert, clear `position` while keeping `trades_today`, `completed_trades`, and `realized_pnl`, and transition `status` back to `IDLE` if `trades_today < max_trades_per_day` else `COMPLETED`.

---

## 4. Data Models & Persistence (`models.py`)

Represent config and runtime state as `@dataclass` models with lossless `from_dict()` / `to_dict()` (`extra: Dict[str, Any]` preserving unknown JSON keys):

- **`NiftyMtfBuyerConfig`**:
  - `mode: str = "PAPER"`
  - `lots: int = 1`
  - `tp_pct: float = 0.30`
  - `option_sl_pct: float = 0.0`
  - `max_trades_per_day: int = 3`
  - `ema_fast: int = 9`, `ema_mid: int = 21`, `ema_slow: int = 50`
  - `macd_fast: int = 12`, `macd_slow: int = 26`, `macd_signal: int = 9`
  - `swing_lookback: int = 5`
  - `arm_start_time: time = time(9, 55)`, `arm_end_time: time = time(14, 25)`, `breakout_cutoff_time: time = time(14, 45)`, `exit_time: time = time(15, 15)`
  - `confirm_timeout_minutes: int = 15`, `candle_buffer_seconds: int = 5`, `poll_seconds: int = 5`, `history_lookback_days: int = 35`
  - `order_type: str = "LIMIT"`, `limit_buffer_pct: float = 0.05`, `order_timeout_seconds: int = 60`, `product: str = "MIS"`
  - `skip_event_days: bool = True`, `ignore_holidays: bool = False`, `telegram_enabled: bool = True`
- **`PendingBreakoutSignal`**: `direction`, `opt_type`, `signal_bar_dt`, `signal_close_dt`, `signal_high`, `signal_low`, `swing_low5`, `swing_high5`, `armed_at`, `expires_at`, `extra`.
- **`LongOptionPositionState`**: `symbol`, `strike`, `expiry`, `opt_type`, `direction`, `lots`, `quantity`, `entry_price`, `tp_price`, `sl_price`, `swing_low5`, `swing_high5`, `entry_time`, `entry_bar_dt`, `product`, `order_id`, `order_ids`, `exit_order_id`, `exit_order_ids`, `exit_filled_qty`, `exit_order_recorded_qty`, `exit_price`, `exit_time`, `exit_reason`, `exit_pending_reason`, `exit_retry_count`, `current_ltp`, `observed_high`, `observed_low`, `why_taken`, `extra`.
- **`NiftyMtfBuyerState`**: `date`, `mode`, `status` (`IDLE | ARMED | ENTERING | OPEN | COMPLETED | SKIPPED_EVENT_DAY | ABORTED`), `trades_today`, `realized_pnl`, `last_signal_bar_dt`, `last_exit_dt`, `last_eval_bar_dt`, `pending_signal`, `position`, `completed_trades`, `extra`.

State files default to `data/nifty_mtf_buyer_state.json` (`LIVE`) and `data/nifty_mtf_buyer_paper_state.json` (`PAPER`) via `JsonStateStore(enable_fallback=True, on_fallback=...)`.

---

## 5. Broker Execution & Safety Guarantees (`executor.py`, `desk.py`)

1. **Order Execution Port**:
   - Communicate only through `OrderExecutionPort` (`set_order_lot_size`, `buy`, `sell`, `get_order_status`, `cancel_order`, `register_sliced_orders`, `clear_sliced_order`) — zero concrete `OrderManager` checks.
2. **Entry Execution (`buy_option`)**:
   - Persist `ENTERING` state **before** submitting `order_manager.buy(..., reason="MTF_BUY_ENTRY", order_type=..., buffer_pct=...)` so crashes during submission are recoverable.
   - Poll `get_order_status` until terminal or `order_timeout_seconds` (max `60s` so entry never chases a stale signal; exit early if terminal).
   - **If timed out with `0` fill**: cancel remaining order, verify final terminal status (`filled_quantity == 0`), revert state to `IDLE`, and do not consume a trade slot.
   - **If partially filled (`0 < filled < qty`) on timeout**: cancel remaining pending quantity, re-read settled `filled_quantity` and weighted `average_price`. If settled `filled_quantity == 0`, revert to `IDLE` without consuming a trade slot; if `filled_quantity > 0`, **adopt the actual filled quantity** into `OPEN` position (`quantity = filled_quantity`, `lots = max(1, filled_quantity // lot_size)`, weighted `entry_price`), compute `tp_price`/`sl_price`, increment `trades_today`, and send a partial-fill Telegram alert immediately so the position is monitored for TP/SL/EOD exits.
   - Clear multi-slice tracking via `clear_order_slices` once closed/reconciled.
3. **Exit Execution (`sell_to_exit`)**:
   - **Critical slice flag**: Call `order_manager.sell(..., tick_size=0.05, rollback_on_slice_error=False)` so partial multi-slice `SELL` exits never invoke short-entry `buy_to_cover` rollback.
   - **Pre-exit broker verification (`LIVE`)**: Call `reconcile_pre_exit_position(kite, symbol, remaining_qty, side="LONG", label="MTF_BUYER")` before submitting exit sells. If already flat at broker (`already_flat=True`), finalize `CLOSED` as `BROKER_RECONCILED` without flipping net short.
   - **Resting prior exit orders**: Track `exit_order_id`, `exit_order_ids`, `exit_filled_qty`, `exit_order_recorded_qty`, cancel non-terminal prior exit orders before retrying, accumulate weighted-average partial exit prices, and escalate to `MARKET` after timeout or on `EOD_EXIT` / retry `>= 1`.
4. **Live Broker Position Reconciliation (`reconcile_with_broker`)**:
   - Run at startup and every `60s` during live idle/open cycles (rate-limit backoff on HTTP 429; propagate `TokenException`).
   - Query `kite.positions().get("net", [])` for open long NIFTY option positions (`quantity > 0`, `tradingsymbol` starting with `"NIFTY"` ending in `"CE"`/`"PE"`), excluding active `orb` and `strangle` symbols (`get_active_orb_symbols` | `get_active_strangle_symbols`).
   - **If local state is `ENTERING`**: query broker net long for `position.symbol` (if drafted before crash) or peer-excluded NIFTY longs. If broker holds `quantity > 0`, adopt it into `OPEN` (`tp_price`/`sl_price` initialized); if broker is flat and no active entry order remains open, reset cleanly to `IDLE`.
   - **If local state is `OPEN` and broker is flat (`get_broker_net_long == 0`)**: mark `CLOSED` (`BROKER_RECONCILED`) using `current_ltp` / last recorded fill estimate, record ledger, clear `position`, and set `IDLE` / `COMPLETED`.
   - **If local state is `IDLE`/`ABORTED` and an orphaned long NIFTY contract exists** (excluding peer ORB/Strangle symbols): adopt it as `OPEN` with `+tp_pct` TP and `MA_TRAIL`/EOD protection so it is never left unmanaged.

---

## 6. CLI, Logging, Telegram Alerts & Docker Compose

- **CLI (`scripts/run_nifty_mtf_buyer_desk.py`)**:
  - Flags: `--live | --paper` (default `--paper`), `--lots` (`1`), `--tp-pct` (`0.30`), `--option-sl-pct` (`0.0`), `--max-trades` (`3`), `--candle-buffer` (`5`), `--exit-time` (`15:15`), `--order-type` (`LIMIT`/`MARKET`, default `LIMIT`), `--limit-buffer-pct` (`0.05`), `--product` (`MIS`/`NRML`, default `MIS`), `--poll` (`5`), `--skip-event-days | --no-skip-event-days` (`True`), `--ignore-holidays`, `--telegram | --no-telegram` (`True`), `--once`, `--morning-login`, `--state-file`, `--log-level`, `--log-dir`.
  - Logger file: `nifty_mtf_buyer_desk.log` added to `ACTIVE_LOG_NAMES` in `strategy/logger.py`.
- **Telegram Formatters (`notifications/formatters.py`)**:
  - Pure HTML helpers using `html.escape`:
    - `format_mtf_buyer_entry`
    - `format_mtf_buyer_exit`
    - `format_mtf_buyer_partial`
    - `format_mtf_buyer_unresolved`
    - `format_mtf_buyer_reconciled`
    - `format_mtf_buyer_event_skip`
    - `format_mtf_buyer_error`
- **Container Wiring**:
  - Add stage `nifty-mtf-buyer` in `Dockerfile` (copying `scripts/run_nifty_mtf_buyer_desk.py` and setting `ENTRYPOINT ["python", "scripts/run_nifty_mtf_buyer_desk.py"]`).
  - Add service `nifty-mtf-buyer-desk` (`container_name: nifty_mtf_buyer_desk`, `restart: unless-stopped`, `build: {context: ., target: nifty-mtf-buyer}`, `env_file: .env`, `environment: [TZ=Asia/Kolkata, PYTHONUNBUFFERED=1]`, `volumes: [./data:/app/data, ./logs:/app/logs, ./.env:/app/.env]`) in `docker-compose.yml`:
    ```yaml
    command: ["--paper", "--lots", "1", "--tp-pct", "0.30", "--max-trades", "3", "--poll", "5", "--exit-time", "15:15"]
    ```

---

## 7. Verification Gate

1. Unit tests covering:
   - `1H` NSE resampling, zero-lookahead completed-bar alignment, `EMA(9,21,50)` & `MACD(12,26,9)` calculations, transition trigger arming `[09:55..14:25]`, breakout confirmation & `15m` / `14:45` expiry.
   - `1-OTM` strike selection, `0-DTE` roll to next weekly expiry, peer `orb`/`strangle` symbol exclusion.
   - Exit priority (`15:15` EOD -> `CAP_SL` -> `OPT_TP` -> `SWING_SL` -> `MA_TRAIL`), partial-fill entry adoption, partial multi-slice `SELL` exit tracking (`rollback_on_slice_error=False`), `reconcile_pre_exit_position(..., side="LONG")`, and live long broker reconciliation.
   - CLI validation and `--paper` / `--no-telegram` flags.
2. Static & container verification:
   - `.\.venv\Scripts\ruff.exe check .` (`0` issues)
   - `.\.venv\Scripts\mypy.exe .` (`0` issues across all source files)
   - `.\.venv\Scripts\pytest.exe -q` (full suite green)
   - `docker compose config -q` (`exit 0`) and `uv lock --check` (`exit 0`)
