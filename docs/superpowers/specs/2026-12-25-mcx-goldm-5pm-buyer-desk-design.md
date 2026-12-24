# MCX GOLDM 5 PM Option-Buying Desk (`mcx-goldm-5pm-buyer-desk`) — Design Spec

**Date:** 2026-12-25  
**Status:** Draft for Review  
**Target Service:** `mcx-goldm-5pm-buyer-desk` (`--paper` default, `--lots 2`, `--tp-pct 0.10`, `--max-trades 2`, Telegram enabled)

---

## 1. Objective & Empirical Basis

Build an intraday **MCX GOLDM evening momentum option-buying desk** implementing the Dual EMA Cloud + Heikin-Ashi evening setup (`16:30–21:30` IST US/COMEX macro window) sourced from Commodities by Dhan (`nlsqR5pYi48`) and backtested on [kite_mcx_goldm_15m.parquet](file:///d:/code/sharads_intraday_option_selling_desk/data/kite_mcx_goldm_15m.parquet) (`2026-07-27` -> `2026-12-23`, `108` OOS trading days after 15-day warmup) using MCX bid-ask spreads and CTT/exchange/GST charges from [backtest_helpers.py](file:///d:/code/sharads_intraday_option_selling_desk/strategy/mcx_spreads/backtest_helpers.py):

- **All-day (`09:15–21:30`) option buying** and **all 5 intraday option-selling variants** lost money (`-₹5,198` to `-₹35,006/lot`) because morning MCX sessions are sideways and evening COMEX moves overpower single-session monthly theta after spreads + CTT.
- **Evening (`16:30–21:30` IST) Dual EMA Cloud + Heikin-Ashi `ATM` Option Buying (`max_trades=2`, `23:00` EOD, `TP +10%` Limit):**
  - **`109` trades**, **`55.0%` win**, **`PF 1.69`**, **Net `+₹80,937` per `1` lot** (`~₹1.62L` at `2` lots = `20` qty; Max DD `-₹16,524/lot`), positive in all `5` full months (`Aug +₹26,963`, `Sep +₹3,540`, `Oct +₹21,026`, `Nov +₹10,800`, `Dec +₹18,898`), uncorrelated with daytime NSE `orb-option-seller-desk` (`Corr = +0.07`).
- **Key constraints verified by ablation:**
  - Must place/simulate **`+10%` Limit TP** (`PF 1.01` / `+₹1,465` if waiting for `15m` bar closes).
  - Do not add tight `-10%` hard SL or `5`-bar `SwingSL` by default (both reduced edge to `-₹3,568` / `+₹12,884`); exit instead on `EMA(8)/EMA(21)` reversal or `23:00` IST EOD.

---

## 2. Architecture & File Layout

Keep completely isolated from live `mcx-goldm-spread-desk` and `orb-option-seller-desk` by adding a SOLID package while reusing existing MCX helpers:

```text
strategy/mcx_goldm_5pm_buyer/
├── __init__.py       # Public exports
├── specs.py          # Strategy constants & defaults (GOLDM multiplier=10, step=500, tick=0.50)
├── models.py         # Lossless @dataclass config, position state, and desk state
├── signals.py        # Zero-lookahead 15m EMA Cloud + Heikin-Ashi signals & ATM contract/spread solver
├── executor.py       # OrderExecutionPort buy/sell wrapper, resting LIMIT TP & cancel-before-exit
└── desk.py           # McxGoldm5pmBuyerDesk session loop, 15m cache pacing & broker reconciliation
scripts/
└── run_mcx_goldm_5pm_buyer_desk.py   # CLI entrypoint, token refresh wiring & daemon loop
notifications/
└── formatters.py     # Pure HTML formatters for MCX 5PM buyer alerts
strategy/
└── logger.py         # Add mcx_goldm_5pm_buyer_desk.log to ACTIVE_LOG_NAMES
Dockerfile            # Copy runner script & add `mcx-goldm-5pm-buyer` runtime stage
docker-compose.yml    # Add `mcx-goldm-5pm-buyer-desk` service in --paper mode
tests/
├── test_mcx_goldm_5pm_buyer_signals.py
├── test_mcx_goldm_5pm_buyer_executor.py
├── test_mcx_goldm_5pm_buyer_desk.py
└── test_mcx_goldm_5pm_buyer_cli.py
```

Shared utilities reused directly from `strategy/mcx_spreads/`:
- [`MCX_SPREAD_SPECS`](file:///d:/code/sharads_intraday_option_selling_desk/strategy/mcx_spreads/specs.py#L22-L38) & [`compute_mcx_spread_leg_charges`](file:///d:/code/sharads_intraday_option_selling_desk/strategy/mcx_spreads/specs.py#L51-L93)
- [`is_mcx_session_open`](file:///d:/code/sharads_intraday_option_selling_desk/strategy/mcx_spreads/signals.py#L56-L61), [`resolve_goldm_contracts`](file:///d:/code/sharads_intraday_option_selling_desk/strategy/mcx_spreads/signals.py#L64-L114), [`find_option_tradingsymbol`](file:///d:/code/sharads_intraday_option_selling_desk/strategy/mcx_spreads/signals.py#L117-L138), and [`extract_bid_ask_oi`](file:///d:/code/sharads_intraday_option_selling_desk/strategy/mcx_spreads/signals.py#L180-L188)

---

## 3. Strategy Rules & Signal Pipeline (`signals.py`)

### 3.1 Session Calendar, Poll Cadence & Token Refresh
- **Exchange calendar:** Check `is_mcx_session_open(now_ist, ignore_holidays=config.ignore_holidays)` via `strategy/holidays.py` (automatically handling MCX holidays and US DST `23:30`/`23:55` market closes).
- **Two-speed polling:** When `status == "IDLE"` and `now_ist.time()` is outside `[entry_start_time, exit_time]` (`16:30–23:00` IST) or the MCX session is closed, sleep at `--idle-poll` (`30s`) without querying historical bars. During active monitoring or while `OPEN`/`ENTERING`, poll at `--poll` (`5s`).
- **Session token refresh:** Ensure/refresh Kite session via `session_refresher` (`ensure_kite_session`) on startup, once ahead of the evening window (`>= 16:00` IST daily), and whenever `is_token_error(exc)` occurs inside the loop.

### 3.2 Contract Selection, Liquidity Gate & Peer Isolation
1. **Active contract resolution:** Call `resolve_goldm_contracts(instruments, "GOLDM", today, dte_min=3, dte_max=45)`, which selects the earliest monthly `GOLDM` option expiry `>= 3` calendar days away (`dte <= 2` automatically rolls to the next month) paired with the earliest `FUT` whose expiry `>= opt_expiry`.
2. **ATM strike & quote validation:** Compute `atm_strike = round(fut_ltp / 500.0) * 500.0` (`spec.strike_step = 500.0`) and resolve `MCX:<TRADINGSYMBOL>` via `find_option_tradingsymbol`. Fetch full quote via `kite.quote([opt_symbol])`:
   - In `LIVE` mode (and in `PAPER` when depth is present), require `ask > 0`, `bid > 0`, and `(ask - bid) / mid <= max_spread_pct` (default `0.04` = `4%`), blocking illiquid wide spreads around macro spikes. If `PAPER` depth is empty, fall back cleanly to `last_price > 0` for simulated entry.
3. **Cross-desk collision guard:** Read active legs (`short_tsym`, `long_tsym` when `status != "IDLE"`) from `data/mcx_goldm_spread_state.json` (plus export `get_active_mcx_5pm_buyer_symbols()` for peer inspection). Skip entry if the resolved `ATM` symbol is already held by `mcx-goldm-spread-desk`.

### 3.3 Zero-Lookahead 15m Dual EMA Cloud + Heikin-Ashi Signals
Fetch `15minute` historical bars for `pair.fut_token` spanning the trailing `15` calendar days (~`900` bars) on startup and once per newly completed 15m bar (no historical calls on idle `5s` ticks):
1. **Completed-bar cutoff:** Normalize bar timestamps cleanly to naive IST. Drop any bar where `dt + 15min > now_ist - timedelta(seconds=candle_buffer_seconds)` (`5s` default).
2. **Indicators:**
   - Standard EMAs on `close`: `ema8`, `ema21`, `ema50`, `ema90` (`ewm(span=n, adjust=False).mean()`).
   - Causal Heikin-Ashi: `ha_close = (open + high + low + close) / 4`, `ha_open[0] = (open[0] + close[0]) / 2`, `ha_open[t] = 0.5 * (ha_open[t-1] + ha_close[t-1])`.
3. **Entry condition (`status == "IDLE"`, `trades_today < max_trades_per_day`, bar start `t` in `[16:30, 21:30]` IST):**
   - Only evaluate when `latest_bar_dt > last_signal_bar_dt` and `(last_exit_dt is None or latest_bar_dt > last_exit_dt)`.
   - **Bull alignment:** `ema8 > ema21 and ema50 > ema90 and close > ema21 and close > ema50`.
   - **Bear alignment:** `ema8 < ema21 and ema50 < ema90 and close < ema21 and close < ema50`.
   - Trigger `CE` when `bull_now and (not bull_prev or t == entry_start_time) and ha_close > ha_open`.
   - Trigger `PE` when `bear_now and (not bear_prev or t == entry_start_time) and ha_close < ha_open`.
   - Record `last_signal_bar_dt = latest_bar_dt` once checked so a bar cannot fire repeatedly.

### 3.4 Open Position Exit Hierarchy
Once `OPEN`:
1. **Mandatory EOD exit (`EOD`, checked every `5s` poll):** If `now_ist.time() >= exit_time` (default `23:00` IST) or `not session_open`, cancel any resting TP order and exit all remaining lots immediately.
2. **Optional catastrophe option SL (`OPT_SL`, checked every `5s` poll):** Disabled by default (`--option-sl-pct 0.0`). Active only if `--option-sl-pct > 0` (`current_bid <= entry_price * (1 - option_sl_pct)`).
3. **`+10%` Take-Profit (`OPT_TP`, every `5s` poll):**
   - `tp_price = ceil_to_tick(entry_price * (1 + tp_pct), tick_size=0.50)`.
   - In **`LIVE`**: check settled status of resting `tp_order_id`; once filled, record `OPT_TP`.
   - In **`PAPER`**: check live option `bid >= tp_price` (fallback `last_price >= tp_price`) before submitting closing `sell(...)`.
4. **Completed `15m` Cloud Flip (`EMA_EXIT`, once per new `15m` candle closing strictly after `entry_time`):**
   - Initialize `last_eval_bar_dt = entry_bar_dt` at entry so the signal candle never triggers `EMA_EXIT`.
   - When `bar_close_dt > position.entry_time` and `(last_eval_bar_dt is None or latest_bar_dt > last_eval_bar_dt)`:
     - Exit `CE` if `ema8 < ema21`; exit `PE` if `ema8 > ema21`.
     - Update `last_eval_bar_dt = latest_bar_dt`.

---

## 4. Data Models & Persistence (`models.py`)

Lossless `@dataclass` models supporting `from_dict()` / `to_dict()` (unknown JSON keys preserved in `extra`):

- **`McxGoldm5pmBuyerConfig`**:
  - `symbol: str = "GOLDM"`, `mode: str = "PAPER"`, `product: str = "NRML"`
  - `lots: int = 2`, `tp_pct: float = 0.10`, `option_sl_pct: float = 0.0`, `max_trades_per_day: int = 2`
  - `entry_start_time: time = time(16, 30)`, `entry_end_time: time = time(21, 30)`, `exit_time: time = time(23, 0)`
  - `dte_min: int = 3`, `dte_max: int = 45`, `max_spread_pct: float = 0.04`
  - `ema_fast: int = 8`, `ema_mid: int = 21`, `ema_slow_fast: int = 50`, `ema_slow: int = 90`
  - `history_lookback_days: int = 15`, `candle_buffer_seconds: int = 5`, `poll_seconds: int = 5`, `idle_poll_seconds: int = 30`
  - `order_timeout_seconds: int = 20`, `limit_buffer_pct: float = 0.015`, `ignore_holidays: bool = False`, `telegram_enabled: bool = True`
  - `spread_state_file: str = "data/mcx_goldm_spread_state.json"`, `state_file: str = ""` (empty resolves automatically to `data/mcx_goldm_5pm_buyer_state.json` in `LIVE` and `data/mcx_goldm_5pm_buyer_paper_state.json` in `PAPER`).
- **`McxLongOptionPosition`**: `symbol`, `opt_expiry`, `fut_symbol`, `strike`, `opt_type`, `lots`, `contract_multiplier`, `entry_price`, `tp_price`, `sl_price`, `entry_time`, `entry_bar_dt`, `product`, `order_id`, `order_ids`, `tp_order_id`, `tp_order_status`, `exit_order_id`, `exit_order_ids`, `exit_filled_lots`, `exit_weighted_price`, `exit_pending_reason`, `exit_retry_count`, `current_ltp`, `observed_high`, `observed_low`, `why_taken`, `extra`.
- **`McxGoldm5pmBuyerState`**: `date`, `mode`, `status` (`IDLE | ENTERING | OPEN | COMPLETED | ABORTED`), `trades_today`, `realized_pnl`, `last_signal_bar_dt`, `last_exit_dt`, `last_eval_bar_dt`, `last_token_refresh_date`, `position`, `completed_trades`, `extra`.

State files default to `data/mcx_goldm_5pm_buyer_state.json` (`LIVE`) and `data/mcx_goldm_5pm_buyer_paper_state.json` (`PAPER`) via `JsonStateStore(enable_fallback=True, on_fallback=...)`.

---

## 5. Broker Execution & Safety Guarantees (`executor.py`, `desk.py`)

1. **MCX Lot-Unit Quantity Contract:**
   - Call `set_order_lot_size(order_manager, 1)` on init. All `order_manager.buy`/`sell` calls use **`quantity = lots`** (`2` lots by default).
   - Rupee PnL and MCX fees always compute `gross_pnl = (exit_price - entry_price) * lots * spec.contract_multiplier` minus `compute_mcx_spread_leg_charges("BUY", entry_price, 10, lots)["total"] + compute_mcx_spread_leg_charges("SELL", exit_price, 10, lots)["total"]`.
2. **Entry Execution & Partial Fills:**
   - Save `ENTERING` state + provisional `position` before calling `order_manager.buy(..., price=ask, order_type="LIMIT", buffer_pct=0.015, tick_size=0.50, product="NRML")`.
   - Poll `get_order_status` up to `order_timeout_seconds` (`20s`).
   - **Zero fill on timeout:** Cancel order, re-check settled `filled_quantity == 0`, revert cleanly to `IDLE` (`trades_today` unchanged).
   - **Partial fill (`0 < filled_lots < lots`):** Cancel remaining open quantity, re-read settled `filled_quantity` and `average_price`. If settled `filled_lots == 0`, revert to `IDLE`; if `filled_lots > 0`, adopt `position.lots = filled_lots`, set `entry_price = average_price`, compute `tp_price`, increment `trades_today`, alert Telegram via `format_mcx_5pm_partial`, and proceed cleanly with only `filled_lots`.
3. **Resting `SELL LIMIT TP` (`LIVE`) & Cancel-Before-Exit Guard:**
   - Immediately upon entering `OPEN` in `LIVE`, submit `order_manager.sell(..., quantity=position.lots, price=tp_price, order_type="LIMIT", buffer_pct=0.0, tick_size=0.50, product="NRML", rollback_on_slice_error=False)` and store `tp_order_id`. If placing the resting order throws a transient error, fall back safely to `5s` live `bid >= tp_price` polling (with retry on the next tick or immediate exit when `bid >= tp_price`).
   - **If `EMA_EXIT`, `OPT_SL`, or `EOD` fires while `tp_order_id` is open:**
     1. Cancel `tp_order_id` via `cancel_order` and re-read `get_order_status(tp_order_id)` immediately to absorb any last-millisecond fills into `exit_filled_lots` and `exit_weighted_price`.
     2. Compute `remaining_lots = position.lots - exit_filled_lots`. If `remaining_lots <= 0`, close cleanly as `OPT_TP` without submitting another `SELL`.
     3. Verify broker holding via `reconcile_pre_exit_long(kite, position.symbol, remaining_lots, label="MCX_5PM")`. If already flat (`already_flat=True`), finalize `BROKER_RECONCILED`.
     4. Otherwise submit exit `order_manager.sell(..., quantity=held_lots, rollback_on_slice_error=False, tick_size=0.50)` (marketable `LIMIT`, escalating to `MARKET` on retry `>= 1` or `EOD`).
4. **Live Startup & 60s Broker Reconciliation:**
   - Recover `ENTERING` crashes against broker positions/open orders (`OPEN` if filled, else `IDLE`).
   - Query `kite.positions().get("net", [])` for open long `MCX:GOLDM...CE/PE` (`quantity > 0`), excluding active symbols from `data/mcx_goldm_spread_state.json`.
   - If local `OPEN` is flat at broker (`get_broker_net_long == 0`), settle `BROKER_RECONCILED`, append ledger row to `data/trade_ledger.csv` (`desk="DESK_MCX_GOLDM_5PM_BUYER"`), and transition cleanly.
   - If local `IDLE`/`ABORTED` has an orphaned peer-excluded long `MCX:GOLDM...CE/PE` position, adopt it as `OPEN` (`tp_price = ceil_to_tick(avg_px * 1.10, 0.50)`), ensuring `EMA_EXIT` and `23:00` EOD protection remain active.

---

## 6. CLI, Formatters & Docker Compose

- **Runner (`scripts/run_mcx_goldm_5pm_buyer_desk.py`):**
  - Default flags: `--paper`, `--lots 2`, `--tp-pct 0.10`, `--option-sl-pct 0.0`, `--max-trades 2`, `--entry-start 16:30`, `--entry-end 21:30`, `--exit-time 23:00`, `--poll 5`, `--idle-poll 30`, Telegram enabled (`--telegram` / `--no-telegram`), logs to `mcx_goldm_5pm_buyer_desk.log` (added to `ACTIVE_LOG_NAMES`).
- **Formatters (`notifications/formatters.py`):**
  - Pure HTML helpers (`html.escape`): `format_mcx_5pm_entry`, `format_mcx_5pm_exit`, `format_mcx_5pm_partial`, `format_mcx_5pm_unresolved`, `format_mcx_5pm_reconciled`, and `format_mcx_5pm_error`.
- **Docker:**
  - `Dockerfile`: Copy `scripts/run_mcx_goldm_5pm_buyer_desk.py`, add stage `mcx-goldm-5pm-buyer` with `ENTRYPOINT ["python", "scripts/run_mcx_goldm_5pm_buyer_desk.py"]`.
  - `docker-compose.yml`:
    ```yaml
    mcx-goldm-5pm-buyer-desk:
      build:
        context: .
        target: mcx-goldm-5pm-buyer
      container_name: mcx_goldm_5pm_buyer_desk
      restart: unless-stopped
      env_file: .env
      environment:
        - TZ=Asia/Kolkata
        - PYTHONUNBUFFERED=1
      volumes:
        - ./data:/app/data
        - ./logs:/app/logs
        - ./.env:/app/.env
      command: ["--paper", "--lots", "2", "--tp-pct", "0.10", "--max-trades", "2", "--entry-start", "16:30", "--entry-end", "21:30", "--exit-time", "23:00"]
    ```

---

## 7. Verification Gate

1. Automated unit tests across signals, executor (resting TP + cancel race + partial fills + `rollback_on_slice_error=False`), desk reconciliation, and CLI validation.
2. Mandatory repo verification after implementation:
   - `.\.venv\Scripts\ruff.exe check .` (`0` issues)
   - `.\.venv\Scripts\mypy.exe .` (`0` issues)
   - `.\.venv\Scripts\pytest.exe -q` (full suite green)
   - `docker compose config -q` & `uv lock --check` (`exit 0`)
   - Repo `trading-code-review` checklist applied per `AGENTS.md`.
