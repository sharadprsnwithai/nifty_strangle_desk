# NIFTY 09:25–09:45 `₹180` Breakout Option-Buying Desk (`nifty-180-buyer-desk`) — Design Spec

**Date:** 2026-12-25  
**Status:** Ready for Review  
**Target Service:** `nifty-180-buyer-desk` (`--paper` default, `MIS`, `10 lots`, Telegram enabled)

---

## 1. Objective & Strategy Rules

Build a dedicated, containerized intraday **NIFTY 50 option-buying desk** under `strategy/nifty_180_buyer/` implementing the opening `09:25–09:45` IST `₹180` breakout setup with fixed-point risk management and zero shared state coupling with existing desks:

1. **09:25 AM Watchlist Identification (`[09:25, 09:30)` IST, once per trading day):**
   - Resolve the strict current-week NIFTY expiry (`>= today`, including `0-DTE` on expiry days) via `resolve_upcoming_expiries(instruments, today, "NIFTY")[0]`.
   - Query live quotes/LTPs for `CE` and `PE` strikes around live `NSE:NIFTY 50` spot (`±12` strike steps = `±600` pts cleanly covering both ATM and ITM/OTM `₹180` strikes).
   - Exclude active peer symbols from `orb_option_seller_desk` (`get_active_orb_symbols`) and `strangle_desk` (`get_active_strangle_symbols`) by stepping outward (`+50` for `CE`, `-50` for `PE`) to the next eligible contract.
   - Select on **each** side (`CE` and `PE`) the nearest non-excluded strike whose valid buy reference price (`ask` when valid and not `> 2x ltp`, else `ltp`) satisfies `0 < price <= 180.0` (`max(price)` closest to `₹180.0`, tie-broken closest to spot). Store both as `watch_ce` and `watch_pe` in state (`status="WATCHING"`).
2. **09:30 AM Entry Trigger (`[09:30:00, 09:31:00)` IST grace window, once per trading day):**
   - Fetch live `quote()` / `ltp()` for `watch_ce` and `watch_pe`.
   - A candidate qualifies iff **`180.0 < price <= 205.0`** (`entry_threshold=180.0`, `max_entry_price=205.0` gap-overextension guard).
   - If **both** `CE` and `PE` qualify simultaneously (`> 180.0` and `<= 205.0`), select the **single stronger leg** (highest `09:30` price, deterministic `CE`-before-`PE` tie-break on exact equal prices — max `1` trade/day).
   - If neither qualifies, or if `price > 205.0` gap filter rejects them, or if the service starts past `09:31:00` IST without an `ENTERING`/`OPEN`/`EXITING` position, mark the day `COMPLETED` (no chase entry).
   - Execute `BUY` (`MIS`, `10 lots`, dynamic NFO `lot_size`, slice-safe via `OrderExecutionPort`).
3. **09:30–09:45 AM Open Position Monitoring (`5s` poll):**
   - Anchor risk targets strictly to the **actual executed fill price**:
     - **`sl_price = round(entry_price - 20.0, 2)`** (`sl_points = 20.0`)
     - **`tp_price = round(entry_price + 40.0, 2)`** (`tp_points = 40.0`)
   - Sample live `bid` (using `bid` when valid else `ltp`; ignoring stale depth quotes `>1%` away from `ltp` and `bid == 0` flash gaps) and apply this exact exit hierarchy:
     1. **`TIME_EXIT`** (urgent): `now_ist.time() >= 09:45:00`
     2. **`SL_HIT`** (urgent): `bid > 0 and bid <= sl_price`
     3. **`TP_HIT`**: `bid > 0 and bid >= tp_price`
4. **Optional Risk Gates (OFF by default to match literal strategy rules):**
   - `--vix-max <float>` (`0.0` = disabled by default): when `> 0`, blocks `09:30` entry if India VIX `> vix_max`.
   - `--skip-event-days` (`False` by default; toggleable via `--skip-event-days` / `--no-skip-event-days`): skips entry on NIFTY macro event days when enabled.
   - `--skip-dte0` (`False` by default): skips `0-DTE` days when enabled.

---

## 2. Architecture & Module Decomposition (`python-solid-architecture`)

```text
strategy/nifty_180_buyer/
├── __init__.py          # Public exports
├── specs.py             # Frozen Strategy180Specs dataclass & named constants
├── models.py            # Lossless @dataclass config, WatchCandidate, Position, DeskState
├── signals.py           # Quote extraction, 09:25 <=180 selector, 09:30 >180 trigger evaluator
├── executor.py          # Long180Executor behind OrderExecutionPort (buy, sell, recovery, slices)
└── desk.py              # Nifty180BuyerDesk lifecycle, broker sync, ledger, diagnostics, alerts
scripts/
└── run_nifty_180_buyer_desk.py   # CLI entrypoint, argparse validation & daemon scheduler
notifications/
└── formatters.py        # Pure HTML Telegram formatters (Entry, Exit + Net P&L, safety alerts)
strategy/
├── broker_utils.py      # Backwards-compatible optional `product` filter on net-position helpers
├── option_chain.py      # Export get_active_nifty_180_buyer_symbols()
└── logger.py            # Register nifty_180_buyer_desk.log in ACTIVE_LOG_NAMES
Dockerfile               # Add nifty-180-buyer runtime stage & copy runner
docker-compose.yml       # Add nifty-180-buyer-desk service in --paper mode
tests/
├── test_nifty_180_buyer_signals.py
├── test_nifty_180_buyer_executor.py
├── test_nifty_180_buyer_desk.py
└── test_nifty_180_buyer_cli.py
```

### Shared Helper Enhancements
1. **`strategy/broker_utils.py`:** Add `product: Optional[str] = None` to `compute_net_position_from_rows`, `get_broker_net_position`, and `reconcile_pre_exit_position`. When `product` is provided and a broker net row carries a non-empty `"product"` field, count only rows matching `row["product"].upper() == product.upper()`. Rows without `"product"` remain matched for unit-test compatibility, and existing callers passing `product=None` stay 100% unchanged.
2. **`strategy/option_chain.py`:** Add `get_active_nifty_180_buyer_symbols(state_dir, today_str)` reading `nifty_180_buyer_state.json` and `nifty_180_buyer_paper_state.json` when `status in ("ENTERING", "OPEN", "EXITING")` so peer desks avoid symbol collisions symmetrically without blocking on passive `WATCHING` candidates. `strategy/nifty_180_buyer/` maintains zero cross-imports into peer strategy packages (`hb_stock_seller`, `mcx_spreads`, `strangle`).

---

## 3. Data Models & Persistence (`specs.py`, `models.py`)

Represent configuration and state as dataclasses implementing `.from_dict()` and `.to_dict()` with unknown-key `extra: Dict[str, Any]` preservation:

- **`Nifty180BuyerConfig`**:
  - `mode: str = "PAPER"`, `product: str = "MIS"`, `lots: int = 10`
  - `entry_threshold: float = 180.0`, `max_entry_price: float = 205.0`
  - `sl_points: float = 20.0`, `tp_points: float = 40.0`
  - `watch_time: time = time(9, 25)`, `entry_time: time = time(9, 30)`, `entry_grace_seconds: int = 60`, `exit_time: time = time(9, 45)`
  - `poll_seconds: int = 5`, `order_type: str = "LIMIT"`, `limit_buffer_pct: float = 0.05`, `order_timeout_seconds: int = 20`
  - `min_oi: int = 0`, `max_spread_pct: float = 0.05`, `scan_strikes_each_side: int = 12`
  - `skip_dte0: bool = False`, `vix_max_level: float = 0.0`, `skip_event_days: bool = False`, `ignore_holidays: bool = False`, `telegram_enabled: bool = True`
  - Validation in `__post_init__`: `lots >= 1`, `entry_threshold > 0`, `max_entry_price >= entry_threshold`, `sl_points > 0`, `tp_points > 0`, `watch_time < entry_time < exit_time`, `entry_grace_seconds >= 5`.
- **`WatchCandidate`**: `side` (`CE | PE`), `symbol`, `strike`, `expiry`, `lot_size`, `tick_size`, `watch_price`, `captured_at`, `extra`.
- **`Long180Position`**: `symbol`, `opt_type` (`CE | PE`), `strike`, `expiry`, `lots`, `lot_size`, `tick_size`, `target_qty`, `filled_qty`, `entry_price`, `sl_price`, `tp_price`, `watch_price`, `trigger_price`, `product`, `order_id`, `exit_order_id`, `exit_filled_qty`, `exit_price`, `exit_time`, `exit_reason`, `pending_exit_reason`, `unresolved_order_id`, `unresolved_order_side`, `unresolved_recorded_qty`, `unresolved_recorded_px`, `last_bid`, `last_ltp`, `observed_high`, `observed_low`, `entry_time`, `extra`.
- **`Nifty180BuyerState`**: `date`, `mode`, `status` (`IDLE | WATCHING | ENTERING | OPEN | EXITING | COMPLETED | SKIPPED_EVENT | ABORTED`), `watch_ce`, `watch_pe`, `triggered_date`, `position`, `closed_trades`, `realized_pnl`, `extra`.
- State paths: `data/nifty_180_buyer_state.json` (`LIVE`) and `data/nifty_180_buyer_paper_state.json` (`PAPER`) persisted atomically via `JsonStateStore(enable_fallback=True, on_fallback=...)`.

---

## 4. Execution, Recovery & Safety Guarantees (`executor.py`, `desk.py`)

1. **Order Execution Port**: All broker calls go through `OrderExecutionPort` (`set_order_lot_size`, `buy`, `sell`, `get_order_status`, `cancel_order`, slice helpers) and `QuoteFeed`/`PositionBook`. Zero `isinstance(..., OrderManager)` checks.
2. **Entry Execution**:
   - Persist `status="ENTERING"` + `triggered_date=today` **before** calling `buy()`.
   - Wait up to `order_timeout_seconds` (`20s` default); on non-terminal timeout cancel pending order, inspect settled `filled_quantity` and `average_price`:
     - `filled == 0`: mark day `COMPLETED` cleanly (do not retry late `>09:31` entries).
     - `0 < filled`: adopt actual `filled_qty` & weighted `entry_price`, set `sl_price = entry_price - sl_points` and `tp_price = entry_price + tp_points`, move to `OPEN`, and fire a partial-fill + entry notification immediately so TP/SL/09:45 monitoring protects the live contracts.
   - Handle `TokenException` during submission/polling cleanly via `UNCONFIRMED_ENTRY` / `oid` sentinel without double-buying on restart.
3. **Exit Execution & Escalation**:
   - Run `reconcile_pre_exit_long(kite, pos.symbol, remaining_qty, product=pos.product)` before placing `SELL`. If `already_flat`, settle cumulative remaining qty at fallback bid/LTP, mark `COMPLETED`, record ledger/diagnostics, and send `ALREADY FLAT` alert without duplicate normal exit alert.
   - Non-urgent `TP_HIT`: place marketable `LIMIT` `SELL`; if partially filled/cancelled/rejected, return remaining `OPEN` qty and clear non-urgent `pending_exit_reason` for next `5s` poll.
   - Urgent exits (`SL_HIT`, `TIME_EXIT`): place `LIMIT` (at `max(0.05, bid)` with buffer) and escalate any unfilled remainder immediately to `MARKET`. Keep urgent `pending_exit_reason` sticky until `filled_qty == 0`.
4. **Crash / Restart & Transient Status Safety**:
   - On transient `"ERROR"`/`"UNKNOWN"` from `get_order_status`, short-circuit before cumulative fill math so previously recorded `exit_filled_qty` / `unresolved_recorded_qty` are never backed out.
   - On unconfirmed/unpersisted exit order IDs during restart recovery in `LIVE` mode, cancel resting working `SELL` orders via `kite.orders()` before checking `positions(product="MIS")` and re-submitting.
   - On slice exceptions with partial fills, propagate `already_recorded_qty` across subsequent `await` / recovery so slice fills are never double-counted.
5. **Broker Net Reconciliation (`_reconcile_live_positions`)**:
   - Poll `positions()` in `LIVE` mode for `MIS` rows only; defer single empty-net glitches across 2 consecutive polls; sync partial external exits via cumulative fill math or settle flat external exits cleanly.

---

## 5. Notifications, Accounting & CLI / Docker Integration

1. **Telegram HTML Formatters (`notifications/formatters.py`):**
   - `format_nifty_180_entry(...)`: mode, `CE/PE` side, symbol, `qty (lots)`, fill price, watch -> trigger price, `SL` (`entry - 20`), `TP` (`entry + 40`), expiry, `09:45` exit time.
   - `format_nifty_180_exit(...)`: mode, `exit_reason`, symbol, sold qty, `entry_price -> exit_price`, transaction costs, **Realized Net P&L (`₹`)** (`✅`/`❌`).
   - Safety alerts only: `format_nifty_180_partial`, `format_nifty_180_unresolved`, `format_nifty_180_already_flat`, `format_nifty_180_error` (no idle-day or watchlist-scan chatter).
2. **Trade Ledger & Diagnostics:**
   - Compute exact fees and net P&L using `calculate_long_option_costs(entry_price, exit_price, qty, slippage_per_share=0.0)` from `strategy/costs.py`.
   - Append to `data/trade_ledger.csv` (`desk="DESK5_NIFTY_180_BUYER"`) and `stop_diagnostics.jsonl` (`record_exit_diagnostic`).
3. **CLI & Docker (`scripts/run_nifty_180_buyer_desk.py`, `Dockerfile`, `docker-compose.yml`):**
   - Flags: `--live`/`--paper`, `--product MIS|NRML`, `--lots 10`, `--entry-threshold 180.0`, `--max-entry-price 205.0`, `--sl-points 20.0`, `--tp-points 40.0`, `--watch-time 09:25`, `--entry-time 09:30`, `--exit-time 09:45`, `--poll 5`, `--skip-dte0`, `--vix-max 0.0`, `--skip-event-days`, `--ignore-holidays`, `--no-telegram`, `--once`, `--state-file`, `--log-level`, `--log-dir`.
   - Refuse `--once --live` (exit `2`). Defer Kite TOTP login outside market hours via `get_kite_client(config=None, check_market_hours=True, ignore_holidays=cfg.ignore_holidays)` plus daily `08:00` IST token warmup in daemon mode.
   - Add `nifty-180-buyer` Dockerfile target and `nifty-180-buyer-desk` compose service configured in `--paper` mode initially.

---

## 6. Verification Scope

- **Unit & Integration Suites:** Signals (`09:25 <=180` lookup, outward peer collision step, `09:30 >180 & <=205`, stronger-leg tie-break, strict `0-DTE`), Executor (entry timeout/partial adoption, `MIS` pre-exit check, SL/TIME urgent escalation, transient `"ERROR"`/`"UNKNOWN"`, slice-exception & crash recovery), Desk (timeline `09:25->09:30->09:45`, `SL/TP/TIME` hierarchy, 2-poll empty-net deferral, Telegram entry/exit/PnL HTML content, CSV ledger + diagnostics), CLI (`--live --once` refusal, compose validity).
- **Mandatory Gates:** `ruff check .`, `mypy` (`0` errors across all changed/new modules & tests), `docker compose config -q`, full `pytest -q`, and a read-only `trading-code-review` audit before reporting completion.
