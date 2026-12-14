# Sharad's Quantitative NIFTY & MCX Options Trading Desk
A production-grade algorithmic NIFTY & MCX option-selling platform connected to the Zerodha Kite Connect API with automated headless TOTP 2FA authentication, two live NIFTY desks (`strangle-desk` & `orb-option-seller-desk`) plus a live MCX `GOLDM` positional credit-spread desk (`mcx-goldm-spread-desk`), off-market zero-hit safety guards, Telegram alert dispatching, and Docker containerization.
---
## Architecture Overview
```
              +-------------------------------------------------------------+
              |             Zerodha Kite Connect API Gateway                |
              +-------------------------------------------------------------+
                                             ^
                                             | (Zero-Hit Off-Market Guard)
          +----------------------------------+----------------------------------+
          |                                  |                                  |
+---------------------+            +---------------------+            +-----------------------+
|        DESK 1       |            |        DESK 2       |            |         DESK 3        |
|    NIFTY Strangle   |            |   ORB Option Seller |            |  MCX GOLDM Spreads    |
|   (Option Selling)  |            | (Range-Break + Rev) |            | (Positional NRML 2L)  |
+---------------------+            +---------------------+            +-----------------------+
| • Dynamic ATR OTM   |            | • 09:20-09:30 Range |            | • 4-10 DTE, SL-block  |
| • 10:00 AM Entry    |            | • ATM + Single Rev  |            | • EMA(20) 1%-4% OTM   |
| • No loss stop      |            | • Spot SL at Range  |            | • Hedge-first Entry   |
| • Roll < ₹20 NextWk |            | • TWAP/EMA/ADX/RSI  |            | • TP 50% / SL 100%    |
| • 15:10 EOD Exit    |            | • 15:10 EOD Exit    |            | • T-1 Expiry Exit     |
+---------------------+            +---------------------+            +-----------------------+
          |                                  |                                  |
          +----------------------------------+----------------------------------+
                                             |
              +-------------------------------------------------------------+
              |                 Shared Core Infrastructure                  |
              +-------------------------------------------------------------+
              | • Headless RFC 6238 TOTP 2FA Authentication                 |
              | • Atomic Inter-Process Lock (.env Sync)                     |
              | • Cross-Desk Strike Collision Avoidance                     |
              | • NSE & MCX Calendar / Market Cutoff Guards                 |
              | • Real-Time Rich HTML Telegram Notifier                     |
              | • Atomic Crash-Resilient JSON State Persistence             |
              | • Full Pytest Unit & Regression Suite                       |
              +-------------------------------------------------------------+
```
---
## Features
### 1. Desk 1: 10:00 AM NIFTY Adaptive Short Strangle Desk
- **Dynamic ATR & OTM Strike Selection**: Uses prior-day 14-day Daily ATR to position OTM strikes at $\max(1.25\times\text{ATR}, 150)$ points (nearest 50 step), preferring non-zero LTP strikes and falling back cleanly to `PRICE` mode (`>= ₹30` OTM strikes) when needed. Automatically rolls 0-DTE expiries to next week (and switches both legs to next week if either LTP is `< ₹20`), and avoids strikes already held by the ORB desk.
- **Configurable Strangle Exits**: The desk supports per-leg and portfolio loss stops, but the Compose live configuration disables all loss-triggered exits. Its 80% decay profit target and mandatory `15:10 IST` intraday square-off remain active. The optional untested-leg roll is controlled by `--roll-untested`.
- **Execution Hardening**: Concurrent `ThreadPoolExecutor` CE/PE entry protected by `threading.RLock`, automatic NIFTY freeze-limit (`1755` qty) order slicing with partial-slice rollback protection and restart-safe `slice_state_file` persistence (cleared on exit), partial-fill exit tracking (`exit_filled_qty`) with `MARKET` escalation and settled slice-failure accounting, atomic `.tmp` state persistence (`paper_trades_today.json` vs `trades_today.json`), and periodic 60s LIVE broker reconciliation.
### 2. Desk 2: NIFTY 09:20–09:30 Range-Break + Single-Reversal Option Seller (`orb-option-seller-desk`)
- **Range Breakout + Trend Filters**: Evaluates completed 5-minute NIFTY 50 bars after the `09:20–09:30` opening range (`range_high`/`range_low`) with a `5s` candle-close buffer, aligned with intraday `TWAP`, `EMA(9/21)`, `5m ADX(14) >= 20`, and multi-timeframe RSI (`5m > 15m & > 50` for bullish; inverted for bearish).
- **ATM Execution + Single Intraday Reversal**: Sells ATM `PE` on bullish breakouts or ATM `CE` on bearish breakdowns (avoiding strikes held by StrangleDesk), sized at 10 lots in live production. Uses a spot stop-loss at `range_low` (PE) / `range_high` (CE), allows **1 intraday reversal** to the opposite ATM option before `15:00 IST`, books full profit at a configurable daily profit target (`₹21,000` default via `--profit-target`, `0` disables), and performs mandatory `15:10 IST` EOD square-off.
- **Execution Hardening**: `OrderManager` fill verification with `MARKET` escalation, `ENTRY_PENDING` / `exit_pending_reason` broker reconciliation, NSE event-day skip, and isolated `PAPER`/`LIVE` state files.
### 3. Desk 3: MCX GOLDM Positional Credit Spreads (`mcx-goldm-spread-desk`)
- **Defined-Risk `4–10 DTE` Positional Spreads**: Evaluates active `GOLDM` contracts (`18:00 IST` daily entry check) by pairing the monthly option expiry (`₹500` strike step, `₹0.50` tick, `contract_multiplier = 10`) with the earliest futures contract `fut_expiry >= opt_expiry`. Computes daily `EMA(20)` trend + slope on prior futures closes + live LTP and sells `1%` OTM / buys `4%` OTM Bull Put (`PE`) or Bear Call (`CE`) spreads after passing `<= 1.5%` bid-ask spread, `OI >= 100`, and minimum credit checks.
- **Exits & Re-Entry Guards**: Monitors every `60s` for `TP_50` (buyback `<= 50%` of entry credit), `SL_100` (buyback `>= 200%` of entry credit), or mandatory `EXPIRY_T_MINUS_1` (`<= 1` calendar day to expiry at `18:00+` or `0` DTE). Allows same-expiry re-entry by default (`block_reentry_on_sl = False`, matching backtest), with optional `--block-reentry-on-sl` or `--one-trade-per-expiry` persisted via `blocked_expiry` in `data/mcx_goldm_spread_state.json`.
- **Execution Hardening**: `NRML` hedge-first entry / short-first exit via `OrderManager` and `McxSpreadExecutor`, protective wing rollback on failed short entry, non-terminal order deferral (`_reconcile_unresolved_order`), cumulative exit price weighting, and atomic `.tmp -> os.replace` JSON persistence via `JsonStateStore`.
### 4. Zero-Hit Off-Market Safety & Auth Core
- **Zero Kite API Hits Off-Market**: Desks verify `is_market_open()` (`09:15–15:30 IST` + `NSE_HOLIDAYS_2026` + fixed national closures + optional `data/exchange_holidays.json` overrides) and `is_mcx_market_open()` (full/evening-only MCX holidays and US DST-aware `23:30`/`23:55 IST` close) before hitting broker endpoints on holidays/weekends.
- **Automated Headless TOTP & Cross-Container Sync**: Daily login via `pyotp` RFC 6238 with proactive token validation (`08:00 AM` NSE) that adopts already-fresh `.env` tokens from peer containers before forcing a new login.
- **Atomic Inter-Process Lock**: File-locking (`data/.kite_auth.lock`, failing closed with `TimeoutError` on timeout) and per-desk `RLock` retries ensure concurrent containers (`strangle-desk`, `orb-option-seller-desk`, `mcx-goldm-spread-desk`) never invalidate each other's active sessions.
---
## Setup & Installation
### Prerequisites
- Python $\ge 3.10$
- [uv](https://github.com/astral-sh/uv) package manager
- Zerodha Kite Connect developer account
```bash
# 1. Clone the repository
git clone https://github.com/sharadprsnwithai/nifty_strangle_desk.git
cd nifty_strangle_desk
# 2. Set up virtual environment and install dependencies
uv venv
uv sync   # or: uv pip install -r requirements.txt
# 3. Configure credentials
cp .env.example .env
```
### Required `.env` Variables:
```ini
KITE_API_KEY=your_api_key
KITE_API_SECRET=your_api_secret
KITE_USER_ID=your_user_id
KITE_PASSWORD=your_password
KITE_TOTP_KEY=your_base32_totp_secret
# Telegram Notifications
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```
---
## CLI Usage Guide
### 1. Account Positions Viewer
```bash
# Display formatted positions table
uv run python main.py
# Filter for open positions only
uv run python main.py --open-only
# View intraday day positions
uv run python main.py --day
# Force fresh Kite login and token renewal
uv run python main.py --force-login
```
---
### 2. Desk 1: NIFTY Adaptive Short Strangle Desk
```bash
# Run Paper Trading simulation (10 Lots, ATR 1.25x strikes)
uv run python run_strategy.py --paper --lots 10 --strike-mode ATR --atr-multiplier 1.25 --no-morning-filter
# Single evaluation pass
uv run python run_strategy.py --paper --once
# Live Production Trading via Kite Connect
uv run python run_strategy.py --live --lots 10 --order-type LIMIT --limit-buffer-pct 0.05 --no-sl --no-roll-untested --entry-time 10:00 --exit-time 15:10 --no-morning-filter --max-adr14 0 --no-regime-filter --strike-mode ATR --atr-multiplier 1.25
# Historical NIFTY Backtest CLI (defaults match live: --no-leg-sl, --no-roll-untested, 15:10 exit, event-day skip, Rs 20 min leg premium)
uv run python run_backtest.py --days 180 --strike-mode ATR --atr-multiplier 1.25 --exit-cutoff 15:10
```
---
### 3. Desk 2: NIFTY 09:20–09:30 Range-Break + Single-Reversal Option Seller
```bash
# Paper simulation (10 Lots, 09:20-09:30 ORB + Single Reversal, ADX>=20, Rs 21k profit target)
uv run python scripts/run_orb_option_seller_desk.py --paper --lots 10 --poll 5 --candle-buffer 5 --entry-cutoff 15:00 --exit-time 15:10 --min-adx 20 --profit-target 21000

# Live Production Execution
uv run python scripts/run_orb_option_seller_desk.py --live --lots 10 --poll 5 --candle-buffer 5 --entry-cutoff 15:00 --exit-time 15:10 --min-adx 20 --profit-target 21000

# 1-Year Forward Backtest (5m NIFTY + India VIX, --max-loss 0 & --profit-target 21000 matching live)
uv run python scripts/backtest_orb_option_seller.py --months 12 --lots 10 --min-adx 20 --max-loss 0 --profit-target 21000 --exit-time 15:10
```
---
### 4. Desk 3: MCX GOLDM Final-4–10-DTE Credit Spreads Desk
```bash
# Run Paper Mode (default: GOLDM, 2 lots, 60s poll, atomic JSON state)
uv run python scripts/run_mcx_goldm_spread_desk.py --paper --lots 2

# Single evaluation pass in Paper mode
uv run python scripts/run_mcx_goldm_spread_desk.py --paper --lots 2 --once

# Backtest MCX credit spreads
uv run python scripts/backtest_mcx_credit_spreads.py --symbols GOLDM --months 12 --lots 2
```
---
## Docker & Container Deployment
The platform is containerized using Docker and Docker Compose with `Asia/Kolkata` timezone pre-configured.
### `docker-compose.yml` Services:
- `strangle-desk`: NIFTY Adaptive Short Strangle Desk (10 Lots Live, `10:00 -> 15:10`, `ATR 1.25`, no loss-triggered exit, 80% decay target, no untested-leg roll).
- `orb-option-seller-desk`: NIFTY 09:20–09:30 Range-Break + Single-Reversal Option Seller (10 Lots Live, `5s` candle buffer, `ADX >= 20`, `15:00` entry cutoff, `15:10` EOD, `₹21,000` daily profit target, no daily max-loss cap).
- `mcx-goldm-spread-desk`: MCX `GOLDM` Positional Credit Spreads Desk (2 Lots Live, `NRML`, `4–10 DTE`, `1%–4%` OTM `EMA(20)`, `TP 50%` / `SL 100%` / `T-1`, atomic JSON state at `/app/data/mcx_goldm_spread_state.json`).

```bash
# Start all desks in the background
docker compose up -d --build

# Or start just the MCX GOLDM spread desk
docker compose up -d --build mcx-goldm-spread-desk

# Stream logs for a specific desk
docker compose logs -f strangle-desk
docker compose logs -f orb-option-seller-desk
docker compose logs -f mcx-goldm-spread-desk

# Stop desks
docker compose down
```

---

## Testing & Quality Assurance

The codebase features automated unit and regression tests for all three desks and shared infrastructure:

```bash
uv run pytest
```

### Coverage Highlights:
- **Authentication & Concurrency**: Headless TOTP generation, token validation, atomic `.env.tmp` updates, `interprocess_auth_lock`, and thread-safe `RLock` retries.
- **Market Hours & Holidays**: NSE exchange calendar, fixed cross-year national holidays, weekends, and zero-hit off-market guards.
- **NIFTY Adaptive Strangle**: Shifted prior-day ATR strike selection, freeze-limit slicing & partial rollback cancellation, partial-fill exit escalation, untested-leg ATM rolling, `SINGLE_LEG_10K_EXIT` anti-cascade, and broker reconciliation.
- **NIFTY 09:20–09:30 ORB Option Seller**: Completed-5m-bar guard, `ADX(14)` & MTF RSI filters, single intraday reversal, strike collision avoidance with StrangleDesk, fill verification, and 60s `LIVE` broker reconciliation.
- **MCX GOLDM Positional Credit Spreads**: `GOLDM` contract/futures pairing, `EMA(20)` trend + `1%–4%` strike solver, hedge-first / short-first `NRML` execution, non-terminal order retry deferral, weighted-average exit fill tracking, crash recovery, and `one_trade_per_expiry` cooldown persistence.

---

## Project Structure
```
├── config.py                      # Core Kite configuration loader
├── main.py                        # Positions viewer entrypoint
├── run_strategy.py                # NIFTY Strangle Desk CLI entrypoint
├── run_backtest.py                # NIFTY Strangle Backtest CLI entrypoint
├── docker-compose.yml             # Multi-service container definitions (Strangle + ORB + MCX)
├── Dockerfile                     # Python 3.12 + uv runtime targets
├── kite/                          # Zerodha Kite Connect client & auth
│   ├── auth.py                    # Automated headless TOTP login
│   ├── client.py                  # Token caching & atomic process lock
│   └── positions.py               # Position summary & formatting
├── notifications/
│   ├── formatters.py              # Pure HTML Telegram alert formatters
│   └── telegram.py                # Telegram HTML alert notifier
├── strategy/                      # Active NIFTY & MCX strategies + shared modules
│   ├── mcx_spreads/               # GOLDM 4-10 DTE NRML credit spread desk
│   │   ├── desk.py                # Lifecycle, T-1/TP50/SL100 exits, JSON persistence
│   │   ├── executor.py            # Hedge-first / short-first NRML executor
│   │   ├── models.py              # Lossless McxSpreadConfig & SpreadPositionState
│   │   ├── signals.py             # MCX hours, contract lookup, EMA(20) & strikes
│   │   └── specs.py               # GOLDM/SILVERM specs & MCX fee calculator
│   ├── backtest.py                # NIFTY 5-minute Strangle simulator
│   ├── broker_utils.py            # Shared broker position & short reconciliation
│   ├── costs.py                   # NSE F&O statutory taxes & slippage
│   ├── event_calendar.py          # Budget / Election / RBI MPC event calendar
│   ├── holidays.py                # NSE calendar / market hours guards
│   ├── indicators.py              # Shared RSI(14), MTF RSI, ADX(14), Supertrend
│   ├── ledger.py                  # Trade ledger & exit diagnostics
│   ├── logger.py                  # Rotating file loggers
│   ├── nifty_regime.py            # LLM & rule-based 09:45 regime classifier
│   ├── option_chain.py            # NIFTY ATR/PRICE strike discovery & collision guards
│   ├── options_model.py           # Black-76 & fractional DTE pricing
│   ├── orb_option_seller_desk.py  # NIFTY 09:20-09:30 ORB + Single-Reversal Seller
│   ├── order_manager.py           # NSE & MCX execution & freeze-limit slicing
│   ├── protocols.py               # Execution & session refresher protocols
│   ├── specs.py                   # Shared desk constants & defaults
│   ├── state_store.py             # Atomic JSON state persistence
│   └── strangle_desk.py           # NIFTY Strangle lifecycle, rolling & reconcile
├── scripts/                       # Runners, backtesters & utilities
│   ├── archive_logs.py
│   ├── backtest_mcx_credit_spreads.py
│   ├── backtest_orb_option_seller.py
│   ├── fetch_nifty_3y.py
│   ├── fetch_nifty_vix_5m.py
│   ├── run_mcx_goldm_spread_desk.py
│   ├── run_orb_option_seller_desk.py
│   ├── test_telegram.py
│   └── update_calendars.py
└── tests/                         # Pytest test suite
```

## Code quality checks

With uv installed, enable the checks once per clone:

```sh
uv sync --frozen --group dev --no-install-project
uv pip install -r requirements-quality.txt
uv run --no-sync pre-commit install
```

Each commit checks staged Python files with Ruff, runs `mypy .` static type checks, and runs the full pytest suite.
To scan all tracked files after a fix, run `uv run --no-sync pre-commit run --all-files`.
GitHub Actions runs the same full scan on pushes and pull requests. The job name
for branch protection is `Trading desk quality`.
