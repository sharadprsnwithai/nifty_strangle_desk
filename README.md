# Sharad's Quantitative Trading Desk
A production-grade algorithmic trading platform connected to the Zerodha Kite Connect API with automated headless TOTP 2FA authentication, multi-strategy execution desks, off-market zero-hit safety guards, Telegram alert dispatching, and Docker containerization.
---
## Architecture Overview
```
                                      +---------------------------------------------+
                                      |        Zerodha Kite Connect API Gateway     |
                                      +---------------------------------------------+
                                                             ^
                                                             | (Zero-Hit Off-Market Guard)
     +--------------------------------------------+--------------------------------------------+
     |                                            |                                            |
+---------------------+ +---------------------+ +---------------------+ +---------------------+ +---------------------+
|        DESK 1       | |        DESK 2       | |        DESK 3       | |        DESK 4       | |     MCX WATCHDOG    |
|    NIFTY Strangle   | |   NSE Stock Swing   | |    NIFTY 30m ORB    | |   MCX Commodities   | |    Dedicated Risk   |
|   (Option Selling)  | |      (Cash CNC)     | | (Directional Sell)  | |  (Credit Spreads)   | |    (Auto-Flatten)   |
+---------------------+ +---------------------+ +---------------------+ +---------------------+ +---------------------+
| • Dynamic ATR OTM   | | • Footprint Vol Acc | | • 30m ORB (09:45)   | | • SILVERMIC / CRUDE | | • 10s Loop Poll     |
| • Morning Filter    | | • 2.0% Risk / Slot  | | • 100 OTM Naked     | | • Breakout & Regimes| | • Hard Max-Loss Cap |
| • Single-Leg Exit   | | • 3 Concurrent Slots| | • 50% SL / Trailing | | • 50% SL + BE Trail | | • Panic Cancel Orders|
| • 10k Portfolio Cap | | • 15:20 Daily Rebal | | • ADX & Width Filter| | • Bounded-Limit Ret | | • Closes Live & St  |
| • 15:15 EOD Exit    | | • Zero Margin Risk  | | • 15:15 EOD Exit    | | • Isolated State    | | • Instant TG Alert  |
+---------------------+ +---------------------+ +---------------------+ +---------------------+ +---------------------+
     |                                            |                                            |
     +--------------------------------------------+--------------------------------------------+
                                                  |
                           +---------------------------------------------+
                           |         Shared Core Infrastructure          |
                           +---------------------------------------------+
                           | • Headless RFC 6238 TOTP 2FA Authentication |
                           | • Atomic Inter-Process Lock (.env Sync)     |
                           | • NSE & MCX Calendars + Cutoff Guards       |
                           | • Real-Time Rich HTML Telegram Notifier     |
                           | • Atomic Crash-Resilient State Persistence  |
                           | • Full Pytest Unit & Regression Suite       |
                           +---------------------------------------------+
```
---
## Features
### 1. Desk 1: 10:00 AM NIFTY Adaptive Short Strangle Desk
- **Dynamic ATR & OTM Strike Selection**: Uses prior-day 14-day Daily ATR to position OTM strikes at $\max(1.25\times\text{ATR}, 150)$ points (nearest 50 step), preferring non-zero LTP strikes and falling back cleanly to `PRICE` mode (`>= ₹30` OTM strikes) when needed. Automatically rolls 0-DTE expiries to next week.
- **Morning Range Trend Filter (09:15–09:59 IST)**: Skips sessions where pre-10:00 AM range is $\ge 0.60\%$ of open, with `TokenException` propagation so auth failures are never masked.
- **Single-Leg Exit & Pending Cost Trailing**: When one leg hits its leg stop-loss (`--leg-sl-pct`, default `0.70` = +70%) or `SINGLE_LEG_10K_EXIT` closes the losing leg on a ₹10,000 portfolio breach, only the losing leg is exited (without same-tick cascading on the surviving leg). The surviving leg trails to entry cost immediately if profitable or arms `cost_trail_pending` to lock breakeven once it drops below entry.
- **Execution Hardening**: Concurrent `ThreadPoolExecutor` CE/PE entry protected by `threading.RLock`, automatic NIFTY freeze-limit (`1755` qty) order slicing with partial-slice rollback protection, partial-fill exit tracking (`exit_filled_qty`) with `MARKET` escalation, atomic `.tmp` state persistence with `PAPER` (`paper_trades_today.json`) vs `LIVE` (`trades_today.json`) isolation, and periodic 60s LIVE broker reconciliation.
- **Circuit Breakers & Cutoff**: Portfolio max loss cap (`--max-loss`; **disabled unless you pass a value** — production uses `10000`), 80% decay target, and configurable intraday cutoff exit (`--exit-time`, default `15:15 IST`) with market-hours and post-cutoff entry guards. The desk logs a startup warning when the portfolio cap is disabled.
### 2. Desk 2: NSE Stock Swing Trading Desk (Cash CNC)
- **High-Momentum Universe**: Scans liquid large and mid-cap stocks via Footprint Volume Acceleration (FP-ALL) and multi-factor technical criteria.
- **Strict Risk Sizing**: ₹10,00,000 allocated across 3 concurrent equity slots with a fixed 2.0% capital risk per trade and trailing stop-losses.
- **Daily Rebalance**: Daily scan and CNC rebalance scheduled at 15:20 IST before the cash close. Zero margin calls and zero overnight leverage risk.
- CLI runner: python scripts/run_stock_swing_desk.py --scan or --rebalance or --loop.
### 3. Desk 3: NIFTY 30m ORB Directional Option Selling Desk
- **Directional Breakout + Trend Filters**: Evaluates completed 5-minute NIFTY 50 bars after the `09:15–09:44` 30-minute ORB (`ORB High`/`ORB Low`) aligned with intraday `TWAP`, `EMA(9/21)`, `5m ADX(14) >= 20`, and `ORB Width <= 0.65%`.
- **100 OTM Naked Execution**: Sells `ATM - 100 PE` on bullish breakouts or `ATM + 100 CE` on bearish breakdowns (auto-rolling 0-DTE to next week), sized at 5 lots (`₹10L` capital).
- **Risk Management & Verification**: `50%` SL with `30%` decay cost-trailing, `75%` target decay, `15:15 IST` EOD exit, `OrderManager` fill verification with `MARKET` escalation, 60s `LIVE` broker reconciliation, and isolated `PAPER`/`LIVE` state files.
### 4. Desk 4: MCX Commodities Directional Option Selling Desk & Watchdog
- **Commodity Credit Spreads**: Sells directional Bear-Call or Bull-Put credit spreads on MCX SILVERMIC and CRUDEOIL options.
- **Trend & Regime Analysis**: Trades 15m/30m directional breakouts filtered by regime detection (Rule-based ADX/EMA alignment & optional Gemini LLM regime scoring).
- **Hardened Execution**: Uses McxOrderManager with bounded-limit retry ladders to safely navigate commodity option illiquidity and bid-ask slippage.
- **Independent Risk Watchdog (mcx_watchdog)**: Standalone daemon monitoring open positions every 10s. If portfolio loss breaches the threshold, it cancels working orders, flattens open broker positions via Kite, updates local state, and fires high-priority Telegram alerts.
- CLI runner: python scripts/run_mcx_desk.py --loop and python scripts/run_mcx_desk.py --watchdog.
### 5. Zero-Hit Off-Market Safety & Auth Core
- **Zero Kite API Hits Off-Market**: NSE desks verify `is_market_open()` (`09:15–15:30 IST` + `NSE_HOLIDAYS_2026` + fixed national closures) before hitting broker endpoints on holidays/weekends.
- **Automated Headless TOTP & Cross-Container Sync**: Daily login via `pyotp` RFC 6238 with proactive token validation (`08:00 AM` NSE) that adopts already-fresh `.env` tokens from peer containers before forcing a new login.
- **Atomic Inter-Process Lock**: File-locking (`data/.kite_auth.lock`) and per-desk `RLock` retries ensure concurrent containers (`strangle-desk`, `etf-swing-desk`, `directional-orb-desk`) never invalidate each other's active sessions.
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
# Run Paper Trading simulation (10 Lots, ATR 1.25x strikes, Morning Filter)
uv run python run_strategy.py --paper --lots 10 --strike-mode ATR --atr-multiplier 1.25 --morning-filter
# Single evaluation pass
uv run python run_strategy.py --paper --once
# Live Production Trading via Kite Connect (customizable cutoff)
uv run python run_strategy.py --live --lots 12 --order-type LIMIT --limit-buffer-pct 0.05 --max-loss 12000 --single-leg-exit --trail-cost --morning-filter --strike-mode ATR --atr-multiplier 1.25 --exit-time 14:45
# Historical NIFTY Backtest CLI & 3-Year Adaptive Backtest
uv run python run_backtest.py --days 180 --strike-mode ATR --atr-multiplier 1.25 --morning-filter --exit-cutoff 14:45
uv run python scripts/backtest_nifty_3y.py
```
---
### 3. Desk 2: NSE Stock Swing Trading Desk
```bash
# Execute daily preview scan
uv run python scripts/run_stock_swing_desk.py --scan

# Run Live Production daemon (continuous 15:20 IST scheduler)
uv run python scripts/run_stock_swing_desk.py --live --capital 1000000 --risk 0.02 --slots 3 --loop

# Execute immediate rebalance
uv run python scripts/run_stock_swing_desk.py --live --rebalance
```

---

### 4. Desk 3: NIFTY 30m ORB Directional Option Selling Desk
```bash
# Paper simulation (5 Lots for Rs 10L, 30m ORB 09:45, 100 OTM Naked, 50% SL, ADX>=20, ORB<=0.65%)
uv run python scripts/run_directional_orb_desk.py --paper --lots 5

# Live Production Execution
uv run python scripts/run_directional_orb_desk.py --live --lots 5 --order-type LIMIT --limit-buffer-pct 0.05

# Backtest (124-day cache & 20-day actual Kite VIX)
uv run python scripts/backtest_directional_orb.py --single --orb-end 09:45 --otm-offset 100 --leg-sl 0.50 --lots 5
uv run python scripts/backtest_directional_orb.py --fetch-kite --use-vix --days 20 --single --orb-end 09:45 --otm-offset 100 --leg-sl 0.50 --lots 5
```

---

### 5. Desk 4: MCX Commodities Directional Option Selling Desk & Watchdog
```bash
# Run MCX Desk continuous loop (Paper mode)
uv run python scripts/run_mcx_desk.py --loop --poll-interval 10

# Run MCX Risk Watchdog daemon
uv run python scripts/run_mcx_desk.py --watchdog --poll-interval 10

# Probe MCX commodity option chains and spreads
uv run python scripts/mcx_probe.py

# Run MCX historical backtests
uv run python scripts/mcx_backtest.py
```

---

## Docker & Container Deployment
The platform is fully containerized using Docker and Docker Compose with `Asia/Kolkata` timezone pre-configured.
### Multi-Desk `docker-compose.yml` Services:
- `strangle-desk`: NIFTY Adaptive Short Strangle Desk (2 Lots Live, ₹10k max loss cap, 15:15 EOD).
- `stock-swing-desk`: NSE Stock Swing Desk (Live ₹10 Lakhs, 3 slots, 15:20 daily loop).
- `directional-orb-desk`: NIFTY 30m ORB Directional Option Selling Desk (2 Lots Live, 100 OTM, 50% SL).
- `mcx-directional-desk`: MCX Commodities Directional Option Desk (SILVERMIC/CRUDEOIL loop).
- `mcx-watchdog`: Standalone MCX Risk Watchdog (10s polling, auto-flattening on max-loss breach).

> **MCX mode note:** both MCX services run in **PAPER** mode by default (the compose
> command has no `--live`). To go live you must pass `--live`, set `MCX_LIVE_ENABLED=true`,
> and satisfy `check_live_gates()` (preflight, static-IP/test-order, IV warm-up, ≥50 paper
> trades with positive expectancy). The desk fetches real market data in both modes.

```bash
# Start all desks in the background
docker compose up -d

# Build or update images
docker compose build

# Stream logs for a specific desk
docker compose logs -f strangle-desk
docker compose logs -f stock-swing-desk
docker compose logs -f directional-orb-desk
docker compose logs -f mcx-directional-desk
docker compose logs -f mcx-watchdog

# Stop all desks
docker compose down
```

---

## Testing & Quality Assurance

The codebase features comprehensive automated unit and regression test coverage across all desks:

```bash
uv run pytest
```

### Coverage Highlights:
- **Authentication & Concurrency**: Headless TOTP generation, token validation, atomic `.env.tmp` updates, `interprocess_auth_lock`, and thread-safe `RLock` retries.
- **Market Hours & Holidays**: NSE/MCX exchange calendars, fixed cross-year national holidays, weekends, and zero-hit off-market guards.
- **NIFTY Adaptive Strangle**: Shifted prior-day ATR strike selection, freeze-limit slicing & partial rollback cancellation, partial-fill exit escalation, `SINGLE_LEG_10K_EXIT` anti-cascade, and broker reconciliation.
- **NIFTY 30m ORB Directional**: Completed-5m-bar guard, `ADX(14) >= 20` & `ORB <= 0.65%` filters, fill verification, and 60s `LIVE` broker reconciliation.
- **NSE Stock Swing Desk**: FP-ALL footprint momentum scoring, trailing stops, and daily 15:20 CNC rebalance.
- **MCX Commodities Desk & Watchdog**: Credit spread entry/exit, `McxOrderManager` bounded-limit retry ladder, corrupt state protection, and standalone watchdog emergency liquidation.

---

## Project Structure
```
├── config.py                      # Core Kite configuration loader
├── main.py                        # Positions viewer entrypoint
├── run_strategy.py                # NIFTY Strangle Desk CLI entrypoint
├── run_backtest.py                # NIFTY Strangle Backtest CLI entrypoint
├── docker-compose.yml             # Multi-service container definitions
├── Dockerfile                     # Optimized Python 3.12 + uv container
├── kite/                          # Zerodha Kite Connect client & auth
│   ├── auth.py                    # Automated headless TOTP login
│   └── client.py                  # Token caching & atomic process lock
├── strategy/                      # Trading strategies & shared modules
│   ├── backtest.py                # NIFTY 5-minute Strangle simulator
│   ├── costs.py                   # NSE F&O statutory taxes & slippage
│   ├── directional_orb_desk.py    # NIFTY 30m ORB Directional Option Desk
│   ├── holidays.py                # NSE & MCX calendars & market hours guard
│   ├── nifty_regime.py            # LLM & rule-based market regime detector
│   ├── logger.py                  # Rotating file loggers
│   ├── option_chain.py            # NIFTY ATR/PRICE OTM strike discovery
│   ├── options_model.py           # Black-76 & fractional DTE pricing
│   ├── order_manager.py           # NSE execution & freeze-limit slicing
│   ├── strangle_desk.py           # NIFTY lifecycle, trailing & reconcile
│   ├── stock_swing/               # NSE Stock Swing Trading Desk (Cash CNC)
│   │   ├── config.py
│   │   ├── desk.py
│   │   ├── order_manager.py
│   │   └── scanner.py
│   └── mcx_desk/                  # MCX Commodities Directional Option Desk
│       ├── desk.py                # Commodity desk lifecycle & state machine
│       ├── executor.py            # Entry/exit spread execution engine
│       ├── order_manager.py       # McxOrderManager with limit retry ladder
│       ├── signal.py              # Commodity directional signal generators
│       ├── types.py               # Signal, position, and order models
│       └── watchdog.py            # Standalone risk and max-loss watchdog
├── scripts/                       # Runners, backtesters, and utilities
│   ├── run_directional_orb_desk.py
│   ├── run_stock_swing_desk.py
│   ├── run_mcx_desk.py
│   ├── run_nifty_regime.py
│   ├── mcx_probe.py
│   ├── mcx_backtest.py
│   └── backtest_nifty_3y.py
├── tests/                         # Pytest test suite
│   ├── mcx_desk/                  # Full MCX desk & watchdog unit tests
│   ├── test_directional_orb_desk.py
│   ├── test_stock_swing.py
│   └── ...
└── data/                          # State JSON files, caches, and universes
```

## Code quality checks

With uv installed, enable the checks once per clone:

```sh
uv sync --frozen --group dev --no-install-project
uv pip install -r requirements-quality.txt
uv run --no-sync pre-commit install
```

Each commit checks staged Python files with Ruff and runs the full pytest suite.
To scan all tracked files after a fix, run `uv run --no-sync pre-commit run --all-files`.
GitHub Actions runs the same full scan on pushes and pull requests. The job name
for branch protection is `Trading desk quality`.

### NIFTY paper comparison

Run `python -m scripts.run_nifty_paper_study` from the repository root using the project environment on an IST host. The monitor uses Kite quotes and paper orders, records the 09:45 decision, and follows both desks independently. Its files live under `data/nifty_paper_study/YYYY-MM-DD/`. Keep the process and computer running through the session. Restart the command after a reboot.

Run `python -m scripts.run_nifty_paper_study --report` for the routed result, ORB alone, and strangle alone. The report uses fully observed sessions and deducts the repository's estimated fees and slippage per completed leg. Each desk writes sampled premiums, trigger details, and recorded exits to `stop_diagnostics.jsonl` next to its state file.
