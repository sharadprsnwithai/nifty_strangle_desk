# Sharad's Quantitative NIFTY Options Trading Desk
A NIFTY option-selling platform connected to Zerodha Kite Connect with automated headless TOTP authentication, two existing execution desks (`strangle-desk` and `directional-orb-desk`), an alert-only RBR desk, Telegram notifications, and Docker support.
---
## Architecture Overview
```
              +---------------------------------------------+
              |        Zerodha Kite Connect API Gateway     |
              +---------------------------------------------+
                                     ^
                                     | (Zero-Hit Off-Market Guard)
                 +-------------------+-------------------+
                 |                                       |
      +---------------------+                 +---------------------+
      |        DESK 1       |                 |        DESK 2       |
      |    NIFTY Strangle   |                 |    NIFTY 30m ORB    |
      |   (Option Selling)  |                 | (Directional Sell)  |
      +---------------------+                 +---------------------+
      | • Dynamic ATR OTM   |                 | • 30m ORB (09:45)   |
      | • 10:00 AM Entry    |                 | • 100 OTM Naked     |
      | • Combined 10k SL   |                 | • 50% SL / Trailing |
      | • Roll Untested Leg |                 | • ADX & MTF RSI Gate|
      | • 15:10 EOD Exit    |                 | • 15:10 EOD Exit    |
      +---------------------+                 +---------------------+
                 |                                       |
                 +-------------------+-------------------+
                                     |
              +---------------------------------------------+
              |         Shared Core Infrastructure          |
              +---------------------------------------------+
              | • Headless RFC 6238 TOTP 2FA Authentication |
              | • Atomic Inter-Process Lock (.env Sync)     |
              | • Cross-Desk Strike Collision Avoidance     |
              | • NSE Calendar & Market Cutoff Guards       |
              | • Real-Time Rich HTML Telegram Notifier     |
              | • Atomic Crash-Resilient State Persistence  |
              | • Full Pytest Unit & Regression Suite       |
              +---------------------------------------------+
```
---
## Features
### 1. Desk 1: 10:00 AM NIFTY Adaptive Short Strangle Desk
- **Dynamic ATR & OTM Strike Selection**: Uses prior-day 14-day Daily ATR to position OTM strikes at $\max(1.25\times\text{ATR}, 150)$ points (nearest 50 step), preferring non-zero LTP strikes and falling back cleanly to `PRICE` mode (`>= ₹30` OTM strikes) when needed. Automatically rolls 0-DTE expiries to next week and avoids strikes already held by the ORB desk.
- **Combined loss exit**. The live Compose profile disables per-leg stops, trailing, and rolling. When the combined gross P&L reaches a ₹10,000 loss, the desk submits buy-to-cover orders for both still-open legs. With rolling disabled, an 80% decay target on either leg also prompts the desk to close the other open leg.
- **Execution Hardening**: Concurrent `ThreadPoolExecutor` CE/PE entry protected by `threading.RLock`, automatic NIFTY freeze-limit (`1755` qty) order slicing with partial-slice rollback protection, partial-fill exit tracking (`exit_filled_qty`) with `MARKET` escalation, atomic `.tmp` state persistence (`paper_trades_today.json` vs `trades_today.json`), and periodic 60s LIVE broker reconciliation.
### 2. Desk 2: NIFTY 30m ORB Directional Option Selling Desk
- **Directional Breakout + Trend Filters**: Evaluates completed 5-minute NIFTY 50 bars after the `09:15–09:44` 30-minute ORB (`ORB High`/`ORB Low`) aligned with intraday `TWAP`, `EMA(9/21)`, `5m ADX(14)`, and multi-timeframe RSI (`5m > 15m & > 50` for bullish; inverted for bearish).
- **100 OTM Naked Execution**: Sells `ATM - 100 PE` on bullish breakouts or `ATM + 100 CE` on bearish breakdowns (auto-rolling 0-DTE to next week and avoiding strikes held by StrangleDesk), sized at 10 lots in live production.
- **Risk Management & Verification**: `50%` SL with `30%` decay cost-trailing, `75%` target decay, `15:10 IST` EOD exit in live compose, `OrderManager` fill verification with `MARKET` escalation, 60s `LIVE` broker reconciliation, and isolated `PAPER`/`LIVE` state files.
### 3. Zero-Hit Off-Market Safety & Auth Core
- **Zero Kite API Hits Off-Market**: Desks verify `is_market_open()` (`09:15–15:30 IST` + `NSE_HOLIDAYS_2026` + fixed national closures) before hitting broker endpoints on holidays/weekends.
- **Automated Headless TOTP & Cross-Container Sync**: Daily login via `pyotp` RFC 6238 with proactive token validation (`08:00 AM` NSE) that adopts already-fresh `.env` tokens from peer containers before forcing a new login.
- **Atomic Inter-Process Lock**: File-locking (`data/.kite_auth.lock`) and per-desk `RLock` retries ensure concurrent containers (`strangle-desk`, `directional-orb-desk`) never invalidate each other's active sessions.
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
uv run python run_strategy.py --live --lots 10 --order-type LIMIT --limit-buffer-pct 0.05 --max-loss 10000 --no-single-leg-exit --no-trail-cost --no-roll-untested --entry-time 10:00 --exit-time 15:10 --no-morning-filter --max-adr14 0 --no-regime-filter --strike-mode ATR --atr-multiplier 1.25
# Historical NIFTY Backtest CLI & 3-Year Adaptive Backtest
uv run python run_backtest.py --days 180 --strike-mode ATR --atr-multiplier 1.25 --exit-cutoff 15:10
uv run python scripts/backtest_nifty_3y.py
```
---
### 3. Desk 2: NIFTY 30m ORB Directional Option Selling Desk
```bash
# Paper simulation (10 Lots, 30m ORB 09:45, 100 OTM Naked, 50% SL, ADX>=18)
uv run python scripts/run_directional_orb_desk.py --paper --lots 10 --min-adx 18 --max-orb-width-pct 0 --no-regime-filter --exit-time 15:10

# Live Production Execution
uv run python scripts/run_directional_orb_desk.py --live --lots 10 --order-type LIMIT --limit-buffer-pct 0.05 --no-max-loss --min-adx 18 --max-orb-width-pct 0 --no-regime-filter --exit-time 15:10

# Backtest (124-day cache & 20-day actual Kite VIX)
uv run python scripts/backtest_directional_orb.py --single --orb-end 09:45 --otm-offset 100 --leg-sl 0.50 --lots 10
uv run python scripts/backtest_directional_orb.py --fetch-kite --use-vix --days 20 --single --orb-end 09:45 --otm-offset 100 --leg-sl 0.50 --lots 10
```
---
### 4. Desk 3: NIFTY 09:30 Range Break + Reversal (RBR)
This desk is **Telegram alert-only**. It does not place, modify, or cancel broker orders. It ignores the 09:15 candle, uses 09:20/09:25 for the range, signals an ATM short PE/CE on a completed close outside the range, and allows one reversal after the first spot-boundary stop.

```bash
# Run RBR alert monitoring (one lot, 15:15 square-off)
uv run python scripts/run_rbr_desk.py --underlying NIFTY --lots 1

# Optional next-expiry selection, premium-near-Rs-20 hedge alerts, and 15:25 square-off
uv run python scripts/run_rbr_desk.py --skip-0-1-dte --use-hedge --exit-time 15:25
```

See [docs/RBR_DESK.md](docs/RBR_DESK.md) for behavior, state handling, and execution limitations.
---
## Docker & Container Deployment
The platform is containerized using Docker and Docker Compose with `Asia/Kolkata` timezone pre-configured.
### `docker-compose.yml` Services:
- `strangle-desk` runs the NIFTY ATR strangle live at 10 lots from 10:00 to 15:10 IST with Telegram alerts, a ₹10,000 combined loss trigger, and rolling disabled.
- `directional-orb-desk`: NIFTY 30m ORB Directional Option Selling Desk (10 Lots **Paper**, `--no-telegram`, `09:45` ORB, `100` OTM, `50%` SL, `15:10` EOD).
- `orb-option-seller-desk`: NIFTY `09:20–09:30` Range-Break + Single-Reversal Option Selling Desk (10 Lots **Live** with Telegram alerts, TWAP/EMA/ADX/MTF-RSI filters, `5s` candle buffer, `15:10` EOD).

```bash
# Start both desks in the background
docker compose up -d --build

# Stream logs for a specific desk
docker compose logs -f strangle-desk
docker compose logs -f directional-orb-desk

# Stop both desks
docker compose down
```

---

## Testing & Quality Assurance

The codebase features automated unit and regression tests for both NIFTY desks and shared infrastructure:

```bash
uv run pytest
```

### Coverage Highlights:
- **Authentication & Concurrency**: Headless TOTP generation, token validation, atomic `.env.tmp` updates, `interprocess_auth_lock`, and thread-safe `RLock` retries.
- **Market Hours & Holidays**: NSE exchange calendar, fixed cross-year national holidays, weekends, and zero-hit off-market guards.
- **NIFTY Adaptive Strangle**: Shifted prior-day ATR strike selection, freeze-limit slicing & partial rollback cancellation, partial-fill exit escalation, untested-leg ATM rolling, `SINGLE_LEG_10K_EXIT` anti-cascade, and broker reconciliation.
- **NIFTY 30m ORB Directional**: Completed-5m-bar guard, `ADX(14)` & MTF RSI filters, strike collision avoidance with StrangleDesk, fill verification, and 60s `LIVE` broker reconciliation.

---

## Project Structure
```
├── config.py                      # Core Kite configuration loader
├── main.py                        # Positions viewer entrypoint
├── run_strategy.py                # NIFTY Strangle Desk CLI entrypoint
├── run_backtest.py                # NIFTY Strangle Backtest CLI entrypoint
├── docker-compose.yml             # Multi-service container definitions (Strangle + ORB)
├── Dockerfile                     # Python 3.12 + uv runtime targets
├── kite/                          # Zerodha Kite Connect client & auth
│   ├── auth.py                    # Automated headless TOTP login
│   ├── client.py                  # Token caching & atomic process lock
│   └── positions.py               # Position summary & formatting
├── notifications/
│   └── telegram.py                # Telegram HTML alert notifier
├── strategy/                      # Active NIFTY strategies & shared modules
│   ├── backtest.py                # NIFTY 5-minute Strangle simulator
│   ├── costs.py                   # NSE F&O statutory taxes & slippage
│   ├── directional_orb_desk.py    # NIFTY 30m ORB Directional Option Desk
│   ├── event_calendar.py          # Budget / Election / RBI MPC event calendar
│   ├── holidays.py                # NSE calendar / market hours guards
│   ├── ledger.py                  # Trade ledger & exit diagnostics
│   ├── logger.py                  # Rotating file loggers
│   ├── nifty_regime.py            # LLM & rule-based 09:45 regime classifier
│   ├── option_chain.py            # NIFTY ATR/PRICE strike discovery & collision guards
│   ├── options_model.py           # Black-76 & fractional DTE pricing
│   ├── order_manager.py           # NSE execution & freeze-limit slicing
│   └── strangle_desk.py           # NIFTY Strangle lifecycle, rolling & reconcile
├── scripts/                       # ORB/Strangle runners, backtesters & utilities
│   ├── analyze_strangle_orb_hedge.py
│   ├── backtest_directional_orb.py
│   ├── backtest_nifty_3y.py
│   ├── backtest_nifty_orb_vs_strangle.py
│   ├── research_orb_improvements.py
│   ├── run_directional_orb_desk.py
│   ├── run_nifty_paper_study.py
│   ├── run_nifty_regime.py
│   └── strangle_monthly_report.py
└── tests/                         # Pytest test suite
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

### NIFTY hedged strategy comparison

```sh
python -m scripts.compare_nifty_risk --lots 10
python -m scripts.compare_nifty_risk --kite --lots 1 --output data/nifty_risk_session.json
```

The cached comparison compares the naked 100-point ORB against fixed-strike and
20-delta credit spreads. It compares the ATR strangle with roll, without roll,
with 200-point protective wings and no roll, and with the same wings plus a
0.60% morning-range filter. All variants retain short-premium stop and target
rules. The comparison starts at zero equity and includes cash days. Use
`--wing-width`, `--orb-delta`, or `--morning-range` to change the paper research
parameters. `--risk-budget` limits expiry-payoff loss per hedged position and
skips candidates which exceed that amount at the requested lot count.

Cached mode uses completed 5-minute NIFTY and India VIX data and synthetic
bid/ask prices. Expiry is inferred from observed sessions for that period.
Kite mode must start during the regular NSE session before 09:50 IST and runs
through the 15:10 exit. It uses the current instrument master and fresh Kite
top-of-book quotes with enough displayed quantity. Fills are simulated. Strike
lookup is strict and both sides of each hedge must be quoted. These are matched
research baselines, with entry and exit modeled at observed prices and without
the production desks' limit-order or fallback strike execution.
