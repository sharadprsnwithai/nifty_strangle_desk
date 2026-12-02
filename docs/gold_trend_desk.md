# Desk 4: MCX Gold Mini (`GOLDM`) Trend-Following Credit Spread Desk

A swing option-selling desk (`NRML`) for **MCX Gold Mini (`GOLDM`)** that aligns OTM vertical credit spreads with the daily trend and manages risk with defined-width wings, a `1.00×` credit stop-loss, an end-of-evening `EMA20` trend-break check, and a mandatory pre-expiry devolvement guard.

## Core Strategy Rules
- **Instrument & Sizing:** MCX `GOLDM` Options (`1 lot = 100g`, quoted per `10g` → `₹1/unit = ₹10/lot`; dynamic `tick_size` from Kite `instruments("MCX")`).
- **Trend Signal (Daily `GOLDM` Futures):**
  - **Uptrend (`BULL`):** `Close > EMA(20) > EMA(50)` → Sell **Bull Put Spread** (short `PE` at `ATM - otm_atr_mult × ATR(14)`, long `PE` `₹1,500` further OTM).
  - **Downtrend (`BEAR`):** `Close < EMA(20) < EMA(50)` → Sell **Bear Call Spread** (short `CE` at `ATM + otm_atr_mult × ATR(14)`, long `CE` `₹1,500` further OTM).
- **Entry Window & Filters:** `18:30–22:30 IST` (US/COMEX overlap), `10–25 DTE` expiry, `min_credit_pts >= 20`, `max_bid_ask_spread <= 150`, `1`-day cooldown after closing.
- **Execution Order & Safety:**
  - **Entry:** Buys protective long wing **first** (spread margin + zero naked exposure) and verifies fill before selling the short leg. Automatically unwinds the long wing (`MARKET`) if the short leg fails/rejects.
  - **Exit:** Closes short leg **first** (`MARKET` escalation on partial/timeout) before selling the long wing.
  - **Devolvement Guard:** Exits unconditionally at `<= 3 DTE` (`PRE_EXPIRY_GUARD`) and `>= 10` trading days (`MAX_HOLD_DAYS`) even if quote fetches fail, preventing MCX ITM futures devolvement.

---

## Configuration Profiles (Default vs. Option A)

Both profiles share `wing_width=1500`, `tp_fraction=0.50`, `sl_multiple=1.00`, `min_dte=10`, `max_dte=25`, `force_exit_dte=3`, and `max_hold_days=10`. Metrics below are from the 3-year (`2024-03-04` to `2026-11-18`) **10-lot (`1 kg`)** stress-tested backtest (`GC=F` + `^GVZ`, intraday H/L SL check, `₹4/10g` per-leg slippage + MCX statutory fees):

| Parameter / Metric | **New Default (Low Drawdown)** | **Option A (Higher P&L & Win Rate)** |
| :--- | :--- | :--- |
| **`--otm-atr-mult`** | `1.25` | `1.0` |
| **`--sl-multiple`** | `1.00` | `1.00` |
| **EMA20 Trend-Break Exit (`22:15 IST`)** | `--ema-exit` *(enabled)* | `--no-ema-exit` *(disabled)* |
| **Trades (`3Y`)** | `81` | `64` |
| **Win Rate** | `64.2%` | **`79.7%`** |
| **Net P&L (`10 lots`)** | `+₹3,84,097` | **`+₹4,73,578`** |
| **Profit Factor** | `1.64` | **`1.81`** |
| **Max Drawdown** | **`₹1,05,184`** | `₹1,58,909` |
| **Worst Single Trade** | **`-₹56,076`** | `-₹68,826` |
| **Calmar Ratio (`Net / MaxDD`)** | **`3.65`** | `2.98` |

---

## Switching Profiles

### 1. New Default (Active in `Dockerfile` & `docker-compose.yml`)
```bash
# Paper trading (default 1 lot)
uv run python scripts/run_gold_trend_desk.py --paper --lots 1

# Live trading (explicit default flags)
uv run python scripts/run_gold_trend_desk.py --live --lots 1 --product NRML --otm-atr-mult 1.25 --wing-width 1500 --tp-fraction 0.50 --sl-multiple 1.00 --ema-exit
```

### 2. Switching to Option A (Higher Net P&L & Win Rate, No EMA20 Exit)
Via CLI:
```bash
uv run python scripts/run_gold_trend_desk.py --paper --lots 1 --product NRML --otm-atr-mult 1.0 --wing-width 1500 --tp-fraction 0.50 --sl-multiple 1.00 --no-ema-exit
```

Or in `docker-compose.yml` under `gold-trend-desk.command`:
```yaml
command: ["--paper", "--lots", "1", "--product", "NRML", "--otm-atr-mult", "1.0", "--wing-width", "1500", "--tp-fraction", "0.50", "--sl-multiple", "1.00", "--no-ema-exit", "--min-dte", "10", "--max-dte", "25", "--force-exit-dte", "3", "--max-hold-days", "10", "--poll", "15"]
```
Then apply with:
```bash
docker compose up -d --build gold-trend-desk
```
