# MCX Commodities Directional Option-Selling Desk — Design Specification

**Date:** 2026-11-29  
**Status:** Draft (Pending User Review)  
**Target Repository:** `sharads_intraday_option_selling_desk` (`strategy/mcx_desk/`)  

---

## 1. Overview & Goals

Build a new trading desk inside `sharads_intraday_option_selling_desk` that executes **directional option selling** on liquid **MCX commodity options** (`CRUDEOIL`, `NATURALGAS`, `GOLDM`, `SILVERM`) via Zerodha Kite Connect.

Every trade requires **strict dual-gateway consensus** on both **direction** (`BULLISH` vs `BEARISH`) and **holding horizon** (`INTRADAY` vs `POSITIONAL`):
- **Gateway 1 — Technical Gateway:** Deterministic multi-timeframe price action, trend, volatility, and option-chain (IV/OI/PCR) analysis.
- **Gateway 2 — LLM Gateway (Gemini):** Structured macro, news, economic calendar, and price-context synthesis via Google Gemini.
- **Pluggable Extension Hook:** The consensus engine accepts a list of `GatewayVerdict` objects so an optional 3rd gateway (e.g., **Kronos** K-line foundation model) can be attached later in shadow mode (`ENABLE_KRONOS_GATEWAY=false` by default) before ever gaining veto power.

Execution adapts automatically to the agreed horizon:
- **`INTRADAY`:** Naked OTM option selling (`MIS`/`NRML`) with tight premium SL, cost-trailing, decay target, and mandatory pre-close EOD exit.
- **`POSITIONAL`:** Defined-risk OTM credit spreads (`NRML`) with hedge-first execution to cap overnight gap risk and reduce margin.

---

## 2. System Architecture & Module Layout

```text
strategy/mcx_desk/
├── __init__.py
├── config.py             # Commodity specs, lot sizes, risk caps, Gemini & news config
├── models.py             # GatewayVerdict, ConsensusSignal, McxPosition, TradeLeg
├── technical_gateway.py  # 5m/15m/1h/1D technicals + MCX option-chain context
├── news_fetcher.py       # Commodity RSS news + macro calendar (EIA, OPEC+, FOMC)
├── llm_gateway.py        # Gemini structured JSON analyst + TTL cache + fail-safe
├── consensus.py          # Strict direction + horizon consensus + optional Kronos hook
├── execution.py          # MCX option selector, naked & hedge-first spread execution
├── risk.py               # Intraday & positional exits, EOD cutoff, daily circuit breaker
└── desk.py               # Main orchestrator, atomic PAPER/LIVE state, Telegram alerts

scripts/
└── run_mcx_desk.py       # CLI & Docker daemon entrypoint (--paper/--live, --once/--loop)

tests/mcx_desk/
├── test_technical_gateway.py
├── test_llm_gateway.py
├── test_consensus.py
├── test_execution.py
└── test_risk.py
```

### Shared Core Infrastructure Reuse
- **Auth & Locking:** `kite.auth` (headless RFC 6238 TOTP + `data/.kite_auth.lock` atomic cross-container lock).
- **Market Calendar:** `strategy/holidays.py` MCX trading-hours & holiday guard (`09:00–23:30/23:55 IST`, zero Kite API hits off-market).
- **Execution & Ledger:** `strategy/order_manager.py` (`OrderManager` marketable limit + `MARKET` escalation) and `strategy/ledger.py` (`data/trade_ledger.csv`).
- **Notifications:** `notifications/` rich HTML Telegram alerts.

---

## 3. Data Flow & Trigger Lifecycle

```text
[Completed 5m/15m MCX Bar]
        │
        ▼
[1. Technical Gateway] ──(NEUTRAL)──► Skip (0 LLM calls)
        │ (BULLISH/BEARISH + INTRADAY/POSITIONAL)
        ▼
[2. Check Gemini Cache (TTL = 30m)]
        │ (Cache Miss / Expired)
        ▼
[3. News Fetcher + Context Snapshot] ──► [Gemini API (JSON Schema)]
        │                                        │ (Timeout / Error)
        │                                        ▼
        │                                [Fail-Safe: NEUTRAL]
        ▼
[4. Strict Consensus Engine]
   - Active gateways non-NEUTRAL & fresh
   - Exact match: direction AND horizon
   - Both confidence >= 0.65
   - (Optional) Kronos shadow-log if enabled
        │
        ├──(Mismatch / Fail)──► Log rejection reason, no trade
        │
        ▼ (PASS)
[5. Risk Pre-Check]
   - Daily max-loss not breached
   - Concurrent positions < max (2 total, 1 per commodity)
   - Intraday entry cutoff not passed (22:00 IST)
        │
        ▼
[6. Execution]
   - INTRADAY   ──► Naked OTM Sell (PE if Bullish, CE if Bearish)
   - POSITIONAL ──► Credit Spread (Buy Hedge FIRST, then Sell Short)
        │
        ▼
[7. Persist State + Telegram Alert]
```

---

## 4. Component Specifications

### 4.1 Typed Contracts (`models.py`)
- **`Direction`:** `Literal["BULLISH", "BEARISH", "NEUTRAL"]`
- **`Horizon`:** `Literal["INTRADAY", "POSITIONAL", "NONE"]`
- **`GatewayVerdict`:**
  - `gateway_name: str` (`"technical"`, `"llm_gemini"`, `"kronos"`)
  - `direction: Direction`
  - `horizon: Horizon`
  - `confidence: float` (`0.0` to `1.0`)
  - `rationale: str`
  - `generated_at: datetime` (IST)
  - `expires_at: datetime` (IST)
- **`ConsensusSignal`:**
  - `symbol: str` (`CRUDEOIL`, `NATURALGAS`, `GOLDM`, `SILVERM`)
  - `direction: Literal["BULLISH", "BEARISH"]`
  - `horizon: Literal["INTRADAY", "POSITIONAL"]`
  - `combined_confidence: float`
  - `verdicts: list[GatewayVerdict]`
  - `shadow_verdicts: list[GatewayVerdict]`

### 4.2 Technical Gateway (`technical_gateway.py`)
Evaluates completed bars on the active front-month MCX futures contract:
- **Intraday Layer (`5m` & `15m`):** Intraday `VWAP`, `EMA(9)`, `EMA(21)`, `ADX(14)`, `ATR(14)`.
- **Positional Layer (`1h` & `1D`):** Daily `EMA(20)`, `EMA(50)`, `ADX(14)`, Supertrend `(10, 3)`, and 20-day Donchian high/low.
- **Option-Chain Context:** ATM Implied Volatility (IV), Put-Call Ratio (PCR), and nearest high-OI Call/Put resistance/support strikes.
- **Decision Rules:**
  - **`POSITIONAL`:** Daily and 1h trends align (`Daily ADX >= 22`, price cleanly above/below Daily `EMA(20)` and Supertrend) AND 15m confirms momentum in the same direction.
  - **`INTRADAY`:** 5m/15m momentum aligns (`price > VWAP` & `EMA(9) > EMA(21)` for Bullish, inverse for Bearish, with `15m ADX >= 20`), while Daily is range-bound (`Daily ADX < 22`) or near a major S/R wall.
  - **`NEUTRAL`:** Low trend strength (`15m ADX < 18`), conflicting 5m/15m signals, or missing bar history.

### 4.3 News Fetcher & LLM Gateway (`news_fetcher.py`, `llm_gateway.py`)
- **News & Macro Context (`news_fetcher.py`):**
  - Polls configured commodity RSS feeds (energy, precious metals, macro) filtered by symbol keywords and recency (`<= 24h`), deduplicated and capped to top 8 headlines to keep prompts compact.
  - Checks a lightweight economic-event calendar (EIA Crude/NatGas inventory windows, OPEC+ meetings, FOMC/US CPI) and flags whether a high-impact binary release occurs within the next 24 hours.
- **Gemini Analyst (`llm_gateway.py`):**
  - Uses `google-genai` SDK configured via `.env` (`GEMINI_API_KEY`, `GEMINI_MODEL`, default `gemini-2.5-flash`).
  - Enforces structured JSON output via `response_schema` matching `direction`, `horizon`, `confidence`, and `rationale`, with `temperature=0.1` and `timeout=10s`.
  - **Prompt Guidance:** Instructs Gemini to prefer `INTRADAY` when the catalyst is short-term or a high-impact binary event (e.g., EIA/FOMC) is imminent, and `POSITIONAL` only when macro/supply-demand fundamentals align with the multi-day trend without immediate event-trap risk.
  - **Caching & Fail-Safe:** Caches verdicts per symbol for `LLM_CACHE_TTL_SECONDS` (`1800s` default). Any API exception, timeout, or schema error logs a warning and returns `NEUTRAL` (`confidence=0.0`), guaranteeing the bot never trades on an LLM failure.

### 4.4 Strict Consensus Engine (`consensus.py`)
- Evaluates `active_verdicts = [technical_verdict, gemini_verdict]` (plus any enabled 3rd gateway when `ENABLE_KRONOS_GATEWAY=true`).
- **Pass Criteria (all required):**
  1. Every active verdict is unexpired (`now < expires_at`) and not `NEUTRAL`/`NONE`.
  2. All active verdicts share the exact same `direction` (`BULLISH` or `BEARISH`).
  3. All active verdicts share the exact same `horizon` (`INTRADAY` or `POSITIONAL`).
  4. Every active verdict has `confidence >= MIN_GATEWAY_CONFIDENCE` (`0.65`).
- **Rejection Logging:** Returns `(None, reason)` with explicit codes: `STALE_VERDICT`, `NEUTRAL_GATEWAY`, `DIRECTION_MISMATCH`, `HORIZON_MISMATCH`, `LOW_CONFIDENCE`.
- **Kronos Shadow Hook:** If a `KronosGateway` is registered with `shadow_mode=True`, its verdict is recorded in `ConsensusSignal.shadow_verdicts` and logged to CSV/state without affecting trade approval.

### 4.5 Option Selection & Hybrid Execution (`execution.py`)
- **Contract & Liquidity Filter:**
  - Selects `MCX` `OPTFUT` contracts matching the underlying commodity's active option expiry.
  - Requires `DTE >= 2` for `POSITIONAL` trades (auto-rolls to next expiry if `DTE <= 1` to avoid MCX expiry/devolvement risk).
  - Enforces `bid_ask_spread <= MAX_SPREAD_PCT` (`3.0%` of mid-price) and minimum OI/volume thresholds.
- **Strike Selection & Order Construction:**
  - **`INTRADAY` (Naked OTM Sell):**
    - `BULLISH` → Sell OTM `PE` at `~0.25–0.35` delta (fallback: `~0.85 * Daily ATR` OTM).
    - `BEARISH` → Sell OTM `CE` at `~0.25–0.35` delta (fallback: `~0.85 * Daily ATR` OTM).
  - **`POSITIONAL` (Defined-Risk Credit Spread, `NRML`):**
    - `BULLISH` → Bull Put Spread: **Buy** further OTM `PE` hedge (`short_strike - spread_width`) **first**, then **Sell** OTM `PE` short leg (`~0.25–0.30` delta).
    - `BEARISH` → Bear Call Spread: **Buy** further OTM `CE` hedge (`short_strike + spread_width`) **first**, then **Sell** OTM `CE` short leg.
    - **Hedge-First Rollback:** If the hedge leg fills and the short leg fails/rejects, immediately close the hedge leg via `OrderManager` and send a high-priority Telegram alert.

### 4.6 Risk Management & Exit Lifecycle (`risk.py`)
- **Portfolio Guards:**
  - Max `2` concurrent open positions across the desk (`1` max per commodity).
  - Starter sizing: configurable lots per commodity (default `1` lot).
  - Daily realized + unrealized MTM loss cap (`DAILY_MAX_LOSS_INR`, default `₹15,000`); breach halts new entries for the day.
  - Periodic `60s` `LIVE` broker reconciliation against `kite.positions()`.
- **Intraday Exit Rules:**
  - **Stop Loss:** `+50%` on sold option premium.
  - **Cost Trailing:** At `+30%` premium decay, move SL to entry price (breakeven).
  - **Target:** `+75%` premium decay.
  - **Time Guards:** No new `INTRADAY` entries after `22:00 IST`; force-flatten all `INTRADAY` positions at `23:00 IST`.
- **Positional Exit Rules:**
  - **Stop Loss:** Spread loss reaches `1.5x` net credit received (or underlying closes on Daily candle beyond invalidation level).
  - **Target:** `65%` of max net credit captured.
  - **Expiry Guard:** Mandatory closeout at `1 DTE` (`15:00 IST` on the day before expiry) to eliminate physical settlement/devolvement risk.

---

## 5. Configuration & Environment Variables

New `.env` keys (with safe defaults in `strategy/mcx_desk/config.py`):
- `GEMINI_API_KEY` — Google Gemini API key (required for live/paper LLM gateway)
- `GEMINI_MODEL` — default `gemini-2.5-flash`
- `LLM_CACHE_TTL_SECONDS` — default `1800`
- `MCX_WATCHLIST` — default `CRUDEOIL,NATURALGAS,GOLDM,SILVERM`
- `MCX_MAX_CONCURRENT_POSITIONS` — default `2`
- `MCX_DAILY_MAX_LOSS` — default `15000`
- `ENABLE_KRONOS_GATEWAY` — default `false`

---

## 6. State Persistence & Observability

- **Isolated State Files:** `data/mcx_paper_state.json` (`PAPER`) and `data/mcx_live_state.json` (`LIVE`), written atomically via `.tmp` + `os.replace()`.
- **Ledger:** Closed trades appended to `data/trade_ledger.csv` with `desk="mcx_directional"`, `horizon`, `direction`, `technical_rationale`, `llm_rationale`, and `pnl`.
- **Telegram Alerts:** Entry, exit, hedge-rollback, and daily circuit-breaker notifications formatted with both gateway rationales and exact legs.

---

## 7. Testing Strategy

All components will be verified with `pytest` under `tests/mcx_desk/` before live deployment:
1. **Technical Gateway:** Synthetic 5m/15m/1h/1D OHLCV fixtures verifying `INTRADAY`, `POSITIONAL`, and `NEUTRAL` outputs.
2. **LLM Gateway:** Mocked `google-genai` client testing valid JSON parsing, TTL cache hits, timeout/error fail-safe to `NEUTRAL`, and news/calendar formatting.
3. **Consensus Engine:** Matrix tests for all `(direction, horizon)` pairs, confidence thresholds, stale TTL rejection, and Kronos shadow-mode logging.
4. **Execution:** Mocked `OrderManager` & MCX option chain verifying liquidity filtering, hedge-first spread ordering, and automatic hedge rollback on short-leg failure.
5. **Risk:** Simulated price ticks testing intraday 50% SL, 30% cost-trail, 75% decay target, `23:00 IST` EOD flatten, positional `1.5x` credit SL, `1 DTE` exit, and daily max-loss halt.
6. **CLI Smoke Test:** `python scripts/run_mcx_desk.py --paper --once` in off-market and mocked-market modes.
