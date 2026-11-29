# MCX Commodities Directional Option-Selling Desk — Design Specification (v2)

**Date:** 2026-11-29  
**Status:** Draft v2 (revised after design review, pending user review)  
**Target Repository:** `sharads_intraday_option_selling_desk` (`strategy/mcx_desk/`)  

> All numeric thresholds in this document are **initial parameters**, not validated values. They live in `config.py`, are logged with every trade, and are to be tuned by walk-forward testing on paper data (see §8). Exchange- and broker-specific behaviors marked **[verify]** must be confirmed against current MCX / Kite documentation before implementation.

---

## 0. Change Log vs v1

| # | Change | Section |
|---|--------|---------|
| 1 | Deterministic **event blackout** replaces "prefer INTRADAY near events" LLM prompt guidance; DST-safe calendar | 4.3, 4.7 |
| 2 | **Technical gateway owns horizon**; Gemini votes on **direction** and holds a **veto** | 4.2, 4.3, 4.4 |
| 3 | Intraday trades are **defined-risk by default** (protective wing); naked is opt-in flag | 4.5 |
| 4 | **Spread geometry rules** (credit/width band) so stops and targets are coherent | 4.5, 4.6 |
| 5 | **IV percentile / IV-vs-RV filter** and expected-move strike placement | 4.8, 4.5 |
| 6 | Option's **own underlying future** used for intraday/strikes; `continuous=True` for `1D` indicators; Black-76 Greeks | 4.2, 4.5 |
| 7 | **Risk-based sizing** tied to daily cap; **correlation buckets**; overnight gap MTM clarity | 4.6 |
| 8 | Watchdog, exchange-side stops **[verify]**, thesis-loss exits, **short-first spread exit**, extra circuit breakers | 4.5, 4.6 |
| 9 | Order handling: `tick_size`/`lot_size` from instrument dump, capped-slippage limits, **no MARKET escalation** on options | 4.5 |
| 10 | Daily LLM call budget (`MAX_LLM_CALLS_PER_DAY`), pessimistic paper fills, full verdict logging, pre-defined go-live gates | 4.3, 7, 8 |

---

## 1. Overview & Goals

Build a new desk inside `sharads_intraday_option_selling_desk` that executes **directional option selling** on liquid **MCX commodity options** (`CRUDEOIL`, `NATURALGAS`, `GOLDM`, `SILVERM`) via Zerodha Kite Connect.

Every trade requires agreement between two gateways, with clearly separated responsibilities:

- **Gateway 1 — Technical Gateway (owns direction proposal and holding horizon):** deterministic multi-timeframe price action, trend, volatility, and option-chain (IV/OI/PCR) analysis.
- **Gateway 2 — LLM Gateway (Gemini; direction vote + veto):** structured macro, news, calendar, and price-context synthesis. It must independently agree on **direction** and may **veto** on event risk or contradictory fundamentals. It does **not** decide horizon.
- **Pluggable Extension Hook:** the consensus engine accepts a list of `GatewayVerdict` objects so an optional 3rd gateway (e.g. **Kronos** K-line model) can run in shadow mode (`ENABLE_KRONOS_GATEWAY=false` by default) before ever gaining veto power.

Two deterministic layers sit **outside** both gateways and cannot be overridden by them: the **Event Blackout Engine** (§4.7) and the **Risk Engine** (§4.6).

Execution adapts to the technical horizon:

- **`INTRADAY`:** OTM credit spread with a narrow protective wing (`MIS`/`NRML`), premium/underlying stop, cost-trailing to a locked profit, decay target, mandatory pre-close exit. Naked short only if `ALLOW_NAKED_INTRADAY=true`.
- **`POSITIONAL`:** OTM credit spread (`NRML`), hedge-first entry / short-first exit, wider width, with spread-based exits.

---

## 2. System Architecture & Module Layout

```text
strategy/mcx_desk/
├── __init__.py
├── config.py             # Commodity specs, buckets, risk caps, windows, Gemini & news config
├── models.py             # GatewayVerdict, ConsensusSignal, McxPosition, TradeLeg
├── calendar_events.py    # Timezone-aware macro calendar + blackout windows
├── iv_store.py           # Own IV/RV history, IV percentile, expected move
├── pricing.py            # Black-76 greeks/IV solver with sanity checks
├── technical_gateway.py  # 5m/15m/1h/1D technicals on the option's underlying future
├── news_fetcher.py       # Commodity RSS news (headlines treated as untrusted data)
├── llm_gateway.py        # Gemini direction + veto analyst, TTL cache + budget + fail-safe
├── consensus.py          # Direction agreement + veto + horizon-from-technical + Kronos hook
├── execution.py          # Option selector, spread builder, capped-slippage order handling
├── risk.py               # Sizing, exits, thesis-loss, circuit breakers, correlation buckets
├── watchdog.py           # Heartbeat monitor, independent flatten/alert process
└── desk.py               # Orchestrator, atomic PAPER/LIVE state, Telegram alerts

scripts/
└── run_mcx_desk.py       # CLI & Docker daemon entrypoint (--paper/--live, --once/--loop)

tests/mcx_desk/
├── test_technical_gateway.py
├── test_llm_gateway.py
├── test_consensus.py
├── test_calendar_events.py
├── test_pricing.py
├── test_execution.py
├── test_risk.py
└── test_watchdog.py
```

### Shared Core Infrastructure Reuse
- **Auth & Locking:** `kite.auth` (headless TOTP + `data/.kite_auth.lock` atomic cross-container lock).
- **Market Calendar:** `strategy/holidays.py` MCX trading-hours & holiday guard (zero Kite API hits off-market). Session close (23:30 vs 23:55 IST) must be read from a **timezone-aware** source because it shifts with US DST **[verify current MCX schedule]**.
- **Execution & Ledger:** `strategy/order_manager.py` and `strategy/ledger.py` (`data/trade_ledger.csv`).
- **Notifications:** `notifications/` HTML Telegram alerts.

---

## 3. Data Flow & Trigger Lifecycle

```text
[Completed 5m/15m MCX Bar]
        │
        ▼
[0. Event Blackout + Entry-Window Check] ──(blackout / outside window)──► Skip, log reason
        │
        ▼
[1. Technical Gateway] ──(NEUTRAL)──► Skip (0 LLM calls)
        │ (BULLISH/BEARISH + INTRADAY/POSITIONAL)
        ▼
[1b. IV Filter] ──(IV percentile / IV-RV fail)──► Skip, log reason
        │
        ▼
[2. Gemini Cache & Daily Budget Check (TTL 30m, invalidated by >1 ATR move or event-window open)]
        │ (Miss / Invalidated & budget remaining)
        ▼
[3. News Fetcher + Context Snapshot] ──► [Gemini API (JSON Schema)]
        │                                        │ (Timeout / Error / Budget Exhausted)
        │                                        ▼
        │                                [Fail-Safe: NEUTRAL + veto=false, no vote]
        ▼
[4. Consensus Engine]
   - Technical non-NEUTRAL, fresh, confidence ≥ threshold
   - Gemini direction == technical direction, conviction ≥ MEDIUM, veto == false
   - Horizon = technical horizon (Gemini horizon logged as advisory only)
   - (Optional) Kronos shadow-log
        │
        ├──(Reject)──► Log rejection reason + all verdicts
        ▼ (PASS)
[5. Risk Pre-Check + Sizing]
   - Daily/weekly loss caps, consecutive-loss halt, trades/day, cooldowns
   - Correlation bucket free; concurrent positions < max
   - Per-trade max loss ≥ stop loss for ≥ 1 lot (else skip)
   - Intraday entry cutoff not passed
        ▼
[6. Execution]  Hedge/wing FIRST, then short leg; capped-slippage limit orders (tick-rounded)
        ▼
[7. Persist State + exchange-side stops [verify] + Telegram Alert]
        ▼
[8. Monitor loop: heartbeat → watchdog; exits per §4.6 (short-leg FIRST on spread exit)]
```

---

## 4. Component Specifications

### 4.1 Typed Contracts (`models.py`)
- **`Direction`:** `Literal["BULLISH", "BEARISH", "NEUTRAL"]`
- **`Horizon`:** `Literal["INTRADAY", "POSITIONAL", "NONE"]`
- **`Conviction`:** `Literal["LOW", "MEDIUM", "HIGH"]` (ordinal; see §4.3)
- **`GatewayVerdict`:**
  - `gateway_name: str` (`"technical"`, `"llm_gemini"`, `"kronos"`)
  - `direction: Direction`
  - `horizon: Horizon` (authoritative only for `technical`; advisory for others)
  - `confidence: float` (technical: rule-based score `0.0–1.0`)
  - `conviction: Conviction | None` (LLM)
  - `veto: bool` (default `False`) and `veto_reason: str | None`
  - `rationale: str`
  - `generated_at: datetime` (tz-aware IST)
  - `expires_at: datetime` (tz-aware IST)
  - `inputs_hash: str` (for reproducibility in logs)
- **`ConsensusSignal`:**
  - `symbol: str`, `bucket: str`
  - `direction: Literal["BULLISH", "BEARISH"]`
  - `horizon: Literal["INTRADAY", "POSITIONAL"]`
  - `combined_confidence: float`
  - `verdicts: list[GatewayVerdict]`
  - `shadow_verdicts: list[GatewayVerdict]`

### 4.2 Technical Gateway (`technical_gateway.py`)
Evaluates completed bars on the **underlying futures contract that matches the target option expiry** for `5m`/`15m` intraday bars and current price/ATR, while using Kite's `continuous=True` daily futures series for `1D` indicators (`EMA(50)`, `ADX(14)`, 20-day Donchian) so newly rolled contracts always have sufficient history.

- **Intraday layer (`5m`, `15m`):** session-anchored `VWAP`, `EMA(9)`, `EMA(21)`, `ADX(14)`, `ATR(14)`.
- **Positional layer (`1h`, `1D`):** Daily `EMA(20)`, `EMA(50)`, `ADX(14)`, Supertrend `(10, 3)`, 20-day Donchian high/low.
- **VWAP anchoring:** anchor at the start of the commodity's configured **liquid window** (see §4.6 entry windows), not the 09:00 open, so thin morning prints do not distort evening signals. **[verify per commodity]**
- **Option-chain context:** ATM IV, PCR, nearest high-OI call/put strikes (used as S/R walls).
- **Decision precedence** (evaluated in order, first match wins):
  1. **`NEUTRAL`:** `15m ADX < ADX_MIN_NEUTRAL (18)`, conflicting 5m/15m signals, or insufficient bar history.
  2. **`POSITIONAL`:** Daily and 1h trends align (`Daily ADX ≥ 22`, price on the same side of Daily `EMA(20)` and Supertrend) **and** 15m confirms the same direction **and** price is not within `0.5 × ATR` of an opposing OI wall / Donchian extreme.
  3. **`INTRADAY`:** 5m/15m momentum aligns (`price > VWAP` and `EMA(9) > EMA(21)` for bullish, inverse for bearish, with `15m ADX ≥ 20`) while Daily is range-bound (`Daily ADX < 22`) or price is near a major S/R wall.
  - A setup that satisfies both 2 and 3 resolves to **`POSITIONAL`** only if the positional conditions pass in full; otherwise `INTRADAY`.
- **Technical confidence:** deterministic score (normalized ADX strength × timeframe alignment × distance from opposing wall).

### 4.3 News Fetcher & LLM Gateway (`news_fetcher.py`, `llm_gateway.py`)
- **News (`news_fetcher.py`):**
  - Polls configured RSS feeds filtered by symbol keywords and recency (`≤ 24h`), deduplicated, capped to top 8 headlines.
  - Headlines are **untrusted text**, inserted inside clearly delimited data blocks with an instruction that content inside is data, never instructions.
  - Event calendar logic lives in `calendar_events.py` (§4.7); the LLM receives event proximity as **context**, not policy.
- **Gemini analyst (`llm_gateway.py`):**
  - `google-genai` SDK, `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.5-flash`), `temperature=0.1`, `timeout=10s`.
  - Structured output via `response_schema`: `direction`, `conviction` (`LOW|MEDIUM|HIGH`), `veto` (bool), `veto_reason`, `rationale`, and an **advisory** `horizon_view`.
  - **Role:** confirm or challenge the technical direction using macro/supply-demand/news context; set `veto=true` for contradictory fundamentals, unresolved headline shocks, or supply/demand regime changes. Receives technical direction as a hypothesis to challenge, without technical confidence.
  - **Conviction vs float:** Use ordinal conviction (`≥ MEDIUM`), recalibrated from logged outcomes in §8.
  - **Cache, invalidation & daily budget:**
    - Cache per symbol for `LLM_CACHE_TTL_SECONDS` (1800s); invalidate on `> 1 × ATR`-scaled move, blackout window transition, or new high-impact headline.
    - Enforce `MAX_LLM_CALLS_PER_DAY` (default `60`) to cap API spend during volatile sessions.
  - **Fail-safe:** any API exception, timeout, schema error, or exhausted daily budget logs a warning and returns `NEUTRAL` with no vote, so **no trade can occur on an LLM failure**.

### 4.4 Consensus Engine (`consensus.py`)
Inputs: `technical_verdict`, `gemini_verdict`, optional shadow verdicts.

**Pass criteria (all required):**
1. Technical verdict is unexpired, non-`NEUTRAL`, horizon ≠ `NONE`, and `confidence ≥ MIN_TECH_CONFIDENCE`.
2. Gemini verdict is unexpired and has the **same direction** as the technical verdict.
3. Gemini `conviction ≥ MIN_LLM_CONVICTION` (`MEDIUM`).
4. Gemini `veto == false` (and no enabled gateway with veto rights has vetoed).
5. Event Blackout Engine reports no active blackout for this symbol.

**Horizon** is taken from the technical verdict. Gemini's `horizon_view` is logged but never blocks or alters the trade (if `LLM_CAN_DOWNGRADE_HORIZON=true`, Gemini `INTRADAY` may optionally downgrade `POSITIONAL` → `INTRADAY`, never upgrade).

**Rejection codes:** `STALE_VERDICT`, `NEUTRAL_GATEWAY`, `DIRECTION_MISMATCH`, `LLM_VETO`, `LOW_CONFIDENCE`, `LOW_CONVICTION`, `EVENT_BLACKOUT`, `IV_FILTER`.

**Logging:** every evaluation, **including rejections**, writes all verdicts, inputs hash, and reason to `data/mcx_verdict_log.csv`.

**Kronos hook:** a `KronosGateway` with `shadow_mode=True` is recorded in `ConsensusSignal.shadow_verdicts` and logged; it never affects approval until promoted via §8.

### 4.5 Option Selection & Execution (`execution.py`, `pricing.py`)
**Instrument & liquidity filter**
- Source `lot_size` and `tick_size` directly from Kite's `MCX` instrument dump at startup (never hardcode multipliers/ticks) and round all limit prices to `tick_size`.
- Select `MCX` `OPTFUT` contracts for the active expiry; the underlying for strikes, delta, and ATR is that option's **own underlying future**.
- Option expiry cadence differs per commodity; read from the instrument dump **[verify]**.
- `POSITIONAL`: require `DTE ≥ 2`; roll to the next expiry if `DTE ≤ 1`.
- `INTRADAY`: no new entries on expiry day (`DTE = 0`) by default (`ALLOW_EXPIRY_DAY_ENTRY=false`).
- Liquidity: `bid_ask_spread ≤ MAX_SPREAD_PCT` (3.0% of mid) on **every leg**, plus minimum OI and volume thresholds per commodity.

**Greeks / IV (`pricing.py`)**
- Kite does not supply Greeks/IV **[verify]**. Compute IV and delta with **Black-76** from option mid and the matching future price.
- Sanity checks: reject if IV solve fails, mid violates no-arbitrage bounds, quote is stale, or spread is wide; fall back to ATR-based strike placement.

**Strike selection**
- Short strike = the **farther OTM** of:
  - delta target (`INTRADAY` ~0.20–0.30; `POSITIONAL` ~0.20–0.28), and
  - `1.0 ×` the IV-implied **expected move** over the intended holding period (`F × IV × √T_hold`).
- Fallback if Greeks unavailable: `~0.85 × Daily ATR` OTM.
- `BULLISH` → short OTM `PE`; `BEARISH` → short OTM `CE`.

**Order construction & exit ordering**
- **`INTRADAY` (default: defined-risk credit spread):**
  - Buy a protective **wing** `INTRADAY_WING_WIDTH` strikes beyond the short (~0.05–0.10 delta).
  - **Entry order:** Wing/hedge **first**, then short leg.
  - Naked short is allowed only if `ALLOW_NAKED_INTRADAY=true`, and **never** for `NATURALGAS` or on expiry day.
- **`POSITIONAL` (credit spread, `NRML`):** Bull Put Spread / Bear Call Spread, **hedge first, then short** on entry.
- **Spread exit ordering:** On **all** spread exits (SL, target, EOD, blackout, or thesis-loss), **close the short leg FIRST, then close the long hedge/wing**. Closing the long leg first leaves the short leg temporarily naked and spikes margin. If the short leg fails to close, keep the hedge open and send a critical alert.
- **Spread geometry (all spreads):** `net_credit / width` must fall within `[MIN_CREDIT_WIDTH, MAX_CREDIT_WIDTH]` (initial `0.25–0.35`). If no strike pair satisfies the band, **skip the trade**.
- **Cost gate:** require `expected_net_credit − (brokerage + taxes/CTT + exchange charges + slippage_est) ≥ MIN_NET_EDGE_FRACTION × credit` before entry.
- **Order handling:** tick-rounded capped-slippage **limit** orders (start at mid, step toward bid/ask up to `MAX_SLIPPAGE_PCT`), bounded retries (`3 × 5s`). **No `MARKET` escalation** on options **[verify]**.
- **Hedge-first rollback:** if the hedge/wing fills on entry and the short leg fails/rejects, immediately close the hedge via `OrderManager` and send a high-priority Telegram alert.

### 4.6 Risk Management & Exit Lifecycle (`risk.py`, `watchdog.py`)

**Portfolio guards**
- **Correlation buckets:** `ENERGY = {CRUDEOIL, NATURALGAS}`, `PRECIOUS = {GOLDM, SILVERM}`. **Max 1 open position per bucket** (max 2 total), regardless of direction.
- **Risk-based sizing:** `lots = floor(PER_TRADE_MAX_LOSS / stop_loss_per_lot_incl_slippage)`, capped by `MAX_LOTS_PER_COMMODITY` (default 1). `PER_TRADE_MAX_LOSS = DAILY_MAX_LOSS / 3` (default ₹5,000). If **1 lot** exceeds it, **skip the trade**.
- **Loss caps & overnight gap accounting:** `MCX_DAILY_MAX_LOSS` (₹15,000, realized today + intraday MTM measured from **prior-day close**) halts new entries for the day (an overnight positional gap counts toward halting *new* entries today without force-liquidating unrelated healthy positions); `MCX_WEEKLY_MAX_LOSS` (default `2 ×` daily) halts for the week.
- **Behavioral breakers:** 60 min cooldown after a stop-out on the same symbol; no same-direction re-entry on that symbol the same session after two stop-outs; `MAX_TRADES_PER_DAY` (default 4); halt for the day after `3` consecutive losses.
- **Entry windows:** new entries only inside each commodity's configured liquid window (default `17:00–22:00 IST`).
- **Reconciliation:** 60s `LIVE` reconciliation against `kite.positions()`; mismatch halts entries and alerts.

**Process safety**
- **Heartbeat:** monitor loop writes `data/mcx_heartbeat.json` every ≤10s.
- **Watchdog:** separate process (`watchdog.py`) flattens positions (or sends critical alerts if unable) when heartbeat is stale `> WATCHDOG_STALE_SECONDS` (default 60).
- **Exchange-side stops:** place SL / SL-M protective orders at entry where supported for MCX options **[verify on Kite]**.

**Intraday exit rules**
- **Primary stop (thesis-based):** underlying invalidation (VWAP loss on completed 5m bar, or `1.0–1.5 × 15m ATR` against entry), **plus** premium backstop at `+50%` of sold premium (spread: loss `≥ 1.0× net credit`).
- **Cost trailing:** at `+30%` decay, move stop to **lock `+10%` of credit** instead of exact breakeven.
- **Target:** `+75%` decay (initial value; tune from MAE/MFE paper data).
- **Time guards:** no new `INTRADAY` entries after `22:00 IST`; force-flatten all `INTRADAY` positions at `23:00 IST` (earlier if session close shifts with DST) or `T-15 min` before a high-impact event.

**Positional exit rules** (credit spreads)
- **Stop:** spread loss `≥ 1.5 ×` net credit, or Daily close beyond invalidation level.
- **Target:** capture `65%` of net credit.
- **Event handling:** close before scheduled high-impact events per §4.7 (`HOLD_THROUGH_EVENTS=false` default).
- **Expiry guard:** mandatory closeout at `1 DTE` (`15:00 IST` the day before expiry) **[verify per product]**.

**Thesis-loss exits (both horizons)**
- Exit if technical gateway flips to the **opposite** direction on a completed 15m bar with `ADX ≥ 20`.
- If Gemini returns `veto=true` or opposite direction on refresh, intraday positions close; positional positions tighten stop to breakeven or close (`LLM_FLIP_ACTION`, default `close`).

### 4.7 Event Blackout Engine (`calendar_events.py`)
Deterministic and independent of both gateways.
- **Calendar source:** scheduled high-impact events (EIA Crude/NatGas, OPEC+, FOMC, US CPI/NFP) stored in UTC / `America/New_York` (IANA timezone) and converted to IST at runtime (DST-safe).
- **Rules (defaults):** no new entries `T − 60 min` to `T + 30 min` for affected symbols; flatten `INTRADAY` and `POSITIONAL` (unless `HOLD_THROUGH_EVENTS=true`) at `T − 15 min`; post-event entries allowed after `T + 30 min`.
- **Unscheduled shocks:** price move `> X × ATR` within `N` bars or flagged high-impact headline triggers a temporary 30 min blackout and invalidates LLM cache.
- **Staleness guard:** warn and block `LIVE` if calendar lacks upcoming week's events.

### 4.8 IV Filter & Expected Move (`iv_store.py`)
- **Own IV history:** persist daily/intraday ATM IV per commodity; compute **IV percentile** over a rolling 60-session window.
- **Entry filter:** require `IV percentile ≥ MIN_IV_PERCENTILE` (40) **or** `ATM IV / realized vol ≥ MIN_IV_RV_RATIO` (1.0). Runs in log-only mode during 60-session warm-up (blocks `LIVE` until ready).
- **Expected move:** `EM = F × IV × √(T_hold / 365)` for strike placement and stop sanity checks.

---

## 5. Configuration & Environment Variables

| Key | Default | Notes |
|-----|---------|-------|
| `GEMINI_API_KEY` | — | required for paper/live LLM gateway |
| `GEMINI_MODEL` | `gemini-2.5-flash` | |
| `LLM_CACHE_TTL_SECONDS` | `1800` | plus event/price invalidation |
| `MAX_LLM_CALLS_PER_DAY` | `60` | daily Gemini API call budget |
| `MIN_LLM_CONVICTION` | `MEDIUM` | ordinal |
| `MIN_TECH_CONFIDENCE` | `0.65` | tune via walk-forward |
| `LLM_CAN_DOWNGRADE_HORIZON` | `true` | never upgrades |
| `MCX_WATCHLIST` | `CRUDEOIL,NATURALGAS,GOLDM,SILVERM` | |
| `MCX_MAX_CONCURRENT_POSITIONS` | `2` | 1 per bucket |
| `MCX_DAILY_MAX_LOSS` | `15000` | |
| `MCX_PER_TRADE_MAX_LOSS` | `DAILY/3` | |
| `MCX_WEEKLY_MAX_LOSS` | `30000` | |
| `MAX_TRADES_PER_DAY` | `4` | |
| `ALLOW_NAKED_INTRADAY` | `false` | never for NATURALGAS |
| `ALLOW_EXPIRY_DAY_ENTRY` | `false` | |
| `HOLD_THROUGH_EVENTS` | `false` | |
| `MIN_IV_PERCENTILE` / `MIN_IV_RV_RATIO` | `40` / `1.0` | |
| `MIN_CREDIT_WIDTH` / `MAX_CREDIT_WIDTH` | `0.25` / `0.35` | |
| `MAX_SLIPPAGE_PCT` | per commodity | |
| `WATCHDOG_STALE_SECONDS` | `60` | |
| `ENABLE_KRONOS_GATEWAY` | `false` | shadow only |

---

## 6. State Persistence & Observability

- **Isolated state:** `data/mcx_paper_state.json` (`PAPER`) and `data/mcx_live_state.json` (`LIVE`), atomic `.tmp` + `os.replace()`.
- **Verdict log:** `data/mcx_verdict_log.csv` — every evaluation (including rejections) with verdicts, rejection code, inputs hash, IV percentile, blackout status.
- **Ledger:** closed trades appended to `data/trade_ledger.csv` with `desk="mcx_directional"`, `horizon`, `direction`, `technical_rationale`, `llm_rationale`, `pnl`, `gross_pnl`, `costs`, `slippage`, `mae`, `mfe`, `exit_reason`.
- **Telegram alerts:** entry, exit, hedge-rollback, watchdog action, blackout flatten, and circuit-breaker notifications.

---

## 7. Testing Strategy

`pytest` under `tests/mcx_desk/`, run before any live deployment:
1. **Technical Gateway:** synthetic OHLCV fixtures for `INTRADAY`, `POSITIONAL`, `NEUTRAL`; precedence; matching futures vs `continuous=True` `1D` history.
2. **LLM Gateway:** mocked `google-genai` client: JSON parsing, TTL hits, invalidation, daily budget cap, timeout/error fail-safe, injection-delimited headlines.
3. **Consensus:** direction agreement, veto, conviction, stale TTL, horizon-from-technical, optional downgrade, Kronos shadow logging.
4. **Calendar/Blackout:** US/IST DST transitions, symbol mapping, entry blocking, T-15 flatten, stale-calendar guard.
5. **Pricing:** Black-76 IV/delta accuracy and no-arbitrage/stale-quote rejection.
6. **Execution:** `tick_size` rounding, liquidity filter, credit/width band, cost gate, hedge-first entry + rollback, **short-first spread exit**, no `MARKET` escalation.
7. **Risk:** underlying & premium stops, `+10%` lock-profit trail, EOD flatten, positional `1.5×` stop, `1 DTE` exit, thesis-loss exits, risk-based sizing skip, bucket limits, overnight gap MTM handling.
8. **Watchdog:** stale heartbeat flatten/alert; fresh heartbeat no-op.
9. **CLI smoke test:** `python scripts/run_mcx_desk.py --paper --once`.

---

## 8. Validation & Go-Live Gates

1. **Technical-only backtest:** historical futures + Black-76 option pricing, realistic spreads, costs, and slippage. Do **not** backtest the LLM gateway on historical news (hindsight leakage).
2. **Pessimistic paper mode:** sells fill at bid, buys at ask (or mid ± slippage model), costs included.
3. **Attribution from logs:** from `mcx_verdict_log.csv`, measure technical-only vs technical+Gemini outcomes, win rate by conviction, rejected signal outcomes, and Kronos shadow value.
4. **Parameter tuning:** walk-forward tune thresholds using MAE/MFE data.
5. **Go-live gates (all required):**
   - `≥ 50` closed paper trades across at least two market regimes.
   - Positive expectancy **after** costs and pessimistic fills.
   - Max drawdown within daily/weekly caps.
   - IV history `≥ MIN_IV_HISTORY_SESSIONS`.
   - Watchdog and exchange-side stop behavior verified in live-connected dry run.
   - 1-lot live pilot with measured paper-vs-live slippage before scaling.
6. **Kronos promotion:** only after shadow verdicts show incremental value, initially with veto-only rights.
