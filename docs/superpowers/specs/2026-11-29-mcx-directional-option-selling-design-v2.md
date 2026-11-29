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
| 6 | Option's **own underlying future** used for technicals/strikes; Greeks computed (Black-76) with sanity checks | 4.2, 4.5 |
| 7 | **Risk-based sizing** tied to daily cap; **correlation buckets** | 4.6 |
| 8 | Watchdog, exchange-side stops **[verify]**, thesis-loss exits, extra circuit breakers | 4.6 |
| 9 | Order handling: capped-slippage limits, **no MARKET escalation** on options | 4.5 |
| 10 | Validation: pessimistic paper fills, full verdict logging, pre-defined go-live gates | 7, 8 |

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
- **`POSITIONAL`:** OTM credit spread (`NRML`), hedge-first execution, wider width, with spread-based exits.

---

## 2. System Architecture & Module Layout

```text
strategy/mcx_desk/
├── __init__.py
├── config.py             # Commodity specs, lot sizes, buckets, risk caps, windows, Gemini & news config
├── models.py             # GatewayVerdict, ConsensusSignal, McxPosition, TradeLeg
├── calendar_events.py    # Timezone-aware macro calendar + blackout windows (NEW)
├── iv_store.py           # Own IV/RV history, IV percentile, expected move (NEW)
├── pricing.py            # Black-76 greeks/IV solver with sanity checks (NEW)
├── technical_gateway.py  # 5m/15m/1h/1D technicals on the option's underlying future
├── news_fetcher.py       # Commodity RSS news (headlines treated as untrusted data)
├── llm_gateway.py        # Gemini direction + veto analyst, TTL cache + invalidation, fail-safe
├── consensus.py          # Direction agreement + veto + horizon-from-technical + Kronos hook
├── execution.py          # Option selector, spread builder, capped-slippage order handling
├── risk.py               # Sizing, exits, thesis-loss, circuit breakers, correlation buckets
├── watchdog.py           # Heartbeat monitor, independent flatten/alert process (NEW)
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
[2. Gemini Cache check (TTL 30m, invalidated by >1 ATR move or event-window open)]
        │ (Miss / Invalidated)
        ▼
[3. News Fetcher + Context Snapshot] ──► [Gemini API (JSON Schema)]
        │                                        │ (Timeout / Error)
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
[6. Execution]  Hedge/wing FIRST, then short leg; capped-slippage limit orders
        ▼
[7. Persist State + exchange-side stops [verify] + Telegram Alert]
        ▼
[8. Monitor loop: heartbeat → watchdog; exits per §4.6]
```

---

## 4. Component Specifications

### 4.1 Typed Contracts (`models.py`)
- **`Direction`:** `Literal["BULLISH", "BEARISH", "NEUTRAL"]`
- **`Horizon`:** `Literal["INTRADAY", "POSITIONAL", "NONE"]`
- **`Conviction`:** `Literal["LOW", "MEDIUM", "HIGH"]` (used for the LLM instead of a float; see §4.3)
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
Evaluates completed bars on the **underlying futures contract that matches the target option expiry** (not blindly the "front month"), since MCX options are written on a specific futures month and prices diverge near rolls.

- **Intraday layer (`5m`, `15m`):** session-anchored `VWAP`, `EMA(9)`, `EMA(21)`, `ADX(14)`, `ATR(14)`.
- **Positional layer (`1h`, `1D`):** Daily `EMA(20)`, `EMA(50)`, `ADX(14)`, Supertrend `(10, 3)`, 20-day Donchian high/low.
- **VWAP anchoring:** anchor at the start of the commodity's configured **liquid window** (see §4.6 entry windows), not the 09:00 open, so thin morning prints do not distort evening signals. **[verify per commodity]**
- **Option-chain context:** ATM IV, PCR, nearest high-OI call/put strikes (used as S/R walls).
- **Decision precedence** (evaluated in order, first match wins):
  1. **`NEUTRAL`:** `15m ADX < ADX_MIN_NEUTRAL (18)`, conflicting 5m/15m signals, or insufficient bar history.
  2. **`POSITIONAL`:** Daily and 1h trends align (`Daily ADX ≥ 22`, price on the same side of Daily `EMA(20)` and Supertrend) **and** 15m confirms the same direction **and** price is not within `0.5 × ATR` of an opposing OI wall / Donchian extreme.
  3. **`INTRADAY`:** 5m/15m momentum aligns (`price > VWAP` and `EMA(9) > EMA(21)` for bullish, inverse for bearish, with `15m ADX ≥ 20`) while Daily is range-bound (`Daily ADX < 22`) or price is near a major S/R wall.
  - A setup that satisfies both 2 and 3 resolves to **`POSITIONAL`** only if the positional conditions pass in full; otherwise `INTRADAY`.
- **Technical confidence:** a deterministic score (e.g., normalized ADX strength × timeframe alignment × distance from opposing wall), not an LLM-style self-report.
- All thresholds above are parameters for walk-forward testing; none are considered validated.

### 4.3 News Fetcher & LLM Gateway (`news_fetcher.py`, `llm_gateway.py`)
- **News (`news_fetcher.py`):**
  - Polls configured RSS feeds filtered by symbol keywords and recency (`≤ 24h`), deduplicated, capped to top 8 headlines.
  - Headlines are **untrusted text**. They are inserted into the prompt inside clearly delimited data blocks, with an instruction that content inside is data, never instructions.
  - Event calendar logic has moved to `calendar_events.py` (§4.7); the LLM receives event proximity as **context**, but event policy is no longer delegated to it.
- **Gemini analyst (`llm_gateway.py`):**
  - `google-genai` SDK, `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.5-flash`), `temperature=0.1`, `timeout=10s`.
  - Structured output via `response_schema`: `direction`, `conviction` (`LOW|MEDIUM|HIGH`), `veto` (bool), `veto_reason`, `rationale`, and an **advisory** `horizon_view`.
  - **Role:** confirm or contradict the technical direction using macro/supply-demand/news context; set `veto=true` for contradictory fundamentals, unresolved headline shocks, or supply/demand regime changes. The prompt receives the technical direction **as a hypothesis to challenge**, but not the technical confidence, to limit anchoring.
  - **Independence caveat:** Gemini sees the same price context as the technical gateway, so agreement is **not** independent confirmation. Its value is the information the technicals cannot see (news, macro). §8 requires measuring whether it adds value.
  - **Conviction vs float:** LLM self-reported probabilities are uncalibrated. Use ordinal conviction, require `≥ MEDIUM`, and recalibrate from logged outcomes (bucket by conviction → realized win rate).
  - **Cache & invalidation:** cache per symbol for `LLM_CACHE_TTL_SECONDS` (1800s) but **invalidate** when price moves `> 1 × 15m-ATR(14)×k` from the cached snapshot price (`k` configurable, default equivalent to ~1 daily-ATR-fraction), when a blackout window opens/closes, or when a new high-impact headline appears.
  - **Fail-safe:** any API exception, timeout, or schema error logs a warning and returns `NEUTRAL` with no vote, so **no trade can occur on an LLM failure**.

### 4.4 Consensus Engine (`consensus.py`)
Inputs: `technical_verdict`, `gemini_verdict`, optional shadow verdicts.

**Pass criteria (all required):**
1. Technical verdict is unexpired, non-`NEUTRAL`, horizon ≠ `NONE`, and `confidence ≥ MIN_TECH_CONFIDENCE`.
2. Gemini verdict is unexpired and has the **same direction** as the technical verdict.
3. Gemini `conviction ≥ MIN_LLM_CONVICTION` (`MEDIUM`).
4. Gemini `veto == false` (and no enabled gateway with veto rights has vetoed).
5. Event Blackout Engine reports no active blackout for this symbol.

**Horizon** is taken from the technical verdict. Gemini's `horizon_view` is logged but never blocks or alters the trade. (If Gemini's `horizon_view` is `INTRADAY` while technical says `POSITIONAL`, the desk may optionally downgrade to `INTRADAY`; this is controlled by `LLM_CAN_DOWNGRADE_HORIZON`, default `true`, and can never upgrade.)

**Rejection codes:** `STALE_VERDICT`, `NEUTRAL_GATEWAY`, `DIRECTION_MISMATCH`, `LLM_VETO`, `LOW_CONFIDENCE`, `LOW_CONVICTION`, `EVENT_BLACKOUT`, `IV_FILTER`.

**Logging:** every evaluation, **including rejections**, writes all verdicts, inputs hash, and reason to `data/mcx_verdict_log.csv`. This is the dataset used to measure each gateway's marginal value (§8).

**Kronos hook:** a `KronosGateway` with `shadow_mode=True` is recorded in `ConsensusSignal.shadow_verdicts` and logged; it never affects approval until promoted via the go-live process in §8.

### 4.5 Option Selection & Execution (`execution.py`, `pricing.py`)
**Contract & liquidity filter**
- Select `MCX` `OPTFUT` contracts for the active expiry; the underlying for strikes, delta, and ATR is that option's **own underlying future**.
- Option expiry cadence differs per commodity; read it from the instrument dump rather than assuming **[verify]**.
- `POSITIONAL`: require `DTE ≥ 2`; roll to the next expiry if `DTE ≤ 1`.
- `INTRADAY`: no new entries on expiry day (`DTE = 0`) by default (`ALLOW_EXPIRY_DAY_ENTRY=false`), because of gamma.
- Liquidity: `bid_ask_spread ≤ MAX_SPREAD_PCT` (3.0% of mid) on **every leg**, plus minimum OI and volume thresholds per commodity.

**Greeks / IV (`pricing.py`)**
- Kite does not supply Greeks/IV as far as I know **[verify]**. Compute IV and delta with **Black-76** from option mid and the matching future price.
- Sanity checks: reject if the IV solve fails, mid is outside no-arbitrage bounds, quote is stale (`> N seconds`), or spread is wide. On rejection, fall back to the ATR-based strike rule below.

**Strike selection**
- Short strike = the **farther OTM** of:
  - delta target (`INTRADAY` ~0.20–0.30; `POSITIONAL` ~0.20–0.28), and
  - `1.0 ×` the IV-implied **expected move** over the intended holding period (`F × IV × √T_hold`).
- Fallback if Greeks unavailable: `~0.85 × Daily ATR` OTM.
- `BULLISH` → short OTM `PE`; `BEARISH` → short OTM `CE`.

**Order construction**
- **`INTRADAY` (default: defined-risk credit spread):**
  - Buy a protective **wing** `INTRADAY_WING_WIDTH` strikes beyond the short (target ~0.05–0.10 delta; costs a small share of credit, caps the tail, and reduces SPAN margin).
  - **Wing first, then short leg.**
  - Naked short is allowed only if `ALLOW_NAKED_INTRADAY=true`, and **never** for `NATURALGAS` (spreads-only, configurable per commodity) or on expiry day.
- **`POSITIONAL` (credit spread, `NRML`):** Bull Put Spread (bullish) / Bear Call Spread (bearish), **hedge first, then short**.
- **Spread geometry (applies to all spreads):**
  - `spread_width` is configured per commodity (in strikes and in price), and must be set so that `net_credit / width` falls within `[MIN_CREDIT_WIDTH, MAX_CREDIT_WIDTH]` (initial `0.25–0.35`).
  - Why: max loss = `width − credit`. With a stop at 1.5× credit, the stop is only reachable if `width − credit > 1.5 × credit`, i.e. `credit/width < 0.40`. Below ~0.25 the credit is too thin to cover costs and slippage.
  - If no strike pair satisfies the band, **skip the trade**.
- **Cost gate:** require `expected_net_credit − (brokerage + taxes/CTT + exchange charges + slippage_est) ≥ MIN_NET_EDGE_FRACTION × credit` before entry. Multi-leg costs are material.
- **Order handling:** capped-slippage **limit** orders (start at mid, step toward the bid for sells / ask for buys up to `MAX_SLIPPAGE_PCT`), bounded retries (`3 × 5s`). **No `MARKET` escalation** on options. Wide-spread options are the main slippage risk, and market orders on options may be restricted **[verify]**. If the hedge/wing is unfilled, abort the trade.
- **Hedge-first rollback:** if the hedge/wing fills and the short leg fails or rejects, immediately close the hedge via `OrderManager` (limit with the same bounded logic, then escalate alert priority) and send a high-priority Telegram alert.

### 4.6 Risk Management & Exit Lifecycle (`risk.py`, `watchdog.py`)

**Portfolio guards**
- **Correlation buckets:** `ENERGY = {CRUDEOIL, NATURALGAS}`, `PRECIOUS = {GOLDM, SILVERM}`. **Max 1 open position per bucket** (so max 2 total), regardless of direction.
- **Risk-based sizing:** `lots = floor(PER_TRADE_MAX_LOSS / stop_loss_per_lot_incl_slippage)`, capped by `MAX_LOTS_PER_COMMODITY` (default 1). `PER_TRADE_MAX_LOSS = DAILY_MAX_LOSS / 3` (default ₹5,000). If **1 lot** already exceeds it, **skip the trade**; do not trade oversized.
- **Loss caps:** `MCX_DAILY_MAX_LOSS` (₹15,000, realized + unrealized MTM) halts new entries for the day; `MCX_WEEKLY_MAX_LOSS` (default `2 ×` daily) halts for the week.
- **Behavioral breakers:** cooldown (default 60 min) after a stop-out on the same symbol; no same-direction re-entry on that symbol the same session after two stop-outs; `MAX_TRADES_PER_DAY` (default 4); halt for the day after `3` consecutive losses.
- **Entry windows:** new entries only inside each commodity's configured liquid window (default `17:00–22:00 IST` for the US-overlap session; per-commodity override **[verify liquidity by commodity]**).
- **Reconciliation:** 60s `LIVE` reconciliation against `kite.positions()`; any mismatch halts entries and alerts.

**Process safety (new)**
- **Heartbeat:** the monitor loop writes `data/mcx_heartbeat.json` every ≤10s.
- **Watchdog:** a separate process (`watchdog.py`) flattens positions (or, if it cannot, sends critical alerts) if the heartbeat is stale `> WATCHDOG_STALE_SECONDS` (default 60). It uses its own session/auth path via the shared lock.
- **Exchange-side stops:** place SL / SL-M-equivalent protective orders at entry where the product supports them for MCX options **[verify on Kite]**. Spread positions already cap tail risk through the long leg.

**Intraday exit rules** (spread or naked)
- **Primary stop (thesis-based):** underlying invalidation (VWAP loss on a completed 5m bar, or `1.0–1.5 × 15m ATR` against entry), **plus** premium backstop at `+50%` of sold premium (spread: loss `≥ 1.0× net credit`).
- **Cost trailing:** at `+30%` decay, move the stop to **lock a small profit** (default `+10%` of credit) instead of exact breakeven, to avoid noise stop-outs at entry price.
- **Target:** `+75%` decay is **a starting value only**. Because intraday theta is small, most winners may exit via EOD flatten; tune the target from MAE/MFE paper data (§8).
- **Time guards:** no new `INTRADAY` entries after `22:00 IST`; force-flatten all `INTRADAY` positions at `23:00 IST` (earlier if session close is earlier after DST shift) or at **T-15 min before a high-impact event**, whichever comes first.

**Positional exit rules** (credit spreads)
- **Stop:** spread loss `≥ 1.5 ×` net credit (reachable by construction thanks to the credit/width band), or a Daily close beyond the invalidation level.
- **Target:** capture `65%` of net credit. Break-even win rate at 1.5× stop vs 0.65× target is ~70% before costs (`1.5 / (1.5 + 0.65)`), so the signal must justify it; confirm with paper data and adjust (§8).
- **Event handling:** close or reduce before scheduled high-impact events per §4.7 (`HOLD_THROUGH_EVENTS=false` default).
- **Expiry guard:** mandatory closeout at `1 DTE` (`15:00 IST` the day before expiry) to avoid settlement/devolvement risk **[verify per product]**.

**Thesis-loss exits (new, both horizons)**
- Exit if the technical gateway flips to the **opposite** direction on a completed 15m bar with `ADX ≥ 20`.
- If Gemini returns `veto=true` or opposite direction on a refresh, intraday positions are closed; positional positions tighten the stop to breakeven or close (`LLM_FLIP_ACTION`, default `close`).

### 4.7 Event Blackout Engine (`calendar_events.py`) — NEW
Deterministic and independent of both gateways.

- **Calendar source:** maintained list of scheduled high-impact events (EIA Crude / NatGas inventory, OPEC+ meetings, FOMC, US CPI/NFP, others as configured), stored in **UTC or US/Eastern with an IANA timezone** and converted to IST at runtime. Never hard-code IST times, because US DST shifts them by an hour twice a year.
- **Affected symbols:** each event maps to symbols (e.g. EIA crude → `CRUDEOIL`; EIA gas storage → `NATURALGAS`; FOMC/CPI/NFP → all, with emphasis on `GOLDM`/`SILVERM`).
- **Rules (defaults, configurable):**
  - **No new entries** from `T − 60 min` to `T + 30 min` for affected symbols.
  - **Intraday positions:** flatten at `T − 15 min`.
  - **Positional spreads:** close at `T − 15 min` unless `HOLD_THROUGH_EVENTS=true`.
  - **Post-event entries** are allowed after `T + 30 min`, once IV has repriced and the technical gateway re-confirms on completed bars.
- **Unscheduled shocks:** if price moves `> X × ATR` within `N` bars or a flagged high-impact headline appears, apply a temporary blackout (default 30 min) and invalidate the LLM cache.
- **Calendar staleness guard:** if the calendar file has not been refreshed or lacks events for the upcoming week, log a warning and require manual acknowledgement for `LIVE` mode.

### 4.8 IV Filter & Expected Move (`iv_store.py`) — NEW
- **Own IV history:** persist daily/intraday ATM IV per commodity (no vendor series assumed). Compute **IV percentile** over a rolling window (default 60 sessions).
- **Entry filter:** require `IV percentile ≥ MIN_IV_PERCENTILE` (initial 40) **or** `ATM IV / realized vol (10–20d) ≥ MIN_IV_RV_RATIO` (initial 1.0). Selling premium that is cheap relative to realized movement is the failure mode being avoided.
- **Warm-up:** until `MIN_IV_HISTORY_SESSIONS` (default 60) are collected, the filter runs in **log-only mode**, and `LIVE` mode is not permitted (go-live gate, §8).
- **Expected move:** `EM = F × IV × √(T_hold / 365)`, used for strike placement (§4.5) and for sanity checking stops.

---

## 5. Configuration & Environment Variables

New `.env` keys (safe defaults in `strategy/mcx_desk/config.py`):

| Key | Default | Notes |
|-----|---------|-------|
| `GEMINI_API_KEY` | — | required for paper/live LLM gateway |
| `GEMINI_MODEL` | `gemini-2.5-flash` | |
| `LLM_CACHE_TTL_SECONDS` | `1800` | plus event/price invalidation |
| `MIN_LLM_CONVICTION` | `MEDIUM` | ordinal |
| `MIN_TECH_CONFIDENCE` | `0.65` | tune |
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

- **Isolated state:** `data/mcx_paper_state.json` (`PAPER`) and `data/mcx_live_state.json` (`LIVE`), written atomically via `.tmp` + `os.replace()`.
- **Verdict log:** `data/mcx_verdict_log.csv` — every evaluation (including rejections): timestamp, symbol, all verdicts, rejection code, inputs hash, IV percentile, blackout status.
- **Ledger:** closed trades appended to `data/trade_ledger.csv` with `desk="mcx_directional"`, `horizon`, `direction`, `technical_rationale`, `llm_rationale`, `pnl`, plus `gross_pnl`, `costs`, `slippage`, `mae`, `mfe`, `exit_reason`.
- **Telegram alerts:** entry, exit, hedge-rollback, watchdog action, blackout flatten, and circuit-breaker notifications, each including both gateway rationales and exact legs.

---

## 7. Testing Strategy

`pytest` under `tests/mcx_desk/`, run before any live deployment:

1. **Technical Gateway:** synthetic OHLCV fixtures for `INTRADAY`, `POSITIONAL`, `NEUTRAL`; precedence when both conditions hold; option-underlying future selection near rolls.
2. **LLM Gateway:** mocked `google-genai` client: valid JSON, TTL hits, cache invalidation on price move/event, timeout/error fail-safe, delimited headline handling, injection-style headlines do not alter parsing.
3. **Consensus:** matrix of direction agreement, veto, conviction, stale TTL, horizon-from-technical, optional downgrade, Kronos shadow logging; every rejection code covered.
4. **Calendar/Blackout:** DST transition fixtures (US vs IST), symbol mapping, entry blocking, T-15 flatten, post-event re-entry, stale-calendar guard.
5. **Pricing:** Black-76 IV/delta against known values; failure on stale/wide/arbitrage-violating quotes.
6. **Execution:** mocked `OrderManager` and chain: liquidity filtering on every leg, credit/width band enforcement, cost gate, wing/hedge-first ordering, rollback on short-leg failure, capped-slippage retry, no `MARKET` escalation.
7. **Risk:** simulated ticks for underlying-based and premium stops, lock-profit trail, target, EOD flatten, positional 1.5× stop, 1 DTE exit, thesis-loss exits, risk-based sizing skip, bucket limits, cooldown, consecutive-loss and weekly halts.
8. **Watchdog:** stale heartbeat triggers flatten/alert; fresh heartbeat does not; behavior when auth fails.
9. **CLI smoke test:** `python scripts/run_mcx_desk.py --paper --once` in off-market and mocked-market modes.

---

## 8. Validation & Go-Live Gates (NEW)

Correctness tests do not demonstrate an edge. Before `LIVE`:

1. **Technical-only backtest:** run the technical gateway on historical futures data with Black-76 option pricing, realistic spreads, brokerage/taxes, and slippage. The LLM gateway **cannot be meaningfully backtested** on historical news (hindsight leakage); do not report backtests that include it.
2. **Pessimistic paper mode:** sells fill at bid, buys at ask (or mid ± slippage model), costs included. Mid/LTP fills overstate P&L.
3. **Attribution from logs:** from `mcx_verdict_log.csv`, measure (a) technical-only vs technical+Gemini outcomes, (b) win rate by LLM conviction level, (c) what rejected signals would have done, (d) Kronos shadow value. Gemini keeps its veto only if it demonstrably improves risk-adjusted results.
4. **Parameter tuning:** walk-forward tune ADX thresholds, stop/target/trail, credit/width band, IV filter, using MAE/MFE data. Avoid in-sample optimization on a small sample.
5. **Go-live gates (defined in advance, all required):**
   - ≥ `N` closed paper trades (suggest ≥ 50 across at least two market regimes; minimum judged by variance, not a fixed number).
   - Positive expectancy **after** costs and pessimistic fills.
   - Max drawdown within the daily/weekly caps.
   - IV history ≥ `MIN_IV_HISTORY_SESSIONS`.
   - Watchdog and exchange-side stop behavior verified in a live-connected dry run.
   - A **1-lot live pilot** with measured paper-vs-live slippage; scale only if slippage stays within the modeled range.
6. **Kronos promotion:** only after its shadow verdicts show incremental value in item 3, and initially with veto-only rights.

---

*This document is a design specification, not financial advice. Trading commodity options, especially short premium, can produce losses exceeding expectations.*
