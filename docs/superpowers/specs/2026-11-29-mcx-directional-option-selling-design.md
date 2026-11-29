# MCX Commodities Directional Option-Selling Desk — Design Specification (v3)

**Date:** 2026-11-29  
**Status:** v3 (grounded in Kite/MCX API constraints)  
**Target Repository:** `sharads_intraday_option_selling_desk` (`strategy/mcx_desk/`)  

> All numeric thresholds in this document are **initial parameters**, not validated values. They live in `config.py`, are logged with every trade, and are to be tuned by walk-forward testing on paper data (§8). Items marked **[verify]** must be confirmed against your live Kite session (`scripts/mcx_probe.py`) or Zerodha support before live deployment.

---

## 0. Change Log vs v2

| # | Change | Section |
|---|--------|---------|
| 1 | Default watchlist moved to **mini contracts** (`CRUDEOILM`, `NATGASMINI`, `GOLDM`, `SILVERM`) to fit ₹5,000 per-trade risk cap | 1, 4.6 |
| 2 | **Product rules:** `MIS` allowed only on energy options; `PRECIOUS` (`GOLDM`, `SILVERM`) are `NRML`-only (`PRECIOUS_INTRADAY_ENABLED=false` by default) | 1, 4.5 |
| 3 | **Session calendar (`session.py`):** US DST-aware close & MIS square-off (`23:55`/`23:25` winter → `23:05` flatten; `23:30`/`23:00` summer → `22:40` flatten); `flatten_deadline = min(T-15m, session.flatten_time)` | 4.6, 4.7 |
| 4 | **Credit/width band** relaxed to provisional `[0.15, 0.40]` (calibrated from `scripts/mcx_probe.py` `spread_summary`), searching all `(short, wing)` pairs | 4.5 |
| 5 | **Order types:** `LIMIT` and `SL` (stop-limit) only — raw `MARKET`, `SL-M`, and `IOC` never sent on MCX options | 4.5 |
| 6 | **Market data (`market_data.py`, `ratelimit.py`):** WebSocket tick candle builder for live `5m`/`15m`/`1h` bars, back-adjusted `1D` continuous futures, global rate limiters | 4.2, 4.5 |
| 7 | **Black-76 without `scipy`:** `math.erf` + bisection, `black76_abs_delta` positive, min-tick IV rejection | 4.5 |
| 8 | **Operational hardening:** split monitor/entry loops, `watchdog.py` latch + `data/mcx_killswitch`, `reconcile.py`, persisted `RiskState`, `evaluation_id` linking verdict log → position → ledger + `data/mcx_trade_details.csv` | 4.6, 6 |

---

## 1. Overview & Goals

Build a new desk inside `sharads_intraday_option_selling_desk` that executes **directional option selling** on liquid **MCX commodity options** (`CRUDEOILM`, `NATGASMINI`, `GOLDM`, `SILVERM`) via Zerodha Kite Connect.

Every trade requires agreement between two gateways, with clearly separated responsibilities:
- **Gateway 1 — Technical Gateway (owns direction proposal and holding horizon):** deterministic multi-timeframe price action, trend, volatility, and option-chain (IV/OI/PCR) analysis.
- **Gateway 2 — LLM Gateway (Gemini; direction vote + veto):** structured macro, news, calendar, and price-context synthesis. Must agree on **direction** (`conviction >= MEDIUM`) and may **veto** on event risk or contradictory fundamentals. Does **not** decide horizon.
- **Pluggable Extension Hook:** `consensus.py` accepts a list of `GatewayVerdict` objects so an optional 3rd gateway (**Kronos**) can run in shadow mode (`ENABLE_KRONOS_GATEWAY=false` by default).

Two deterministic layers sit **outside** both gateways: the **Event Blackout Engine** (§4.7) and the **Risk Engine** (§4.6).

Execution adapts to the technical horizon and exchange product rules:
- **`INTRADAY` (Energy only by default):** OTM credit spread with protective wing (`MIS`), underlying/executable-cost stop, `+10%` profit-lock trail, decay target, mandatory pre-squareoff flatten (`23:05` winter / `22:40` summer).
- **`POSITIONAL` (Energy & Precious):** OTM credit spread (`NRML`), hedge-first entry / short-first exit, wider width, `1.5×` credit stop, `65%` target, `1 DTE` expiry guard.

---

## 2. System Architecture & Module Layout

```text
strategy/mcx_desk/
├── __init__.py
├── specs.py              # Dump-validated CommoditySpec & rupees_per_point
├── config.py             # Risk caps, windows, Gemini & news config
├── models.py             # Tz-aware contracts + to_dict/from_dict + SCHEMA_VERSION
├── session.py            # US DST-aware MCX session & MIS squareoff calendar
├── pricing.py            # Black-76 (math.erf + bisection), abs delta, expected move
├── iv_store.py           # Fixed-time DTE-matched IV history & day-1 IV/RV filter
├── calendar_events.py    # DST-safe macro calendar + post-close flatten_deadline
├── ratelimit.py          # Process-wide token buckets (quote 1/s, hist 3/s, order 5/s)
├── market_data.py        # InstrumentCache, ChainSnapshotter, CandleBuilder, back-adjusted 1D
├── technical_gateway.py  # 5m/15m/1h/1D technicals on option's underlying future
├── news_fetcher.py       # Commodity RSS news (sanitised untrusted data)
├── llm_gateway.py        # Gemini direction+veto, (symbol, direction) cache, budget, worker timeout
├── consensus.py          # Direction + veto + horizon-from-technical + mcx_verdict_log.csv
├── execution.py          # Spread search, tick-rounded capped-slippage entry/exit ladders
├── risk.py               # Persisted RiskState, sizing, buckets, exit precedence
├── watchdog.py           # Independent stale-heartbeat flattener, latch & killswitch
├── reconcile.py          # 60s LIVE broker position reconciliation
├── live_gate.py          # Hard --live preflight, IV warmup, and paper-expectancy gates
└── desk.py               # Split monitor/entry loops, atomic state, Telegram alerts

scripts/
├── mcx_probe.py          # Read-only Kite MCX chain, strike coverage & spread probe
├── run_mcx_desk.py       # CLI & Docker daemon (--paper|--live, --once|--loop, --watchdog)
├── mcx_report.py         # Attribution, MAE/MFE, SkipReason & conviction report
└── mcx_backtest.py       # Technical-only backtest (back-adjusted 1D + recorded 5m + Black-76)
```

---

## 3. Data Flow & Trigger Lifecycle

1. **Monitor Loop (5–10s, own thread):** fetches option quotes, evaluates exit precedence (`BROKER_SQUAREOFF_GUARD` → `BLACKOUT_FLATTEN` → `EXPIRY_GUARD` → `THESIS_LOSS` → `STOP` → `TRAIL_LOCK` → `TARGET`), runs 60s `LIVE` reconciliation, and writes `data/mcx_heartbeat.json`.
2. **Entry Loop (completed 5m/15m bars):** checks `data/mcx_killswitch`, blackout & liquid entry window → `TechnicalGateway` → `IvStore` (IV/RV enforced day 1) → `LlmGateway` (worker thread, `HttpOptions(timeout=8000)`, `(symbol, tech_direction)` cache) → `ConsensusEngine` (logs every verdict/rejection to `data/mcx_verdict_log.csv` with `evaluation_id`) → `RiskManager` (sizing, buckets, worst-case cap) → `McxExecutor` (hedge-first entry) → persist state & Telegram alert.

---

## 4. Key Engineering Rules

- **Sizing & Units:** `rupees_per_point = lot_size / QUOTE_UNIT_DIVISOR` (`GOLDM`: 100g / 10g = `10.0`). `lots = floor(PER_TRADE_MAX_LOSS / (stop_loss_pts * rupees_per_point))`, also rejecting if `max_loss_inr > 2 * PER_TRADE_MAX_LOSS` or aggregate open worst-case `> MAX_WORST_CASE_INR`.
- **Spread Geometry:** `credit = short.bid - long.ask`; `credit / width ∈ [MIN_CREDIT_WIDTH, 0.40]`; cost gate checks `credit_inr - round_trip_costs >= min_net_edge_fraction * credit_inr`.
- **Order Types:** `LIMIT` and `SL` only (no `MARKET`, `SL-M`, or `IOC`). Optional `MARKET` + `market_protection` for urgent exits only when `ALLOW_PROTECTED_MARKET_EXIT=true`.
- **No Pre-Trade Margin Block:** Pledged stocks cover collateral margin; `basket_order_margins` is `warn`-only if enabled.
- **Ledger Compatibility:** Keep `data/trade_ledger.csv` at its 14 shared columns (include `evaluation_id` in `why_taken`) and write extended MCX metrics (`gross_pnl`, `costs`, `slippage`, `mae`, `mfe`, `evaluation_id`) to `data/mcx_trade_details.csv`.

---

## 5. Validation & Go-Live Gates

`live_gate.check()` blocks `--live` unless `MCX_LIVE_ENABLED=true`, `data/mcx_preflight.json` passes, IV history `>= 60` sessions per watchlist symbol, `>= 50` closed pessimistic-fill paper trades show positive expectancy after costs within drawdown caps, and watchdog/stop behavior is verified in a dry run. Pilot starts at `LIVE_MAX_LOTS=1`.
