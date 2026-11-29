# MCX Directional Option-Selling Desk Implementation Plan (v3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **Run a cross-task integration checkpoint after Tasks 9, 12 and 14** (interfaces drift between independent subagents).

**Goal:** Build `strategy/mcx_desk/`, a dual-gateway (Technical + Gemini) MCX commodity directional option-selling desk: deterministic event blackouts, IV/RV filter, Black-76 pricing, defined-risk credit spreads, risk-based sizing, DST-aware session calendar, persisted risk state, broker reconciliation, and a standalone watchdog.

**What changed from v2 plan:** this version is built on documented Kite/MCX facts (§0) instead of assumptions. The five biggest consequences: (1) default watchlist moves to the **mini contracts**; (2) **MIS exists only for energy options**, so gold/silver cannot be intraday-MIS; (3) **market orders are blocked on MCX options** and Kite now requires `market_protection` on MARKET/SL-M and a **registered static IP** for order calls; (4) intraday candles for live decisions come from **WebSocket ticks**, not the historical API; (5) the credit/width band is **set from measured data**, not fixed at 0.25–0.35.

**Architecture:** Modular pipeline under `strategy/mcx_desk/` reusing `kite.auth`, `strategy/holidays.py`, `strategy/order_manager.py` (extended, Task 9), `strategy/ledger.py` (extended with `data/mcx_trade_details.csv`), `notifications/`. Technical Gateway owns direction proposal and horizon; Gemini votes on direction and holds a veto; `calendar_events.py`, `iv_store.py`, `session.py`, `risk.py` sit outside both gateways.

**Tech Stack:** Python `>=3.10`, `kiteconnect>=5.0.0` (**[verify]** exact release for `market_protection` and `algo_id`), `google-genai>=1.0,<2`, `numpy`, `pandas`, `requests`, **`tzdata`**, `pytest`. **Drop `scipy`**: Black-76 uses `math.erf` + bisection.

**Spec:** [2026-11-29-mcx-directional-option-selling-design.md](file:///d:/code/sharads_intraday_option_selling_desk/docs/superpowers/specs/2026-11-29-mcx-directional-option-selling-design.md)

---

## 0. Data Basis & Sizing Feasibility

### 0.1 Verified from published Zerodha / MCX / Kite documentation
- **D1:** Options tradable on Kite: `CRUDEOIL`, `CRUDEOILM`, `NATURALGAS`, `NATGASMINI`, `GOLD`, `GOLDM`, `SILVER`, `SILVERM`, `COPPER`, `ZINC`.
- **D2/D3:** Lot sizes & ₹ per 1.0 price move per lot: `CRUDEOIL` (100 / ₹100), `CRUDEOILM` (10 / ₹10), `NATURALGAS` (1250 / ₹1250), `NATGASMINI` (250 / ₹250), `GOLDM` (100g / ₹10 per 10g quote), `SILVERM` (5kg / ₹5).
- **D4:** `MIS` allowed **only** for energy options; blocked for all other commodity options (`GOLDM`, `SILVERM` are `NRML`-only).
- **D5/D11:** Raw `MARKET` and `IOC` are blocked on MCX options; allowed: `LIMIT`, `SL` (stop-limit), and `MARKET`+`market_protection` (non-zero). Order calls require a registered static IP.
- **D6/D7:** MCX options are European-style (Black-76); energy options expire 2 business days before futures expiry, Gold/GoldM 3 business days before tender period. Positional entries require `DTE >= 2`; hard exit at `1 DTE`.
- **D8:** Winter (2 Nov 2026 – 12 Mar 2027): `09:00–23:55 IST`, MIS square-off `23:25`. US DST summer (9 Mar – 30 Oct 2026): `09:00–23:30 IST`, MIS square-off `23:00`.
- **D9/D10:** Rate limits: Quote `1 req/s`, Historical `3 req/s`, Orders `10/s`, `400/min`, `5000/day`. Historical API has no expired options; live candles come from WebSocket ticks.
- **D14:** `google-genai` `HttpOptions(timeout=...)` is in **milliseconds** (`8000` with `attempts=1`).

### 0.2 Default Watchlist
`CRUDEOILM, NATGASMINI, GOLDM, SILVERM` (minis fit the ₹5,000 per-trade cap with headroom; standard contracts are opt-in).

---

## Global Constraints

- Python `>= 3.10`; all datetimes timezone-aware (`Asia/Kolkata`; `America/New_York` via `zoneinfo`). Models validate this in `__post_init__`.
- Buckets: `ENERGY = {CRUDEOIL, CRUDEOILM, NATURALGAS, NATGASMINI}`, `PRECIOUS = {GOLD, GOLDM, SILVER, SILVERM}`; **max 1 open position per bucket** (2 total).
- Product rules: ENERGY → `MIS` for `INTRADAY`, `NRML` for `POSITIONAL`. PRECIOUS → `NRML` only (`PRECIOUS_INTRADAY_ENABLED=false` by default).
- Defined-risk credit spreads by default; `ALLOW_NAKED_INTRADAY=false`; never naked for `NATURALGAS`/`NATGASMINI`, on `DTE <= 1`, or for `PRECIOUS`.
- Entry order: **hedge/wing first, then short**. Exit order: **short first, then hedge**.
- Order types: `LIMIT` and `SL` only. Never raw `MARKET`/`SL-M`, never `IOC`. `ALLOW_PROTECTED_MARKET_EXIT=false` by default.
- Margin check: `basket_order_margins` is `warn`-only (pledged stocks cover collateral margin); classify margin rejections distinctly.
- Every gateway evaluation (including rejections) logged to `data/mcx_verdict_log.csv` with `evaluation_id`.
- State files `data/mcx_paper_state.json` / `data/mcx_live_state.json`, atomic `.tmp` + `os.replace()`, with `schema_version` and persisted `RiskState` counters.
- `data/trade_ledger.csv` retains its 14 shared columns (with `evaluation_id` in `why_taken`); extended MCX metrics (`gross_pnl`, `costs`, `slippage`, `mae`, `mfe`, `evaluation_id`) go to `data/mcx_trade_details.csv`.
- `LIVE` requires `MCX_LIVE_ENABLED=true`, `LIVE_MAX_LOTS=1`, and Task 16 gates passing.

---

### Task 0: Preflight, Read-Only Probe & Spec Validation

**Files:**
- Create: `scripts/mcx_probe.py` (read-only; places no orders)
- Create: `strategy/mcx_desk/__init__.py`
- Create: `strategy/mcx_desk/specs.py`
- Test: `tests/mcx_desk/test_specs.py`

**Interfaces:**
- Produces:
  - `CommoditySpec` (partial/dump-derived fields validated against §0.1)
  - `SpecMismatch(RuntimeError)`
  - `rupees_per_point(name: str, lot_size: int) -> float` (`QUOTE_UNIT_DIVISOR = {"GOLDM": 10.0}`)
  - `load_specs(instruments: list[dict], watchlist: list[str]) -> dict[str, CommoditySpec]`

- [ ] **Step 1: Create `scripts/mcx_probe.py`** (read-only MCX option chain & spread probe writing `data/mcx_probe_report.json`)
- [ ] **Step 2: Write failing test `tests/mcx_desk/test_specs.py`** (validates `load_specs` against dump rows, `GOLDM` 100g/10g divisor, `mis_allowed`, and `SpecMismatch`)
- [ ] **Step 3: Run test to verify it fails** (`pytest tests/mcx_desk/test_specs.py -v`)
- [ ] **Step 4: Implement `strategy/mcx_desk/__init__.py` and `strategy/mcx_desk/specs.py`**
- [ ] **Step 5: Run test to verify it passes** (`pytest tests/mcx_desk/test_specs.py -v`)
- [ ] **Step 6: Commit** (`git add scripts/mcx_probe.py strategy/mcx_desk/__init__.py strategy/mcx_desk/specs.py tests/mcx_desk/test_specs.py`)

---

### Task 1: Models, Config, Session Calendar & Dependencies

**Files:**
- Modify: `pyproject.toml` (add `google-genai>=1.0,<2`, `tzdata>=2024.1`; remove `scipy` from core if unused)
- Create: `strategy/mcx_desk/models.py`, `strategy/mcx_desk/config.py`, `strategy/mcx_desk/session.py`
- Test: `tests/mcx_desk/test_models_config.py`, `tests/mcx_desk/test_session.py`

**Interfaces:**
- Produces: `Direction`, `Horizon`, `Conviction`, `GatewayVerdict` (tz-aware validation in `__post_init__`, `error_code`, `evaluation_id`), `ConsensusSignal`, `TradeLeg`, `McxPosition` (`_pts`/`_inr` suffixes, `to_dict`/`from_dict`, `SCHEMA_VERSION`), `McxDeskConfig`, `load_config()`, `SessionInfo`, `session_for(d: date)`.

- [ ] **Step 1: Write failing tests** (`test_session.py` for winter `23:55`/`23:25`→`23:05` & summer `23:30`/`23:00`→`22:40`, `test_models_config.py` for naive datetime rejection & defaults)
- [ ] **Step 2: Run tests to verify failure**
- [ ] **Step 3: Implement `models.py`, `config.py`, `session.py` & update `pyproject.toml`**
- [ ] **Step 4: Run tests to verify pass**
- [ ] **Step 5: Commit**

---

### Task 2: Black-76 Pricing, IV Solver & Expected Move

**Files:** `strategy/mcx_desk/pricing.py`, `tests/mcx_desk/test_pricing.py`
**Interfaces:** `black76_price`, `black76_abs_delta` (positive), `solve_implied_vol(mid, F, K, T, option_type, r=0.065, tick_size=None, min_ticks=3)` (`math.erf` + bisection on `[0.01, 3.0]`), `expected_move(F, iv, hold_days)`.

- [ ] **Step 1: Write failing tests** (roundtrip IV/delta, arbitrage rejection, sub-min-tick rejection, `√T` scaling)
- [ ] **Step 2: Run to fail, Step 3: Implement `pricing.py`, Step 4: Run to pass, Step 5: Commit**

---

### Task 3: IV History Store & IV/RV Filter

**Files:** `strategy/mcx_desk/iv_store.py`, `tests/mcx_desk/test_iv_store.py`
**Interfaces:** `IvStore(path, min_history_sessions=60)` with `record_iv(symbol, session_date, atm_iv, dte)`, `iv_percentile(symbol, current_iv, dte)` (DTE ±10 days), `passes_filter(symbol, current_iv, realized_vol, min_pct, min_iv_rv) -> tuple[bool, str, str]` (IV/RV enforced from day 1; percentile log-only during warm-up).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 4: DST-Safe Event Blackout Engine (with post-close handling)

**Files:** `strategy/mcx_desk/calendar_events.py`, `data/macro_events.json`, `tests/mcx_desk/test_calendar_events.py`
**Interfaces:** `MacroEvent(name, event_time, symbols, impact)`, `load_events(path)`, `EventBlackoutEngine(events, session_fn=session_for)` with `is_entry_blocked`, `flatten_deadline` (`min(T-15m, session.flatten_time)`), `trigger_shock_blackout`, `calendar_gap`.

- [ ] **Step 1: Write failing tests (EST/EDT DST transitions, winter/summer FOMC post-close flatten)**
- [ ] **Step 2: Fail -> Step 3: Implement `calendar_events.py` + `data/macro_events.json` -> Step 4: Pass -> Step 5: Commit**

---

### Task 5: Market Data Layer (Instruments, Chain, Ticks, Bars, Rate Limits)

**Files:** `strategy/mcx_desk/ratelimit.py`, `strategy/mcx_desk/market_data.py`, `tests/mcx_desk/test_market_data.py`
**Interfaces:** `TokenBucket`, `LIMITERS`, `InstrumentCache`, `ChainSnapshotter`, `CandleBuilder`, `daily_continuous_adjusted`, `BarRecorder`.

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 6: Technical Gateway

**Files:** `strategy/mcx_desk/technical_gateway.py`, `tests/mcx_desk/test_technical_gateway.py`
**Interfaces:** `TechnicalSnapshot` (including `bars_1h` and `bars_1d_adjusted`), `TechnicalGateway.evaluate(snapshot, now) -> GatewayVerdict` (completed bars only, 30m VWAP warm-up, `NEUTRAL` -> `POSITIONAL` -> `INTRADAY` precedence).

- [ ] **Step 1: Write failing tests (positional, explicit NEUTRAL chop, incomplete-bar exclusion, VWAP warmup) -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 7: News Fetcher & Gemini LLM Gateway

**Files:** `strategy/mcx_desk/news_fetcher.py`, `strategy/mcx_desk/llm_gateway.py`, `tests/mcx_desk/test_llm_gateway.py`
**Interfaces:** `NewsFetcher.fetch_headlines`, `LlmGateway` (`HttpOptions(timeout=8000)`, `HttpRetryOptions(attempts=1)`, `(symbol, tech_direction)` cache, headline-hash invalidation, `</UNTRUSTED_HEADLINES>` stripping, `LLM_TIMEOUT`/`LLM_ERROR`/`LLM_BUDGET`/`LLM_SCHEMA` error codes, startup health check).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 8: Consensus Engine & Verdict Logger

**Files:** `strategy/mcx_desk/consensus.py`, `tests/mcx_desk/test_consensus.py`
**Interfaces:** `ConsensusEngine.evaluate(...)`, `log_verdict_csv(...)` (writes `evaluation_id`, price snapshot, IV pct/mode, `error_code`, blackout/filter flags).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 9: Option Selector, Order Layer & Execution

**Files:** `strategy/mcx_desk/execution.py`, modify `strategy/order_manager.py` (add `place_limit_with_retries`, no `MARKET` escalation), `tests/mcx_desk/test_execution.py`, `tests/mcx_desk/test_order_contract.py`
**Interfaces:** `Decimal`-based `round_to_tick`, `select_spread_legs` (searches `(short, wing)` pairs, `SkipReason`), `McxExecutor` (hedge-first entry + rollback, short-first urgent exit ladder, `EXIT_FAILED`, pessimistic paper fills).

- [ ] **Step 1: Write failing tests (including `test_default_config_produces_a_trade_on_realistic_chain` and `MagicMock(spec=OrderManager)`) -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 10: Sizing & Portfolio Risk (Persisted)

**Files:** `strategy/mcx_desk/risk.py` (entry/sizing), `tests/mcx_desk/test_risk_entry.py`
**Interfaces:** `RiskState` (persisted in state file), `RiskManager.calculate_lots`, `RiskManager.can_enter` (buckets, worst-case aggregate cap, cooldown, consecutive losses, entry windows).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 11: Exit Lifecycle

**Files:** `strategy/mcx_desk/risk.py` (exit evaluation), `tests/mcx_desk/test_risk_exit.py`
**Interfaces:** `ExitDecision`, `TrailUpdate`, `RiskManager.evaluate_exit` (strict precedence, 2-poll executable closing cost `short.ask - long.bid`, completed-bar invalidation, `+10%` lock trail, DST-aware EOD flatten, `1 DTE` guard, `THESIS_LOSS`).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 12: Heartbeat Watchdog & Kill-Switch

**Files:** `strategy/mcx_desk/watchdog.py`, `tests/mcx_desk/test_watchdog.py`
**Interfaces:** `write_heartbeat`, `run_watchdog_once` (acts only when open positions + in-session + stale; latch `data/mcx_watchdog.latch`; writes `data/mcx_killswitch`).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 13: Broker Reconciliation (`LIVE`)

**Files:** `strategy/mcx_desk/reconcile.py`, `tests/mcx_desk/test_reconcile.py`
**Interfaces:** `reconcile_positions(state_positions, broker_net_positions, order_book) -> ReconcileResult` (unknown broker pos → halt & alert; missing at broker → `CLOSED_EXTERNALLY`; qty mismatch → halt & alert).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 14: Desk Orchestrator, CLI & End-to-End Simulation

**Files:** `strategy/mcx_desk/desk.py`, `scripts/run_mcx_desk.py`, `tests/mcx_desk/test_desk_e2e.py`, `tests/mcx_desk/test_desk_cli.py`
**Interfaces:** `McxDirectionalDesk(cfg, paper_mode=True, kite=None, state_path=None, clock=None)` with split monitor thread & entry loop, killswitch check, `data/mcx_trade_details.csv` + `append_trade_ledger`.

- [ ] **Step 1: Write failing E2E & CLI tests (off-market, full paper lifecycle, hedge-only crash recovery, killswitch block, DST blackout flatten)**
- [ ] **Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 15: Reporting & Technical-Only Backtest

**Files:** `scripts/mcx_report.py`, `scripts/mcx_backtest.py`, `tests/mcx_desk/test_report.py`
**Interfaces:** Attribution report from `mcx_verdict_log.csv` + `mcx_trade_details.csv`; technical-only backtest using back-adjusted `1D` + recorded `5m` bars + Black-76.

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**

---

### Task 16: Live Gates

**Files:** `strategy/mcx_desk/live_gate.py`, `tests/mcx_desk/test_live_gate.py`
**Interfaces:** `check_live_gates(cfg, iv_store, preflight_path, details_csv) -> tuple[bool, list[str]]` (preflight, IV warmup >= 60, >= 50 closed paper trades, positive expectancy after costs, drawdown within caps).

- [ ] **Step 1: Write failing tests -> Step 2: Fail -> Step 3: Implement -> Step 4: Pass -> Step 5: Commit**
