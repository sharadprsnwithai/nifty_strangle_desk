# MCX Directional Option-Selling Desk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `strategy/mcx_desk/`, a dual-gateway (Technical + Gemini LLM) MCX commodities directional option-selling desk with deterministic event blackouts, IV/RV filtering, Black-76 pricing, defined-risk credit spreads, risk-based sizing, and a standalone heartbeat watchdog.

**Architecture:** Modular pipeline under `strategy/mcx_desk/` reusing `kite.auth`, `strategy/holidays.py`, `strategy/order_manager.py`, `strategy/ledger.py`, and `notifications/`. Technical Gateway owns direction proposal and holding horizon (`INTRADAY`/`POSITIONAL`); Gemini LLM Gateway votes on direction and holds a veto; deterministic `calendar_events.py`, `iv_store.py`, and `risk.py` sit outside both gateways.

**Tech Stack:** Python `>= 3.10`, `kiteconnect>=5.0.0`, `google-genai>=1.0.0`, `numpy>=1.24.0`, `pandas>=2.0.0`, `scipy>=1.11.0`, `pytest>=8.0.0`, stdlib `zoneinfo` + `xml.etree.ElementTree`.

**Spec:** [2026-11-29-mcx-directional-option-selling-design.md](file:///d:/code/sharads_intraday_option_selling_desk/docs/superpowers/specs/2026-11-29-mcx-directional-option-selling-design.md)

## Global Constraints

- Python `>= 3.10`; all datetimes must be timezone-aware (`Asia/Kolkata` or UTC/`America/New_York` converted via `zoneinfo`).
- Initial watchlist: `CRUDEOIL`, `NATURALGAS`, `GOLDM`, `SILVERM`; correlation buckets: `ENERGY = {CRUDEOIL, NATURALGAS}`, `PRECIOUS = {GOLDM, SILVERM}`; max 1 open position per bucket (2 total).
- Defined-risk credit spreads by default for both `INTRADAY` and `POSITIONAL`; `ALLOW_NAKED_INTRADAY=false` by default and **never** allowed for `NATURALGAS` or on `DTE == 0`.
- Entry order: **hedge/wing FIRST, then short leg** (with immediate hedge rollback on short-leg failure). Exit order: **short leg FIRST, then long hedge/wing**.
- **No `MARKET` escalation** on options — capped-slippage tick-rounded limit orders only.
- **No pre-trade `order_margins()` gating** (pledged stocks provide collateral margin).
- Every gateway evaluation (including rejections) must be logged to `data/mcx_verdict_log.csv`.
- Isolated state files: `data/mcx_paper_state.json` (`PAPER`) and `data/mcx_live_state.json` (`LIVE`) written atomically via `.tmp` + `os.replace()`.

---

### Task 1: Core Models, Configuration & Dependencies

**Files:**
- Modify: `pyproject.toml:7-20`
- Create: `strategy/mcx_desk/__init__.py`
- Create: `strategy/mcx_desk/models.py`
- Create: `strategy/mcx_desk/config.py`
- Test: `tests/mcx_desk/test_models_config.py`

**Interfaces:**
- Consumes: `os.getenv`, `dataclasses`, `datetime`, `zoneinfo.ZoneInfo`
- Produces:
  - `Direction = Literal["BULLISH", "BEARISH", "NEUTRAL"]`
  - `Horizon = Literal["INTRADAY", "POSITIONAL", "NONE"]`
  - `Conviction = Literal["LOW", "MEDIUM", "HIGH"]`
  - `GatewayVerdict`, `ConsensusSignal`, `TradeLeg`, `McxPosition`
  - `CommoditySpec`, `McxDeskConfig`, `load_config() -> McxDeskConfig`

- [ ] **Step 1: Add `google-genai` to `pyproject.toml`**

Add `"google-genai>=1.0.0"` under `dependencies` in `pyproject.toml`.

- [ ] **Step 2: Write the failing test**

```python
# tests/mcx_desk/test_models_config.py
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from strategy.mcx_desk.models import GatewayVerdict, ConsensusSignal
from strategy.mcx_desk.config import load_config

IST = ZoneInfo("Asia/Kolkata")


def test_gateway_verdict_expiry_and_config_defaults():
    now = datetime(2026, 11, 29, 18, 0, tzinfo=IST)
    verdict = GatewayVerdict(
        gateway_name="technical",
        direction="BULLISH",
        horizon="INTRADAY",
        confidence=0.75,
        conviction=None,
        veto=False,
        veto_reason=None,
        rationale="VWAP+EMA9>EMA21",
        generated_at=now,
        expires_at=now + timedelta(minutes=15),
        inputs_hash="abc123",
    )
    assert not verdict.is_expired(now + timedelta(minutes=5))
    assert verdict.is_expired(now + timedelta(minutes=20))

    cfg = load_config()
    assert cfg.watchlist == ["CRUDEOIL", "NATURALGAS", "GOLDM", "SILVERM"]
    assert cfg.allow_naked_intraday is False
    assert cfg.commodities["NATURALGAS"].allow_naked is False
    assert cfg.commodities["CRUDEOIL"].bucket == "ENERGY"
    assert cfg.commodities["GOLDM"].bucket == "PRECIOUS"
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_models_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.mcx_desk'`

- [ ] **Step 4: Write `strategy/mcx_desk/__init__.py`, `models.py`, and `config.py`**

```python
# strategy/mcx_desk/__init__.py
"""MCX Commodities Directional Option-Selling Desk."""
```

```python
# strategy/mcx_desk/models.py
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

Direction = Literal["BULLISH", "BEARISH", "NEUTRAL"]
Horizon = Literal["INTRADAY", "POSITIONAL", "NONE"]
Conviction = Literal["LOW", "MEDIUM", "HIGH"]

CONVICTION_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


@dataclass(frozen=True)
class GatewayVerdict:
    gateway_name: str
    direction: Direction
    horizon: Horizon
    confidence: float
    conviction: Optional[Conviction]
    veto: bool
    veto_reason: Optional[str]
    rationale: str
    generated_at: datetime
    expires_at: datetime
    inputs_hash: str

    def is_expired(self, now: datetime) -> bool:
        return now >= self.expires_at


@dataclass(frozen=True)
class ConsensusSignal:
    symbol: str
    bucket: str
    direction: Literal["BULLISH", "BEARISH"]
    horizon: Literal["INTRADAY", "POSITIONAL"]
    combined_confidence: float
    verdicts: list[GatewayVerdict]
    shadow_verdicts: list[GatewayVerdict] = field(default_factory=list)


@dataclass
class TradeLeg:
    tradingsymbol: str
    exchange: str
    side: Literal["BUY", "SELL"]
    option_type: Literal["CE", "PE"]
    strike: float
    lots: int
    quantity: int
    entry_price: float
    tick_size: float
    order_id: Optional[str] = None
    exit_price: Optional[float] = None
    exit_order_id: Optional[str] = None


@dataclass
class McxPosition:
    position_id: str
    symbol: str
    bucket: str
    direction: Literal["BULLISH", "BEARISH"]
    horizon: Literal["INTRADAY", "POSITIONAL"]
    product: Literal["MIS", "NRML"]
    underlying_future: str
    expiry_date: str
    entry_time: str
    net_credit: float
    spread_width: float
    short_leg: TradeLeg
    hedge_leg: Optional[TradeLeg]
    stop_price_credit: float
    target_price_credit: float
    invalidation_level: float
    trailed_to_lock: bool = False
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    exit_time: Optional[str] = None
    exit_reason: Optional[str] = None
    realized_pnl: float = 0.0
    mae: float = 0.0
    mfe: float = 0.0
    technical_rationale: str = ""
    llm_rationale: str = ""
```

```python
# strategy/mcx_desk/config.py
from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class CommoditySpec:
    symbol: str
    bucket: str
    allow_naked: bool = True
    max_lots: int = 1
    intraday_wing_strikes: int = 2
    positional_wing_strikes: int = 3
    min_oi: int = 100
    min_volume: int = 20
    max_spread_pct: float = 0.03
    max_slippage_pct: float = 0.015
    entry_start_ist: str = "17:00"
    entry_end_ist: str = "22:00"


@dataclass(frozen=True)
class McxDeskConfig:
    watchlist: List[str]
    commodities: Dict[str, CommoditySpec]
    gemini_api_key: str
    gemini_model: str
    llm_cache_ttl_seconds: int
    max_llm_calls_per_day: int
    min_llm_conviction: str
    min_tech_confidence: float
    llm_can_downgrade_horizon: bool
    llm_flip_action: str
    max_concurrent_positions: int
    daily_max_loss: float
    per_trade_max_loss: float
    weekly_max_loss: float
    max_trades_per_day: int
    cooldown_minutes: int
    max_consecutive_losses: int
    allow_naked_intraday: bool
    allow_expiry_day_entry: bool
    hold_through_events: bool
    min_iv_percentile: float
    min_iv_rv_ratio: float
    min_iv_history_sessions: int
    min_credit_width: float
    max_credit_width: float
    min_net_edge_fraction: float
    watchdog_stale_seconds: int
    enable_kronos_gateway: bool
    intraday_eod_flatten_ist: str = "23:00"
    paper_state_file: str = "data/mcx_paper_state.json"
    live_state_file: str = "data/mcx_live_state.json"
    verdict_log_file: str = "data/mcx_verdict_log.csv"
    heartbeat_file: str = "data/mcx_heartbeat.json"
    iv_history_file: str = "data/mcx_iv_history.json"


DEFAULT_COMMODITIES: Dict[str, CommoditySpec] = {
    "CRUDEOIL": CommoditySpec(symbol="CRUDEOIL", bucket="ENERGY", allow_naked=True),
    "NATURALGAS": CommoditySpec(symbol="NATURALGAS", bucket="ENERGY", allow_naked=False),
    "GOLDM": CommoditySpec(symbol="GOLDM", bucket="PRECIOUS", allow_naked=True),
    "SILVERM": CommoditySpec(symbol="SILVERM", bucket="PRECIOUS", allow_naked=True),
}


def load_config() -> McxDeskConfig:
    watchlist_raw = os.getenv("MCX_WATCHLIST", "CRUDEOIL,NATURALGAS,GOLDM,SILVERM")
    watchlist = [s.strip().upper() for s in watchlist_raw.split(",") if s.strip()]
    daily_max = float(os.getenv("MCX_DAILY_MAX_LOSS", "15000"))
    per_trade = float(os.getenv("MCX_PER_TRADE_MAX_LOSS", str(daily_max / 3.0)))
    return McxDeskConfig(
        watchlist=watchlist,
        commodities=dict(DEFAULT_COMMODITIES),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        llm_cache_ttl_seconds=int(os.getenv("LLM_CACHE_TTL_SECONDS", "1800")),
        max_llm_calls_per_day=int(os.getenv("MAX_LLM_CALLS_PER_DAY", "60")),
        min_llm_conviction=os.getenv("MIN_LLM_CONVICTION", "MEDIUM").upper(),
        min_tech_confidence=float(os.getenv("MIN_TECH_CONFIDENCE", "0.65")),
        llm_can_downgrade_horizon=os.getenv("LLM_CAN_DOWNGRADE_HORIZON", "true").lower() == "true",
        llm_flip_action=os.getenv("LLM_FLIP_ACTION", "close").lower(),
        max_concurrent_positions=int(os.getenv("MCX_MAX_CONCURRENT_POSITIONS", "2")),
        daily_max_loss=daily_max,
        per_trade_max_loss=per_trade,
        weekly_max_loss=float(os.getenv("MCX_WEEKLY_MAX_LOSS", str(daily_max * 2.0))),
        max_trades_per_day=int(os.getenv("MAX_TRADES_PER_DAY", "4")),
        cooldown_minutes=int(os.getenv("MCX_COOLDOWN_MINUTES", "60")),
        max_consecutive_losses=int(os.getenv("MCX_MAX_CONSECUTIVE_LOSSES", "3")),
        allow_naked_intraday=os.getenv("ALLOW_NAKED_INTRADAY", "false").lower() == "true",
        allow_expiry_day_entry=os.getenv("ALLOW_EXPIRY_DAY_ENTRY", "false").lower() == "true",
        hold_through_events=os.getenv("HOLD_THROUGH_EVENTS", "false").lower() == "true",
        min_iv_percentile=float(os.getenv("MIN_IV_PERCENTILE", "40")),
        min_iv_rv_ratio=float(os.getenv("MIN_IV_RV_RATIO", "1.0")),
        min_iv_history_sessions=int(os.getenv("MIN_IV_HISTORY_SESSIONS", "60")),
        min_credit_width=float(os.getenv("MIN_CREDIT_WIDTH", "0.25")),
        max_credit_width=float(os.getenv("MAX_CREDIT_WIDTH", "0.35")),
        min_net_edge_fraction=float(os.getenv("MIN_NET_EDGE_FRACTION", "0.60")),
        watchdog_stale_seconds=int(os.getenv("WATCHDOG_STALE_SECONDS", "60")),
        enable_kronos_gateway=os.getenv("ENABLE_KRONOS_GATEWAY", "false").lower() == "true",
    )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_models_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml strategy/mcx_desk/__init__.py strategy/mcx_desk/models.py strategy/mcx_desk/config.py tests/mcx_desk/test_models_config.py
git commit -m "feat(mcx): add core models, config, and google-genai dependency"
```

---

### Task 2: Black-76 Pricing, IV Solver & Expected Move

**Files:**
- Create: `strategy/mcx_desk/pricing.py`
- Test: `tests/mcx_desk/test_pricing.py`

**Interfaces:**
- Consumes: `scipy.stats.norm`, `scipy.optimize.brentq`, `math`
- Produces:
  - `black76_price(futures: float, strike: float, t_years: float, iv: float, option_type: str, r: float = 0.065) -> float`
  - `black76_delta(futures: float, strike: float, t_years: float, iv: float, option_type: str, r: float = 0.065) -> float`
  - `solve_implied_vol(mid_price: float, futures: float, strike: float, t_years: float, option_type: str, r: float = 0.065) -> float | None`
  - `expected_move(futures: float, iv: float, hold_days: float) -> float`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_pricing.py
import math
from strategy.mcx_desk.pricing import black76_price, black76_delta, solve_implied_vol, expected_move


def test_black76_roundtrip_iv_and_delta():
    F, K, T, iv, r = 6000.0, 6200.0, 15 / 365.0, 0.35, 0.065
    price = black76_price(F, K, T, iv, "CE", r=r)
    solved = solve_implied_vol(price, F, K, T, "CE", r=r)
    assert solved is not None
    assert math.isclose(solved, iv, rel_tol=1e-3)
    delta = black76_delta(F, K, T, iv, "CE", r=r)
    assert 0.15 < delta < 0.45


def test_solve_iv_rejects_arbitrage_violating_price():
    # Intrinsic value of 6000 CE when F=6200 is ~200; price=10 violates no-arbitrage
    assert solve_implied_vol(10.0, 6200.0, 6000.0, 10 / 365.0, "CE") is None
    assert solve_implied_vol(-1.0, 6000.0, 6000.0, 10 / 365.0, "PE") is None


def test_expected_move_scales_with_sqrt_time():
    em = expected_move(6000.0, 0.30, 1.0)
    assert math.isclose(em, 6000.0 * 0.30 * math.sqrt(1.0 / 365.0), rel_tol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_pricing.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.mcx_desk.pricing'`

- [ ] **Step 3: Implement `strategy/mcx_desk/pricing.py`**

Implement `black76_price`, `black76_delta`, `solve_implied_vol` (checking `T > 0`, `mid_price > discounted_intrinsic`, and `brentq` over `[0.01, 5.0]`), and `expected_move`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_pricing.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/pricing.py tests/mcx_desk/test_pricing.py
git commit -m "feat(mcx): add Black-76 pricing, IV solver, and expected move"
```

---

### Task 3: IV History Store & IV/RV Filter

**Files:**
- Create: `strategy/mcx_desk/iv_store.py`
- Test: `tests/mcx_desk/test_iv_store.py`

**Interfaces:**
- Consumes: `json`, `os`, `pathlib.Path`, `numpy`
- Produces:
  - `IvStore(path: Path, min_history_sessions: int = 60)`
  - `IvStore.record_iv(symbol: str, session_date: str, atm_iv: float) -> None`
  - `IvStore.iv_percentile(symbol: str, current_iv: float) -> float | None`
  - `IvStore.passes_filter(symbol: str, current_iv: float, realized_vol: float, min_pct: float, min_iv_rv: float) -> tuple[bool, str]`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_iv_store.py
from strategy.mcx_desk.iv_store import IvStore


def test_iv_store_warmup_and_filter(tmp_path):
    store = IvStore(tmp_path / "iv.json", min_history_sessions=5)
    for i, iv in enumerate([0.20, 0.25, 0.30, 0.35]):
        store.record_iv("CRUDEOIL", f"2026-11-0{i+1}", iv)
    # Warm-up (< 5 sessions): passes in log-only mode
    ok, reason = store.passes_filter("CRUDEOIL", 0.15, 0.30, min_pct=40.0, min_iv_rv=1.0)
    assert ok is True
    assert reason == "WARMUP_LOG_ONLY"

    store.record_iv("CRUDEOIL", "2026-11-05", 0.40)
    # Now warmed up: IV=0.18 is below 40th pct and below RV=0.30
    ok2, reason2 = store.passes_filter("CRUDEOIL", 0.18, 0.30, min_pct=40.0, min_iv_rv=1.0)
    assert ok2 is False
    assert reason2 == "IV_TOO_LOW"
    # IV=0.32 >= RV=0.25 passes
    ok3, _ = store.passes_filter("CRUDEOIL", 0.32, 0.25, min_pct=40.0, min_iv_rv=1.0)
    assert ok3 is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_iv_store.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/iv_store.py`**

Atomic `.tmp` + `os.replace()` JSON persistence storing `{symbol: {date: iv}}` (capped to last 120 sessions), computing rolling percentile and `IV/RV` check.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_iv_store.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/iv_store.py tests/mcx_desk/test_iv_store.py
git commit -m "feat(mcx): add IV history store and IV/RV entry filter"
```

---

### Task 4: DST-Safe Event Blackout Engine

**Files:**
- Create: `strategy/mcx_desk/calendar_events.py`
- Test: `tests/mcx_desk/test_calendar_events.py`

**Interfaces:**
- Consumes: `zoneinfo.ZoneInfo`, `datetime`, `timedelta`
- Produces:
  - `MacroEvent(name: str, event_time: datetime, tz_name: str, symbols: list[str], impact: str)`
  - `EventBlackoutEngine(events: list[MacroEvent])`
  - `EventBlackoutEngine.is_entry_blocked(symbol: str, now_ist: datetime) -> tuple[bool, str | None]`
  - `EventBlackoutEngine.should_flatten_before_event(symbol: str, now_ist: datetime) -> tuple[bool, str | None]`
  - `EventBlackoutEngine.trigger_shock_blackout(symbol: str, now_ist: datetime, minutes: int = 30) -> None`
  - `EventBlackoutEngine.is_calendar_stale(now_ist: datetime) -> bool`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_calendar_events.py
from datetime import datetime
from zoneinfo import ZoneInfo
from strategy.mcx_desk.calendar_events import MacroEvent, EventBlackoutEngine

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")


def test_dst_safe_blackout_and_t15_flatten():
    # 10:30 AM NY EST (Nov) == 21:00 IST
    eia_time = datetime(2026, 11, 25, 10, 30, tzinfo=NY)
    eng = EventBlackoutEngine([
        MacroEvent("EIA Crude", eia_time, "America/New_York", ["CRUDEOIL"], "HIGH")
    ])
    # 20:10 IST is T-50m -> entry blocked, not yet T-15m flatten
    blocked, _ = eng.is_entry_blocked("CRUDEOIL", datetime(2026, 11, 25, 20, 10, tzinfo=IST))
    assert blocked is True
    flatten, _ = eng.should_flatten_before_event("CRUDEOIL", datetime(2026, 11, 25, 20, 10, tzinfo=IST))
    assert flatten is False
    # 20:46 IST is T-14m -> flatten triggered
    flatten2, _ = eng.should_flatten_before_event("CRUDEOIL", datetime(2026, 11, 25, 20, 46, tzinfo=IST))
    assert flatten2 is True
    # 21:35 IST is T+35m -> post-event entry allowed
    blocked_after, _ = eng.is_entry_blocked("CRUDEOIL", datetime(2026, 11, 25, 21, 35, tzinfo=IST))
    assert blocked_after is False
    # Unrelated symbol unaffected
    blocked_gold, _ = eng.is_entry_blocked("GOLDM", datetime(2026, 11, 25, 20, 10, tzinfo=IST))
    assert blocked_gold is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_calendar_events.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/calendar_events.py`**

Convert `event_time` to `Asia/Kolkata`, enforce `[T-60m, T+30m]` entry blackout, `T-15m` flatten trigger, unscheduled shock blackouts, and `is_calendar_stale` (checks if any event exists in `[now, now + 7 days]`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_calendar_events.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/calendar_events.py tests/mcx_desk/test_calendar_events.py
git commit -m "feat(mcx): add DST-safe deterministic event blackout engine"
```

---

### Task 5: Technical Gateway

**Files:**
- Create: `strategy/mcx_desk/technical_gateway.py`
- Test: `tests/mcx_desk/test_technical_gateway.py`

**Interfaces:**
- Consumes: `pandas`, `numpy`, `strategy.mcx_desk.models.GatewayVerdict`
- Produces:
  - `TechnicalSnapshot(symbol, underlying_future, ltp, bars_5m, bars_15m, bars_1d_continuous, atm_iv, pcr, call_wall, put_wall, liquid_window_start_ist)`
  - `TechnicalGateway(adx_min_neutral=18.0, adx_intraday=20.0, adx_positional=22.0)`
  - `TechnicalGateway.evaluate(snapshot: TechnicalSnapshot, now: datetime) -> GatewayVerdict`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_technical_gateway.py
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from strategy.mcx_desk.technical_gateway import TechnicalGateway, TechnicalSnapshot

IST = ZoneInfo("Asia/Kolkata")


def _make_trend_bars(n: int, start: float, step: float, freq_min: int) -> pd.DataFrame:
    now = datetime(2026, 11, 29, 17, 0, tzinfo=IST)
    rows = []
    price = start
    for i in range(n):
        t = now + timedelta(minutes=i * freq_min)
        o = price
        c = price + step
        h = max(o, c) + abs(step) * 0.3 + 1.0
        l = min(o, c) - abs(step) * 0.2 - 1.0
        rows.append({"date": t, "open": o, "high": h, "low": l, "close": c, "volume": 1000})
        price = c
    return pd.DataFrame(rows)


def test_technical_gateway_detects_bullish_positional_and_neutral_chop():
    gw = TechnicalGateway()
    now = datetime(2026, 11, 29, 19, 0, tzinfo=IST)
    b5 = _make_trend_bars(60, 6000.0, 2.0, 5)
    b15 = _make_trend_bars(60, 5950.0, 4.0, 15)
    b1d = _make_trend_bars(80, 5500.0, 10.0, 1440)
    snap = TechnicalSnapshot(
        symbol="CRUDEOIL",
        underlying_future="CRUDEOIL26DECFUT",
        ltp=float(b5["close"].iloc[-1]),
        bars_5m=b5,
        bars_15m=b15,
        bars_1d_continuous=b1d,
        atm_iv=0.32,
        pcr=1.15,
        call_wall=6500.0,
        put_wall=5900.0,
    )
    verdict = gw.evaluate(snap, now)
    assert verdict.direction == "BULLISH"
    assert verdict.horizon == "POSITIONAL"
    assert verdict.confidence >= 0.65
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_technical_gateway.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/technical_gateway.py`**

Compute EMA(9/21) on `5m`, EMA(20/50) & ADX(14) & Supertrend(10,3) on `1D` continuous, ADX(14) & ATR(14) on `15m`, and liquid-window-anchored VWAP on `5m`. Follow exact precedence: `NEUTRAL` -> `POSITIONAL` -> `INTRADAY` -> `NEUTRAL`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_technical_gateway.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/technical_gateway.py tests/mcx_desk/test_technical_gateway.py
git commit -m "feat(mcx): add multi-timeframe TechnicalGateway with VWAP/EMA/ADX/Supertrend"
```

---

### Task 6: News Fetcher & Gemini LLM Gateway

**Files:**
- Create: `strategy/mcx_desk/news_fetcher.py`
- Create: `strategy/mcx_desk/llm_gateway.py`
- Test: `tests/mcx_desk/test_llm_gateway.py`

**Interfaces:**
- Consumes: `requests`, `xml.etree.ElementTree`, `google.genai`, `strategy.mcx_desk.models.GatewayVerdict`
- Produces:
  - `NewsFetcher.fetch_headlines(symbol: str, now_ist: datetime, limit: int = 8) -> list[str]`
  - `LlmGateway(api_key: str, model: str, cache_ttl_seconds: int = 1800, max_calls_per_day: int = 60, client: Any = None)`
  - `LlmGateway.evaluate(symbol: str, tech_direction: Direction, context: dict, headlines: list[str], now_ist: datetime, atr_move_trigger: float = 0.0) -> GatewayVerdict`
  - `LlmGateway.invalidate_cache(symbol: str) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_llm_gateway.py
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock
from strategy.mcx_desk.llm_gateway import LlmGateway

IST = ZoneInfo("Asia/Kolkata")


def test_llm_gateway_parses_json_caches_and_fails_safe():
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = '{"direction":"BULLISH","conviction":"HIGH","veto":false,"veto_reason":null,"horizon_view":"INTRADAY","rationale":"OPEC cut"}'
    mock_client.models.generate_content.return_value = mock_resp

    gw = LlmGateway(api_key="test", model="gemini-2.5-flash", cache_ttl_seconds=1800, max_calls_per_day=2, client=mock_client)
    now = datetime(2026, 11, 29, 18, 0, tzinfo=IST)
    v1 = gw.evaluate("CRUDEOIL", "BULLISH", {"ltp": 6100.0, "atr_15m": 20.0}, ["OPEC+ extends cuts"], now)
    assert v1.direction == "BULLISH"
    assert v1.conviction == "HIGH"
    assert v1.veto is False

    # Cache hit within TTL and small move -> no second API call
    v2 = gw.evaluate("CRUDEOIL", "BULLISH", {"ltp": 6105.0, "atr_15m": 20.0}, ["OPEC+ extends cuts"], now + timedelta(minutes=5))
    assert mock_client.models.generate_content.call_count == 1
    assert v2.direction == "BULLISH"

    # Exception fails safe to NEUTRAL without raising
    mock_client.models.generate_content.side_effect = TimeoutError("API timeout")
    gw.invalidate_cache("CRUDEOIL")
    v3 = gw.evaluate("CRUDEOIL", "BULLISH", {"ltp": 6105.0, "atr_15m": 20.0}, [], now + timedelta(minutes=6))
    assert v3.direction == "NEUTRAL"
    assert v3.veto is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_llm_gateway.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `news_fetcher.py` and `llm_gateway.py`**

`news_fetcher.py` parses configured RSS XML feeds with `requests.get(..., timeout=5)`, filters by commodity keywords & 24h age, and strips control chars. `llm_gateway.py` wraps headlines inside `<UNTRUSTED_HEADLINES>...</UNTRUSTED_HEADLINES>` delimiters, enforces `response_schema`, caches per symbol with price-move (`> 1 * atr_15m`) invalidation, enforces `max_calls_per_day`, and returns `NEUTRAL` (`veto=False`) on any error.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_llm_gateway.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/news_fetcher.py strategy/mcx_desk/llm_gateway.py tests/mcx_desk/test_llm_gateway.py
git commit -m "feat(mcx): add RSS news fetcher and fail-safe Gemini LLM gateway"
```

---

### Task 7: Consensus Engine & Verdict Logger

**Files:**
- Create: `strategy/mcx_desk/consensus.py`
- Test: `tests/mcx_desk/test_consensus.py`

**Interfaces:**
- Consumes: `strategy.mcx_desk.models.*`
- Produces:
  - `ConsensusEngine(min_tech_confidence=0.65, min_llm_conviction="MEDIUM", llm_can_downgrade_horizon=True)`
  - `ConsensusEngine.evaluate(symbol: str, bucket: str, tech: GatewayVerdict, llm: GatewayVerdict, now: datetime, blackout_active: bool = False, iv_ok: bool = True, shadow_verdicts: list[GatewayVerdict] | None = None) -> tuple[ConsensusSignal | None, str]`
  - `log_verdict_csv(path: Path, symbol: str, tech: GatewayVerdict, llm: GatewayVerdict, status: str, reason: str, iv_pct: float | None, blackout: bool) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_consensus.py
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from strategy.mcx_desk.models import GatewayVerdict
from strategy.mcx_desk.consensus import ConsensusEngine

IST = ZoneInfo("Asia/Kolkata")


def _v(name, direction, horizon="INTRADAY", conf=0.8, conv=None, veto=False):
    now = datetime(2026, 11, 29, 18, 0, tzinfo=IST)
    return GatewayVerdict(name, direction, horizon, conf, conv, veto, "reason" if veto else None, "ok", now, now + timedelta(minutes=15), "h")


def test_consensus_direction_veto_and_downgrade():
    eng = ConsensusEngine()
    now = datetime(2026, 11, 29, 18, 5, tzinfo=IST)

    sig, reason = eng.evaluate("CRUDEOIL", "ENERGY", _v("technical", "BULLISH", "POSITIONAL", 0.8), _v("llm_gemini", "BULLISH", "INTRADAY", 0.0, "HIGH", False), now)
    assert sig is not None and reason == "PASS"
    assert sig.horizon == "INTRADAY"  # downgraded from POSITIONAL when llm_can_downgrade_horizon=True

    sig2, reason2 = eng.evaluate("CRUDEOIL", "ENERGY", _v("technical", "BULLISH"), _v("llm_gemini", "BULLISH", conv="HIGH", veto=True), now)
    assert sig2 is None and reason2 == "LLM_VETO"

    sig3, reason3 = eng.evaluate("CRUDEOIL", "ENERGY", _v("technical", "BULLISH"), _v("llm_gemini", "BEARISH", conv="HIGH"), now)
    assert sig3 is None and reason3 == "DIRECTION_MISMATCH"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_consensus.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/consensus.py`**

Implement `ConsensusEngine.evaluate` checking blackout, IV filter, expiry, `NEUTRAL`, technical confidence, direction match, conviction (`CONVICTION_ORDER`), and veto, plus `log_verdict_csv`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_consensus.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/consensus.py tests/mcx_desk/test_consensus.py
git commit -m "feat(mcx): add ConsensusEngine with horizon-from-technical and verdict CSV logging"
```

---

### Task 8: Option Selector & Hybrid Execution

**Files:**
- Create: `strategy/mcx_desk/execution.py`
- Test: `tests/mcx_desk/test_execution.py`

**Interfaces:**
- Consumes: `strategy.mcx_desk.models.*`, `strategy.mcx_desk.pricing.*`, `strategy.mcx_desk.config.*`
- Produces:
  - `round_to_tick(price: float, tick_size: float) -> float`
  - `select_spread_legs(chain: list[dict], signal: ConsensusSignal, futures_price: float, dte: int, iv: float, atr_daily: float, spec: CommoditySpec, cfg: McxDeskConfig) -> tuple[dict, dict | None, float, float] | None`
  - `McxExecutor(order_manager: Any, paper_mode: bool = True)`
  - `McxExecutor.enter_position(...) -> McxPosition | None` (hedge-first + rollback on short failure; no `MARKET` escalation)
  - `McxExecutor.exit_position(pos: McxPosition, quotes: dict[str, dict], reason: str) -> McxPosition` (short-first closeout)

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_execution.py
from unittest.mock import MagicMock
from strategy.mcx_desk.execution import round_to_tick, McxExecutor
from strategy.mcx_desk.models import TradeLeg, McxPosition


def test_round_to_tick_and_short_first_exit():
    assert round_to_tick(123.47, 0.05) == 123.45
    om = MagicMock()
    om.place_limit_with_retries.side_effect = [
        {"order_id": "EXIT_SHORT", "fill_price": 40.0},
        {"order_id": "EXIT_HEDGE", "fill_price": 10.0},
    ]
    ex = McxExecutor(order_manager=om, paper_mode=False)
    pos = McxPosition(
        position_id="P1", symbol="CRUDEOIL", bucket="ENERGY", direction="BULLISH",
        horizon="POSITIONAL", product="NRML", underlying_future="CRUDEOIL26DECFUT",
        expiry_date="2026-12-15", entry_time="2026-11-29T18:00:00+05:30",
        net_credit=60.0, spread_width=200.0,
        short_leg=TradeLeg("CRUDEOIL26DEC5800PE", "MCX", "SELL", "PE", 5800.0, 1, 100, 90.0, 0.05),
        hedge_leg=TradeLeg("CRUDEOIL26DEC5600PE", "MCX", "BUY", "PE", 5600.0, 1, 100, 30.0, 0.05),
        stop_price_credit=90.0, target_price_credit=21.0, invalidation_level=5900.0,
    )
    quotes = {
        "CRUDEOIL26DEC5800PE": {"bid": 39.5, "ask": 40.5},
        "CRUDEOIL26DEC5600PE": {"bid": 9.8, "ask": 10.2},
    }
    closed = ex.exit_position(pos, quotes, "TARGET")
    assert closed.status == "CLOSED"
    # Verify short leg was closed FIRST
    first_call_symbol = om.place_limit_with_retries.call_args_list[0].kwargs["tradingsymbol"]
    assert first_call_symbol == "CRUDEOIL26DEC5800PE"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_execution.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/execution.py`**

Implement `round_to_tick`, `select_spread_legs` (enforcing `bid_ask_spread <= max_spread_pct`, `credit/width` in `[0.25, 0.35]`, and cost gate), `McxExecutor.enter_position` (hedge-first with rollback, pessimistic paper fills at bid/ask), and `McxExecutor.exit_position` (short-first closeout).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_execution.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/execution.py tests/mcx_desk/test_execution.py
git commit -m "feat(mcx): add option selector, hedge-first entry, and short-first spread exit"
```

---

### Task 9: Risk Engine & Exit Lifecycle

**Files:**
- Create: `strategy/mcx_desk/risk.py`
- Test: `tests/mcx_desk/test_risk.py`

**Interfaces:**
- Consumes: `strategy.mcx_desk.models.*`, `strategy.mcx_desk.config.McxDeskConfig`
- Produces:
  - `RiskManager(cfg: McxDeskConfig)`
  - `RiskManager.calculate_lots(symbol: str, stop_loss_per_lot: float) -> int`
  - `RiskManager.can_enter(symbol: str, bucket: str, horizon: str, now_ist: datetime, open_positions: list[McxPosition], daily_mtm: float, weekly_mtm: float, trades_today: int, consecutive_losses: int) -> tuple[bool, str]`
  - `RiskManager.evaluate_exit(pos: McxPosition, current_spread_cost: float, underlying_ltp: float, dte: int, now_ist: datetime, blackout_flatten: bool = False, thesis_flipped: bool = False) -> str | None`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_risk.py
from datetime import datetime
from zoneinfo import ZoneInfo
from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.models import McxPosition, TradeLeg
from strategy.mcx_desk.risk import RiskManager

IST = ZoneInfo("Asia/Kolkata")


def test_risk_sizing_bucket_and_intraday_eod_exit():
    cfg = load_config()
    rm = RiskManager(cfg)
    assert rm.calculate_lots("CRUDEOIL", 4000.0) == 1
    assert rm.calculate_lots("CRUDEOIL", 6000.0) == 0  # exceeds 5000 per-trade cap

    pos = McxPosition(
        position_id="P1", symbol="CRUDEOIL", bucket="ENERGY", direction="BULLISH",
        horizon="INTRADAY", product="MIS", underlying_future="CRUDEOIL26DECFUT",
        expiry_date="2026-12-15", entry_time="2026-11-29T18:00:00+05:30",
        net_credit=60.0, spread_width=200.0,
        short_leg=TradeLeg("S", "MCX", "SELL", "PE", 5800.0, 1, 100, 90.0, 0.05),
        hedge_leg=TradeLeg("H", "MCX", "BUY", "PE", 5600.0, 1, 100, 30.0, 0.05),
        stop_price_credit=120.0, target_price_credit=15.0, invalidation_level=5900.0,
    )
    # Same bucket blocked
    ok, reason = rm.can_enter("NATURALGAS", "ENERGY", "INTRADAY", datetime(2026, 11, 29, 19, 0, tzinfo=IST), [pos], 0.0, 0.0, 1, 0)
    assert ok is False and reason == "BUCKET_OCCUPIED"
    # 23:00 IST triggers EOD_FLATTEN
    assert rm.evaluate_exit(pos, 50.0, 6000.0, 5, datetime(2026, 11, 29, 23, 0, tzinfo=IST)) == "EOD_FLATTEN"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_risk.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/risk.py`**

Implement `calculate_lots`, `can_enter` (daily/weekly loss caps, consecutive losses, max trades/day, cooldown, bucket limit, entry window), and `evaluate_exit` (underlying invalidation, credit stop, `+10%` lock trail at `+30%` decay, target, `23:00 IST` EOD flatten, `1 DTE` expiry guard, blackout flatten, thesis-loss exit).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_risk.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/risk.py tests/mcx_desk/test_risk.py
git commit -m "feat(mcx): add RiskManager with bucket limits, sizing, and exit lifecycle"
```

---

### Task 10: Heartbeat Watchdog Process

**Files:**
- Create: `strategy/mcx_desk/watchdog.py`
- Test: `tests/mcx_desk/test_watchdog.py`

**Interfaces:**
- Consumes: `json`, `pathlib.Path`, `datetime`
- Produces:
  - `write_heartbeat(path: Path, now_ist: datetime) -> None`
  - `check_heartbeat_stale(path: Path, now_ist: datetime, stale_seconds: int) -> bool`
  - `run_watchdog_once(heartbeat_path: Path, stale_seconds: int, on_stale_fn: Callable[[], None], now_ist: datetime) -> bool`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_watchdog.py
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from strategy.mcx_desk.watchdog import write_heartbeat, run_watchdog_once

IST = ZoneInfo("Asia/Kolkata")


def test_watchdog_triggers_only_when_stale(tmp_path):
    hb = tmp_path / "hb.json"
    now = datetime(2026, 11, 29, 19, 0, tzinfo=IST)
    write_heartbeat(hb, now)
    triggered = []
    assert run_watchdog_once(hb, 60, lambda: triggered.append(True), now + timedelta(seconds=30)) is False
    assert triggered == []
    assert run_watchdog_once(hb, 60, lambda: triggered.append(True), now + timedelta(seconds=65)) is True
    assert triggered == [True]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_watchdog.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/watchdog.py`**

Atomic heartbeat write and staleness check + `run_watchdog_once`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/mcx_desk/test_watchdog.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/watchdog.py tests/mcx_desk/test_watchdog.py
git commit -m "feat(mcx): add heartbeat monitor and watchdog trigger"
```

---

### Task 11: Desk Orchestrator, CLI Entrypoint & Smoke Tests

**Files:**
- Create: `strategy/mcx_desk/desk.py`
- Create: `scripts/run_mcx_desk.py`
- Test: `tests/mcx_desk/test_desk_cli.py`

**Interfaces:**
- Consumes: all `strategy.mcx_desk.*` modules, `kite.auth`, `strategy.holidays`, `strategy.ledger.append_trade_ledger`, `notifications`
- Produces:
  - `McxDirectionalDesk(cfg: McxDeskConfig, paper_mode: bool = True, kite: Any = None)`
  - `McxDirectionalDesk.run_once(now_ist: datetime | None = None) -> dict`
  - CLI: `python scripts/run_mcx_desk.py [--paper|--live] [--once|--loop] [--watchdog]`

- [ ] **Step 1: Write the failing test**

```python
# tests/mcx_desk/test_desk_cli.py
from datetime import datetime
from zoneinfo import ZoneInfo
from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.desk import McxDirectionalDesk

IST = ZoneInfo("Asia/Kolkata")


def test_desk_off_market_skips_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("MCX_WATCHLIST", "CRUDEOIL")
    cfg = load_config()
    desk = McxDirectionalDesk(cfg, paper_mode=True, kite=None, state_path=tmp_path / "paper.json")
    # Sunday 12:00 IST -> MCX closed, zero Kite hits
    res = desk.run_once(now_ist=datetime(2026, 11, 29, 12, 0, tzinfo=IST))
    assert res["status"] == "OFF_MARKET"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/mcx_desk/test_desk_cli.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `strategy/mcx_desk/desk.py` and `scripts/run_mcx_desk.py`**

Wire MCX market-hours guard, atomic `.tmp` state load/save, Technical -> IV -> Gemini -> Consensus -> Risk -> Execution -> Watchdog heartbeat -> Ledger & Telegram alerts, plus CLI flags (`--paper`/`--live`, `--once`/`--loop`, `--watchdog`).

- [ ] **Step 4: Run full `tests/mcx_desk/` suite & CLI smoke test**

Run: `pytest tests/mcx_desk/ -v`
Expected: ALL PASS

Run: `python scripts/run_mcx_desk.py --paper --once`
Expected: Exits cleanly with code 0 (`OFF_MARKET` when outside MCX hours)

- [ ] **Step 5: Commit**

```bash
git add strategy/mcx_desk/desk.py scripts/run_mcx_desk.py tests/mcx_desk/test_desk_cli.py
git commit -m "feat(mcx): add McxDirectionalDesk orchestrator and CLI runner"
```
