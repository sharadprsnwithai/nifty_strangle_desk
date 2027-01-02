# NIFTY 50 Monthly RSI Iron Condor & Spread Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the reusable `strategy/nifty_monthly_rsi/` core package and multi-parquet historical backtest CLI (`scripts/backtest_nifty_monthly_rsi.py`) implementing the NIFTY 50 monthly RSI(14) 1:1 Iron Condor & Directional Credit Spread strategy with `E+1` fresh-month entry, intraday breakeven recentering, `trading_dte < 5` early roll to next monthly expiry, and `T-1` `15:10 IST` exit.

**Architecture:** Clean layered package under `strategy/nifty_monthly_rsi/` separating validated frozen specs (`specs.py`), lossless dataclasses & `OptionPriceProvider` Protocol (`models.py`), pure calendar/RSI/solver/state-machine functions (`signals.py`), pluggable pricing (`pricing.py` with `SkewBlack76PriceProvider` and `HybridParquetPriceProvider` for `final_merged_output.parquet`), and deterministic 5m simulation + NSE statutory costs + defined-risk Zerodha margin/ROI reporting (`backtest.py` + CLI). Zero Kite/broker coupling in Phase 1 so Phase 2 live/paper execution reuses `specs.py`, `models.py`, and `signals.py` verbatim.

**Tech Stack:** Python 3.12 (`>= 3.10`), `numpy`, `pandas`, `scipy`, `pyarrow`, `tabulate`, `pytest`, `ruff`, `mypy`, existing `strategy.holidays`, `strategy.indicators`, `strategy.options_model`, and `strategy.costs`.

**Spec:** [docs/superpowers/specs/2027-01-02-nifty-monthly-rsi-condor-design.md](file:///d:/code/sharads_intraday_option_selling_desk/docs/superpowers/specs/2027-01-02-nifty-monthly-rsi-condor-design.md)

## Global Constraints

* Python `>= 3.10`, zero new third-party dependencies beyond existing `pyproject.toml` (`numpy`, `pandas`, `scipy`, `pyarrow`, `tabulate`, `pytest`).
* Follow `python-solid-architecture`: frozen validated config dataclasses, lossless `.from_dict()`/`.to_dict()` models preserving `extra`, `typing.Protocol` boundaries, unified symmetric CE/PE helpers, narrow exception tuples (`(OSError, ValueError, KeyError, TypeError)`).
* NIFTY strike grid `50.0`, default lot size `65`, freeze qty `1755`, historical NSE monthly expiry schedule: last Thursday through `2025-08-28`, last Tuesday from `2025-09-01`, shifted backward on NSE holidays (`strategy.holidays.is_trading_holiday` and actual dataset trading calendar in historical backtests).
* Provisional `10:00 AM` Wilder RSI(14) appends current spot to prior completed daily closes (`NEUTRAL`: `40.0 <= rsi <= 60.0`; `BULL`: `rsi > 60.0`; `BEAR`: `rsi < 40.0`).
* Fresh entry on `E+1` at `10:00 AM` (stay flat on expiry day `E` where `trading_dte == 0`), mandatory exit on `T-1` (`trading_dte <= 1`) at `15:10 IST`, early roll to next monthly expiry whenever any RSI regime flip or breakeven breach occurs with `trading_dte < 5` (`<= 4`), max `1` intraday breakeven recenter per trading day.
* Exact NSE costs via `strategy.costs.calculate_trade_costs` (short legs) and `calculate_long_option_costs` (long legs).
* Defined-risk Zerodha-calibrated margin: `0.93 * (max(W_call, W_put) * qty) + 0.02 * n_short_legs * (spot * qty)`.
* Mandatory gates per task & before completion: `uv run --no-sync python -m ruff check --force-exclude --no-cache`, `uv run --no-sync python -m mypy .`, `uv run --no-sync python -m pytest -q`.
* IMPORTANT: The working tree has pre-existing uncommitted edits on `nifty_180_buyer` and `docker-compose.yml` — stage and commit ONLY explicit `nifty_monthly_rsi` files (`git add <explicit paths>` + `git commit ... -- <explicit paths>`).

---

### File Map

* `strategy/nifty_monthly_rsi/__init__.py` — Public package exports.
* `strategy/nifty_monthly_rsi/specs.py` — `NiftyMonthlyRsiConfig` + NIFTY constants.
* `strategy/nifty_monthly_rsi/models.py` — `PriceQuote`, `OptionPriceProvider` Protocol, and lossless dataclasses (`OptionLeg`, `MonthlyPositionState`, `TransitionRecord`, `BacktestSummary`).
* `strategy/nifty_monthly_rsi/signals.py` — Monthly expiry & `trading_dte` calendar (`monthly_expiry_for_ym`, `resolve_monthly_expiry`, `next_monthly_expiry`, `count_trading_days_to_expiry`), provisional 10 AM RSI(14), symmetric 1:1 Iron Condor & fresh spread solvers, `ActionIntent`, `evaluate_t_minus_1_exit`, `evaluate_daily_10am_action`, `evaluate_intraday_breakeven_action`.
* `strategy/nifty_monthly_rsi/pricing.py` — Re-exports `PriceQuote` & `OptionPriceProvider`, plus `black_76_delta`, `skewed_iv`, `SkewBlack76PriceProvider`, `MonthlyParquetChain`, `load_monthly_chain_from_fmo`, `HybridParquetPriceProvider`.
* `strategy/nifty_monthly_rsi/backtest.py` — Defined-risk margin estimator, daily close warmup loader, 5m multi-month simulator (`run_monthly_rsi_backtest`), monthly ROI table builder.
* `scripts/backtest_nifty_monthly_rsi.py` — Multi-parquet CLI runner supporting `data/nifty_vix_5m.parquet` and `final_merged_output.parquet`, plus slippage & skew sensitivity output.
* `tests/test_nifty_monthly_rsi_specs_and_models.py` — Config & lossless state model tests.
* `tests/test_nifty_monthly_rsi_signals.py` — Calendar, provisional RSI, 1:1 solver, and full state-machine transition tests.
* `tests/test_nifty_monthly_rsi_pricing.py` — Delta, skew IV, Black-76 provider, 1:1 solver integration, and hybrid parquet chain tests.
* `tests/test_nifty_monthly_rsi_backtest.py` — Multi-month synthetic simulation, partial conversion P&L conservation, surviving spread BE re-anchor, overnight gap-through breakeven, `dte < 5` early roll protection across `T-1`, margin, and ROI tests.
* `tests/test_nifty_monthly_rsi_cli.py` — CLI parser and end-to-end execution smoke tests.

---

### Task 1: Config Specs, Pricing Protocol & Lossless State Models (`specs.py` & `models.py`)

**Files:**
- Create: `strategy/nifty_monthly_rsi/__init__.py`
- Create: `strategy/nifty_monthly_rsi/specs.py`
- Create: `strategy/nifty_monthly_rsi/models.py`
- Test: `tests/test_nifty_monthly_rsi_specs_and_models.py`

**Interfaces:**
- Consumes: stdlib (`dataclasses`, `datetime`, `math`, `typing`).
- Produces:
  - `strategy/nifty_monthly_rsi/specs.py`: `STRIKE_STEP`, `DEFAULT_LOT_SIZE`, `FREEZE_QTY`, `LAST_THURSDAY_EXPIRY`, `NiftyMonthlyRsiConfig`
  - `strategy/nifty_monthly_rsi/models.py`: `PriceQuote`, `OptionPriceProvider`, `OptionLeg`, `MonthlyPositionState`, `TransitionRecord`, `BacktestSummary`

- [ ] **Step 1: Write the failing test**

Create `tests/test_nifty_monthly_rsi_specs_and_models.py`:

```python
"""Unit tests for NIFTY monthly RSI specs and lossless dataclass models."""
from __future__ import annotations

from datetime import time

import pytest

from strategy.nifty_monthly_rsi.models import (
    BacktestSummary,
    MonthlyPositionState,
    OptionLeg,
    PriceQuote,
    TransitionRecord,
)
from strategy.nifty_monthly_rsi.specs import (
    DEFAULT_LOT_SIZE,
    STRIKE_STEP,
    NiftyMonthlyRsiConfig,
)


def test_config_defaults_and_validation() -> None:
    cfg = NiftyMonthlyRsiConfig()
    assert cfg.rsi_period == 14
    assert cfg.rsi_low == 40.0
    assert cfg.rsi_high == 60.0
    assert cfg.target_delta == 0.28
    assert cfg.fresh_spread_width == 400.0
    assert cfg.early_roll_dte == 5
    assert cfg.t_minus_1_exit_time == time(15, 10)
    assert cfg.check_time == time(10, 0)
    assert cfg.lot_size == DEFAULT_LOT_SIZE
    assert cfg.strike_step == STRIKE_STEP
    assert cfg.quantity == 650

    with pytest.raises(ValueError, match="rsi_low"):
        NiftyMonthlyRsiConfig(rsi_low=60.0, rsi_high=40.0)
    with pytest.raises(ValueError, match="target_delta"):
        NiftyMonthlyRsiConfig(target_delta=0.60)
    with pytest.raises(ValueError, match="wing_width"):
        NiftyMonthlyRsiConfig(min_wing_width=500.0, max_wing_width=400.0)
    with pytest.raises(ValueError, match="early_roll_dte"):
        NiftyMonthlyRsiConfig(early_roll_dte=1)


def test_option_leg_and_position_state_lossless_round_trip() -> None:
    q = PriceQuote(price=145.5, source="REAL_CHAIN")
    assert q.price == 145.5 and q.source == "REAL_CHAIN"

    raw = {
        "structure": "IRON_CONDOR",
        "expiry": "2026-01-27",
        "entry_time": "2026-01-01T10:00:00",
        "entry_spot": 25000.0,
        "lots": 10,
        "lot_size": 65,
        "net_credit": 260.0,
        "wing_width": 500.0,
        "upper_be": 25660.0,
        "lower_be": 24340.0,
        "recenter_date": "2026-01-05",
        "recenter_count_today": 1,
        "legs": [
            {
                "side": "SELL",
                "opt_type": "CE",
                "strike": 25400.0,
                "expiry": "2026-01-27",
                "entry_price": 180.0,
                "entry_source": "SKEW_B76",
                "custom_leg_tag": "preserve_me",
            },
            {
                "side": "BUY",
                "opt_type": "CE",
                "strike": 25900.0,
                "expiry": "2026-01-27",
                "entry_price": 50.0,
                "entry_source": "REAL_CHAIN",
            },
        ],
        "unknown_broker_meta": {"foo": 42},
    }
    state = MonthlyPositionState.from_dict(raw)
    assert state.structure == "IRON_CONDOR"
    assert len(state.legs) == 2
    assert isinstance(state.legs[0], OptionLeg)
    assert state.legs[0].extra == {"custom_leg_tag": "preserve_me"}
    assert state.extra == {"unknown_broker_meta": {"foo": 42}}

    dumped = state.to_dict()
    assert dumped["unknown_broker_meta"] == {"foo": 42}
    assert dumped["legs"][0]["custom_leg_tag"] == "preserve_me"
    assert dumped["upper_be"] == 25660.0
    assert dumped["recenter_count_today"] == 1


def test_transition_record_and_summary_round_trip() -> None:
    rec = TransitionRecord(
        timestamp="2026-01-12T10:00:00",
        trade_date="2026-01-12",
        action="CONVERT_TO_BULL_PUT",
        from_structure="IRON_CONDOR",
        to_structure="BULL_PUT",
        expiry="2026-01-27",
        spot=25420.0,
        rsi=62.3,
        trading_dte=10,
        closed_legs=2,
        gross_pnl=-15000.0,
        taxes=650.0,
        slippage=1300.0,
        net_pnl=-16950.0,
        real_quote_legs=1,
        total_priced_legs=2,
        reason="DAILY_RSI_ABOVE_60",
    )
    as_dict = rec.to_dict()
    restored = TransitionRecord.from_dict(as_dict)
    assert restored == rec

    summ = BacktestSummary(
        start_date="2026-01-01",
        end_date="2026-01-27",
        months=1,
        total_transitions=2,
        closing_events=1,
        early_rolls=0,
        breakeven_recenters=0,
        rsi_conversions=0,
        win_months=1,
        gross_pnl=50000.0,
        total_taxes=1200.0,
        total_slippage=2600.0,
        total_costs=3800.0,
        net_pnl=46200.0,
        end_mtm_equity=46200.0,
        profit_factor=99.99,
        max_drawdown=12000.0,
        ann_sharpe=2.1,
        peak_margin=1050000.0,
        safe_capital=1074000.0,
        real_quote_pct=45.0,
        worst_day=-8000.0,
        best_day=15000.0,
    )
    assert summ.to_dict()["end_mtm_equity"] == 46200.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_specs_and_models.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'strategy.nifty_monthly_rsi'`)

- [ ] **Step 3: Write minimal implementation**

Create `strategy/nifty_monthly_rsi/specs.py`:

```python
"""Immutable specifications and validated configuration for NIFTY 50 Monthly RSI strategy."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
import math

STRIKE_STEP: float = 50.0
DEFAULT_LOT_SIZE: int = 65
FREEZE_QTY: int = 1755
LAST_THURSDAY_EXPIRY: date = date(2025, 8, 28)


@dataclass(frozen=True)
class NiftyMonthlyRsiConfig:
    """Validated parameters for the NIFTY 50 monthly RSI Iron Condor & Spread strategy."""

    lots: int = 10
    lot_size: int = DEFAULT_LOT_SIZE
    strike_step: float = STRIKE_STEP
    rsi_period: int = 14
    rsi_low: float = 40.0
    rsi_high: float = 60.0
    target_delta: float = 0.28
    fallback_otm_pct: float = 0.0125
    target_rr: float = 1.0
    min_wing_width: float = 100.0
    max_wing_width: float = 2000.0
    min_wing_price: float = 1.0
    fresh_spread_width: float = 400.0
    early_roll_dte: int = 5
    check_time: time = time(10, 0)
    t_minus_1_exit_time: time = time(15, 10)
    max_daily_recenters: int = 1
    slippage_per_share: float = 0.50
    risk_free_rate: float = 0.065
    default_iv: float = 0.13
    put_skew: float = 1.5
    call_skew: float = 0.5

    def __post_init__(self) -> None:
        if self.lots <= 0 or self.lot_size <= 0:
            raise ValueError("lots and lot_size must be positive")
        if self.strike_step <= 0:
            raise ValueError("strike_step must be positive")
        if self.rsi_period < 2:
            raise ValueError("rsi_period must be >= 2")
        if not (0.0 < self.rsi_low < self.rsi_high < 100.0):
            raise ValueError("rsi_low must be strictly less than rsi_high within (0, 100)")
        if not (0.05 <= self.target_delta <= 0.45):
            raise ValueError("target_delta must be in [0.05, 0.45]")
        if self.target_rr <= 0:
            raise ValueError("target_rr must be positive")
        if self.min_wing_width <= 0 or self.max_wing_width < self.min_wing_width:
            raise ValueError("max_wing_width must be >= min_wing_width > 0")
        if self.fresh_spread_width <= 0 or (self.fresh_spread_width % self.strike_step) != 0:
            raise ValueError("fresh_spread_width must be a positive multiple of strike_step")
        if self.early_roll_dte < 2:
            raise ValueError("early_roll_dte must be >= 2 (must exceed T-1 exit day)")
        if self.max_daily_recenters < 0:
            raise ValueError("max_daily_recenters must be >= 0")
        if self.slippage_per_share < 0 or not math.isfinite(self.slippage_per_share):
            raise ValueError("slippage_per_share must be finite and non-negative")
        if self.default_iv <= 0 or not math.isfinite(self.default_iv):
            raise ValueError("default_iv must be finite and positive")
        if self.put_skew < 0 or self.call_skew < 0:
            raise ValueError("put_skew and call_skew must be non-negative")

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size
```

Create `strategy/nifty_monthly_rsi/models.py`:

```python
"""Lossless typed state, quote, protocol, and ledger models for NIFTY 50 Monthly RSI strategy."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, Optional, Protocol, Tuple

_LEG_KEYS = frozenset({"side", "opt_type", "strike", "expiry", "entry_price", "entry_source", "symbol"})
_STATE_KEYS = frozenset({
    "structure",
    "expiry",
    "entry_time",
    "entry_spot",
    "lots",
    "lot_size",
    "net_credit",
    "wing_width",
    "upper_be",
    "lower_be",
    "recenter_date",
    "recenter_count_today",
    "legs",
})
_TRANSITION_KEYS = frozenset({
    "timestamp",
    "trade_date",
    "action",
    "from_structure",
    "to_structure",
    "expiry",
    "spot",
    "rsi",
    "trading_dte",
    "closed_legs",
    "gross_pnl",
    "taxes",
    "slippage",
    "net_pnl",
    "real_quote_legs",
    "total_priced_legs",
    "reason",
})


def _opt_float(val: Any) -> Optional[float]:
    return float(val) if val is not None else None


@dataclass(frozen=True)
class PriceQuote:
    """Single option price quote tagged with its pricing provenance."""

    price: float
    source: str  # "REAL_CHAIN" or "SKEW_B76"


class OptionPriceProvider(Protocol):
    """Protocol decoupling strategy strike selection and MTM pricing from data sources."""

    def quote(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> PriceQuote: ...

    def delta(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> float: ...


@dataclass(frozen=True)
class OptionLeg:
    """Single option leg inside an Iron Condor or Directional Credit Spread."""

    side: str  # "SELL" or "BUY"
    opt_type: str  # "CE" or "PE"
    strike: float
    expiry: str  # ISO YYYY-MM-DD
    entry_price: float
    entry_source: str = "SKEW_B76"
    symbol: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptionLeg":
        raw_sym = data.get("symbol")
        return cls(
            side=str(data["side"]).upper(),
            opt_type=str(data["opt_type"]).upper(),
            strike=float(data["strike"]),
            expiry=str(data["expiry"]),
            entry_price=float(data["entry_price"]),
            entry_source=str(data.get("entry_source") or "SKEW_B76"),
            symbol=str(raw_sym) if raw_sym is not None else None,
            extra={k: v for k, v in data.items() if k not in _LEG_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra)
        payload.update({
            "side": self.side,
            "opt_type": self.opt_type,
            "strike": self.strike,
            "expiry": self.expiry,
            "entry_price": self.entry_price,
            "entry_source": self.entry_source,
            "symbol": self.symbol,
        })
        return payload


@dataclass
class MonthlyPositionState:
    """Lossless positional state across monthly cycles and intraday adjustments."""

    structure: str = "FLAT"  # "FLAT" | "IRON_CONDOR" | "BULL_PUT" | "BEAR_CALL"
    expiry: Optional[str] = None
    entry_time: Optional[str] = None
    entry_spot: float = 0.0
    lots: int = 0
    lot_size: int = 65
    net_credit: float = 0.0
    wing_width: float = 0.0
    upper_be: Optional[float] = None
    lower_be: Optional[float] = None
    recenter_date: Optional[str] = None
    recenter_count_today: int = 0
    legs: Tuple[OptionLeg, ...] = ()
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.structure != "FLAT" and len(self.legs) > 0

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size

    @property
    def short_leg_count(self) -> int:
        return sum(1 for leg in self.legs if leg.side == "SELL")

    @classmethod
    def flat(cls, recenter_date: Optional[str] = None, recenter_count_today: int = 0) -> "MonthlyPositionState":
        return cls(
            structure="FLAT",
            recenter_date=recenter_date,
            recenter_count_today=recenter_count_today,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MonthlyPositionState":
        raw_legs = data.get("legs") or []
        legs_tuple = tuple(
            leg if isinstance(leg, OptionLeg) else OptionLeg.from_dict(dict(leg))
            for leg in raw_legs
        )
        raw_exp = data.get("expiry")
        raw_et = data.get("entry_time")
        raw_rd = data.get("recenter_date")
        return cls(
            structure=str(data.get("structure") or "FLAT").upper(),
            expiry=str(raw_exp) if raw_exp is not None else None,
            entry_time=str(raw_et) if raw_et is not None else None,
            entry_spot=float(data.get("entry_spot") or 0.0),
            lots=int(data.get("lots") or 0),
            lot_size=int(data.get("lot_size") or 65),
            net_credit=float(data.get("net_credit") or 0.0),
            wing_width=float(data.get("wing_width") or 0.0),
            upper_be=_opt_float(data.get("upper_be")),
            lower_be=_opt_float(data.get("lower_be")),
            recenter_date=str(raw_rd) if raw_rd is not None else None,
            recenter_count_today=int(data.get("recenter_count_today") or 0),
            legs=legs_tuple,
            extra={k: v for k, v in data.items() if k not in _STATE_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra)
        payload.update({
            "structure": self.structure,
            "expiry": self.expiry,
            "entry_time": self.entry_time,
            "entry_spot": self.entry_spot,
            "lots": self.lots,
            "lot_size": self.lot_size,
            "net_credit": self.net_credit,
            "wing_width": self.wing_width,
            "upper_be": self.upper_be,
            "lower_be": self.lower_be,
            "recenter_date": self.recenter_date,
            "recenter_count_today": self.recenter_count_today,
            "legs": [leg.to_dict() for leg in self.legs],
        })
        return payload


@dataclass(frozen=True)
class TransitionRecord:
    """Single realized state transition / adjustment event in the backtest ledger."""

    timestamp: str
    trade_date: str
    action: str
    from_structure: str
    to_structure: str
    expiry: str
    spot: float
    rsi: float
    trading_dte: int
    closed_legs: int
    gross_pnl: float
    taxes: float
    slippage: float
    net_pnl: float
    real_quote_legs: int
    total_priced_legs: int
    reason: str
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransitionRecord":
        return cls(
            timestamp=str(data["timestamp"]),
            trade_date=str(data["trade_date"]),
            action=str(data["action"]),
            from_structure=str(data["from_structure"]),
            to_structure=str(data["to_structure"]),
            expiry=str(data["expiry"]),
            spot=float(data["spot"]),
            rsi=float(data["rsi"]),
            trading_dte=int(data["trading_dte"]),
            closed_legs=int(data["closed_legs"]),
            gross_pnl=float(data["gross_pnl"]),
            taxes=float(data["taxes"]),
            slippage=float(data["slippage"]),
            net_pnl=float(data["net_pnl"]),
            real_quote_legs=int(data["real_quote_legs"]),
            total_priced_legs=int(data["total_priced_legs"]),
            reason=str(data["reason"]),
            extra={k: v for k, v in data.items() if k not in _TRANSITION_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra)
        payload.update({
            "timestamp": self.timestamp,
            "trade_date": self.trade_date,
            "action": self.action,
            "from_structure": self.from_structure,
            "to_structure": self.to_structure,
            "expiry": self.expiry,
            "spot": self.spot,
            "rsi": self.rsi,
            "trading_dte": self.trading_dte,
            "closed_legs": self.closed_legs,
            "gross_pnl": self.gross_pnl,
            "taxes": self.taxes,
            "slippage": self.slippage,
            "net_pnl": self.net_pnl,
            "real_quote_legs": self.real_quote_legs,
            "total_priced_legs": self.total_priced_legs,
            "reason": self.reason,
        })
        return payload


@dataclass(frozen=True)
class BacktestSummary:
    """Top-level performance and capital summary for a backtest run."""

    start_date: str
    end_date: str
    months: int
    total_transitions: int
    closing_events: int
    early_rolls: int
    breakeven_recenters: int
    rsi_conversions: int
    win_months: int
    gross_pnl: float
    total_taxes: float
    total_slippage: float
    total_costs: float
    net_pnl: float
    end_mtm_equity: float
    profit_factor: float
    max_drawdown: float
    ann_sharpe: float
    peak_margin: float
    safe_capital: float
    real_quote_pct: float
    worst_day: float
    best_day: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "months": self.months,
            "total_transitions": self.total_transitions,
            "closing_events": self.closing_events,
            "early_rolls": self.early_rolls,
            "breakeven_recenters": self.breakeven_recenters,
            "rsi_conversions": self.rsi_conversions,
            "win_months": self.win_months,
            "gross_pnl": self.gross_pnl,
            "total_taxes": self.total_taxes,
            "total_slippage": self.total_slippage,
            "total_costs": self.total_costs,
            "net_pnl": self.net_pnl,
            "end_mtm_equity": self.end_mtm_equity,
            "profit_factor": self.profit_factor,
            "max_drawdown": self.max_drawdown,
            "ann_sharpe": self.ann_sharpe,
            "peak_margin": self.peak_margin,
            "safe_capital": self.safe_capital,
            "real_quote_pct": self.real_quote_pct,
            "worst_day": self.worst_day,
            "best_day": self.best_day,
        }
```

Create `strategy/nifty_monthly_rsi/__init__.py`:

```python
"""NIFTY 50 Monthly RSI(14) 1:1 Iron Condor & Directional Credit Spread package."""
from strategy.nifty_monthly_rsi.models import (
    BacktestSummary,
    MonthlyPositionState,
    OptionLeg,
    OptionPriceProvider,
    PriceQuote,
    TransitionRecord,
)
from strategy.nifty_monthly_rsi.specs import (
    DEFAULT_LOT_SIZE,
    FREEZE_QTY,
    LAST_THURSDAY_EXPIRY,
    STRIKE_STEP,
    NiftyMonthlyRsiConfig,
)

__all__ = [
    "BacktestSummary",
    "DEFAULT_LOT_SIZE",
    "FREEZE_QTY",
    "LAST_THURSDAY_EXPIRY",
    "MonthlyPositionState",
    "NiftyMonthlyRsiConfig",
    "OptionLeg",
    "OptionPriceProvider",
    "PriceQuote",
    "STRIKE_STEP",
    "TransitionRecord",
]
```

- [ ] **Step 4: Run test & static gates**

Run:
```powershell
uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_specs_and_models.py -v
uv run --no-sync python -m ruff check --force-exclude --no-cache strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_specs_and_models.py
uv run --no-sync python -m mypy strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_specs_and_models.py
```
Expected: All tests PASS, 0 ruff errors, 0 mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add strategy/nifty_monthly_rsi/__init__.py strategy/nifty_monthly_rsi/specs.py strategy/nifty_monthly_rsi/models.py tests/test_nifty_monthly_rsi_specs_and_models.py
git commit -m "feat(nifty-monthly-rsi): add validated specs, pricing protocol, and lossless state models" -- strategy/nifty_monthly_rsi/__init__.py strategy/nifty_monthly_rsi/specs.py strategy/nifty_monthly_rsi/models.py tests/test_nifty_monthly_rsi_specs_and_models.py
```

---

### Task 2: Monthly Calendar, Provisional 10 AM RSI(14), 1:1 Solver & Pure State Machine (`signals.py`)

**Files:**
- Create: `strategy/nifty_monthly_rsi/signals.py`
- Test: `tests/test_nifty_monthly_rsi_signals.py`

**Interfaces:**
- Consumes: `specs.NiftyMonthlyRsiConfig`, `specs.LAST_THURSDAY_EXPIRY`, `models.MonthlyPositionState`, `models.OptionLeg`, `models.OptionPriceProvider`, `strategy.holidays.is_trading_holiday`, `strategy.indicators.compute_rsi14`.
- Produces:
  - `monthly_expiry_for_ym(year: int, month: int, known_trading_days=None, known_range=None) -> date`
  - `resolve_monthly_expiry(ref_date: date, known_trading_days=None, known_range=None) -> date`
  - `next_monthly_expiry(current_expiry: date, known_trading_days=None, known_range=None) -> date`
  - `prev_monthly_expiry(ref_date: date, known_trading_days=None, known_range=None) -> date`
  - `is_first_trading_day_after_expiry(ref_date: date, known_trading_days=None, known_range=None) -> bool`
  - `count_trading_days_to_expiry(ref_date: date, expiry: date, known_trading_days=None, known_range=None) -> int`
  - `compute_provisional_daily_rsi(prior_closes: Sequence[float], spot_now: float, period: int = 14) -> float`
  - `classify_rsi_regime(rsi: float, low_band: float = 40.0, high_band: float = 60.0) -> str`
  - `regime_to_structure(regime: str) -> str`
  - `IronCondorSelection`, `SpreadSelection`, `ActionIntent`
  - `select_iron_condor(dt, spot, expiry, iv_atm, provider, cfg) -> IronCondorSelection`
  - `select_directional_spread(structure, dt, spot, expiry, iv_atm, provider, cfg) -> SpreadSelection`
  - `evaluate_t_minus_1_exit(bar_close_dt, state, cfg, rsi=50.0, known_trading_days=None, known_range=None) -> Optional[ActionIntent]`
  - `evaluate_daily_10am_action(bar_close_dt, state, rsi, cfg, allow_entry_when_flat=True, known_trading_days=None, known_range=None) -> ActionIntent`
  - `evaluate_intraday_breakeven_action(bar_close_dt, spot_close, state, rsi, cfg, known_trading_days=None, known_range=None) -> Optional[ActionIntent]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_nifty_monthly_rsi_signals.py`:

```python
"""Unit tests for NIFTY monthly calendar, provisional RSI(14), 1:1 IC solver, and state machine."""
from __future__ import annotations

from datetime import date, datetime
import math

import pandas as pd
import pytest

from strategy.indicators import compute_rsi14
from strategy.nifty_monthly_rsi.models import MonthlyPositionState, OptionLeg, PriceQuote
from strategy.nifty_monthly_rsi.signals import (
    classify_rsi_regime,
    compute_provisional_daily_rsi,
    count_trading_days_to_expiry,
    evaluate_daily_10am_action,
    evaluate_intraday_breakeven_action,
    evaluate_t_minus_1_exit,
    is_first_trading_day_after_expiry,
    next_monthly_expiry,
    resolve_monthly_expiry,
    select_directional_spread,
    select_iron_condor,
)
from strategy.nifty_monthly_rsi.specs import NiftyMonthlyRsiConfig


class _StubOptionPriceProvider:
    """Deterministic exponential-decay option pricer for unit-testing signals without SciPy."""

    def quote(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> PriceQuote:
        dist = max(0.0, (strike - spot) if opt_type == "CE" else (spot - strike))
        intrinsic = max(0.0, (spot - strike) if opt_type == "CE" else (strike - spot))
        time_val = 420.0 * math.exp(-dist / 450.0)
        return PriceQuote(price=round(intrinsic + time_val, 2), source="SKEW_B76")

    def delta(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> float:
        dist = (strike - spot) if opt_type == "CE" else (spot - strike)
        mag = 0.50 * math.exp(-max(0.0, dist) / 700.0)
        return mag if opt_type == "CE" else -mag


def test_monthly_expiry_schedule_thu_to_tue_holidays_and_known_calendar() -> None:
    # Aug 2025: last Thursday is 2025-08-28
    assert resolve_monthly_expiry(date(2025, 8, 1)) == date(2025, 8, 28)
    # Sep 2025 onward: last Tuesday is 2025-09-30
    assert resolve_monthly_expiry(date(2025, 8, 29)) == date(2025, 9, 30)
    assert next_monthly_expiry(date(2025, 8, 28)) == date(2025, 9, 30)
    assert is_first_trading_day_after_expiry(date(2025, 8, 29)) is True
    # Mar 2026: last Tuesday 2026-03-31 is Shri Mahavir Jayanti -> shifts back to Monday 2026-03-30
    assert resolve_monthly_expiry(date(2026, 3, 2)) == date(2026, 3, 30)
    # trading_dte == 0 on expiry day, 1 on T-1 (26 Jan 2026 is Republic Day)
    assert count_trading_days_to_expiry(date(2026, 1, 27), date(2026, 1, 27)) == 0
    assert count_trading_days_to_expiry(date(2026, 1, 23), date(2026, 1, 27)) == 1
    # Known historical calendar catches 2025-02-26 Mahashivratri so 2025-02-25 is T-1
    known = {date(2025, 2, 24), date(2025, 2, 25), date(2025, 2, 27), date(2025, 2, 28)}
    assert count_trading_days_to_expiry(
        date(2025, 2, 25), date(2025, 2, 27), known_trading_days=known, known_range=(date(2025, 2, 24), date(2025, 2, 28))
    ) == 1


def test_provisional_daily_rsi_matches_indicator_module() -> None:
    closes = [24000.0 + i * 35.0 + ((-1) ** i) * 60.0 for i in range(40)]
    spot_10am = 25650.0
    got = compute_provisional_daily_rsi(closes, spot_10am, period=14)
    expected = float(compute_rsi14(pd.Series(closes + [spot_10am]), period=14).iloc[-1])
    assert got == pytest.approx(expected, abs=1e-9)
    assert classify_rsi_regime(40.0) == "NEUTRAL"
    assert classify_rsi_regime(60.0) == "NEUTRAL"
    assert classify_rsi_regime(60.01) == "BULL"
    assert classify_rsi_regime(39.99) == "BEAR"


def test_select_1_to_1_iron_condor_and_fresh_spreads() -> None:
    cfg = NiftyMonthlyRsiConfig()
    prov = _StubOptionPriceProvider()
    dt = datetime(2026, 1, 1, 10, 0)
    exp = date(2026, 1, 27)
    ic = select_iron_condor(dt, 25000.0, exp, 0.14, prov, cfg)
    assert len(ic.legs) == 4
    short_ce = next(leg for leg in ic.legs if leg.side == "SELL" and leg.opt_type == "CE")
    long_ce = next(leg for leg in ic.legs if leg.side == "BUY" and leg.opt_type == "CE")
    short_pe = next(leg for leg in ic.legs if leg.side == "SELL" and leg.opt_type == "PE")
    long_pe = next(leg for leg in ic.legs if leg.side == "BUY" and leg.opt_type == "PE")
    assert short_ce.strike > 25000.0 and long_ce.strike == short_ce.strike + ic.wing_width
    assert short_pe.strike < 25000.0 and long_pe.strike == short_pe.strike - ic.wing_width
    max_loss = ic.wing_width - ic.net_credit
    assert 0.85 <= (ic.net_credit / max_loss) <= 1.15
    assert ic.upper_be == pytest.approx(short_ce.strike + ic.net_credit, abs=0.05)
    assert ic.lower_be == pytest.approx(short_pe.strike - ic.net_credit, abs=0.05)

    bull = select_directional_spread("BULL_PUT", dt, 25000.0, exp, 0.14, prov, cfg)
    assert len(bull.legs) == 2 and bull.wing_width == cfg.fresh_spread_width
    assert bull.lower_be is not None and bull.upper_be is None

    bear = select_directional_spread("BEAR_CALL", dt, 25000.0, exp, 0.14, prov, cfg)
    assert len(bear.legs) == 2 and bear.wing_width == cfg.fresh_spread_width
    assert bear.upper_be is not None and bear.lower_be is None


def test_state_machine_all_transitions_early_roll_breakeven_and_t_minus_1() -> None:
    cfg = NiftyMonthlyRsiConfig()

    # 1. On expiry day E (2026-01-27), stay FLAT
    act_e = evaluate_daily_10am_action(datetime(2026, 1, 27, 10, 0), MonthlyPositionState.flat(), 50.0, cfg)
    assert act_e.action == "HOLD"

    # 2. On E+1 (2026-01-28), FLAT -> IC / BULL_PUT / BEAR_CALL depending on RSI
    act_e1_ic = evaluate_daily_10am_action(datetime(2026, 1, 28, 10, 0), MonthlyPositionState.flat(), 52.0, cfg)
    assert act_e1_ic.action == "OPEN_IC" and act_e1_ic.target_expiry == date(2026, 2, 24)
    act_e1_bull = evaluate_daily_10am_action(datetime(2026, 1, 28, 10, 0), MonthlyPositionState.flat(), 65.0, cfg)
    assert act_e1_bull.action == "OPEN_SPREAD" and act_e1_bull.target_structure == "BULL_PUT"
    act_e1_bear = evaluate_daily_10am_action(datetime(2026, 1, 28, 10, 0), MonthlyPositionState.flat(), 35.0, cfg)
    assert act_e1_bear.action == "OPEN_SPREAD" and act_e1_bear.target_structure == "BEAR_CALL"

    # Mid-month flat gated off when allow_entry_when_flat=False
    act_gated = evaluate_daily_10am_action(
        datetime(2026, 2, 5, 10, 0), MonthlyPositionState.flat(), 50.0, cfg, allow_entry_when_flat=False
    )
    assert act_gated.action == "HOLD"

    # 3. IC with trading_dte >= 5 -> CONVERT_TO_BULL_PUT (>60) and CONVERT_TO_BEAR_CALL (<40)
    ic_state = MonthlyPositionState(
        structure="IRON_CONDOR",
        expiry="2026-02-24",
        entry_spot=25000.0,
        lots=10,
        lot_size=65,
        net_credit=300.0,
        wing_width=600.0,
        upper_be=25700.0,
        lower_be=24300.0,
        legs=(
            OptionLeg("SELL", "CE", 25400.0, "2026-02-24", 190.0),
            OptionLeg("BUY", "CE", 26000.0, "2026-02-24", 40.0),
            OptionLeg("SELL", "PE", 24600.0, "2026-02-24", 190.0),
            OptionLeg("BUY", "PE", 24000.0, "2026-02-24", 40.0),
        ),
    )
    act_conv_bull = evaluate_daily_10am_action(datetime(2026, 2, 5, 10, 0), ic_state, 63.0, cfg)
    assert act_conv_bull.action == "CONVERT_TO_BULL_PUT" and act_conv_bull.target_expiry == date(2026, 2, 24)
    act_conv_bear = evaluate_daily_10am_action(datetime(2026, 2, 5, 10, 0), ic_state, 37.0, cfg)
    assert act_conv_bear.action == "CONVERT_TO_BEAR_CALL" and act_conv_bear.target_expiry == date(2026, 2, 24)

    # 4. Spread -> IRON_CONDOR when RSI returns to 40-60, and direct BULL_PUT -> BEAR_CALL flip
    bull_state = MonthlyPositionState(
        structure="BULL_PUT",
        expiry="2026-02-24",
        entry_spot=25200.0,
        lots=10,
        lot_size=65,
        net_credit=150.0,
        wing_width=600.0,
        upper_be=None,
        lower_be=24450.0,
        legs=(
            OptionLeg("SELL", "PE", 24600.0, "2026-02-24", 190.0),
            OptionLeg("BUY", "PE", 24000.0, "2026-02-24", 40.0),
        ),
    )
    act_back_ic = evaluate_daily_10am_action(datetime(2026, 2, 9, 10, 0), bull_state, 52.0, cfg)
    assert act_back_ic.action == "RECENTER" and act_back_ic.target_structure == "IRON_CONDOR"
    act_flip = evaluate_daily_10am_action(datetime(2026, 2, 9, 10, 0), bull_state, 36.0, cfg)
    assert act_flip.action == "RECENTER" and act_flip.target_structure == "BEAR_CALL"

    # BULL_PUT has NO upper breakeven (rallying high does NOT breach), only lower_be breaches
    assert evaluate_intraday_breakeven_action(datetime(2026, 2, 9, 11, 0), 27000.0, bull_state, 65.0, cfg) is None
    be_bull_hit = evaluate_intraday_breakeven_action(datetime(2026, 2, 9, 11, 0), 24400.0, bull_state, 38.0, cfg)
    assert be_bull_hit is not None and be_bull_hit.action == "RECENTER" and be_bull_hit.target_structure == "BEAR_CALL"

    # 5. RSI flip when trading_dte < 5 (2026-02-18 has 4 trading days to 2026-02-24) -> early roll to Mar expiry!
    act_roll = evaluate_daily_10am_action(datetime(2026, 2, 18, 10, 0), ic_state, 63.0, cfg)
    assert act_roll.action == "ROLL_NEXT_MONTH"
    assert act_roll.target_structure == "BULL_PUT"
    assert act_roll.target_expiry == date(2026, 3, 30)
    assert act_roll.use_next_month is True

    # 6. Intraday breakeven breach when trading_dte < 5 -> rolls to next month expiry
    act_be_roll = evaluate_intraday_breakeven_action(datetime(2026, 2, 19, 11, 15), 25750.0, ic_state, 51.0, cfg)
    assert act_be_roll is not None and act_be_roll.action == "ROLL_NEXT_MONTH"
    assert act_be_roll.target_structure == "IRON_CONDOR" and act_be_roll.target_expiry == date(2026, 3, 30)

    # 7. Anti-whipsaw: second intraday breakeven on same day is suppressed
    ic_recentered = MonthlyPositionState.from_dict({**ic_state.to_dict(), "recenter_date": "2026-02-05", "recenter_count_today": 1})
    assert evaluate_intraday_breakeven_action(datetime(2026, 2, 5, 13, 0), 25800.0, ic_recentered, 50.0, cfg) is None

    # 8. T-1 exit fires on 2026-02-23 15:10 for Feb expiry (preserving true RSI), NOT for rolled Mar position
    t1_feb = evaluate_t_minus_1_exit(datetime(2026, 2, 23, 15, 10), ic_state, cfg, rsi=54.2)
    assert t1_feb is not None and t1_feb.action == "CLOSE_T_MINUS_1" and t1_feb.rsi == pytest.approx(54.2)
    mar_state = MonthlyPositionState.from_dict({**ic_state.to_dict(), "expiry": "2026-03-30"})
    assert evaluate_t_minus_1_exit(datetime(2026, 2, 23, 15, 10), mar_state, cfg, rsi=54.2) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_signals.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'strategy.nifty_monthly_rsi.signals'`)

- [ ] **Step 3: Write minimal implementation**

Create `strategy/nifty_monthly_rsi/signals.py`:

```python
"""Pure calendar, provisional RSI(14), 1:1 Iron Condor/Spread solver, and state machine."""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import AbstractSet, List, Optional, Sequence, Tuple

import pandas as pd

from strategy.holidays import is_trading_holiday
from strategy.indicators import compute_rsi14
from strategy.nifty_monthly_rsi.models import (
    MonthlyPositionState,
    OptionLeg,
    OptionPriceProvider,
)
from strategy.nifty_monthly_rsi.specs import LAST_THURSDAY_EXPIRY, NiftyMonthlyRsiConfig


def _is_non_trading_day(
    d: date,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> bool:
    """Return True if d is a weekend/holiday, preferring actual historical session dates inside known_range."""
    if known_trading_days is not None and known_range is not None and known_range[0] <= d <= known_range[1]:
        return d not in known_trading_days
    return is_trading_holiday(d)[0]


def monthly_expiry_for_ym(
    year: int,
    month: int,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> date:
    """Return NSE NIFTY monthly expiry date for (year, month), shifted backward for holidays."""
    last_day = calendar.monthrange(year, month)[1]
    candidate = date(year, month, last_day)
    target_wd = 3 if candidate <= LAST_THURSDAY_EXPIRY else 1
    while candidate.weekday() != target_wd:
        candidate -= timedelta(days=1)
    for _ in range(7):
        if not _is_non_trading_day(candidate, known_trading_days, known_range):
            return candidate
        candidate -= timedelta(days=1)
    return candidate


def resolve_monthly_expiry(
    ref_date: date,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> date:
    """Return nearest NSE NIFTY monthly expiry on or after ref_date."""
    cur_exp = monthly_expiry_for_ym(ref_date.year, ref_date.month, known_trading_days, known_range)
    if ref_date <= cur_exp:
        return cur_exp
    next_y, next_m = (ref_date.year + 1, 1) if ref_date.month == 12 else (ref_date.year, ref_date.month + 1)
    return monthly_expiry_for_ym(next_y, next_m, known_trading_days, known_range)


def next_monthly_expiry(
    current_expiry: date,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> date:
    """Return the monthly expiry strictly following current_expiry."""
    next_y, next_m = (
        (current_expiry.year + 1, 1) if current_expiry.month == 12 else (current_expiry.year, current_expiry.month + 1)
    )
    return monthly_expiry_for_ym(next_y, next_m, known_trading_days, known_range)


def prev_monthly_expiry(
    ref_date: date,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> date:
    """Return the most recent NSE NIFTY monthly expiry strictly before ref_date."""
    cur_exp = monthly_expiry_for_ym(ref_date.year, ref_date.month, known_trading_days, known_range)
    if cur_exp < ref_date:
        return cur_exp
    prev_y, prev_m = (ref_date.year - 1, 12) if ref_date.month == 1 else (ref_date.year, ref_date.month - 1)
    return monthly_expiry_for_ym(prev_y, prev_m, known_trading_days, known_range)


def is_first_trading_day_after_expiry(
    ref_date: date,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> bool:
    """Return True iff ref_date is E+1 (the first NSE trading day after the prior monthly expiry)."""
    if _is_non_trading_day(ref_date, known_trading_days, known_range):
        return False
    prev_exp = prev_monthly_expiry(ref_date, known_trading_days, known_range)
    cur = prev_exp + timedelta(days=1)
    while _is_non_trading_day(cur, known_trading_days, known_range):
        cur += timedelta(days=1)
    return ref_date == cur


def count_trading_days_to_expiry(
    ref_date: date,
    expiry: date,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> int:
    """Count NSE trading days strictly after ref_date up to and including expiry."""
    if ref_date >= expiry:
        return 0
    count = 0
    cur = ref_date + timedelta(days=1)
    while cur <= expiry:
        if not _is_non_trading_day(cur, known_trading_days, known_range):
            count += 1
        cur += timedelta(days=1)
    return count


def compute_provisional_daily_rsi(
    prior_closes: Sequence[float],
    spot_now: float,
    period: int = 14,
) -> float:
    """Compute Wilder RSI(period) on prior completed daily closes plus current provisional spot."""
    if not prior_closes:
        return 50.0
    series = pd.Series([float(c) for c in prior_closes] + [float(spot_now)], dtype=float)
    return float(compute_rsi14(series, period=period).iloc[-1])


def classify_rsi_regime(rsi: float, low_band: float = 40.0, high_band: float = 60.0) -> str:
    """Map RSI to NEUTRAL ([low_band, high_band]), BULL (> high_band), or BEAR (< low_band)."""
    if rsi > high_band:
        return "BULL"
    if rsi < low_band:
        return "BEAR"
    return "NEUTRAL"


def regime_to_structure(regime: str) -> str:
    """Map RSI regime label to its canonical option structure."""
    if regime == "BULL":
        return "BULL_PUT"
    if regime == "BEAR":
        return "BEAR_CALL"
    return "IRON_CONDOR"


def _snap_strike(price: float, step: float) -> float:
    return float(round(price / step) * step)


def _pick_otm_short_strike(
    dt: datetime,
    spot: float,
    expiry: date,
    opt_type: str,
    iv_atm: float,
    provider: OptionPriceProvider,
    cfg: NiftyMonthlyRsiConfig,
) -> float:
    """Select OTM short strike closest to cfg.target_delta (unified symmetric CE/PE search)."""
    step = cfg.strike_step
    is_ce = opt_type.upper() == "CE"
    atm = _snap_strike(spot, step)
    start_s = atm + step if is_ce else atm - step
    best_strike = _snap_strike(
        spot * (1.0 + cfg.fallback_otm_pct) if is_ce else spot * (1.0 - cfg.fallback_otm_pct),
        step,
    )
    if is_ce and best_strike <= spot:
        best_strike = atm + step
    if not is_ce and best_strike >= spot:
        best_strike = atm - step

    best_err = float("inf")
    for k in range(0, 40):
        cand = start_s + k * step if is_ce else start_s - k * step
        if cand <= 0:
            break
        try:
            abs_d = abs(provider.delta(dt, spot, cand, expiry, opt_type, iv_atm))
        except ValueError:
            continue
        err = abs(abs_d - cfg.target_delta)
        if err < best_err:
            best_err = err
            best_strike = cand
        elif abs_d < cfg.target_delta and err > best_err:
            break
    return best_strike


@dataclass(frozen=True)
class IronCondorSelection:
    """Selected 4-leg 1:1 Risk-Reward Iron Condor specification."""

    legs: Tuple[OptionLeg, ...]
    net_credit: float
    ce_credit: float
    pe_credit: float
    wing_width: float
    upper_be: float
    lower_be: float


@dataclass(frozen=True)
class SpreadSelection:
    """Selected 2-leg directional credit spread specification."""

    structure: str  # "BULL_PUT" or "BEAR_CALL"
    legs: Tuple[OptionLeg, ...]
    net_credit: float
    wing_width: float
    upper_be: Optional[float]
    lower_be: Optional[float]


@dataclass(frozen=True)
class ActionIntent:
    """Pure state-machine decision returned before any execution or PnL booking."""

    action: str  # HOLD | OPEN_IC | OPEN_SPREAD | CONVERT_TO_BULL_PUT | CONVERT_TO_BEAR_CALL | RECENTER | ROLL_NEXT_MONTH | CLOSE_T_MINUS_1
    target_structure: str
    target_expiry: Optional[date]
    reason: str
    rsi: float
    use_next_month: bool = False


def select_iron_condor(
    dt: datetime,
    spot: float,
    expiry: date,
    iv_atm: float,
    provider: OptionPriceProvider,
    cfg: NiftyMonthlyRsiConfig,
) -> IronCondorSelection:
    """Select symmetric OTM ~target_delta shorts and wing width W minimizing |credit/max_loss - target_rr|."""
    short_ce_k = _pick_otm_short_strike(dt, spot, expiry, "CE", iv_atm, provider, cfg)
    short_pe_k = _pick_otm_short_strike(dt, spot, expiry, "PE", iv_atm, provider, cfg)
    short_ce_q = provider.quote(dt, spot, short_ce_k, expiry, "CE", iv_atm)
    short_pe_q = provider.quote(dt, spot, short_pe_k, expiry, "PE", iv_atm)

    widths: List[float] = []
    w = cfg.min_wing_width
    while w <= cfg.max_wing_width + 1e-6:
        widths.append(w)
        w += cfg.strike_step

    best: Optional[Tuple[float, IronCondorSelection]] = None
    fallback_best: Optional[Tuple[float, IronCondorSelection]] = None
    exp_str = expiry.isoformat()

    for width in widths:
        long_ce_k = short_ce_k + width
        long_pe_k = short_pe_k - width
        if long_pe_k <= 0:
            continue
        long_ce_q = provider.quote(dt, spot, long_ce_k, expiry, "CE", iv_atm)
        long_pe_q = provider.quote(dt, spot, long_pe_k, expiry, "PE", iv_atm)
        ce_cred = round(short_ce_q.price - long_ce_q.price, 2)
        pe_cred = round(short_pe_q.price - long_pe_q.price, 2)
        net_cred = round(ce_cred + pe_cred, 2)
        max_loss = width - net_cred
        if ce_cred <= 0.0 or pe_cred <= 0.0 or net_cred <= 0.0 or max_loss <= 0.0:
            continue
        rr_err = abs((net_cred / max_loss) - cfg.target_rr)
        sel = IronCondorSelection(
            legs=(
                OptionLeg("SELL", "CE", short_ce_k, exp_str, short_ce_q.price, short_ce_q.source),
                OptionLeg("BUY", "CE", long_ce_k, exp_str, long_ce_q.price, long_ce_q.source),
                OptionLeg("SELL", "PE", short_pe_k, exp_str, short_pe_q.price, short_pe_q.source),
                OptionLeg("BUY", "PE", long_pe_k, exp_str, long_pe_q.price, long_pe_q.source),
            ),
            net_credit=net_cred,
            ce_credit=ce_cred,
            pe_credit=pe_cred,
            wing_width=width,
            upper_be=round(short_ce_k + net_cred, 2),
            lower_be=round(short_pe_k - net_cred, 2),
        )
        if fallback_best is None or rr_err < fallback_best[0]:
            fallback_best = (rr_err, sel)
        if long_ce_q.price >= cfg.min_wing_price and long_pe_q.price >= cfg.min_wing_price and (
            best is None or rr_err < best[0]
        ):
            best = (rr_err, sel)

    chosen = best or fallback_best
    if chosen is None:
        raise ValueError(f"Could not construct valid Iron Condor at {dt} spot={spot} expiry={expiry}")
    return chosen[1]


def select_directional_spread(
    structure: str,
    dt: datetime,
    spot: float,
    expiry: date,
    iv_atm: float,
    provider: OptionPriceProvider,
    cfg: NiftyMonthlyRsiConfig,
) -> SpreadSelection:
    """Build a fresh 2-leg BULL_PUT or BEAR_CALL credit spread with configurable wing width."""
    struct_u = structure.upper()
    if struct_u not in ("BULL_PUT", "BEAR_CALL"):
        raise ValueError(f"Unsupported spread structure: {structure}")
    opt_type = "PE" if struct_u == "BULL_PUT" else "CE"
    short_k = _pick_otm_short_strike(dt, spot, expiry, opt_type, iv_atm, provider, cfg)
    width = cfg.fresh_spread_width
    long_k = (short_k - width) if opt_type == "PE" else (short_k + width)
    short_q = provider.quote(dt, spot, short_k, expiry, opt_type, iv_atm)
    long_q = provider.quote(dt, spot, long_k, expiry, opt_type, iv_atm)
    credit = round(max(0.05, short_q.price - long_q.price), 2)
    exp_str = expiry.isoformat()
    upper_be = round(short_k + credit, 2) if opt_type == "CE" else None
    lower_be = round(short_k - credit, 2) if opt_type == "PE" else None
    return SpreadSelection(
        structure=struct_u,
        legs=(
            OptionLeg("SELL", opt_type, short_k, exp_str, short_q.price, short_q.source),
            OptionLeg("BUY", opt_type, long_k, exp_str, long_q.price, long_q.source),
        ),
        net_credit=credit,
        wing_width=width,
        upper_be=upper_be,
        lower_be=lower_be,
    )


def evaluate_t_minus_1_exit(
    bar_close_dt: datetime,
    state: MonthlyPositionState,
    cfg: NiftyMonthlyRsiConfig,
    rsi: float = 50.0,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> Optional[ActionIntent]:
    """Return CLOSE_T_MINUS_1 when open position reaches T-1 at or after exit cutoff."""
    if not state.is_open or not state.expiry:
        return None
    pos_exp = date.fromisoformat(state.expiry)
    dte = count_trading_days_to_expiry(bar_close_dt.date(), pos_exp, known_trading_days, known_range)
    if dte <= 1 and bar_close_dt.time() >= cfg.t_minus_1_exit_time:
        return ActionIntent(
            action="CLOSE_T_MINUS_1",
            target_structure="FLAT",
            target_expiry=None,
            reason="T_MINUS_1_EXIT",
            rsi=rsi,
            use_next_month=False,
        )
    return None


def evaluate_daily_10am_action(
    bar_close_dt: datetime,
    state: MonthlyPositionState,
    rsi: float,
    cfg: NiftyMonthlyRsiConfig,
    allow_entry_when_flat: bool = True,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> ActionIntent:
    """Evaluate daily 10:00 AM RSI regime transitions, E+1 entry, and dte < 5 early roll."""
    today = bar_close_dt.date()
    regime = classify_rsi_regime(rsi, cfg.rsi_low, cfg.rsi_high)
    target_struct = regime_to_structure(regime)

    if not state.is_open:
        active_exp = resolve_monthly_expiry(today, known_trading_days, known_range)
        dte = count_trading_days_to_expiry(today, active_exp, known_trading_days, known_range)
        if allow_entry_when_flat and dte >= cfg.early_roll_dte:
            action_name = "OPEN_IC" if target_struct == "IRON_CONDOR" else "OPEN_SPREAD"
            is_e1 = is_first_trading_day_after_expiry(today, known_trading_days, known_range)
            reason = f"FRESH_CYCLE_{regime}" if is_e1 else f"CYCLE_ENTRY_{regime}"
            return ActionIntent(
                action=action_name,
                target_structure=target_struct,
                target_expiry=active_exp,
                reason=reason,
                rsi=rsi,
                use_next_month=False,
            )
        return ActionIntent("HOLD", "FLAT", None, "WAIT_E_PLUS_1", rsi, False)

    assert state.expiry is not None
    pos_exp = date.fromisoformat(state.expiry)
    dte = count_trading_days_to_expiry(today, pos_exp, known_trading_days, known_range)
    if state.structure == target_struct:
        return ActionIntent("HOLD", state.structure, pos_exp, "REGIME_UNCHANGED", rsi, False)

    # Regime / direction changed: if trading_dte < 5, close expiring month and roll to next monthly expiry
    if dte < cfg.early_roll_dte:
        nxt_exp = next_monthly_expiry(pos_exp, known_trading_days, known_range)
        return ActionIntent(
            action="ROLL_NEXT_MONTH",
            target_structure=target_struct,
            target_expiry=nxt_exp,
            reason=f"RSI_FLIP_DTE_LT_{cfg.early_roll_dte}_TO_{target_struct}",
            rsi=rsi,
            use_next_month=True,
        )

    # Standard same-expiry regime transition (trading_dte >= 5)
    if state.structure == "IRON_CONDOR" and target_struct == "BULL_PUT":
        return ActionIntent("CONVERT_TO_BULL_PUT", "BULL_PUT", pos_exp, "DAILY_RSI_ABOVE_60", rsi, False)
    if state.structure == "IRON_CONDOR" and target_struct == "BEAR_CALL":
        return ActionIntent("CONVERT_TO_BEAR_CALL", "BEAR_CALL", pos_exp, "DAILY_RSI_BELOW_40", rsi, False)
    return ActionIntent("RECENTER", target_struct, pos_exp, f"DAILY_RSI_TO_{target_struct}", rsi, False)


def evaluate_intraday_breakeven_action(
    bar_close_dt: datetime,
    spot_close: float,
    state: MonthlyPositionState,
    rsi: float,
    cfg: NiftyMonthlyRsiConfig,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> Optional[ActionIntent]:
    """Check intraday 5m spot close against active breakeven(s); roll next month if trading_dte < 5."""
    if not state.is_open or not state.expiry:
        return None
    today = bar_close_dt.date()
    today_str = today.isoformat()
    if (
        cfg.max_daily_recenters > 0
        and state.recenter_date == today_str
        and state.recenter_count_today >= cfg.max_daily_recenters
    ):
        return None

    upper_hit = state.upper_be is not None and spot_close >= state.upper_be
    lower_hit = state.lower_be is not None and spot_close <= state.lower_be
    if not (upper_hit or lower_hit):
        return None

    side_lbl = "UPPER_BE" if upper_hit else "LOWER_BE"
    regime = classify_rsi_regime(rsi, cfg.rsi_low, cfg.rsi_high)
    target_struct = regime_to_structure(regime)
    pos_exp = date.fromisoformat(state.expiry)
    dte = count_trading_days_to_expiry(today, pos_exp, known_trading_days, known_range)
    if dte < cfg.early_roll_dte:
        return ActionIntent(
            action="ROLL_NEXT_MONTH",
            target_structure=target_struct,
            target_expiry=next_monthly_expiry(pos_exp, known_trading_days, known_range),
            reason=f"{side_lbl}_HIT_DTE_LT_{cfg.early_roll_dte}",
            rsi=rsi,
            use_next_month=True,
        )
    return ActionIntent(
        action="RECENTER",
        target_structure=target_struct,
        target_expiry=pos_exp,
        reason=f"{side_lbl}_HIT",
        rsi=rsi,
        use_next_month=False,
    )
```

- [ ] **Step 4: Run test & static gates**

Run:
```powershell
uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_signals.py -v
uv run --no-sync python -m ruff check --force-exclude --no-cache strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_signals.py
uv run --no-sync python -m mypy strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_signals.py
```
Expected: All tests PASS, 0 ruff errors, 0 mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add strategy/nifty_monthly_rsi/signals.py tests/test_nifty_monthly_rsi_signals.py
git commit -m "feat(nifty-monthly-rsi): add monthly calendar, provisional RSI, 1:1 solver, and state machine" -- strategy/nifty_monthly_rsi/signals.py tests/test_nifty_monthly_rsi_signals.py
```

---

### Task 3: Skew Black-76 & Hybrid Parquet Option Pricers (`pricing.py`)

**Files:**
- Create: `strategy/nifty_monthly_rsi/pricing.py`
- Test: `tests/test_nifty_monthly_rsi_pricing.py`

**Interfaces:**
- Consumes: `models.PriceQuote`, `models.OptionPriceProvider`, `signals.monthly_expiry_for_ym`, `strategy.options_model.black_76_price`, `strategy.options_model.compute_fractional_dte`, `strategy.options_model.ANNUAL_TRADING_DAYS`.
- Produces:
  - Re-exports `PriceQuote`, `OptionPriceProvider`
  - `skewed_iv(spot: float, strike: float, iv_atm: float, put_skew: float, call_skew: float) -> float`
  - `black_76_delta(spot: float, strike: float, dte_days: float, iv: float, r: float, opt_type: str) -> float`
  - `SkewBlack76PriceProvider`
  - `MonthlyParquetChain`, `load_monthly_chain_from_fmo(parquet_path: Path) -> Tuple[pd.DataFrame, MonthlyParquetChain]`, `HybridParquetPriceProvider`

- [ ] **Step 1: Write the failing test**

Create `tests/test_nifty_monthly_rsi_pricing.py`:

```python
"""Unit tests for skew-adjusted Black-76 pricing, delta, 1:1 IC integration, and hybrid parquet lookup."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from strategy.nifty_monthly_rsi.pricing import (
    HybridParquetPriceProvider,
    SkewBlack76PriceProvider,
    black_76_delta,
    load_monthly_chain_from_fmo,
    skewed_iv,
)
from strategy.nifty_monthly_rsi.signals import select_iron_condor
from strategy.nifty_monthly_rsi.specs import NiftyMonthlyRsiConfig


def test_skewed_iv_and_black76_delta_properties() -> None:
    atm_iv = 0.14
    put_iv = skewed_iv(25000.0, 23750.0, atm_iv, put_skew=1.5, call_skew=0.5)
    call_iv = skewed_iv(25000.0, 26250.0, atm_iv, put_skew=1.5, call_skew=0.5)
    flat_iv = skewed_iv(25000.0, 23750.0, atm_iv, put_skew=0.0, call_skew=0.0)
    assert put_iv > atm_iv
    assert call_iv < atm_iv
    assert flat_iv == pytest.approx(atm_iv)

    ce_atm_d = black_76_delta(25000.0, 25000.0, 20.0, 0.14, 0.065, "CE")
    pe_atm_d = black_76_delta(25000.0, 25000.0, 20.0, 0.14, 0.065, "PE")
    assert 0.45 < ce_atm_d < 0.56
    assert -0.56 < pe_atm_d < -0.45

    ce_otm_d = black_76_delta(25000.0, 25600.0, 20.0, 0.14, 0.065, "CE")
    pe_otm_d = black_76_delta(25000.0, 24400.0, 20.0, 0.14, 0.065, "PE")
    assert 0.0 < ce_otm_d < ce_atm_d
    assert pe_atm_d < pe_otm_d < 0.0


def test_skew_provider_prices_otm_put_richer_and_solves_1_to_1_ic() -> None:
    cfg = NiftyMonthlyRsiConfig()
    prov = SkewBlack76PriceProvider(r=cfg.risk_free_rate, put_skew=cfg.put_skew, call_skew=cfg.call_skew)
    dt = datetime(2026, 1, 5, 10, 0)
    exp = date(2026, 1, 27)
    ce_q = prov.quote(dt, 25000.0, 25500.0, exp, "CE", 0.14)
    pe_q = prov.quote(dt, 25000.0, 24500.0, exp, "PE", 0.14)
    assert ce_q.source == "SKEW_B76" and pe_q.source == "SKEW_B76"
    assert pe_q.price > ce_q.price > 0.0

    ic = select_iron_condor(dt, 25000.0, exp, 0.14, prov, cfg)
    max_loss = ic.wing_width - ic.net_credit
    assert 0.85 <= (ic.net_credit / max_loss) <= 1.20


def test_hybrid_parquet_provider_uses_real_ltp_when_present_else_falls_back(tmp_path: Path) -> None:
    rows = []
    exp_jan = date(2026, 1, 27)
    exp_wk = date(2026, 1, 20)
    d = date(2026, 1, 19)
    for m in range(60):  # 09:15..10:14
        ts = datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=m)
        rows.append({
            "timestamp": ts,
            "expiry": datetime(exp_wk.year, exp_wk.month, exp_wk.day, 15, 30),
            "strike_price": 25000.0,
            "option_type": "CE",
            "ltp": 95.0,
            "underlying_spot_price": 25000.0,
            "iv": 0.14,
        })
        rows.append({
            "timestamp": ts,
            "expiry": datetime(exp_jan.year, exp_jan.month, exp_jan.day, 15, 30),
            "strike_price": 25400.0,
            "option_type": "CE",
            "ltp": 123.45,
            "underlying_spot_price": 25000.0,
            "iv": 0.15,
        })
    pq_path = tmp_path / "fmo_sample.parquet"
    pd.DataFrame(rows).to_parquet(pq_path)

    spot_5m, chain = load_monthly_chain_from_fmo(pq_path)
    assert not spot_5m.empty
    assert "vix" in spot_5m.columns

    fallback = SkewBlack76PriceProvider(r=0.065, put_skew=1.5, call_skew=0.5)
    hybrid = HybridParquetPriceProvider(chain=chain, fallback=fallback)

    q_real = hybrid.quote(datetime(2026, 1, 19, 10, 0), 25000.0, 25400.0, exp_jan, "CE", 0.15)
    assert q_real.source == "REAL_CHAIN"
    assert q_real.price == pytest.approx(123.45, abs=1e-2)

    q_miss = hybrid.quote(datetime(2026, 1, 19, 10, 0), 25000.0, 24600.0, exp_jan, "PE", 0.15)
    assert q_miss.source == "SKEW_B76"
    assert q_miss.price > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_pricing.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'strategy.nifty_monthly_rsi.pricing'`)

- [ ] **Step 3: Write minimal implementation**

Create `strategy/nifty_monthly_rsi/pricing.py`:

```python
"""Skew-adjusted Black-76 option pricer and hybrid parquet chain adapter."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

from strategy.nifty_monthly_rsi.models import OptionPriceProvider, PriceQuote
from strategy.nifty_monthly_rsi.signals import monthly_expiry_for_ym
from strategy.options_model import ANNUAL_TRADING_DAYS, black_76_price, compute_fractional_dte

MARKET_OPEN_MINUTE = 9 * 60 + 15
SESSION_MINUTES = 375
_IST = ZoneInfo("Asia/Kolkata")

__all__ = [
    "HybridParquetPriceProvider",
    "MonthlyParquetChain",
    "OptionPriceProvider",
    "PriceQuote",
    "SkewBlack76PriceProvider",
    "black_76_delta",
    "load_monthly_chain_from_fmo",
    "skewed_iv",
]


def _to_ist_naive(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert(_IST).dt.tz_localize(None)
    return ts


def skewed_iv(
    spot: float,
    strike: float,
    iv_atm: float,
    put_skew: float = 1.5,
    call_skew: float = 0.5,
) -> float:
    """Apply linear NIFTY OTM Put/Call volatility skew around ATM IV."""
    base_iv = max(0.05, float(iv_atm))
    if spot <= 0 or strike <= 0:
        return base_iv
    moneyness = (spot - strike) / spot
    if moneyness > 0.0:
        adj = base_iv * (1.0 + put_skew * moneyness)
    else:
        adj = base_iv * (1.0 - call_skew * (-moneyness))
    return float(min(1.50, max(0.05, adj)))


def black_76_delta(
    spot: float,
    strike: float,
    dte_days: float,
    iv: float,
    r: float = 0.065,
    opt_type: str = "CE",
) -> float:
    """Compute analytical Black-76 option delta."""
    if spot <= 0 or strike <= 0:
        raise ValueError(f"spot and strike must be positive; got spot={spot}, strike={strike}")
    opt_u = opt_type.upper()
    if opt_u not in ("CE", "PE"):
        raise ValueError(f"opt_type must be CE or PE, got {opt_type}")

    t = max(dte_days / ANNUAL_TRADING_DAYS, 1e-5)
    sigma = max(iv, 0.01)
    d = math.exp(-r * t)
    denom = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * t) / denom
    if opt_u == "CE":
        return float(d * norm.cdf(d1))
    return float(d * (norm.cdf(d1) - 1.0))


class SkewBlack76PriceProvider:
    """Analytical Black-76 option pricer with configurable NIFTY Put/Call IV skew."""

    def __init__(
        self,
        r: float = 0.065,
        put_skew: float = 1.5,
        call_skew: float = 0.5,
    ) -> None:
        self.r = float(r)
        self.put_skew = float(put_skew)
        self.call_skew = float(call_skew)

    def quote(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> PriceQuote:
        dte = compute_fractional_dte(expiry, dt)
        iv_k = skewed_iv(spot, strike, iv_atm, self.put_skew, self.call_skew)
        px = black_76_price(spot, strike, dte, iv_k, self.r, opt_type)
        return PriceQuote(price=px, source="SKEW_B76")

    def delta(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> float:
        dte = compute_fractional_dte(expiry, dt)
        iv_k = skewed_iv(spot, strike, iv_atm, self.put_skew, self.call_skew)
        return black_76_delta(spot, strike, dte, iv_k, self.r, opt_type)


def _make_monthly_key(exp_idx: int, is_put: int, strike_i: int, day_idx: int, min_of_day: int) -> int:
    return (exp_idx << 50) | (is_put << 49) | (strike_i << 24) | (day_idx << 10) | min_of_day


@dataclass(frozen=True)
class MonthlyParquetChain:
    """Pre-indexed 1-minute real option LTP lookup for monthly expiries present in FMO parquet."""

    day_to_idx: Dict[date, int]
    expiry_to_idx: Dict[date, int]
    keys_sorted: np.ndarray
    ltp_arr: np.ndarray

    def lookup_ltp(
        self,
        trade_date: date,
        expiry: date,
        opt_type: str,
        strike: float,
        min_of_day: int,
        lookback_mins: int = 5,
    ) -> Optional[float]:
        day_idx = self.day_to_idx.get(trade_date)
        exp_idx = self.expiry_to_idx.get(expiry)
        if day_idx is None or exp_idx is None:
            return None
        is_put = 1 if opt_type.upper() in ("PE", "PUT") else 0
        strike_i = int(round(strike))
        low_m = max(0, min_of_day - max(0, lookback_mins))
        for m in range(min(SESSION_MINUTES - 1, min_of_day), low_m - 1, -1):
            key = _make_monthly_key(exp_idx, is_put, strike_i, day_idx, m)
            pos = int(np.searchsorted(self.keys_sorted, key))
            if pos < len(self.keys_sorted) and int(self.keys_sorted[pos]) == key:
                val = float(self.ltp_arr[pos])
                if math.isfinite(val) and val > 0.0:
                    return round(val, 2)
        return None


def load_monthly_chain_from_fmo(parquet_path: Path) -> Tuple[pd.DataFrame, MonthlyParquetChain]:
    """Stream final_merged_output.parquet into 5m spot+ATM-IV bars and a monthly-expiry LTP index."""
    pf = pq.ParquetFile(parquet_path)
    cols_avail = set(pf.schema_arrow.names)
    has_iv = "iv" in cols_avail

    # Pass 1: 1m spot series, daily ATM IV, and valid trading dates
    spot_parts: List[pd.DataFrame] = []
    iv_parts: List[pd.DataFrame] = []
    p1_cols = ["timestamp", "expiry", "underlying_spot_price", "strike_price"] + (["iv"] if has_iv else [])
    for i in range(pf.num_row_groups):
        g = pf.read_row_group(i, columns=p1_cols).to_pandas()
        ts = _to_ist_naive(g["timestamp"])
        exp_d = _to_ist_naive(g["expiry"]).dt.date
        t_d = ts.dt.date
        min_od = (ts.dt.hour * 60 + ts.dt.minute) - MARKET_OPEN_MINUTE
        sp_ok = g["underlying_spot_price"].between(15000.0, 35000.0)
        mask = (min_od >= 0) & (min_od < SESSION_MINUTES) & (exp_d >= t_d) & sp_ok
        if not mask.any():
            continue
        sub = g.loc[mask].copy()
        sub["ts"] = ts.loc[mask]
        sub["trade_date"] = t_d.loc[mask]
        spot_parts.append(sub.drop_duplicates(subset=["ts"], keep="first")[["ts", "trade_date", "underlying_spot_price"]])
        if has_iv:
            near_atm = (sub["strike_price"] - sub["underlying_spot_price"]).abs() <= 100.0
            sub_iv = sub.loc[near_atm & sub["iv"].notna() & (sub["iv"] > 0.01)]
            if not sub_iv.empty:
                iv_parts.append(sub_iv[["trade_date", "iv"]])

    if not spot_parts:
        empty_bars = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "vix"])
        empty_chain = MonthlyParquetChain({}, {}, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
        return empty_bars, empty_chain

    spot_1m = (
        pd.concat(spot_parts, ignore_index=True)
        .groupby(["ts", "trade_date"], as_index=False)["underlying_spot_price"]
        .median()
        .sort_values("ts")
    )
    spot_5m = (
        spot_1m.set_index("ts")["underlying_spot_price"]
        .resample("5min")
        .agg(open="first", high="max", low="min", close="last")
        .dropna()
        .reset_index()
        .rename(columns={"ts": "date"})
    )
    spot_5m["volume"] = 0

    if iv_parts:
        iv_all = pd.concat(iv_parts, ignore_index=True)
        iv_vals = iv_all["iv"].to_numpy(dtype=np.float64)
        iv_pct = np.where(iv_vals <= 2.0, iv_vals * 100.0, iv_vals)
        iv_all["vix"] = np.clip(iv_pct, 6.0, 80.0)
        daily_vix = iv_all.groupby("trade_date")["vix"].median().to_dict()
        spot_5m["vix"] = spot_5m["date"].dt.date.map(daily_vix).ffill().bfill().fillna(13.0)
    else:
        spot_5m["vix"] = 13.0

    valid_days = sorted(spot_5m["date"].dt.date.unique().tolist())
    day_to_idx = {d: i for i, d in enumerate(valid_days)}
    known_days = frozenset(valid_days)
    known_range = (valid_days[0], valid_days[-1])

    # Build canonical monthly expiry set covering dataset span + 2 months
    min_d, max_d = valid_days[0], valid_days[-1]
    cur_total_m = min_d.year * 12 + (min_d.month - 1)
    end_total_m = max_d.year * 12 + (max_d.month - 1) + 2
    monthly_exp_set = set()
    while cur_total_m <= end_total_m:
        cur_y, cur_m0 = divmod(cur_total_m, 12)
        monthly_exp_set.add(monthly_expiry_for_ym(cur_y, cur_m0 + 1, known_days, known_range))
        cur_total_m += 1
    expiry_to_idx = {e: i for i, e in enumerate(sorted(monthly_exp_set))}

    # Pass 2: retain only valid positive-LTP rows belonging to monthly expiries
    key_chunks: List[np.ndarray] = []
    ltp_chunks: List[np.ndarray] = []
    for i in range(pf.num_row_groups):
        g = pf.read_row_group(i, columns=["timestamp", "expiry", "strike_price", "option_type", "ltp"]).to_pandas()
        exp_d = _to_ist_naive(g["expiry"]).dt.date
        exp_mask = exp_d.isin(monthly_exp_set) & g["ltp"].notna() & (g["ltp"] > 0.0)
        if not exp_mask.any():
            continue
        sub = g.loc[exp_mask]
        ts = _to_ist_naive(sub["timestamp"])
        t_d = ts.dt.date
        min_od = (ts.dt.hour * 60 + ts.dt.minute) - MARKET_OPEN_MINUTE
        d_idx_s = t_d.map(day_to_idx)
        in_mask = (min_od >= 0) & (min_od < SESSION_MINUTES) & d_idx_s.notna() & (exp_d.loc[exp_mask] >= t_d)
        if not in_mask.any():
            continue
        sub2 = sub.loc[in_mask]
        e_idx = exp_d.loc[exp_mask].loc[in_mask].map(expiry_to_idx).to_numpy(dtype=np.int64)
        d_idx = d_idx_s.loc[in_mask].to_numpy(dtype=np.int64)
        m_arr = min_od.loc[in_mask].to_numpy(dtype=np.int64)
        is_put = sub2["option_type"].astype(str).str.upper().isin(("PE", "PUT")).to_numpy(dtype=np.int64)
        strike_i = np.round(sub2["strike_price"].to_numpy(dtype=np.float64)).astype(np.int64)
        keys = (e_idx << 50) | (is_put << 49) | (strike_i << 24) | (d_idx << 10) | m_arr
        key_chunks.append(keys)
        ltp_chunks.append(sub2["ltp"].to_numpy(dtype=np.float32))

    all_keys = np.concatenate(key_chunks) if key_chunks else np.empty(0, dtype=np.int64)
    all_ltp = np.concatenate(ltp_chunks) if ltp_chunks else np.empty(0, dtype=np.float32)
    order = np.argsort(all_keys)
    keys_sorted = all_keys[order]
    ltp_sorted = all_ltp[order]
    if len(keys_sorted) > 1:
        uniq = np.empty(len(keys_sorted), dtype=bool)
        uniq[:-1] = keys_sorted[:-1] != keys_sorted[1:]
        uniq[-1] = True
        keys_sorted = keys_sorted[uniq]
        ltp_sorted = ltp_sorted[uniq]

    chain = MonthlyParquetChain(
        day_to_idx=day_to_idx,
        expiry_to_idx=expiry_to_idx,
        keys_sorted=keys_sorted,
        ltp_arr=ltp_sorted,
    )
    return spot_5m, chain


class HybridParquetPriceProvider:
    """Uses real 1m monthly LTP quotes from parquet when present, falling back to SkewBlack76."""

    def __init__(self, chain: MonthlyParquetChain, fallback: SkewBlack76PriceProvider) -> None:
        self.chain = chain
        self.fallback = fallback

    def quote(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> PriceQuote:
        min_of_day = (dt.hour * 60 + dt.minute) - MARKET_OPEN_MINUTE
        real_px = self.chain.lookup_ltp(dt.date(), expiry, opt_type, strike, min_of_day)
        if real_px is not None:
            return PriceQuote(price=real_px, source="REAL_CHAIN")
        return self.fallback.quote(dt, spot, strike, expiry, opt_type, iv_atm)

    def delta(
        self,
        dt: datetime,
        spot: float,
        strike: float,
        expiry: date,
        opt_type: str,
        iv_atm: float,
    ) -> float:
        return self.fallback.delta(dt, spot, strike, expiry, opt_type, iv_atm)
```

- [ ] **Step 4: Run test & static gates**

Run:
```powershell
uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_pricing.py -v
uv run --no-sync python -m ruff check --force-exclude --no-cache strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_pricing.py
uv run --no-sync python -m mypy strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_pricing.py
```
Expected: All tests PASS, 0 ruff errors, 0 mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add strategy/nifty_monthly_rsi/pricing.py tests/test_nifty_monthly_rsi_pricing.py
git commit -m "feat(nifty-monthly-rsi): add skew Black-76 and hybrid parquet option pricers" -- strategy/nifty_monthly_rsi/pricing.py tests/test_nifty_monthly_rsi_pricing.py
```

---

### Task 4: 5-Minute Multi-Month Simulator, NSE Costs & Defined-Risk Margin/ROI (`backtest.py`)

**Files:**
- Create: `strategy/nifty_monthly_rsi/backtest.py`
- Modify: `strategy/nifty_monthly_rsi/__init__.py` (re-export `build_monthly_roi_table`, `estimate_defined_risk_margin`, `load_daily_close_warmup`, `run_monthly_rsi_backtest`)
- Test: `tests/test_nifty_monthly_rsi_backtest.py`

**Interfaces:**
- Consumes: `specs.NiftyMonthlyRsiConfig`, `models.*`, `signals.*`, `strategy.costs.calculate_trade_costs`, `strategy.costs.calculate_long_option_costs`.
- Produces:
  - `estimate_defined_risk_margin(wing_width: float, short_leg_count: int, spot: float, qty: int) -> float`
  - `load_daily_close_warmup(daily_parquet: Path, before_date: date, max_days: int = 120) -> List[float]`
  - `run_monthly_rsi_backtest(bars_5m, provider, cfg=None, prior_daily_closes=None, start_date=None, end_date=None, enter_on_first_day=False) -> Dict[str, Any]`
  - `build_monthly_roi_table(daily_mtm_df, transitions, peak_margin, safe_capital, user_capital=2_000_000.0) -> pd.DataFrame`

- [ ] **Step 1: Write the failing test**

Create `tests/test_nifty_monthly_rsi_backtest.py`:

```python
"""Integration and accounting tests for the NIFTY 50 monthly RSI 5m backtester."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Dict

import pandas as pd
import pytest

from strategy.holidays import is_trading_holiday
from strategy.nifty_monthly_rsi.backtest import (
    build_monthly_roi_table,
    estimate_defined_risk_margin,
    run_monthly_rsi_backtest,
)
from strategy.nifty_monthly_rsi.pricing import SkewBlack76PriceProvider
from strategy.nifty_monthly_rsi.specs import NiftyMonthlyRsiConfig


def _build_synthetic_5m(
    start_d: date,
    end_d: date,
    daily_closes: Dict[date, float],
    gap_opens: Dict[date, float] | None = None,
) -> pd.DataFrame:
    rows = []
    cur = start_d
    last_px = 25000.0
    gaps = gap_opens or {}
    while cur <= end_d:
        if not is_trading_holiday(cur)[0]:
            open_px = gaps.get(cur, last_px)
            target_px = daily_closes.get(cur, open_px)
            for k in range(75):
                dt = datetime.combine(cur, time(9, 15)) + timedelta(minutes=5 * k)
                frac = k / 74.0
                px = open_px + (target_px - open_px) * frac
                rows.append({
                    "date": dt,
                    "open": px,
                    "high": px + 5.0,
                    "low": px - 5.0,
                    "close": px,
                    "volume": 0,
                    "vix": 14.0,
                })
            last_px = target_px
        cur += timedelta(days=1)
    return pd.DataFrame(rows)


def test_defined_risk_margin_matches_zerodha_calibration() -> None:
    m_ic = estimate_defined_risk_margin(wing_width=600.0, short_leg_count=2, spot=25300.0, qty=650)
    assert 950_000.0 <= m_ic <= 1_100_000.0
    m_sp = estimate_defined_risk_margin(wing_width=400.0, short_leg_count=1, spot=25300.0, qty=650)
    assert 520_000.0 <= m_sp <= 620_000.0


def test_backtest_runs_e_plus_1_conversion_t_minus_1_and_conserves_pnl() -> None:
    # Jan 2026 expiry is 2026-01-27 -> E+1 is 2026-01-28 (Feb expiry 2026-02-24, T-1 is 2026-02-23)
    closes_map: Dict[date, float] = {}
    d = date(2026, 1, 27)
    px = 25000.0
    while d <= date(2026, 2, 26):
        if not is_trading_holiday(d)[0]:
            if date(2026, 2, 6) <= d <= date(2026, 2, 16):
                px += 120.0  # rally pushes RSI > 60 -> IC converts to BULL_PUT
            closes_map[d] = px
        d += timedelta(days=1)

    bars = _build_synthetic_5m(date(2026, 1, 27), date(2026, 2, 26), closes_map)
    warmup = [25000.0 + ((-1) ** i) * 40.0 for i in range(30)]
    cfg = NiftyMonthlyRsiConfig(lots=10, lot_size=65, slippage_per_share=0.50)
    prov = SkewBlack76PriceProvider(r=cfg.risk_free_rate, put_skew=cfg.put_skew, call_skew=cfg.call_skew)

    res = run_monthly_rsi_backtest(bars, prov, cfg=cfg, prior_daily_closes=warmup)
    transitions = res["transitions"]
    actions = [t["action"] for t in transitions]

    assert "OPEN_IC" in actions
    assert "CONVERT_TO_BULL_PUT" in actions
    assert "CLOSE_T_MINUS_1" in actions

    # P&L conservation: sum of transition net_pnls equals summary net_pnl
    total_tr_net = round(sum(float(t["net_pnl"]) for t in transitions), 2)
    assert res["summary"].net_pnl == pytest.approx(total_tr_net, abs=0.05)

    roi_df = build_monthly_roi_table(
        res["daily_mtm"],
        transitions,
        peak_margin=res["summary"].peak_margin,
        safe_capital=res["summary"].safe_capital,
        user_capital=2_000_000.0,
    )
    assert not roi_df.empty
    assert "margin_roi_pct" in roi_df.columns
    assert "user_cap_roi_pct" in roi_df.columns


def test_backtest_overnight_gap_through_breakeven_fills_at_market_open_and_dte_lt_5_rolls_past_t_minus_1() -> None:
    # Enter IC on 2026-01-28 (Feb expiry 2026-02-24).
    # Overnight gap +1200 pts on 2026-02-19 (dte=3 < 5) must trigger ROLL_NEXT_MONTH at 09:20
    # into Mar expiry (2026-03-30), and MUST NOT be closed on Feb's T-1 (2026-02-23)!
    closes_map: Dict[date, float] = {}
    d = date(2026, 1, 27)
    while d <= date(2026, 2, 24):
        if not is_trading_holiday(d)[0]:
            closes_map[d] = 26200.0 if d >= date(2026, 2, 19) else 25000.0
        d += timedelta(days=1)

    bars = _build_synthetic_5m(
        date(2026, 1, 27),
        date(2026, 2, 24),
        closes_map,
        gap_opens={date(2026, 2, 19): 26200.0},
    )
    warmup = [25000.0 + ((-1) ** i) * 40.0 for i in range(30)]
    cfg = NiftyMonthlyRsiConfig(lots=10, lot_size=65, slippage_per_share=0.50)
    prov = SkewBlack76PriceProvider(r=cfg.risk_free_rate, put_skew=cfg.put_skew, call_skew=cfg.call_skew)

    res = run_monthly_rsi_backtest(bars, prov, cfg=cfg, prior_daily_closes=warmup)
    rolls = [t for t in res["transitions"] if t["action"] == "ROLL_NEXT_MONTH"]
    assert len(rolls) >= 1
    first_roll = rolls[0]
    assert first_roll["timestamp"].startswith("2026-02-19T09:20")
    assert first_roll["spot"] >= 26190.0  # filled honestly at gapped market price, not fantasy breakeven
    assert first_roll["expiry"] == "2026-03-30"

    # Confirm the rolled Mar position survived past Feb's T-1 (2026-02-23)
    feb_t1_closes = [t for t in res["transitions"] if t["action"] == "CLOSE_T_MINUS_1" and t["trade_date"] == "2026-02-23"]
    assert feb_t1_closes == []
    final_row = res["daily_mtm"].iloc[-1]
    assert final_row["expiry"] == "2026-03-30"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_backtest.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'strategy.nifty_monthly_rsi.backtest'`)

- [ ] **Step 3: Write minimal implementation**

Create `strategy/nifty_monthly_rsi/backtest.py`:

```python
"""Deterministic 5-minute multi-month simulator, NSE costs, and defined-risk ROI analytics."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from strategy.costs import calculate_long_option_costs, calculate_trade_costs
from strategy.nifty_monthly_rsi.models import (
    BacktestSummary,
    MonthlyPositionState,
    OptionLeg,
    OptionPriceProvider,
    TransitionRecord,
)
from strategy.nifty_monthly_rsi.signals import (
    ActionIntent,
    compute_provisional_daily_rsi,
    count_trading_days_to_expiry,
    evaluate_daily_10am_action,
    evaluate_intraday_breakeven_action,
    evaluate_t_minus_1_exit,
    resolve_monthly_expiry,
    select_directional_spread,
    select_iron_condor,
)
from strategy.nifty_monthly_rsi.specs import NiftyMonthlyRsiConfig

_IST = ZoneInfo("Asia/Kolkata")


def estimate_defined_risk_margin(
    wing_width: float,
    short_leg_count: int,
    spot: float,
    qty: int,
) -> float:
    """Estimate Zerodha defined-risk SPAN + Exposure margin (calibrated against SPAN calculator)."""
    if wing_width <= 0 or short_leg_count <= 0 or spot <= 0 or qty <= 0:
        return 0.0
    span_est = 0.93 * wing_width * qty
    exposure_est = 0.02 * short_leg_count * spot * qty
    return round(span_est + exposure_est, 2)


def load_daily_close_warmup(daily_parquet: Path, before_date: date, max_days: int = 120) -> List[float]:
    """Load prior completed NIFTY daily closes strictly before before_date for RSI warmup."""
    if not daily_parquet.exists():
        return []
    df = pd.read_parquet(daily_parquet)
    if df.empty:
        return []
    if "Date" in df.columns:
        dts = pd.to_datetime(df["Date"])
    elif "date" in df.columns:
        dts = pd.to_datetime(df["date"])
    else:
        dts = pd.to_datetime(df.index)
    if dts.dt.tz is not None:
        dts = dts.dt.tz_convert(_IST).dt.tz_localize(None)
    close_col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
    if close_col is None:
        return []
    tmp = pd.DataFrame({"d": dts.dt.date, "c": df[close_col].astype(float)})
    tmp = tmp[tmp["d"] < before_date].dropna().sort_values("d").drop_duplicates(subset=["d"], keep="last")
    return [float(x) for x in tmp["c"].tail(max_days).tolist()]


def _normalize_5m_bars(bars_5m: pd.DataFrame, default_iv: float) -> pd.DataFrame:
    df = bars_5m.copy()
    ts_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else df.columns[0])
    dts = pd.to_datetime(df[ts_col])
    if dts.dt.tz is not None:
        dts = dts.dt.tz_convert(_IST).dt.tz_localize(None)
    df["dt"] = dts
    df["trade_date"] = df["dt"].dt.date
    if "vix" not in df.columns:
        df["vix"] = default_iv * 100.0
    return df.sort_values("dt").drop_duplicates(subset=["dt"], keep="last").reset_index(drop=True)


def _close_legs(
    legs: Sequence[OptionLeg],
    dt: datetime,
    spot: float,
    iv_atm: float,
    qty: int,
    provider: OptionPriceProvider,
    slippage: float,
) -> Tuple[float, float, float, float, int, int]:
    """Close given legs at current provider quotes; return (gross, taxes, slip, net, real_cnt, total_cnt)."""
    gross_tot = 0.0
    taxes_tot = 0.0
    slip_tot = 0.0
    net_tot = 0.0
    real_cnt = 0
    total_cnt = 0
    for leg in legs:
        exp_d = date.fromisoformat(leg.expiry)
        q = provider.quote(dt, spot, leg.strike, exp_d, leg.opt_type, iv_atm)
        total_cnt += 1
        if q.source == "REAL_CHAIN":
            real_cnt += 1
        cost_fn = calculate_trade_costs if leg.side == "SELL" else calculate_long_option_costs
        c = cost_fn(leg.entry_price, q.price, qty, slippage_per_share=slippage)
        gross_tot += float(c["gross_pnl"])
        taxes_tot += float(c["statutory_taxes"])
        slip_tot += float(c["total_slippage"])
        net_tot += float(c["net_pnl"])
    return (
        round(gross_tot, 2),
        round(taxes_tot, 2),
        round(slip_tot, 2),
        round(net_tot, 2),
        real_cnt,
        total_cnt,
    )


def _mark_legs_unrealized(
    legs: Sequence[OptionLeg],
    dt: datetime,
    spot: float,
    iv_atm: float,
    qty: int,
    provider: OptionPriceProvider,
) -> float:
    """Compute mark-to-market unrealized gross P&L across open legs."""
    mtm = 0.0
    for leg in legs:
        exp_d = date.fromisoformat(leg.expiry)
        px = provider.quote(dt, spot, leg.strike, exp_d, leg.opt_type, iv_atm).price
        if leg.side == "SELL":
            mtm += (leg.entry_price - px) * qty
        else:
            mtm += (px - leg.entry_price) * qty
    return round(mtm, 2)


def _open_target_structure(
    structure: str,
    dt: datetime,
    spot: float,
    expiry: date,
    iv_atm: float,
    provider: OptionPriceProvider,
    cfg: NiftyMonthlyRsiConfig,
    recenter_date: Optional[str],
    recenter_count_today: int,
) -> Tuple[MonthlyPositionState, int, int]:
    """Construct and open a new IRON_CONDOR, BULL_PUT, or BEAR_CALL state."""
    if structure == "IRON_CONDOR":
        ic = select_iron_condor(dt, spot, expiry, iv_atm, provider, cfg)
        real_cnt = sum(1 for leg in ic.legs if leg.entry_source == "REAL_CHAIN")
        st = MonthlyPositionState(
            structure="IRON_CONDOR",
            expiry=expiry.isoformat(),
            entry_time=dt.isoformat(),
            entry_spot=round(spot, 2),
            lots=cfg.lots,
            lot_size=cfg.lot_size,
            net_credit=ic.net_credit,
            wing_width=ic.wing_width,
            upper_be=ic.upper_be,
            lower_be=ic.lower_be,
            recenter_date=recenter_date,
            recenter_count_today=recenter_count_today,
            legs=ic.legs,
        )
        return st, real_cnt, len(ic.legs)

    sp = select_directional_spread(structure, dt, spot, expiry, iv_atm, provider, cfg)
    real_cnt = sum(1 for leg in sp.legs if leg.entry_source == "REAL_CHAIN")
    st = MonthlyPositionState(
        structure=sp.structure,
        expiry=expiry.isoformat(),
        entry_time=dt.isoformat(),
        entry_spot=round(spot, 2),
        lots=cfg.lots,
        lot_size=cfg.lot_size,
        net_credit=sp.net_credit,
        wing_width=sp.wing_width,
        upper_be=sp.upper_be,
        lower_be=sp.lower_be,
        recenter_date=recenter_date,
        recenter_count_today=recenter_count_today,
        legs=sp.legs,
    )
    return st, real_cnt, len(sp.legs)


def _apply_intent(
    intent: ActionIntent,
    bar_close_dt: datetime,
    spot: float,
    iv_atm: float,
    state: MonthlyPositionState,
    provider: OptionPriceProvider,
    cfg: NiftyMonthlyRsiConfig,
    is_intraday_be: bool,
    known_trading_days: Optional[AbstractSet[date]] = None,
    known_range: Optional[Tuple[date, date]] = None,
) -> Tuple[MonthlyPositionState, Optional[TransitionRecord]]:
    """Execute a pure ActionIntent on state and return (new_state, optional TransitionRecord)."""
    if intent.action == "HOLD":
        return state, None

    today = bar_close_dt.date()
    today_str = today.isoformat()
    qty = cfg.quantity
    from_struct = state.structure
    rec_date = today_str if is_intraday_be else state.recenter_date
    rec_cnt = (
        (state.recenter_count_today + 1 if state.recenter_date == today_str else 1)
        if is_intraday_be
        else (state.recenter_count_today if state.recenter_date == today_str else 0)
    )

    gross = taxes = slip = net = 0.0
    closed_cnt = 0
    real_legs = 0
    total_legs = 0
    exp_ref = state.expiry or (intent.target_expiry.isoformat() if intent.target_expiry else "")
    dte_ref = (
        count_trading_days_to_expiry(today, date.fromisoformat(exp_ref), known_trading_days, known_range)
        if exp_ref
        else 0
    )

    if intent.action in ("CONVERT_TO_BULL_PUT", "CONVERT_TO_BEAR_CALL"):
        drop_type = "CE" if intent.action == "CONVERT_TO_BULL_PUT" else "PE"
        keep_type = "PE" if drop_type == "CE" else "CE"
        drop_legs = tuple(leg for leg in state.legs if leg.opt_type == drop_type)
        keep_legs = tuple(leg for leg in state.legs if leg.opt_type == keep_type)
        gross, taxes, slip, net, r_c, t_c = _close_legs(
            drop_legs, bar_close_dt, spot, iv_atm, qty, provider, cfg.slippage_per_share
        )
        closed_cnt = len(drop_legs)
        real_legs += r_c
        total_legs += t_c

        short_keep = next(leg for leg in keep_legs if leg.side == "SELL")
        long_keep = next(leg for leg in keep_legs if leg.side == "BUY")
        surv_credit = round(max(0.05, short_keep.entry_price - long_keep.entry_price), 2)
        surv_width = abs(short_keep.strike - long_keep.strike)
        new_upper = round(short_keep.strike + surv_credit, 2) if keep_type == "CE" else None
        new_lower = round(short_keep.strike - surv_credit, 2) if keep_type == "PE" else None
        new_state = MonthlyPositionState(
            structure=intent.target_structure,
            expiry=state.expiry,
            entry_time=state.entry_time,
            entry_spot=state.entry_spot,
            lots=state.lots,
            lot_size=state.lot_size,
            net_credit=surv_credit,
            wing_width=surv_width,
            upper_be=new_upper,
            lower_be=new_lower,
            recenter_date=rec_date,
            recenter_count_today=rec_cnt,
            legs=keep_legs,
        )
    else:
        if state.is_open:
            gross, taxes, slip, net, r_c, t_c = _close_legs(
                state.legs, bar_close_dt, spot, iv_atm, qty, provider, cfg.slippage_per_share
            )
            closed_cnt = len(state.legs)
            real_legs += r_c
            total_legs += t_c

        if intent.action == "CLOSE_T_MINUS_1" or intent.target_structure == "FLAT":
            new_state = MonthlyPositionState.flat(recenter_date=rec_date, recenter_count_today=rec_cnt)
        else:
            assert intent.target_expiry is not None
            new_state, r_o, t_o = _open_target_structure(
                intent.target_structure,
                bar_close_dt,
                spot,
                intent.target_expiry,
                iv_atm,
                provider,
                cfg,
                rec_date,
                rec_cnt,
            )
            real_legs += r_o
            total_legs += t_o
            exp_ref = intent.target_expiry.isoformat()

    record = TransitionRecord(
        timestamp=bar_close_dt.isoformat(),
        trade_date=today_str,
        action=intent.action,
        from_structure=from_struct,
        to_structure=new_state.structure,
        expiry=exp_ref,
        spot=round(spot, 2),
        rsi=round(intent.rsi, 2),
        trading_dte=dte_ref,
        closed_legs=closed_cnt,
        gross_pnl=gross,
        taxes=taxes,
        slippage=slip,
        net_pnl=net,
        real_quote_legs=real_legs,
        total_priced_legs=total_legs,
        reason=intent.reason,
    )
    return new_state, record


def run_monthly_rsi_backtest(
    bars_5m: pd.DataFrame,
    provider: OptionPriceProvider,
    cfg: Optional[NiftyMonthlyRsiConfig] = None,
    prior_daily_closes: Optional[Sequence[float]] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    enter_on_first_day: bool = False,
) -> Dict[str, Any]:
    """Run deterministic 5-minute multi-month simulation of the NIFTY Monthly RSI strategy."""
    c = cfg or NiftyMonthlyRsiConfig()
    df = _normalize_5m_bars(bars_5m, c.default_iv)
    if df.empty:
        empty_summary = BacktestSummary(
            "", "", 0, 0, 0, 0, 0, 0, 0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        return {"transitions": [], "daily_mtm": pd.DataFrame(), "summary": empty_summary}

    all_trade_dates = sorted(df["trade_date"].unique().tolist())
    known_days = frozenset(all_trade_dates)
    known_range = (all_trade_dates[0], all_trade_dates[-1])

    prior_closes: List[float] = [float(x) for x in (prior_daily_closes or [])]
    state = MonthlyPositionState.flat()
    transitions: List[Dict[str, Any]] = []
    daily_rows: List[Dict[str, Any]] = []
    cum_realized = 0.0
    peak_margin = 0.0
    first_sim_expiry: Optional[date] = None

    for raw_date, day_df in df.groupby("trade_date", sort=True):
        assert isinstance(raw_date, date)
        t_date = raw_date
        day_df = day_df.sort_values("dt")
        day_close = float(day_df.iloc[-1]["close"])
        if start_date and t_date < start_date:
            prior_closes.append(day_close)
            continue
        if end_date and t_date > end_date:
            break

        if first_sim_expiry is None:
            first_sim_expiry = resolve_monthly_expiry(t_date, known_days, known_range)
        allow_flat_entry = enter_on_first_day or (t_date > first_sim_expiry)

        checked_10am_today = False
        day_realized_start = cum_realized
        day_peak_margin = 0.0

        for _, row in day_df.iterrows():
            bar_dt = row["dt"].to_pydatetime()
            bar_close_dt = bar_dt + timedelta(minutes=5)
            spot_c = float(row["close"])
            vix_val = float(row["vix"])
            iv_atm = (vix_val / 100.0) if (np.isfinite(vix_val) and vix_val > 0.0) else c.default_iv

            # 1. T-1 mandatory exit (highest priority)
            if state.is_open and bar_close_dt.time() >= c.t_minus_1_exit_time:
                rsi_t1 = compute_provisional_daily_rsi(prior_closes, spot_c, period=c.rsi_period)
                t1_intent = evaluate_t_minus_1_exit(
                    bar_close_dt, state, c, rsi=rsi_t1, known_trading_days=known_days, known_range=known_range
                )
                if t1_intent is not None:
                    state, rec = _apply_intent(
                        t1_intent, bar_close_dt, spot_c, iv_atm, state, provider, c, False, known_days, known_range
                    )
                    if rec is not None:
                        transitions.append(rec.to_dict())
                        cum_realized = round(cum_realized + rec.net_pnl, 2)
                    continue

            # 2. Daily 10:00 AM provisional RSI check (once per day)
            if not checked_10am_today and bar_close_dt.time() >= c.check_time:
                checked_10am_today = True
                rsi_10am = compute_provisional_daily_rsi(prior_closes, spot_c, period=c.rsi_period)
                daily_intent = evaluate_daily_10am_action(
                    bar_close_dt,
                    state,
                    rsi_10am,
                    c,
                    allow_entry_when_flat=allow_flat_entry,
                    known_trading_days=known_days,
                    known_range=known_range,
                )
                if daily_intent.action != "HOLD":
                    state, rec = _apply_intent(
                        daily_intent, bar_close_dt, spot_c, iv_atm, state, provider, c, False, known_days, known_range
                    )
                    if rec is not None:
                        transitions.append(rec.to_dict())
                        cum_realized = round(cum_realized + rec.net_pnl, 2)

            # 3. Intraday 5m breakeven monitor
            if state.is_open and bar_close_dt.time() <= c.t_minus_1_exit_time:
                rsi_now = compute_provisional_daily_rsi(prior_closes, spot_c, period=c.rsi_period)
                be_intent = evaluate_intraday_breakeven_action(
                    bar_close_dt, spot_c, state, rsi_now, c, known_trading_days=known_days, known_range=known_range
                )
                if be_intent is not None:
                    state, rec = _apply_intent(
                        be_intent, bar_close_dt, spot_c, iv_atm, state, provider, c, True, known_days, known_range
                    )
                    if rec is not None:
                        transitions.append(rec.to_dict())
                        cum_realized = round(cum_realized + rec.net_pnl, 2)

            if state.is_open:
                m_cur = estimate_defined_risk_margin(state.wing_width, state.short_leg_count, spot_c, c.quantity)
                day_peak_margin = max(day_peak_margin, m_cur)
                peak_margin = max(peak_margin, m_cur)

        # End-of-day MTM equity snapshot
        last_bar_dt = day_df.iloc[-1]["dt"].to_pydatetime() + timedelta(minutes=5)
        last_vix = float(day_df.iloc[-1]["vix"])
        last_iv = (last_vix / 100.0) if (np.isfinite(last_vix) and last_vix > 0.0) else c.default_iv
        unrealized = (
            _mark_legs_unrealized(state.legs, last_bar_dt, day_close, last_iv, c.quantity, provider)
            if state.is_open
            else 0.0
        )
        total_equity = round(cum_realized + unrealized, 2)
        daily_rows.append({
            "date": t_date.isoformat(),
            "month": t_date.strftime("%Y-%m"),
            "spot_close": round(day_close, 2),
            "structure": state.structure,
            "expiry": state.expiry or "",
            "realized_day_pnl": round(cum_realized - day_realized_start, 2),
            "cum_realized_pnl": cum_realized,
            "unrealized_pnl": unrealized,
            "total_equity": total_equity,
            "day_peak_margin": day_peak_margin,
        })
        prior_closes.append(day_close)

    daily_df = pd.DataFrame(daily_rows)
    if not daily_df.empty:
        daily_df["daily_mtm_pnl"] = daily_df["total_equity"].diff().fillna(daily_df["total_equity"]).round(2)

    summary = _build_summary(transitions, daily_df, peak_margin)
    return {"transitions": transitions, "daily_mtm": daily_df, "summary": summary}


def _build_summary(
    transitions: List[Dict[str, Any]],
    daily_df: pd.DataFrame,
    peak_margin: float,
) -> BacktestSummary:
    if daily_df.empty:
        return BacktestSummary(
            "", "", 0, 0, 0, 0, 0, 0, 0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )

    tr_df = pd.DataFrame(transitions) if transitions else pd.DataFrame()
    gross = round(float(tr_df["gross_pnl"].sum()), 2) if not tr_df.empty else 0.0
    taxes = round(float(tr_df["taxes"].sum()), 2) if not tr_df.empty else 0.0
    slip = round(float(tr_df["slippage"].sum()), 2) if not tr_df.empty else 0.0
    costs = round(taxes + slip, 2)
    net = round(float(tr_df["net_pnl"].sum()), 2) if not tr_df.empty else 0.0
    end_mtm = round(float(daily_df["total_equity"].iloc[-1]), 2)

    eq = daily_df["total_equity"].to_numpy(dtype=float)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    max_dd = round(float(np.max(peak - eq)), 2) if len(eq) > 0 else 0.0
    d_pnl = daily_df["daily_mtm_pnl"].to_numpy(dtype=float)
    sd = float(np.std(d_pnl, ddof=1)) if len(d_pnl) > 1 else 0.0
    sharpe = round((float(np.mean(d_pnl)) / sd) * np.sqrt(252.0), 2) if sd > 0 else 0.0

    monthly_mtm = daily_df.groupby("month")["daily_mtm_pnl"].sum()
    win_months = int((monthly_mtm > 0).sum())
    gw = float(monthly_mtm[monthly_mtm > 0].sum())
    gl = abs(float(monthly_mtm[monthly_mtm < 0].sum()))
    pf = round(gw / gl, 2) if gl > 0 else (99.99 if gw > 0 else 0.0)

    closing_events = int((tr_df["closed_legs"] > 0).sum()) if not tr_df.empty else 0
    early_rolls = int((tr_df["action"] == "ROLL_NEXT_MONTH").sum()) if not tr_df.empty else 0
    be_recenters = int(tr_df["reason"].str.contains("_BE_HIT", na=False).sum()) if not tr_df.empty else 0
    rsi_convs = int(tr_df["action"].isin(("CONVERT_TO_BULL_PUT", "CONVERT_TO_BEAR_CALL")).sum()) if not tr_df.empty else 0

    real_tot = int(tr_df["real_quote_legs"].sum()) if not tr_df.empty else 0
    priced_tot = int(tr_df["total_priced_legs"].sum()) if not tr_df.empty else 0
    real_pct = round((real_tot / priced_tot) * 100.0, 1) if priced_tot > 0 else 0.0

    safe_cap = round(peak_margin + 2.0 * max_dd, 2)
    return BacktestSummary(
        start_date=str(daily_df["date"].iloc[0]),
        end_date=str(daily_df["date"].iloc[-1]),
        months=int(len(monthly_mtm)),
        total_transitions=len(transitions),
        closing_events=closing_events,
        early_rolls=early_rolls,
        breakeven_recenters=be_recenters,
        rsi_conversions=rsi_convs,
        win_months=win_months,
        gross_pnl=gross,
        total_taxes=taxes,
        total_slippage=slip,
        total_costs=costs,
        net_pnl=net,
        end_mtm_equity=end_mtm,
        profit_factor=pf,
        max_drawdown=max_dd,
        ann_sharpe=sharpe,
        peak_margin=round(peak_margin, 2),
        safe_capital=safe_cap,
        real_quote_pct=real_pct,
        worst_day=round(float(np.min(d_pnl)), 2),
        best_day=round(float(np.max(d_pnl)), 2),
    )


def build_monthly_roi_table(
    daily_mtm_df: pd.DataFrame,
    transitions: List[Dict[str, Any]],
    peak_margin: float,
    safe_capital: float,
    user_capital: float = 2_000_000.0,
) -> pd.DataFrame:
    """Build month-by-month MTM + Realized P&L and ROI table across margin, safe, and user capital."""
    if daily_mtm_df.empty:
        return pd.DataFrame()
    tr_df = pd.DataFrame(transitions) if transitions else pd.DataFrame(columns=["trade_date", "action", "net_pnl"])
    if not tr_df.empty:
        tr_df["month"] = tr_df["trade_date"].str.slice(0, 7)

    rows: List[Dict[str, Any]] = []
    cum_mtm = 0.0
    for raw_month, grp in daily_mtm_df.groupby("month", sort=True):
        month = str(raw_month)
        mtm_net = float(grp["daily_mtm_pnl"].sum())
        realized_net = float(grp["realized_day_pnl"].sum())
        m_margin = float(grp["day_peak_margin"].max())
        cum_mtm += mtm_net
        n_adj = int(len(tr_df[tr_df["month"] == month])) if not tr_df.empty else 0
        rows.append({
            "month": month,
            "days": len(grp),
            "events": n_adj,
            "peak_margin_l": round(m_margin / 1e5, 2),
            "realized_pnl": round(realized_net, 0),
            "mtm_pnl": round(mtm_net, 0),
            "cum_mtm_pnl": round(cum_mtm, 0),
            "margin_roi_pct": round((mtm_net / peak_margin) * 100.0, 2) if peak_margin > 0 else 0.0,
            "safe_cap_roi_pct": round((mtm_net / safe_capital) * 100.0, 2) if safe_capital > 0 else 0.0,
            "user_cap_roi_pct": round((mtm_net / user_capital) * 100.0, 2) if user_capital > 0 else 0.0,
        })
    return pd.DataFrame(rows)
```

Update `strategy/nifty_monthly_rsi/__init__.py` to export backtest helpers:

```python
"""NIFTY 50 Monthly RSI(14) 1:1 Iron Condor & Directional Credit Spread package."""
from strategy.nifty_monthly_rsi.backtest import (
    build_monthly_roi_table,
    estimate_defined_risk_margin,
    load_daily_close_warmup,
    run_monthly_rsi_backtest,
)
from strategy.nifty_monthly_rsi.models import (
    BacktestSummary,
    MonthlyPositionState,
    OptionLeg,
    OptionPriceProvider,
    PriceQuote,
    TransitionRecord,
)
from strategy.nifty_monthly_rsi.specs import (
    DEFAULT_LOT_SIZE,
    FREEZE_QTY,
    LAST_THURSDAY_EXPIRY,
    STRIKE_STEP,
    NiftyMonthlyRsiConfig,
)

__all__ = [
    "BacktestSummary",
    "DEFAULT_LOT_SIZE",
    "FREEZE_QTY",
    "LAST_THURSDAY_EXPIRY",
    "MonthlyPositionState",
    "NiftyMonthlyRsiConfig",
    "OptionLeg",
    "OptionPriceProvider",
    "PriceQuote",
    "STRIKE_STEP",
    "TransitionRecord",
    "build_monthly_roi_table",
    "estimate_defined_risk_margin",
    "load_daily_close_warmup",
    "run_monthly_rsi_backtest",
]
```

- [ ] **Step 4: Run test & static gates**

Run:
```powershell
uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_backtest.py -v
uv run --no-sync python -m ruff check --force-exclude --no-cache strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_backtest.py
uv run --no-sync python -m mypy strategy/nifty_monthly_rsi tests/test_nifty_monthly_rsi_backtest.py
```
Expected: All tests PASS, 0 ruff errors, 0 mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add strategy/nifty_monthly_rsi/__init__.py strategy/nifty_monthly_rsi/backtest.py tests/test_nifty_monthly_rsi_backtest.py
git commit -m "feat(nifty-monthly-rsi): add 5m multi-month simulator, NSE costs, and ROI analytics" -- strategy/nifty_monthly_rsi/__init__.py strategy/nifty_monthly_rsi/backtest.py tests/test_nifty_monthly_rsi_backtest.py
```

---

### Task 5: Multi-Parquet Backtest CLI (`scripts/backtest_nifty_monthly_rsi.py`) & Full Quality + Backtest Verification

**Files:**
- Create: `scripts/backtest_nifty_monthly_rsi.py`
- Test: `tests/test_nifty_monthly_rsi_cli.py`

**Interfaces:**
- Consumes: `strategy.nifty_monthly_rsi.*`, `scripts.orb_parquet_data.is_ltp_parquet_schema`.
- Produces:
  - `build_parser() -> argparse.ArgumentParser`
  - `main(args: Optional[Sequence[str]] = None) -> int`

- [ ] **Step 1: Write the failing test**

Create `tests/test_nifty_monthly_rsi_cli.py`:

```python
"""CLI argument validation and smoke tests for scripts/backtest_nifty_monthly_rsi.py."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from scripts.backtest_nifty_monthly_rsi import build_parser, main
from strategy.holidays import is_trading_holiday


def test_cli_smoke_on_synthetic_5m_parquet(tmp_path: Path, capsys) -> None:
    rows = []
    cur = date(2026, 1, 27)
    px = 25000.0
    while cur <= date(2026, 2, 25):
        if not is_trading_holiday(cur)[0]:
            for k in range(75):
                dt = datetime.combine(cur, time(9, 15)) + timedelta(minutes=5 * k)
                rows.append({"date": dt, "open": px, "high": px + 5.0, "low": px - 5.0, "close": px, "volume": 0, "vix": 14.0})
        cur += timedelta(days=1)

    pq_path = tmp_path / "mini_5m.parquet"
    pd.DataFrame(rows).to_parquet(pq_path)
    out_dir = tmp_path / "out"

    parser = build_parser()
    parsed = parser.parse_args(["--data", str(pq_path), "--lots", "10", "--capital", "2000000"])
    assert parsed.lots == 10
    assert parsed.capital == 2_000_000.0

    rc = main([
        "--data", str(pq_path),
        "--daily-warmup", str(tmp_path / "missing_daily.parquet"),
        "--lots", "10",
        "--capital", "2000000",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "NIFTY 50 MONTHLY RSI" in captured
    assert (out_dir / "monthly_roi.csv").exists()
    assert (out_dir / "transitions.csv").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_nifty_monthly_rsi_cli.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.backtest_nifty_monthly_rsi'`)

- [ ] **Step 3: Write minimal implementation**

Create `scripts/backtest_nifty_monthly_rsi.py`:

```python
"""CLI backtester for NIFTY 50 Monthly RSI(14) 1:1 Iron Condor & Directional Credit Spread."""
from __future__ import annotations

import argparse
import contextlib
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.orb_parquet_data import is_ltp_parquet_schema
from strategy.nifty_monthly_rsi.backtest import (
    build_monthly_roi_table,
    load_daily_close_warmup,
    run_monthly_rsi_backtest,
)
from strategy.nifty_monthly_rsi.models import OptionPriceProvider
from strategy.nifty_monthly_rsi.pricing import (
    HybridParquetPriceProvider,
    SkewBlack76PriceProvider,
    load_monthly_chain_from_fmo,
)
from strategy.nifty_monthly_rsi.specs import DEFAULT_LOT_SIZE, NiftyMonthlyRsiConfig

_reconfig = getattr(sys.stdout, "reconfigure", None)
if callable(_reconfig):
    with contextlib.suppress(OSError):
        _reconfig(encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.nifty_monthly_rsi")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backtest NIFTY 50 Monthly RSI(14) 1:1 Iron Condor & Directional Spread"
    )
    parser.add_argument("--data", type=Path, default=Path("data/nifty_vix_5m.parquet"), help="5m spot+VIX or FMO LTP parquet")
    parser.add_argument("--daily-warmup", type=Path, default=Path("data/nifty_daily_10y.parquet"), help="Daily closes parquet for RSI warmup")
    parser.add_argument("--lots", type=int, default=10, help="Number of NIFTY lots (default: 10)")
    parser.add_argument("--lot-size", type=int, default=DEFAULT_LOT_SIZE, help=f"NIFTY lot size (default: {DEFAULT_LOT_SIZE})")
    parser.add_argument("--capital", type=float, default=2_000_000.0, help="User capital in Rs for ROI calculation (default: 20,00,000)")
    parser.add_argument("--rsi-low", type=float, default=40.0)
    parser.add_argument("--rsi-high", type=float, default=60.0)
    parser.add_argument("--target-delta", type=float, default=0.28)
    parser.add_argument("--fresh-spread-width", type=float, default=400.0)
    parser.add_argument("--early-roll-dte", type=int, default=5)
    parser.add_argument("--slippage", type=float, default=0.50, help="Slippage Rs/share per leg (default: 0.50)")
    parser.add_argument("--put-skew", type=float, default=1.5, help="Linear OTM Put IV skew factor (default: 1.5)")
    parser.add_argument("--call-skew", type=float, default=0.5, help="Linear OTM Call IV skew factor (default: 0.5)")
    parser.add_argument("--flat-iv", action="store_true", help="Disable skew (put_skew=0, call_skew=0)")
    parser.add_argument("--enter-on-first-day", action="store_true", help="Enter immediately on first backtest day instead of waiting for E+1")
    parser.add_argument("--sensitivity", action="store_true", help="Also run slippage (0.50/1.00/1.50) and flat-IV ablation table")
    parser.add_argument("--out-dir", type=Path, default=Path("data/nifty_monthly_rsi_backtest"))
    return parser


def _load_data_and_provider(
    data_path: Path,
    cfg: NiftyMonthlyRsiConfig,
) -> Tuple[pd.DataFrame, OptionPriceProvider]:
    base_provider = SkewBlack76PriceProvider(r=cfg.risk_free_rate, put_skew=cfg.put_skew, call_skew=cfg.call_skew)
    if is_ltp_parquet_schema(data_path):
        logger.info("Detected LTP option-chain schema (%s); building hybrid monthly chain...", data_path)
        bars_5m, chain = load_monthly_chain_from_fmo(data_path)
        return bars_5m, HybridParquetPriceProvider(chain=chain, fallback=base_provider)
    bars_5m = pd.read_parquet(data_path)
    return bars_5m, base_provider


def main(args: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args)
    put_skew = 0.0 if parsed.flat_iv else parsed.put_skew
    call_skew = 0.0 if parsed.flat_iv else parsed.call_skew

    cfg = NiftyMonthlyRsiConfig(
        lots=parsed.lots,
        lot_size=parsed.lot_size,
        rsi_low=parsed.rsi_low,
        rsi_high=parsed.rsi_high,
        target_delta=parsed.target_delta,
        fresh_spread_width=parsed.fresh_spread_width,
        early_roll_dte=parsed.early_roll_dte,
        slippage_per_share=parsed.slippage,
        put_skew=put_skew,
        call_skew=call_skew,
    )
    bars_5m, provider = _load_data_and_provider(parsed.data, cfg)
    ts_col = "date" if "date" in bars_5m.columns else bars_5m.columns[0]
    first_d = pd.to_datetime(bars_5m[ts_col]).dt.date.min()
    warmup = load_daily_close_warmup(parsed.daily_warmup, before_date=first_d)

    res = run_monthly_rsi_backtest(
        bars_5m=bars_5m,
        provider=provider,
        cfg=cfg,
        prior_daily_closes=warmup,
        enter_on_first_day=parsed.enter_on_first_day,
    )
    summ = res["summary"]
    roi_df = build_monthly_roi_table(
        res["daily_mtm"],
        res["transitions"],
        peak_margin=summ.peak_margin,
        safe_capital=summ.safe_capital,
        user_capital=parsed.capital,
    )

    print(f"\n=== NIFTY 50 MONTHLY RSI IRON CONDOR / SPREAD ({parsed.data.name}: {summ.start_date} .. {summ.end_date}) ===")
    print(tabulate([summ.to_dict()], headers="keys", tablefmt="github", floatfmt=".2f"))
    print(f"\n=== Month-by-Month ROI (Peak Margin: Rs {summ.peak_margin:,.0f} | Safe Cap: Rs {summ.safe_capital:,.0f} | User Cap: Rs {parsed.capital:,.0f}) ===")
    print(tabulate(roi_df, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

    if parsed.sensitivity:
        sens_rows: List[Dict[str, Any]] = []
        base_ps = parsed.put_skew
        base_cs = parsed.call_skew
        for label, sl, ps, cs in [
            (f"Skew ({base_ps:.1f}/{base_cs:.1f}) @ 0.50 slip", 0.50, base_ps, base_cs),
            (f"Skew ({base_ps:.1f}/{base_cs:.1f}) @ 1.00 slip", 1.00, base_ps, base_cs),
            (f"Skew ({base_ps:.1f}/{base_cs:.1f}) @ 1.50 slip", 1.50, base_ps, base_cs),
            ("Flat IV (0.0/0.0) @ 0.50 slip", 0.50, 0.0, 0.0),
        ]:
            scfg = NiftyMonthlyRsiConfig(
                lots=cfg.lots,
                lot_size=cfg.lot_size,
                rsi_low=cfg.rsi_low,
                rsi_high=cfg.rsi_high,
                target_delta=cfg.target_delta,
                fresh_spread_width=cfg.fresh_spread_width,
                early_roll_dte=cfg.early_roll_dte,
                slippage_per_share=sl,
                put_skew=ps,
                call_skew=cs,
            )
            sub_base = SkewBlack76PriceProvider(r=scfg.risk_free_rate, put_skew=ps, call_skew=cs)
            sub_prov: OptionPriceProvider = (
                HybridParquetPriceProvider(chain=provider.chain, fallback=sub_base)
                if isinstance(provider, HybridParquetPriceProvider)
                else sub_base
            )
            sr = run_monthly_rsi_backtest(
                bars_5m=bars_5m,
                provider=sub_prov,
                cfg=scfg,
                prior_daily_closes=warmup,
                enter_on_first_day=parsed.enter_on_first_day,
            )["summary"]
            sens_rows.append({
                "scenario": label,
                "net_pnl": sr.net_pnl,
                "end_mtm_equity": sr.end_mtm_equity,
                "max_dd": sr.max_drawdown,
                "pf": sr.profit_factor,
                "sharpe": sr.ann_sharpe,
                "peak_margin": sr.peak_margin,
                "roi_on_user_cap_pct": round((sr.end_mtm_equity / parsed.capital) * 100.0, 2) if parsed.capital > 0 else 0.0,
            })
        print("\n=== Slippage & Skew Sensitivity ===")
        print(tabulate(sens_rows, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

    parsed.out_dir.mkdir(parents=True, exist_ok=True)
    roi_df.to_csv(parsed.out_dir / "monthly_roi.csv", index=False)
    pd.DataFrame(res["transitions"]).to_csv(parsed.out_dir / "transitions.csv", index=False)
    res["daily_mtm"].to_csv(parsed.out_dir / "daily_mtm.csv", index=False)
    logger.info("Saved backtest outputs to %s", parsed.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run full repo quality gates & real parquet backtests**

Run:
```powershell
uv run --no-sync python -m ruff check --force-exclude --no-cache strategy/nifty_monthly_rsi scripts/backtest_nifty_monthly_rsi.py tests/test_nifty_monthly_rsi_*.py
uv run --no-sync python -m mypy .
uv run --no-sync python -m pytest -q
uv run --no-sync python scripts/backtest_nifty_monthly_rsi.py --data data/nifty_vix_5m.parquet --lots 10 --capital 2000000 --sensitivity --out-dir data/nifty_monthly_rsi_vix5m
uv run --no-sync python scripts/backtest_nifty_monthly_rsi.py --data final_merged_output.parquet --lots 10 --capital 2000000 --sensitivity --out-dir data/nifty_monthly_rsi_fmo
```
Expected: All lint, mypy, and pytest gates green; both parquet backtests execute cleanly and output complete Monthly ROI & sensitivity tables.

- [ ] **Step 5: Commit**

```powershell
git add scripts/backtest_nifty_monthly_rsi.py tests/test_nifty_monthly_rsi_cli.py
git commit -m "feat(nifty-monthly-rsi): add multi-parquet backtest CLI and smoke tests" -- scripts/backtest_nifty_monthly_rsi.py tests/test_nifty_monthly_rsi_cli.py
```
