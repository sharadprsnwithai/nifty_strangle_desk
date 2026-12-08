"""Typed domain models and configuration for the Stock ORB 4-ITM Option Buyer Desk."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from typing import Any, Dict, List, Optional


def _opt_float(value: Any) -> Optional[float]:
    return float(value) if value is not None else None


def _opt_int(value: Any) -> Optional[int]:
    return int(value) if value is not None else None


def _opt_str(value: Any) -> Optional[str]:
    return str(value) if value is not None else None


def _float_or(value: Any, default: float) -> float:
    return float(value) if value is not None else default


def _int_or(value: Any, default: int) -> int:
    return int(value) if value is not None else default


def _parse_time(value: Any, default: time) -> time:
    if isinstance(value, time):
        return value
    if isinstance(value, str) and value.strip():
        parts = value.strip().split(":")
        hour = int(parts[0])
        minute = int(parts[1])
        second = int(parts[2]) if len(parts) > 2 else 0
        return time(hour, minute, second)
    return default


@dataclass(frozen=True)
class StockOrbConfig:
    """Configuration parameters for the multi-stock ORB 4-ITM option buying desk."""

    lots: int = 1
    max_concurrent: int = 5
    target_pct: float = 0.50
    sl_pct: float = 0.10
    skip_0_1_dte: bool = False
    max_loss_rs: float = 0.0
    entry_cutoff_time: time = time(15, 0)
    exit_cutoff_time: time = time(15, 10)
    use_trend_filters: bool = True
    min_adx: float = 20.0
    use_rsi_filter: bool = True
    order_type: str = "LIMIT"
    limit_buffer_pct: float = 0.05
    candle_buffer_sec: int = 5
    skip_event_days: bool = True
    top_n: int = 20
    min_turnover_cr: float = 100.0
    beta_lookback_days: int = 60
    universe_max_age_days: int = 7

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StockOrbConfig:
        """Build a StockOrbConfig from a mapping, falling back to defaults."""
        raw_use_trend = data.get("use_trend_filters")
        raw_use_rsi = data.get("use_rsi_filter")
        raw_skip_event = data.get("skip_event_days")
        raw_skip_dte = data.get("skip_0_1_dte")
        raw_order_type = data.get("order_type")
        return cls(
            lots=_int_or(data.get("lots"), 1),
            max_concurrent=_int_or(data.get("max_concurrent"), 5),
            target_pct=_float_or(data.get("target_pct"), 0.50),
            sl_pct=_float_or(data.get("sl_pct"), 0.10),
            skip_0_1_dte=bool(raw_skip_dte) if raw_skip_dte is not None else False,
            max_loss_rs=_float_or(data.get("max_loss_rs"), 0.0),
            entry_cutoff_time=_parse_time(data.get("entry_cutoff_time"), time(15, 0)),
            exit_cutoff_time=_parse_time(data.get("exit_cutoff_time"), time(15, 10)),
            use_trend_filters=bool(raw_use_trend) if raw_use_trend is not None else True,
            min_adx=_float_or(data.get("min_adx"), 20.0),
            use_rsi_filter=bool(raw_use_rsi) if raw_use_rsi is not None else True,
            order_type=str(raw_order_type).upper() if raw_order_type is not None else "LIMIT",
            limit_buffer_pct=_float_or(data.get("limit_buffer_pct"), 0.05),
            candle_buffer_sec=_int_or(data.get("candle_buffer_sec"), 5),
            skip_event_days=bool(raw_skip_event) if raw_skip_event is not None else True,
            top_n=_int_or(data.get("top_n"), 20),
            min_turnover_cr=_float_or(data.get("min_turnover_cr"), 100.0),
            beta_lookback_days=_int_or(data.get("beta_lookback_days"), 60),
            universe_max_age_days=_int_or(data.get("universe_max_age_days"), 7),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        return {
            "lots": self.lots,
            "max_concurrent": self.max_concurrent,
            "target_pct": self.target_pct,
            "sl_pct": self.sl_pct,
            "skip_0_1_dte": self.skip_0_1_dte,
            "max_loss_rs": self.max_loss_rs,
            "entry_cutoff_time": self.entry_cutoff_time.strftime("%H:%M:%S"),
            "exit_cutoff_time": self.exit_cutoff_time.strftime("%H:%M:%S"),
            "use_trend_filters": self.use_trend_filters,
            "min_adx": self.min_adx,
            "use_rsi_filter": self.use_rsi_filter,
            "order_type": self.order_type,
            "limit_buffer_pct": self.limit_buffer_pct,
            "candle_buffer_sec": self.candle_buffer_sec,
            "skip_event_days": self.skip_event_days,
            "top_n": self.top_n,
            "min_turnover_cr": self.min_turnover_cr,
            "beta_lookback_days": self.beta_lookback_days,
            "universe_max_age_days": self.universe_max_age_days,
        }


_KNOWN_UNIVERSE_ENTRY_KEYS = frozenset({
    "symbol",
    "nse_token",
    "beta",
    "avg_turnover_cr",
    "last_close",
    "lot_size",
})


@dataclass
class StockUniverseEntry:
    """Screened high-beta liquid F&O stock entry in the trading universe."""

    symbol: str
    nse_token: Optional[int] = None
    beta: float = 0.0
    avg_turnover_cr: float = 0.0
    last_close: float = 0.0
    lot_size: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StockUniverseEntry:
        """Deserialize a stock universe entry while preserving unknown keys."""
        raw_sym = data.get("symbol")
        return cls(
            symbol=str(raw_sym) if raw_sym is not None else "",
            nse_token=_opt_int(data.get("nse_token")),
            beta=_float_or(data.get("beta"), 0.0),
            avg_turnover_cr=_float_or(data.get("avg_turnover_cr"), 0.0),
            last_close=_float_or(data.get("last_close"), 0.0),
            lot_size=_int_or(data.get("lot_size"), 0),
            extra={k: v for k, v in data.items() if k not in _KNOWN_UNIVERSE_ENTRY_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize entry back to a dictionary including preserved extra keys."""
        out: Dict[str, Any] = dict(self.extra)
        out.update({
            "symbol": self.symbol,
            "nse_token": self.nse_token,
            "beta": self.beta,
            "avg_turnover_cr": self.avg_turnover_cr,
            "last_close": self.last_close,
            "lot_size": self.lot_size,
        })
        return out


_KNOWN_UNIVERSE_SNAPSHOT_KEYS = frozenset({
    "updated_at",
    "benchmark",
    "lookback_days",
    "min_turnover_cr",
    "top_n",
    "pinned",
    "excluded",
    "stocks",
})


@dataclass
class UniverseSnapshot:
    """Persisted snapshot of the screened high-beta liquid F&O universe."""

    updated_at: Optional[str] = None
    benchmark: str = "NSE:NIFTY 50"
    lookback_days: int = 60
    min_turnover_cr: float = 100.0
    top_n: int = 20
    pinned: List[str] = field(default_factory=list)
    excluded: List[str] = field(default_factory=list)
    stocks: List[StockUniverseEntry] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> UniverseSnapshot:
        """Deserialize a universe snapshot while preserving unknown keys."""
        raw_benchmark = data.get("benchmark")
        raw_pinned = data.get("pinned")
        raw_excluded = data.get("excluded")
        raw_stocks = data.get("stocks")
        return cls(
            updated_at=_opt_str(data.get("updated_at")),
            benchmark=str(raw_benchmark) if raw_benchmark is not None else "NSE:NIFTY 50",
            lookback_days=_int_or(data.get("lookback_days"), 60),
            min_turnover_cr=_float_or(data.get("min_turnover_cr"), 100.0),
            top_n=_int_or(data.get("top_n"), 20),
            pinned=[str(x) for x in raw_pinned] if isinstance(raw_pinned, list) else [],
            excluded=[str(x) for x in raw_excluded] if isinstance(raw_excluded, list) else [],
            stocks=(
                [StockUniverseEntry.from_dict(item) for item in raw_stocks if isinstance(item, dict)]
                if isinstance(raw_stocks, list)
                else []
            ),
            extra={k: v for k, v in data.items() if k not in _KNOWN_UNIVERSE_SNAPSHOT_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize snapshot back to a dictionary including preserved extra keys."""
        out: Dict[str, Any] = dict(self.extra)
        out.update({
            "updated_at": self.updated_at,
            "benchmark": self.benchmark,
            "lookback_days": self.lookback_days,
            "min_turnover_cr": self.min_turnover_cr,
            "top_n": self.top_n,
            "pinned": list(self.pinned),
            "excluded": list(self.excluded),
            "stocks": [entry.to_dict() for entry in self.stocks],
        })
        return out


_KNOWN_POSITION_KEYS = frozenset({
    "stock",
    "status",
    "trades_today",
    "range_high",
    "range_low",
    "exit_pending_reason",
    "pending_exit_order_id",
    "pending_exit_booked_qty",
    "pending_order_id",
    "pending_symbol",
    "pending_direction",
    "pending_opt_type",
    "pending_quantity",
    "last_adx14",
    "last_rsi5",
    "last_rsi15",
    "symbol",
    "strike",
    "expiry",
    "direction",
    "opt_type",
    "lots",
    "lot_size",
    "tick_size",
    "quantity",
    "entry_price",
    "target_price",
    "sl_price",
    "current_ltp",
    "spot_ltp",
    "entry_time",
    "exit_price",
    "exit_time",
    "exit_reason",
    "realized_pnl",
    "peak_premium",
    "trough_premium",
    "sample_time",
    "sample_quote",
})


@dataclass
class StockPositionState:
    """Lossless per-stock intraday ORB 4-ITM long option position state."""

    stock: str
    status: str = "IDLE"
    trades_today: int = 0
    range_high: Optional[float] = None
    range_low: Optional[float] = None
    exit_pending_reason: Optional[str] = None
    pending_exit_order_id: Optional[str] = None
    pending_exit_booked_qty: int = 0
    pending_order_id: Optional[str] = None
    pending_symbol: Optional[str] = None
    pending_direction: Optional[str] = None
    pending_opt_type: Optional[str] = None
    pending_quantity: int = 0
    last_adx14: float = 0.0
    last_rsi5: float = 50.0
    last_rsi15: float = 50.0
    symbol: Optional[str] = None
    strike: Optional[float] = None
    expiry: Optional[str] = None
    direction: Optional[str] = None
    opt_type: Optional[str] = None
    lots: int = 0
    lot_size: int = 0
    tick_size: float = 0.05
    quantity: int = 0
    entry_price: float = 0.0
    target_price: float = 0.0
    sl_price: float = 0.0
    current_ltp: float = 0.0
    spot_ltp: float = 0.0
    entry_time: Optional[str] = None
    exit_price: float = 0.0
    exit_time: Optional[str] = None
    exit_reason: Optional[str] = None
    realized_pnl: float = 0.0
    peak_premium: Optional[float] = None
    trough_premium: Optional[float] = None
    sample_time: Optional[str] = None
    sample_quote: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls, stock_symbol: str) -> StockPositionState:
        """Create an IDLE position state for a stock symbol."""
        return cls(stock=stock_symbol)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StockPositionState:
        """Deserialize a stock position state while preserving unknown keys."""
        raw_stock = data.get("stock")
        raw_status = data.get("status")
        return cls(
            stock=str(raw_stock) if raw_stock is not None else "",
            status=str(raw_status) if raw_status is not None else "IDLE",
            trades_today=_int_or(data.get("trades_today"), 0),
            range_high=_opt_float(data.get("range_high")),
            range_low=_opt_float(data.get("range_low")),
            exit_pending_reason=_opt_str(data.get("exit_pending_reason")),
            pending_exit_order_id=_opt_str(data.get("pending_exit_order_id")),
            pending_exit_booked_qty=_int_or(data.get("pending_exit_booked_qty"), 0),
            pending_order_id=_opt_str(data.get("pending_order_id")),
            pending_symbol=_opt_str(data.get("pending_symbol")),
            pending_direction=_opt_str(data.get("pending_direction")),
            pending_opt_type=_opt_str(data.get("pending_opt_type")),
            pending_quantity=_int_or(data.get("pending_quantity"), 0),
            last_adx14=_float_or(data.get("last_adx14"), 0.0),
            last_rsi5=_float_or(data.get("last_rsi5"), 50.0),
            last_rsi15=_float_or(data.get("last_rsi15"), 50.0),
            symbol=_opt_str(data.get("symbol")),
            strike=_opt_float(data.get("strike")),
            expiry=_opt_str(data.get("expiry")),
            direction=_opt_str(data.get("direction")),
            opt_type=_opt_str(data.get("opt_type")),
            lots=_int_or(data.get("lots"), 0),
            lot_size=_int_or(data.get("lot_size"), 0),
            tick_size=_float_or(data.get("tick_size"), 0.05),
            quantity=_int_or(data.get("quantity"), 0),
            entry_price=_float_or(data.get("entry_price"), 0.0),
            target_price=_float_or(data.get("target_price"), 0.0),
            sl_price=_float_or(data.get("sl_price"), 0.0),
            current_ltp=_float_or(data.get("current_ltp"), 0.0),
            spot_ltp=_float_or(data.get("spot_ltp"), 0.0),
            entry_time=_opt_str(data.get("entry_time")),
            exit_price=_float_or(data.get("exit_price"), 0.0),
            exit_time=_opt_str(data.get("exit_time")),
            exit_reason=_opt_str(data.get("exit_reason")),
            realized_pnl=_float_or(data.get("realized_pnl"), 0.0),
            peak_premium=_opt_float(data.get("peak_premium")),
            trough_premium=_opt_float(data.get("trough_premium")),
            sample_time=_opt_str(data.get("sample_time")),
            sample_quote=_opt_float(data.get("sample_quote")),
            extra={k: v for k, v in data.items() if k not in _KNOWN_POSITION_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize position state back to a dictionary including preserved extra keys."""
        out: Dict[str, Any] = dict(self.extra)
        out.update({
            "stock": self.stock,
            "status": self.status,
            "trades_today": self.trades_today,
            "range_high": self.range_high,
            "range_low": self.range_low,
            "exit_pending_reason": self.exit_pending_reason,
            "pending_exit_order_id": self.pending_exit_order_id,
            "pending_exit_booked_qty": self.pending_exit_booked_qty,
            "pending_order_id": self.pending_order_id,
            "pending_symbol": self.pending_symbol,
            "pending_direction": self.pending_direction,
            "pending_opt_type": self.pending_opt_type,
            "pending_quantity": self.pending_quantity,
            "last_adx14": self.last_adx14,
            "last_rsi5": self.last_rsi5,
            "last_rsi15": self.last_rsi15,
            "symbol": self.symbol,
            "strike": self.strike,
            "expiry": self.expiry,
            "direction": self.direction,
            "opt_type": self.opt_type,
            "lots": self.lots,
            "lot_size": self.lot_size,
            "tick_size": self.tick_size,
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "target_price": self.target_price,
            "sl_price": self.sl_price,
            "current_ltp": self.current_ltp,
            "spot_ltp": self.spot_ltp,
            "entry_time": self.entry_time,
            "exit_price": self.exit_price,
            "exit_time": self.exit_time,
            "exit_reason": self.exit_reason,
            "realized_pnl": self.realized_pnl,
            "peak_premium": self.peak_premium,
            "trough_premium": self.trough_premium,
            "sample_time": self.sample_time,
            "sample_quote": self.sample_quote,
        })
        return out


_KNOWN_DESK_STATE_KEYS = frozenset({
    "date",
    "mode",
    "realized_pnl",
    "halted_for_day",
    "halt_reason",
    "skipped_event",
    "positions",
})


@dataclass
class StockOrbDeskState:
    """Lossless daily desk state across all tracked F&O stocks."""

    date: str
    mode: str
    realized_pnl: float = 0.0
    halted_for_day: bool = False
    halt_reason: Optional[str] = None
    skipped_event: Optional[str] = None
    positions: Dict[str, StockPositionState] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls, date_str: str, mode: str) -> StockOrbDeskState:
        """Create a fresh empty desk state for the given trading date and mode."""
        return cls(date=date_str, mode=mode)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StockOrbDeskState:
        """Deserialize desk state and nested stock positions while preserving unknown keys."""
        raw_date = data.get("date")
        raw_mode = data.get("mode")
        raw_halted = data.get("halted_for_day")
        raw_positions = data.get("positions")
        positions: Dict[str, StockPositionState] = {}
        if isinstance(raw_positions, dict):
            for sym, pos_raw in raw_positions.items():
                if isinstance(pos_raw, dict):
                    merged = {"stock": sym, **pos_raw} if "stock" not in pos_raw else pos_raw
                    positions[str(sym)] = StockPositionState.from_dict(merged)
        return cls(
            date=str(raw_date) if raw_date is not None else "",
            mode=str(raw_mode) if raw_mode is not None else "PAPER",
            realized_pnl=_float_or(data.get("realized_pnl"), 0.0),
            halted_for_day=bool(raw_halted) if raw_halted is not None else False,
            halt_reason=_opt_str(data.get("halt_reason")),
            skipped_event=_opt_str(data.get("skipped_event")),
            positions=positions,
            extra={k: v for k, v in data.items() if k not in _KNOWN_DESK_STATE_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize desk state back to a dictionary including preserved extra keys."""
        out: Dict[str, Any] = dict(self.extra)
        out.update({
            "date": self.date,
            "mode": self.mode,
            "realized_pnl": self.realized_pnl,
            "halted_for_day": self.halted_for_day,
            "halt_reason": self.halt_reason,
            "skipped_event": self.skipped_event,
            "positions": {sym: pos.to_dict() for sym, pos in self.positions.items()},
        })
        return out
