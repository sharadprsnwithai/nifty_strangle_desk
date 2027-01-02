"""Lossless JSON-serializable config and state models for NIFTY 180 buyer desk."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import time
import math
from typing import Any, Dict, List, Optional

from strategy.nifty_180_buyer.specs import (
    DEFAULT_180_SPECS,
    VALID_MODES,
    VALID_ORDER_TYPES,
    VALID_PRODUCTS,
    VALID_SIDES,
    VALID_STATUSES,
)


def _as_float(data: Dict[str, Any], key: str, default: float) -> float:
    raw = data.get(key)
    return float(raw) if raw is not None else default


def _as_int(data: Dict[str, Any], key: str, default: int) -> int:
    raw = data.get(key)
    return int(raw) if raw is not None else default


def _as_str(data: Dict[str, Any], key: str, default: str) -> str:
    raw = data.get(key)
    return str(raw) if raw is not None else default


_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off", ""})


def _as_bool(data: Dict[str, Any], key: str, default: bool) -> bool:
    raw = data.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in _TRUE_STRINGS:
            return True
        if norm in _FALSE_STRINGS:
            return False
        raise ValueError(f"Invalid boolean value for {key!r}: {raw!r}")
    return bool(raw)


def _merge_extra(extra: Any, known: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(extra) if isinstance(extra, dict) else {}
    out.update(known)
    return out


def _parse_time_value(raw: Any, default: time) -> time:
    if raw is None:
        return default
    if isinstance(raw, time):
        return raw
    if isinstance(raw, str):
        parts = raw.strip().split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid time string: {raw!r}")
        hour = int(parts[0])
        minute = int(parts[1])
        second = int(parts[2]) if len(parts) == 3 else 0
        return time(hour, minute, second)
    raise ValueError(f"Invalid time value: {raw!r}")


def _format_time_value(val: time) -> str:
    if val.second:
        return val.strftime("%H:%M:%S")
    return val.strftime("%H:%M")


@dataclass(frozen=True)
class Nifty180BuyerConfig:
    """Validated runtime configuration for NIFTY 180 breakout option buyer desk."""

    mode: str = "PAPER"
    product: str = "MIS"
    lots: int = DEFAULT_180_SPECS.lots
    entry_threshold: float = DEFAULT_180_SPECS.entry_threshold
    max_entry_price: float = DEFAULT_180_SPECS.max_entry_price
    min_watch_price: float = DEFAULT_180_SPECS.min_watch_price
    sl_points: float = DEFAULT_180_SPECS.sl_points
    tp_points: float = DEFAULT_180_SPECS.tp_points
    watch_time: time = time(9, 25)
    entry_time: time = time(9, 30)
    entry_grace_seconds: int = DEFAULT_180_SPECS.entry_grace_seconds
    exit_time: time = time(9, 50)
    hold_minutes: int = DEFAULT_180_SPECS.hold_minutes
    require_open_dir: bool = DEFAULT_180_SPECS.require_open_dir
    max_open_ext_pct: float = DEFAULT_180_SPECS.max_open_ext_pct
    spot_momentum_minutes: int = DEFAULT_180_SPECS.spot_momentum_minutes
    opp_decay_max_ratio: float = DEFAULT_180_SPECS.opp_decay_max_ratio
    be_trigger_points: float = DEFAULT_180_SPECS.be_trigger_points
    be_offset_points: float = DEFAULT_180_SPECS.be_offset_points
    stall_exit_minutes: int = DEFAULT_180_SPECS.stall_exit_minutes
    stall_min_gain: float = DEFAULT_180_SPECS.stall_min_gain
    poll_seconds: int = 5
    order_type: str = "LIMIT"
    limit_buffer_pct: float = 0.05
    order_timeout_seconds: int = 20
    min_oi: int = 0
    max_spread_pct: float = 0.05
    scan_strikes_each_side: int = 12
    skip_dte0: bool = False
    vix_min_level: float = 0.0
    vix_max_level: float = 0.0
    vix_ma_days: int = 0
    skip_event_days: bool = False
    ignore_holidays: bool = False
    telegram_enabled: bool = True
    state_file: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm_mode = self.mode.strip().upper()
        norm_product = self.product.strip().upper()
        norm_order_type = self.order_type.strip().upper()
        object.__setattr__(self, "mode", norm_mode)
        object.__setattr__(self, "product", norm_product)
        object.__setattr__(self, "order_type", norm_order_type)

        if norm_mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {norm_mode!r}")
        if norm_product not in VALID_PRODUCTS:
            raise ValueError(f"product must be one of {sorted(VALID_PRODUCTS)}, got {norm_product!r}")
        if norm_order_type not in VALID_ORDER_TYPES:
            raise ValueError(f"order_type must be one of {sorted(VALID_ORDER_TYPES)}, got {norm_order_type!r}")
        if self.lots < 1:
            raise ValueError(f"lots must be >= 1, got {self.lots}")
        if self.entry_threshold <= 0:
            raise ValueError(f"entry_threshold must be > 0, got {self.entry_threshold}")
        if self.max_entry_price < self.entry_threshold:
            raise ValueError(
                f"max_entry_price ({self.max_entry_price}) must be >= entry_threshold ({self.entry_threshold})"
            )
        if self.min_watch_price < 0 or self.min_watch_price > self.entry_threshold:
            raise ValueError(
                f"min_watch_price ({self.min_watch_price}) must be in [0, entry_threshold ({self.entry_threshold})]"
            )
        if self.sl_points <= 0:
            raise ValueError(f"sl_points must be > 0, got {self.sl_points}")
        if self.tp_points <= 0:
            raise ValueError(f"tp_points must be > 0, got {self.tp_points}")
        if not (self.watch_time < self.entry_time < self.exit_time):
            raise ValueError(
                f"Required watch_time ({self.watch_time}) < entry_time ({self.entry_time}) < exit_time ({self.exit_time})"
            )
        if self.entry_grace_seconds < 5:
            raise ValueError(f"entry_grace_seconds must be >= 5, got {self.entry_grace_seconds}")
        if self.hold_minutes < 0:
            raise ValueError(f"hold_minutes must be >= 0, got {self.hold_minutes}")
        if self.max_open_ext_pct < 0:
            raise ValueError(f"max_open_ext_pct must be >= 0, got {self.max_open_ext_pct}")
        if self.spot_momentum_minutes < 0:
            raise ValueError(f"spot_momentum_minutes must be >= 0, got {self.spot_momentum_minutes}")
        if self.opp_decay_max_ratio < 0 or not math.isfinite(self.opp_decay_max_ratio):
            raise ValueError(f"opp_decay_max_ratio must be finite and >= 0, got {self.opp_decay_max_ratio}")
        if self.be_trigger_points < 0:
            raise ValueError(f"be_trigger_points must be >= 0, got {self.be_trigger_points}")
        if self.be_trigger_points > 0 and self.be_offset_points > self.be_trigger_points:
            raise ValueError(
                f"be_offset_points ({self.be_offset_points}) must be <= be_trigger_points ({self.be_trigger_points})"
            )
        if self.stall_exit_minutes < 0:
            raise ValueError(f"stall_exit_minutes must be >= 0, got {self.stall_exit_minutes}")
        if not math.isfinite(self.stall_min_gain):
            raise ValueError(f"stall_min_gain must be finite, got {self.stall_min_gain}")
        if self.poll_seconds < 1:
            raise ValueError(f"poll_seconds must be >= 1, got {self.poll_seconds}")
        if self.limit_buffer_pct < 0:
            raise ValueError(f"limit_buffer_pct must be >= 0, got {self.limit_buffer_pct}")
        if self.order_timeout_seconds < 1:
            raise ValueError(f"order_timeout_seconds must be >= 1, got {self.order_timeout_seconds}")
        if self.min_oi < 0:
            raise ValueError(f"min_oi must be >= 0, got {self.min_oi}")
        if self.max_spread_pct < 0:
            raise ValueError(f"max_spread_pct must be >= 0, got {self.max_spread_pct}")
        if self.scan_strikes_each_side < 1:
            raise ValueError(f"scan_strikes_each_side must be >= 1, got {self.scan_strikes_each_side}")
        if self.vix_min_level < 0:
            raise ValueError(f"vix_min_level must be >= 0, got {self.vix_min_level}")
        if self.vix_max_level < 0:
            raise ValueError(f"vix_max_level must be >= 0, got {self.vix_max_level}")
        if self.vix_min_level > 0 and self.vix_max_level > 0 and self.vix_min_level > self.vix_max_level:
            raise ValueError(
                f"vix_min_level ({self.vix_min_level}) must be <= vix_max_level ({self.vix_max_level})"
            )
        if self.vix_ma_days < 0:
            raise ValueError(f"vix_ma_days must be >= 0, got {self.vix_ma_days}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Nifty180BuyerConfig":
        known = {
            "mode",
            "product",
            "lots",
            "entry_threshold",
            "max_entry_price",
            "min_watch_price",
            "sl_points",
            "tp_points",
            "watch_time",
            "entry_time",
            "entry_grace_seconds",
            "exit_time",
            "hold_minutes",
            "require_open_dir",
            "max_open_ext_pct",
            "spot_momentum_minutes",
            "opp_decay_max_ratio",
            "be_trigger_points",
            "be_offset_points",
            "stall_exit_minutes",
            "stall_min_gain",
            "poll_seconds",
            "order_type",
            "limit_buffer_pct",
            "order_timeout_seconds",
            "min_oi",
            "max_spread_pct",
            "scan_strikes_each_side",
            "skip_dte0",
            "vix_min_level",
            "vix_max_level",
            "vix_ma_days",
            "skip_event_days",
            "ignore_holidays",
            "telegram_enabled",
            "state_file",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            mode=_as_str(data, "mode", "PAPER"),
            product=_as_str(data, "product", "MIS"),
            lots=_as_int(data, "lots", DEFAULT_180_SPECS.lots),
            entry_threshold=_as_float(data, "entry_threshold", DEFAULT_180_SPECS.entry_threshold),
            max_entry_price=_as_float(data, "max_entry_price", DEFAULT_180_SPECS.max_entry_price),
            min_watch_price=_as_float(data, "min_watch_price", DEFAULT_180_SPECS.min_watch_price),
            sl_points=_as_float(data, "sl_points", DEFAULT_180_SPECS.sl_points),
            tp_points=_as_float(data, "tp_points", DEFAULT_180_SPECS.tp_points),
            watch_time=_parse_time_value(data.get("watch_time"), time(9, 25)),
            entry_time=_parse_time_value(data.get("entry_time"), time(9, 30)),
            entry_grace_seconds=_as_int(data, "entry_grace_seconds", DEFAULT_180_SPECS.entry_grace_seconds),
            exit_time=_parse_time_value(data.get("exit_time"), time(9, 50)),
            hold_minutes=_as_int(data, "hold_minutes", DEFAULT_180_SPECS.hold_minutes),
            require_open_dir=_as_bool(data, "require_open_dir", DEFAULT_180_SPECS.require_open_dir),
            max_open_ext_pct=_as_float(data, "max_open_ext_pct", DEFAULT_180_SPECS.max_open_ext_pct),
            spot_momentum_minutes=_as_int(data, "spot_momentum_minutes", DEFAULT_180_SPECS.spot_momentum_minutes),
            opp_decay_max_ratio=_as_float(data, "opp_decay_max_ratio", DEFAULT_180_SPECS.opp_decay_max_ratio),
            be_trigger_points=_as_float(data, "be_trigger_points", DEFAULT_180_SPECS.be_trigger_points),
            be_offset_points=_as_float(data, "be_offset_points", DEFAULT_180_SPECS.be_offset_points),
            stall_exit_minutes=_as_int(data, "stall_exit_minutes", DEFAULT_180_SPECS.stall_exit_minutes),
            stall_min_gain=_as_float(data, "stall_min_gain", DEFAULT_180_SPECS.stall_min_gain),
            poll_seconds=_as_int(data, "poll_seconds", 5),
            order_type=_as_str(data, "order_type", "LIMIT"),
            limit_buffer_pct=_as_float(data, "limit_buffer_pct", 0.05),
            order_timeout_seconds=_as_int(data, "order_timeout_seconds", 20),
            min_oi=_as_int(data, "min_oi", 0),
            max_spread_pct=_as_float(data, "max_spread_pct", 0.05),
            scan_strikes_each_side=_as_int(data, "scan_strikes_each_side", 12),
            skip_dte0=_as_bool(data, "skip_dte0", False),
            vix_min_level=_as_float(data, "vix_min_level", 0.0),
            vix_max_level=_as_float(data, "vix_max_level", 0.0),
            vix_ma_days=_as_int(data, "vix_ma_days", 0),
            skip_event_days=_as_bool(data, "skip_event_days", False),
            ignore_holidays=_as_bool(data, "ignore_holidays", False),
            telegram_enabled=_as_bool(data, "telegram_enabled", True),
            state_file=_as_str(data, "state_file", ""),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        known = asdict(self)
        extra = known.pop("extra", {})
        known["watch_time"] = _format_time_value(self.watch_time)
        known["entry_time"] = _format_time_value(self.entry_time)
        known["exit_time"] = _format_time_value(self.exit_time)
        return _merge_extra(extra, known)


@dataclass
class WatchCandidate:
    """Option contract selected at 09:25 below the 180 entry threshold."""

    side: str
    symbol: str
    strike: float
    expiry: str
    lot_size: int
    tick_size: float
    watch_price: float
    captured_at: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.side = self.side.strip().upper()
        if self.side not in VALID_SIDES:
            raise ValueError(f"side must be CE or PE, got {self.side!r}")
        if self.lot_size < 1:
            raise ValueError(f"lot_size must be >= 1, got {self.lot_size}")
        if self.tick_size <= 0:
            raise ValueError(f"tick_size must be > 0, got {self.tick_size}")
        if self.watch_price < 0:
            raise ValueError(f"watch_price must be >= 0, got {self.watch_price}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WatchCandidate":
        known = {
            "side",
            "symbol",
            "strike",
            "expiry",
            "lot_size",
            "tick_size",
            "watch_price",
            "captured_at",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            side=_as_str(data, "side", "CE"),
            symbol=_as_str(data, "symbol", ""),
            strike=_as_float(data, "strike", 0.0),
            expiry=_as_str(data, "expiry", ""),
            lot_size=_as_int(data, "lot_size", DEFAULT_180_SPECS.default_lot_size),
            tick_size=_as_float(data, "tick_size", 0.05),
            watch_price=_as_float(data, "watch_price", 0.0),
            captured_at=_as_str(data, "captured_at", ""),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        known = asdict(self)
        extra = known.pop("extra", {})
        return _merge_extra(extra, known)


@dataclass
class Long180Position:
    """Active or closing long NIFTY option position tracked by the desk."""

    symbol: str
    opt_type: str
    strike: float
    expiry: str
    lots: int
    lot_size: int
    tick_size: float
    target_qty: int
    filled_qty: int
    entry_price: float
    sl_price: float
    tp_price: float
    watch_price: float
    trigger_price: float
    product: str = "MIS"
    order_id: str = ""
    exit_order_id: str = ""
    exit_filled_qty: int = 0
    exit_price: float = 0.0
    exit_time: str = ""
    exit_reason: str = ""
    pending_exit_reason: str = ""
    unresolved_order_id: str = ""
    unresolved_order_side: str = ""
    unresolved_recorded_qty: int = 0
    unresolved_recorded_px: float = 0.0
    last_bid: float = 0.0
    last_ltp: float = 0.0
    observed_high: float = 0.0
    observed_low: float = 0.0
    entry_time: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.opt_type = self.opt_type.strip().upper()
        self.product = self.product.strip().upper()
        if self.opt_type not in VALID_SIDES:
            raise ValueError(f"opt_type must be CE or PE, got {self.opt_type!r}")
        if self.product not in VALID_PRODUCTS:
            raise ValueError(f"product must be one of {sorted(VALID_PRODUCTS)}, got {self.product!r}")
        if self.lots < 0:
            raise ValueError(f"lots must be >= 0, got {self.lots}")
        if self.lot_size < 1:
            raise ValueError(f"lot_size must be >= 1, got {self.lot_size}")
        if self.tick_size <= 0:
            raise ValueError(f"tick_size must be > 0, got {self.tick_size}")
        if self.target_qty < 0 or self.filled_qty < 0 or self.exit_filled_qty < 0:
            raise ValueError("Quantities must be non-negative")
        if self.unresolved_recorded_qty < 0:
            raise ValueError("unresolved_recorded_qty must be non-negative")

    @property
    def remaining_qty(self) -> int:
        return max(0, self.filled_qty - self.exit_filled_qty)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Long180Position":
        known = {
            "symbol",
            "opt_type",
            "strike",
            "expiry",
            "lots",
            "lot_size",
            "tick_size",
            "target_qty",
            "filled_qty",
            "entry_price",
            "sl_price",
            "tp_price",
            "watch_price",
            "trigger_price",
            "product",
            "order_id",
            "exit_order_id",
            "exit_filled_qty",
            "exit_price",
            "exit_time",
            "exit_reason",
            "pending_exit_reason",
            "unresolved_order_id",
            "unresolved_order_side",
            "unresolved_recorded_qty",
            "unresolved_recorded_px",
            "last_bid",
            "last_ltp",
            "observed_high",
            "observed_low",
            "entry_time",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            symbol=_as_str(data, "symbol", ""),
            opt_type=_as_str(data, "opt_type", "CE"),
            strike=_as_float(data, "strike", 0.0),
            expiry=_as_str(data, "expiry", ""),
            lots=_as_int(data, "lots", 0),
            lot_size=_as_int(data, "lot_size", DEFAULT_180_SPECS.default_lot_size),
            tick_size=_as_float(data, "tick_size", 0.05),
            target_qty=_as_int(data, "target_qty", 0),
            filled_qty=_as_int(data, "filled_qty", 0),
            entry_price=_as_float(data, "entry_price", 0.0),
            sl_price=_as_float(data, "sl_price", 0.0),
            tp_price=_as_float(data, "tp_price", 0.0),
            watch_price=_as_float(data, "watch_price", 0.0),
            trigger_price=_as_float(data, "trigger_price", 0.0),
            product=_as_str(data, "product", "MIS"),
            order_id=_as_str(data, "order_id", ""),
            exit_order_id=_as_str(data, "exit_order_id", ""),
            exit_filled_qty=_as_int(data, "exit_filled_qty", 0),
            exit_price=_as_float(data, "exit_price", 0.0),
            exit_time=_as_str(data, "exit_time", ""),
            exit_reason=_as_str(data, "exit_reason", ""),
            pending_exit_reason=_as_str(data, "pending_exit_reason", ""),
            unresolved_order_id=_as_str(data, "unresolved_order_id", ""),
            unresolved_order_side=_as_str(data, "unresolved_order_side", ""),
            unresolved_recorded_qty=_as_int(data, "unresolved_recorded_qty", 0),
            unresolved_recorded_px=_as_float(data, "unresolved_recorded_px", 0.0),
            last_bid=_as_float(data, "last_bid", 0.0),
            last_ltp=_as_float(data, "last_ltp", 0.0),
            observed_high=_as_float(data, "observed_high", 0.0),
            observed_low=_as_float(data, "observed_low", 0.0),
            entry_time=_as_str(data, "entry_time", ""),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        known = asdict(self)
        extra = known.pop("extra", {})
        return _merge_extra(extra, known)


@dataclass
class Nifty180BuyerState:
    """Lossless JSON-persisted intraday state for NIFTY 180 buyer desk."""

    date: str = ""
    mode: str = "PAPER"
    status: str = "IDLE"
    watch_ce: Optional[WatchCandidate] = None
    watch_pe: Optional[WatchCandidate] = None
    open_spot: float = 0.0
    spot_history: Dict[str, float] = field(default_factory=dict)
    triggered_date: str = ""
    position: Optional[Long180Position] = None
    closed_trades: List[Dict[str, Any]] = field(default_factory=list)
    realized_pnl: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mode = self.mode.strip().upper() or "PAPER"
        self.status = self.status.strip().upper() or "IDLE"
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {self.mode!r}")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"status must be one of {sorted(VALID_STATUSES)}, got {self.status!r}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Nifty180BuyerState":
        known = {
            "date",
            "mode",
            "status",
            "watch_ce",
            "watch_pe",
            "open_spot",
            "spot_history",
            "triggered_date",
            "position",
            "closed_trades",
            "realized_pnl",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_watch_ce = data.get("watch_ce")
        raw_watch_pe = data.get("watch_pe")
        raw_pos = data.get("position")
        raw_closed = data.get("closed_trades")
        closed_list = [dict(item) for item in raw_closed if isinstance(item, dict)] if isinstance(raw_closed, list) else []
        raw_spot_hist = data.get("spot_history")
        spot_hist: Dict[str, float] = {}
        if isinstance(raw_spot_hist, dict):
            for raw_ts, raw_px in raw_spot_hist.items():
                if not isinstance(raw_ts, str) or not raw_ts.strip():
                    continue
                try:
                    px = float(raw_px)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(px) and px > 0.0:
                    spot_hist[raw_ts.strip()] = px

        return cls(
            date=_as_str(data, "date", ""),
            mode=_as_str(data, "mode", "PAPER"),
            status=_as_str(data, "status", "IDLE"),
            watch_ce=WatchCandidate.from_dict(raw_watch_ce) if isinstance(raw_watch_ce, dict) else None,
            watch_pe=WatchCandidate.from_dict(raw_watch_pe) if isinstance(raw_watch_pe, dict) else None,
            open_spot=_as_float(data, "open_spot", 0.0),
            spot_history=spot_hist,
            triggered_date=_as_str(data, "triggered_date", ""),
            position=Long180Position.from_dict(raw_pos) if isinstance(raw_pos, dict) else None,
            closed_trades=closed_list,
            realized_pnl=_as_float(data, "realized_pnl", 0.0),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        known: Dict[str, Any] = {
            "date": self.date,
            "mode": self.mode,
            "status": self.status,
            "watch_ce": self.watch_ce.to_dict() if self.watch_ce is not None else None,
            "watch_pe": self.watch_pe.to_dict() if self.watch_pe is not None else None,
            "open_spot": self.open_spot,
            "spot_history": dict(self.spot_history),
            "triggered_date": self.triggered_date,
            "position": self.position.to_dict() if self.position is not None else None,
            "closed_trades": [dict(item) for item in self.closed_trades],
            "realized_pnl": self.realized_pnl,
        }
        return _merge_extra(self.extra, known)
