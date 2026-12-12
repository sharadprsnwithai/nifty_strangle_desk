"""Lossless JSON-serializable configuration and state models for MCX GOLDM spreads."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class McxSpreadConfig:
    """Runtime configuration for the GOLDM Final-10-DTE credit spread desk."""

    symbol: str = "GOLDM"
    lots: int = 2
    mode: str = "PAPER"
    product: str = "NRML"
    dte_min: int = 4
    dte_max: int = 10
    entry_time_ist: str = "18:00"
    tp_pct: float = 0.50
    sl_mult: float = 2.0
    block_reentry_on_sl: bool = False
    one_trade_per_expiry: bool = False
    max_spread_pct: float = 0.015
    min_oi: int = 100
    min_credit_width_ratio: float = 0.05
    min_credit_abs: float = 10.0
    poll_interval_sec: int = 60
    ignore_holidays: bool = False
    state_file: str = "data/mcx_goldm_spread_state.json"
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "McxSpreadConfig":
        known = {
            "symbol",
            "lots",
            "mode",
            "product",
            "dte_min",
            "dte_max",
            "entry_time_ist",
            "tp_pct",
            "sl_mult",
            "block_reentry_on_sl",
            "one_trade_per_expiry",
            "max_spread_pct",
            "min_oi",
            "min_credit_width_ratio",
            "min_credit_abs",
            "poll_interval_sec",
            "ignore_holidays",
            "state_file",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_lots = data.get("lots")
        raw_dte_min = data.get("dte_min")
        raw_dte_max = data.get("dte_max")
        raw_tp = data.get("tp_pct")
        raw_sl = data.get("sl_mult")
        raw_spread = data.get("max_spread_pct")
        raw_oi = data.get("min_oi")
        raw_ratio = data.get("min_credit_width_ratio")
        raw_abs = data.get("min_credit_abs")
        raw_poll = data.get("poll_interval_sec")
        return cls(
            symbol=str(data.get("symbol", "GOLDM")).upper(),
            lots=int(raw_lots) if raw_lots is not None else 2,
            mode=str(data.get("mode", "PAPER")).upper(),
            product=str(data.get("product", "NRML")).upper(),
            dte_min=int(raw_dte_min) if raw_dte_min is not None else 4,
            dte_max=int(raw_dte_max) if raw_dte_max is not None else 10,
            entry_time_ist=str(data.get("entry_time_ist", "18:00")),
            tp_pct=float(raw_tp) if raw_tp is not None else 0.50,
            sl_mult=float(raw_sl) if raw_sl is not None else 2.0,
            block_reentry_on_sl=bool(data.get("block_reentry_on_sl", False)),
            one_trade_per_expiry=bool(data.get("one_trade_per_expiry", False)),
            max_spread_pct=float(raw_spread) if raw_spread is not None else 0.015,
            min_oi=int(raw_oi) if raw_oi is not None else 100,
            min_credit_width_ratio=float(raw_ratio) if raw_ratio is not None else 0.05,
            min_credit_abs=float(raw_abs) if raw_abs is not None else 10.0,
            poll_interval_sec=int(raw_poll) if raw_poll is not None else 60,
            ignore_holidays=bool(data.get("ignore_holidays", False)),
            state_file=str(data.get("state_file", "data/mcx_goldm_spread_state.json")),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out.update(extra)
        return out


@dataclass
class SpreadPositionState:
    """Lossless JSON-persisted spread lifecycle state across restarts."""

    status: str = "IDLE"
    mode: str = ""
    symbol: str = "GOLDM"
    direction: str = ""
    opt_type: str = ""
    opt_expiry: str = ""
    fut_symbol: str = ""
    short_tsym: str = ""
    long_tsym: str = ""
    short_strike: float = 0.0
    long_strike: float = 0.0
    lots: int = 0
    long_filled_qty: int = 0
    short_filled_qty: int = 0
    contract_multiplier: int = 10
    short_entry_price: float = 0.0
    long_entry_price: float = 0.0
    short_exit_price: float = 0.0
    long_exit_price: float = 0.0
    short_exit_filled_qty: int = 0
    long_exit_filled_qty: int = 0
    entry_credit: float = 0.0
    entry_fee: float = 0.0
    entry_time: str = ""
    long_order_id: str = ""
    short_order_id: str = ""
    exit_short_order_id: str = ""
    exit_long_order_id: str = ""
    unresolved_order_id: str = ""
    unresolved_order_side: str = ""
    pending_exit_reason: str = ""
    last_spot: float = 0.0
    last_spread_buyback: float = 0.0
    last_checked_at: str = ""
    blocked_expiry: str = ""
    closed_trades: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpreadPositionState":
        known = {
            "status",
            "mode",
            "symbol",
            "direction",
            "opt_type",
            "opt_expiry",
            "fut_symbol",
            "short_tsym",
            "long_tsym",
            "short_strike",
            "long_strike",
            "lots",
            "long_filled_qty",
            "short_filled_qty",
            "contract_multiplier",
            "short_entry_price",
            "long_entry_price",
            "short_exit_price",
            "long_exit_price",
            "short_exit_filled_qty",
            "long_exit_filled_qty",
            "entry_credit",
            "entry_fee",
            "entry_time",
            "long_order_id",
            "short_order_id",
            "exit_short_order_id",
            "exit_long_order_id",
            "unresolved_order_id",
            "unresolved_order_side",
            "pending_exit_reason",
            "last_spot",
            "last_spread_buyback",
            "last_checked_at",
            "blocked_expiry",
            "closed_trades",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_closed = data.get("closed_trades")
        closed_list = list(raw_closed) if isinstance(raw_closed, list) else []
        return cls(
            status=str(data.get("status", "IDLE")),
            mode=str(data.get("mode", "")),
            symbol=str(data.get("symbol", "GOLDM")),
            direction=str(data.get("direction", "")),
            opt_type=str(data.get("opt_type", "")),
            opt_expiry=str(data.get("opt_expiry", "")),
            fut_symbol=str(data.get("fut_symbol", "")),
            short_tsym=str(data.get("short_tsym", "")),
            long_tsym=str(data.get("long_tsym", "")),
            short_strike=float(data.get("short_strike", 0.0) or 0.0),
            long_strike=float(data.get("long_strike", 0.0) or 0.0),
            lots=int(data.get("lots", 0) or 0),
            long_filled_qty=int(data.get("long_filled_qty", 0) or 0),
            short_filled_qty=int(data.get("short_filled_qty", 0) or 0),
            contract_multiplier=int(data.get("contract_multiplier", 10) or 10),
            short_entry_price=float(data.get("short_entry_price", 0.0) or 0.0),
            long_entry_price=float(data.get("long_entry_price", 0.0) or 0.0),
            short_exit_price=float(data.get("short_exit_price", 0.0) or 0.0),
            long_exit_price=float(data.get("long_exit_price", 0.0) or 0.0),
            short_exit_filled_qty=int(data.get("short_exit_filled_qty", 0) or 0),
            long_exit_filled_qty=int(data.get("long_exit_filled_qty", 0) or 0),
            entry_credit=float(data.get("entry_credit", 0.0) or 0.0),
            entry_fee=float(data.get("entry_fee", 0.0) or 0.0),
            entry_time=str(data.get("entry_time", "")),
            long_order_id=str(data.get("long_order_id", "")),
            short_order_id=str(data.get("short_order_id", "")),
            exit_short_order_id=str(data.get("exit_short_order_id", "")),
            exit_long_order_id=str(data.get("exit_long_order_id", "")),
            unresolved_order_id=str(data.get("unresolved_order_id", "")),
            unresolved_order_side=str(data.get("unresolved_order_side", "")),
            pending_exit_reason=str(data.get("pending_exit_reason", "")),
            last_spot=float(data.get("last_spot", 0.0) or 0.0),
            last_spread_buyback=float(data.get("last_spread_buyback", 0.0) or 0.0),
            last_checked_at=str(data.get("last_checked_at", "")),
            blocked_expiry=str(data.get("blocked_expiry", "")),
            closed_trades=closed_list,
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out.update(extra)
        return out

    def reset_active_leg(self) -> None:
        """Clear active spread fields while preserving closed_trades and extra metadata."""
        self.status = "IDLE"
        self.direction = ""
        self.opt_type = ""
        self.opt_expiry = ""
        self.fut_symbol = ""
        self.short_tsym = ""
        self.long_tsym = ""
        self.short_strike = 0.0
        self.long_strike = 0.0
        self.lots = 0
        self.long_filled_qty = 0
        self.short_filled_qty = 0
        self.short_entry_price = 0.0
        self.long_entry_price = 0.0
        self.short_exit_price = 0.0
        self.long_exit_price = 0.0
        self.short_exit_filled_qty = 0
        self.long_exit_filled_qty = 0
        self.entry_credit = 0.0
        self.entry_fee = 0.0
        self.entry_time = ""
        self.long_order_id = ""
        self.short_order_id = ""
        self.exit_short_order_id = ""
        self.exit_long_order_id = ""
        self.unresolved_order_id = ""
        self.unresolved_order_side = ""
        self.pending_exit_reason = ""
        self.last_spot = 0.0
        self.last_spread_buyback = 0.0
