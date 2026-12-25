"""Typed configuration and persistent position state for MCX GOLDM 5 PM option buying."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List


def _opt_str(data: Dict[str, Any], key: str, default: str = "") -> str:
    raw = data.get(key)
    return str(raw) if raw is not None else default


def _opt_int(data: Dict[str, Any], key: str, default: int = 0) -> int:
    raw = data.get(key)
    return int(raw) if raw is not None else default


def _opt_float(data: Dict[str, Any], key: str, default: float = 0.0) -> float:
    raw = data.get(key)
    return float(raw) if raw is not None else default


def _opt_bool(data: Dict[str, Any], key: str, default: bool = False) -> bool:
    raw = data.get(key)
    return bool(raw) if raw is not None else default


@dataclass(frozen=True)
class Mcx5pmBuyerConfig:
    """Configuration for McxGoldm5pmBuyerDesk."""

    mode: str = "PAPER"
    symbol: str = "GOLDM"
    product: str = "NRML"
    lots: int = 2
    tp_pct: float = 0.10
    option_sl_pct: float = 0.0
    max_trades_per_day: int = 2
    dte_min: int = 3
    dte_max: int = 45
    entry_start_ist: str = "16:30"
    entry_end_ist: str = "21:30"
    exit_time_ist: str = "23:00"
    max_spread_pct: float = 0.04
    min_oi: int = 0
    poll_interval_sec: int = 5
    idle_poll_interval_sec: int = 60
    reconcile_interval_sec: int = 60
    bars_lookback_days: int = 15
    bar_close_guard_sec: int = 5
    entry_order_buffer_pct: float = 0.015
    exit_order_buffer_pct: float = 0.02
    ignore_holidays: bool = False
    state_file: str = "data/mcx_goldm_5pm_buyer_state.json"
    extra: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Mcx5pmBuyerConfig":
        """Build config from mapping while preserving unrecognized keys."""
        known = {f.name for f in fields(cls) if f.name != "extra"}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            mode=_opt_str(data, "mode", "PAPER"),
            symbol=_opt_str(data, "symbol", "GOLDM").upper(),
            product=_opt_str(data, "product", "NRML").upper(),
            lots=_opt_int(data, "lots", 2),
            tp_pct=_opt_float(data, "tp_pct", 0.10),
            option_sl_pct=_opt_float(data, "option_sl_pct", 0.0),
            max_trades_per_day=_opt_int(data, "max_trades_per_day", 2),
            dte_min=_opt_int(data, "dte_min", 3),
            dte_max=_opt_int(data, "dte_max", 45),
            entry_start_ist=_opt_str(data, "entry_start_ist", "16:30"),
            entry_end_ist=_opt_str(data, "entry_end_ist", "21:30"),
            exit_time_ist=_opt_str(data, "exit_time_ist", "23:00"),
            max_spread_pct=_opt_float(data, "max_spread_pct", 0.04),
            min_oi=_opt_int(data, "min_oi", 0),
            poll_interval_sec=_opt_int(data, "poll_interval_sec", 5),
            idle_poll_interval_sec=_opt_int(data, "idle_poll_interval_sec", 60),
            reconcile_interval_sec=_opt_int(data, "reconcile_interval_sec", 60),
            bars_lookback_days=_opt_int(data, "bars_lookback_days", 15),
            bar_close_guard_sec=_opt_int(data, "bar_close_guard_sec", 5),
            entry_order_buffer_pct=_opt_float(data, "entry_order_buffer_pct", 0.015),
            exit_order_buffer_pct=_opt_float(data, "exit_order_buffer_pct", 0.02),
            ignore_holidays=_opt_bool(data, "ignore_holidays", False),
            state_file=_opt_str(data, "state_file", "data/mcx_goldm_5pm_buyer_state.json"),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize config back to dict preserving unrecognized extra keys."""
        out: Dict[str, Any] = dict(self.extra)
        for f in fields(self):
            if f.name != "extra":
                out[f.name] = getattr(self, f.name)
        return out


@dataclass
class Mcx5pmPositionState:
    """Lossless JSON-backed state for the MCX GOLDM 5 PM option buying desk."""

    symbol: str = "GOLDM"
    contract_multiplier: int = 10
    mode: str = "PAPER"
    status: str = "IDLE"
    trade_date: str = ""
    trades_today: int = 0
    last_signal_bar_dt: str = ""
    last_exit_bar_dt: str = ""
    last_exit_dt: str = ""
    last_eval_bar_dt: str = ""
    direction: str = ""
    opt_type: str = ""
    opt_tsym: str = ""
    opt_strike: float = 0.0
    opt_expiry: str = ""
    fut_symbol: str = ""
    entry_time: str = ""
    entry_bar_dt: str = ""
    entry_order_id: str = ""
    tp_order_id: str = ""
    exit_order_id: str = ""
    unresolved_order_id: str = ""
    unresolved_order_side: str = ""
    filled_qty: int = 0
    entry_price: float = 0.0
    tp_price: float = 0.0
    sl_price: float = 0.0
    exit_filled_qty: int = 0
    exit_price: float = 0.0
    entry_charges: float = 0.0
    realized_net_pnl_today: float = 0.0
    closed_trades: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def reset_active_leg(self) -> None:
        """Reset open/pending option leg fields to IDLE while preserving day stats and history."""
        self.status = "IDLE"
        self.last_eval_bar_dt = ""
        self.direction = ""
        self.opt_type = ""
        self.opt_tsym = ""
        self.opt_strike = 0.0
        self.opt_expiry = ""
        self.fut_symbol = ""
        self.entry_time = ""
        self.entry_bar_dt = ""
        self.entry_order_id = ""
        self.tp_order_id = ""
        self.exit_order_id = ""
        self.unresolved_order_id = ""
        self.unresolved_order_side = ""
        self.filled_qty = 0
        self.entry_price = 0.0
        self.tp_price = 0.0
        self.sl_price = 0.0
        self.exit_filled_qty = 0
        self.exit_price = 0.0
        self.entry_charges = 0.0
        self.extra.pop("_exit_retries", None)
        self.extra.pop("_unconfirmed_extra_slice", None)
        self.extra.pop("_pending_tp_pct", None)
        self.extra.pop("_pending_sl_pct", None)

    def reset_day(self, day_str: str) -> None:
        """Reset daily trade counters on date rollover while preserving trade history."""
        self.trade_date = day_str
        self.trades_today = 0
        self.last_signal_bar_dt = ""
        self.last_exit_bar_dt = ""
        self.last_exit_dt = ""
        self.realized_net_pnl_today = 0.0
        self.extra.pop("_today_order_ids", None)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Mcx5pmPositionState":
        """Load state from persisted JSON dict while preserving unknown keys."""
        known = {f.name for f in fields(cls) if f.name != "extra"}
        extra = {k: v for k, v in data.items() if k not in known}
        raw_closed = data.get("closed_trades")
        closed_list = list(raw_closed) if isinstance(raw_closed, list) else []
        return cls(
            symbol=_opt_str(data, "symbol", "GOLDM"),
            contract_multiplier=_opt_int(data, "contract_multiplier", 10),
            mode=_opt_str(data, "mode", "PAPER"),
            status=_opt_str(data, "status", "IDLE"),
            trade_date=_opt_str(data, "trade_date", ""),
            trades_today=_opt_int(data, "trades_today", 0),
            last_signal_bar_dt=_opt_str(data, "last_signal_bar_dt", ""),
            last_exit_bar_dt=_opt_str(data, "last_exit_bar_dt", ""),
            last_exit_dt=_opt_str(data, "last_exit_dt", ""),
            last_eval_bar_dt=_opt_str(data, "last_eval_bar_dt", ""),
            direction=_opt_str(data, "direction", ""),
            opt_type=_opt_str(data, "opt_type", ""),
            opt_tsym=_opt_str(data, "opt_tsym", ""),
            opt_strike=_opt_float(data, "opt_strike", 0.0),
            opt_expiry=_opt_str(data, "opt_expiry", ""),
            fut_symbol=_opt_str(data, "fut_symbol", ""),
            entry_time=_opt_str(data, "entry_time", ""),
            entry_bar_dt=_opt_str(data, "entry_bar_dt", ""),
            entry_order_id=_opt_str(data, "entry_order_id", ""),
            tp_order_id=_opt_str(data, "tp_order_id", ""),
            exit_order_id=_opt_str(data, "exit_order_id", ""),
            unresolved_order_id=_opt_str(data, "unresolved_order_id", ""),
            unresolved_order_side=_opt_str(data, "unresolved_order_side", ""),
            filled_qty=_opt_int(data, "filled_qty", 0),
            entry_price=_opt_float(data, "entry_price", 0.0),
            tp_price=_opt_float(data, "tp_price", 0.0),
            sl_price=_opt_float(data, "sl_price", 0.0),
            exit_filled_qty=_opt_int(data, "exit_filled_qty", 0),
            exit_price=_opt_float(data, "exit_price", 0.0),
            entry_charges=_opt_float(data, "entry_charges", 0.0),
            realized_net_pnl_today=_opt_float(data, "realized_net_pnl_today", 0.0),
            closed_trades=closed_list,
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize state back to JSON-compatible dict preserving extra keys."""
        out: Dict[str, Any] = dict(self.extra)
        for f in fields(self):
            if f.name != "extra":
                val = getattr(self, f.name)
                out[f.name] = list(val) if isinstance(val, list) else val
        return out
