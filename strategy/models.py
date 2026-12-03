"""Typed dataclasses and schema serializers for StrangleDesk and DirectionalOrbDesk states."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LegState:
    """Persisted runtime state for one short option leg (CE or PE)."""

    symbol: str = ""
    strike: Optional[float] = None
    entry_price: float = 0.0
    sl_price: float = 0.0
    target_price: float = 0.0
    status: str = "OPEN"
    order_id: Optional[str] = None
    order_ids: Optional[List[str]] = None
    exit_price: Optional[float] = None
    exit_time: Optional[str] = None
    exit_reason: Optional[str] = None
    exit_filled_qty: Optional[int] = None
    trailed_to_cost: bool = False
    rolled_from: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LegState:
        """Parse a raw dictionary into a LegState while retaining unmodeled extra keys."""
        known = {
            "symbol", "strike", "entry_price", "sl_price", "target_price",
            "status", "order_id", "order_ids", "exit_price", "exit_time",
            "exit_reason", "exit_filled_qty", "trailed_to_cost", "rolled_from",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        order_ids_raw = data.get("order_ids")
        return cls(
            symbol=str(data.get("symbol") or ""),
            strike=float(data["strike"]) if data.get("strike") is not None else None,
            entry_price=float(data.get("entry_price") or 0.0),
            sl_price=float(data.get("sl_price") or 0.0),
            target_price=float(data.get("target_price") or 0.0),
            status=str(data.get("status") or "OPEN"),
            order_id=data.get("order_id"),
            order_ids=list(order_ids_raw) if isinstance(order_ids_raw, list) else None,
            exit_price=float(data["exit_price"]) if data.get("exit_price") is not None else None,
            exit_time=data.get("exit_time"),
            exit_reason=data.get("exit_reason"),
            exit_filled_qty=int(data["exit_filled_qty"]) if data.get("exit_filled_qty") is not None else None,
            trailed_to_cost=bool(data.get("trailed_to_cost", False)),
            rolled_from=data.get("rolled_from"),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize LegState back to its persisted JSON dictionary representation."""
        out: Dict[str, Any] = {
            "symbol": self.symbol,
            "strike": self.strike,
            "entry_price": self.entry_price,
            "sl_price": self.sl_price,
            "target_price": self.target_price,
            "status": self.status,
            "order_id": self.order_id,
            "exit_price": self.exit_price,
            "exit_reason": self.exit_reason,
        }
        if self.order_ids is not None:
            out["order_ids"] = list(self.order_ids)
        if self.exit_time is not None:
            out["exit_time"] = self.exit_time
        if self.exit_filled_qty is not None:
            out["exit_filled_qty"] = self.exit_filled_qty
        if self.trailed_to_cost:
            out["trailed_to_cost"] = True
        if self.rolled_from is not None:
            out["rolled_from"] = self.rolled_from
        out.update(self.extra)
        return out


@dataclass
class StrangleState:
    """Persisted runtime state for StrangleDesk (trades_today.json)."""

    status: str = "IDLE"
    mode: str = "LIVE"
    date: str = ""
    underlying: str = "NIFTY"
    expiry: Optional[str] = None
    lots: Optional[int] = None
    lot_size: int = 65
    leg_sl_pct: float = 1.0
    portfolio_loss_trigger: Optional[float] = 10000.0
    quantity: int = 0
    entry_time: Optional[str] = None
    why_taken: Optional[str] = None
    rolled_realized_pnl: float = 0.0
    roll_count: int = 0
    total_pnl: Optional[float] = None
    reason: Optional[str] = None
    ce: Optional[LegState] = None
    pe: Optional[LegState] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StrangleState:
        """Parse a raw strangle state dictionary while preserving unmodeled keys."""
        known = {
            "status", "mode", "date", "underlying", "expiry", "lots", "lot_size",
            "leg_sl_pct", "portfolio_loss_trigger", "quantity", "entry_time",
            "why_taken", "rolled_realized_pnl", "roll_count", "total_pnl", "reason",
            "ce", "pe",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        ce_raw = data.get("ce")
        pe_raw = data.get("pe")
        raw_sl_pct = data.get("leg_sl_pct")
        raw_trigger = data.get("portfolio_loss_trigger")
        return cls(
            status=str(data.get("status") or "IDLE"),
            mode=str(data.get("mode") or "LIVE"),
            date=str(data.get("date") or ""),
            underlying=str(data.get("underlying") or "NIFTY"),
            expiry=data.get("expiry"),
            lots=int(data["lots"]) if data.get("lots") is not None else None,
            lot_size=int(data.get("lot_size") or 65),
            leg_sl_pct=float(raw_sl_pct) if raw_sl_pct is not None else 1.0,
            portfolio_loss_trigger=float(raw_trigger) if raw_trigger is not None else 10000.0,
            quantity=int(data.get("quantity") or 0),
            entry_time=data.get("entry_time"),
            why_taken=data.get("why_taken"),
            rolled_realized_pnl=float(data.get("rolled_realized_pnl") or 0.0),
            roll_count=int(data.get("roll_count") or 0),
            total_pnl=float(data["total_pnl"]) if data.get("total_pnl") is not None else None,
            reason=data.get("reason"),
            ce=LegState.from_dict(ce_raw) if isinstance(ce_raw, dict) else None,
            pe=LegState.from_dict(pe_raw) if isinstance(pe_raw, dict) else None,
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize StrangleState back to its JSON dictionary schema."""
        out: Dict[str, Any] = {
            "status": self.status,
            "mode": self.mode,
            "date": self.date,
            "underlying": self.underlying,
            "expiry": self.expiry,
            "lots": self.lots,
            "lot_size": self.lot_size,
            "leg_sl_pct": self.leg_sl_pct,
            "portfolio_loss_trigger": self.portfolio_loss_trigger,
            "quantity": self.quantity,
            "entry_time": self.entry_time,
            "why_taken": self.why_taken,
        }
        if self.rolled_realized_pnl:
            out["rolled_realized_pnl"] = self.rolled_realized_pnl
        if self.roll_count:
            out["roll_count"] = self.roll_count
        if self.total_pnl is not None:
            out["total_pnl"] = self.total_pnl
        if self.reason is not None:
            out["reason"] = self.reason
        if self.ce is not None:
            out["ce"] = self.ce.to_dict()
        if self.pe is not None:
            out["pe"] = self.pe.to_dict()
        out.update(self.extra)
        return out


@dataclass
class OrbState:
    """Persisted runtime state for DirectionalOrbDesk (directional_orb_state.json)."""

    date: str
    mode: str = "PAPER"
    status: str = "IDLE"
    direction: Optional[str] = None
    opt_type: Optional[str] = None
    symbol: Optional[str] = None
    strike: Optional[float] = None
    expiry: Optional[str] = None
    quantity: int = 0
    entry_price: float = 0.0
    current_ltp: float = 0.0
    trailed_to_cost: bool = False
    entry_time: Optional[str] = None
    exit_time: Optional[str] = None
    exit_price: float = 0.0
    exit_reason: Optional[str] = None
    realized_pnl: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls, today_str: str, mode: str) -> OrbState:
        """Create a fresh IDLE state for the trading date."""
        return cls(date=today_str, mode=mode, status="IDLE")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OrbState:
        """Parse an ORB state dictionary while preserving unmodeled keys."""
        known = {
            "date", "mode", "status", "direction", "opt_type", "symbol",
            "strike", "expiry", "quantity", "entry_price", "current_ltp",
            "trailed_to_cost", "entry_time", "exit_time", "exit_price",
            "exit_reason", "realized_pnl",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            date=str(data.get("date") or ""),
            mode=str(data.get("mode") or "PAPER"),
            status=str(data.get("status") or "IDLE"),
            direction=data.get("direction"),
            opt_type=data.get("opt_type"),
            symbol=data.get("symbol"),
            strike=float(data["strike"]) if data.get("strike") is not None else None,
            expiry=data.get("expiry"),
            quantity=int(data.get("quantity") or 0),
            entry_price=float(data.get("entry_price") or 0.0),
            current_ltp=float(data.get("current_ltp") or 0.0),
            trailed_to_cost=bool(data.get("trailed_to_cost", False)),
            entry_time=data.get("entry_time"),
            exit_time=data.get("exit_time"),
            exit_price=float(data.get("exit_price") or 0.0),
            exit_reason=data.get("exit_reason"),
            realized_pnl=float(data.get("realized_pnl") or 0.0),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize OrbState back to its JSON dictionary representation."""
        out: Dict[str, Any] = {
            "date": self.date,
            "mode": self.mode,
            "status": self.status,
            "direction": self.direction,
            "opt_type": self.opt_type,
            "symbol": self.symbol,
            "strike": self.strike,
            "expiry": self.expiry,
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "current_ltp": self.current_ltp,
            "trailed_to_cost": self.trailed_to_cost,
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "exit_price": self.exit_price,
            "exit_reason": self.exit_reason,
            "realized_pnl": self.realized_pnl,
        }
        out.update(self.extra)
        return out
