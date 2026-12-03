"""Unit tests for Phase 2 protocols (T5) and typed state models (T6)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from strategy.directional_orb_desk import DirectionalOrbDesk
from strategy.models import LegState, OrbState, StrangleState
from strategy.order_manager import OrderManager
from strategy.protocols import (
    OrderExecutionPort,
    PositionBook,
    QuoteFeed,
    set_order_lot_size,
)
from strategy.strangle_desk import StrangleDesk


class _FakeExecutionPort:
    def __init__(self, mode: str = "PAPER") -> None:
        self.mode = mode
        self.kite = None
        self.lot_size = 65
        self.orders: List[Dict[str, Any]] = []

    def set_lot_size(self, lot_size: int) -> None:
        self.lot_size = max(1, int(lot_size))

    def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {"order_id": "FAKE-SELL-1", "status": "COMPLETE", "average_price": price}

    def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {"order_id": "FAKE-BUY-1", "status": "COMPLETE", "average_price": price}

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        return {"status": "COMPLETE", "filled_quantity": self.lot_size, "average_price": 100.0}

    def cancel_order(self, order_id: str) -> bool:
        return True


class _FakeBrokerAdapter:
    def positions(self) -> Dict[str, Any]:
        return {"net": []}

    def ltp(self, *instruments: Any) -> Dict[str, Any]:
        return {}

    def historical_data(self, *args: Any, **kwargs: Any) -> Any:
        return []

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        return []


def test_protocols_satisfaction_and_set_lot_size(tmp_path):
    real_om = OrderManager(mode="PAPER", kite=None, lot_size=65)
    assert isinstance(real_om, OrderExecutionPort)
    set_order_lot_size(real_om, 130)
    assert real_om.lot_size == 130

    fake_port = _FakeExecutionPort(mode="PAPER")
    assert isinstance(fake_port, OrderExecutionPort)
    orb = DirectionalOrbDesk(order_manager=fake_port, state_file=tmp_path / "orb.json", lot_size=75)
    assert fake_port.lot_size == 75
    assert orb.typed_state().status == "IDLE"

    broker = _FakeBrokerAdapter()
    assert isinstance(broker, PositionBook)
    assert isinstance(broker, QuoteFeed)


def test_injected_session_refresher_used_by_strangle_desk(tmp_path):
    called_with = []
    sentinel_kite = object()

    def _custom_refresher(kite: Any = None, **kwargs: Any) -> Any:
        called_with.append((kite, kwargs))
        return sentinel_kite

    desk = StrangleDesk(
        order_manager=_FakeExecutionPort(mode="LIVE"),
        state_file=tmp_path / "trades.json",
        session_refresher=_custom_refresher,
    )
    active = desk._ensure_kite_session(force_login=True, check_market_hours=False, ignore_holidays=True)
    assert active is sentinel_kite
    assert desk.order_manager.kite is sentinel_kite
    assert len(called_with) == 1
    assert called_with[0][1]["force_login"] is True


def test_strangle_state_roundtrip_preserves_extra_keys(tmp_path):
    raw = {
        "status": "OPEN",
        "mode": "LIVE",
        "date": "2026-12-03",
        "underlying": "NIFTY",
        "expiry": "2026-12-10",
        "lots": 2,
        "lot_size": 65,
        "leg_sl_pct": 0.5,
        "portfolio_loss_trigger": 10000.0,
        "quantity": 130,
        "entry_time": "10:00:01",
        "why_taken": "test strangle",
        "rolled_realized_pnl": 1250.5,
        "roll_count": 1,
        "custom_flag": "keep-me",
        "ce": {
            "symbol": "NFO:NIFTY26DEC25500CE",
            "strike": 25500.0,
            "entry_price": 80.0,
            "sl_price": 120.0,
            "target_price": 16.0,
            "status": "OPEN",
            "order_id": "CE-1",
            "order_ids": ["CE-1", "CE-2"],
            "exit_price": None,
            "exit_reason": None,
            "custom_leg_note": "preserved",
        },
        "pe": {
            "symbol": "NFO:NIFTY26DEC24500PE",
            "strike": 24500.0,
            "entry_price": 75.0,
            "sl_price": 112.5,
            "target_price": 15.0,
            "status": "CLOSED",
            "order_id": "PE-1",
            "exit_price": 15.0,
            "exit_reason": "DECAY_TARGET",
            "exit_time": "12:15:00",
        },
    }
    model = StrangleState.from_dict(raw)
    assert isinstance(model.ce, LegState)
    assert model.ce.order_ids == ["CE-1", "CE-2"]
    assert model.rolled_realized_pnl == pytest.approx(1250.5)
    roundtrip = model.to_dict()
    assert roundtrip == raw

    desk = StrangleDesk(order_manager=_FakeExecutionPort(), state_file=tmp_path / "strangle.json")
    desk.save_state(roundtrip)
    typed = desk.typed_state()
    assert typed is not None
    assert typed.ce is not None and typed.ce.symbol == "NFO:NIFTY26DEC25500CE"


def test_orb_state_empty_and_roundtrip(tmp_path):
    empty = OrbState.empty("2026-12-03", "PAPER").to_dict()
    assert empty["status"] == "IDLE"
    assert empty["date"] == "2026-12-03"
    assert empty["mode"] == "PAPER"

    empty["custom_debug"] = 42
    roundtrip = OrbState.from_dict(empty).to_dict()
    assert roundtrip == empty
