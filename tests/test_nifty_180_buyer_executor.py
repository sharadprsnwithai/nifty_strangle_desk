from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
from kiteconnect.exceptions import TokenException

from strategy.nifty_180_buyer.executor import ExecutionOutcome, Long180Executor
from strategy.nifty_180_buyer.models import Long180Position, Nifty180BuyerConfig, Nifty180BuyerState
from strategy.order_manager import OrderManager
from strategy.protocols import OrderExecutionPort


class StubOrderPort:
    """Protocol-compliant OrderExecutionPort test double (no concrete OrderManager)."""

    def __init__(self, mode: str = "LIVE") -> None:
        self.mode = mode
        self.kite: Any = None
        self.lot_size: int = 65
        self.buy_calls: List[Dict[str, Any]] = []
        self.sell_calls: List[Dict[str, Any]] = []
        self.cancelled_ids: List[str] = []
        self.cleared_slices: List[str] = []
        self.registered_slices: Dict[str, List[str]] = {}
        self.status_map: Dict[str, List[Dict[str, Any]]] = {}
        self.on_cancel_status: Dict[str, Dict[str, Any]] = {}
        self.next_buy_behaviors: List[Any] = []
        self.next_sell_behaviors: List[Any] = []
        self._seq = 0

    def set_lot_size(self, lot_size: int) -> None:
        self.lot_size = max(1, int(lot_size))

    def register_sliced_orders(self, primary_id: str, order_ids: List[str]) -> None:
        self.registered_slices[primary_id] = list(order_ids)

    def clear_sliced_order(self, primary_id: str) -> None:
        self.cleared_slices.append(primary_id)
        self.registered_slices.pop(primary_id, None)

    def buy(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self.buy_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
        if self.next_buy_behaviors:
            nxt = self.next_buy_behaviors.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            if callable(nxt):
                return nxt(symbol, quantity, price, **kwargs)
            return dict(nxt)
        self._seq += 1
        oid = f"ORD_B_{self._seq}"
        self.status_map.setdefault(
            oid,
            [{"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}],
        )
        return {"order_id": oid, "status": "SUBMITTED"}

    def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self.sell_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
        if self.next_sell_behaviors:
            nxt = self.next_sell_behaviors.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            if callable(nxt):
                return nxt(symbol, quantity, price, **kwargs)
            return dict(nxt)
        self._seq += 1
        oid = f"ORD_S_{self._seq}"
        self.status_map.setdefault(
            oid,
            [{"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}],
        )
        return {"order_id": oid, "status": "SUBMITTED"}

    def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.buy(symbol, quantity, price, *args, **kwargs)

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        seq = self.status_map.get(order_id)
        if not seq:
            return {"order_id": order_id, "status": "UNKNOWN", "filled_quantity": 0, "average_price": 0.0}
        if len(seq) > 1:
            return dict(seq.pop(0))
        return dict(seq[0])

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled_ids.append(order_id)
        if order_id in self.on_cancel_status:
            self.status_map[order_id] = [dict(self.on_cancel_status[order_id])]
        return True


def _make_position(
    *,
    filled_qty: int = 0,
    entry_price: float = 0.0,
    sl_price: float = 0.0,
    tp_price: float = 0.0,
    target_qty: int = 650,
    lots: int = 10,
) -> Long180Position:
    return Long180Position(
        symbol="NFO:NIFTY26DEC24500CE",
        opt_type="CE",
        strike=24500.0,
        expiry="2026-12-31",
        lots=lots,
        lot_size=65,
        tick_size=0.05,
        target_qty=target_qty,
        filled_qty=filled_qty,
        entry_price=entry_price,
        sl_price=sl_price,
        tp_price=tp_price,
        watch_price=174.0,
        trigger_price=182.0,
        product="MIS",
    )


def test_partial_entry_timeout_persists_entering_first_and_adopts_weighted_fill() -> None:
    om = StubOrderPort("LIVE")
    assert isinstance(om, OrderExecutionPort)
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS", lots=10, sl_points=20.0, tp_points=40.0)
    pos = _make_position()
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="WATCHING", position=pos)

    persisted_statuses: List[str] = []

    def _persist() -> None:
        persisted_statuses.append(state.status)

    def _buy_then_assert(symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
        assert persisted_statuses[0] == "ENTERING"
        assert kwargs.get("product") == "MIS"
        om.status_map["ORD_PART_ENT"] = [
            {"order_id": "ORD_PART_ENT", "status": "OPEN", "filled_quantity": 200, "average_price": 184.0},
        ]
        om.on_cancel_status["ORD_PART_ENT"] = {
            "order_id": "ORD_PART_ENT",
            "status": "CANCELLED",
            "filled_quantity": 325,
            "average_price": 186.0,
        }
        return {"order_id": "ORD_PART_ENT", "status": "SUBMITTED"}

    om.next_buy_behaviors.append(_buy_then_assert)
    ex = Long180Executor(om, cfg, state_persist_fn=_persist, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    outcome = ex.enter_long(pos, 185.0, state=state)
    assert isinstance(outcome, ExecutionOutcome)
    assert outcome.success is True
    assert outcome.status == "PARTIAL"
    assert outcome.filled_qty == 325
    assert outcome.avg_price == pytest.approx(186.0)
    assert "ORD_PART_ENT" in om.cancelled_ids
    assert "ORD_PART_ENT" in om.cleared_slices
    assert pos.filled_qty == 325
    assert pos.lots == 5
    assert pos.entry_price == pytest.approx(186.0)
    assert pos.sl_price == pytest.approx(166.0)
    assert pos.tp_price == pytest.approx(226.0)
    assert state.status == "OPEN"

    # Zero-filled timeout marks ABORTED cleanly
    om_zero = StubOrderPort("LIVE")
    pos_zero = _make_position()
    state_zero = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="WATCHING", position=pos_zero)
    om_zero.status_map["ORD_ZERO"] = [
        {"order_id": "ORD_ZERO", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0},
    ]
    om_zero.on_cancel_status["ORD_ZERO"] = {
        "order_id": "ORD_ZERO",
        "status": "CANCELLED",
        "filled_quantity": 0,
        "average_price": 0.0,
    }
    om_zero.next_buy_behaviors.append({"order_id": "ORD_ZERO", "status": "SUBMITTED"})
    ex_zero = Long180Executor(om_zero, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out_zero = ex_zero.enter_long(pos_zero, 185.0, state=state_zero)
    assert out_zero.success is False
    assert out_zero.status == "ABORTED"
    assert pos_zero.filled_qty == 0
    assert state_zero.status == "ABORTED"


def test_urgent_sl_and_time_escalate_to_market_while_non_urgent_tp_returns_open() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")

    # 1. Urgent SL_HIT partial LIMIT -> immediately escalates remainder to MARKET
    om_sl = StubOrderPort("LIVE")
    pos_sl = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state_sl = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos_sl)
    om_sl.status_map["ORD_LIM_SL"] = [{"order_id": "ORD_LIM_SL", "status": "CANCELLED", "filled_quantity": 260, "average_price": 164.0}]
    om_sl.status_map["ORD_MKT_SL"] = [{"order_id": "ORD_MKT_SL", "status": "COMPLETE", "filled_quantity": 390, "average_price": 162.0}]
    om_sl.next_sell_behaviors.extend([{"order_id": "ORD_LIM_SL"}, {"order_id": "ORD_MKT_SL"}])

    ex_sl = Long180Executor(om_sl, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)
    out_sl = ex_sl.exit_long(pos_sl, 164.0, "SL_HIT", state=state_sl)
    assert out_sl.success is True and out_sl.status == "COMPLETE"
    assert len(om_sl.sell_calls) == 2
    assert om_sl.sell_calls[0]["order_type"] == "LIMIT" and om_sl.sell_calls[0]["quantity"] == 650
    assert om_sl.sell_calls[0]["price"] == pytest.approx(164.0)
    assert om_sl.sell_calls[1]["order_type"] == "MARKET" and om_sl.sell_calls[1]["quantity"] == 390
    assert pos_sl.exit_filled_qty == 650 and pos_sl.remaining_qty == 0
    assert pos_sl.exit_price == pytest.approx((260 * 164.0 + 390 * 162.0) / 650.0)
    assert state_sl.status == "COMPLETED"
    assert pos_sl.exit_reason == "SL_HIT"

    # 2. Urgent TIME_EXIT LIMIT 0-fill -> immediately escalates full 650 to MARKET
    om_tm = StubOrderPort("LIVE")
    pos_tm = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state_tm = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos_tm)
    om_tm.status_map["ORD_LIM_TM"] = [{"order_id": "ORD_LIM_TM", "status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}]
    om_tm.status_map["ORD_MKT_TM"] = [{"order_id": "ORD_MKT_TM", "status": "COMPLETE", "filled_quantity": 650, "average_price": 192.0}]
    om_tm.next_sell_behaviors.extend([{"order_id": "ORD_LIM_TM"}, {"order_id": "ORD_MKT_TM"}])

    ex_tm = Long180Executor(om_tm, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)
    out_tm = ex_tm.exit_long(pos_tm, 0.02, "TIME_EXIT", state=state_tm)
    assert out_tm.success is True and out_tm.status == "COMPLETE"
    assert om_tm.sell_calls[0]["price"] == pytest.approx(pos_tm.tick_size)  # clamped >= tick_size
    assert om_tm.sell_calls[1]["order_type"] == "MARKET" and om_tm.sell_calls[1]["quantity"] == 650
    assert pos_tm.exit_price == pytest.approx(192.0)
    assert state_tm.status == "COMPLETED"

    # 3. Non-urgent TP_HIT partial/cancelled -> no MARKET escalation, returns OPEN & clears pending_exit_reason
    om_tp = StubOrderPort("LIVE")
    pos_tp = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state_tp = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos_tp)
    om_tp.status_map["ORD_LIM_TP"] = [{"order_id": "ORD_LIM_TP", "status": "CANCELLED", "filled_quantity": 260, "average_price": 225.5}]
    om_tp.next_sell_behaviors.append({"order_id": "ORD_LIM_TP"})

    ex_tp = Long180Executor(om_tp, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)
    out_tp = ex_tp.exit_long(pos_tp, 225.5, "TP_HIT", state=state_tp)
    assert out_tp.success is False and out_tp.status == "PARTIAL"
    assert len(om_tp.sell_calls) == 1
    assert pos_tp.exit_filled_qty == 260 and pos_tp.remaining_qty == 390
    assert pos_tp.exit_price == pytest.approx(225.5)
    assert pos_tp.pending_exit_reason == ""
    assert pos_tp.exit_order_id == ""
    assert state_tp.status == "OPEN"


def test_mis_product_isolation_during_reconcile_pre_exit_long() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")

    # Peer NRML short -650 on the same tradingsymbol must NOT mask MIS long +650
    om_open = StubOrderPort("LIVE")
    pos_open = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state_open = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos_open)
    kite_mixed = MagicMock()
    kite_mixed.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26DEC24500CE", "product": "NRML", "quantity": -650, "average_price": 178.0},
            {"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 650, "average_price": 185.0},
        ]
    }
    ex_open = Long180Executor(om_open, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)
    out_open = ex_open.exit_long(pos_open, 225.0, "TP_HIT", kite=kite_mixed, state=state_open)
    assert out_open.success is True and out_open.status == "COMPLETE"
    assert len(om_open.sell_calls) == 1 and om_open.sell_calls[0]["quantity"] == 650

    # Conversely, if MIS is flat while NRML still holds +650 long, MIS exit MUST detect ALREADY_FLAT
    om_flat = StubOrderPort("LIVE")
    pos_flat = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state_flat = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos_flat)
    kite_nrml_only = MagicMock()
    kite_nrml_only.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26DEC24500CE", "product": "NRML", "quantity": 650, "average_price": 180.0},
        ]
    }
    ex_flat = Long180Executor(om_flat, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)
    out_flat = ex_flat.exit_long(pos_flat, 225.0, "TP_HIT", kite=kite_nrml_only, state=state_flat)
    assert out_flat.success is True and out_flat.status == "ALREADY_FLAT"
    assert len(om_flat.sell_calls) == 0
    assert pos_flat.exit_filled_qty == 650 and pos_flat.exit_price == pytest.approx(225.0)
    assert state_flat.status == "COMPLETED"


def test_transient_error_unknown_preserves_cumulative_fills_and_fallback_px() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")
    om = StubOrderPort("LIVE")
    pos = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos)

    # 1. Non-terminal timeout with partial fill=260 and average_price=0.0 stores fallback_px=224.0
    om.status_map["ORD_NT_0PX"] = [
        {"order_id": "ORD_NT_0PX", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0},
        {"order_id": "ORD_NT_0PX", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0},
    ]
    om.next_sell_behaviors.append({"order_id": "ORD_NT_0PX"})
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    out1 = ex.exit_long(pos, 224.0, "TP_HIT", state=state)
    assert out1.unresolved is True and out1.status == "UNRESOLVED"
    assert pos.exit_filled_qty == 260 and pos.remaining_qty == 390
    assert pos.unresolved_order_id == "ORD_NT_0PX"
    assert pos.unresolved_recorded_qty == 260
    assert pos.unresolved_recorded_px == pytest.approx(224.0)

    # 2. Transient ERROR / UNKNOWN must NOT call apply_cumulative_fill or zero out recorded fills
    om.status_map["ORD_NT_0PX"] = [{"order_id": "ORD_NT_0PX", "status": "ERROR", "filled_quantity": 0, "average_price": 0.0}]
    out_err = ex.reconcile_unresolved(pos, state=state)
    assert out_err.unresolved is True and out_err.status == "UNRESOLVED"
    assert pos.exit_filled_qty == 260 and pos.unresolved_recorded_qty == 260
    assert pos.unresolved_recorded_px == pytest.approx(224.0)

    om.status_map["ORD_NT_0PX"] = [{"order_id": "ORD_NT_0PX", "status": "UNKNOWN", "filled_quantity": 0, "average_price": 0.0}]
    out_unk = ex.reconcile_unresolved(pos, state=state)
    assert out_unk.unresolved is True and out_unk.status == "UNRESOLVED"
    assert pos.exit_filled_qty == 260 and pos.unresolved_recorded_qty == 260
    assert pos.unresolved_recorded_px == pytest.approx(224.0)

    # 3. Once COMPLETE arrives at true weighted avg 226.0, fallback_px=224.0 is cleanly replaced
    om.status_map["ORD_NT_0PX"] = [{"order_id": "ORD_NT_0PX", "status": "COMPLETE", "filled_quantity": 650, "average_price": 226.0}]
    out_done = ex.reconcile_unresolved(pos, state=state)
    assert out_done.success is True and out_done.status == "COMPLETE"
    assert pos.exit_filled_qty == 650 and pos.remaining_qty == 0
    assert pos.exit_price == pytest.approx(226.0)
    assert pos.unresolved_order_id == "" and pos.unresolved_recorded_qty == 0


def test_slice_exception_never_double_counts_and_unpersisted_exit_cancels_open_sell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Real OrderManager with 2-slice exit where slice 1 fills 325, slice 2 raises ->
    #    apply_cumulative_fill never double-counts across await/recovery & uses rollback_on_slice_error=False
    monkeypatch.setattr("strategy.order_manager._FREEZE_QTY_BY_PREFIX", (("NIFTY", 325, True),))

    class SliceExitBroker:
        EXCHANGE_NFO = "NFO"
        PRODUCT_MIS = "MIS"
        VALIDITY_DAY = "DAY"
        VARIETY_REGULAR = "regular"
        TRANSACTION_TYPE_SELL = "SELL"
        TRANSACTION_TYPE_BUY = "BUY"
        ORDER_TYPE_LIMIT = "LIMIT"
        ORDER_TYPE_MARKET = "MARKET"

        def __init__(self) -> None:
            self.place_calls = 0
            self.cancel_calls: List[str] = []
            self.history_map: Dict[str, List[Dict[str, Any]]] = {}
            self.open_orders: List[Dict[str, Any]] = []
            self.net_rows: List[Dict[str, Any]] = []

        def place_order(self, **kwargs: Any) -> str:
            self.place_calls += 1
            if self.place_calls == 1:
                self.history_map["SL_X1"] = [
                    {"order_id": "SL_X1", "status": "COMPLETE", "filled_quantity": 325, "pending_quantity": 0, "average_price": 225.0}
                ]
                return "SL_X1"
            raise RuntimeError("transport timeout on slice 2")

        def order_history(self, order_id: str) -> List[Dict[str, Any]]:
            return list(self.history_map.get(order_id, []))

        def cancel_order(self, variety: str, order_id: str) -> None:
            self.cancel_calls.append(order_id)

        def orders(self) -> List[Dict[str, Any]]:
            return [dict(row) for row in self.open_orders]

        def positions(self) -> Dict[str, Any]:
            return {"net": [dict(row) for row in self.net_rows]}

    # Slice exception WITH unconfirmed_submit=False -> continues to _await_terminal on placed_order_ids[0]
    om = StubOrderPort("LIVE")
    exc_slice = RuntimeError("slice 2 transport fail")
    for k, v in (
        ("placed_order_ids", ["ORD_SL1", "ORD_SL2"]),
        ("unconfirmed_submit", False),
        ("filled_quantity", 325),
        ("average_price", 224.0),
    ):
        setattr(exc_slice, k, v)
    om.next_sell_behaviors.append(exc_slice)
    om.status_map["ORD_SL1"] = [
        {"order_id": "ORD_SL1", "status": "COMPLETE", "filled_quantity": 325, "average_price": 224.0}
    ]
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")
    pos = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos)
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)

    out_sl = ex.exit_long(pos, 224.0, "TP_HIT", state=state)
    assert out_sl.status == "PARTIAL"
    assert pos.exit_filled_qty == 325 and pos.remaining_qty == 325  # NOT 650!
    assert pos.exit_price == pytest.approx(224.0)
    assert "ORD_SL1" in om.registered_slices or "ORD_SL1" in om.cleared_slices
    assert "ORD_SL1" in om.cleared_slices

    # Real OrderManager.sell uses rollback_on_slice_error=False (never submits buy_to_cover on slice error)
    br = SliceExitBroker()
    real_om = OrderManager(mode="LIVE", kite=br, product="MIS")
    real_om.set_lot_size(65)
    pos_r = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    ex_r = Long180Executor(real_om, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out_r = ex_r.exit_long(pos_r, 225.0, "TP_HIT", kite=br)
    assert out_r.unresolved is True
    assert br.place_calls == 2  # NO buy_to_cover rollback!
    br.net_rows = [{"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 325, "average_price": 185.0}]
    out_r2 = ex_r.reconcile_unresolved(pos_r, kite=br)
    assert out_r2.unresolved is False and out_r2.status == "PARTIAL"
    assert pos_r.exit_filled_qty == 325 and pos_r.remaining_qty == 325
    assert pos_r.exit_price == pytest.approx(225.0)

    # 2. Restart recovery with unpersisted exit_order_id == "" cancels resting OPEN MIS SELL via kite.orders()
    #    while ignoring peer NRML SELL orders, then settles cleanly once cancel confirmed
    pos_rec = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos_rec.pending_exit_reason = "SL_HIT"
    pos_rec.exit_order_id = ""
    state_rec = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="EXITING", position=pos_rec)

    br_rec = SliceExitBroker()
    br_rec.open_orders = [
        {"order_id": "ORD_NRML_PEER", "tradingsymbol": "NIFTY26DEC24500CE", "transaction_type": "SELL", "product": "NRML", "status": "OPEN"},
        {"order_id": "ORD_MIS_OPEN", "tradingsymbol": "NIFTY26DEC24500CE", "transaction_type": "SELL", "product": "MIS", "status": "OPEN"},
    ]
    br_rec.net_rows = [{"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 650, "average_price": 185.0}]
    om_rec = StubOrderPort("LIVE")
    ex_rec = Long180Executor(om_rec, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)

    # First poll: cancels ORD_MIS_OPEN (never ORD_NRML_PEER), still OPEN on broker -> stays UNRESOLVED
    r1 = ex_rec.recover_interrupted(pos_rec, kite=br_rec, current_bid=164.0, state=state_rec)
    assert r1.unresolved is True and r1.status == "UNRESOLVED"
    assert om_rec.cancelled_ids == ["ORD_MIS_OPEN"]
    assert len(om_rec.sell_calls) == 0

    # Second poll: ORD_MIS_OPEN confirmed CANCELLED -> recovers cleanly to OPEN with sticky SL_HIT ready for retry
    br_rec.open_orders[1]["status"] = "CANCELLED"
    r2 = ex_rec.recover_interrupted(pos_rec, kite=br_rec, current_bid=164.0, state=state_rec)
    assert r2.success is True and r2.unresolved is False
    assert state_rec.status == "OPEN"
    assert pos_rec.pending_exit_reason == "SL_HIT"


def test_token_exception_and_recover_interrupted_already_flat_and_entering() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")

    # 1. TokenException during buy propagates & marks UNCONFIRMED_ENTRY unresolved
    om_tok = StubOrderPort("LIVE")
    om_tok.next_buy_behaviors.append(TokenException("expired token"))
    pos_tok = _make_position()
    state_tok = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="WATCHING", position=pos_tok)
    ex_tok = Long180Executor(om_tok, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    with pytest.raises(TokenException):
        ex_tok.enter_long(pos_tok, 185.0, state=state_tok)
    assert pos_tok.unresolved_order_id == "UNCONFIRMED_ENTRY"
    assert state_tok.status == "ENTERING"

    # Recover UNCONFIRMED_ENTRY with 2-poll empty-net deferral then adopt 325 MIS long
    kite_ent = MagicMock()
    kite_ent.orders.return_value = [
        {"order_id": "ORD_NRML_BUY", "tradingsymbol": "NIFTY26DEC24500CE", "transaction_type": "BUY", "product": "NRML", "status": "OPEN"},
    ]
    kite_ent.positions.side_effect = [
        {"net": []},
        {
            "net": [
                {"tradingsymbol": "NIFTY26DEC24500CE", "product": "NRML", "quantity": -650, "average_price": 170.0},
                {"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 325, "average_price": 188.0},
            ]
        },
    ]
    r_ent1 = ex_tok.recover_interrupted(pos_tok, kite=kite_ent, state=state_tok)
    assert r_ent1.unresolved is True
    r_ent2 = ex_tok.recover_interrupted(pos_tok, kite=kite_ent, state=state_tok)
    assert r_ent2.success is True and r_ent2.status == "PARTIAL"
    assert pos_tok.filled_qty == 325 and pos_tok.lots == 5
    assert pos_tok.sl_price == pytest.approx(168.0) and pos_tok.tp_price == pytest.approx(228.0)
    assert state_tok.status == "OPEN"
    assert om_tok.cancelled_ids == []  # did not cancel NRML peer BUY

    # 2. Recover interrupted EXITING with exit_order_id == "" when broker already flat preserves prior exit qty/price
    om_af = StubOrderPort("LIVE")
    pos_af = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos_af.exit_filled_qty = 260
    pos_af.exit_price = 220.0
    pos_af.pending_exit_reason = "TIME_EXIT"
    state_af = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="EXITING", position=pos_af)
    kite_af = MagicMock()
    kite_af.orders.return_value = []
    kite_af.positions.return_value = {"net": [{"tradingsymbol": "OTHER", "product": "MIS", "quantity": 10}]}

    ex_af = Long180Executor(om_af, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    r_af = ex_af.recover_interrupted(pos_af, kite=kite_af, current_bid=210.0, state=state_af)
    assert r_af.success is True and r_af.status == "ALREADY_FLAT"
    assert pos_af.exit_filled_qty == 650
    assert pos_af.exit_price == pytest.approx((260 * 220.0 + 390 * 210.0) / 650.0)
    assert state_af.status == "COMPLETED"


def test_entry_slice_exception_never_double_counts_across_await() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")
    om = StubOrderPort("LIVE")
    exc_ent = RuntimeError("entry slice 2 fail")
    for k, v in (
        ("placed_order_ids", ["ORD_ES1", "ORD_ES2"]),
        ("unconfirmed_submit", False),
        ("filled_quantity", 325),
        ("average_price", 184.0),
    ):
        setattr(exc_ent, k, v)
    om.next_buy_behaviors.append(exc_ent)
    om.status_map["ORD_ES1"] = [
        {"order_id": "ORD_ES1", "status": "COMPLETE", "filled_quantity": 325, "average_price": 184.0}
    ]
    pos = _make_position()
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="WATCHING", position=pos)
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.002)

    out = ex.enter_long(pos, 184.0, state=state)
    assert out.success is True and out.status == "PARTIAL"
    assert pos.filled_qty == 325 and pos.lots == 5
    assert pos.entry_price == pytest.approx(184.0)
    assert pos.sl_price == pytest.approx(164.0) and pos.tp_price == pytest.approx(224.0)
    assert "ORD_ES1" in om.cleared_slices


def test_paper_mode_ignores_live_positions_and_non_terminal_entry_zero_avg_px() -> None:
    # 1. PAPER mode OrderManager must never trigger LIVE pre-exit ALREADY_FLAT even with empty/other broker positions
    cfg_paper = Nifty180BuyerConfig(mode="PAPER", product="MIS")
    om_paper = OrderManager(mode="PAPER", product="MIS")
    ex_paper = Long180Executor(om_paper, cfg_paper, fill_timeout_sec=0.02, poll_sleep_sec=0.002)
    pos_p = _make_position()
    state_p = Nifty180BuyerState(date="2026-12-25", mode="PAPER", status="WATCHING", position=pos_p)

    ent_p = ex_paper.enter_long(pos_p, 185.0, state=state_p)
    assert ent_p.success is True and ent_p.status == "COMPLETE"
    assert pos_p.filled_qty == 650 and pos_p.sl_price == pytest.approx(165.0) and pos_p.tp_price == pytest.approx(225.0)

    kite_other = MagicMock()
    kite_other.positions.return_value = {"net": [{"tradingsymbol": "OTHER", "product": "MIS", "quantity": 10}]}
    ext_p = ex_paper.exit_long(pos_p, 225.0, "TP_HIT", kite=kite_other, state=state_p)
    assert ext_p.success is True and ext_p.status == "COMPLETE"
    assert pos_p.exit_filled_qty == 650 and pos_p.exit_price == pytest.approx(225.0)
    assert state_p.status == "COMPLETED"

    # 2. Non-terminal entry timeout with avg_px=0.0 stores fallback_px, survives transient ERROR, then settles
    cfg_live = Nifty180BuyerConfig(mode="LIVE", product="MIS")
    om_e = StubOrderPort("LIVE")
    om_e.status_map["ORD_ENT_0PX"] = [{"order_id": "ORD_ENT_0PX", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0}]
    om_e.next_buy_behaviors.append({"order_id": "ORD_ENT_0PX"})
    pos_e = _make_position()
    state_e = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="WATCHING", position=pos_e)
    ex_e = Long180Executor(om_e, cfg_live, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    out_nt = ex_e.enter_long(pos_e, 184.0, state=state_e)
    assert out_nt.unresolved is True and pos_e.filled_qty == 260
    assert pos_e.unresolved_recorded_qty == 260 and pos_e.unresolved_recorded_px == pytest.approx(184.0)

    om_e.status_map["ORD_ENT_0PX"] = [{"order_id": "ORD_ENT_0PX", "status": "ERROR", "filled_quantity": 0, "average_price": 0.0}]
    out_err = ex_e.reconcile_unresolved(pos_e, state=state_e)
    assert out_err.unresolved is True and pos_e.filled_qty == 260
    assert pos_e.unresolved_recorded_px == pytest.approx(184.0)

    om_e.status_map["ORD_ENT_0PX"] = [{"order_id": "ORD_ENT_0PX", "status": "COMPLETE", "filled_quantity": 650, "average_price": 186.0}]
    out_ok = ex_e.reconcile_unresolved(pos_e, state=state_e)
    assert out_ok.success is True and out_ok.status == "COMPLETE"
    assert pos_e.filled_qty == 650 and pos_e.entry_price == pytest.approx(186.0)
    assert pos_e.sl_price == pytest.approx(166.0) and pos_e.tp_price == pytest.approx(226.0)
    assert state_e.status == "OPEN"


def test_exit_defers_while_unresolved_and_recovers_persisted_order_ids() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")

    # 1. exit_long defers without double-selling while prior exit order is unresolved
    om = StubOrderPort("LIVE")
    pos = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos.exit_order_id = "ORD_EX_PREV"
    pos.pending_exit_reason = "SL_HIT"
    pos.unresolved_order_id = "ORD_EX_PREV"
    pos.unresolved_order_side = "EXIT"
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="EXITING", position=pos)

    om.status_map["ORD_EX_PREV"] = [{"order_id": "ORD_EX_PREV", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}]
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out1 = ex.exit_long(pos, 164.0, "SL_HIT", state=state)
    assert out1.unresolved is True and len(om.sell_calls) == 0

    om.on_cancel_status["ORD_EX_PREV"] = {"order_id": "ORD_EX_PREV", "status": "CANCELLED", "filled_quantity": 325, "average_price": 164.0}
    out2 = ex.exit_long(pos, 163.0, "SL_HIT", state=state)
    assert out2.success is True and out2.status == "COMPLETE"
    assert len(om.sell_calls) == 1 and om.sell_calls[0]["quantity"] == 325
    assert pos.exit_filled_qty == 650 and pos.exit_price == pytest.approx(163.5)

    # 2. recover_interrupted with persisted ENTERING order_id & TokenException during exit_long
    om_rec = StubOrderPort("LIVE")
    pos_ent = _make_position()
    pos_ent.order_id = "ORD_ENT_PERSIST"
    state_ent = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="ENTERING", position=pos_ent)
    om_rec.status_map["ORD_ENT_PERSIST"] = [{"order_id": "ORD_ENT_PERSIST", "status": "COMPLETE", "filled_quantity": 650, "average_price": 182.0}]
    ex_rec = Long180Executor(om_rec, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    r_ent = ex_rec.recover_interrupted(pos_ent, state=state_ent)
    assert r_ent.success is True and r_ent.status == "COMPLETE"
    assert state_ent.status == "OPEN" and pos_ent.sl_price == pytest.approx(162.0)

    om_rec.next_sell_behaviors.append(TokenException("token expired on sell"))
    with pytest.raises(TokenException):
        ex_rec.exit_long(pos_ent, 222.0, "TP_HIT", state=state_ent)
    assert pos_ent.unresolved_order_id == "UNCONFIRMED_EXIT"
    assert state_ent.status == "EXITING"


def test_enter_long_returns_resolved_unresolved_without_double_buy() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS", lots=10, sl_points=20.0, tp_points=40.0)

    # 1. Resolved COMPLETE prior order must return immediately without re-buying
    om_full = StubOrderPort("LIVE")
    pos_full = _make_position()
    pos_full.order_id = "ORD_ENT_FULL"
    pos_full.unresolved_order_id = "ORD_ENT_FULL"
    pos_full.unresolved_order_side = "ENTRY"
    state_full = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="ENTERING", position=pos_full)
    om_full.status_map["ORD_ENT_FULL"] = [
        {"order_id": "ORD_ENT_FULL", "status": "COMPLETE", "filled_quantity": 650, "average_price": 185.0}
    ]
    ex_full = Long180Executor(om_full, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out_full = ex_full.enter_long(pos_full, 186.0, state=state_full)
    assert out_full.success is True and out_full.status == "COMPLETE"
    assert len(om_full.buy_calls) == 0
    assert pos_full.filled_qty == 650 and pos_full.entry_price == pytest.approx(185.0)
    assert state_full.status == "OPEN"

    # 2. Resolved PARTIAL UNCONFIRMED_ENTRY from broker positions() must not re-buy
    om_part = StubOrderPort("LIVE")
    kite_part = MagicMock()
    kite_part.orders.return_value = []
    kite_part.positions.return_value = {
        "net": [{"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 325, "average_price": 184.0}]
    }
    om_part.kite = kite_part
    pos_part = _make_position()
    pos_part.unresolved_order_id = "UNCONFIRMED_ENTRY"
    pos_part.unresolved_order_side = "ENTRY"
    state_part = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="ENTERING", position=pos_part)
    ex_part = Long180Executor(om_part, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out_part = ex_part.enter_long(pos_part, 186.0, state=state_part)
    assert out_part.success is True and out_part.status == "PARTIAL"
    assert len(om_part.buy_calls) == 0
    assert pos_part.filled_qty == 325 and pos_part.lots == 5
    assert state_part.status == "OPEN"

    # 3. Resolved ABORTED prior order must return ABORTED to caller (preserving grace-window guard)
    om_ab = StubOrderPort("LIVE")
    pos_ab = _make_position()
    pos_ab.order_id = "ORD_ENT_AB"
    pos_ab.unresolved_order_id = "ORD_ENT_AB"
    pos_ab.unresolved_order_side = "ENTRY"
    state_ab = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="ENTERING", position=pos_ab)
    om_ab.status_map["ORD_ENT_AB"] = [
        {"order_id": "ORD_ENT_AB", "status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}
    ]
    ex_ab = Long180Executor(om_ab, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out_ab = ex_ab.enter_long(pos_ab, 186.0, state=state_ab)
    assert out_ab.success is False and out_ab.status == "ABORTED"
    assert len(om_ab.buy_calls) == 0
    assert pos_ab.filled_qty == 0 and state_ab.status == "ABORTED"


def test_reconcile_unconfirmed_handles_positions_errors_and_invalid_net_while_propagating_token() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")

    # 1. UNCONFIRMED_ENTRY with transient positions() timeout returns UNRESOLVED across entry points
    om = StubOrderPort("LIVE")
    kite_err = MagicMock()
    kite_err.orders.return_value = []
    kite_err.positions.side_effect = TimeoutError("read timed out")
    om.kite = kite_err
    pos = _make_position()
    pos.unresolved_order_id = "UNCONFIRMED_ENTRY"
    pos.unresolved_order_side = "ENTRY"
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="ENTERING", position=pos)
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    out_rec = ex.reconcile_unresolved(pos, kite=kite_err, state=state)
    assert out_rec.unresolved is True and out_rec.status == "UNRESOLVED"
    assert pos.unresolved_order_id == "UNCONFIRMED_ENTRY"

    out_ri = ex.recover_interrupted(pos, kite=kite_err, state=state)
    assert out_ri.unresolved is True and out_ri.status == "UNRESOLVED"

    out_ent = ex.enter_long(pos, 185.0, state=state)
    assert out_ent.unresolved is True and out_ent.status == "UNRESOLVED"
    assert len(om.buy_calls) == 0

    # 2. UNCONFIRMED_EXIT with ConnectionError on positions() returns UNRESOLVED cleanly
    pos_ex = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos_ex.unresolved_order_id = "UNCONFIRMED_EXIT"
    pos_ex.unresolved_order_side = "EXIT"
    state_ex = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="EXITING", position=pos_ex)
    kite_conn = MagicMock()
    kite_conn.orders.return_value = []
    kite_conn.positions.side_effect = ConnectionError("network glitch")

    out_ex = ex.exit_long(pos_ex, 224.0, "TP_HIT", kite=kite_conn, state=state_ex)
    assert out_ex.unresolved is True and out_ex.status == "UNRESOLVED"
    assert len(om.sell_calls) == 0 and pos_ex.unresolved_order_id == "UNCONFIRMED_EXIT"

    # 3. Non-list 'net' payload returns UNRESOLVED instead of raising TypeError or mis-iterating
    kite_bad = MagicMock()
    kite_bad.orders.return_value = []
    kite_bad.positions.return_value = {"net": 123}
    out_bad = ex.reconcile_unresolved(pos_ex, kite=kite_bad, state=state_ex)
    assert out_bad.unresolved is True and out_bad.status == "UNRESOLVED"
    assert "missing net positions list" in out_bad.message

    # 4. TokenException on positions() must still propagate
    kite_tok = MagicMock()
    kite_tok.orders.return_value = []
    kite_tok.positions.side_effect = TokenException("expired")
    with pytest.raises(TokenException):
        ex.reconcile_unresolved(pos_ex, kite=kite_tok, state=state_ex)
    assert pos_ex.unresolved_order_id == "UNCONFIRMED_EXIT"

    # 5. UNCONFIRMED_EXIT when prev exit_order_id status lookup fails transiently vs TokenException
    pos_prev = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos_prev.exit_order_id = "ORD_EX_UNCONF"
    pos_prev.last_bid = 223.0
    pos_prev.unresolved_order_id = "UNCONFIRMED_EXIT"
    pos_prev.unresolved_order_side = "EXIT"
    state_prev = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="EXITING", position=pos_prev)
    kite_flat = MagicMock()
    kite_flat.orders.return_value = []
    kite_flat.positions.return_value = {"net": [{"tradingsymbol": "OTHER", "product": "MIS", "quantity": 1}]}

    class PrevErrPort(StubOrderPort):
        def __init__(self, exc: BaseException) -> None:
            super().__init__("LIVE")
            self._exc = exc

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            raise self._exc

    ex_tok_prev = Long180Executor(PrevErrPort(TokenException("expired")), cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    with pytest.raises(TokenException):
        ex_tok_prev.reconcile_unresolved(pos_prev, kite=kite_flat, state=state_prev)
    assert pos_prev.unresolved_order_id == "UNCONFIRMED_EXIT"

    ex_net_prev = Long180Executor(PrevErrPort(RuntimeError("transient status fail")), cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out_prev = ex_net_prev.reconcile_unresolved(pos_prev, kite=kite_flat, state=state_prev)
    assert out_prev.success is True and out_prev.status == "COMPLETE"
    assert pos_prev.exit_filled_qty == 650 and pos_prev.exit_price == pytest.approx(223.0)


def test_reconcile_unresolved_preserves_recorded_and_exit_px_on_zero_avg_px() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")

    # 1. Single-batch exit timeout with avg_px=0.0 keeps recorded 224.0 across repeated avg_px=0.0 OPEN/CANCELLED polls
    om = StubOrderPort("LIVE")
    pos = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos)
    om.status_map["ORD_0PX_EX"] = [
        {"order_id": "ORD_0PX_EX", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0},
        {"order_id": "ORD_0PX_EX", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0},
    ]
    om.next_sell_behaviors.append({"order_id": "ORD_0PX_EX"})
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    out1 = ex.exit_long(pos, 224.0, "TP_HIT", state=state)
    assert out1.unresolved is True
    assert pos.exit_price == pytest.approx(224.0)
    assert pos.unresolved_recorded_px == pytest.approx(224.0)

    # Second poll returns OPEN with avg_px=0.0 (last_bid/last_ltp still 0.0)
    om.status_map["ORD_0PX_EX"] = [
        {"order_id": "ORD_0PX_EX", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0}
    ]
    out2 = ex.reconcile_unresolved(pos, state=state)
    assert out2.unresolved is True
    assert pos.exit_price == pytest.approx(224.0)
    assert pos.unresolved_recorded_px == pytest.approx(224.0)

    # Cancel poll still reports avg_px=0.0 -> must NOT overwrite exit_price down to entry_price (185.0)
    om.on_cancel_status["ORD_0PX_EX"] = {
        "order_id": "ORD_0PX_EX",
        "status": "CANCELLED",
        "filled_quantity": 260,
        "average_price": 0.0,
    }
    out3 = ex.reconcile_unresolved(pos, state=state)
    assert out3.unresolved is False and out3.status == "PARTIAL"
    assert pos.exit_filled_qty == 260 and pos.remaining_qty == 390
    assert pos.exit_price == pytest.approx(224.0)

    # 2. Multi-batch exit: prior 130 @ 220.0 + current 260 @ 224.0 -> unresolved_recorded_px takes priority over blended exit_price
    om2 = StubOrderPort("LIVE")
    pos2 = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos2.exit_filled_qty = 130
    pos2.exit_price = 220.0
    state2 = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos2)
    om2.status_map["ORD_0PX_MB"] = [
        {"order_id": "ORD_0PX_MB", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0},
        {"order_id": "ORD_0PX_MB", "status": "OPEN", "filled_quantity": 260, "average_price": 0.0},
    ]
    om2.next_sell_behaviors.append({"order_id": "ORD_0PX_MB"})
    ex2 = Long180Executor(om2, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    out_mb1 = ex2.exit_long(pos2, 224.0, "TP_HIT", state=state2)
    expected_blend = (130 * 220.0 + 260 * 224.0) / 390.0
    assert out_mb1.unresolved is True
    assert pos2.exit_price == pytest.approx(expected_blend)
    assert pos2.unresolved_recorded_px == pytest.approx(224.0)

    om2.on_cancel_status["ORD_0PX_MB"] = {
        "order_id": "ORD_0PX_MB",
        "status": "CANCELLED",
        "filled_quantity": 260,
        "average_price": 0.0,
    }
    out_mb2 = ex2.reconcile_unresolved(pos2, state=state2)
    assert out_mb2.unresolved is False and out_mb2.status == "PARTIAL"
    assert pos2.exit_filled_qty == 390
    assert pos2.exit_price == pytest.approx(expected_blend)

    # 3. Prior exit_price fallback when unresolved_recorded_px == 0.0 (initial 0-fill timeout then fill w/ avg_px=0.0)
    om3 = StubOrderPort("LIVE")
    pos3 = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos3.exit_filled_qty = 130
    pos3.exit_price = 224.0
    pos3.exit_order_id = "ORD_0PX_EX3"
    pos3.unresolved_order_id = "ORD_0PX_EX3"
    pos3.unresolved_order_side = "EXIT"
    state3 = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="EXITING", position=pos3)
    om3.status_map["ORD_0PX_EX3"] = [
        {"order_id": "ORD_0PX_EX3", "status": "CANCELLED", "filled_quantity": 130, "average_price": 0.0}
    ]
    ex3 = Long180Executor(om3, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    out3 = ex3.reconcile_unresolved(pos3, state=state3)
    assert out3.unresolved is False and out3.status == "PARTIAL"
    assert pos3.exit_filled_qty == 260
    assert pos3.exit_price == pytest.approx(224.0)


def test_cancel_unconfirmed_working_orders_defers_on_non_list_orders_payload() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")
    om = StubOrderPort("LIVE")
    pos = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos.unresolved_order_id = "UNCONFIRMED_EXIT"
    pos.unresolved_order_side = "EXIT"
    state = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="EXITING", position=pos)
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    # 1. Initial orders() returns None / non-list dict -> must defer UNRESOLVED
    bad_payloads: List[Any] = [None, {"orders": []}]
    for bad_payload in bad_payloads:
        kite_bad = MagicMock()
        kite_bad.orders.return_value = bad_payload
        kite_bad.positions.return_value = {"net": []}
        out_bad = ex.reconcile_unresolved(pos, kite=kite_bad, state=state)
        assert out_bad.unresolved is True and out_bad.status == "UNRESOLVED"
        assert "invalid orders() payload" in out_bad.message
        kite_bad.positions.assert_not_called()

    # 2. Initial orders() sees open order, cancels it, but post-cancel refresh returns non-list -> must defer UNRESOLVED
    kite_refresh_bad = MagicMock()
    kite_refresh_bad.orders.side_effect = [
        [
            {
                "order_id": "ORD_OPEN_SELL",
                "tradingsymbol": "NIFTY26DEC24500CE",
                "transaction_type": "SELL",
                "product": "MIS",
                "status": "OPEN",
            }
        ],
        None,
    ]
    kite_refresh_bad.positions.return_value = {"net": []}
    out_ref = ex.reconcile_unresolved(pos, kite=kite_refresh_bad, state=state)
    assert out_ref.unresolved is True and out_ref.status == "UNRESOLVED"
    assert "ORD_OPEN_SELL" in om.cancelled_ids
    assert "invalid orders() payload" in out_ref.message
    kite_refresh_bad.positions.assert_not_called()


def test_real_order_manager_two_slice_buy_failure_recovers_without_double_buy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("strategy.order_manager._FREEZE_QTY_BY_PREFIX", (("NIFTY", 325, True),))
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS", lots=10, sl_points=20.0, tp_points=40.0)

    class TwoSliceBuyFailBroker:
        EXCHANGE_NFO = "NFO"
        PRODUCT_MIS = "MIS"
        VALIDITY_DAY = "DAY"
        VARIETY_REGULAR = "regular"
        TRANSACTION_TYPE_SELL = "SELL"
        TRANSACTION_TYPE_BUY = "BUY"
        ORDER_TYPE_LIMIT = "LIMIT"
        ORDER_TYPE_MARKET = "MARKET"

        def __init__(self, *, slice2_landed: bool) -> None:
            self.slice2_landed = slice2_landed
            self.place_calls = 0
            self.cancel_calls: List[str] = []
            self.open_orders: List[Dict[str, Any]] = []

        def place_order(self, **kwargs: Any) -> str:
            self.place_calls += 1
            if self.place_calls == 1:
                return "SL_B1"
            raise RuntimeError("socket timeout on buy slice 2")

        def order_history(self, order_id: str) -> List[Dict[str, Any]]:
            if order_id == "SL_B1":
                return [
                    {
                        "order_id": "SL_B1",
                        "status": "COMPLETE",
                        "filled_quantity": 325,
                        "pending_quantity": 0,
                        "average_price": 184.0,
                    }
                ]
            return []

        def cancel_order(self, variety: str, order_id: str) -> None:
            self.cancel_calls.append(order_id)

        def orders(self) -> List[Dict[str, Any]]:
            return [dict(row) for row in self.open_orders]

        def positions(self) -> Dict[str, Any]:
            if self.slice2_landed:
                return {
                    "net": [
                        {
                            "tradingsymbol": "NIFTY26DEC24500CE",
                            "product": "MIS",
                            "quantity": 650,
                            "average_price": 185.0,
                        }
                    ]
                }
            return {
                "net": [
                    {
                        "tradingsymbol": "NIFTY26DEC24500CE",
                        "product": "MIS",
                        "quantity": 325,
                        "average_price": 184.0,
                    }
                ]
            }

    # Scenario A: slice 1 filled 325, slice 2 timed out without landing on broker -> adopts 325 PARTIAL
    br_a = TwoSliceBuyFailBroker(slice2_landed=False)
    om_a = OrderManager(mode="LIVE", kite=br_a, product="MIS")
    ex_a = Long180Executor(om_a, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    pos_a = _make_position()
    state_a = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="WATCHING", position=pos_a)

    out_a1 = ex_a.enter_long(pos_a, 185.0, state=state_a)
    assert out_a1.unresolved is True and out_a1.status == "UNRESOLVED"
    assert pos_a.unresolved_order_id == "UNCONFIRMED_ENTRY"
    assert br_a.place_calls == 2

    out_a2 = ex_a.reconcile_unresolved(pos_a, kite=br_a, state=state_a)
    assert out_a2.success is True and out_a2.status == "PARTIAL"
    assert br_a.place_calls == 2  # NO double-buy!
    assert pos_a.filled_qty == 325 and pos_a.lots == 5
    assert pos_a.entry_price == pytest.approx(184.0)
    assert pos_a.sl_price == pytest.approx(164.0) and pos_a.tp_price == pytest.approx(224.0)
    assert state_a.status == "OPEN"

    # Scenario B: slice 2 actually landed on broker -> reconcile adopts full 650 without double-buy
    br_b = TwoSliceBuyFailBroker(slice2_landed=True)
    om_b = OrderManager(mode="LIVE", kite=br_b, product="MIS")
    ex_b = Long180Executor(om_b, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)
    pos_b = _make_position()
    state_b = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="WATCHING", position=pos_b)

    out_b1 = ex_b.enter_long(pos_b, 185.0, state=state_b)
    assert out_b1.unresolved is True
    out_b2 = ex_b.enter_long(pos_b, 185.0, state=state_b)  # calling enter_long again reconciles instead of re-buying
    assert out_b2.success is True and out_b2.status == "COMPLETE"
    assert br_b.place_calls == 2  # NO double-buy!
    assert pos_b.filled_qty == 650 and pos_b.lots == 10
    assert pos_b.entry_price == pytest.approx(185.0)
    assert state_b.status == "OPEN"


def test_exit_long_token_exception_in_market_escalation_preserves_limit_partial_and_recovers() -> None:
    cfg = Nifty180BuyerConfig(mode="LIVE", product="MIS")

    # Scenario A: LIMIT fills 260 @ 164.0, MARKET escalation raises TokenException (never landed),
    # recovery preserves 260 partial fill and sells ONLY remaining 390 @ 162.0
    om_a = StubOrderPort("LIVE")
    kite_a = MagicMock()
    kite_a.orders.return_value = []
    kite_a.positions.side_effect = [
        {"net": [{"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 650, "average_price": 185.0}]},
        {"net": [{"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 390, "average_price": 185.0}]},
        {"net": [{"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 390, "average_price": 185.0}]},
    ]
    om_a.kite = kite_a
    om_a.status_map["ORD_LIM_PART"] = [
        {"order_id": "ORD_LIM_PART", "status": "CANCELLED", "filled_quantity": 260, "average_price": 164.0}
    ]
    om_a.status_map["ORD_MKT_RETRY"] = [
        {"order_id": "ORD_MKT_RETRY", "status": "COMPLETE", "filled_quantity": 390, "average_price": 162.0}
    ]
    om_a.next_sell_behaviors.extend(
        [
            {"order_id": "ORD_LIM_PART", "status": "SUBMITTED"},
            TokenException("token expired on secondary MARKET escalation"),
            {"order_id": "ORD_MKT_RETRY", "status": "SUBMITTED"},
        ]
    )

    pos_a = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos_a.last_bid = 163.0
    state_a = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos_a)
    ex_a = Long180Executor(om_a, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    with pytest.raises(TokenException):
        ex_a.exit_long(pos_a, 164.0, "SL_HIT", kite=kite_a, state=state_a)
    assert pos_a.unresolved_order_id == "UNCONFIRMED_EXIT"
    assert pos_a.exit_filled_qty == 260
    assert pos_a.exit_price == pytest.approx(164.0)
    assert pos_a.remaining_qty == 390
    assert state_a.status == "EXITING"

    out_a = ex_a.exit_long(pos_a, 162.0, "SL_HIT", kite=kite_a, state=state_a)
    assert out_a.success is True and out_a.status == "COMPLETE"
    assert len(om_a.sell_calls) == 3  # initial LIMIT(650), failed MARKET(390), retry LIMIT(390) - NO double-sell of 650!
    assert om_a.sell_calls[2]["quantity"] == 390
    assert pos_a.exit_filled_qty == 650 and pos_a.remaining_qty == 0
    assert pos_a.exit_price == pytest.approx((260 * 164.0 + 390 * 162.0) / 650.0)
    assert state_a.status == "COMPLETED"

    # Scenario B: MARKET escalation actually landed and flattened broker before TokenException raised
    om_b = StubOrderPort("LIVE")
    kite_b = MagicMock()
    kite_b.orders.return_value = []
    kite_b.positions.side_effect = [
        {"net": [{"tradingsymbol": "NIFTY26DEC24500CE", "product": "MIS", "quantity": 650, "average_price": 185.0}]},
        {"net": [{"tradingsymbol": "OTHER", "product": "MIS", "quantity": 1}]},
    ]
    om_b.kite = kite_b
    om_b.status_map["ORD_LIM_B"] = [
        {"order_id": "ORD_LIM_B", "status": "CANCELLED", "filled_quantity": 260, "average_price": 164.0}
    ]
    om_b.next_sell_behaviors.extend(
        [
            {"order_id": "ORD_LIM_B", "status": "SUBMITTED"},
            TokenException("token expired right after MARKET fill"),
        ]
    )

    pos_b = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    pos_b.last_bid = 162.0
    state_b = Nifty180BuyerState(date="2026-12-25", mode="LIVE", status="OPEN", position=pos_b)
    ex_b = Long180Executor(om_b, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    with pytest.raises(TokenException):
        ex_b.exit_long(pos_b, 164.0, "SL_HIT", kite=kite_b, state=state_b)
    assert pos_b.exit_filled_qty == 260 and pos_b.remaining_qty == 390

    out_b = ex_b.reconcile_unresolved(pos_b, kite=kite_b, state=state_b)
    assert out_b.success is True and out_b.status == "COMPLETE"
    assert len(om_b.sell_calls) == 2  # NO third sell!
    assert pos_b.exit_filled_qty == 650 and pos_b.remaining_qty == 0
    assert pos_b.exit_price == pytest.approx((260 * 164.0 + 390 * 162.0) / 650.0)
    assert state_b.status == "COMPLETED"


def test_stall_exit_is_urgent_and_escalates_limit_timeout_to_market() -> None:
    from strategy.nifty_180_buyer.executor import URGENT_EXIT_REASONS

    assert "STALL_EXIT" in URGENT_EXIT_REASONS
    cfg = Nifty180BuyerConfig(mode="PAPER", product="MIS")
    om = StubOrderPort("PAPER")
    om.next_sell_behaviors.extend(
        [
            {"order_id": "SELL_LIM", "status": "SUBMITTED"},
            {"order_id": "SELL_MKT", "status": "SUBMITTED"},
        ]
    )
    om.status_map["SELL_LIM"] = [{"order_id": "SELL_LIM", "status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}]
    om.status_map["SELL_MKT"] = [{"order_id": "SELL_MKT", "status": "COMPLETE", "filled_quantity": 650, "average_price": 179.5}]
    pos = _make_position(filled_qty=650, entry_price=185.0, sl_price=165.0, tp_price=225.0)
    state = Nifty180BuyerState(date="2026-12-25", mode="PAPER", status="OPEN", position=pos)
    ex = Long180Executor(om, cfg, fill_timeout_sec=0.01, poll_sleep_sec=0.002)

    out = ex.exit_long(pos, 180.0, "STALL_EXIT", state=state)
    assert out.success is True and out.status == "COMPLETE"
    assert [c["order_type"] for c in om.sell_calls] == ["LIMIT", "MARKET"]
    assert pos.exit_reason == "STALL_EXIT" and state.status == "COMPLETED"

