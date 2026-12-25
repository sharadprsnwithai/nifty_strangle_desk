from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from kiteconnect.exceptions import TokenException
import pytest

from strategy.mcx_goldm_5pm_buyer.executor import Mcx5pmExecutionResult, Mcx5pmExecutor
from strategy.mcx_goldm_5pm_buyer.models import Mcx5pmPositionState
from strategy.mcx_goldm_5pm_buyer.signals import IST, Mcx5pmCandidate
from strategy.mcx_spreads.specs import get_mcx_spread_spec
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore


def _candidate() -> Mcx5pmCandidate:
    bar_dt = datetime(2026, 12, 24, 16, 15, tzinfo=IST)
    return Mcx5pmCandidate(
        direction="BULL",
        opt_type="CE",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        opt_strike=130000.0,
        opt_expiry=date(2027, 1, 25),
        fut_symbol="MCX:GOLDM27FEBFUT",
        fut_price=130120.0,
        opt_bid=1995.0,
        opt_ask=2000.0,
        opt_last=1998.0,
        dte_cal=32,
        signal_bar_dt=bar_dt,
        signal_bar_close_dt=datetime(2026, 12, 24, 16, 30, tzinfo=IST),
    )


class _StrictLiveOMBase:
    mode = "LIVE"
    kite: Any = None
    lot_size = 65

    def __init__(self) -> None:
        self.lot_sizes: List[int] = []
        self.buy_calls: List[Dict[str, Any]] = []
        self.sell_calls: List[Dict[str, Any]] = []
        self.cancelled: List[str] = []
        self.cleared: List[str] = []
        self.registered_slices: List[tuple[str, List[str]]] = []

    def set_lot_size(self, n: int) -> None:
        self.lot_sizes.append(n)
        self.lot_size = n

    def register_sliced_orders(self, primary_id: str, order_ids: Sequence[str]) -> None:
        self.registered_slices.append((primary_id, list(order_ids)))

    def clear_sliced_order(self, order_id: str) -> None:
        self.cleared.append(order_id)

    def buy(
        self,
        symbol: str,
        quantity: int,
        price: float,
        reason: str = "ENTRY",
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
    ) -> Dict[str, Any]:
        self.buy_calls.append(
            {
                "symbol": symbol,
                "quantity": quantity,
                "price": price,
                "reason": reason,
                "order_type": order_type,
                "buffer_pct": buffer_pct,
                "min_buffer_rs": min_buffer_rs,
                "product": product,
                "tick_size": tick_size,
            }
        )
        return {"order_id": "BUY1", "status": "COMPLETE", "filled_quantity": quantity, "average_price": 2000.0}

    def sell(
        self,
        symbol: str,
        quantity: int,
        price: float,
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
        rollback_on_slice_error: bool = True,
    ) -> Dict[str, Any]:
        self.sell_calls.append(
            {
                "symbol": symbol,
                "quantity": quantity,
                "price": price,
                "order_type": order_type,
                "buffer_pct": buffer_pct,
                "min_buffer_rs": min_buffer_rs,
                "product": product,
                "tick_size": tick_size,
                "rollback_on_slice_error": rollback_on_slice_error,
            }
        )
        return {"order_id": "EX1", "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

    def buy_to_cover(
        self,
        symbol: str,
        quantity: int,
        price: float,
        reason: str = "EXIT",
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
    ) -> Dict[str, Any]:
        return self.buy(
            symbol,
            quantity,
            price,
            reason=reason,
            order_type=order_type,
            buffer_pct=buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=tick_size,
        )

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        return {"order_id": order_id, "status": "COMPLETE", "filled_quantity": 2, "average_price": 2000.0}

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.append(order_id)
        return True


def test_executor_paper_entry_and_exit_uses_lots_qty_and_sets_tp(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "slices.json")
    ex = Mcx5pmExecutor(om, get_mcx_spread_spec("GOLDM"), store)
    state = Mcx5pmPositionState()
    now = datetime(2026, 12, 24, 16, 30, 6, tzinfo=IST)

    ent = ex.enter_long(state, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    assert isinstance(ent, Mcx5pmExecutionResult)
    assert ent.ok is True
    assert ent.filled_qty == 2
    assert ent.fill_price == 2000.0
    assert state.status == "OPEN"
    assert state.tp_price == 2200.0
    assert state.tp_order_id == ""  # PAPER never places resting SELL immediately
    assert state.sl_price == 0.0
    assert state.entry_charges > 0.0

    ext = ex.exit_long(state, bid_price=2205.0, reason="TP_TARGET", exit_buffer_pct=0.0)
    assert ext.ok is True
    assert ext.filled_qty == 2
    assert state.filled_qty == 0
    assert state.exit_filled_qty == 2
    assert state.exit_price == 2205.0


def test_executor_live_places_resting_tp_and_passes_no_rollback_on_sell(tmp_path: Path) -> None:
    class RecordingLiveOM(_StrictLiveOMBase):
        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            super().sell(
                symbol,
                quantity,
                price,
                order_type=order_type,
                buffer_pct=buffer_pct,
                min_buffer_rs=min_buffer_rs,
                product=product,
                tick_size=tick_size,
                rollback_on_slice_error=rollback_on_slice_error,
            )
            is_tp = buffer_pct == 0.0 and price == 2200.0
            oid = "TP1" if is_tp else "EX1"
            st = "OPEN" if is_tp else "COMPLETE"
            fq = 0 if is_tp else quantity
            return {"order_id": oid, "status": st, "filled_quantity": fq, "average_price": price}

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id == "TP1":
                return {"order_id": "TP1", "status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}
            return {"order_id": order_id, "status": "COMPLETE", "filled_quantity": 2, "average_price": 2000.0}

    om = RecordingLiveOM()
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    ex = Mcx5pmExecutor(om, get_mcx_spread_spec("GOLDM"), store)
    state = Mcx5pmPositionState(mode="LIVE")
    ent = ex.enter_long(
        state,
        _candidate(),
        lots=2,
        tp_pct=0.10,
        option_sl_pct=0.25,
        now_ist=datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST),
    )
    assert ent.ok is True
    assert om.lot_sizes
    assert all(sz == 1 for sz in om.lot_sizes)
    assert om.buy_calls[0]["quantity"] == 2
    assert om.buy_calls[0]["product"] == "NRML"
    assert om.buy_calls[0]["tick_size"] == 0.50
    assert state.sl_price == 1500.0
    assert state.tp_order_id == "TP1"
    assert om.sell_calls[0]["price"] == 2200.0
    assert om.sell_calls[0]["buffer_pct"] == 0.0
    assert om.sell_calls[0]["product"] == "NRML"
    assert om.sell_calls[0]["tick_size"] == 0.50
    assert om.sell_calls[0]["rollback_on_slice_error"] is False

    ext = ex.exit_long(state, bid_price=1950.0, reason="EMA_EXIT")
    assert ext.ok is True
    assert om.cancelled == ["TP1"]
    assert om.sell_calls[1]["price"] == 1950.0
    assert om.sell_calls[1]["buffer_pct"] == 0.02
    assert om.sell_calls[1]["product"] == "NRML"
    assert om.sell_calls[1]["tick_size"] == 0.50
    assert om.sell_calls[1]["rollback_on_slice_error"] is False
    assert om.cleared == ["BUY1", "EX1", "TP1"]


def test_cancel_before_exit_race_guard_detects_tp_filled_during_cancel(tmp_path: Path) -> None:
    class RaceOM(_StrictLiveOMBase):
        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            super().sell(
                symbol,
                quantity,
                price,
                order_type=order_type,
                buffer_pct=buffer_pct,
                min_buffer_rs=min_buffer_rs,
                product=product,
                tick_size=tick_size,
                rollback_on_slice_error=rollback_on_slice_error,
            )
            return {"order_id": "TP1", "status": "OPEN", "filled_quantity": 0, "average_price": price}

        def cancel_order(self, order_id: str) -> bool:
            raise RuntimeError("Order already executed")

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": "TP1", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2200.0}

    om = RaceOM()
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    ex = Mcx5pmExecutor(om, get_mcx_spread_spec("GOLDM"), store, poll_sleep_sec=0.005)
    state = Mcx5pmPositionState(mode="LIVE")
    ex.enter_long(
        state,
        _candidate(),
        lots=2,
        tp_pct=0.10,
        option_sl_pct=0.0,
        now_ist=datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST),
    )

    # Exit must NOT place a second SELL when TP1 actually filled before cancel took effect.
    ext = ex.exit_long(state, bid_price=2150.0, reason="EMA_EXIT")
    assert ext.ok is True
    assert ext.tp_filled_during_cancel is True
    assert ext.fill_price == 2200.0
    assert len(om.sell_calls) == 1  # only the initial TP order, zero duplicate SELL
    assert state.filled_qty == 0
    assert om.cleared == ["BUY1", "TP1"]


def test_reconcile_unresolved_order_entry_sets_tp_sl_and_prevents_double_buy(tmp_path: Path) -> None:
    class EntryResolveOM(_StrictLiveOMBase):
        def __init__(self) -> None:
            super().__init__()
            self.statuses: Dict[str, Dict[str, Any]] = {
                "ENT1": {"order_id": "ENT1", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2000.0},
                "ENT_REJ": {"order_id": "ENT_REJ", "status": "REJECTED", "filled_quantity": 0, "average_price": 0.0},
            }

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            super().sell(
                symbol,
                quantity,
                price,
                order_type=order_type,
                buffer_pct=buffer_pct,
                min_buffer_rs=min_buffer_rs,
                product=product,
                tick_size=tick_size,
                rollback_on_slice_error=rollback_on_slice_error,
            )
            is_tp = buffer_pct == 0.0
            oid = "TP_REC" if is_tp else "EX_REC"
            st = "OPEN" if is_tp else "COMPLETE"
            fq = 0 if is_tp else quantity
            return {"order_id": oid, "status": st, "filled_quantity": fq, "average_price": price}

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return self.statuses[order_id]

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    om = EntryResolveOM()
    ex = Mcx5pmExecutor(om, spec, store)

    # 1. Unresolved ENTRY resolves to OPEN with _pending_tp_pct/_pending_sl_pct -> sets entry_time, TP, SL, resting TP
    st_entry = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="ENT1",
        unresolved_order_id="ENT1",
        unresolved_order_side="ENTRY",
        extra={"_pending_tp_pct": 0.10, "_pending_sl_pct": 0.25},
    )
    now = datetime(2026, 12, 24, 16, 30, 10, tzinfo=IST)
    ok_e, err_e = ex.reconcile_unresolved_order(st_entry, now_ist=now)
    assert ok_e is True
    assert err_e == ""
    assert st_entry.status == "OPEN"
    assert st_entry.filled_qty == 2
    assert st_entry.entry_price == 2000.0
    assert st_entry.entry_time == now.isoformat()
    assert st_entry.tp_price == 2200.0
    assert st_entry.sl_price == 1500.0
    assert st_entry.tp_order_id == "TP_REC"
    assert st_entry.entry_charges > 0.0
    assert st_entry.unresolved_order_id == ""
    assert "_pending_tp_pct" not in st_entry.extra
    assert "_pending_sl_pct" not in st_entry.extra

    # 2. enter_long must refuse double-buy when reconcile_unresolved_order resolves ENTRY to OPEN
    st_dup = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="ENT1",
        unresolved_order_id="ENT1",
        unresolved_order_side="ENTRY",
    )
    om.buy_calls.clear()
    dup_res = ex.enter_long(st_dup, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.25, now_ist=now)
    assert dup_res.ok is False
    assert om.buy_calls == []
    assert st_dup.status == "OPEN"
    assert st_dup.filled_qty == 2
    assert st_dup.tp_price == 2200.0

    # 3. exit_long resolving an unresolved ENTRY must pass place_tp=False (no resting TP placed just to cancel)
    om.sell_calls.clear()
    st_ex_entry = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="ENT1",
        unresolved_order_id="ENT1",
        unresolved_order_side="ENTRY",
        extra={"_pending_tp_pct": 0.10, "_pending_sl_pct": 0.25},
    )
    ex_from_unres = ex.exit_long(st_ex_entry, bid_price=2050.0, reason="EMA_EXIT")
    assert ex_from_unres.ok is True
    assert len(om.sell_calls) == 1  # only the exit SELL, never a resting TP SELL
    assert om.sell_calls[0]["price"] == 2050.0
    assert om.cancelled == []

    # 4. ENTRY resolving to REJECTED / 0-fill resets active leg, clears oid & _retired_order_ids
    st_rej = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="ENT_REJ",
        unresolved_order_id="ENT_REJ",
        unresolved_order_side="ENTRY",
        extra={"_pending_tp_pct": 0.10, "_pending_sl_pct": 0.25, "_retired_order_ids": ["RET_E0"]},
    )
    om.cleared.clear()
    ok_r, err_r = ex.reconcile_unresolved_order(st_rej)
    assert ok_r is True
    assert err_r == ""
    assert st_rej.status == "IDLE"
    assert st_rej.filled_qty == 0
    assert st_rej.unresolved_order_id == ""
    assert set(om.cleared) == {"ENT_REJ", "RET_E0"}
    assert "_retired_order_ids" not in st_rej.extra
    assert "_pending_tp_pct" not in st_rej.extra
    assert "_pending_sl_pct" not in st_rej.extra


def test_reconcile_unresolved_order_exit_and_tp_resting_paths(tmp_path: Path) -> None:
    class StatusMapOM(_StrictLiveOMBase):
        def __init__(self, statuses: Dict[str, Dict[str, Any]]) -> None:
            super().__init__()
            self.statuses = statuses

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return self.statuses[order_id]

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")

    # 1. EXIT partial CANCELLED -> remains OPEN for remaining lot, does not clear slices
    om_xp = StatusMapOM({"EXT1": {"order_id": "EXT1", "status": "CANCELLED", "filled_quantity": 1, "average_price": 2100.0}})
    ex_xp = Mcx5pmExecutor(om_xp, spec, store)
    st_exit = Mcx5pmPositionState(
        mode="LIVE",
        status="EXITING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="BUY1",
        exit_order_id="EXT1",
        filled_qty=2,
        entry_price=2000.0,
        unresolved_order_id="EXT1",
        unresolved_order_side="EXIT",
    )
    ok_xp, _ = ex_xp.reconcile_unresolved_order(st_exit)
    assert ok_xp is True
    assert st_exit.status == "OPEN"
    assert st_exit.filled_qty == 1
    assert st_exit.exit_filled_qty == 1
    assert st_exit.exit_price == 2100.0
    assert om_xp.cleared == []

    # 2. EXIT final COMPLETE -> clears entry + exit order IDs
    om_xf = StatusMapOM({"EXT2": {"order_id": "EXT2", "status": "COMPLETE", "filled_quantity": 1, "average_price": 2120.0}})
    ex_xf = Mcx5pmExecutor(om_xf, spec, store)
    st_exit.status = "EXITING"
    st_exit.exit_order_id = "EXT2"
    st_exit.unresolved_order_id = "EXT2"
    st_exit.unresolved_order_side = "EXIT"
    ok_xf, _ = ex_xf.reconcile_unresolved_order(st_exit)
    assert ok_xf is True
    assert st_exit.filled_qty == 0
    assert st_exit.exit_filled_qty == 2
    assert st_exit.exit_price == 2110.0
    assert om_xf.cleared == ["BUY1", "EXT2"]

    # 3. TP_RESTING 0-fill CANCELLED -> clears tp_order_id, stays OPEN with 2 lots
    om_tp0 = StatusMapOM({"TP0": {"order_id": "TP0", "status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}})
    st_tp0 = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="B1",
        tp_order_id="TP0",
        filled_qty=2,
        tp_price=2200.0,
        unresolved_order_id="TP0",
        unresolved_order_side="TP_RESTING",
    )
    ok_tp0, _ = Mcx5pmExecutor(om_tp0, spec, store).reconcile_unresolved_order(st_tp0)
    assert ok_tp0 is True
    assert st_tp0.status == "OPEN"
    assert st_tp0.filled_qty == 2
    assert st_tp0.tp_order_id == ""
    assert st_tp0.unresolved_order_id == ""

    # 4. TP_RESTING partial fill -> reduces filled_qty, accumulates exit, stays OPEN
    om_tpp = StatusMapOM({"TPP": {"order_id": "TPP", "status": "CANCELLED", "filled_quantity": 1, "average_price": 2200.0}})
    st_tpp = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="B1",
        tp_order_id="TPP",
        filled_qty=2,
        tp_price=2200.0,
        unresolved_order_id="TPP",
        unresolved_order_side="TP_RESTING",
    )
    ok_tpp, _ = Mcx5pmExecutor(om_tpp, spec, store).reconcile_unresolved_order(st_tpp)
    assert ok_tpp is True
    assert st_tpp.status == "OPEN"
    assert st_tpp.filled_qty == 1
    assert st_tpp.exit_filled_qty == 1
    assert st_tpp.exit_price == 2200.0
    assert st_tpp.tp_order_id == ""
    assert st_tpp.extra.get("_retired_order_ids") == ["TPP"]
    assert om_tpp.cleared == []

    # 5. TP_RESTING COMPLETE full fill -> flat, clears order IDs including TP oid
    om_tpf = StatusMapOM({"TPF": {"order_id": "TPF", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2200.0}})
    st_tpf = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="B1",
        tp_order_id="TPF",
        filled_qty=2,
        tp_price=2200.0,
        unresolved_order_id="TPF",
        unresolved_order_side="TP_RESTING",
    )
    ok_tpf, _ = Mcx5pmExecutor(om_tpf, spec, store).reconcile_unresolved_order(st_tpf)
    assert ok_tpf is True
    assert st_tpf.filled_qty == 0
    assert st_tpf.exit_filled_qty == 2
    assert st_tpf.tp_order_id == ""
    assert om_tpf.cleared == ["B1", "TPF"]

    # 6. Non-terminal TP_RESTING during cancel_resting_tp_before_exit + reconcile_unresolved_order
    om_tp_open = StatusMapOM({"TP_OPEN": {"order_id": "TP_OPEN", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}})
    ex_tp_open = Mcx5pmExecutor(om_tp_open, spec, store, terminal_timeout_sec=0.01, poll_sleep_sec=0.002)
    st_tp_open = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="B1",
        tp_order_id="TP_OPEN",
        filled_qty=2,
        tp_price=2200.0,
    )
    res_tp_open = ex_tp_open.exit_long(st_tp_open, bid_price=2050.0, reason="EMA_EXIT")
    assert res_tp_open.ok is False
    assert st_tp_open.unresolved_order_id == "TP_OPEN"
    assert st_tp_open.unresolved_order_side == "TP_RESTING"
    assert om_tp_open.sell_calls == []
    ok_still_open, err_still_open = ex_tp_open.reconcile_unresolved_order(st_tp_open)
    assert ok_still_open is False
    assert "TP_OPEN" in err_still_open


def test_pre_exit_reconciliation_open_partial_and_already_flat_externally(tmp_path: Path) -> None:
    class FakeKite:
        def __init__(self, broker_qty: int) -> None:
            self.broker_qty = broker_qty

        def positions(self) -> Dict[str, Any]:
            return {"net": [{"tradingsymbol": "GOLDM27JAN130000CE", "quantity": self.broker_qty}]}

    class LiveBookOM(_StrictLiveOMBase):
        def __init__(self, broker_qty: int) -> None:
            super().__init__()
            self.kite = FakeKite(broker_qty)

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")

    # Case A: Broker holds 2 lots -> submits SELL(quantity=2)
    om_open = LiveBookOM(broker_qty=2)
    st_open = Mcx5pmPositionState(
        mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", entry_order_id="B2", filled_qty=2, entry_price=2000.0
    )
    res_open = Mcx5pmExecutor(om_open, spec, store).exit_long(st_open, bid_price=2050.0, reason="EMA_EXIT")
    assert res_open.ok is True
    assert res_open.already_flat_externally is False
    assert om_open.sell_calls[0]["quantity"] == 2
    assert om_open.cleared == ["B2", "EX1"]

    # Case B: Broker holds 1 of 2 lots -> caps SELL to quantity=1
    om_partial = LiveBookOM(broker_qty=1)
    st_partial = Mcx5pmPositionState(
        mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", entry_order_id="B1", filled_qty=2, entry_price=2000.0
    )
    res_partial = Mcx5pmExecutor(om_partial, spec, store).exit_long(st_partial, bid_price=2050.0, reason="EMA_EXIT")
    assert res_partial.ok is True
    assert res_partial.already_flat_externally is False
    assert om_partial.sell_calls[0]["quantity"] == 1
    assert st_partial.filled_qty == 0
    assert st_partial.exit_filled_qty == 1

    # Case C: Broker already flat (0 qty) -> skips SELL, clears order IDs
    om_flat = LiveBookOM(broker_qty=0)
    st_flat = Mcx5pmPositionState(
        mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", entry_order_id="B0", filled_qty=2, entry_price=2000.0
    )
    res_flat = Mcx5pmExecutor(om_flat, spec, store).exit_long(st_flat, bid_price=2050.0, reason="EMA_EXIT")
    assert res_flat.ok is True
    assert res_flat.already_flat_externally is True
    assert om_flat.sell_calls == []
    assert st_flat.filled_qty == 0
    assert om_flat.cleared == ["B0"]


def test_await_timeout_and_token_errors_across_all_broker_paths(tmp_path: Path) -> None:
    class TimeoutOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            return {"order_id": "ENT_OPEN", "status": "SUBMITTED"}

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            return {"order_id": "EXT_OPEN", "status": "SUBMITTED"}

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": order_id, "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    now = datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)
    timeout_om = TimeoutOM()
    ex_to = Mcx5pmExecutor(timeout_om, spec, store, terminal_timeout_sec=0.01, poll_sleep_sec=0.002)

    st_ent = Mcx5pmPositionState(mode="LIVE")
    ent_res = ex_to.enter_long(st_ent, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.25, now_ist=now)
    assert ent_res.ok is False
    assert "ENT_OPEN" in timeout_om.cancelled
    persisted = store.load()
    assert persisted is not None
    assert persisted["unresolved_order_id"] == "ENT_OPEN"
    assert persisted["unresolved_order_side"] == "ENTRY"

    st_ext = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2)
    ext_res = ex_to.exit_long(st_ext, bid_price=2050.0, reason="EMA_EXIT")
    assert ext_res.ok is False
    assert "EXT_OPEN" in timeout_om.cancelled
    persisted_ext = store.load()
    assert persisted_ext is not None
    assert persisted_ext["unresolved_order_id"] == "EXT_OPEN"
    assert persisted_ext["unresolved_order_side"] == "EXIT"

    # TokenException mid-poll preserves unresolved_order_id on disk
    class TokenPollOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            return {"order_id": "ENT_TOK", "status": "SUBMITTED"}

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            raise TokenException("Invalid token")

    ex_tok = Mcx5pmExecutor(TokenPollOM(), spec, store, terminal_timeout_sec=0.5, poll_sleep_sec=0.001)
    st_tok = Mcx5pmPositionState(mode="LIVE")
    with pytest.raises(TokenException):
        ex_tok.enter_long(st_tok, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    persisted_tok = store.load()
    assert persisted_tok is not None
    assert persisted_tok["entry_order_id"] == "ENT_TOK"
    assert persisted_tok["unresolved_order_id"] == "ENT_TOK"
    assert persisted_tok["unresolved_order_side"] == "ENTRY"

    # TokenException raised directly on buy(), place_tp_order(), cancel_order(), exit_long sell(), and reconcile_unresolved_order()
    class DirectTokenOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            raise TokenException("Buy token expired")

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            raise TokenException("Sell token expired")

        def cancel_order(self, order_id: str) -> bool:
            raise TokenException("Cancel token expired")

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            raise TokenException("Status token expired")

    ex_dt = Mcx5pmExecutor(DirectTokenOM(), spec, store)
    with pytest.raises(TokenException):
        ex_dt.enter_long(Mcx5pmPositionState(mode="LIVE"), _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    with pytest.raises(TokenException):
        ex_dt.place_tp_order(
            Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, tp_price=2200.0)
        )
    with pytest.raises(TokenException):
        ex_dt.cancel_resting_tp_before_exit(
            Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, tp_order_id="TP1"),
            fallback_bid=2050.0,
        )
    with pytest.raises(TokenException):
        ex_dt.exit_long(
            Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2),
            bid_price=2050.0,
            reason="EMA_EXIT",
        )
    with pytest.raises(TokenException):
        ex_dt.reconcile_unresolved_order(
            Mcx5pmPositionState(mode="LIVE", status="ENTERING", unresolved_order_id="E1", unresolved_order_side="ENTRY")
        )


def test_unconfirmed_empty_oid_multislice_and_post_submit_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    now = datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)

    # 1. enter_long unconfirmed_submit blocks duplicate ENTRY via UNCONFIRMED_ENTRY (with empty unresolved_order_id)
    class UnconfirmedBuyOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            super().buy(
                symbol, quantity, price, reason, order_type, buffer_pct, min_buffer_rs, product, tick_size
            )
            err = RuntimeError("Read timed out")
            setattr(err, "unconfirmed_submit", True)
            raise err

    om_ub = UnconfirmedBuyOM()
    ex_ub = Mcx5pmExecutor(om_ub, spec, store)
    st_unc = Mcx5pmPositionState(mode="LIVE")
    res_unc = ex_ub.enter_long(st_unc, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    assert res_unc.ok is False
    assert st_unc.status == "ENTERING"
    assert st_unc.unresolved_order_id == ""
    assert st_unc.unresolved_order_side == "UNCONFIRMED_ENTRY"
    ok_u, err_u = ex_ub.reconcile_unresolved_order(st_unc)
    assert ok_u is False
    assert "UNCONFIRMED_ENTRY" in err_u
    assert len(om_ub.buy_calls) == 1
    dup_unc = ex_ub.enter_long(st_unc, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    assert dup_unc.ok is False
    assert len(om_ub.buy_calls) == 1

    # 2. Multi-slice placed_order_ids on enter_long registers ALL slices ["E1", "E2"] under primary "E1"
    #    and preserves _pending_tp_pct/_pending_sl_pct until all slices resolve
    class MultiSliceBuyErrOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            err = RuntimeError("Slice 2 rejected")
            setattr(err, "placed_order_ids", ["E1", "E2"])
            setattr(err, "filled_quantity", 1)
            setattr(err, "average_price", 2002.0)
            raise err

    om_msb = MultiSliceBuyErrOM()
    st_part = Mcx5pmPositionState(mode="LIVE")
    res_part = Mcx5pmExecutor(om_msb, spec, store).enter_long(
        st_part, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now
    )
    assert res_part.ok is False
    assert res_part.partial_fill is True
    assert st_part.status == "OPEN"
    assert st_part.filled_qty == 1
    assert st_part.entry_order_id == "E1"
    assert st_part.unresolved_order_id == "E1"
    assert st_part.unresolved_order_side == "ENTRY"
    assert om_msb.registered_slices == [("E1", ["E1", "E2"])]
    assert "_pending_tp_pct" in st_part.extra

    # 3. Confirmed unsubmitted buy failure resets to IDLE
    class CleanBuyFailOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            raise RuntimeError("Insufficient funds")

    st_clean = Mcx5pmPositionState(mode="LIVE")
    res_clean = Mcx5pmExecutor(CleanBuyFailOM(), spec, store).enter_long(
        st_clean, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now
    )
    assert res_clean.ok is False
    assert st_clean.status == "IDLE"
    assert st_clean.unresolved_order_id == ""

    # 4. exit_long unconfirmed_submit both fresh and AFTER prior partial exit EXT1:
    #    must NOT alias EXT1 into unresolved_order_id and must block duplicate SELL
    class UnconfirmedSellOM(_StrictLiveOMBase):
        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            super().sell(
                symbol, quantity, price, order_type, buffer_pct, min_buffer_rs, product, tick_size, rollback_on_slice_error
            )
            err = RuntimeError("Exit read timed out")
            setattr(err, "unconfirmed_submit", True)
            raise err

    om_us = UnconfirmedSellOM()
    ex_us = Mcx5pmExecutor(om_us, spec, store)
    st_us_fresh = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2)
    r_us_fresh = ex_us.exit_long(st_us_fresh, bid_price=2050.0, reason="EMA_EXIT")
    assert r_us_fresh.ok is False
    assert st_us_fresh.status == "EXITING"
    assert st_us_fresh.unresolved_order_id == ""
    assert st_us_fresh.unresolved_order_side == "UNCONFIRMED_EXIT"
    assert len(om_us.sell_calls) == 1
    r_us_dup = ex_us.exit_long(st_us_fresh, bid_price=2050.0, reason="EMA_EXIT")
    assert r_us_dup.ok is False
    assert len(om_us.sell_calls) == 1  # blocked duplicate SELL

    st_us_after_partial = Mcx5pmPositionState(
        mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", exit_order_id="EXT1", filled_qty=1, exit_filled_qty=1
    )
    r_us_part = ex_us.exit_long(st_us_after_partial, bid_price=2050.0, reason="EMA_EXIT")
    assert r_us_part.ok is False
    assert st_us_after_partial.unresolved_order_id == ""  # NEVER aliases EXT1!
    assert st_us_after_partial.unresolved_order_side == "UNCONFIRMED_EXIT"

    # 5. exit_long multi-slice placed_order_ids ["X1", "X2"] with exc.filled_quantity=1
    #    defers fill decrement to reconcile_unresolved_order (no double-count / 0-price decrement)
    class MultiSliceSellErrOM(_StrictLiveOMBase):
        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            err = RuntimeError("Exit slice 2 error")
            setattr(err, "placed_order_ids", ["X1", "X2"])
            setattr(err, "filled_quantity", 1)
            setattr(err, "average_price", 0.0)
            raise err

    om_msx = MultiSliceSellErrOM()
    st_ex_err = Mcx5pmPositionState(
        mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", exit_order_id="EXT1", filled_qty=1
    )
    res_ex_err = Mcx5pmExecutor(om_msx, spec, store).exit_long(st_ex_err, bid_price=2050.0, reason="EMA_EXIT")
    assert res_ex_err.ok is False
    assert st_ex_err.status == "EXITING"
    assert st_ex_err.filled_qty == 1  # deferred until reconcile_unresolved_order
    assert st_ex_err.exit_filled_qty == 0
    assert st_ex_err.exit_order_id == "X1"
    assert st_ex_err.unresolved_order_id == "X1"
    assert st_ex_err.unresolved_order_side == "EXIT"
    assert om_msx.registered_slices == [("X1", ["X1", "X2"])]

    # Resolving X1 -> COMPLETE clears all retired & active order IDs including EXT1, X1, X2
    monkeypatch.setattr(
        om_msx,
        "get_order_status",
        lambda order_id: {
            "order_id": order_id,
            "status": "COMPLETE",
            "filled_quantity": 1,
            "average_price": 2050.0,
        },
    )
    ok_msx, _ = Mcx5pmExecutor(om_msx, spec, store).reconcile_unresolved_order(st_ex_err)
    assert ok_msx is True
    assert st_ex_err.filled_qty == 0
    assert set(om_msx.cleared) == {"EXT1", "X1", "X2"}
    assert "_retired_order_ids" not in st_ex_err.extra

    # 6. place_tp_order: unconfirmed_submit blocks duplicate TP; placed_order_ids ["TP_S1", "TP_S2"] keeps primary "TP_S1"
    om_tp_unc = UnconfirmedSellOM()
    ex_tp_unc = Mcx5pmExecutor(om_tp_unc, spec, store)
    st_tp_unc = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, tp_price=2200.0)
    assert ex_tp_unc.place_tp_order(st_tp_unc) is None
    assert st_tp_unc.unresolved_order_side == "UNCONFIRMED_TP"
    assert len(om_tp_unc.sell_calls) == 1
    assert ex_tp_unc.place_tp_order(st_tp_unc) is None
    assert len(om_tp_unc.sell_calls) == 1  # blocked duplicate TP

    class MultiSliceTpErrOM(_StrictLiveOMBase):
        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            err = RuntimeError("TP slice 2 error")
            setattr(err, "placed_order_ids", ["TP_S1", "TP_S2"])
            raise err

    om_mstp = MultiSliceTpErrOM()
    st_tp_err = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, tp_price=2200.0)
    tp_res = Mcx5pmExecutor(om_mstp, spec, store).place_tp_order(st_tp_err)
    assert tp_res == "TP_S1"
    assert st_tp_err.tp_order_id == "TP_S1"
    assert om_mstp.registered_slices == [("TP_S1", ["TP_S1", "TP_S2"])]

    # 7. Post-submit non-token exception in _await_order_terminal preserves submitted_oid (entry & exit)
    class PostSubmitFailOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            return {"order_id": "POST_BUY1", "status": "SUBMITTED"}

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            return {"order_id": "POST_EX1", "status": "SUBMITTED"}

    ex_ps = Mcx5pmExecutor(PostSubmitFailOM(), spec, store)

    def _boom_await(order_res: Dict[str, Any], fallback_price: float) -> tuple[str, int, float]:
        raise RuntimeError("Poll exploded")

    monkeypatch.setattr(ex_ps, "_await_order_terminal", _boom_await)
    st_ps = Mcx5pmPositionState(mode="LIVE")
    ps_res = ex_ps.enter_long(st_ps, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    assert ps_res.ok is False
    assert st_ps.entry_order_id == "POST_BUY1"
    assert st_ps.unresolved_order_id == "POST_BUY1"
    assert st_ps.unresolved_order_side == "ENTRY"
    assert st_ps.status == "ENTERING"

    st_ps_ex = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2)
    ps_ex_res = ex_ps.exit_long(st_ps_ex, bid_price=2050.0, reason="EMA_EXIT")
    assert ps_ex_res.ok is False
    assert st_ps_ex.exit_order_id == "POST_EX1"
    assert st_ps_ex.unresolved_order_id == "POST_EX1"
    assert st_ps_ex.unresolved_order_side == "EXIT"
    assert st_ps_ex.status == "EXITING"

    # 8. Non-terminal broker response with empty order_id marks UNCONFIRMED_* rather than losing state
    class EmptyOidOM(_StrictLiveOMBase):
        def buy(
            self,
            symbol: str,
            quantity: int,
            price: float,
            reason: str = "ENTRY",
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
        ) -> Dict[str, Any]:
            return {"order_id": "", "status": "OPEN"}

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            return {"order_id": "", "status": "OPEN"}

    ex_eo = Mcx5pmExecutor(EmptyOidOM(), spec, store)
    st_eo_ent = Mcx5pmPositionState(mode="LIVE")
    assert ex_eo.enter_long(st_eo_ent, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now).ok is False
    assert st_eo_ent.unresolved_order_side == "UNCONFIRMED_ENTRY"

    st_eo_ext = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2)
    assert ex_eo.exit_long(st_eo_ext, bid_price=2050.0, reason="EMA_EXIT").ok is False
    assert st_eo_ext.unresolved_order_side == "UNCONFIRMED_EXIT"
    assert st_eo_ext.status == "EXITING"

    st_eo_tp = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, tp_price=2200.0)
    assert ex_eo.place_tp_order(st_eo_tp) is None
    assert st_eo_tp.unresolved_order_side == "UNCONFIRMED_TP"

    # 9. state_store.save() raising after empty-oid non-terminal response preserves UNCONFIRMED_ENTRY / UNCONFIRMED_EXIT
    class FailOnUnconfirmedStore(JsonStateStore):
        def save(self, state_dict: Dict[str, Any]) -> bool:
            if str(state_dict.get("unresolved_order_side", "")).startswith("UNCONFIRMED_"):
                raise RuntimeError("Simulated disk failure")
            return super().save(state_dict)

    fail_store = FailOnUnconfirmedStore(tmp_path / "fail_state.json", enable_fallback=False)
    ex_fail_save = Mcx5pmExecutor(EmptyOidOM(), spec, fail_store)
    st_fs_ent = Mcx5pmPositionState(mode="LIVE")
    with pytest.raises(RuntimeError, match="Simulated disk failure"):
        ex_fail_save.enter_long(st_fs_ent, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    assert st_fs_ent.status == "ENTERING"
    assert st_fs_ent.unresolved_order_side == "UNCONFIRMED_ENTRY"

    st_fs_ext = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2)
    with pytest.raises(RuntimeError, match="Simulated disk failure"):
        ex_fail_save.exit_long(st_fs_ext, bid_price=2050.0, reason="EMA_EXIT")
    assert st_fs_ext.status == "EXITING"
    assert st_fs_ext.unresolved_order_side == "UNCONFIRMED_EXIT"

    # 10. cancel_resting_tp_before_exit persists updated _retired_order_ids on disk before returning
    class PartialCancelTpOM(_StrictLiveOMBase):
        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": order_id, "status": "CANCELLED", "filled_quantity": 1, "average_price": 2200.0}

    st_pctp = Mcx5pmPositionState(
        mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", tp_order_id="TP_PART", filled_qty=2, tp_price=2200.0
    )
    flat_or_def, tp_q, _ = Mcx5pmExecutor(PartialCancelTpOM(), spec, store).cancel_resting_tp_before_exit(st_pctp, 2100.0)
    assert flat_or_def is False
    assert tp_q == 1
    persisted_pctp = store.load()
    assert persisted_pctp is not None
    assert persisted_pctp.get("_retired_order_ids") == ["TP_PART"]


def test_await_timeout_cancels_to_cancelled_and_escalates_exit_to_market(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    now = datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)

    # 1. _await_order_terminal polls BEFORE sleeping and falls back to fill_price when average_price is absent
    class ImmediateFillPriceOM(_StrictLiveOMBase):
        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": order_id, "status": "COMPLETE", "filled_quantity": 2, "fill_price": 2012.5}

    ex_imm = Mcx5pmExecutor(ImmediateFillPriceOM(), spec, store, terminal_timeout_sec=0.0, poll_sleep_sec=10.0)
    st_imm, fq_imm, px_imm = ex_imm._await_order_terminal({"order_id": "IMM1", "status": "SUBMITTED"}, 1990.0)
    assert (st_imm, fq_imm, px_imm) == ("COMPLETE", 2, 2012.5)

    # 2. Timed-out ENTRY cancels and resolves CANCELLED (0 filled) -> resets IDLE cleanly
    class CancelToCancelledOM(_StrictLiveOMBase):
        def __init__(self) -> None:
            super().__init__()
            self.statuses: Dict[str, Dict[str, Any]] = {}

        def buy(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.buy_calls.append({"symbol": symbol, "quantity": quantity, "price": price})
            self.statuses["ENT_TO"] = {"order_id": "ENT_TO", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}
            return {"order_id": "ENT_TO", "status": "SUBMITTED"}

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            super().sell(
                symbol, quantity, price, order_type, buffer_pct, min_buffer_rs, product, tick_size, rollback_on_slice_error
            )
            oid = f"EX_{len(self.sell_calls)}"
            if order_type == "LIMIT":
                self.statuses[oid] = {"order_id": oid, "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}
                return {"order_id": oid, "status": "SUBMITTED"}
            self.statuses[oid] = {"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}
            return {"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

        def cancel_order(self, order_id: str) -> bool:
            self.cancelled.append(order_id)
            if order_id in self.statuses:
                self.statuses[order_id]["status"] = "CANCELLED"
            return True

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return dict(self.statuses[order_id])

    om_cc = CancelToCancelledOM()
    ex_cc = Mcx5pmExecutor(om_cc, spec, store, terminal_timeout_sec=0.01, poll_sleep_sec=0.002)
    st_ent = Mcx5pmPositionState(mode="LIVE")
    ent_res = ex_cc.enter_long(st_ent, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    assert ent_res.ok is False
    assert om_cc.cancelled == ["ENT_TO"]
    assert st_ent.status == "IDLE"
    assert st_ent.unresolved_order_id == ""

    # 3. Timed-out LIMIT exit cancels to CANCELLED -> status returns to OPEN, _exit_retries=1 -> retry uses MARKET & clears _exit_retries
    st_ex = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, entry_price=2000.0)
    r1 = ex_cc.exit_long(st_ex, bid_price=1950.0, reason="EMA_EXIT")
    assert r1.ok is False
    assert om_cc.sell_calls[0]["order_type"] == "LIMIT"
    assert "EX_1" in om_cc.cancelled
    assert st_ex.status == "OPEN"
    assert st_ex.unresolved_order_id == ""
    assert st_ex.extra.get("_exit_retries") == 1

    r2 = ex_cc.exit_long(st_ex, bid_price=1945.0, reason="EMA_EXIT")
    assert r2.ok is True
    assert om_cc.sell_calls[1]["order_type"] == "MARKET"
    assert st_ex.filled_qty == 0
    assert "_exit_retries" not in st_ex.extra

    # 4. EOD / EOD_CARRYOVER exit uses MARKET immediately even when retries == 0
    st_eod = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, entry_price=2000.0)
    r_eod = ex_cc.exit_long(st_eod, bid_price=2010.0, reason="EOD")
    assert r_eod.ok is True
    assert om_cc.sell_calls[2]["order_type"] == "MARKET"

    # 5. reconcile_unresolved_order cancels non-terminal EXIT and sets status=OPEN so desk retries immediately
    om_cc.statuses["UNRES_EX"] = {"order_id": "UNRES_EX", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}
    st_unres_ex = Mcx5pmPositionState(
        mode="LIVE",
        status="EXITING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        filled_qty=2,
        exit_order_id="UNRES_EX",
        unresolved_order_id="UNRES_EX",
        unresolved_order_side="EXIT",
    )
    ok_uex, _ = ex_cc.reconcile_unresolved_order(st_unres_ex)
    assert ok_uex is True
    assert "UNRES_EX" in om_cc.cancelled
    assert st_unres_ex.status == "OPEN"
    assert st_unres_ex.unresolved_order_id == ""
    assert st_unres_ex.extra.get("_exit_retries", 0) >= 1

    # 6. Cancel failure keeps unresolved_order_id intact and propagates TokenException
    class CancelFailOM(_StrictLiveOMBase):
        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": order_id, "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}

        def cancel_order(self, order_id: str) -> bool:
            if order_id == "TOK":
                raise TokenException("expired")
            return False

    ex_cf = Mcx5pmExecutor(CancelFailOM(), spec, store, terminal_timeout_sec=0.01, poll_sleep_sec=0.002)
    st_cf = Mcx5pmPositionState(
        mode="LIVE", status="EXITING", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, unresolved_order_id="STUCK", unresolved_order_side="EXIT"
    )
    ok_cf, _ = ex_cf.reconcile_unresolved_order(st_cf)
    assert ok_cf is False
    assert st_cf.unresolved_order_id == "STUCK"

    st_tok = Mcx5pmPositionState(
        mode="LIVE", status="EXITING", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, unresolved_order_id="TOK", unresolved_order_side="EXIT"
    )
    with pytest.raises(TokenException):
        ex_cf.reconcile_unresolved_order(st_tok)


def test_broker_backed_unconfirmed_resolution_and_pre_exit_tp_check(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    now = datetime(2026, 12, 24, 16, 35, 0, tzinfo=IST)

    class BrokerKite:
        def __init__(self) -> None:
            self.order_rows: List[Dict[str, Any]] = []
            self.net_rows: List[Dict[str, Any]] = []
            self.orders_error: Optional[Exception] = None

        def orders(self) -> List[Dict[str, Any]]:
            if self.orders_error is not None:
                raise self.orders_error
            return list(self.order_rows)

        def positions(self) -> Dict[str, Any]:
            return {"net": list(self.net_rows), "day": []}

    class BrokerBackedOM(_StrictLiveOMBase):
        def __init__(self, kite: BrokerKite) -> None:
            super().__init__()
            self.kite = kite
            self.statuses: Dict[str, Dict[str, Any]] = {}

        def cancel_order(self, order_id: str) -> bool:
            self.cancelled.append(order_id)
            if order_id in self.statuses:
                self.statuses[order_id]["status"] = "CANCELLED"
            return True

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return dict(self.statuses[order_id])

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.0,
            product: Optional[str] = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            super().sell(symbol, quantity, price, order_type, buffer_pct, min_buffer_rs, product, tick_size, rollback_on_slice_error)
            oid = "TP_NEW" if buffer_pct == 0.0 else "EX_NEW"
            st = "OPEN" if buffer_pct == 0.0 else "COMPLETE"
            fq = 0 if buffer_pct == 0.0 else quantity
            return {"order_id": oid, "status": st, "filled_quantity": fq, "average_price": price}

    kite = BrokerKite()
    om = BrokerBackedOM(kite)
    ex = Mcx5pmExecutor(om, spec, store, terminal_timeout_sec=0.01, poll_sleep_sec=0.002)

    # 1. UNCONFIRMED_ENTRY with working BUY order in kite.orders() -> cancels, PositionBook=0 -> resets IDLE
    kite.order_rows = [
        {
            "order_id": "BUY_UNACK",
            "tradingsymbol": "GOLDM27JAN130000CE",
            "product": "NRML",
            "transaction_type": "BUY",
            "status": "OPEN",
            "filled_quantity": 0,
            "average_price": 0.0,
        }
    ]
    om.statuses["BUY_UNACK"] = {"order_id": "BUY_UNACK", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}
    st_u1 = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        unresolved_order_id="",
        unresolved_order_side="UNCONFIRMED_ENTRY",
        extra={"_pending_tp_pct": 0.10},
    )
    ok1, _ = ex.reconcile_unresolved_order(st_u1, now_ist=now)
    assert ok1 is True
    assert "BUY_UNACK" in om.cancelled
    assert st_u1.status == "IDLE"
    assert st_u1.unresolved_order_side == ""

    # 2. UNCONFIRMED_ENTRY absent in orders() (or COMPLETE) + PositionBook=2 -> promotes OPEN & places resting TP
    kite.order_rows = []
    kite.net_rows = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 2000.0}]
    st_u2 = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        unresolved_order_id="",
        unresolved_order_side="UNCONFIRMED_ENTRY",
        extra={"_pending_tp_pct": 0.10, "_pending_sl_pct": 0.20},
    )
    ok2, _ = ex.reconcile_unresolved_order(st_u2, now_ist=now)
    assert ok2 is True
    assert st_u2.status == "OPEN"
    assert st_u2.filled_qty == 2
    assert st_u2.tp_price == 2200.0
    assert st_u2.sl_price == 1600.0
    assert st_u2.tp_order_id == "TP_NEW"

    # 3. UNCONFIRMED_EXIT: adopts COMPLETE SELL 1 lot + PositionBook=1 -> opens remaining 1 lot; then 0 -> flat
    kite.order_rows = [
        {
            "order_id": "EX_UNACK",
            "tradingsymbol": "GOLDM27JAN130000CE",
            "product": "NRML",
            "transaction_type": "SELL",
            "status": "COMPLETE",
            "filled_quantity": 1,
            "average_price": 2120.0,
        }
    ]
    kite.net_rows = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 1, "average_price": 2000.0}]
    st_u3 = Mcx5pmPositionState(
        mode="LIVE",
        status="EXITING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="B1",
        filled_qty=2,
        entry_price=2000.0,
        unresolved_order_side="UNCONFIRMED_EXIT",
    )
    ok3, _ = ex.reconcile_unresolved_order(st_u3)
    assert ok3 is True
    assert st_u3.status == "OPEN"
    assert st_u3.filled_qty == 1
    assert st_u3.exit_filled_qty == 1
    assert st_u3.exit_price == 2120.0
    assert st_u3.unresolved_order_side == ""

    # 4. exit_long while UNCONFIRMED_TP is set: adopts resting SELL TP from orders() and cancels (filled during cancel)
    om.sell_calls.clear()
    om.cancelled.clear()
    kite.order_rows = [
        {
            "order_id": "TP_UNACK",
            "tradingsymbol": "GOLDM27JAN130000CE",
            "product": "NRML",
            "transaction_type": "SELL",
            "status": "OPEN",
            "filled_quantity": 0,
            "average_price": 0.0,
        }
    ]
    om.statuses["TP_UNACK"] = {"order_id": "TP_UNACK", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2200.0}
    kite.net_rows = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 2000.0}]
    st_tp_unconf = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="B1",
        filled_qty=2,
        entry_price=2000.0,
        tp_price=2200.0,
        unresolved_order_side="UNCONFIRMED_TP",
    )
    res_tp_found = ex.exit_long(st_tp_unconf, bid_price=2150.0, reason="EMA_EXIT")
    assert res_tp_found.ok is True
    assert res_tp_found.tp_filled_during_cancel is True
    assert "TP_UNACK" in om.cancelled
    assert om.sell_calls == []  # NO duplicate SELL submitted!

    # 5. exit_long while UNCONFIRMED_TP absent in orders() -> clears UNCONFIRMED_TP and submits exit SELL
    kite.order_rows = []
    st_tp_abs = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="B1",
        filled_qty=2,
        entry_price=2000.0,
        tp_price=2200.0,
        unresolved_order_side="UNCONFIRMED_TP",
    )
    res_tp_abs = ex.exit_long(st_tp_abs, bid_price=2150.0, reason="EOD")
    assert res_tp_abs.ok is True
    assert st_tp_abs.unresolved_order_side == ""
    assert len(om.sell_calls) == 1
    assert om.sell_calls[0]["order_type"] == "MARKET"

    # 6. Non-token error in orders() keeps UNCONFIRMED_* blocking; TokenException propagates
    kite.orders_error = RuntimeError("timeout")
    st_err = Mcx5pmPositionState(mode="LIVE", status="ENTERING", opt_tsym="MCX:GOLDM27JAN130000CE", unresolved_order_side="UNCONFIRMED_ENTRY")
    ok_err, _ = ex.reconcile_unresolved_order(st_err)
    assert ok_err is False
    kite.orders_error = TokenException("expired")
    with pytest.raises(TokenException):
        ex.reconcile_unresolved_order(st_err)


def test_exit_fill_guards_and_multislice_unconfirmed_sentinel(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    om = _StrictLiveOMBase()
    ex = Mcx5pmExecutor(om, spec, store)

    # 1. _apply_exit_fill refuses fill_price <= 0.0 and refuses double-count when filled_qty == 0 and exit_filled_qty > 0
    st_g = Mcx5pmPositionState(mode="LIVE", status="OPEN", filled_qty=2, exit_filled_qty=0, exit_price=0.0)
    assert ex._apply_exit_fill(st_g, 2, 0.0) == 0
    assert st_g.filled_qty == 2
    assert st_g.exit_filled_qty == 0

    assert ex._apply_exit_fill(st_g, 2, 2100.0) == 2
    assert st_g.filled_qty == 0
    assert st_g.exit_filled_qty == 2
    # Subsequent duplicate call must NOT increment exit_filled_qty beyond 2
    assert ex._apply_exit_fill(st_g, 1, 2150.0) == 0
    assert st_g.exit_filled_qty == 2

    # 2. _handle_exit_exception with exc_filled=2, exc_avg_px=0.0 and filled_qty=0 must NEVER return ok=True
    st_bad = Mcx5pmPositionState(mode="LIVE", status="EXITING", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=0, exit_filled_qty=0, exit_price=0.0)
    bad_exc = RuntimeError("sell failed")
    setattr(bad_exc, "filled_quantity", 2)
    setattr(bad_exc, "average_price", 0.0)
    bad_res = ex._handle_exit_exception(st_bad, "", "EMA_EXIT", bad_exc)
    assert bad_res.ok is False

    # 3. Multi-slice placed_order_ids + unconfirmed_submit=True stores _unconfirmed_extra_slice and transitions on resolve
    class SlicePlusUnconfirmedOM(_StrictLiveOMBase):
        def __init__(self) -> None:
            super().__init__()
            self.statuses = {
                "E1": {"order_id": "E1", "status": "COMPLETE", "filled_quantity": 100, "average_price": 2000.0},
                "X1": {"order_id": "X1", "status": "COMPLETE", "filled_quantity": 100, "average_price": 2100.0},
            }

        def buy(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            err = RuntimeError("Slice 2 unconfirmed")
            setattr(err, "placed_order_ids", ["E1"])
            setattr(err, "unconfirmed_submit", True)
            setattr(err, "filled_quantity", 100)
            setattr(err, "average_price", 2000.0)
            raise err

        def sell(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            err = RuntimeError("Exit slice 2 unconfirmed")
            setattr(err, "placed_order_ids", ["X1"])
            setattr(err, "unconfirmed_submit", True)
            raise err

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return dict(self.statuses[order_id])

    om_su = SlicePlusUnconfirmedOM()
    ex_su = Mcx5pmExecutor(om_su, spec, store)
    st_ms = Mcx5pmPositionState(mode="LIVE")
    now = datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)
    r_ent = ex_su.enter_long(st_ms, _candidate(), lots=150, tp_pct=0.10, option_sl_pct=0.0, now_ist=now)
    assert r_ent.ok is False
    assert st_ms.unresolved_order_id == "E1"
    assert st_ms.unresolved_order_side == "ENTRY"
    assert st_ms.extra.get("_unconfirmed_extra_slice") == "UNCONFIRMED_ENTRY"

    # Without broker kite on OM, resolving E1 transitions to UNCONFIRMED_ENTRY instead of forgetting slice 2
    ok_s1, _ = ex_su.reconcile_unresolved_order(st_ms, now_ist=now)
    assert ok_s1 is False
    assert st_ms.unresolved_order_id == ""
    assert st_ms.unresolved_order_side == "UNCONFIRMED_ENTRY"
    assert "_unconfirmed_extra_slice" not in st_ms.extra

    # Same for exit_long
    st_ms_ex = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=150, entry_price=2000.0)
    r_ex = ex_su.exit_long(st_ms_ex, bid_price=2100.0, reason="EMA_EXIT")
    assert r_ex.ok is False
    assert st_ms_ex.unresolved_order_id == "X1"
    assert st_ms_ex.extra.get("_unconfirmed_extra_slice") == "UNCONFIRMED_EXIT"
    ok_sx, _ = ex_su.reconcile_unresolved_order(st_ms_ex)
    assert ok_sx is False
    assert st_ms_ex.unresolved_order_id == ""
    assert st_ms_ex.unresolved_order_side == "UNCONFIRMED_EXIT"
    assert st_ms_ex.filled_qty == 50  # 100 filled from X1, 50 remaining pending UNCONFIRMED_EXIT verification
