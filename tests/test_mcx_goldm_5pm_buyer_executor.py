from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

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

    def set_lot_size(self, n: int) -> None:
        self.lot_sizes.append(n)
        self.lot_size = n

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
    assert om.cleared == ["BUY1", "EX1"]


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
            return {"order_id": "TP_REC", "status": "OPEN", "filled_quantity": 0, "average_price": price}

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

    # 3. ENTRY resolving to REJECTED / 0-fill resets active leg to IDLE and cleans pending keys
    st_rej = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        entry_order_id="ENT_REJ",
        unresolved_order_id="ENT_REJ",
        unresolved_order_side="ENTRY",
        extra={"_pending_tp_pct": 0.10, "_pending_sl_pct": 0.25},
    )
    ok_r, err_r = ex.reconcile_unresolved_order(st_rej)
    assert ok_r is True
    assert err_r == ""
    assert st_rej.status == "IDLE"
    assert st_rej.filled_qty == 0
    assert st_rej.unresolved_order_id == ""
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


def test_await_timeout_and_token_exception_preserve_unresolved_state_on_disk(tmp_path: Path) -> None:
    class TimeoutOM(_StrictLiveOMBase):
        def buy(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            return {"order_id": "ENT_OPEN", "status": "SUBMITTED"}

        def sell(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            return {"order_id": "EXT_OPEN", "status": "SUBMITTED"}

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": order_id, "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    ex_to = Mcx5pmExecutor(TimeoutOM(), spec, store, terminal_timeout_sec=0.01, poll_sleep_sec=0.002)

    st_ent = Mcx5pmPositionState(mode="LIVE")
    ent_res = ex_to.enter_long(
        st_ent, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.25, now_ist=datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)
    )
    assert ent_res.ok is False
    persisted = store.load()
    assert persisted is not None
    assert persisted["unresolved_order_id"] == "ENT_OPEN"
    assert persisted["unresolved_order_side"] == "ENTRY"

    st_ext = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2)
    ext_res = ex_to.exit_long(st_ext, bid_price=2050.0, reason="EMA_EXIT")
    assert ext_res.ok is False
    persisted_ext = store.load()
    assert persisted_ext is not None
    assert persisted_ext["unresolved_order_id"] == "EXT_OPEN"
    assert persisted_ext["unresolved_order_side"] == "EXIT"

    # TokenException mid-poll must propagate AND keep unresolved_order_id persisted on disk
    class TokenPollOM(_StrictLiveOMBase):
        def buy(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            return {"order_id": "ENT_TOK", "status": "SUBMITTED"}

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            raise TokenException("Invalid token")

    ex_tok = Mcx5pmExecutor(TokenPollOM(), spec, store, terminal_timeout_sec=0.5, poll_sleep_sec=0.001)
    st_tok = Mcx5pmPositionState(mode="LIVE")
    with pytest.raises(TokenException):
        ex_tok.enter_long(
            st_tok, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)
        )
    persisted_tok = store.load()
    assert persisted_tok is not None
    assert persisted_tok["entry_order_id"] == "ENT_TOK"
    assert persisted_tok["unresolved_order_id"] == "ENT_TOK"
    assert persisted_tok["unresolved_order_side"] == "ENTRY"


def test_unconfirmed_submit_and_placed_slice_exceptions_preserve_recovery_state(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")
    now = datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)

    # 1. enter_long unconfirmed_submit preserves unresolved ENTRY instead of resetting to IDLE
    class UnconfirmedBuyOM(_StrictLiveOMBase):
        def buy(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            err = RuntimeError("Read timed out")
            setattr(err, "unconfirmed_submit", True)
            raise err

    st_unc = Mcx5pmPositionState(mode="LIVE")
    res_unc = Mcx5pmExecutor(UnconfirmedBuyOM(), spec, store).enter_long(
        st_unc, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now
    )
    assert res_unc.ok is False
    assert st_unc.status == "ENTERING"
    assert st_unc.unresolved_order_side == "ENTRY"
    assert st_unc.unresolved_order_id != ""

    # 2. enter_long slice exception with placed_order_ids + filled_quantity preserves partial OPEN + unresolved
    class PartialBuyErrOM(_StrictLiveOMBase):
        def buy(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            err = RuntimeError("Slice 2 rejected")
            setattr(err, "placed_order_ids", ["SL1"])
            setattr(err, "filled_quantity", 1)
            setattr(err, "average_price", 2002.0)
            raise err

    st_part = Mcx5pmPositionState(mode="LIVE")
    res_part = Mcx5pmExecutor(PartialBuyErrOM(), spec, store).enter_long(
        st_part, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now
    )
    assert res_part.ok is False
    assert res_part.partial_fill is True
    assert st_part.status == "OPEN"
    assert st_part.filled_qty == 1
    assert st_part.entry_price == 2002.0
    assert st_part.unresolved_order_id == "SL1"
    assert st_part.unresolved_order_side == "ENTRY"

    # 3. Confirmed unsubmitted buy failure resets to IDLE
    class CleanBuyFailOM(_StrictLiveOMBase):
        def buy(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            raise RuntimeError("Insufficient funds")

    st_clean = Mcx5pmPositionState(mode="LIVE")
    res_clean = Mcx5pmExecutor(CleanBuyFailOM(), spec, store).enter_long(
        st_clean, _candidate(), lots=2, tp_pct=0.10, option_sl_pct=0.0, now_ist=now
    )
    assert res_clean.ok is False
    assert st_clean.status == "IDLE"
    assert st_clean.unresolved_order_id == ""

    # 4. exit_long with placed_order_ids preserves EXITING + unresolved EXIT
    class ExitSliceErrOM(_StrictLiveOMBase):
        def sell(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            err = RuntimeError("Exit slice 2 error")
            setattr(err, "placed_order_ids", ["EX_SL1"])
            raise err

    st_ex_err = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2)
    res_ex_err = Mcx5pmExecutor(ExitSliceErrOM(), spec, store).exit_long(st_ex_err, bid_price=2050.0, reason="EMA_EXIT")
    assert res_ex_err.ok is False
    assert st_ex_err.status == "EXITING"
    assert st_ex_err.exit_order_id == "EX_SL1"
    assert st_ex_err.unresolved_order_id == "EX_SL1"
    assert st_ex_err.unresolved_order_side == "EXIT"

    # 5. place_tp_order raising with placed_order_ids persists tp_order_id = placed_ids[-1]
    class TpSliceErrOM(_StrictLiveOMBase):
        def sell(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            err = RuntimeError("TP slice 2 error")
            setattr(err, "placed_order_ids", ["TP_S1", "TP_S2"])
            raise err

    st_tp_err = Mcx5pmPositionState(mode="LIVE", status="OPEN", opt_tsym="MCX:GOLDM27JAN130000CE", filled_qty=2, tp_price=2200.0)
    tp_res = Mcx5pmExecutor(TpSliceErrOM(), spec, store).place_tp_order(st_tp_err)
    assert tp_res == "TP_S2"
    assert st_tp_err.tp_order_id == "TP_S2"
    persisted_tp = store.load()
    assert persisted_tp is not None
    assert persisted_tp["tp_order_id"] == "TP_S2"
