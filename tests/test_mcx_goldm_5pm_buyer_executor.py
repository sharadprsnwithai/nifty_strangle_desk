from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List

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
    class RecordingLiveOM:
        mode = "LIVE"
        kite = None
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

        def clear_sliced_order(self, sym: str) -> None:
            self.cleared.append(sym)

        def buy(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            self.buy_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
            return {"order_id": "BUY1", "status": "COMPLETE", "filled_quantity": quantity, "average_price": 2000.0}

        def sell(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            self.sell_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
            is_tp = kwargs.get("buffer_pct") == 0.0 and price == 2200.0
            oid = "TP1" if is_tp else "EX1"
            st = "OPEN" if is_tp else "COMPLETE"
            fq = 0 if is_tp else quantity
            return {"order_id": oid, "status": st, "filled_quantity": fq, "average_price": price}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return self.buy(symbol, quantity, price, **kwargs)

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id == "TP1":
                return {"order_id": "TP1", "status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}
            return {"order_id": order_id, "status": "COMPLETE", "filled_quantity": 2, "average_price": 2000.0}

        def cancel_order(self, order_id: str) -> bool:
            self.cancelled.append(order_id)
            return True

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
    assert state.sl_price == 1500.0
    assert state.tp_order_id == "TP1"
    assert om.sell_calls[0]["price"] == 2200.0
    assert om.sell_calls[0]["buffer_pct"] == 0.0
    assert om.sell_calls[0]["rollback_on_slice_error"] is False

    ext = ex.exit_long(state, bid_price=1950.0, reason="EMA_EXIT")
    assert ext.ok is True
    assert om.cancelled == ["TP1"]
    assert om.sell_calls[1]["price"] == 1950.0
    assert om.sell_calls[1]["buffer_pct"] == 0.02
    assert om.sell_calls[1]["rollback_on_slice_error"] is False


def test_cancel_before_exit_race_guard_detects_tp_filled_during_cancel(tmp_path: Path) -> None:
    class RaceOM:
        mode = "LIVE"
        kite = None
        lot_size = 1

        def __init__(self) -> None:
            self.sell_calls = 0

        def set_lot_size(self, n: int) -> None:
            self.lot_size = n

        def buy(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return {"order_id": "B1", "status": "COMPLETE", "filled_quantity": quantity, "average_price": 2000.0}

        def sell(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            self.sell_calls += 1
            return {"order_id": "TP1", "status": "OPEN", "filled_quantity": 0, "average_price": price}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return self.buy(symbol, quantity, price, **kwargs)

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
    assert om.sell_calls == 1  # only the initial TP order, zero duplicate SELL
    assert state.filled_qty == 0


def test_reconcile_unresolved_order_entry_and_exit(tmp_path: Path) -> None:
    class UnresolvedOM:
        mode = "LIVE"
        kite = None
        lot_size = 1

        def __init__(self, statuses: Dict[str, Dict[str, Any]]) -> None:
            self.statuses = statuses
            self.cleared: List[str] = []

        def set_lot_size(self, n: int) -> None:
            self.lot_size = n

        def clear_sliced_order(self, sym: str) -> None:
            self.cleared.append(sym)

        def buy(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return {}

        def sell(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return {}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return {}

        def cancel_order(self, order_id: str) -> bool:
            return True

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return self.statuses[order_id]

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")

    # 1. ENTRY unresolved -> COMPLETE on poll
    om_entry = UnresolvedOM(
        {"ENT1": {"order_id": "ENT1", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2010.0}}
    )
    ex_entry = Mcx5pmExecutor(om_entry, spec, store)
    st_entry = Mcx5pmPositionState(
        mode="LIVE",
        status="ENTERING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        unresolved_order_id="ENT1",
        unresolved_order_side="ENTRY",
    )
    ok_e, err_e = ex_entry.reconcile_unresolved_order(st_entry)
    assert ok_e is True
    assert err_e == ""
    assert st_entry.status == "OPEN"
    assert st_entry.filled_qty == 2
    assert st_entry.entry_price == 2010.0
    assert st_entry.entry_charges > 0.0
    assert st_entry.unresolved_order_id == ""
    assert st_entry.unresolved_order_side == ""

    # 2. EXIT unresolved -> partial CANCELLED (1/2 filled) stays OPEN for remaining 1 lot
    om_exit_partial = UnresolvedOM(
        {"EXT1": {"order_id": "EXT1", "status": "CANCELLED", "filled_quantity": 1, "average_price": 2100.0}}
    )
    ex_exit_partial = Mcx5pmExecutor(om_exit_partial, spec, store)
    st_exit_partial = Mcx5pmPositionState(
        mode="LIVE",
        status="EXITING",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        filled_qty=2,
        entry_price=2000.0,
        unresolved_order_id="EXT1",
        unresolved_order_side="EXIT",
    )
    ok_xp, err_xp = ex_exit_partial.reconcile_unresolved_order(st_exit_partial)
    assert ok_xp is True
    assert err_xp == ""
    assert st_exit_partial.status == "OPEN"
    assert st_exit_partial.filled_qty == 1
    assert st_exit_partial.exit_filled_qty == 1
    assert st_exit_partial.exit_price == 2100.0
    assert st_exit_partial.unresolved_order_id == ""
    assert om_exit_partial.cleared == []

    # 3. EXIT unresolved -> remaining 1 lot COMPLETE clears slices and hits 0 remaining
    om_exit_full = UnresolvedOM(
        {"EXT2": {"order_id": "EXT2", "status": "COMPLETE", "filled_quantity": 1, "average_price": 2120.0}}
    )
    ex_exit_full = Mcx5pmExecutor(om_exit_full, spec, store)
    st_exit_partial.status = "EXITING"
    st_exit_partial.unresolved_order_id = "EXT2"
    st_exit_partial.unresolved_order_side = "EXIT"
    ok_xf, err_xf = ex_exit_full.reconcile_unresolved_order(st_exit_partial)
    assert ok_xf is True
    assert err_xf == ""
    assert st_exit_partial.filled_qty == 0
    assert st_exit_partial.exit_filled_qty == 2
    assert st_exit_partial.exit_price == 2110.0
    assert st_exit_partial.unresolved_order_id == ""
    assert om_exit_full.cleared == ["MCX:GOLDM27JAN130000CE"]


def test_pre_exit_reconciliation_open_vs_already_flat_externally(tmp_path: Path) -> None:
    class FakeKite:
        def __init__(self, broker_qty: int) -> None:
            self.broker_qty = broker_qty

        def positions(self) -> Dict[str, Any]:
            return {"net": [{"tradingsymbol": "GOLDM27JAN130000CE", "quantity": self.broker_qty}]}

    class LiveBookOM:
        mode = "LIVE"
        lot_size = 1

        def __init__(self, broker_qty: int) -> None:
            self.kite = FakeKite(broker_qty)
            self.sell_calls: List[Dict[str, Any]] = []
            self.cleared: List[str] = []

        def set_lot_size(self, n: int) -> None:
            self.lot_size = n

        def clear_sliced_order(self, sym: str) -> None:
            self.cleared.append(sym)

        def buy(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return {}

        def sell(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            self.sell_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
            return {"order_id": "EX_OK", "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, **kwargs: Any) -> Dict[str, Any]:
            return {}

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": order_id, "status": "COMPLETE", "filled_quantity": 2, "average_price": 2050.0}

        def cancel_order(self, order_id: str) -> bool:
            return True

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    spec = get_mcx_spread_spec("GOLDM")

    # Case A: Broker still holds 2 lots -> must NOT treat as flat; must submit SELL(quantity=2)
    om_open = LiveBookOM(broker_qty=2)
    ex_open = Mcx5pmExecutor(om_open, spec, store)
    st_open = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        filled_qty=2,
        entry_price=2000.0,
    )
    res_open = ex_open.exit_long(st_open, bid_price=2050.0, reason="EMA_EXIT")
    assert res_open.ok is True
    assert res_open.already_flat_externally is False
    assert len(om_open.sell_calls) == 1
    assert om_open.sell_calls[0]["quantity"] == 2
    assert st_open.filled_qty == 0
    assert st_open.exit_filled_qty == 2
    assert st_open.exit_price == 2050.0

    # Case B: Broker already flat (0 qty) -> skips SELL and sets already_flat_externally=True
    om_flat = LiveBookOM(broker_qty=0)
    ex_flat = Mcx5pmExecutor(om_flat, spec, store)
    st_flat = Mcx5pmPositionState(
        mode="LIVE",
        status="OPEN",
        opt_tsym="MCX:GOLDM27JAN130000CE",
        filled_qty=2,
        entry_price=2000.0,
    )
    res_flat = ex_flat.exit_long(st_flat, bid_price=2050.0, reason="EMA_EXIT")
    assert res_flat.ok is True
    assert res_flat.already_flat_externally is True
    assert om_flat.sell_calls == []
    assert st_flat.filled_qty == 0
    assert om_flat.cleared == ["MCX:GOLDM27JAN130000CE"]
