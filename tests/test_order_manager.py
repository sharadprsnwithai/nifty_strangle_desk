from unittest.mock import MagicMock, patch
import pytest
from strategy.order_manager import OrderManager
from strategy.strangle_desk import StrangleDesk

def test_paper_order_execution():
    om = OrderManager(mode="PAPER", kite=None)
    order = om.sell(symbol="NIFTY26NOV24200CE", quantity=750, price=32.0)
    assert order["status"] == "COMPLETE"
    assert order["mode"] == "PAPER"
    assert order["symbol"] == "NIFTY26NOV24200CE"
    assert order["fill_price"] == 32.0
    assert order["transaction_type"] == "SELL"
    assert order["quantity"] == 750

def test_live_order_execution():
    mock_kite = MagicMock()
    mock_kite.place_order.return_value = "ORDER_12345"

    om = OrderManager(mode="LIVE", kite=mock_kite)
    # Default is LIMIT with 5% buffer: 32.0 * 0.95 = 30.40
    order = om.sell(symbol="NIFTY26NOV24200CE", quantity=650, price=32.0, order_type="LIMIT", buffer_pct=0.05)

    assert order["order_id"] == "ORDER_12345"
    assert order["mode"] == "LIVE"
    assert order["status"] == "SUBMITTED"
    assert order["order_type"] == "LIMIT"
    assert order["limit_price"] == 30.40
    mock_kite.place_order.assert_called_once_with(
        variety=mock_kite.VARIETY_REGULAR,
        exchange=mock_kite.EXCHANGE_NFO,
        tradingsymbol="NIFTY26NOV24200CE",
        transaction_type=mock_kite.TRANSACTION_TYPE_SELL,
        quantity=650,
        product=mock_kite.PRODUCT_MIS,
        validity=mock_kite.VALIDITY_DAY,
        order_type=mock_kite.ORDER_TYPE_LIMIT,
        price=30.40
    )


def test_live_order_execution_market_mode():
    mock_kite = MagicMock()
    mock_kite.place_order.return_value = "ORDER_MKT"

    om = OrderManager(mode="LIVE", kite=mock_kite)
    order = om.sell(symbol="NIFTY26NOV24200CE", quantity=650, price=32.0, order_type="MARKET")

    assert order["order_type"] == "MARKET"
    assert order["limit_price"] is None
    mock_kite.place_order.assert_called_once_with(
        variety=mock_kite.VARIETY_REGULAR,
        exchange=mock_kite.EXCHANGE_NFO,
        tradingsymbol="NIFTY26NOV24200CE",
        transaction_type=mock_kite.TRANSACTION_TYPE_SELL,
        quantity=650,
        product=mock_kite.PRODUCT_MIS,
        validity=mock_kite.VALIDITY_DAY,
        order_type=mock_kite.ORDER_TYPE_MARKET,
        market_protection=-1,
    )

def test_order_manager_live_without_kite_raises():
    with pytest.raises(ValueError, match="KiteConnect instance required for LIVE mode"):
        OrderManager(mode="LIVE", kite=None)

def test_paper_buy_to_cover():
    om = OrderManager(mode="PAPER", kite=None)
    order = om.buy_to_cover(symbol="NIFTY26NOV24200CE", quantity=750, price=48.0, reason="STOP_LOSS")
    assert order["status"] == "COMPLETE"
    assert order["mode"] == "PAPER"
    assert order["symbol"] == "NIFTY26NOV24200CE"
    assert order["fill_price"] == 48.0
    assert order["reason"] == "STOP_LOSS"
    assert order["transaction_type"] == "BUY"

def test_live_buy_to_cover():
    mock_kite = MagicMock()
    mock_kite.place_order.return_value = "ORDER_67890"

    om = OrderManager(mode="LIVE", kite=mock_kite)
    # Default is LIMIT with 5% buffer: 6.20 * 1.05 = 6.51 -> rounded to tick 6.50
    order = om.buy_to_cover(symbol="NIFTY26NOV23700PE", quantity=650, price=6.2, reason="TARGET", order_type="LIMIT", buffer_pct=0.05)
    assert order["order_id"] == "ORDER_67890"
    assert order["mode"] == "LIVE"
    assert order["status"] == "SUBMITTED"
    assert order["reason"] == "TARGET"
    assert order["order_type"] == "LIMIT"
    assert order["limit_price"] == 6.50
    mock_kite.place_order.assert_called_once_with(
        variety=mock_kite.VARIETY_REGULAR,
        exchange=mock_kite.EXCHANGE_NFO,
        tradingsymbol="NIFTY26NOV23700PE",
        transaction_type=mock_kite.TRANSACTION_TYPE_BUY,
        quantity=650,
        product=mock_kite.PRODUCT_MIS,
        validity=mock_kite.VALIDITY_DAY,
        order_type=mock_kite.ORDER_TYPE_LIMIT,
        price=6.50
    )

def test_desk_state_persistence_and_recovery(tmp_path):
    state_file = tmp_path / "trades_today.json"
    om = OrderManager(mode="PAPER", kite=None)
    desk = StrangleDesk(order_manager=om, state_file=state_file)

    trade_setup = {
        "date": "2026-11-03",
        "status": "OPEN",
        "ce": {"symbol": "NIFTY26NOV24200CE", "entry": 32.0, "sl": 48.0, "target": 6.4, "status": "OPEN", "qty": 750},
        "pe": {"symbol": "NIFTY26NOV23700PE", "entry": 31.0, "sl": 46.5, "target": 6.2, "status": "OPEN", "qty": 750}
    }
    desk.save_state(trade_setup)
    assert state_file.exists()

    # Load recovered state in a fresh instance
    desk2 = StrangleDesk(order_manager=om, state_file=state_file)
    recovered = desk2.load_state()
    assert recovered["ce"]["entry"] == 32.0
    assert recovered["status"] == "OPEN"

def test_desk_load_state_nonexistent(tmp_path):
    state_file = tmp_path / "nonexistent.json"
    om = OrderManager(mode="PAPER", kite=None)
    desk = StrangleDesk(order_manager=om, state_file=state_file)
    assert desk.load_state() is None

def test_desk_load_state_corrupt(tmp_path):
    state_file = tmp_path / "corrupt.json"
    state_file.write_text("{invalid json", encoding="utf-8")
    om = OrderManager(mode="PAPER", kite=None)
    desk = StrangleDesk(order_manager=om, state_file=state_file)
    assert desk.load_state() is None

def test_desk_clear_state(tmp_path):
    state_file = tmp_path / "trades_today.json"
    om = OrderManager(mode="PAPER", kite=None)
    desk = StrangleDesk(order_manager=om, state_file=state_file)
    desk.save_state({"test": 123})
    assert state_file.exists()
    assert desk.state == {"test": 123}

    desk.clear_state()
    assert not state_file.exists()
    assert desk.state is None

    # Clearing again when file does not exist should not raise
    desk.clear_state()


def test_order_manager_paper_get_order_status_and_cancel():
    om = OrderManager(mode="PAPER", kite=None)
    order = om.sell(symbol="NIFTY26NOV24200CE", quantity=650, price=32.0)
    oid = order["order_id"]

    status = om.get_order_status(oid)
    assert status["order_id"] == oid
    assert status["status"] == "COMPLETE"
    assert status["filled_quantity"] == 650
    assert status["pending_quantity"] == 0
    assert status["average_price"] == 32.0

    # Cancel paper order
    res = om.cancel_order(oid)
    assert res is True
    cancelled_status = om.get_order_status(oid)
    assert cancelled_status["status"] == "CANCELLED"
    assert cancelled_status["pending_quantity"] == 0


def test_order_manager_live_get_order_status_and_cancel():
    mock_kite = MagicMock()
    mock_kite.order_history.return_value = [
        {"order_id": "ORD_LIVE_1", "status": "OPEN", "filled_quantity": 0, "pending_quantity": 650, "average_price": 0.0},
        {"order_id": "ORD_LIVE_1", "status": "COMPLETE", "filled_quantity": 650, "pending_quantity": 0, "average_price": 31.85, "status_message": None}
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    status = om.get_order_status("ORD_LIVE_1")

    assert status["order_id"] == "ORD_LIVE_1"
    assert status["status"] == "COMPLETE"
    assert status["filled_quantity"] == 650
    assert status["pending_quantity"] == 0
    assert status["average_price"] == 31.85
    mock_kite.order_history.assert_called_once_with("ORD_LIVE_1")

    # Test cancel
    mock_kite.cancel_order.return_value = {"order_id": "ORD_LIVE_1"}
    cancelled = om.cancel_order("ORD_LIVE_1")
    assert cancelled is True
    mock_kite.cancel_order.assert_called_once_with(variety="regular", order_id="ORD_LIVE_1")

    # Test error handling when Kite API raises
    mock_kite.order_history.side_effect = Exception("Network timeout")
    err_status = om.get_order_status("ORD_LIVE_1")
    assert err_status["status"] == "ERROR"
    assert "Network timeout" in err_status["status_message"]

    mock_kite.cancel_order.side_effect = Exception("Order already executed")
    err_cancel = om.cancel_order("ORD_LIVE_1")
    assert err_cancel is False


def test_order_manager_product_parameter():
    mock_kite = MagicMock()
    mock_kite.place_order.return_value = "ORDER_NRML_1"
    mock_kite.PRODUCT_NRML = "NRML"
    mock_kite.PRODUCT_MIS = "MIS"

    om = OrderManager(mode="LIVE", kite=mock_kite, product="NRML")
    assert om.product == "NRML"

    om.sell("NIFTY26NOV24000CE", 65, 50.0)
    assert mock_kite.place_order.call_args[1]["product"] == "NRML"

    om.buy_to_cover("NIFTY26NOV24000CE", 65, 50.0)
    assert mock_kite.place_order.call_args[1]["product"] == "NRML"

    # Dynamic product override
    om.sell("NIFTY26NOV24000CE", 65, 50.0, product="MIS")
    assert mock_kite.place_order.call_args[1]["product"] == "MIS"

    om.buy_to_cover("NIFTY26NOV24000CE", 65, 50.0, product="MIS")
    assert mock_kite.place_order.call_args[1]["product"] == "MIS"


def test_order_manager_invalid_product():
    with pytest.raises(ValueError, match="Invalid product type"):
        OrderManager(mode="PAPER", product="INVALID")


def test_order_manager_splits_nifty_freeze_limit_orders():
    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_SLICE_1", "ORD_SLICE_2"]
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_SLICE_1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 30.0}],
        [{"order_id": "ORD_SLICE_2", "status": "COMPLETE", "filled_quantity": 195, "pending_quantity": 0, "average_price": 32.0}],
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    res = om.sell("NIFTY26NOV24200CE", 1950, 30.5, order_type="MARKET")
    assert mock_kite.place_order.call_count == 2
    assert mock_kite.place_order.call_args_list[0].kwargs["quantity"] == 1755
    assert mock_kite.place_order.call_args_list[1].kwargs["quantity"] == 195
    assert res["order_id"] == "ORD_SLICE_1"
    assert res["order_ids"] == ["ORD_SLICE_1", "ORD_SLICE_2"]

    agg = om.get_order_status("ORD_SLICE_1")
    assert agg["status"] == "COMPLETE"
    assert agg["filled_quantity"] == 1950
    assert agg["pending_quantity"] == 0
    assert agg["average_price"] == 30.2

    assert om.cancel_order("ORD_SLICE_1") is True
    assert mock_kite.cancel_order.call_count == 2


def test_order_manager_freeze_slice_failure_rolls_back_first_slice():
    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_SLICE_1", RuntimeError("RMS margin exceeded"), "ORD_ROLLBACK"]
    mock_kite.order_history.return_value = [
        {"order_id": "ORD_SLICE_1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 30.0}
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    with pytest.raises(RuntimeError, match="RMS margin exceeded"):
        om.sell("NIFTY26NOV24200CE", 1950, 30.5, order_type="MARKET")

    mock_kite.cancel_order.assert_called_once_with(variety="regular", order_id="ORD_SLICE_1")
    # Verify rollback MARKET buy_to_cover executed for the filled 1755 qty
    assert mock_kite.place_order.call_count == 3
    rollback_kwargs = mock_kite.place_order.call_args_list[2].kwargs
    assert rollback_kwargs["transaction_type"] == mock_kite.TRANSACTION_TYPE_BUY
    assert rollback_kwargs["quantity"] == 1755


def test_order_manager_freeze_slice_failure_on_exit_cancels_placed_slice():
    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_EXIT_1", RuntimeError("Network disconnect on slice 2")]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    with pytest.raises(RuntimeError, match="Network disconnect on slice 2"):
        om.buy_to_cover("NIFTY26NOV24200CE", 1950, 30.5, order_type="MARKET")

    mock_kite.cancel_order.assert_called_once_with(variety="regular", order_id="ORD_EXIT_1")


def test_order_manager_strips_exchange_prefix_for_live_place_order_and_freeze_split():
    mock_kite = MagicMock()
    mock_kite.EXCHANGE_NFO = "NFO"
    mock_kite.TRANSACTION_TYPE_SELL = "SELL"
    mock_kite.TRANSACTION_TYPE_BUY = "BUY"
    mock_kite.ORDER_TYPE_LIMIT = "LIMIT"
    mock_kite.place_order.side_effect = ["ORD_SELL_1", "ORD_SELL_2", "ORD_BUY_1"]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    sell_res = om.sell("NFO:NIFTY26D0825750CE", 1950, 167.0, order_type="LIMIT")

    assert sell_res["symbol"] == "NFO:NIFTY26D0825750CE"
    assert mock_kite.place_order.call_count == 2
    assert mock_kite.place_order.call_args_list[0].kwargs["exchange"] == "NFO"
    assert mock_kite.place_order.call_args_list[0].kwargs["tradingsymbol"] == "NIFTY26D0825750CE"
    assert mock_kite.place_order.call_args_list[0].kwargs["quantity"] == 1755
    assert mock_kite.place_order.call_args_list[1].kwargs["tradingsymbol"] == "NIFTY26D0825750CE"
    assert mock_kite.place_order.call_args_list[1].kwargs["quantity"] == 195

    buy_res = om.buy_to_cover("NFO:NIFTY26D0825750CE", 130, 140.0, order_type="LIMIT", reason="SL_HIT")
    assert buy_res["symbol"] == "NFO:NIFTY26D0825750CE"
    assert mock_kite.place_order.call_args_list[2].kwargs["exchange"] == "NFO"
    assert mock_kite.place_order.call_args_list[2].kwargs["tradingsymbol"] == "NIFTY26D0825750CE"

def test_sliced_order_completed_sibling_does_not_hide_unknown_or_pending_slice():
    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_SLICE_1", "ORD_SLICE_2"]
    om = OrderManager(mode="LIVE", kite=mock_kite)
    om.sell("NIFTY26NOV24200CE", 1950, 30.5, order_type="MARKET")

    # Slice 1 COMPLETE, Slice 2 UNKNOWN (empty history right after submit) -> MUST NOT report COMPLETE!
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_SLICE_1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 30.0}],
        [],
    ]
    agg_unknown = om.get_order_status("ORD_SLICE_1")
    assert agg_unknown["status"] == "UNKNOWN"
    assert agg_unknown["filled_quantity"] == 1755

    # Slice 1 CANCELLED, Slice 2 UNKNOWN -> MUST NOT report terminal CANCELLED!
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_SLICE_1", "status": "CANCELLED", "filled_quantity": 0, "pending_quantity": 0, "average_price": 0.0}],
        [],
    ]
    agg_cancel_unknown = om.get_order_status("ORD_SLICE_1")
    assert agg_cancel_unknown["status"] == "UNKNOWN"

    # Slice 1 COMPLETE, Slice 2 CANCEL PENDING -> MUST report non-terminal OPEN!
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_SLICE_1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 30.0}],
        [{"order_id": "ORD_SLICE_2", "status": "CANCEL PENDING", "filled_quantity": 0, "pending_quantity": 195, "average_price": 0.0}],
    ]
    agg_cancel_pending = om.get_order_status("ORD_SLICE_1")
    assert agg_cancel_pending["status"] == "OPEN"


def test_order_manager_sell_slice_failure_without_rollback_cancels_only_and_default_excludes_rolled_back_ids():
    # 1. rollback_on_slice_error=False (long option exit): cancels working slices WITHOUT buy_to_cover rollback
    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_EXIT_SLICE_1", RuntimeError("Network timeout on slice 2")]
    mock_kite.order_history.return_value = [
        {"order_id": "ORD_EXIT_SLICE_1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 30.0}
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    with pytest.raises(RuntimeError, match="Network timeout on slice 2") as exc_info:
        om.sell("NIFTY26NOV24200CE", 1950, 30.5, order_type="MARKET", rollback_on_slice_error=False)

    mock_kite.cancel_order.assert_called_once_with(variety="regular", order_id="ORD_EXIT_SLICE_1")
    assert mock_kite.place_order.call_count == 2  # No 3rd buy_to_cover order!
    assert exc_info.value.placed_order_ids == ["ORD_EXIT_SLICE_1"]

    # 2. rollback_on_slice_error=True (default short entry): excludes rolled-back slice IDs from placed_order_ids
    mock_kite_rb = MagicMock()
    mock_kite_rb.place_order.side_effect = ["ORD_ENT_SLICE_1", RuntimeError("RMS margin exceeded"), "ORD_ROLLBACK"]
    mock_kite_rb.order_history.return_value = [
        {"order_id": "ORD_ENT_SLICE_1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 30.0}
    ]
    om_rb = OrderManager(mode="LIVE", kite=mock_kite_rb)
    with pytest.raises(RuntimeError, match="RMS margin exceeded") as rb_exc_info:
        om_rb.sell("NIFTY26NOV24200CE", 1950, 30.5, order_type="MARKET")

    assert mock_kite_rb.place_order.call_count == 3
    assert rb_exc_info.value.placed_order_ids == []


def test_strangle_desk_accepts_execution_port_and_state_fallback_alert(tmp_path):
    from strategy.protocols import OrderExecutionPort

    class _StubPort:
        mode = "PAPER"
        kite = None
        lot_size = 65

        def set_lot_size(self, lot_size: int) -> None:
            self.lot_size = lot_size

        def sell(self, symbol: str, quantity: int, price: float, *args, **kwargs):
            return {"order_id": "S1", "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

        def buy(self, symbol: str, quantity: int, price: float, *args, **kwargs):
            return {"order_id": "B1", "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args, **kwargs):
            return {"order_id": "C1", "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

        def get_order_status(self, order_id: str):
            return {"order_id": order_id, "status": "COMPLETE", "filled_quantity": 0, "average_price": 0.0}

        def cancel_order(self, order_id: str) -> bool:
            return True

    port = _StubPort()
    assert isinstance(port, OrderExecutionPort)

    sent = []

    class _FlakyNotifier:
        def send_message(self, msg: str) -> None:
            sent.append(msg)
            if len(sent) == 2:
                raise RuntimeError("telegram down")

    state_file = tmp_path / "strangle_state.json"
    desk = StrangleDesk(order_manager=port, state_file=state_file, notifier=_FlakyNotifier())
    assert desk._get_fallback_file() == desk._store.fallback_file

    with patch.object(desk._store, "_atomic_write_json", side_effect=[OSError("mount ro"), None]):
        desk.save_state({"status": "OPEN"})
    assert len(sent) == 1
    assert "State Warning" in sent[0]
    assert "mount ro" in sent[0]

    # Even if notifier raises on fallback, save_state must not propagate it
    with patch.object(desk._store, "_atomic_write_json", side_effect=[OSError("mount ro"), None]):
        desk.save_state({"status": "OPEN"})
    assert len(sent) == 2

    desk.clear_state()


def test_order_manager_recovers_unacked_place_order_from_kite_orders():
    mock_kite = MagicMock()
    mock_kite.EXCHANGE_NFO = "NFO"
    mock_kite.TRANSACTION_TYPE_SELL = "SELL"
    mock_kite.PRODUCT_MIS = "MIS"
    mock_kite.ORDER_TYPE_LIMIT = "LIMIT"
    mock_kite.place_order.side_effect = TimeoutError("ReadTimeout after submit")
    mock_kite.orders.return_value = [
        {
            "order_id": "RECOVERED_OID_1",
            "tradingsymbol": "NIFTY26NOV24200CE",
            "transaction_type": "SELL",
            "quantity": 650,
            "product": "MIS",
            "status": "OPEN",
        }
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    res = om.sell("NFO:NIFTY26NOV24200CE", 650, 32.0, order_type="LIMIT")
    assert res["order_id"] == "RECOVERED_OID_1"


def test_order_manager_propagates_token_error_on_status_and_cancel():
    from kiteconnect.exceptions import TokenException

    mock_kite = MagicMock()
    mock_kite.order_history.side_effect = TokenException("Session expired")
    mock_kite.cancel_order.side_effect = TokenException("Session expired")

    om = OrderManager(mode="LIVE", kite=mock_kite)
    with patch("kite.client.ensure_kite_session", side_effect=TokenException("Still expired")):
        with pytest.raises(TokenException):
            om.get_order_status("ORD_1")
        with pytest.raises(TokenException):
            om.cancel_order("ORD_1")


def test_order_manager_slices_banknifty_and_mcx_freeze_limits():
    assert OrderManager._split_freeze_quantities(1200, "NFO:BANKNIFTY26DEC52000CE", lot_size=30) == [900, 300]
    assert OrderManager._split_freeze_quantities(150, "MCX:GOLDM26DEC80000PE", lot_size=65) == [100, 50]


def test_json_state_store_prefers_newer_fallback_over_stale_primary(tmp_path):
    import os
    from strategy.state_store import JsonStateStore

    primary = tmp_path / "state.json"
    store = JsonStateStore(primary, enable_fallback=True)
    store.clear()
    primary.write_text('{"status": "IDLE", "step": 1}', encoding="utf-8")
    store.fallback_file.parent.mkdir(parents=True, exist_ok=True)
    store.fallback_file.write_text('{"status": "OPEN", "step": 2}', encoding="utf-8")
    os.utime(primary, (1000.0, 1000.0))
    os.utime(store.fallback_file, (2000.0, 2000.0))

    loaded = store.load()
    assert loaded is not None
    assert loaded["status"] == "OPEN"
    assert loaded["step"] == 2
    store.clear()


def test_order_manager_persists_sliced_orders_across_restart(tmp_path):
    slice_file = tmp_path / "sliced_orders.json"
    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_S1", "ORD_S2"]

    om1 = OrderManager(mode="LIVE", kite=mock_kite, slice_state_file=slice_file)
    res = om1.sell("NIFTY26NOV24200CE", 1950, 30.5, order_type="MARKET")
    assert res["order_ids"] == ["ORD_S1", "ORD_S2"]
    assert slice_file.exists()

    # Simulate container restart with a fresh OrderManager instance
    mock_kite_2 = MagicMock()
    mock_kite_2.order_history.side_effect = [
        [{"order_id": "ORD_S1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 30.0}],
        [{"order_id": "ORD_S2", "status": "OPEN", "filled_quantity": 0, "pending_quantity": 195, "average_price": 0.0}],
    ]
    om2 = OrderManager(mode="LIVE", kite=mock_kite_2, slice_state_file=slice_file)

    agg = om2.get_order_status("ORD_S1")
    assert agg["status"] == "OPEN"
    assert agg["filled_quantity"] == 1755
    assert agg["pending_quantity"] == 195

    assert om2.cancel_order("ORD_S1") is True
    assert mock_kite_2.cancel_order.call_count == 2
    assert [c.kwargs["order_id"] for c in mock_kite_2.cancel_order.call_args_list] == ["ORD_S1", "ORD_S2"]


def test_order_manager_buy_to_cover_slice_failure_summarizes_settled_fills():
    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_EXIT_1", RuntimeError("RMS disconnect on slice 2")]
    mock_kite.order_history.return_value = [
        {"order_id": "ORD_EXIT_1", "status": "CANCELLED", "filled_quantity": 1000, "pending_quantity": 0, "average_price": 42.5}
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    with pytest.raises(RuntimeError, match="RMS disconnect on slice 2") as exc_info:
        om.buy_to_cover("NIFTY26NOV24200CE", 1950, 45.0, order_type="LIMIT")

    mock_kite.cancel_order.assert_called_once_with(variety="regular", order_id="ORD_EXIT_1")
    assert exc_info.value.placed_order_ids == ["ORD_EXIT_1"]
    assert exc_info.value.filled_quantity == 1000
    assert exc_info.value.average_price == 42.5


def test_strangle_desk_restores_exit_order_ids_across_restart(tmp_path):
    state_file = tmp_path / "trades_today.json"
    mock_kite = MagicMock()
    mock_kite.positions.return_value = {
        "net": [{"exchange": "NFO", "tradingsymbol": "NIFTY26NOV24200CE", "quantity": -1950}]
    }
    mock_kite.order_history.side_effect = [
        # Prior exit slices: slice 1 filled 1755, slice 2 cancelled 0
        [{"order_id": "EXIT_S1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 10.0}],
        [{"order_id": "EXIT_S2", "status": "CANCELLED", "filled_quantity": 0, "pending_quantity": 0, "average_price": 0.0}],
        # Remainder exit (195 qty) completes
        [{"order_id": "EXIT_REM", "status": "COMPLETE", "filled_quantity": 195, "pending_quantity": 0, "average_price": 12.0}],
    ]
    mock_kite.place_order.return_value = "EXIT_REM"

    # Fresh OrderManager WITHOUT slice_state_file; desk must restore slices from state["ce"]["exit_order_ids"]
    slice_file = tmp_path / "strangle_sliced_orders.json"
    om = OrderManager(mode="LIVE", kite=mock_kite, slice_state_file=slice_file)
    desk = StrangleDesk(order_manager=om, state_file=state_file)
    state = {
        "date": "2026-12-12",
        "status": "OPEN",
        "quantity": 1950,
        "ce": {
            "symbol": "NFO:NIFTY26NOV24200CE",
            "status": "OPEN",
            "entry_price": 50.0,
            "exit_order_id": "EXIT_S1",
            "exit_order_ids": ["EXIT_S1", "EXIT_S2"],
            "exit_order_recorded_qty": 0,
        },
        "pe": {"symbol": "NFO:NIFTY26NOV24000PE", "status": "OPEN", "entry_price": 50.0},
    }

    ok = desk._safe_exit_leg("ce", "NFO:NIFTY26NOV24200CE", 1950, 11.0, "SL_HIT", "MARKET", 0.05, state)
    assert ok is True
    assert state["ce"]["status"] == "CLOSED"
    assert state["ce"]["exit_filled_qty"] == 1950
    assert mock_kite.place_order.call_count == 1
    assert mock_kite.place_order.call_args.kwargs["quantity"] == 195
    assert "exit_order_ids" not in state["ce"]
    assert not slice_file.exists()




def test_order_manager_propagates_token_error_in_recovery_and_slice_rollback():
    from kiteconnect.exceptions import TokenException

    # 1. _recover_unacked_order_id must propagate TokenException when kite.orders() fails on expired token
    mock_kite_rec = MagicMock()
    mock_kite_rec.place_order.side_effect = TimeoutError("read timed out")
    mock_kite_rec.orders.side_effect = TokenException("Session expired on orders()")
    om_rec = OrderManager(mode="LIVE", kite=mock_kite_rec)
    with pytest.raises(TokenException):
        om_rec.sell("NFO:NIFTY26NOV24200CE", 650, 32.0, order_type="LIMIT")

    # 2. _handle_slice_error must propagate TokenException on SELL rollback failure with placed_order_ids preserved
    mock_kite_sell = MagicMock()
    mock_kite_sell.place_order.side_effect = ["OID_1", RuntimeError("slice 2 transport error")]
    mock_kite_sell.cancel_order.side_effect = TokenException("Expired during SELL rollback")
    om_sell = OrderManager(mode="LIVE", kite=mock_kite_sell)
    with patch("kite.client.ensure_kite_session", side_effect=TokenException("Still expired")), pytest.raises(TokenException) as sell_exc_info:
        om_sell.sell("NFO:NIFTY26DEC24000CE", 1950, 32.0, order_type="LIMIT")
    assert getattr(sell_exc_info.value, "placed_order_ids", None) == ["OID_1"]

    # 3. _handle_slice_error must propagate TokenException on BUY rollback failure with placed_order_ids preserved
    mock_kite_buy = MagicMock()
    mock_kite_buy.place_order.side_effect = ["BUY_1", RuntimeError("slice 2 transport error")]
    mock_kite_buy.cancel_order.side_effect = TokenException("Expired during BUY rollback")
    om_buy = OrderManager(mode="LIVE", kite=mock_kite_buy)
    with patch("kite.client.ensure_kite_session", side_effect=TokenException("Still expired")), pytest.raises(TokenException) as buy_exc_info:
        om_buy.buy_to_cover("NFO:NIFTY26DEC24000CE", 1950, 32.0, order_type="LIMIT")
    assert getattr(buy_exc_info.value, "placed_order_ids", None) == ["BUY_1"]


def test_order_manager_buy_slice_token_error_preserves_all_ids_and_partial_fills():
    from kiteconnect.exceptions import TokenException

    mock_kite = MagicMock()
    # 3900 qty -> 3 slices [1755, 1755, 390]; slice 1 & 2 succeed, slice 3 errors
    mock_kite.place_order.side_effect = ["BUY_1", "BUY_2", RuntimeError("slice 3 timeout")]
    # Rollback cancels BUY_1 cleanly with 1755 @ 180.0 filled, then cancel BUY_2 hits TokenException
    mock_kite.cancel_order.side_effect = [True, TokenException("Expired on slice 2 cancel")]
    mock_kite.order_history.return_value = [
        {"order_id": "BUY_1", "status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 180.0}
    ]
    om = OrderManager(mode="LIVE", kite=mock_kite)
    with patch("kite.client.ensure_kite_session", side_effect=TokenException("Still expired")), pytest.raises(TokenException) as exc_info:
        om.buy_to_cover("NFO:NIFTY26DEC24000CE", 3900, 180.0, order_type="LIMIT")

    assert getattr(exc_info.value, "placed_order_ids", None) == ["BUY_1", "BUY_2"]
    assert getattr(exc_info.value, "filled_quantity", None) == 1755
    assert getattr(exc_info.value, "average_price", None) == pytest.approx(180.0)
