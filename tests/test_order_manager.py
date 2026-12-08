from pathlib import Path
from unittest.mock import MagicMock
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
        order_type=mock_kite.ORDER_TYPE_MARKET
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


def test_directional_orb_live_entry_and_exit_strip_nfo_prefix(tmp_path):
    from datetime import date, datetime
    from strategy.directional_orb_desk import DirectionalOrbDesk

    mock_kite = MagicMock()
    mock_kite.EXCHANGE_NFO = "NFO"
    mock_kite.TRANSACTION_TYPE_SELL = "SELL"
    mock_kite.TRANSACTION_TYPE_BUY = "BUY"
    mock_kite.ORDER_TYPE_LIMIT = "LIMIT"
    mock_kite.PRODUCT_MIS = "MIS"
    mock_kite.VARIETY_REGULAR = "regular"
    mock_kite.VALIDITY_DAY = "DAY"
    mock_kite.ltp.return_value = {"NFO:NIFTY26D0825750CE": {"last_price": 167.0}}
    mock_kite.place_order.side_effect = ["ORD_ORB_SELL", "ORD_ORB_BUY"]
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_ORB_SELL", "status": "COMPLETE", "filled_quantity": 130, "pending_quantity": 0, "average_price": 166.5}],
        [{"order_id": "ORD_ORB_BUY", "status": "COMPLETE", "filled_quantity": 130, "pending_quantity": 0, "average_price": 140.0}],
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "orb_live.json")
    instruments = [
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "strike": 25750.0,
            "expiry": date(2099, 12, 8),
            "tradingsymbol": "NIFTY26D0825750CE",
            "lot_size": 65,
        }
    ]
    signal = {
        "direction": "BEAR",
        "opt_type": "CE",
        "spot": 25650.0,
        "orb_low": 25660.0,
        "orb_high": 25810.0,
        "twap": 25700.0,
        "reason": "ORB_BEAR",
    }

    entered = desk.enter_position(kite=mock_kite, instruments=instruments, signal=signal, lots=2, otm_offset=100)
    assert entered is True
    assert desk.state["status"] == "OPEN"
    assert desk.state["symbol"] == "NFO:NIFTY26D0825750CE"
    assert mock_kite.place_order.call_args_list[0].kwargs["tradingsymbol"] == "NIFTY26D0825750CE"
    assert mock_kite.place_order.call_args_list[0].kwargs["exchange"] == "NFO"

    pnl = desk.exit_position(kite=mock_kite, reason="TARGET_HIT", order_type="LIMIT")
    assert pnl > 0
    assert desk.state["status"] == "CLOSED"
    assert mock_kite.place_order.call_args_list[1].kwargs["tradingsymbol"] == "NIFTY26D0825750CE"
    assert mock_kite.place_order.call_args_list[1].kwargs["exchange"] == "NFO"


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




