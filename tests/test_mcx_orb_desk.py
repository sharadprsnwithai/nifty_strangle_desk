"""Unit and broker-simulation tests for MCX 5m US-Open ORB Futures Desk (GOLDM & SILVERM)."""
from datetime import date, datetime, time
from unittest.mock import MagicMock

import pandas as pd

from scripts.run_mcx_orb_desk import main as cli_main
from strategy.mcx_orb_desk import MCXOrbDesk, get_us_open_orb_time
from strategy.order_manager import OrderManager


def _make_bars(ohlc_list, start_hour=19, start_min=0):
    rows = []
    base_dt = datetime(2026, 12, 3, start_hour, start_min)
    for i, (o, h, l, c) in enumerate(ohlc_list):
        rows.append({
            "date": base_dt + pd.Timedelta(minutes=5 * i),
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
            "volume": 100,
        })
    return pd.DataFrame(rows)


def _mock_mcx_instruments(gold_lot_size=1):
    return [
        {
            "name": "GOLDM",
            "instrument_type": "FUT",
            "expiry": date(2026, 12, 4),  # <= 3 DTE -> should skip to next contract
            "tradingsymbol": "GOLDM26DECFUT",
            "instrument_token": 111111,
            "tick_size": 1.0,
            "lot_size": gold_lot_size,
        },
        {
            "name": "GOLDM",
            "instrument_type": "FUT",
            "expiry": date(2027, 1, 5),
            "tradingsymbol": "GOLDM27JANFUT",
            "instrument_token": 222222,
            "tick_size": 1.0,
            "lot_size": gold_lot_size,
        },
        {
            "name": "SILVERM",
            "instrument_type": "FUT",
            "expiry": date(2027, 2, 26),
            "tradingsymbol": "SILVERM27FEBFUT",
            "instrument_token": 333333,
            "tick_size": 1.0,
            "lot_size": 1,
        },
    ]


def _make_live_kite(ltp_map=None, net_positions=None):
    kite = MagicMock()
    kite.EXCHANGE_MCX = "MCX"
    kite.PRODUCT_MIS = "MIS"
    kite.VALIDITY_DAY = "DAY"
    kite.VARIETY_REGULAR = "regular"
    kite.ORDER_TYPE_LIMIT = "LIMIT"
    kite.ORDER_TYPE_MARKET = "MARKET"
    kite.TRANSACTION_TYPE_BUY = "BUY"
    kite.TRANSACTION_TYPE_SELL = "SELL"
    kite.ltp.side_effect = lambda syms: {s: {"last_price": (ltp_map or {}).get(s, 75000.0)} for s in syms}
    kite.positions.return_value = {"net": net_positions if net_positions is not None else []}
    return kite


def test_auto_us_open_orb_time_switches_for_dst_and_winter():
    assert get_us_open_orb_time(date(2026, 7, 15)) == time(18, 30)
    assert get_us_open_orb_time(date(2026, 12, 3)) == time(19, 0)


def test_resolve_futures_contract_skips_near_expiry_tender_period():
    insts = _mock_mcx_instruments()
    sym, tok, tick, lot_sz, mult = MCXOrbDesk.resolve_futures_contract(insts, "GOLDM", today_date=date(2026, 12, 3))
    assert sym == "MCX:GOLDM27JANFUT"
    assert tok == 222222
    assert tick == 1.0
    assert lot_sz == 1
    assert mult == 10

    sym_s, tok_s, _, lot_s, mult_s = MCXOrbDesk.resolve_futures_contract(insts, "SILVERM", today_date=date(2026, 12, 3))
    assert sym_s == "MCX:SILVERM27FEBFUT"
    assert tok_s == 333333
    assert lot_s == 1
    assert mult_s == 5


def test_independent_gold_long_and_silver_short_execution(tmp_path):
    kite = _make_live_kite(ltp_map={"MCX:GOLDM27JANFUT": 76100.0, "MCX:SILVERM27FEBFUT": 91800.0})
    kite.place_order.side_effect = ["OID_GOLD_BUY", "OID_SILV_SELL"]
    kite.order_history.side_effect = [
        [{"status": "COMPLETE", "filled_quantity": 2, "pending_quantity": 0, "average_price": 76105.0}],
        [{"status": "COMPLETE", "filled_quantity": 2, "pending_quantity": 0, "average_price": 91795.0}],
    ]

    gold_bars = _make_bars([(76000, 76050, 75950, 76020), (76020, 76120, 76010, 76100)])
    silv_bars = _make_bars([(92000, 92080, 91920, 91960), (91960, 91980, 91780, 91800)])
    kite.historical_data.side_effect = lambda tok, *a, **kw: (
        gold_bars.to_dict("records") if tok == 222222 else silv_bars.to_dict("records")
    )

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["GOLDM", "SILVERM"], state_file=tmp_path / "mcx.json")
    statuses = desk.step(
        kite=kite,
        instruments=_mock_mcx_instruments(),
        lots=2,
        orb_start_time=time(19, 0),
        limit_buffer_pct=0.005,
        now_dt=datetime(2026, 12, 3, 19, 10, 10),
    )
    assert statuses == {"GOLDM": "OPEN", "SILVERM": "OPEN"}
    assert desk.state["commodities"]["GOLDM"]["direction"] == "LONG"
    assert desk.state["commodities"]["GOLDM"]["quantity"] == 2
    assert desk.state["commodities"]["SILVERM"]["direction"] == "SHORT"
    assert desk.state["commodities"]["SILVERM"]["quantity"] == 2
    # Check 0.5% DPR-safe limit prices: 76100 * 1.005 = 76481, 91800 * 0.995 = 91341
    buy_call_px = kite.place_order.call_args_list[0].kwargs["price"]
    sell_call_px = kite.place_order.call_args_list[1].kwargs["price"]
    assert 76100 < buy_call_px <= 76500
    assert 91300 <= sell_call_px < 91800


def test_unconfirmed_cancel_keeps_entry_pending_until_terminal(tmp_path):
    kite = _make_live_kite(ltp_map={"MCX:GOLDM27JANFUT": 76100.0}, net_positions=[])
    kite.place_order.return_value = "OID_BUY_HANG"
    # Order stays OPEN even after cancel attempt (timeout / broker delay)
    kite.order_history.return_value = [{"status": "OPEN", "filled_quantity": 0, "pending_quantity": 2, "average_price": 0.0}]

    gold_bars = _make_bars([(76000, 76050, 75950, 76020), (76020, 76120, 76010, 76100)])
    kite.historical_data.return_value = gold_bars.to_dict("records")

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["GOLDM"], state_file=tmp_path / "mcx.json")
    desk._verify_order_fill = lambda oid, fb, eq, timeout_sec=15: (False, 0, fb, "TIMEOUT_NONTERMINAL_OPEN")

    # First step places order and keeps ENTRY_PENDING (must NOT revert to IDLE!)
    statuses = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=2,
        now_dt=datetime(2026, 12, 3, 19, 10, 10),
    )
    assert statuses["GOLDM"] == "ENTRY_PENDING"
    assert kite.place_order.call_count == 1

    # Second step while order still OPEN calls cancel_order and stays ENTRY_PENDING (no duplicate buy!)
    statuses2 = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=2,
        now_dt=datetime(2026, 12, 3, 19, 10, 20),
    )
    assert statuses2["GOLDM"] == "ENTRY_PENDING"
    assert kite.place_order.call_count == 1
    assert kite.cancel_order.call_count >= 1


def test_one_commodity_error_does_not_starve_sibling_sl_exit(tmp_path):
    kite = _make_live_kite(
        ltp_map={"MCX:SILVERM27FEBFUT": 92100.0},
        net_positions=[{"tradingsymbol": "SILVERM27FEBFUT", "quantity": -2, "average_price": 91800.0}],
    )
    kite.place_order.return_value = "OID_SILV_EXIT"
    kite.order_history.return_value = [{"status": "COMPLETE", "filled_quantity": 2, "pending_quantity": 0, "average_price": 92105.0}]

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["GOLDM", "SILVERM"], state_file=tmp_path / "mcx.json")
    desk.state["commodities"]["SILVERM"].update({
        "status": "OPEN",
        "symbol": "MCX:SILVERM27FEBFUT",
        "token": 333333,
        "direction": "SHORT",
        "quantity": 2,
        "multiplier": 5,
        "entry_price": 91800.0,
        "sl_price": 92050.0,  # Breached by 92100 LTP
        "trades_today": 1,
    })
    desk._last_reconcile_ts["SILVERM"] = 1e12

    # Inject a GOLDM-only failure (no GOLDM instrument in list)
    insts_missing_gold = [i for i in _mock_mcx_instruments() if i["name"] != "GOLDM"]
    statuses = desk.step(
        kite=kite, instruments=insts_missing_gold, lots=2,
        now_dt=datetime(2026, 12, 3, 20, 0, 10),
    )
    # SILVERM STILL exits cleanly despite GOLDM failing!
    assert statuses["SILVERM"] == "IDLE"
    assert desk.state["commodities"]["SILVERM"]["exit_reason"] == "TRAILING_SL_LTP"
    assert kite.place_order.call_count == 1


def test_lot_size_gt_one_scales_order_qty_and_pnl_multiplier(tmp_path):
    kite = _make_live_kite(ltp_map={"MCX:GOLDM27JANFUT": 76100.0})
    kite.place_order.return_value = "OID_GOLD_LOT2"
    kite.order_history.return_value = [{"status": "COMPLETE", "filled_quantity": 4, "pending_quantity": 0, "average_price": 76100.0}]
    gold_bars = _make_bars([(76000, 76050, 75950, 76020), (76020, 76120, 76010, 76100)])
    kite.historical_data.return_value = gold_bars.to_dict("records")

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["GOLDM"], state_file=tmp_path / "mcx.json")
    statuses = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(gold_lot_size=2), lots=2,
        now_dt=datetime(2026, 12, 3, 19, 10, 10),
    )
    assert statuses["GOLDM"] == "OPEN"
    assert kite.place_order.call_args.kwargs["quantity"] == 4
    assert desk.state["commodities"]["GOLDM"]["quantity"] == 4
    assert desk.state["commodities"]["GOLDM"]["multiplier"] == 5


def test_entry_pending_short_adopts_broker_position_and_avoids_double_sell(tmp_path):
    kite = _make_live_kite(
        ltp_map={"MCX:SILVERM27FEBFUT": 91800.0},
        net_positions=[{"tradingsymbol": "SILVERM27FEBFUT", "quantity": -2, "average_price": 91790.0}],
    )
    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["SILVERM"], state_file=tmp_path / "mcx.json")
    desk.state["commodities"]["SILVERM"].update({
        "status": "ENTRY_PENDING",
        "symbol": "MCX:SILVERM27FEBFUT",
        "token": 333333,
        "direction": "SHORT",
        "quantity": 2,
        "trades_today": 0,
        "entry_counted": False,
    })
    desk.save_state()

    statuses = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=2,
        now_dt=datetime(2026, 12, 3, 19, 15, 10),
    )
    assert statuses["SILVERM"] == "OPEN"
    assert desk.state["commodities"]["SILVERM"]["trades_today"] == 1
    assert desk.state["commodities"]["SILVERM"]["entry_price"] == 91790.0
    assert kite.place_order.call_count == 0


def test_pre_exit_reconciliation_and_cli_live_once_guard(tmp_path):
    assert cli_main(["--live", "--once"]) == 2

    kite = _make_live_kite(ltp_map={"MCX:GOLDM27JANFUT": 75900.0}, net_positions=[])
    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["GOLDM"], state_file=tmp_path / "mcx.json")
    desk.state["commodities"]["GOLDM"].update({
        "status": "OPEN",
        "symbol": "MCX:GOLDM27JANFUT",
        "token": 222222,
        "direction": "LONG",
        "quantity": 2,
        "multiplier": 10,
        "entry_price": 76100.0,
        "sl_price": 75950.0,
        "trades_today": 1,
    })
    desk._last_reconcile_ts["GOLDM"] = 1e12

    statuses = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=2,
        now_dt=datetime(2026, 12, 3, 20, 0, 10),
    )
    assert statuses["GOLDM"] == "IDLE"
    assert desk.state["commodities"]["GOLDM"]["exit_reason"] == "BROKER_RECONCILED"
    assert kite.place_order.call_count == 0


def test_nonterminal_exit_withholds_escalation_and_logs_partial_ledger(tmp_path):
    kite = _make_live_kite(
        ltp_map={"MCX:GOLDM27JANFUT": 75900.0},
        net_positions=[{"tradingsymbol": "GOLDM27JANFUT", "quantity": 2, "average_price": 76100.0}],
    )
    kite.place_order.return_value = "OID_EXIT_1"
    kite.order_history.return_value = [{"status": "OPEN", "filled_quantity": 1, "pending_quantity": 1, "average_price": 75900.0}]

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["GOLDM"], state_file=tmp_path / "mcx.json")
    desk.state["commodities"]["GOLDM"].update({
        "status": "OPEN",
        "symbol": "MCX:GOLDM27JANFUT",
        "token": 222222,
        "direction": "LONG",
        "lots": 2,
        "quantity": 2,
        "multiplier": 10,
        "entry_price": 76100.0,
        "sl_price": 75950.0,
        "trades_today": 1,
    })
    desk._last_reconcile_ts["GOLDM"] = 1e12
    desk._verify_order_fill = lambda oid, fb, eq, timeout_sec=15: (True, 1, 75900.0, "TIMEOUT_PARTIAL_NONTERMINAL_OPEN")

    # First exit fills 1 lot and stays non-terminal -> MUST NOT escalate with a 2nd SELL order!
    statuses = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=2,
        now_dt=datetime(2026, 12, 3, 20, 0, 10),
    )
    assert statuses["GOLDM"] == "OPEN"
    assert desk.state["commodities"]["GOLDM"]["quantity"] == 1
    assert desk.state["commodities"]["GOLDM"]["exit_order_id"] == "OID_EXIT_1"
    assert desk.state["commodities"]["GOLDM"]["realized_pnl"] == -2000.0
    assert kite.place_order.call_count == 1  # No duplicate sell!

    # Next poll: prior exit_order_id still OPEN -> cancels & does NOT place another order
    statuses2 = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=2,
        now_dt=datetime(2026, 12, 3, 20, 0, 15),
    )
    assert statuses2["GOLDM"] == "OPEN"
    assert kite.place_order.call_count == 1
    assert kite.cancel_order.call_count >= 1

    # Once OID_EXIT_1 becomes CANCELLED and remaining 1 lot is sold via MARKET, full 2 lots are in ledger
    kite.order_history.side_effect = [
        [{"status": "CANCELLED", "filled_quantity": 1, "pending_quantity": 0, "average_price": 75900.0}],
        [{"status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 75890.0}],
    ]
    kite.positions.return_value = {"net": [{"tradingsymbol": "GOLDM27JANFUT", "quantity": 1}]}
    kite.place_order.side_effect = ["OID_EXIT_2"]
    desk._verify_order_fill = lambda oid, fb, eq, timeout_sec=15: (True, 1, 75890.0, "COMPLETE")

    statuses3 = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=2,
        now_dt=datetime(2026, 12, 3, 20, 0, 20),
    )
    assert statuses3["GOLDM"] == "IDLE"
    assert desk.state["commodities"]["GOLDM"]["realized_pnl"] == -4100.0
    ledger_df = pd.read_csv(tmp_path / "trade_ledger.csv")
    assert ledger_df["quantity"].sum() == 2
    assert ledger_df["realized_pnl"].sum() == -4100.0


def test_prev_exit_order_fills_during_cancel_prevents_double_exit(tmp_path):
    kite = _make_live_kite(ltp_map={"MCX:GOLDM27JANFUT": 75900.0})
    # Initial status is OPEN before cancel, then COMPLETE right after cancel (late fill race!)
    kite.order_history.side_effect = [
        [{"status": "OPEN", "filled_quantity": 0, "pending_quantity": 1, "average_price": 0.0}],
        [{"status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 75910.0}],
    ]
    # Because _read_broker_net_qty runs AFTER prev_exit_oid becomes terminal, broker reports 0 open qty
    kite.positions.return_value = {"net": []}

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = MCXOrbDesk(order_manager=om, commodities=["GOLDM"], state_file=tmp_path / "mcx.json")
    desk.state["commodities"]["GOLDM"].update({
        "status": "OPEN",
        "symbol": "MCX:GOLDM27JANFUT",
        "token": 222222,
        "direction": "LONG",
        "lots": 1,
        "quantity": 1,
        "multiplier": 10,
        "entry_price": 76100.0,
        "sl_price": 75950.0,
        "exit_order_id": "OID_PREV_EXIT",
        "exiting_reason": "TRAILING_SL_LTP",
        "trades_today": 1,
    })
    desk._last_reconcile_ts["GOLDM"] = 1e12

    statuses = desk.step(
        kite=kite, instruments=_mock_mcx_instruments(), lots=1,
        now_dt=datetime(2026, 12, 3, 20, 0, 25),
    )
    assert statuses["GOLDM"] == "IDLE"
    assert desk.state["commodities"]["GOLDM"]["exit_price"] == 75910.0
    assert desk.state["commodities"]["GOLDM"]["exit_reason"] == "TRAILING_SL_LTP"
    assert kite.place_order.call_count == 0  # MUST NOT double-exit after late fill!
