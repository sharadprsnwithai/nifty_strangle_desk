"""Unit and broker-simulation tests for NIFTY 5m Deep-ITM Option-Buying Desk."""
from datetime import date, datetime, time
from unittest.mock import MagicMock

import pandas as pd

from scripts.run_itm_option_buying_desk import main as cli_main
from strategy.itm_option_buying_desk import ITMOptionBuyingDesk, select_itm_strike
from strategy.order_manager import OrderManager


def _make_bars(ohlc_list, start_hour=9, start_min=15):
    rows = []
    base_dt = datetime(2026, 11, 27, start_hour, start_min)
    for i, (o, h, l, c) in enumerate(ohlc_list):
        rows.append({
            "date": base_dt + pd.Timedelta(minutes=5 * i),
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
            "volume": 0,
        })
    return pd.DataFrame(rows)


def _mock_instruments():
    return [
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "strike": 25550.0,
            "expiry": date(2099, 12, 1),
            "tradingsymbol": "NIFTY26DEC0125550CE",
            "lot_size": 65,
        },
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "strike": 25600.0,
            "expiry": date(2099, 12, 1),
            "tradingsymbol": "NIFTY26DEC0125600CE",
            "lot_size": 65,
        },
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "strike": 25650.0,
            "expiry": date(2099, 12, 1),
            "tradingsymbol": "NIFTY26DEC0125650CE",
            "lot_size": 65,
        },
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "strike": 26000.0,
            "expiry": date(2099, 12, 1),
            "tradingsymbol": "NIFTY26DEC0126000PE",
            "lot_size": 65,
        },
    ]


def _make_live_kite(ltp_map=None, net_positions=None):
    kite = MagicMock()
    kite.EXCHANGE_NFO = "NFO"
    kite.PRODUCT_MIS = "MIS"
    kite.VALIDITY_DAY = "DAY"
    kite.VARIETY_REGULAR = "regular"
    kite.ORDER_TYPE_LIMIT = "LIMIT"
    kite.ORDER_TYPE_MARKET = "MARKET"
    kite.TRANSACTION_TYPE_BUY = "BUY"
    kite.TRANSACTION_TYPE_SELL = "SELL"
    kite.ltp.side_effect = lambda syms: {s: {"last_price": (ltp_map or {}).get(s, 300.0)} for s in syms}
    kite.positions.return_value = {"net": net_positions if net_positions is not None else []}
    return kite


def test_select_itm_strike_and_contract_resolution():
    assert select_itm_strike(25800, "LONG", 200) == 25600
    assert select_itm_strike(25800, "SHORT", 200) == 26000

    insts = _mock_instruments()
    sym, strike, _, lot_sz = ITMOptionBuyingDesk.resolve_option_contract(
        insts, spot=25800, side="LONG", itm_offset=200, today_date=date(2026, 11, 27),
        exclude_symbols={"NIFTY26DEC0125600CE"},
    )
    # Shifts deeper ITM (25600 -> 25550), never toward ATM/OTM
    assert sym == "NFO:NIFTY26DEC0125550CE"
    assert strike == 25550.0
    assert lot_sz == 65


def test_evaluate_signal_and_completed_bar_guard():
    bars = _make_bars([
        (25800, 25820, 25790, 25810),  # 09:15 ORB
        (25810, 25840, 25805, 25835),  # 09:20 breakout
    ])
    assert ITMOptionBuyingDesk.evaluate_signal(bars, now_dt=datetime(2026, 11, 27, 9, 22)) is None

    sig = ITMOptionBuyingDesk.evaluate_signal(bars, now_dt=datetime(2026, 11, 27, 9, 25, 5))
    assert sig is not None
    assert sig["side"] == "LONG"
    assert sig["opt_type"] == "CE"
    assert sig["sl_spot"] == 25790.0

    bars_short = _make_bars([
        (25800, 25820, 25790, 25805),
        (25805, 25810, 25775, 25780),
    ])
    sig_s = ITMOptionBuyingDesk.evaluate_signal(bars_short, now_dt=datetime(2026, 11, 27, 9, 25, 5))
    assert sig_s is not None
    assert sig_s["side"] == "SHORT"
    assert sig_s["opt_type"] == "PE"
    assert sig_s["sl_spot"] == 25820.0


def test_entry_pending_recovery_adopts_broker_long_and_avoids_duplicate_buy(tmp_path):
    # Spot=25835 rounds ATM=25850 -> 4 ITM CE = 25650CE
    kite = _make_live_kite(
        ltp_map={"NFO:NIFTY26DEC0125650CE": 310.0, "NSE:NIFTY 50": 25835.0},
        net_positions=[{"tradingsymbol": "NIFTY26DEC0125650CE", "quantity": 650, "average_price": 308.5}],
    )
    kite.place_order.return_value = "OID_BUY_1"
    bars = _make_bars([
        (25800, 25820, 25790, 25810),
        (25810, 25840, 25805, 25835),
    ])
    kite.historical_data.return_value = bars.to_dict("records")

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    desk._verify_order_fill = lambda order_id, fallback_price, expected_qty, timeout_sec=15: (False, 0, fallback_price, "TIMEOUT_CANCELLED")

    status = desk.step(
        kite=kite, instruments=_mock_instruments(), lots=10,
        skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 25, 10),
    )
    assert status == "OPEN"
    assert desk.state["quantity"] == 650
    assert desk.state["entry_price"] == 308.5
    assert desk.state["trades_today"] == 1
    assert kite.place_order.call_count == 1


def test_restart_from_persisted_entry_pending_adopts_or_blocks_on_unreadable_broker(tmp_path):
    kite = _make_live_kite(
        ltp_map={"NFO:NIFTY26DEC0125650CE": 310.0, "NSE:NIFTY 50": 25840.0},
    )
    kite.positions.side_effect = RuntimeError("Broker timeout")
    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    desk.state.update({
        "status": "ENTRY_PENDING",
        "symbol": "NFO:NIFTY26DEC0125650CE",
        "direction": "LONG",
        "quantity": 650,
        "trades_today": 1,
        "entry_counted": False,
    })
    desk.save_state()

    # Unreadable broker -> stays ENTRY_PENDING, must NOT buy again
    desk2 = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    assert desk2.step(kite=kite, instruments=_mock_instruments(), skip_event_days=False,
                      now_dt=datetime(2026, 11, 27, 9, 30, 10)) == "ENTRY_PENDING"
    assert kite.place_order.call_count == 0

    # Broker recovers and shows Trade 2 filled -> trades_today increments to 2
    kite.positions.side_effect = None
    kite.positions.return_value = {"net": [{"tradingsymbol": "NIFTY26DEC0125650CE", "quantity": 650, "average_price": 312.0}]}
    assert desk2.step(kite=kite, instruments=_mock_instruments(), skip_event_days=False,
                      now_dt=datetime(2026, 11, 27, 9, 30, 15)) == "OPEN"
    assert desk2.state["trades_today"] == 2
    assert desk2.state["entry_price"] == 312.0


def test_sliced_order_partial_fill_records_actual_cumulative_qty(tmp_path):
    # lots=30 -> qty=1950 > 1755 NIFTY freeze limit -> OrderManager splits into [1755, 195]
    kite = _make_live_kite(
        ltp_map={"NFO:NIFTY26DEC0125650CE": 300.0, "NSE:NIFTY 50": 25835.0},
    )
    kite.place_order.side_effect = ["SLICE_1", "SLICE_2"]
    # Slice 1 COMPLETE (1755), Slice 2 REJECTED (0)
    kite.order_history.side_effect = [
        [{"status": "COMPLETE", "filled_quantity": 1755, "pending_quantity": 0, "average_price": 301.0}],
        [{"status": "REJECTED", "filled_quantity": 0, "pending_quantity": 0, "average_price": 0.0, "status_message": "Margin"}],
    ]
    bars = _make_bars([
        (25800, 25820, 25790, 25810),
        (25810, 25840, 25805, 25835),
    ])
    kite.historical_data.return_value = bars.to_dict("records")

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    status = desk.step(
        kite=kite, instruments=_mock_instruments(), lots=30,
        skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 25, 10),
    )
    assert status == "OPEN"
    assert desk.state["quantity"] == 1755
    assert desk.state["entry_price"] == 301.0


def test_pre_exit_reconciliation_prevents_naked_short(tmp_path):
    kite = _make_live_kite(
        ltp_map={"NFO:NIFTY26DEC0125600CE": 340.0, "NSE:NIFTY 50": 25785.0},
        net_positions=[],
    )
    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC0125600CE",
        "direction": "LONG",
        "quantity": 650,
        "entry_price": 300.0,
        "sl_spot": 25790.0,
        "trades_today": 1,
    })
    desk._last_reconcile_ts = 1e12

    status = desk.step(
        kite=kite, instruments=_mock_instruments(),
        skip_event_days=False, now_dt=datetime(2026, 11, 27, 10, 0, 10),
    )
    assert status == "IDLE"
    assert desk.state["exit_reason"] == "BROKER_RECONCILED"
    assert kite.place_order.call_count == 0


def test_partial_exit_escalation_and_same_bar_reentry_guard(tmp_path):
    kite = _make_live_kite(
        ltp_map={"NFO:NIFTY26DEC0125600CE": 280.0, "NSE:NIFTY 50": 25785.0},
    )
    kite.place_order.side_effect = ["SELL_1", "SELL_ESC_2"]
    kite.positions.side_effect = [
        {"net": [{"tradingsymbol": "NIFTY26DEC0125600CE", "quantity": 650}]},
        {"net": [{"tradingsymbol": "NIFTY26DEC0125600CE", "quantity": 260}]},
    ]

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC0125600CE",
        "direction": "LONG",
        "quantity": 650,
        "entry_price": 300.0,
        "sl_spot": 25790.0,
        "trades_today": 1,
    })
    desk._last_reconcile_ts = 1e12

    fill_calls = iter([
        (True, 390, 281.0, "TIMEOUT_PARTIAL_CANCELLED"),
        (True, 260, 279.0, "COMPLETE"),
    ])
    desk._verify_order_fill = lambda **kw: next(fill_calls)

    bars = _make_bars([
        (25800, 25820, 25790, 25810),
        (25810, 25840, 25805, 25835),
    ])
    kite.historical_data.return_value = bars.to_dict("records")

    status = desk.step(
        kite=kite, instruments=_mock_instruments(), lots=10,
        skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 27, 10),
    )
    assert status == "IDLE"
    assert desk.state["trades_today"] == 1
    assert kite.place_order.call_count == 2

    # Next poll on same 09:25 bar must NOT re-enter on stale 09:20 candle
    status2 = desk.step(
        kite=kite, instruments=_mock_instruments(), lots=10,
        skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 27, 15),
    )
    assert status2 == "IDLE"
    assert kite.place_order.call_count == 2


def test_kite_historical_lag_does_not_skip_bar(tmp_path):
    kite = _make_live_kite(ltp_map={"NFO:NIFTY26DEC0125650CE": 310.0, "NSE:NIFTY 50": 25835.0})
    om = OrderManager(mode="PAPER", product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")

    # At 09:25:06, Kite temporarily returns only 09:15 bar (09:20 bar hasn't arrived yet)
    kite.historical_data.return_value = _make_bars([(25800, 25820, 25790, 25810)]).to_dict("records")
    assert desk.step(kite=kite, instruments=_mock_instruments(), skip_event_days=False,
                     now_dt=datetime(2026, 11, 27, 9, 25, 6)) == "IDLE"
    assert desk._last_checked_bar_start is None

    # 5 seconds later at 09:25:11, Kite returns the 09:20 breakout bar -> triggers entry!
    kite.historical_data.return_value = _make_bars([
        (25800, 25820, 25790, 25810),
        (25810, 25840, 25805, 25835),
    ]).to_dict("records")
    assert desk.step(kite=kite, instruments=_mock_instruments(), skip_event_days=False,
                     now_dt=datetime(2026, 11, 27, 9, 25, 11)) == "OPEN"


def test_max_two_trades_per_day_and_cli_live_once_refused(tmp_path):
    assert cli_main(["--live", "--once"]) == 2

    kite = _make_live_kite(ltp_map={"NFO:NIFTY26DEC0125600CE": 300.0, "NSE:NIFTY 50": 25835.0})
    om = OrderManager(mode="PAPER", product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    desk.state["trades_today"] = 2

    status = desk.step(
        kite=kite, instruments=_mock_instruments(), max_trades_per_day=2,
        skip_event_days=False, now_dt=datetime(2026, 11, 27, 11, 5, 10),
    )
    assert status == "CLOSED"


def test_unconfirmed_entry_cancel_keeps_entry_pending_until_terminal(tmp_path):
    kite = _make_live_kite(ltp_map={"NFO:NIFTY26DEC0125650CE": 310.0, "NSE:NIFTY 50": 25835.0}, net_positions=[])
    kite.place_order.return_value = "OID_BUY_HANG"
    kite.order_history.return_value = [{"status": "OPEN", "filled_quantity": 0, "pending_quantity": 650, "average_price": 0.0}]
    bars = _make_bars([(25800, 25820, 25790, 25810), (25810, 25840, 25805, 25835)])
    kite.historical_data.return_value = bars.to_dict("records")

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    desk._verify_order_fill = lambda **kw: (False, 0, 310.0, "TIMEOUT_NONTERMINAL_OPEN")

    # Step 1: non-terminal entry stays ENTRY_PENDING
    assert desk.step(kite=kite, instruments=_mock_instruments(), lots=10,
                     skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 25, 10)) == "ENTRY_PENDING"
    assert kite.place_order.call_count == 1

    # Step 2: still OPEN on next poll -> calls cancel_order, keeps ENTRY_PENDING (no duplicate buy!)
    assert desk.step(kite=kite, instruments=_mock_instruments(), lots=10,
                     skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 25, 15)) == "ENTRY_PENDING"
    assert kite.place_order.call_count == 1
    assert kite.cancel_order.call_count >= 1


def test_nonterminal_exit_withholds_escalation_logs_partial_and_handles_late_fill(tmp_path):
    kite = _make_live_kite(
        ltp_map={"NFO:NIFTY26DEC0125600CE": 280.0, "NSE:NIFTY 50": 25785.0},
        net_positions=[{"tradingsymbol": "NIFTY26DEC0125600CE", "quantity": 650, "average_price": 300.0}],
    )
    kite.place_order.return_value = "OID_SELL_1"
    kite.order_history.return_value = [{"status": "OPEN", "filled_quantity": 390, "pending_quantity": 260, "average_price": 280.0}]

    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC0125600CE",
        "direction": "LONG",
        "lots": 10,
        "quantity": 650,
        "entry_price": 300.0,
        "sl_spot": 25790.0,
        "trades_today": 1,
    })
    desk._last_reconcile_ts = 1e12
    desk._verify_order_fill = lambda **kw: (True, 390, 280.0, "TIMEOUT_PARTIAL_NONTERMINAL_OPEN")

    # Partial exit stays non-terminal -> withholds 2nd MARKET order and writes 390-qty partial to ledger
    status = desk.step(kite=kite, instruments=_mock_instruments(), lots=10,
                       skip_event_days=False, now_dt=datetime(2026, 11, 27, 10, 0, 10))
    assert status == "OPEN"
    assert desk.state["quantity"] == 260
    assert desk.state["exit_order_id"] == "OID_SELL_1"
    assert kite.place_order.call_count == 1

    # On next poll, OID_SELL_1 completes during cancel_order -> broker confirms flat -> NO duplicate sell!
    kite.order_history.side_effect = [
        [{"status": "OPEN", "filled_quantity": 390, "pending_quantity": 260, "average_price": 280.0}],
        [{"status": "COMPLETE", "filled_quantity": 650, "pending_quantity": 0, "average_price": 282.0}],
    ]
    kite.positions.return_value = {"net": []}
    status2 = desk.step(kite=kite, instruments=_mock_instruments(), lots=10,
                        skip_event_days=False, now_dt=datetime(2026, 11, 27, 10, 0, 15))
    assert status2 == "IDLE"
    assert kite.place_order.call_count == 1
    ledger_df = pd.read_csv(tmp_path / "trade_ledger.csv")
    assert ledger_df["quantity"].sum() == 650


def test_wide_bid_ask_spread_blocks_entry_and_tight_buffer_used(tmp_path):
    kite = _make_live_kite(ltp_map={"NFO:NIFTY26DEC0125650CE": 300.0, "NSE:NIFTY 50": 25835.0})
    bars = _make_bars([(25800, 25820, 25790, 25810), (25810, 25840, 25805, 25835)])
    kite.historical_data.return_value = bars.to_dict("records")

    # Wide spread (Rs 12 > max(5.0, 300 * 0.02 = 6.0)) -> blocks entry
    kite.quote.return_value = {
        "NFO:NIFTY26DEC0125650CE": {
            "last_price": 300.0,
            "depth": {"buy": [{"price": 294.0}], "sell": [{"price": 306.0}]},
        }
    }
    om = OrderManager(mode="LIVE", kite=kite, product="MIS")
    desk = ITMOptionBuyingDesk(order_manager=om, state_file=tmp_path / "state.json")
    assert desk.step(kite=kite, instruments=_mock_instruments(), lots=10,
                     skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 25, 10)) == "IDLE"
    assert kite.place_order.call_count == 0

    # Tight spread (Rs 1.50 <= 6.0) -> enters with 1.5% limit buffer (300 * 1.015 = 304.50)
    kite.quote.return_value = {
        "NFO:NIFTY26DEC0125650CE": {
            "last_price": 300.0,
            "depth": {"buy": [{"price": 299.25}], "sell": [{"price": 300.75}]},
        }
    }
    kite.place_order.return_value = "OID_BUY_TIGHT"
    kite.order_history.return_value = [{"status": "COMPLETE", "filled_quantity": 650, "pending_quantity": 0, "average_price": 300.5}]
    desk._last_checked_bar_start = None
    assert desk.step(kite=kite, instruments=_mock_instruments(), lots=10,
                     skip_event_days=False, now_dt=datetime(2026, 11, 27, 9, 25, 15)) == "OPEN"
    assert kite.place_order.call_args.kwargs["price"] == 304.5
