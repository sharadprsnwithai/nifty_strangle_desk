from datetime import date, datetime, timedelta
from unittest.mock import MagicMock

import pandas as pd
import pytest

from strategy.gold_trend_desk import GoldTrendDesk, evaluate_trend_signal
from strategy.holidays import is_mcx_market_open
from strategy.order_manager import OrderManager


def _make_daily_bars(closes: list[float], start: date = date(2026, 9, 1)) -> list[dict]:
    rows = []
    for idx, c in enumerate(closes):
        d = start + timedelta(days=idx)
        rows.append({
            "date": datetime(d.year, d.month, d.day, 9, 0),
            "open": c - 150.0,
            "high": c + 350.0,
            "low": c - 350.0,
            "close": c,
            "volume": 1000,
        })
    return rows


def _mock_mcx_instruments(today: date = date(2026, 12, 2)) -> list[dict]:
    fut_exp = today + timedelta(days=30)
    near_opt_exp = today + timedelta(days=4)    # Too close (<10 DTE), should be skipped
    target_opt_exp = today + timedelta(days=15)  # Inside [10, 25] DTE window
    insts = [
        {
            "name": "GOLDM",
            "instrument_type": "FUT",
            "instrument_token": 999001,
            "tradingsymbol": "GOLDM26DECFUT",
            "expiry": fut_exp,
            "strike": 0.0,
            "lot_size": 1,
            "tick_size": 1.0,
        }
    ]
    for strike in range(74000, 86500, 500):
        for opt_type in ("CE", "PE"):
            for exp in (near_opt_exp, target_opt_exp):
                tag = "NEAR" if exp == near_opt_exp else "TARGET"
                insts.append({
                    "name": "GOLDM",
                    "instrument_type": opt_type,
                    "instrument_token": 100000 + strike + (1 if opt_type == "CE" else 2),
                    "tradingsymbol": f"GOLDM_{tag}_{strike}{opt_type}",
                    "expiry": exp,
                    "strike": float(strike),
                    "lot_size": 1,
                    "tick_size": 0.5,
                })
    return insts


def test_evaluate_trend_signal_bull_and_bear():
    bull_closes = [75000.0 + i * 100.0 for i in range(60)]
    sig_bull = evaluate_trend_signal(pd.DataFrame(_make_daily_bars(bull_closes)))
    assert sig_bull is not None
    assert sig_bull["direction"] == "BULL"
    assert sig_bull["opt_type"] == "PE"

    bear_closes = [85000.0 - i * 100.0 for i in range(60)]
    sig_bear = evaluate_trend_signal(pd.DataFrame(_make_daily_bars(bear_closes)))
    assert sig_bear is not None
    assert sig_bear["direction"] == "BEAR"
    assert sig_bear["opt_type"] == "CE"


def test_gold_trend_live_entry_buys_wing_first_and_exits_on_tp(tmp_path):
    now_dt = datetime(2026, 12, 2, 19, 30)
    insts = _mock_mcx_instruments(today=now_dt.date())
    bull_closes = [75000.0 + i * 100.0 for i in range(60)]  # last close = 80900

    mock_kite = MagicMock()
    mock_kite.EXCHANGE_MCX = "MCX"
    mock_kite.EXCHANGE_NFO = "NFO"
    mock_kite.TRANSACTION_TYPE_BUY = "BUY"
    mock_kite.TRANSACTION_TYPE_SELL = "SELL"
    mock_kite.ORDER_TYPE_LIMIT = "LIMIT"
    mock_kite.ORDER_TYPE_MARKET = "MARKET"
    mock_kite.PRODUCT_NRML = "NRML"
    mock_kite.VARIETY_REGULAR = "regular"
    mock_kite.VALIDITY_DAY = "DAY"
    mock_kite.historical_data.return_value = _make_daily_bars(bull_closes)

    # Spot ~80900, ATR=700 -> atm=81000, dist=500 -> short=80500PE, long=79000PE
    short_sym = "MCX:GOLDM_TARGET_80500PE"
    long_sym = "MCX:GOLDM_TARGET_79000PE"

    mock_kite.ltp.return_value = {"MCX:GOLDM26DECFUT": {"last_price": 80900.0}}
    mock_kite.quote.side_effect = [
        # Entry quote
        {
            short_sym: {"last_price": 620.0, "depth": {"buy": [{"price": 618.0}], "sell": [{"price": 622.0}]}},
            long_sym: {"last_price": 220.0, "depth": {"buy": [{"price": 218.0}], "sell": [{"price": 222.0}]}},
        },
        # Monitoring quote hitting 50% TP (credit was 400 -> spread <= 200)
        {
            short_sym: {"last_price": 280.0, "depth": {"buy": [{"price": 278.0}], "sell": [{"price": 282.0}]}},
            long_sym: {"last_price": 100.0, "depth": {"buy": [{"price": 99.0}], "sell": [{"price": 101.0}]}},
        },
        # Exit refresh quote
        {
            short_sym: {"last_price": 280.0, "depth": {"buy": [{"price": 278.0}], "sell": [{"price": 282.0}]}},
            long_sym: {"last_price": 100.0, "depth": {"buy": [{"price": 99.0}], "sell": [{"price": 101.0}]}},
        },
    ]
    mock_kite.place_order.side_effect = ["ORD_BUY_WING", "ORD_SELL_SHORT", "ORD_EXIT_SHORT", "ORD_EXIT_WING"]
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_BUY_WING", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 221.0}],
        [{"order_id": "ORD_SELL_SHORT", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 621.0}],
        [{"order_id": "ORD_EXIT_SHORT", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 280.0}],
        [{"order_id": "ORD_EXIT_WING", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 100.0}],
    ]
    mock_kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "GOLDM_TARGET_80500PE", "quantity": -1, "average_price": 621.0},
            {"tradingsymbol": "GOLDM_TARGET_79000PE", "quantity": 1, "average_price": 221.0},
        ]
    }

    om = OrderManager(mode="LIVE", kite=mock_kite, product="NRML")
    desk = GoldTrendDesk(order_manager=om, state_file=tmp_path / "gold_state.json")

    status = desk.step(
        kite=mock_kite,
        instruments=insts,
        lots=1,
        otm_atr_mult=1.0,
        sl_multiple=1.50,
        use_ema_exit=False,
        now_dt=now_dt,
    )
    assert status == "OPEN"
    assert desk.state["short_symbol"] == short_sym
    assert desk.state["long_symbol"] == long_sym
    assert desk.state["entry_credit"] == 400.0
    assert desk.state["tp_credit"] == 200.0
    assert desk.state["sl_credit"] == 600.0

    # First order MUST be BUY wing, second MUST be SELL short, both on MCX with bare tradingsymbol and 0.5 tick multiple
    c0 = mock_kite.place_order.call_args_list[0].kwargs
    c1 = mock_kite.place_order.call_args_list[1].kwargs
    assert c0["transaction_type"] == "BUY"
    assert c0["tradingsymbol"] == "GOLDM_TARGET_79000PE"
    assert c0["exchange"] == "MCX"
    assert c0["product"] == "NRML"
    assert (c0["price"] * 2).is_integer()
    assert c1["transaction_type"] == "SELL"
    assert c1["tradingsymbol"] == "GOLDM_TARGET_80500PE"
    assert c1["exchange"] == "MCX"

    # Next day monitor hits TP -> short closed first, then wing sold, P&L = ((621-280) + (100-221)) * 1 * 10 = Rs 2200
    next_dt = now_dt + timedelta(days=1)
    status2 = desk.step(kite=mock_kite, instruments=insts, lots=1, use_ema_exit=False, now_dt=next_dt)
    assert status2 == "IDLE"
    assert desk.state["last_exit_reason"] == "SPREAD_TP"
    assert desk.state["realized_pnl"] == 2200.0

    c2 = mock_kite.place_order.call_args_list[2].kwargs
    c3 = mock_kite.place_order.call_args_list[3].kwargs
    assert c2["transaction_type"] == "BUY"
    assert c2["tradingsymbol"] == "GOLDM_TARGET_80500PE"
    assert c3["transaction_type"] == "SELL"
    assert c3["tradingsymbol"] == "GOLDM_TARGET_79000PE"

    ledger_csv = (tmp_path / "trade_ledger.csv").read_text(encoding="utf-8")
    assert "DESK5_GOLDM" in ledger_csv
    assert "SPREAD_TP" in ledger_csv


def test_gold_trend_live_unwinds_long_wing_if_short_leg_rejected(tmp_path):
    now_dt = datetime(2026, 12, 2, 19, 30)
    insts = _mock_mcx_instruments(today=now_dt.date())
    bull_closes = [75000.0 + i * 100.0 for i in range(60)]

    mock_kite = MagicMock()
    mock_kite.EXCHANGE_MCX = "MCX"
    mock_kite.TRANSACTION_TYPE_BUY = "BUY"
    mock_kite.TRANSACTION_TYPE_SELL = "SELL"
    mock_kite.ORDER_TYPE_LIMIT = "LIMIT"
    mock_kite.ORDER_TYPE_MARKET = "MARKET"
    mock_kite.PRODUCT_NRML = "NRML"
    mock_kite.VARIETY_REGULAR = "regular"
    mock_kite.VALIDITY_DAY = "DAY"
    mock_kite.historical_data.return_value = _make_daily_bars(bull_closes)
    mock_kite.ltp.return_value = {
        "MCX:GOLDM26DECFUT": {"last_price": 80900.0},
        "MCX:GOLDM_TARGET_79000PE": {"last_price": 220.0},
    }
    mock_kite.quote.return_value = {
        "MCX:GOLDM_TARGET_80500PE": {"last_price": 620.0, "depth": {}},
        "MCX:GOLDM_TARGET_79000PE": {"last_price": 220.0, "depth": {}},
    }
    mock_kite.place_order.side_effect = ["ORD_BUY_WING", "ORD_SELL_SHORT_REJ", "ORD_UNWIND_WING"]
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_BUY_WING", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 220.0}],
        [{"order_id": "ORD_SELL_SHORT_REJ", "status": "REJECTED", "filled_quantity": 0, "pending_quantity": 0, "average_price": 0.0, "status_message": "Margin shortfall"}],
        [{"order_id": "ORD_UNWIND_WING", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 218.0}],
    ]
    # Broker confirms short=0, long=1 after rejection
    mock_kite.positions.return_value = {
        "net": [{"tradingsymbol": "GOLDM_TARGET_79000PE", "quantity": 1, "average_price": 220.0}]
    }

    om = OrderManager(mode="LIVE", kite=mock_kite, product="NRML")
    desk = GoldTrendDesk(order_manager=om, state_file=tmp_path / "gold_rej.json")
    status = desk.step(kite=mock_kite, instruments=insts, lots=1, otm_atr_mult=1.0, now_dt=now_dt)

    assert status == "IDLE"
    assert mock_kite.place_order.call_count == 3
    unwind_kwargs = mock_kite.place_order.call_args_list[2].kwargs
    assert unwind_kwargs["transaction_type"] == "SELL"
    assert unwind_kwargs["tradingsymbol"] == "GOLDM_TARGET_79000PE"
    assert unwind_kwargs["order_type"] == "MARKET"


def test_gold_trend_pre_expiry_guard_fires_even_if_quotes_fail(tmp_path):
    om = OrderManager(mode="PAPER", product="NRML")
    desk = GoldTrendDesk(order_manager=om, state_file=tmp_path / "gold_exp.json")
    desk.state.update({
        "status": "OPEN",
        "direction": "BULL",
        "opt_type": "PE",
        "expiry": "2026-12-05",
        "lots": 1,
        "lot_size": 1,
        "pnl_multiplier": 10,
        "short_symbol": "MCX:GOLDM_80500PE",
        "short_qty": 1,
        "short_entry": 500.0,
        "short_ltp": 450.0,
        "long_symbol": "MCX:GOLDM_79000PE",
        "long_qty": 1,
        "long_entry": 200.0,
        "long_ltp": 180.0,
        "entry_credit": 300.0,
        "entry_date": "2026-11-25",
        "entry_time": "19:30:00",
        "last_seen_trading_date": "2026-12-02",
        "trading_days_held": 5,
    })
    desk.save_state()

    mock_kite = MagicMock()
    mock_kite.quote.side_effect = RuntimeError("Quote timeout")
    mock_kite.ltp.side_effect = RuntimeError("LTP timeout")

    # 3 DTE remaining (2026-12-02 -> 2026-12-05) triggers PRE_EXPIRY_GUARD unconditionally
    status = desk.step(kite=mock_kite, instruments=[], force_exit_dte=3, now_dt=datetime(2026, 12, 2, 20, 0))
    assert status == "IDLE"
    assert desk.state["last_exit_reason"] == "PRE_EXPIRY_GUARD"


def test_gold_trend_naked_short_protection_on_reconcile(tmp_path):
    mock_kite = MagicMock()
    mock_kite.EXCHANGE_MCX = "MCX"
    mock_kite.TRANSACTION_TYPE_BUY = "BUY"
    mock_kite.ORDER_TYPE_MARKET = "MARKET"
    mock_kite.PRODUCT_NRML = "NRML"
    mock_kite.VARIETY_REGULAR = "regular"
    mock_kite.VALIDITY_DAY = "DAY"
    mock_kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "GOLDM_80500PE", "quantity": -1, "average_price": 500.0},
            # Protective wing missing / manually closed at broker!
        ]
    }
    mock_kite.quote.return_value = {
        "MCX:GOLDM_80500PE": {"last_price": 520.0},
        "MCX:GOLDM_79000PE": {"last_price": 200.0},
    }
    mock_kite.place_order.return_value = "ORD_CLOSE_NAKED"
    mock_kite.order_history.return_value = [
        {"order_id": "ORD_CLOSE_NAKED", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 520.0}
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite, product="NRML")
    desk = GoldTrendDesk(order_manager=om, state_file=tmp_path / "gold_naked.json")
    desk.state.update({
        "status": "OPEN",
        "direction": "BULL",
        "opt_type": "PE",
        "expiry": "2026-12-20",
        "lots": 1,
        "lot_size": 1,
        "pnl_multiplier": 10,
        "short_symbol": "MCX:GOLDM_80500PE",
        "short_qty": 1,
        "short_entry": 500.0,
        "long_symbol": "MCX:GOLDM_79000PE",
        "long_qty": 1,
        "long_entry": 200.0,
        "entry_credit": 300.0,
        "last_seen_trading_date": "2026-12-02",
    })
    desk._last_reconcile_ts = 0.0
    status = desk.step(kite=mock_kite, instruments=[], now_dt=datetime(2026, 12, 2, 20, 0))
    assert status == "IDLE"
    assert desk.state["last_exit_reason"] == "NAKED_SHORT_PROTECTION"
    assert mock_kite.place_order.call_args.kwargs["tradingsymbol"] == "GOLDM_80500PE"
    assert mock_kite.place_order.call_args.kwargs["transaction_type"] == "BUY"


def test_mcx_market_hours_and_cli_safety():
    from scripts.run_gold_trend_desk import main as cli_main

    # Regular weekday evening MCX session is open
    ok, _ = is_mcx_market_open(datetime(2026, 12, 2, 20, 15))
    assert ok is True

    # Evening-only holiday (May 1 Maharashtra Day): morning closed, evening open
    ok_am, _ = is_mcx_market_open(datetime(2026, 5, 1, 11, 0))
    ok_pm, _ = is_mcx_market_open(datetime(2026, 5, 1, 18, 30))
    assert ok_am is False
    assert ok_pm is True

    # Full MCX holiday
    ok_hol, _ = is_mcx_market_open(datetime(2026, 12, 25, 20, 0))
    assert ok_hol is False

    # Refuse --once with --live
    assert cli_main(["--live", "--once"]) == 2


def test_gold_trend_partial_short_exit_keeps_wing_until_market_escalation_completes(tmp_path):
    mock_kite = MagicMock()
    mock_kite.EXCHANGE_MCX = "MCX"
    mock_kite.TRANSACTION_TYPE_BUY = "BUY"
    mock_kite.TRANSACTION_TYPE_SELL = "SELL"
    mock_kite.ORDER_TYPE_LIMIT = "LIMIT"
    mock_kite.ORDER_TYPE_MARKET = "MARKET"
    mock_kite.PRODUCT_NRML = "NRML"
    mock_kite.VARIETY_REGULAR = "regular"
    mock_kite.VALIDITY_DAY = "DAY"
    mock_kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "GOLDM_80500PE", "quantity": -2, "average_price": 500.0},
            {"tradingsymbol": "GOLDM_79000PE", "quantity": 2, "average_price": 200.0},
        ]
    }
    mock_kite.quote.return_value = {
        "MCX:GOLDM_80500PE": {"last_price": 960.0},  # spread = 760 -> loss = 460 > sl_credit 450
        "MCX:GOLDM_79000PE": {"last_price": 200.0},
    }
    # First limit buy-to-cover fills 1/2, second escalated MARKET fills remaining 1/2, third sells 2 long wings
    mock_kite.place_order.side_effect = ["ORD_SHORT_PART1", "ORD_SHORT_MKT2", "ORD_LONG_EXIT"]
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_SHORT_PART1", "status": "CANCELLED", "filled_quantity": 1, "pending_quantity": 0, "average_price": 960.0}],
        [{"order_id": "ORD_SHORT_MKT2", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 970.0}],
        [{"order_id": "ORD_LONG_EXIT", "status": "COMPLETE", "filled_quantity": 2, "pending_quantity": 0, "average_price": 200.0}],
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite, product="NRML")
    desk = GoldTrendDesk(order_manager=om, state_file=tmp_path / "gold_part.json")
    desk.state.update({
        "status": "OPEN",
        "direction": "BULL",
        "opt_type": "PE",
        "expiry": "2026-12-20",
        "lots": 2,
        "lot_size": 1,
        "pnl_multiplier": 10,
        "short_symbol": "MCX:GOLDM_80500PE",
        "short_qty": 2,
        "short_entry": 500.0,
        "long_symbol": "MCX:GOLDM_79000PE",
        "long_qty": 2,
        "long_entry": 200.0,
        "entry_credit": 300.0,
        "tp_credit": 150.0,
        "sl_credit": 450.0,
        "last_seen_trading_date": "2026-12-02",
    })
    desk._last_reconcile_ts = 0.0
    status = desk.step(kite=mock_kite, instruments=[], now_dt=datetime(2026, 12, 2, 20, 30))

    assert status == "IDLE"
    assert desk.state["last_exit_reason"] == "SPREAD_SL"
    # Short weighted avg exit = (960 + 970) / 2 = 965 -> loss = (500 - 965) * 2 * 10 = -9300
    assert desk.state["realized_pnl"] == -9300.0
    assert mock_kite.place_order.call_count == 3
    assert mock_kite.place_order.call_args_list[0].kwargs["quantity"] == 2
    assert mock_kite.place_order.call_args_list[1].kwargs["quantity"] == 1
    assert mock_kite.place_order.call_args_list[1].kwargs["order_type"] == "MARKET"
    assert mock_kite.place_order.call_args_list[2].kwargs["tradingsymbol"] == "GOLDM_79000PE"
    assert mock_kite.place_order.call_args_list[2].kwargs["quantity"] == 2


def test_gold_trend_ema20_trend_break_exit_fires_once_after_time(tmp_path):
    now_dt = datetime(2026, 12, 2, 22, 20)
    insts = _mock_mcx_instruments(today=now_dt.date())
    # Uptrend followed by sharp drop below EMA20 on last bar
    closes = [75000.0 + i * 100.0 for i in range(59)] + [77000.0]

    mock_kite = MagicMock()
    mock_kite.historical_data.return_value = _make_daily_bars(closes)
    mock_kite.ltp.return_value = {"MCX:GOLDM26DECFUT": {"last_price": 77000.0}}
    mock_kite.quote.return_value = {
        "MCX:GOLDM_TARGET_80000PE": {"last_price": 550.0},
        "MCX:GOLDM_TARGET_78500PE": {"last_price": 180.0},
    }

    om = OrderManager(mode="PAPER", product="NRML")
    desk = GoldTrendDesk(order_manager=om, state_file=tmp_path / "gold_ema.json")
    desk.state.update({
        "status": "OPEN",
        "direction": "BULL",
        "opt_type": "PE",
        "expiry": "2026-12-20",
        "lots": 1,
        "lot_size": 1,
        "pnl_multiplier": 10,
        "short_symbol": "MCX:GOLDM_TARGET_80000PE",
        "short_qty": 1,
        "short_entry": 500.0,
        "long_symbol": "MCX:GOLDM_TARGET_78500PE",
        "long_qty": 1,
        "long_entry": 200.0,
        "entry_credit": 300.0,
        "tp_credit": 150.0,
        "sl_credit": 300.0,  # unrealised loss = 70 < SL 300, so only EMA20 break should close it
        "last_seen_trading_date": "2026-12-02",
    })

    # Before 22:15 -> should NOT exit on EMA20
    early = desk.step(kite=mock_kite, instruments=insts, now_dt=datetime(2026, 12, 2, 20, 0))
    assert early == "OPEN"

    # After 22:15 -> Close (77000) < EMA20 -> closes with EMA20_TREND_BREAK before SL hits -1.0x
    closed = desk.step(kite=mock_kite, instruments=insts, now_dt=now_dt)
    assert closed == "IDLE"
    assert desk.state["last_exit_reason"] == "EMA20_TREND_BREAK"
