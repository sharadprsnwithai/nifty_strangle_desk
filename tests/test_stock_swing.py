"""Unit tests for the FP-ALL Stock Swing Desk (1.5% risk, CNC execution, Telegram alerts)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from strategy.stock_swing.config import StockSwingConfig
from strategy.stock_swing.desk import StockSwingDesk
from strategy.stock_swing.order_manager import StockOrderManager


def _make_nifty_df(bullish: bool = True, n: int = 210) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    trend = np.linspace(22000, 25000, n) if bullish else np.linspace(25000, 22000, n)
    return pd.DataFrame(
        {
            "Open": trend,
            "High": trend + 80,
            "Low": trend - 80,
            "Close": trend,
            "Volume": np.full(n, 1_000_000),
        },
        index=dates,
    )


def _make_fp_all_breakout_stock(n: int = 210) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    close = np.linspace(400.0, 500.0, n)
    # Tight 15-day base before final breakout bar
    close[-16:-1] = 500.0
    high = close + 3.0
    low = close - 3.0
    open_px = close - 1.0
    vol = np.full(n, 1_000_000.0)

    # Ensure 20D Up-Vol / Down-Vol >= 1.25 and Pocket Pivot inside 15D base
    for idx in range(n - 20, n - 1):
        if idx % 2 == 0:
            close[idx] = close[idx - 1] + 0.5
            vol[idx] = 1_400_000.0
        else:
            close[idx] = close[idx - 1] - 0.3
            vol[idx] = 400_000.0
    # Keep last 3 bars prior to breakout dry in volume
    vol[-4:-1] = 500_000.0
    high[-16:-1] = 505.0
    low[-16:-1] = 492.0

    # Breakout bar at t
    open_px[-1] = 504.0
    close[-1] = 515.0
    high[-1] = 517.0
    low[-1] = 503.0
    vol[-1] = 2_500_000.0

    return pd.DataFrame(
        {"open": open_px, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def test_risk_1_5_pct_sizing_and_25_pct_cap(tmp_path):
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.015,
        max_alloc_pct=0.25,
        state_file=str(tmp_path / "state.json"),
    )
    desk = StockSwingDesk(config=cfg)

    # Wide SL (10%): 1.5% risk (15,000) / 50 = 300 shares (150,000 < 250,000 cap)
    assert desk.compute_position_qty(1_000_000.0, 1_000_000.0, 500.0, 450.0) == 300
    # Tight SL (3%): 1.5% risk (15,000) / 15 = 1000 shares (500,000), capped at 25% = 500 shares
    assert desk.compute_position_qty(1_000_000.0, 1_000_000.0, 500.0, 485.0) == 500


def test_paper_entry_ledger_and_telegram(tmp_path):
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.015,
        mode="PAPER",
        state_file=str(tmp_path / "stock_swing_state.json"),
    )
    notifier = MagicMock()
    desk = StockSwingDesk(config=cfg, notifier=notifier)

    nifty_df = _make_nifty_df(bullish=True)
    stock_df = _make_fp_all_breakout_stock()

    res = desk.execute_daily_rebalance(nifty_df=nifty_df, stock_data={"TESTSTOCK": stock_df})
    assert len(res["entries"]) == 1
    assert res["entries"][0]["symbol"] == "TESTSTOCK"
    assert notifier.send_message.called
    assert "STOCK SWING - PAPER" in notifier.send_message.call_args[0][0]
    assert "TESTSTOCK" in desk.state["positions"]


def test_live_cnc_execution_and_sell_holdings_check(tmp_path):
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.015,
        mode="LIVE",
        state_file=str(tmp_path / "stock_swing_state.json"),
    )
    kite = MagicMock()
    kite.VARIETY_REGULAR = "regular"
    kite.EXCHANGE_NSE = "NSE"
    kite.TRANSACTION_TYPE_BUY = "BUY"
    kite.TRANSACTION_TYPE_SELL = "SELL"
    kite.PRODUCT_CNC = "CNC"
    kite.ORDER_TYPE_LIMIT = "LIMIT"
    kite.place_order.return_value = "ORD123"
    kite.orders.return_value = [
        {"order_id": "ORD123", "status": "COMPLETE", "filled_quantity": 100, "average_price": 515.0}
    ]
    kite.holdings.return_value = [{"tradingsymbol": "TESTSTOCK", "quantity": 100, "t1_quantity": 0}]

    om = StockOrderManager(cfg, kite_client=kite)
    buy_res = om.execute_buy("TESTSTOCK", 100, 515.0)
    assert buy_res["status"] == "COMPLETE"
    assert buy_res["mode"] == "LIVE"
    assert kite.place_order.call_args.kwargs["product"] == "CNC"
    # 515 * 1.005 = 517.575 -> rounded to 0.05 tick = 517.55
    assert kite.place_order.call_args.kwargs["price"] == 517.55

    sell_res = om.execute_sell("TESTSTOCK", 100, 540.0)
    assert sell_res["status"] == "COMPLETE"
    assert kite.place_order.call_args.kwargs["transaction_type"] == "SELL"
    assert kite.place_order.call_args.kwargs["product"] == "CNC"
    # 540 * 0.995 = 537.3 -> 537.3
    assert kite.place_order.call_args.kwargs["price"] == 537.3


def test_order_failure_notifies_telegram(tmp_path):
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.015,
        mode="LIVE",
        state_file=str(tmp_path / "stock_swing_state.json"),
    )
    kite = MagicMock()
    kite.place_order.side_effect = RuntimeError("Insufficient funds")
    notifier = MagicMock()
    desk = StockSwingDesk(config=cfg, kite_client=kite, notifier=notifier)

    res = desk.execute_daily_rebalance(
        nifty_df=_make_nifty_df(bullish=True),
        stock_data={"TESTSTOCK": _make_fp_all_breakout_stock()},
    )
    assert len(res["entries"]) == 0
    assert len(res["errors"]) == 1
    assert "Insufficient funds" in res["errors"][0]
    assert notifier.send_message.called
    assert "Order Errors" in notifier.send_message.call_args[0][0]


def test_partial_fill_on_timeout_is_recorded(tmp_path):
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.015,
        mode="LIVE",
        use_gtt_sl=True,
        state_file=str(tmp_path / "stock_swing_state.json"),
    )
    kite = MagicMock()
    kite.VARIETY_REGULAR = "regular"
    kite.EXCHANGE_NSE = "NSE"
    kite.TRANSACTION_TYPE_BUY = "BUY"
    kite.PRODUCT_CNC = "CNC"
    kite.ORDER_TYPE_LIMIT = "LIMIT"
    kite.place_order.return_value = "ORD_PART"
    kite.orders.return_value = [
        {"order_id": "ORD_PART", "status": "CANCELLED", "filled_quantity": 40, "average_price": 515.0}
    ]
    kite.margins.return_value = {"equity": {"available": {"live_balance": 1_000_000.0}}}
    kite.place_gtt.return_value = {"trigger_id": 9901}
    notifier = MagicMock()

    desk = StockSwingDesk(config=cfg, kite_client=kite, notifier=notifier)
    res = desk.execute_daily_rebalance(
        nifty_df=_make_nifty_df(bullish=True),
        stock_data={"TESTSTOCK": _make_fp_all_breakout_stock()},
    )
    assert len(res["entries"]) == 1
    assert desk.state["positions"]["TESTSTOCK"]["quantity"] == 40
    assert desk.state["positions"]["TESTSTOCK"]["gtt_id"] == "9901"
    assert any("Partial BUY" in e for e in res["errors"])


def test_partial_sell_preserves_remaining_position(tmp_path):
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.015,
        mode="LIVE",
        use_gtt_sl=True,
        state_file=str(tmp_path / "stock_swing_state.json"),
    )
    kite = MagicMock()
    kite.VARIETY_REGULAR = "regular"
    kite.EXCHANGE_NSE = "NSE"
    kite.TRANSACTION_TYPE_SELL = "SELL"
    kite.PRODUCT_CNC = "CNC"
    kite.ORDER_TYPE_LIMIT = "LIMIT"
    kite.holdings.return_value = [{"tradingsymbol": "TESTSTOCK", "quantity": 60, "t1_quantity": 0}]
    kite.place_order.return_value = "ORD_SELL_60"
    kite.orders.return_value = [
        {"order_id": "ORD_SELL_60", "status": "COMPLETE", "filled_quantity": 60, "average_price": 480.0}
    ]

    desk = StockSwingDesk(config=cfg, kite_client=kite)
    desk.state["positions"]["TESTSTOCK"] = {
        "symbol": "TESTSTOCK",
        "entry_date": "2025-10-01",
        "entry_time": "15:20:00",
        "entry_price": 515.0,
        "quantity": 100,
        "sl_price": 490.0,
        "risk_per_share": 25.0,
        "days_held": 3,
        "gtt_id": "9901",
    }

    stock_df = _make_fp_all_breakout_stock()
    # Force SL hit on final bar
    stock_df.iloc[-1, stock_df.columns.get_loc("low")] = 480.0
    stock_df.iloc[-1, stock_df.columns.get_loc("close")] = 480.0

    res = desk.execute_daily_rebalance(nifty_df=_make_nifty_df(bullish=True), stock_data={"TESTSTOCK": stock_df})
    assert len(res["exits"]) == 1
    assert res["exits"][0]["quantity"] == 60
    assert desk.state["positions"]["TESTSTOCK"]["quantity"] == 40
    assert any("Partial SELL" in e for e in res["errors"])
    kite.delete_gtt.assert_called_once_with(9901)


def test_stale_bar_skipped_in_scanner(tmp_path):
    cfg = StockSwingConfig(state_file=str(tmp_path / "state.json"))
    desk = StockSwingDesk(config=cfg)

    nifty_df = _make_nifty_df(bullish=True)
    # Stock data ends 1 business day earlier than Nifty
    stale_stock = _make_fp_all_breakout_stock().iloc[:-1]

    scan = desk.scan_only(nifty_df=nifty_df, stock_data={"STALESTOCK": stale_stock})
    assert len(scan["candidates"]) == 0


def test_kite_quote_overlay_updates_today_bar(tmp_path):
    cfg = StockSwingConfig(mode="LIVE", state_file=str(tmp_path / "state.json"))
    kite = MagicMock()
    nifty_df = _make_nifty_df(bullish=True)
    latest_ts = nifty_df.index[-1]

    stock_df = _make_fp_all_breakout_stock()
    # Simulate Yahoo missing today's bar while Kite quote has it
    stale_yf_map = {"TESTSTOCK": stock_df.iloc[:-1].copy()}
    last_bar = stock_df.iloc[-1]
    kite.quote.return_value = {
        "NSE:TESTSTOCK": {
            "last_price": float(last_bar["close"]),
            "volume": float(last_bar["volume"]),
            "ohlc": {
                "open": float(last_bar["open"]),
                "high": float(last_bar["high"]),
                "low": float(last_bar["low"]),
            },
        }
    }

    desk = StockSwingDesk(config=cfg, kite_client=kite)
    desk.scanner._overlay_kite_quotes(stale_yf_map, latest_ts)
    assert pd.Timestamp(stale_yf_map["TESTSTOCK"].index[-1]).date() == pd.Timestamp(latest_ts).date()
    assert float(stale_yf_map["TESTSTOCK"]["close"].iloc[-1]) == float(last_bar["close"])


def test_intraday_gtt_exit_reconciled_on_rebalance(tmp_path):
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        mode="LIVE",
        state_file=str(tmp_path / "stock_swing_state.json"),
    )
    kite = MagicMock()
    kite.holdings.return_value = []  # GTT already sold the shares intraday
    kite.margins.return_value = {"equity": {"available": {"live_balance": 1_000_000.0}}}

    desk = StockSwingDesk(config=cfg, kite_client=kite)
    desk.state["positions"]["GTTSTOCK"] = {
        "symbol": "GTTSTOCK",
        "entry_date": "2025-10-01",
        "entry_time": "15:20:00",
        "entry_price": 500.0,
        "quantity": 100,
        "sl_price": 480.0,
        "risk_per_share": 20.0,
        "days_held": 2,
        "gtt_id": "8801",
    }

    res = desk.execute_daily_rebalance(
        nifty_df=_make_nifty_df(bullish=False),
        stock_data={"GTTSTOCK": _make_fp_all_breakout_stock()},
    )
    assert "GTTSTOCK" not in desk.state["positions"]
    assert len(res["exits"]) == 1
    assert res["exits"][0]["exit_reason"] == "GTT_SL_INTRADAY"
    assert res["exits"][0]["exit_price"] == 480.0


def test_time_stop_after_15_days_below_half_r(tmp_path):
    cfg = StockSwingConfig(state_file=str(tmp_path / "state.json"))
    desk = StockSwingDesk(config=cfg)
    nifty_df = _make_nifty_df(bullish=True)
    stock_df = _make_fp_all_breakout_stock()

    # Held 11 -> 12 days (< 15), flat (+0.09R): should HOLD, not TIME_STOP
    desk.state["positions"]["TESTSTOCK"] = {
        "symbol": "TESTSTOCK",
        "entry_date": "2025-10-01",
        "entry_price": 513.0,
        "peak_price": 518.0,
        "quantity": 100,
        "sl_price": 490.0,
        "risk_per_share": 23.0,
        "days_held": 11,
    }
    scan_early = desk.scanner.scan(desk.state["positions"], nifty_df=nifty_df, stock_data={"TESTSTOCK": stock_df})
    assert len(scan_early["exits"]) == 0
    assert len(scan_early["holds"]) == 1

    # Held 14 -> 15 days (>= 15), flat (+0.09R): should trigger TIME_STOP
    desk.state["positions"]["TESTSTOCK"]["days_held"] = 14
    scan = desk.scanner.scan(desk.state["positions"], nifty_df=nifty_df, stock_data={"TESTSTOCK": stock_df})
    assert len(scan["exits"]) == 1
    assert scan["exits"][0]["exit_reason"] == "TIME_STOP"


def test_default_3_slots_2pct_risk_33pct_cap(tmp_path):
    cfg = StockSwingConfig(state_file=str(tmp_path / "state.json"))
    assert cfg.max_positions == 3
    assert cfg.risk_pct == 0.02
    assert cfg.max_alloc_pct == 0.33
    assert cfg.trail_arm_r == 2.0
    assert cfg.time_stop_days == 15
    assert cfg.gtt_limit_buffer_pct == 0.025
    desk = StockSwingDesk(config=cfg)
    # 2.0% risk (20,000) / 50 = 400 shares (200,000 < 330,000 cap)
    assert desk.compute_position_qty(1_000_000.0, 1_000_000.0, 500.0, 450.0) == 400
    # Tight SL (3%): 2.0% risk (20,000) / 15 = 1333 shares, capped at 33% (330,000 / 500 = 660)
    assert desk.compute_position_qty(1_000_000.0, 1_000_000.0, 500.0, 485.0) == 660


def test_wider_sl_and_2r_gated_ema20_trail(tmp_path):
    cfg = StockSwingConfig(state_file=str(tmp_path / "state.json"))
    desk = StockSwingDesk(config=cfg)
    nifty_df = _make_nifty_df(bullish=True)
    stock_df = _make_fp_all_breakout_stock()

    # Check candidate SL has at least 3% room (<= 0.97 * 515 = 499.55)
    scan_entry = desk.scanner.scan({}, nifty_df=nifty_df, stock_data={"TESTSTOCK": stock_df})
    assert len(scan_entry["candidates"]) == 1
    cand = scan_entry["candidates"][0]
    assert cand["sl_price"] <= round(cand["ltp"] * 0.97, 2)

    # Below EMA20 at close, but peak only +0.5R (< 2.0R) -> should HOLD (no premature EMA20 exit)
    dip_df = stock_df.copy()
    dip_df.iloc[-1, dip_df.columns.get_loc("high")] = 505.0
    dip_df.iloc[-1, dip_df.columns.get_loc("low")] = 487.0
    dip_df.iloc[-1, dip_df.columns.get_loc("close")] = 488.0  # clearly below EMA20 (~498), above SL 485
    pos = {
        "TESTSTOCK": {
            "symbol": "TESTSTOCK",
            "entry_date": "2025-10-01",
            "entry_price": 500.0,
            "peak_price": 510.0,  # +0.67R (< 2.0R)
            "quantity": 100,
            "sl_price": 485.0,
            "risk_per_share": 15.0,
            "days_held": 3,
        }
    }
    scan_hold = desk.scanner.scan(pos, nifty_df=nifty_df, stock_data={"TESTSTOCK": dip_df})
    assert len(scan_hold["exits"]) == 0
    assert len(scan_hold["holds"]) == 1

    # Same close below EMA20, now after peak reached +2.0R (530.0) -> should exit EMA20_TRAIL
    pos["TESTSTOCK"]["peak_price"] = 530.0
    scan_exit = desk.scanner.scan(pos, nifty_df=nifty_df, stock_data={"TESTSTOCK": dip_df})
    assert len(scan_exit["exits"]) == 1
    assert scan_exit["exits"][0]["exit_reason"] == "EMA20_TRAIL"


def test_gtt_sl_uses_2_5_pct_gap_buffer(tmp_path):
    cfg = StockSwingConfig(mode="LIVE", use_gtt_sl=True, state_file=str(tmp_path / "state.json"))
    kite = MagicMock()
    kite.place_gtt.return_value = {"trigger_id": 555}
    om = StockOrderManager(cfg, kite_client=kite)
    gid = om.place_gtt_sl("TESTSTOCK", 100, 500.0, 520.0)
    assert gid == "555"
    # 500 * (1 - 0.025) = 487.50
    assert kite.place_gtt.call_args.kwargs["orders"][0]["price"] == 487.5


def test_kite_primary_historical_feed_caches_without_yfinance(tmp_path, monkeypatch):
    cfg = StockSwingConfig(
        state_file=str(tmp_path / "state.json"),
        daily_cache_file=str(tmp_path / "stocks.parquet"),
        nifty_cache_file=str(tmp_path / "nifty.parquet"),
    )
    nifty_df = _make_nifty_df(bullish=True, n=210)
    stock_df = _make_fp_all_breakout_stock(n=210)

    kite = MagicMock()
    kite.instruments.return_value = [{"segment": "NSE", "tradingsymbol": "TESTSTOCK", "instrument_token": 111}]
    def mock_hist(tok, *args, **kwargs):
        src = nifty_df.rename(columns=str.lower) if tok == 256265 else stock_df
        return [{"date": d, "open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"], "volume": r["volume"]} for d, r in src.iterrows()]
    kite.historical_data.side_effect = mock_hist
    kite.quote.return_value = {}

    monkeypatch.setattr("strategy.stock_swing.scanner.yf.download", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("yfinance should not be called")))
    desk = StockSwingDesk(config=cfg, kite_client=kite)
    ndf = desk.scanner.fetch_nifty_data()
    smap = desk.scanner.fetch_universe_data(["TESTSTOCK"])
    assert len(ndf) == 210
    assert "TESTSTOCK" in smap and len(smap["TESTSTOCK"]) == 210
    assert (tmp_path / "nifty.parquet").exists()
    assert (tmp_path / "stocks.parquet").exists()


def test_unlimited_slots_daily_top_2_persisted_and_telegram_enter_exit(tmp_path):
    """With max_positions=0 and max_daily_entries=2, top 2 signals enter beyond 3 stocks and exit alerts fire."""
    import json
    state_file = tmp_path / "stock_swing_paper_state.json"
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.02,
        max_positions=0,
        max_daily_entries=2,
        mode="PAPER",
        state_file=str(state_file),
    )
    notifier = MagicMock()
    desk = StockSwingDesk(config=cfg, notifier=notifier)

    # Pre-seed 4 already-open positions (> old 3-stock limit) and depleted cash
    for idx in range(1, 5):
        desk.state["positions"][f"HELD{idx}"] = {
            "symbol": f"HELD{idx}",
            "entry_date": "2025-10-01",
            "entry_price": 500.0,
            "peak_price": 505.0,
            "quantity": 600,
            "sl_price": 470.0,
            "risk_per_share": 30.0,
            "days_held": 2,
        }
    desk.state["cash"] = 0.0

    # Create 3 eligible candidates with different breakout volumes (CAND_C > CAND_B > CAND_A)
    nifty_df = _make_nifty_df(bullish=True)
    stock_data = {}
    for idx in range(1, 5):
        df = _make_fp_all_breakout_stock()
        # Keep held positions safely above SL and not triggering breakout/exit
        df.iloc[-1, df.columns.get_loc("close")] = 505.0
        df.iloc[-1, df.columns.get_loc("low")] = 495.0
        stock_data[f"HELD{idx}"] = df

    for sym, vol in [("CAND_A", 2_000_000.0), ("CAND_B", 3_000_000.0), ("CAND_C", 4_000_000.0)]:
        df = _make_fp_all_breakout_stock()
        df.iloc[-1, df.columns.get_loc("volume")] = vol
        stock_data[sym] = df

    res = desk.execute_daily_rebalance(nifty_df=nifty_df, stock_data=stock_data)
    entered_syms = [e["symbol"] for e in res["entries"]]
    assert entered_syms == ["CAND_C", "CAND_B"]
    assert len(desk.state["positions"]) == 6
    assert "CAND_A" not in desk.state["positions"]
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert "CAND_C" in saved["positions"] and "CAND_B" in saved["positions"]
    assert "Open Positions: 6/unlimited" in notifier.send_message.call_args[0][0]
    assert "CAND_C" in notifier.send_message.call_args[0][0]

    # Now trigger STOP_LOSS on CAND_C and verify JSON removal + Telegram exit message
    stock_data["CAND_C"].iloc[-1, stock_data["CAND_C"].columns.get_loc("low")] = 450.0
    stock_data["CAND_C"].iloc[-1, stock_data["CAND_C"].columns.get_loc("close")] = 450.0
    notifier.reset_mock()
    res2 = desk.execute_daily_rebalance(nifty_df=nifty_df, stock_data={"CAND_C": stock_data["CAND_C"]})
    assert any(ex["symbol"] == "CAND_C" and ex["exit_reason"] == "STOP_LOSS" for ex in res2["exits"])
    assert "CAND_C" not in desk.state["positions"]
    assert "Exits Executed" in notifier.send_message.call_args[0][0]
    assert "CAND_C" in notifier.send_message.call_args[0][0]
