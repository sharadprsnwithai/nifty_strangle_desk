"""Unit tests for 30m ORB Directional NIFTY Option Selling Desk."""
from datetime import date, datetime, time
from unittest.mock import MagicMock

import pandas as pd

from strategy.directional_orb_desk import DirectionalOrbDesk
from strategy.order_manager import OrderManager


def _make_bars(closes, start_hour=9, start_min=15):
    rows = []
    base_dt = datetime(2026, 11, 27, start_hour, start_min)
    for i, c in enumerate(closes):
        dt = base_dt + pd.Timedelta(minutes=5 * i)
        rows.append({
            "date": dt,
            "open": c - 2.0,
            "high": c + 5.0,
            "low": c - 5.0,
            "close": float(c),
            "volume": 0,
        })
    return pd.DataFrame(rows)


def _mock_instruments():
    return [
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "strike": 25750.0,
            "expiry": date(2026, 12, 1),
            "tradingsymbol": "NIFTY26DEC0125750PE",
            "lot_size": 65,
        },
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "strike": 25850.0,
            "expiry": date(2026, 12, 1),
            "tradingsymbol": "NIFTY26DEC0125850CE",
            "lot_size": 65,
        },
    ]


def test_evaluate_signal_bull_and_bear():
    closes = [25800] * 6 + [25840, 25860]
    sig = DirectionalOrbDesk.evaluate_signal(
        _make_bars(closes), orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False
    )
    assert sig is not None
    assert sig["direction"] == "BULL"
    assert sig["opt_type"] == "PE"

    closes_bear = [25800] * 6 + [25760, 25740]
    sig_bear = DirectionalOrbDesk.evaluate_signal(
        _make_bars(closes_bear), orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False
    )
    assert sig_bear is not None
    assert sig_bear["direction"] == "BEAR"
    assert sig_bear["opt_type"] == "CE"


def test_completed_bar_guard_and_orb_width_filter():
    # Forming 09:45 bar at now_dt=09:47 must be ignored
    closes = [25800] * 6 + [25860]
    sig_early = DirectionalOrbDesk.evaluate_signal(
        _make_bars(closes),
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 47),
    )
    assert sig_early is None

    # Once 09:50 starts, 09:45 bar is completed and triggers
    sig_closed = DirectionalOrbDesk.evaluate_signal(
        _make_bars(closes),
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50),
    )
    assert sig_closed is not None and sig_closed["direction"] == "BULL"

    # Wide ORB (> 0.65% of open) skips entry
    wide_closes = [25800, 26000, 25800, 25800, 25800, 25800, 26050]
    sig_wide = DirectionalOrbDesk.evaluate_signal(
        _make_bars(wide_closes),
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        max_orb_width_pct=0.65,
    )
    assert sig_wide is None


def test_adx_filter_blocks_chop_allows_trend():
    # Trending series builds ADX >= 20
    trend_closes = [25800 + i * 2 for i in range(6)] + [25830 + i * 15 for i in range(15)]
    sig = DirectionalOrbDesk.evaluate_signal(
        _make_bars(trend_closes), orb_end_time=time(9, 45), min_adx=20.0, max_orb_width_pct=0.65, use_rsi_filter=False
    )
    assert sig is not None and sig["adx14"] >= 20.0

    # Alternating choppy series has low ADX and is blocked by min_adx=20.0
    chop_closes = [25800, 25810, 25795, 25810, 25795, 25805] * 6 + [25816]
    sig_blocked = DirectionalOrbDesk.evaluate_signal(
        _make_bars(chop_closes), orb_end_time=time(9, 45), min_adx=20.0, use_rsi_filter=False
    )
    assert sig_blocked is None


def test_mtf_rsi_entry_and_exit_on_completed_candles():
    # Uptrend across 20 bars so completed 15m RSI is high, then sharp 5m dip/reversal pulls 5m RSI below 15m RSI
    prior_day = _make_bars([25500 + i * 15 for i in range(18)], start_hour=13, start_min=30)
    prior_day["date"] = prior_day["date"] - pd.Timedelta(days=1)
    # Today: 09:15..09:25 ORB [25800], then 09:30..09:45 rally -> 5m RSI > 15m RSI -> BULL signal
    today_bull = _make_bars([25800, 25805, 25802, 25830, 25860, 25890])
    df_bull = pd.concat([prior_day, today_bull], ignore_index=True)
    sig = DirectionalOrbDesk.evaluate_signal(
        df_bull, target_date=date(2026, 11, 27), orb_end_time=time(9, 30), min_adx=0.0, use_rsi_filter=True
    )
    assert sig is not None and sig["direction"] == "BULL"
    assert sig["rsi5"] > sig["rsi15"]

    # Now add 3 pullback bars so completed 5m RSI drops below 15m RSI -> triggers RSI_REVERSAL exit
    pullback = _make_bars([25840, 25810, 25790], start_hour=9, start_min=45)
    df_rev = pd.concat([df_bull, pullback], ignore_index=True)
    assert DirectionalOrbDesk.should_exit_on_rsi(df_rev, "BULL") is True


def test_desk_entry_and_50pct_sl_exit(tmp_path):
    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "paper.json")

    kite = MagicMock()
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 120.0}}

    instruments = _mock_instruments()
    status = desk.step(
        enforce_regime=False,
        kite=kite,
        instruments=instruments,
        lots=2,
        otm_offset=100,
        leg_sl_pct=0.50,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        use_rsi_exit=False,
        now_dt=datetime(2026, 11, 27, 9, 50),
    )
    assert status == "OPEN"
    assert desk.state["symbol"] == "NFO:NIFTY26DEC0125750PE"
    assert desk.state["quantity"] == 130

    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 180.0}}
    status = desk.step(
        enforce_regime=False,
        kite=kite,
        instruments=instruments,
        lots=2,
        otm_offset=100,
        leg_sl_pct=0.50,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        use_rsi_exit=False,
        now_dt=datetime(2026, 11, 27, 11, 0),
    )
    assert status == "CLOSED"
    assert desk.state["exit_reason"] == "LEG_SL"
    import json
    evidence = json.loads((tmp_path / "stop_diagnostics.jsonl").read_text())
    assert evidence["active_stop"] == evidence["trigger_quote"] == 180
    assert (evidence["observed_low"], evidence["observed_high"]) == (120, 180)
    assert evidence["quantity"] == 130 and evidence["reason"] == "LEG_SL"

    assert desk.state["realized_pnl"] < 0


def test_desk_cost_trail_and_eod_exit(tmp_path):
    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "paper2.json")
    kite = MagicMock()
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25740]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125850CE": {"last_price": 100.0}}

    instruments = _mock_instruments()
    desk.step(enforce_regime=False, kite=kite, instruments=instruments, lots=1, orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False, use_rsi_exit=False, now_dt=datetime(2026, 11, 27, 9, 50))
    assert desk.state["symbol"] == "NFO:NIFTY26DEC0125850CE"

    kite.ltp.return_value = {"NFO:NIFTY26DEC0125850CE": {"last_price": 65.0}}
    desk.step(enforce_regime=False, kite=kite, instruments=instruments, lots=1, orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False, use_rsi_exit=False, now_dt=datetime(2026, 11, 27, 12, 0))
    assert desk.state["trailed_to_cost"] is True
    assert desk.state["status"] == "OPEN"

    kite.ltp.return_value = {"NFO:NIFTY26DEC0125850CE": {"last_price": 40.0}}
    status = desk.step(enforce_regime=False, kite=kite, instruments=instruments, lots=1, orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False, use_rsi_exit=False, now_dt=datetime(2026, 11, 27, 15, 15))
    assert status == "CLOSED"
    assert desk.state["exit_reason"] == "EOD_CUTOFF"
    assert desk.state["realized_pnl"] > 0


def test_live_rejected_entry_and_broker_reconcile_and_bar_cache(tmp_path):
    kite = MagicMock()
    om = OrderManager(mode="LIVE", kite=kite)
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "live.json")

    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 120.0}}
    kite.place_order.return_value = "ORD_REJ"
    kite.order_history.return_value = [{"status": "REJECTED", "filled_quantity": 0, "average_price": 0.0, "status_message": "Margin shortfall"}]

    instruments = _mock_instruments()
    # First poll in 09:50 bar fetches historical_data once; rejected order keeps IDLE
    status = desk.step(enforce_regime=False, kite=kite, instruments=instruments, lots=1, orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False, use_rsi_exit=False, now_dt=datetime(2026, 11, 27, 9, 51))
    assert status == "IDLE"
    assert kite.historical_data.call_count == 1

    # Second poll in same 09:50 bar skips historical_data call
    desk.step(enforce_regime=False, kite=kite, instruments=instruments, lots=1, orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False, use_rsi_exit=False, now_dt=datetime(2026, 11, 27, 9, 52))
    assert kite.historical_data.call_count == 1

    # Manual broker close reconciliation marks CLOSED
    desk.state.update({"status": "OPEN", "symbol": "NFO:NIFTY26DEC0125750PE", "quantity": 65, "entry_price": 120.0})
    kite.positions.return_value = {"net": []}
    status2 = desk.step(enforce_regime=False, kite=kite, instruments=instruments, lots=1, orb_end_time=time(9, 45), min_adx=0.0, use_rsi_filter=False, use_rsi_exit=False, now_dt=datetime(2026, 11, 27, 11, 0))
    assert status2 == "CLOSED"
    assert desk.state["exit_reason"] == "BROKER_RECONCILED"
    ledger_file = tmp_path / "trade_ledger.csv"
    assert ledger_file.exists()
    content = ledger_file.read_text(encoding="utf-8")
    assert "DESK4_ORB" in content
    assert "BROKER_RECONCILED" in content


def test_ledger_records_why_taken_times_and_pnl(tmp_path):
    import csv
    from strategy.ledger import append_trade_ledger

    ledger_file = tmp_path / "trade_ledger.csv"
    append_trade_ledger(
        {
            "date": "2026-11-27",
            "desk": "DESK4_ORB",
            "mode": "LIVE",
            "direction": "BULL",
            "instrument": "NFO:NIFTY26DEC0125500PE",
            "lots": 2,
            "quantity": 130,
            "entry_time": "09:50:02",
            "exit_time": "14:20:05",
            "entry_price": 120.0,
            "exit_price": 30.0,
            "why_taken": "ORB BULL @ 09:45 | Spot=25650.0 RSI5=62.1 RSI15=56.4",
            "exit_reason": "TARGET_DECAY",
            "realized_pnl": 11700.0,
        },
        ledger_path=ledger_file,
    )
    with open(ledger_file, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["entry_time"] == "09:50:02"
    assert rows[0]["exit_time"] == "14:20:05"
    assert "RSI5=62.1" in rows[0]["why_taken"]
    assert rows[0]["realized_pnl"] == "11700.0"


def test_directional_orb_regime_filter_blocks_non_directional(tmp_path):
    import json

    regime_file = tmp_path / "nifty_regime.json"
    regime_file.write_text(
        json.dumps({
            "timestamp": "2026-11-27T09:45:05+05:30",
            "regime": "NON_DIRECTIONAL",
            "direction": "NEUTRAL",
            "confidence": 0.85,
            "source": "OPENING_RANGE_V1",
        }),
        encoding="utf-8",
    )

    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(
        order_manager=om,
        state_file=tmp_path / "paper_regime.json",
        regime_file=regime_file,
    )
    kite = MagicMock()
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 100.0}}

    instruments = _mock_instruments()
    # At 09:50, breakout signal is valid (BULL), but regime is NON_DIRECTIONAL -> entry blocked
    status = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50),
        enforce_regime=True,
    )
    assert status == "IDLE"
    assert desk.state["status"] == "IDLE"


def test_directional_orb_regime_filter_allows_directional(tmp_path):
    import json

    regime_file = tmp_path / "nifty_regime.json"
    regime_file.write_text(
        json.dumps({
            "timestamp": "2026-11-27T09:45:05+05:30",
            "regime": "DIRECTIONAL",
            "direction": "BULLISH",
            "confidence": 0.90,
            "source": "OPENING_RANGE_V1",
        }),
        encoding="utf-8",
    )

    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(
        order_manager=om,
        state_file=tmp_path / "paper_regime.json",
        regime_file=regime_file,
    )
    kite = MagicMock()
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 100.0}}

    instruments = _mock_instruments()
    # At 09:50, regime is DIRECTIONAL -> entry allowed
    status = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50),
        enforce_regime=True,
    )
    assert status == "OPEN"
    assert desk.state["symbol"] == "NFO:NIFTY26DEC0125750PE"


def test_directional_orb_with_mock_regime_classifier(tmp_path):
    from strategy.nifty_regime import NiftyRegimeDecision

    mock_classifier = MagicMock()
    mock_classifier.evaluate_0945.return_value = NiftyRegimeDecision(
        regime="NON_DIRECTIONAL",
        direction="NEUTRAL",
        confidence=0.88,
        conviction="HIGH",
        primary_driver="TEST",
        rationale="Chop expected",
        source="LLM_GEMINI",
        timestamp="2026-11-27T09:45:05+05:30",
    )

    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(
        order_manager=om,
        state_file=tmp_path / "paper_clf.json",
        regime_classifier=mock_classifier,
    )
    kite = MagicMock()
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 100.0}}

    instruments = _mock_instruments()
    status = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50),
    )
    assert status == "IDLE"
    assert mock_classifier.evaluate_0945.call_count == 1


def test_directional_orb_buffer_seconds(tmp_path):
    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "paper_buf.json")
    kite = MagicMock()
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 100.0}}
    instruments = _mock_instruments()

    # 1. ORB buffer check: at 09:45:02 with orb_buffer_sec=5, should yield IDLE
    st_orb_early = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        orb_buffer_sec=5,
        candle_buffer_sec=5,
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 45, 2),
        enforce_regime=False,
    )
    assert st_orb_early == "IDLE"

    # 2. Candle buffer check: at 09:50:02 with candle_buffer_sec=5, should yield IDLE
    st_candle_early = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        orb_buffer_sec=5,
        candle_buffer_sec=5,
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50, 2),
        enforce_regime=False,
    )
    assert st_candle_early == "IDLE"

    # 3. Candle buffer elapsed: at 09:50:06 with candle_buffer_sec=5, evaluates and enters
    st_candle_ready = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        orb_buffer_sec=5,
        candle_buffer_sec=5,
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50, 6),
        enforce_regime=False,
    )
    assert st_candle_ready == "OPEN"
    assert desk.state["symbol"] == "NFO:NIFTY26DEC0125750PE"


def test_directional_orb_expected_direction_filtering(tmp_path):
    from strategy.nifty_regime import NiftyRegimeDecision

    # Mock classifier predicting DIRECTIONAL BULL (deterministic regime direction)
    mock_clf_bull = MagicMock()
    mock_clf_bull.evaluate_0945.return_value = NiftyRegimeDecision(
        regime="DIRECTIONAL",
        direction="BULLISH",
        confidence=0.92,
        conviction="HIGH",
        primary_driver="MOMENTUM",
        rationale="Strong morning upward momentum",
        source="LLM_GEMINI",
        timestamp="2026-11-27T09:45:05+05:30",
    )

    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(
        order_manager=om,
        state_file=tmp_path / "paper_pred_dir.json",
        regime_classifier=mock_clf_bull,
    )
    kite = MagicMock()
    instruments = _mock_instruments()

    # Even though price broke down (BEAR), regime direction is BULL -> MUST BE BLOCKED
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25740]).to_dict("records")
    status_blocked = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50, 5),
        enforce_regime=True,
    )
    assert status_blocked == "IDLE"

    # Now provide bars showing a BULL breakout above ORB high (25860 vs 25800) -> MUST TRIGGER
    desk._last_checked_bar_start = None  # reset bar tracker
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 100.0}}

    status_allowed = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50, 5),
        enforce_regime=True,
    )
    assert status_allowed == "OPEN"
    assert desk.state["symbol"] == "NFO:NIFTY26DEC0125750PE"


def test_directional_regime_bull_blocks_bear_orb_breakout(tmp_path):
    """Regime direction BULLISH; ORB prints a BEAR breakout -> entry must be blocked."""
    from strategy.nifty_regime import NiftyRegimeDecision

    mock_clf = MagicMock()
    mock_clf.evaluate_0945.return_value = NiftyRegimeDecision(
        regime="DIRECTIONAL",
        direction="BULLISH",
        confidence=0.9,
        conviction="HIGH",
        primary_driver="MOMENTUM_UP",
        rationale="Morning breakout bias",
        source="LLM_GEMINI",
        timestamp="2026-11-27T09:45:05+05:30",
    )

    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(
        order_manager=om,
        state_file=tmp_path / "paper_regime_bull.json",
        regime_classifier=mock_clf,
    )
    kite = MagicMock()
    # Bars print a BEAR breakdown below ORB low (25740 vs 25800).
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25740]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 100.0}}
    instruments = _mock_instruments()

    status = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50, 5),
        enforce_regime=True,
    )
    assert status == "IDLE"
    assert desk.state["status"] == "IDLE"
    # Single regime direction read at entry.
    assert mock_clf.evaluate_0945.call_count == 1


def test_directional_regime_bull_allows_bull_orb_breakout(tmp_path):
    """Regime direction BULLISH; ORB prints a BULL breakout -> entry taken."""
    from strategy.nifty_regime import NiftyRegimeDecision

    mock_clf = MagicMock()
    mock_clf.evaluate_0945.return_value = NiftyRegimeDecision(
        regime="DIRECTIONAL",
        direction="BULLISH",
        confidence=0.9,
        conviction="HIGH",
        primary_driver="MOMENTUM_UP",
        rationale="Morning breakout bias",
        source="LLM_GEMINI",
        timestamp="2026-11-27T09:45:05+05:30",
    )

    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(
        order_manager=om,
        state_file=tmp_path / "paper_regime_bull2.json",
        regime_classifier=mock_clf,
    )
    kite = MagicMock()
    kite.historical_data.return_value = _make_bars([25800] * 6 + [25860]).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125750PE": {"last_price": 100.0}}
    instruments = _mock_instruments()

    status = desk.step(
        kite=kite,
        instruments=instruments,
        lots=1,
        orb_end_time=time(9, 45),
        min_adx=0.0,
        use_rsi_filter=False,
        now_dt=datetime(2026, 11, 27, 9, 50, 5),
        enforce_regime=True,
    )
    assert status == "OPEN"
    assert desk.state["symbol"] == "NFO:NIFTY26DEC0125750PE"
    # Single regime direction read at entry.
    assert mock_clf.evaluate_0945.call_count == 1


def test_orb_avoids_strangle_active_strike(tmp_path):
    """When StrangleDesk holds 25750PE today, ORB steps 50 pts OTM to 25700PE."""
    import json
    today_str = datetime.now().strftime("%Y-%m-%d")
    (tmp_path / "trades_today.json").write_text(json.dumps({
        "date": today_str,
        "status": "OPEN",
        "ce": {"symbol": "NIFTY26DEC0125950CE", "status": "OPEN"},
        "pe": {"symbol": "NIFTY26DEC0125750PE", "status": "OPEN"},
    }), encoding="utf-8")

    instruments = _mock_instruments() + [
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "strike": 25700.0,
            "expiry": date(2026, 12, 1),
            "tradingsymbol": "NIFTY26DEC0125700PE",
            "lot_size": 65,
        }
    ]
    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "directional_orb_state.json")
    kite = MagicMock()
    kite.ltp.return_value = {"NFO:NIFTY26DEC0125700PE": {"last_price": 85.0}}

    ok = desk.enter_position(
        kite=kite,
        instruments=instruments,
        signal={"direction": "BULL", "opt_type": "PE", "spot": 25850.0, "orb_low": 25780.0, "orb_high": 25840.0, "twap": 25810.0},
        lots=2,
        otm_offset=100,
    )
    assert ok is True
    assert desk.state["symbol"] == "NFO:NIFTY26DEC0125700PE"
    assert desk.state["strike"] == 25700.0


def test_strangle_avoids_orb_active_strike_and_reconcile_ignores_orb(tmp_path):
    """Strangle strike discovery skips ORB's active strike, and reconcile ignores ORB legs."""
    import json
    from strategy.option_chain import find_strangle_strikes, get_active_orb_symbols
    from strategy.strangle_desk import StrangleDesk

    today_str = datetime.now().strftime("%Y-%m-%d")
    (tmp_path / "directional_orb_state.json").write_text(json.dumps({
        "date": today_str,
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC0125650PE",
    }), encoding="utf-8")

    orb_syms = get_active_orb_symbols(tmp_path, today_str=today_str)
    assert orb_syms == {"NIFTY26DEC0125650PE"}

    instruments = [
        {"name": "NIFTY", "instrument_type": "CE", "strike": 25950.0, "expiry": date(2026, 12, 1), "tradingsymbol": "NIFTY26DEC0125950CE", "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "PE", "strike": 25650.0, "expiry": date(2026, 12, 1), "tradingsymbol": "NIFTY26DEC0125650PE", "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "PE", "strike": 25600.0, "expiry": date(2026, 12, 1), "tradingsymbol": "NIFTY26DEC0125600PE", "lot_size": 65},
    ]
    kite = MagicMock()
    kite.instruments.return_value = instruments
    kite.historical_data.return_value = [{"high": 25900, "low": 25750, "close": 25800}] * 20
    kite.ltp.return_value = {
        "NSE:NIFTY 50": {"last_price": 25800.0},
        "NFO:NIFTY26DEC0125950CE": {"last_price": 40.0},
        "NFO:NIFTY26DEC0125650PE": {"last_price": 42.0},
        "NFO:NIFTY26DEC0125600PE": {"last_price": 32.0},
    }

    res = find_strangle_strikes(kite, underlying="NIFTY", strike_mode="ATR", atr_multiplier=1.0, lots=2, exclude_symbols=orb_syms)
    assert res["pe"]["symbol"] == "NIFTY26DEC0125600PE"

    # Also verify reconcile_with_broker ignores ORB's short leg
    kite.positions.return_value = {"net": [
        {"exchange": "NFO", "tradingsymbol": "NIFTY26DEC0125650PE", "quantity": -130, "product": "MIS", "average_price": 42.0},
    ]}
    strangle_desk = StrangleDesk(order_manager=OrderManager(mode="LIVE", kite=kite), state_file=tmp_path / "trades_today.json")
    reconciled = strangle_desk.reconcile_with_broker(kite, state=None, underlying="NIFTY")
    assert reconciled is None




