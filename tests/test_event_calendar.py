"""Tests for the NIFTY event-day calendar and event-day skip in both NIFTY desks."""
from datetime import date, datetime, time
from unittest.mock import MagicMock, patch

import pandas as pd

import strategy.strangle_desk as strangle_mod
from strategy.directional_orb_desk import DirectionalOrbDesk
from strategy.event_calendar import event_day_name
from strategy.order_manager import OrderManager
from strategy.strangle_desk import StrangleDesk


def _orb_bars(day: date) -> pd.DataFrame:
    base_dt = datetime.combine(day, time(9, 15))
    closes = [25800.0] * 6 + [25840.0, 25860.0]
    return pd.DataFrame([
        {
            "date": base_dt + pd.Timedelta(minutes=5 * i),
            "open": c - 2.0,
            "high": c + 5.0,
            "low": c - 5.0,
            "close": c,
            "volume": 0,
        }
        for i, c in enumerate(closes)
    ])


def _orb_instruments(exp_date: date):
    return [
        {
            "name": "NIFTY",
            "instrument_type": "PE",
            "strike": 25750.0,
            "expiry": exp_date,
            "tradingsymbol": "NIFTY26DEC25750PE",
            "lot_size": 65,
        },
        {
            "name": "NIFTY",
            "instrument_type": "CE",
            "strike": 25850.0,
            "expiry": exp_date,
            "tradingsymbol": "NIFTY26DEC25850CE",
            "lot_size": 65,
        },
    ]


# ----------------------------------------------------------------- event calendar


def test_event_calendar_recognises_builtin_and_custom_dates(tmp_path):
    extra = tmp_path / "events.json"
    extra.write_text('{"events": [{"date": "2026-11-18", "name": "Custom test day"}]}', encoding="utf-8")

    assert "Budget" in event_day_name(date(2026, 2, 1), extra_file=extra)
    assert "election" in event_day_name(date(2024, 6, 4), extra_file=extra).lower()
    assert "RBI MPC" in event_day_name(date(2026, 12, 4), extra_file=extra)
    assert event_day_name(datetime(2026, 11, 18, 10, 0), extra_file=extra) == "Custom test day"
    assert event_day_name(date(2026, 11, 19), extra_file=extra) is None


def test_event_calendar_ignores_corrupt_custom_file(tmp_path):
    bad = tmp_path / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")

    assert "RBI MPC" in event_day_name(date(2026, 12, 4), extra_file=bad)
    assert event_day_name(date(2026, 11, 19), extra_file=bad) is None


# ----------------------------------------------------------------- StrangleDesk


def test_strangle_desk_skips_new_entry_on_event_day_and_caches(tmp_path):
    om = MagicMock()
    om.mode = "PAPER"
    notifier = MagicMock()
    kite = MagicMock()
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "strangle.json", notifier=notifier)

    with patch.object(strangle_mod, "datetime") as mock_dt:
        mock_dt.now.return_value = datetime(2026, 12, 4, 10, 0)
        res1 = desk.run_session(enforce_regime=False, kite=kite, execute_once=True, ignore_holidays=True)
        res2 = desk.run_session(enforce_regime=False, kite=kite, execute_once=True, ignore_holidays=True)

    assert res1["status"] == "SKIPPED_EVENT_DAY"
    assert "RBI MPC" in res1["event_name"]
    assert res2["status"] == "SKIPPED_EVENT_DAY"
    om.sell.assert_not_called()
    assert notifier.send_message.call_count == 1


def test_strangle_desk_manages_existing_open_position_on_event_day(tmp_path):
    state_file = tmp_path / "strangle_live.json"
    om = MagicMock()
    om.mode = "LIVE"
    om.buy_to_cover.return_value = {"order_id": "EXIT1", "status": "COMPLETE"}
    om.get_order_status.return_value = {"status": "COMPLETE", "filled_quantity": 65, "average_price": 10.0}
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [
            {"exchange": "NFO", "tradingsymbol": "NIFTY26DEC0824200CE", "quantity": -65, "average_price": 40.0, "last_price": 10.0},
            {"exchange": "NFO", "tradingsymbol": "NIFTY26DEC0823700PE", "quantity": -65, "average_price": 40.0, "last_price": 10.0},
        ]
    }
    kite.instruments.return_value = [
        {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "NIFTY26DEC0824200CE", "expiry": "2026-12-08", "strike": 24200, "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "PE", "tradingsymbol": "NIFTY26DEC0823700PE", "expiry": "2026-12-08", "strike": 23700, "lot_size": 65},
    ]
    kite.ltp.return_value = {
        "NFO:NIFTY26DEC0824200CE": {"last_price": 10.0},
        "NFO:NIFTY26DEC0823700PE": {"last_price": 10.0},
    }
    desk = StrangleDesk(order_manager=om, state_file=state_file)

    with patch.object(strangle_mod, "datetime") as mock_dt:
        mock_dt.now.return_value = datetime(2026, 12, 4, 15, 16)
        res = desk.run_session(enforce_regime=False, kite=kite, execute_once=True, ignore_holidays=True)

    assert res["status"] == "COMPLETED"
    om.sell.assert_not_called()
    assert om.buy_to_cover.call_count == 2


# --------------------------------------------------------------- DirectionalOrbDesk


def test_orb_desk_skips_new_entry_on_event_day_and_allows_when_disabled(tmp_path):
    event_day = date(2026, 12, 4)
    exp_date = date(2026, 12, 8)
    kite = MagicMock()
    kite.historical_data.return_value = _orb_bars(event_day).to_dict("records")
    kite.ltp.return_value = {"NFO:NIFTY26DEC25750PE": {"last_price": 60.0}}
    notifier = MagicMock()

    desk = DirectionalOrbDesk(
        order_manager=OrderManager(mode="PAPER"),
        state_file=tmp_path / "orb.json",
        notifier=notifier,
    )
    now_dt = datetime.combine(event_day, time(9, 51))
    s1 = desk.step(kite=kite, instruments=_orb_instruments(exp_date), lots=1, min_adx=0.0,
                   use_rsi_filter=False, enforce_regime=False, now_dt=now_dt)
    s2 = desk.step(kite=kite, instruments=_orb_instruments(exp_date), lots=1, min_adx=0.0,
                   use_rsi_filter=False, enforce_regime=False, now_dt=datetime.combine(event_day, time(10, 0)))

    assert s1 == "SKIPPED_EVENT_DAY"
    assert s2 == "SKIPPED_EVENT_DAY"
    assert notifier.send_message.call_count == 1
    kite.historical_data.assert_not_called()

    # Overriding with skip_event_days=False still works once a fresh IDLE state is active
    desk2 = DirectionalOrbDesk(order_manager=OrderManager(mode="PAPER"), state_file=tmp_path / "orb2.json")
    s3 = desk2.step(kite=kite, instruments=_orb_instruments(exp_date), lots=1, min_adx=0.0,
                    use_rsi_filter=False, enforce_regime=False, skip_event_days=False, now_dt=now_dt)
    assert s3 == "OPEN"


def test_orb_desk_still_exits_open_position_on_event_day(tmp_path):
    event_day = date(2026, 12, 4)
    state_file = tmp_path / "orb_open.json"
    om = OrderManager(mode="PAPER")
    desk = DirectionalOrbDesk(order_manager=om, state_file=state_file)
    desk.state.update({
        "date": event_day.isoformat(),
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC25750PE",
        "direction": "BULL",
        "opt_type": "PE",
        "quantity": 65,
        "entry_price": 60.0,
    })
    desk.save_state()

    kite = MagicMock()
    kite.ltp.return_value = {"NFO:NIFTY26DEC25750PE": {"last_price": 30.0}}
    status = desk.step(kite=kite, instruments=[], now_dt=datetime.combine(event_day, time(15, 15)))
    assert status == "CLOSED"
    assert desk.state["exit_reason"] == "EOD_CUTOFF"


def test_orb_desk_entry_pending_adopts_broker_short_on_event_day(tmp_path):
    event_day = date(2026, 12, 4)
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [{"tradingsymbol": "NIFTY26DEC25750PE", "quantity": -65, "average_price": 62.0}]
    }
    kite.ltp.return_value = {"NFO:NIFTY26DEC25750PE": {"last_price": 55.0}}

    om = OrderManager(mode="LIVE", kite=kite)
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "orb_pending.json")
    desk.state.update({
        "date": event_day.isoformat(),
        "status": "ENTRY_PENDING",
        "symbol": "NFO:NIFTY26DEC25750PE",
        "direction": "BULL",
        "opt_type": "PE",
        "quantity": 65,
        "entry_price": 60.0,
    })
    desk.save_state()

    status = desk.step(kite=kite, instruments=[], now_dt=datetime.combine(event_day, time(11, 0)))
    assert status == "OPEN"
    assert desk.state["quantity"] == 65
    assert desk.state["entry_price"] == 62.0


def test_run_strategy_cli_forwards_skip_event_days_flag(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import run_strategy

    captured = []

    class FakeDesk:
        def __init__(self, **kwargs):
            self.state_file = tmp_path / "strangle.json"

        def run_scheduler(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(run_strategy, "load_config", lambda: SimpleNamespace(telegram_bot_token="", telegram_chat_id=""))
    monkeypatch.setattr(run_strategy, "get_kite_client", lambda **kw: None)
    monkeypatch.setattr(run_strategy, "TelegramNotifier", lambda **kw: None)
    monkeypatch.setattr(run_strategy, "OrderManager", lambda **kw: MagicMock(mode="PAPER"))
    monkeypatch.setattr(run_strategy, "setup_logging", lambda **kw: None)
    monkeypatch.setattr(run_strategy, "StrangleDesk", FakeDesk)

    assert run_strategy.run_strategy_cli(["--paper", "--no-regime-filter", "--log-dir", str(tmp_path)]) == 0
    assert run_strategy.run_strategy_cli(["--paper", "--no-regime-filter", "--no-skip-event-days", "--log-dir", str(tmp_path)]) == 0
    assert captured[0].get("skip_event_days", True) is True
    assert captured[1]["skip_event_days"] is False
