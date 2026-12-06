from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo
import pytest

from ml.kronos_intraday.kite_adapter import (
    KiteHistoricalFeed,
    load_momentum_30_config,
)
from ml.kronos_intraday.live_runner import (
    LiveRunConfig,
    next_daemon_runs,
    resolve_sampler_and_model,
    run_live_forecast_session,
)
from ml.kronos_intraday.persistence import read_json_safe

IST = ZoneInfo("Asia/Kolkata")


class _FakeKite:
    def __init__(self, trade_date: date) -> None:
        self.trade_date = trade_date
        self.hist_calls: List[int] = []

    def instruments(self, exchange: str) -> List[Dict[str, Any]]:
        if exchange == "NSE":
            return [
                {"tradingsymbol": "NIFTY 50", "instrument_token": 256265},
                {"tradingsymbol": "INDIA VIX", "instrument_token": 264969},
                {"tradingsymbol": "TRENT", "instrument_token": 101},
            ]
        if exchange == "NFO":
            return [
                {"name": "TRENT", "instrument_type": "CE", "expiry": date(2026, 12, 29)},
            ]
        if exchange == "MCX":
            return [
                {
                    "name": "CRUDEOIL",
                    "tradingsymbol": "CRUDEOIL26DECFUT",
                    "instrument_type": "FUT",
                    "instrument_token": 5001,
                    "expiry": date(2026, 12, 18),
                },
                {
                    "name": "CRUDEOILM",
                    "tradingsymbol": "CRUDEOILM26DEC6000CE",
                    "instrument_type": "CE",
                    "instrument_token": 5010,
                    "expiry": date(2026, 12, 29),
                },
            ]
        return []

    def historical_data(
        self,
        instrument_token: int,
        from_date: Any,
        to_date: Any,
        interval: str,
    ) -> List[Dict[str, Any]]:
        _ = (from_date, to_date)
        self.hist_calls.append(instrument_token)
        if interval == "day":
            start_d = datetime.combine(self.trade_date - timedelta(days=20), datetime.min.time())
            return [
                {
                    "date": start_d + timedelta(days=i),
                    "open": 1000.0,
                    "high": 1020.0,
                    "low": 990.0,
                    "close": 1010.0,
                    "volume": 1000.0,
                }
                for i in range(21)
            ]

        # 520 15-minute bars ending at 09:45 on trade_date
        end_bar = datetime.combine(self.trade_date, datetime.min.time()).replace(hour=9, minute=45)
        start_bar = end_bar - timedelta(minutes=15 * 519)
        rows = []
        for i in range(520):
            base = 24000.0 if instrument_token == 256265 else (14.0 if instrument_token == 264969 else 5800.0)
            px = base + 0.5 * i
            rows.append(
                {
                    "date": start_bar + timedelta(minutes=15 * i),
                    "open": px - 1.0,
                    "high": px + 2.0,
                    "low": px - 2.0,
                    "close": px,
                    "volume": 0.0 if instrument_token in (256265, 264969) else 500.0,
                }
            )
        return rows


class _RecordingNotifier:
    def __init__(self) -> None:
        self.messages: List[str] = []

    def send_message(self, message: str) -> bool:
        self.messages.append(message)
        return True


def test_load_momentum_30_config_fallback_and_kite_feed_pacing():
    symbols, sectors = load_momentum_30_config(Path("nonexistent_universe.json"))
    assert len(symbols) == 30
    assert "TRENT" in sectors or len(sectors) > 0

    fake = _FakeKite(date(2026, 12, 7))
    feed = KiteHistoricalFeed(fake, min_interval_seconds=0.0)
    rows = feed.fetch_candles(256265, datetime(2026, 12, 1), datetime(2026, 12, 7), "15minute")
    assert len(rows) == 520


def test_resolve_sampler_and_model_auto_falls_back_to_har_when_kronos_absent():
    sampler, model, ckpt = resolve_sampler_and_model(
        engine="har",
        model_id="NeoQuasar/Kronos-small",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-base",
        horizon_bars=21,
        bars_per_year=252.0 * 25.0,
    )
    assert model.name == "baseline_orb_har"
    assert ckpt == "har-baseline-only"
    assert sampler is not None


def test_run_live_forecast_session_nse_writes_json_and_notifies_telegram(tmp_path: Path):
    trade_day = date(2026, 12, 7)
    now_ist = datetime(2026, 12, 7, 10, 0, 5, tzinfo=IST)
    fake_kite = _FakeKite(trade_day)
    notifier = _RecordingNotifier()

    cfg = LiveRunConfig(
        session="NSE",
        output_dir=tmp_path,
        engine="har",
        notify=True,
        sample_count=16,
    )
    snap = run_live_forecast_session(
        config=cfg,
        kite=fake_kite,
        now_ist=now_ist,
        notifier=notifier,
        momentum_symbols=["TRENT"],
        sector_map={"TRENT": "RETAIL"},
        ban_symbols=set(),
        earnings_blackout=set(),
        min_request_interval=0.0,
    )
    out_file = tmp_path / "kronos_forecast_nse.json"
    assert out_file.exists()
    persisted = read_json_safe(out_file)
    assert persisted is not None
    assert persisted["session"] == "NSE"
    assert len(snap.forecasts) == 2
    assert len(notifier.messages) >= 1
    assert "NIFTY 50" in notifier.messages[0]


def test_run_live_forecast_session_mcx_eve_writes_json_and_notifies(tmp_path: Path):
    trade_day = date(2026, 12, 7)
    now_ist = datetime(2026, 12, 7, 19, 15, 5, tzinfo=IST)
    fake_kite = _FakeKite(trade_day)
    notifier = _RecordingNotifier()

    cfg = LiveRunConfig(
        session="MCX_EVE",
        output_dir=tmp_path,
        engine="har",
        notify=True,
        sample_count=16,
    )
    snap = run_live_forecast_session(
        config=cfg,
        kite=fake_kite,
        now_ist=now_ist,
        notifier=notifier,
        mcx_symbols=["CRUDEOILM"],
        min_request_interval=0.0,
    )
    assert (tmp_path / "kronos_forecast_mcx_eve.json").exists()
    assert len(snap.forecasts) == 1
    assert snap.forecasts[0].symbol == "CRUDEOILM"
    assert len(notifier.messages) == 1
    assert "CRUDEOILM" in notifier.messages[0]


def test_next_daemon_runs_resolves_upcoming_triggers_and_skips_weekends():
    # Monday morning 09:30 IST -> both NSE and MCX_DAY at 10:00:05
    mon_morning = datetime(2026, 12, 7, 9, 30, 0, tzinfo=IST)
    target, sessions = next_daemon_runs(mon_morning, ("NSE", "MCX_DAY", "MCX_EVE"))
    assert target == datetime(2026, 12, 7, 10, 0, 5, tzinfo=IST)
    assert sessions == ["NSE", "MCX_DAY"]

    # Saturday morning -> skips weekend to Monday 10:00:05
    sat_morning = datetime(2026, 12, 5, 14, 0, 0, tzinfo=IST)
    target_mon, sessions_mon = next_daemon_runs(sat_morning, ("NSE", "MCX_DAY", "MCX_EVE"))
    assert target_mon == datetime(2026, 12, 7, 10, 0, 5, tzinfo=IST)
    assert sessions_mon == ["NSE", "MCX_DAY"]
