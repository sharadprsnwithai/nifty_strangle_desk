"""Unit tests for the Sector ETF Rotation Desk."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import run_etf_rotation
from etf_rotation_desk import (
    DEFAULT_SECTOR_ETFS,
    EtfMomentumScore,
    JsonStateStore,
    RotationConfig,
    RotationState,
    aggregate_daily_to_weekly_closes,
    build_alert_actions,
    compute_rebalance_actions,
    format_rotation_report,
    format_telegram_alert,
    is_rebalance_due,
    run_rotation_check,
    select_top_picks,
)
from notifications.telegram import TelegramNotifier

_IST = timezone(timedelta(hours=5, minutes=30))


class _FakeFeed:
    def __init__(self, data: dict[str, list[float]]) -> None:
        self._data = data

    def get_weekly_closes(self, symbol: str, range_str: str = "6mo") -> list[float]:
        return self._data.get(symbol, [])


def test_default_config_liquid_universe_and_4w_rebalance() -> None:
    cfg = RotationConfig()
    assert "INFRABEES" not in DEFAULT_SECTOR_ETFS
    assert len(DEFAULT_SECTOR_ETFS) == 7
    assert cfg.rebalance_weeks == 4


def test_aggregate_daily_to_weekly_closes_collapses_same_week() -> None:
    # Two weeks: Mon-Fri (Nov 23-27, 2026) and Mon+Fri (Nov 30, Dec 4, 2026)
    dates = [
        datetime(2026, 11, 23, 15, 30, tzinfo=_IST),
        datetime(2026, 11, 27, 15, 30, tzinfo=_IST),
        datetime(2026, 11, 30, 15, 30, tzinfo=_IST),
        datetime(2026, 12, 4, 15, 30, tzinfo=_IST),
    ]
    ts = [int(d.timestamp()) for d in dates]
    closes: list[float | None] = [100.0, 105.0, 104.0, 107.39]
    assert aggregate_daily_to_weekly_closes(ts, closes) == [105.0, 107.39]


def test_rotation_state_lossless_round_trip() -> None:
    raw = {"last_rebalance_date": "2026-12-04", "active_picks": ["PSUBNKBEES", "ITBEES"], "custom_tag": 42}
    state = RotationState.from_dict(raw)
    assert state.to_dict() == raw


def test_select_top_picks_uses_hedge_when_negative() -> None:
    cfg = RotationConfig(top_n=2, hedge_symbol="GOLDBEES")
    scores = [
        EtfMomentumScore("PSUBNKBEES", 107.0, 92.0, 16.3),
        EtfMomentumScore("CPSEETF", 91.0, 95.0, -4.21),
    ]
    assert select_top_picks(scores, cfg) == ["PSUBNKBEES", "GOLDBEES"]


def test_json_state_store_atomic_round_trip(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    assert store.load().last_rebalance_date is None

    state = RotationState(last_rebalance_date="2026-12-04", active_picks=["PSUBNKBEES", "ITBEES"])
    store.save(state)
    loaded = store.load()
    assert loaded.last_rebalance_date == "2026-12-04"
    assert loaded.active_picks == ["PSUBNKBEES", "ITBEES"]


def test_run_rotation_check_and_alert_actions(tmp_path: Path) -> None:
    cfg = RotationConfig(universe=("AAA", "BBB", "CCC"), lookback_weeks=2, rebalance_weeks=4, top_n=2)
    feed = _FakeFeed({"AAA": [100.0, 105.0, 110.0], "BBB": [100.0, 102.0, 104.0], "CCC": [100.0, 99.0, 98.0]})
    store = JsonStateStore(tmp_path / "rot.json")

    scores, picks, due = run_rotation_check(cfg, feed, store, as_of=date(2026, 12, 4), apply_rebalance=True)
    assert due is True
    assert picks == ["AAA", "BBB"]
    assert [s.symbol for s in scores] == ["AAA", "BBB", "CCC"]

    assert is_rebalance_due(store.load(), cfg, date(2026, 12, 18)) is False
    assert is_rebalance_due(store.load(), cfg, date(2027, 1, 1)) is True

    # Non-rebalance week must not emit BUY/EXIT even if rankings changed
    buy_no, exit_no, hold_no = build_alert_actions(["BBB", "CCC"], picks, rebalance_due=False)
    assert buy_no == [] and exit_no == [] and hold_no == ["BBB", "CCC"]

    to_buy, to_exit, to_hold = compute_rebalance_actions(["BBB", "DDD"], picks)
    assert to_buy == ["AAA"] and to_exit == ["DDD"] and to_hold == ["BBB"]

    report = format_rotation_report(scores, picks, due, cfg)
    assert "AAA" in report and "GOLDBEES" not in report
    tg = format_telegram_alert(scores, to_buy, to_exit, to_hold, due, cfg)
    assert "<b>BUY:</b> AAA" in tg and "<b>EXIT:</b> DDD" in tg


class _FakeNotifier(TelegramNotifier):
    def __init__(self, *, enabled: bool = True, should_succeed: bool = True) -> None:
        super().__init__("tok" if enabled else None, "chat" if enabled else None)
        self._should_succeed = should_succeed
        self.messages: list[str] = []

    def send_message(self, message: str) -> bool:
        self.messages.append(message)
        return self._should_succeed if self.enabled else False


def test_run_once_logs_telegram_failures_and_success(tmp_path: Path) -> None:
    cfg = RotationConfig(
        universe=("AAA", "BBB"),
        lookback_weeks=1,
        rebalance_weeks=4,
        top_n=2,
        state_path=str(tmp_path / "state.json"),
    )
    feed = _FakeFeed({"AAA": [100.0, 110.0], "BBB": [100.0, 105.0]})
    store = JsonStateStore(cfg.state_path)

    disabled = _FakeNotifier(enabled=False)
    assert run_etf_rotation._run_once(False, True, config=cfg, feed=feed, store=store, notifier=disabled) is False
    assert disabled.messages == []

    failing = _FakeNotifier(enabled=True, should_succeed=False)
    assert run_etf_rotation._run_once(False, True, config=cfg, feed=feed, store=store, notifier=failing) is False
    assert len(failing.messages) == 1

    succeeding = _FakeNotifier(enabled=True, should_succeed=True)
    assert run_etf_rotation._run_once(True, True, config=cfg, feed=feed, store=store, notifier=succeeding) is True
    assert len(succeeding.messages) == 1
    assert store.load().active_picks == ["AAA", "BBB"]


def test_run_daemon_cycle_retries_on_exception_and_failed_delivery() -> None:
    attempts = 0

    def flaky_runner(*, apply_rebalance: bool, notify: bool) -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("Transient Yahoo timeout")
        if attempts == 2:
            return False
        return True

    assert (
        run_etf_rotation._run_daemon_cycle(max_attempts=3, retry_delay_seconds=0.0, runner=flaky_runner)
        is True
    )
    assert attempts == 3

    assert (
        run_etf_rotation._run_daemon_cycle(
            max_attempts=2,
            retry_delay_seconds=0.0,
            runner=lambda **_: False,
        )
        is False
    )


def test_seconds_until_next_sunday_ist() -> None:
    # Sunday Dec 6, 2026 at 19:30 IST -> 30 minutes until 20:00 IST
    before = datetime(2026, 12, 6, 19, 30, tzinfo=run_etf_rotation.IST)
    assert run_etf_rotation._seconds_until_next_sunday(20, now=before) == 1800.0

    # Sunday Dec 6, 2026 at 20:05 IST -> 7 days minus 5 minutes
    after = datetime(2026, 12, 6, 20, 5, tzinfo=run_etf_rotation.IST)
    assert run_etf_rotation._seconds_until_next_sunday(20, now=after) == (7 * 86400 - 300)


def test_main_creates_etf_rotation_log_file(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    with (
        patch("run_etf_rotation.load_dotenv"),
        patch("run_etf_rotation._run_once", return_value=True),
    ):
        rc = run_etf_rotation.main(["--log-dir", str(log_dir), "--log-level", "INFO"])
    assert rc == 0
    log_file = log_dir / "etf_rotation_desk.log"
    assert log_file.exists()
    assert "Logging configured at level INFO" in log_file.read_text(encoding="utf-8")
