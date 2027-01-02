from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from config import KiteConfig
from scripts.run_nifty_180_buyer_desk import build_parser, config_from_args, main, run_loop

_IST = ZoneInfo("Asia/Kolkata")


def _dummy_kite_config() -> KiteConfig:
    return KiteConfig(
        api_key="test_api_key",
        api_secret="test_api_secret",
        user_id="TEST01",
        password="test_password",
        totp_key="JBSWY3DPEHPK3PXP",
        access_token="test_access_token",
        telegram_bot_token="tg_bot_token",
        telegram_chat_id="123456789",
    )


def test_cli_defaults_match_spec() -> None:
    ns = build_parser().parse_args([])
    assert ns.live is False
    assert ns.product == "MIS"
    assert ns.lots == 10
    assert ns.entry_threshold == 180.0
    assert ns.max_entry_price == 205.0
    assert ns.min_watch_price == 155.0
    assert ns.sl_points == 20.0
    assert ns.tp_points == 40.0
    assert ns.watch_time == "09:25"
    assert ns.entry_time == "09:30"
    assert ns.entry_grace_seconds == 300
    assert ns.exit_time == "09:50"
    assert ns.hold_minutes == 15
    assert ns.require_open_dir is True
    assert ns.max_open_ext_pct == 0.30
    assert ns.spot_momentum_minutes == 3
    assert ns.opp_decay_max_ratio == 0.97
    assert ns.be_trigger_points == 15.0
    assert ns.be_offset_points == 1.0
    assert ns.stall_exit_minutes == 8
    assert ns.stall_min_gain == 0.0
    assert ns.poll == 5
    assert ns.skip_dte0 is False
    assert ns.vix_min == 0.0
    assert ns.vix_max == 0.0
    assert ns.vix_ma_days == 0
    assert ns.skip_event_days is False
    assert ns.telegram_enabled is True

    cfg = config_from_args(ns)
    assert cfg.mode == "PAPER"
    assert cfg.product == "MIS"
    assert cfg.lots == 10
    assert cfg.entry_threshold == 180.0
    assert cfg.max_entry_price == 205.0
    assert cfg.min_watch_price == 155.0
    assert cfg.sl_points == 20.0
    assert cfg.tp_points == 40.0
    assert cfg.watch_time == time(9, 25)
    assert cfg.entry_time == time(9, 30)
    assert cfg.entry_grace_seconds == 300
    assert cfg.exit_time == time(9, 50)
    assert cfg.hold_minutes == 15
    assert cfg.require_open_dir is True
    assert cfg.max_open_ext_pct == 0.30
    assert cfg.spot_momentum_minutes == 3
    assert cfg.opp_decay_max_ratio == 0.97
    assert cfg.be_trigger_points == 15.0
    assert cfg.be_offset_points == 1.0
    assert cfg.stall_exit_minutes == 8
    assert cfg.stall_min_gain == 0.0
    assert cfg.poll_seconds == 5
    assert cfg.skip_dte0 is False
    assert cfg.vix_min_level == 0.0
    assert cfg.vix_max_level == 0.0
    assert cfg.vix_ma_days == 0
    assert cfg.skip_event_days is False
    assert cfg.telegram_enabled is True

    cfg_legacy = config_from_args(
        build_parser().parse_args(
            [
                "--entry-grace-seconds",
                "60",
                "--exit-time",
                "09:45",
                "--hold-minutes",
                "0",
                "--no-require-open-dir",
                "--be-trigger-points",
                "0",
            ]
        )
    )
    assert cfg_legacy.entry_grace_seconds == 60
    assert cfg_legacy.exit_time == time(9, 45)
    assert cfg_legacy.hold_minutes == 0
    assert cfg_legacy.require_open_dir is False
    assert cfg_legacy.be_trigger_points == 0.0


@pytest.mark.parametrize(
    "argv",
    [
        ["--lots", "0"],
        ["--sl-points", "0"],
        ["--tp-points", "0"],
        ["--entry-threshold", "0"],
        ["--max-entry-price", "170"],
        ["--watch-time", "invalid"],
        ["--entry-time", "25:99"],
        ["--exit-time", "09:29"],
        ["--watch-time", "09:30", "--entry-time", "09:30"],
        ["--poll", "0"],
        ["--entry-grace-seconds", "4"],
        ["--hold-minutes", "-1"],
        ["--be-trigger-points", "-1"],
        ["--vix-min", "-1"],
        ["--vix-min", "18", "--vix-max", "15"],
        ["--vix-max", "-1"],
        ["--vix-ma-days", "-1"],
        ["--min-watch-price", "-1"],
        ["--min-watch-price", "185"],
        ["--max-open-ext-pct", "-0.1"],
        ["--spot-momentum-minutes", "-1"],
        ["--opp-decay-max-ratio", "-0.1"],
        ["--stall-exit-minutes", "-1"],
        ["--live", "--paper"],
    ],
)
def test_cli_bounds_and_validation_errors(argv: List[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    assert exc_info.value.code == 2


def test_cli_live_once_refused_without_initializing_kite_or_order_manager(tmp_path: Path) -> None:
    with (
        patch("scripts.run_nifty_180_buyer_desk.setup_logging"),
        patch("scripts.run_nifty_180_buyer_desk.load_config") as mock_cfg,
        patch("scripts.run_nifty_180_buyer_desk.get_kite_client") as mock_kite,
        patch("scripts.run_nifty_180_buyer_desk.OrderManager") as mock_om,
        patch("scripts.run_nifty_180_buyer_desk.Nifty180BuyerDesk") as mock_desk,
    ):
        rc = main(["--live", "--once", "--log-dir", str(tmp_path / "logs")])

    assert rc == 2
    mock_cfg.assert_not_called()
    mock_kite.assert_not_called()
    mock_om.assert_not_called()
    mock_desk.assert_not_called()


def test_cli_once_paper_calls_get_kite_client_and_desk_run_once(tmp_path: Path) -> None:
    fake_kite = MagicMock()
    fake_om = MagicMock()
    fake_desk = MagicMock()
    fake_desk.run_once.return_value = {"action": "WAIT_WATCH_TIME", "status": "IDLE"}
    state_path = tmp_path / "paper_state.json"

    with (
        patch("scripts.run_nifty_180_buyer_desk.setup_logging"),
        patch("scripts.run_nifty_180_buyer_desk.load_config", return_value=_dummy_kite_config()),
        patch("scripts.run_nifty_180_buyer_desk.get_kite_client", return_value=fake_kite) as mock_kite_fn,
        patch("scripts.run_nifty_180_buyer_desk.OrderManager", return_value=fake_om) as mock_om_cls,
        patch("scripts.run_nifty_180_buyer_desk.TelegramNotifier") as mock_tg_cls,
        patch("scripts.run_nifty_180_buyer_desk.Nifty180BuyerDesk", return_value=fake_desk) as mock_desk_cls,
    ):
        rc = main(["--once", "--state-file", str(state_path), "--log-dir", str(tmp_path / "logs")])

    assert rc == 0
    mock_kite_fn.assert_called_once_with(
        config=None,
        check_market_hours=True,
        ignore_holidays=False,
    )
    mock_om_cls.assert_called_once()
    om_kwargs = mock_om_cls.call_args.kwargs
    assert om_kwargs["mode"] == "PAPER"
    assert om_kwargs["kite"] is None
    assert om_kwargs["product"] == "MIS"
    mock_tg_cls.assert_called_once_with(bot_token="tg_bot_token", chat_id="123456789")
    mock_desk_cls.assert_called_once()
    assert mock_desk_cls.call_args.kwargs["notifier"] is mock_tg_cls.return_value
    fake_desk.run_once.assert_called_once_with()


def test_cli_no_telegram_sets_notifier_none_and_disables_flag(tmp_path: Path) -> None:
    fake_kite = MagicMock()
    fake_om = MagicMock()
    fake_desk = MagicMock()
    fake_desk.run_once.return_value = {"action": "IDLE"}

    ns = build_parser().parse_args(["--no-telegram"])
    assert ns.telegram_enabled is False
    cfg = config_from_args(ns)
    assert cfg.telegram_enabled is False

    with (
        patch("scripts.run_nifty_180_buyer_desk.setup_logging"),
        patch("scripts.run_nifty_180_buyer_desk.load_config", return_value=_dummy_kite_config()),
        patch("scripts.run_nifty_180_buyer_desk.get_kite_client", return_value=fake_kite),
        patch("scripts.run_nifty_180_buyer_desk.OrderManager", return_value=fake_om),
        patch("scripts.run_nifty_180_buyer_desk.TelegramNotifier") as mock_tg_cls,
        patch("scripts.run_nifty_180_buyer_desk.Nifty180BuyerDesk", return_value=fake_desk) as mock_desk_cls,
    ):
        rc = main(["--once", "--no-telegram", "--log-dir", str(tmp_path / "logs")])

    assert rc == 0
    mock_tg_cls.assert_not_called()
    assert mock_desk_cls.call_args.kwargs["notifier"] is None
    assert mock_desk_cls.call_args.kwargs["config"].telegram_enabled is False


def test_cli_daemon_0800_warmup_and_keyboard_interrupt(tmp_path: Path) -> None:
    fake_kite = MagicMock()
    refreshed_kite = MagicMock()
    fake_om = MagicMock()
    fake_desk = MagicMock()
    fake_desk.config = config_from_args(build_parser().parse_args(["--live", "--state-file", str(tmp_path / "live.json")]))
    fake_desk.kite = fake_kite
    fake_desk.order_manager = fake_om
    fake_desk.step.side_effect = [
        {"action": "MARKET_CLOSED", "status": "IDLE"},
        {"action": "MARKET_CLOSED", "status": "IDLE"},
        KeyboardInterrupt(),
    ]

    # 08:05 IST on a trading weekday (Wednesday 2026-12-23) -> warmup once before 09:15
    times = [
        datetime(2026, 12, 23, 8, 5, tzinfo=_IST),
        datetime(2026, 12, 23, 8, 10, tzinfo=_IST),
        datetime(2026, 12, 23, 8, 15, tzinfo=_IST),
    ]
    refresher = MagicMock(return_value=refreshed_kite)
    sleeps: List[float] = []

    with (
        patch("scripts.run_nifty_180_buyer_desk.is_trading_holiday", return_value=(False, None)),
        pytest.raises(KeyboardInterrupt),
    ):
        run_loop(
            desk=fake_desk,
            poll_seconds=5,
            ignore_holidays=False,
            session_refresher=refresher,
            now_fn=lambda: times.pop(0),
            sleep_fn=sleeps.append,
        )

    refresher.assert_called_once_with(fake_kite)
    assert fake_desk.kite is refreshed_kite
    assert fake_om.kite is refreshed_kite
    assert sleeps == [5.0, 5.0]


def test_cli_main_handles_keyboard_interrupt_cleanly(tmp_path: Path) -> None:
    fake_kite = MagicMock()
    fake_om = MagicMock()
    fake_desk = MagicMock()

    with (
        patch("scripts.run_nifty_180_buyer_desk.setup_logging"),
        patch("scripts.run_nifty_180_buyer_desk.load_config", return_value=_dummy_kite_config()),
        patch("scripts.run_nifty_180_buyer_desk.get_kite_client", return_value=fake_kite),
        patch("scripts.run_nifty_180_buyer_desk.OrderManager", return_value=fake_om),
        patch("scripts.run_nifty_180_buyer_desk.TelegramNotifier"),
        patch("scripts.run_nifty_180_buyer_desk.Nifty180BuyerDesk", return_value=fake_desk),
        patch("scripts.run_nifty_180_buyer_desk.run_loop", side_effect=KeyboardInterrupt()),
    ):
        rc = main(["--log-dir", str(tmp_path / "logs")])

    assert rc == 0


def test_run_loop_token_recovery_refresh_failure_alert_and_holiday_warmup_skip(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from kiteconnect.exceptions import TokenException
    from scripts.run_nifty_180_buyer_desk import _maybe_warmup_session

    # 1. _maybe_warmup_session skips market holiday unless ignore_holidays=True
    fake_desk_w = MagicMock()
    fake_desk_w.config = config_from_args(build_parser().parse_args(["--live", "--state-file", str(tmp_path / "w.json")]))
    fake_desk_w.kite = MagicMock()
    fake_desk_w.order_manager = MagicMock()
    refresher_w = MagicMock(return_value=MagicMock())
    xmas_0815 = datetime(2026, 12, 25, 8, 15, tzinfo=_IST)

    with patch("scripts.run_nifty_180_buyer_desk.is_trading_holiday", return_value=(True, "Christmas")):
        res_skip = _maybe_warmup_session(fake_desk_w, xmas_0815, None, False, refresher_w)
        assert res_skip is None
        refresher_w.assert_not_called()

        res_force = _maybe_warmup_session(fake_desk_w, xmas_0815, None, True, refresher_w)
        assert res_force == xmas_0815.date()
        refresher_w.assert_called_once()

    # 2. run_loop recovers from TokenException by refreshing & rebinding kite + order_manager.kite
    stale_kite = MagicMock()
    fresh_kite = MagicMock()
    fake_om = MagicMock()
    fake_notifier = MagicMock()
    fake_desk = MagicMock()
    fake_desk.config = config_from_args(build_parser().parse_args(["--live", "--state-file", str(tmp_path / "rl.json")]))
    fake_desk.kite = stale_kite
    fake_desk.order_manager = fake_om
    fake_desk.notifier = fake_notifier
    fake_desk.step.side_effect = [
        TokenException("expired"),
        {"action": "HOLD", "status": "OPEN"},
    ]
    refresher_ok = MagicMock(return_value=fresh_kite)
    run_loop(
        desk=fake_desk,
        poll_seconds=1,
        ignore_holidays=True,
        session_refresher=refresher_ok,
        now_fn=lambda: datetime(2026, 12, 24, 9, 32, tzinfo=_IST),
        sleep_fn=lambda _s: None,
        max_steps=2,
    )
    refresher_ok.assert_called_once_with(stale_kite)
    assert fake_desk.kite is fresh_kite
    assert fake_om.kite is fresh_kite
    fake_notifier.send_message.assert_not_called()

    # 3. run_loop emits Telegram error alert when session_refresher fails, and logs warning if Telegram fails
    fake_notifier_fail = MagicMock()
    fake_notifier_fail.send_message.side_effect = RuntimeError("tg timeout")
    fake_desk_fail = MagicMock()
    fake_desk_fail.config = config_from_args(build_parser().parse_args(["--live", "--state-file", str(tmp_path / "rl2.json")]))
    fake_desk_fail.kite = stale_kite
    fake_desk_fail.order_manager = MagicMock()
    fake_desk_fail.notifier = fake_notifier_fail
    fake_desk_fail.step.side_effect = TokenException("expired")

    caplog.clear()
    with caplog.at_level("WARNING"):
        run_loop(
            desk=fake_desk_fail,
            poll_seconds=1,
            ignore_holidays=True,
            session_refresher=MagicMock(side_effect=RuntimeError("totp error")),
            now_fn=lambda: datetime(2026, 12, 24, 9, 32, tzinfo=_IST),
            sleep_fn=lambda _s: None,
            max_steps=1,
        )
    fake_notifier_fail.send_message.assert_called_once()
    sent_html = fake_notifier_fail.send_message.call_args.args[0]
    assert "Session refresh failed" in sent_html and "totp error" in sent_html
    assert any("tg timeout" in rec.message for rec in caplog.records)
