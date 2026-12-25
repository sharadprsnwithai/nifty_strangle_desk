import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from scripts.run_mcx_goldm_5pm_buyer_desk import build_parser, main, run_loop


def test_cli_defaults_match_approved_goldm_5pm_spec() -> None:
    ns = build_parser().parse_args([])
    assert ns.live is False
    assert ns.lots == 2
    assert ns.tp_pct == 0.10
    assert ns.option_sl_pct == 0.0
    assert ns.max_trades == 2
    assert ns.entry_start == "16:30"
    assert ns.entry_end == "21:30"
    assert ns.exit_time == "23:00"
    assert ns.poll == 5
    assert ns.idle_poll == 60
    assert ns.reconcile_sec == 60
    assert ns.dte_min == 3
    assert ns.dte_max == 45
    assert ns.max_spread_pct == 0.04
    assert ns.telegram is True
    assert ns.state_file == "data/mcx_goldm_5pm_buyer_state.json"


def test_cli_once_refuses_live_and_supports_paper_with_dedicated_slices(tmp_path: Path) -> None:
    assert main(["--live", "--once", "--log-dir", str(tmp_path), "--state-file", str(tmp_path / "s.json")]) == 2

    fake_desk = MagicMock()
    fake_desk.step.return_value = {"action": "IDLE"}
    with patch("scripts.run_mcx_goldm_5pm_buyer_desk.load_config"), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.get_kite_client", return_value=MagicMock()), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.OrderManager") as om_cls, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.McxGoldm5pmBuyerDesk", return_value=fake_desk) as desk_cls:
        rc = main(
            ["--paper", "--once", "--no-telegram", "--log-dir", str(tmp_path), "--state-file", str(tmp_path / "state.json")]
        )
    assert rc == 0
    assert om_cls.call_args.kwargs["mode"] == "PAPER"
    assert om_cls.call_args.kwargs["product"] == "NRML"
    assert om_cls.call_args.kwargs["kite"] is None
    assert om_cls.call_args.kwargs["slice_state_file"] == tmp_path / "mcx_goldm_5pm_buyer_sliced_orders.json"
    assert desk_cls.call_args.kwargs["notifier"] is None
    fake_desk.step.assert_called_once_with(dry_run=False)


def test_run_loop_isolates_exceptions_and_quiets_routine_steps(caplog: Any) -> None:
    caplog.set_level(logging.DEBUG, logger="strategy.mcx_goldm_5pm_buyer.cli")
    fake_desk = MagicMock()
    fake_desk.step.side_effect = [
        {"action": "SESSION_CLOSED", "reason": "Closed"},
        RuntimeError("transient"),
        {"action": "SKIPPED_LIQUIDITY", "reason": "wide spread"},
        {"action": "ENTERED", "opt_tsym": "MCX:GOLDM27JAN130000CE"},
    ]
    sleeps: list[float] = []
    run_loop(fake_desk, mode="PAPER", poll_seconds=5, sleep_fn=sleeps.append, max_steps=4)

    assert fake_desk.step.call_count == 4
    assert sleeps == [5, 5, 5]
    assert any("SESSION_CLOSED" in r.message and r.levelno == logging.DEBUG for r in caplog.records)
    assert any("Unhandled error" in r.message and r.levelno == logging.ERROR for r in caplog.records)
    assert any("SKIPPED_LIQUIDITY" in r.message and r.levelno == logging.WARNING for r in caplog.records)
    assert any("ENTERED" in r.message and r.levelno == logging.INFO for r in caplog.records)


def test_run_loop_and_main_propagate_and_handle_keyboard_interrupt(tmp_path: Path) -> None:
    fake_desk = MagicMock()
    fake_desk.step.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run_loop(fake_desk, mode="PAPER", poll_seconds=5, sleep_fn=lambda _: None)

    with patch("scripts.run_mcx_goldm_5pm_buyer_desk.load_config"), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.get_kite_client", return_value=MagicMock()), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.OrderManager"), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.McxGoldm5pmBuyerDesk", return_value=fake_desk):
        rc = main(["--paper", "--no-telegram", "--log-dir", str(tmp_path), "--state-file", str(tmp_path / "state.json")])
    assert rc == 0


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--lots", "0"],
        ["--poll", "0"],
        ["--idle-poll", "0"],
        ["--max-trades", "0"],
        ["--tp-pct", "-0.01"],
        ["--option-sl-pct", "-0.01"],
        ["--option-sl-pct", "1.0"],
        ["--dte-min", "-1"],
        ["--dte-min", "10", "--dte-max", "5"],
        ["--max-spread-pct", "-0.01"],
        ["--min-oi", "-1"],
        ["--reconcile-sec", "0"],
        ["--entry-start", "bad"],
        ["--entry-end", "25:00"],
        ["--exit-time", "99:99"],
    ],
)
def test_cli_rejects_invalid_flag_bounds(bad_args: list[str], tmp_path: Path) -> None:
    with patch(
        "scripts.run_mcx_goldm_5pm_buyer_desk.load_config",
        side_effect=AssertionError("validation must reject before load_config"),
    ), pytest.raises(SystemExit) as exc_info:
        main([*bad_args, "--log-dir", str(tmp_path), "--state-file", str(tmp_path / "s.json")])
    assert exc_info.value.code == 2


def test_cli_dry_run_refuses_live_and_is_read_only_in_paper(tmp_path: Path) -> None:
    assert main(["--live", "--dry-run", "--log-dir", str(tmp_path), "--state-file", str(tmp_path / "s.json")]) == 2

    state_file = tmp_path / "dry_state.json"
    fake_kite = MagicMock()
    fake_desk = MagicMock()
    fake_desk.step.return_value = {"action": "DRY_RUN_SIGNAL"}
    with patch("scripts.run_mcx_goldm_5pm_buyer_desk.load_config") as cfg_fn, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.get_kite_client", return_value=fake_kite), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.TelegramNotifier") as tg_cls, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.OrderManager") as om_cls, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.McxGoldm5pmBuyerDesk", return_value=fake_desk):
        cfg_fn.return_value.telegram_bot_token = "tok"
        cfg_fn.return_value.telegram_chat_id = "cid"
        rc = main(["--paper", "--dry-run", "--log-dir", str(tmp_path), "--state-file", str(state_file)])
    assert rc == 0
    assert not state_file.exists()
    fake_desk.save_state.assert_not_called()
    tg_cls.assert_called_once_with(bot_token="tok", chat_id="cid")
    assert om_cls.call_args.kwargs["mode"] == "PAPER"
    assert om_cls.call_args.kwargs["product"] == "NRML"
    assert om_cls.call_args.kwargs["kite"] is None
    fake_desk.step.assert_called_once_with(dry_run=True)


def test_run_loop_uses_two_speed_idle_poll_outside_entry_window(tmp_path: Path) -> None:
    from datetime import datetime
    from types import SimpleNamespace
    from strategy.mcx_goldm_5pm_buyer.models import Mcx5pmBuyerConfig
    from strategy.mcx_goldm_5pm_buyer.signals import IST

    clock = [datetime(2026, 12, 24, 10, 0, 0, tzinfo=IST)]
    fake_desk = SimpleNamespace(
        config=Mcx5pmBuyerConfig(entry_start_ist="16:30", entry_end_ist="21:30"),
        now_fn=lambda: clock[0],
        _results=[
            {"action": "SESSION_CLOSED", "reason": "Closed"},
            {"action": "IDLE", "reason": "Outside entry window"},
            {"action": "IDLE", "reason": "No signal"},
            {"action": "HOLD", "opt_tsym": "MCX:GOLDM27JAN130000CE"},
            {"action": "IDLE", "reason": "Outside entry window"},
        ],
    )
    times = [
        datetime(2026, 12, 24, 8, 30, 0, tzinfo=IST),
        datetime(2026, 12, 24, 10, 0, 0, tzinfo=IST),
        datetime(2026, 12, 24, 17, 0, 0, tzinfo=IST),
        datetime(2026, 12, 24, 22, 0, 0, tzinfo=IST),
        datetime(2026, 12, 24, 22, 5, 0, tzinfo=IST),
    ]
    idx = [0]

    def _step() -> dict[str, Any]:
        i = idx[0]
        clock[0] = times[i]
        idx[0] += 1
        return fake_desk._results[i]

    fake_desk.step = _step
    sleeps: list[float] = []
    run_loop(fake_desk, mode="PAPER", poll_seconds=5, sleep_fn=sleeps.append, max_steps=5, idle_poll_seconds=60)
    assert sleeps == [60, 60, 5, 5]


def test_cli_wires_idle_poll_flag_into_config_and_run_loop(tmp_path: Path) -> None:
    fake_desk = MagicMock()
    with patch("scripts.run_mcx_goldm_5pm_buyer_desk.load_config"), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.get_kite_client", return_value=MagicMock()), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.OrderManager"), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.McxGoldm5pmBuyerDesk", return_value=fake_desk) as desk_cls, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.run_loop") as loop_fn:
        rc = main(
            ["--paper", "--no-telegram", "--idle-poll", "45", "--log-dir", str(tmp_path), "--state-file", str(tmp_path / "state.json")]
        )
    assert rc == 0
    assert desk_cls.call_args.kwargs["config"].idle_poll_interval_sec == 45
    assert loop_fn.call_args.kwargs["idle_poll_seconds"] == 45
