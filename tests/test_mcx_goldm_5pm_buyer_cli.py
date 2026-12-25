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
    assert ns.reconcile_sec == 60
    assert ns.dte_min == 3
    assert ns.dte_max == 45
    assert ns.max_spread_pct == 0.04
    assert ns.telegram is True
    assert ns.state_file == "data/mcx_goldm_5pm_buyer_state.json"


def test_cli_once_refuses_live_and_supports_paper_with_dedicated_slices(tmp_path: Path) -> None:
    assert main(["--live", "--once", "--state-file", str(tmp_path / "s.json")]) == 2

    fake_desk = MagicMock()
    fake_desk.step.return_value = {"action": "IDLE"}
    with patch("scripts.run_mcx_goldm_5pm_buyer_desk.load_config"), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.get_kite_client", return_value=MagicMock()), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.OrderManager") as om_cls, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.McxGoldm5pmBuyerDesk", return_value=fake_desk) as desk_cls:
        rc = main(["--paper", "--once", "--no-telegram", "--state-file", str(tmp_path / "state.json")])
    assert rc == 0
    assert om_cls.call_args.kwargs["slice_state_file"] == tmp_path / "mcx_goldm_5pm_buyer_sliced_orders.json"
    assert desk_cls.call_args.kwargs["notifier"] is None
    fake_desk.step.assert_called_once()


def test_run_loop_isolates_exceptions_and_quiets_routine_steps(caplog: Any) -> None:
    caplog.set_level(logging.DEBUG, logger="strategy.mcx_goldm_5pm_buyer.cli")
    fake_desk = MagicMock()
    fake_desk.step.side_effect = [
        {"action": "SESSION_CLOSED", "reason": "Closed"},
        RuntimeError("transient"),
        {"action": "ENTERED", "opt_tsym": "MCX:GOLDM27JAN130000CE"},
    ]
    sleeps: list[float] = []
    run_loop(fake_desk, mode="PAPER", poll_seconds=5, sleep_fn=sleeps.append, max_steps=3)

    assert fake_desk.step.call_count == 3
    assert sleeps == [5, 5]
    assert any("SESSION_CLOSED" in r.message and r.levelno == logging.DEBUG for r in caplog.records)
    assert any("Unhandled error" in r.message and r.levelno == logging.ERROR for r in caplog.records)
    assert any("ENTERED" in r.message and r.levelno == logging.INFO for r in caplog.records)


@pytest.mark.parametrize("flag", ["--lots", "--poll", "--max-trades"])
def test_cli_rejects_non_positive_numeric_bounds(flag: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([flag, "0", "--state-file", str(tmp_path / "s.json")])
    assert exc_info.value.code == 2


def test_cli_dry_run_forwards_flag_and_wires_live_om_kite(tmp_path: Path) -> None:
    fake_kite = MagicMock()
    fake_desk = MagicMock()
    fake_desk.step.return_value = {"action": "DRY_RUN"}
    with patch("scripts.run_mcx_goldm_5pm_buyer_desk.load_config") as cfg_fn, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.get_kite_client", return_value=fake_kite), \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.TelegramNotifier") as tg_cls, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.OrderManager") as om_cls, \
         patch("scripts.run_mcx_goldm_5pm_buyer_desk.McxGoldm5pmBuyerDesk", return_value=fake_desk):
        cfg_fn.return_value.telegram_bot_token = "tok"
        cfg_fn.return_value.telegram_chat_id = "cid"
        rc = main(["--live", "--dry-run", "--state-file", str(tmp_path / "state.json")])
    assert rc == 0
    tg_cls.assert_called_once_with(bot_token="tok", chat_id="cid")
    assert om_cls.call_args.kwargs["kite"] is fake_kite
    fake_desk.step.assert_called_once_with(dry_run=True)
