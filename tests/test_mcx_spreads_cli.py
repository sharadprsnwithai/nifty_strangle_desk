import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from scripts.run_mcx_goldm_spread_desk import build_parser, main, run_loop


def test_cli_defaults_to_paper_goldm_2lots() -> None:
    ns = build_parser().parse_args([])
    assert ns.live is False
    assert ns.symbol == "GOLDM"
    assert ns.lots == 2
    assert ns.poll == 60
    assert ns.state_file == "data/mcx_goldm_spread_state.json"


def test_cli_once_paper_invokes_desk_step(tmp_path: Path) -> None:
    fake_desk = MagicMock()
    fake_desk.step.return_value = {"action": "IDLE"}
    with patch("scripts.run_mcx_goldm_spread_desk.load_config"), \
         patch("scripts.run_mcx_goldm_spread_desk.get_kite_client", return_value=MagicMock()), \
         patch("scripts.run_mcx_goldm_spread_desk.McxGoldmSpreadDesk", return_value=fake_desk):
        rc = main(["--paper", "--once", "--state-file", str(tmp_path / "state.json")])
    assert rc == 0
    fake_desk.step.assert_called_once()


def test_run_loop_isolates_exceptions_and_quiets_routine_polls(caplog: Any) -> None:
    caplog.set_level(logging.DEBUG, logger="strategy.mcx_spreads.cli")
    fake_desk = MagicMock()
    fake_desk.step.side_effect = [
        {"action": "SESSION_CLOSED", "reason": "Weekend"},
        RuntimeError("unexpected transient failure"),
        {"action": "ENTERED", "direction": "BULL"},
    ]
    sleeps: list[float] = []

    run_loop(desk=fake_desk, mode="PAPER", poll_seconds=15, sleep_fn=sleeps.append, max_steps=3)

    assert fake_desk.step.call_count == 3
    assert sleeps == [15, 15]
    assert any("SESSION_CLOSED" in r.message and r.levelno == logging.DEBUG for r in caplog.records)
    assert any("Unhandled error in MCX spread desk loop" in r.message and r.levelno == logging.ERROR for r in caplog.records)
    assert any("ENTERED" in r.message and r.levelno == logging.INFO for r in caplog.records)
