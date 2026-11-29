import logging
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.desk import McxDirectionalDesk
from strategy.mcx_desk.models import McxPosition, TradeLeg
from scripts.run_mcx_desk import setup_logging

IST = ZoneInfo("Asia/Kolkata")


def test_setup_logging_creates_file_and_handlers(tmp_path):
    log_file = tmp_path / "test_desk.log"
    setup_logging(str(log_file))

    logger = logging.getLogger("test_logger")
    logger.info("Test log message for verification")

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "Test log message for verification" in content


def test_desk_run_once_exception_isolation_on_faulty_position(tmp_path):
    cfg = load_config()
    desk = McxDirectionalDesk(
        cfg=cfg,
        paper_mode=True,
        kite=None,
        state_path=tmp_path / "paper_state.json",
        clock=lambda: datetime(2026, 11, 30, 18, 0, tzinfo=IST),
    )

    # Add a mock open position
    leg_s = TradeLeg(
        tradingsymbol="CRUDEOILM26DEC6000PE",
        exchange="MCX",
        side="SELL",
        option_type="PE",
        strike=6000.0,
        lots=1,
        quantity=10,
        entry_price_pts=50.0,
        tick_size=1.0,
    )
    pos = McxPosition(
        position_id="POS-TEST-1",
        evaluation_id="EVAL-123",
        symbol="CRUDEOILM",
        bucket="ENERGY",
        direction="BULLISH",
        horizon="INTRADAY",
        product="MIS",
        underlying_future="CRUDEOILM26DECFUT",
        expiry_date="2026-12-15",
        entry_time="2026-11-30T18:00:00+05:30",
        net_credit_pts=50.0,
        spread_width_pts=100.0,
        rupees_per_point=10.0,
        short_leg=leg_s,
        hedge_leg=None,
        stop_cost_pts=100.0,
        target_cost_pts=12.5,
        invalidation_level_pts=5900.0,
    )
    desk.positions.append(pos)

    # Force risk.evaluate_exit to raise an unexpected exception
    desk.risk.evaluate_exit = MagicMock(side_effect=RuntimeError("Simulated unexpected crash in exit evaluation"))

    # run_once should catch the exception, log it, and return cleanly without crashing
    res = desk.run_once()
    assert res["status"] == "OK"
    assert res["open_positions"] == 1


def test_corrupt_state_file_raises_and_prevents_silent_empty_trading(tmp_path):
    import pytest

    bad_state = tmp_path / "corrupt_state.json"
    bad_state.write_text("{ this is not valid json : [", encoding="utf-8")

    cfg = load_config()
    with pytest.raises(RuntimeError, match="Corrupt MCX state file"):
        McxDirectionalDesk(
            cfg=cfg,
            paper_mode=True,
            kite=None,
            state_path=bad_state,
        )
