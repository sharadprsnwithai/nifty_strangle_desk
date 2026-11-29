from datetime import datetime
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock

from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.desk import McxDirectionalDesk

IST = ZoneInfo("Asia/Kolkata")


def test_desk_off_market_skips_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("MCX_WATCHLIST", "CRUDEOILM")
    cfg = load_config()
    desk = McxDirectionalDesk(
        cfg=cfg,
        paper_mode=True,
        kite=None,
        state_path=tmp_path / "paper_state.json",
        clock=lambda: datetime(2026, 11, 29, 12, 0, tzinfo=IST),  # Sunday noon -> off market
    )
    res = desk.run_once()
    assert res["status"] == "OFF_MARKET"


def test_desk_killswitch_active_blocks_entry(tmp_path):
    cfg = load_config()
    ks = tmp_path / "killswitch"
    ks.write_text("ACTIVE", encoding="utf-8")
    desk = McxDirectionalDesk(
        cfg=cfg,
        paper_mode=True,
        kite=None,
        state_path=tmp_path / "paper_state.json",
        killswitch_path=ks,
        clock=lambda: datetime(2026, 11, 30, 18, 0, tzinfo=IST),  # Monday in-session
    )
    res = desk.run_once()
    assert res["status"] == "KILLSWITCH_ACTIVE"
