from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pytest
from strategy.mcx_desk.models import GatewayVerdict, McxPosition, TradeLeg
from strategy.mcx_desk.config import load_config

IST = ZoneInfo("Asia/Kolkata")


def test_verdict_requires_timezone_aware_datetimes():
    naive = datetime(2026, 11, 29, 18, 0)
    with pytest.raises(ValueError):
        GatewayVerdict(
            gateway_name="technical",
            direction="BULLISH",
            horizon="INTRADAY",
            confidence=0.7,
            conviction=None,
            veto=False,
            veto_reason=None,
            rationale="r",
            generated_at=naive,
            expires_at=naive + timedelta(minutes=15),
            inputs_hash="h",
            error_code=None,
            evaluation_id="e1",
        )


def test_config_defaults_and_position_roundtrip():
    cfg = load_config()
    assert cfg.watchlist == ["CRUDEOILM", "NATGASMINI", "GOLDM", "SILVERM"]
    assert cfg.precious_intraday_enabled is False
    assert cfg.allow_naked_intraday is False
    assert cfg.max_credit_width == 0.40

    pos = McxPosition(
        position_id="P1",
        evaluation_id="e1",
        symbol="CRUDEOILM",
        bucket="ENERGY",
        direction="BULLISH",
        horizon="INTRADAY",
        product="MIS",
        underlying_future="CRUDEOILM26DECFUT",
        expiry_date="2026-12-15",
        entry_time="2026-11-29T18:00:00+05:30",
        net_credit_pts=60.0,
        spread_width_pts=200.0,
        rupees_per_point=10.0,
        short_leg=TradeLeg("S", "MCX", "SELL", "PE", 5800.0, 1, 10, 90.0, 0.1),
        hedge_leg=TradeLeg("H", "MCX", "BUY", "PE", 5600.0, 1, 10, 30.0, 0.1),
        stop_cost_pts=120.0,
        target_cost_pts=15.0,
        invalidation_level_pts=5900.0,
    )
    restored = McxPosition.from_dict(pos.to_dict())
    assert restored.position_id == "P1"
    assert restored.net_credit_pts == 60.0
    assert restored.short_leg.tradingsymbol == "S"
