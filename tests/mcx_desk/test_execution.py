from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

from strategy.order_manager import OrderManager
from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.models import ConsensusSignal, GatewayVerdict, McxPosition, TradeLeg
from strategy.mcx_desk.pricing import black76_price
from strategy.mcx_desk.specs import CommoditySpec
from strategy.mcx_desk.execution import (
    McxExecutor,
    SkipReason,
    SpreadChoice,
    round_to_tick,
    select_spread_legs,
)

IST = ZoneInfo("Asia/Kolkata")


def _crude_spec() -> CommoditySpec:
    return CommoditySpec(
        symbol="CRUDEOILM",
        bucket="ENERGY",
        lot_size=10,
        rupees_per_point=10.0,
        tick_size=0.1,
        strike_step=50.0,
        mis_allowed=True,
        allow_naked=True,
        intraday_enabled=True,
        max_spread_pct=0.10,
        spread_tick_floor=2,
    )


def _black76_chain(F: float = 6000.0, step: float = 50.0, tick: float = 0.1, iv: float = 0.35, dte: int = 35, spread_ticks: int = 4):
    t = dte / 365.0
    chain = []
    half = 0.5 * spread_ticks * tick
    for i in range(-12, 13):
        k = F + i * step
        for opt_type in ("CE", "PE"):
            mid = black76_price(F, k, t, iv, opt_type)
            if mid < 3 * tick:
                continue
            bid = float(round_to_tick(Decimal(str(max(tick, mid - half))), Decimal(str(tick)), "down"))
            ask = float(round_to_tick(Decimal(str(mid + half)), Decimal(str(tick)), "up"))
            chain.append({
                "tradingsymbol": f"CRUDEOILM26DEC{int(k)}{opt_type}",
                "option_type": opt_type,
                "strike": k,
                "tick_size": tick,
                "lot_size": 10,
                "bid": bid,
                "ask": ask,
                "mid": 0.5 * (bid + ask),
                "oi": 500,
                "volume": 100,
            })
    return chain


def _bullish_signal() -> ConsensusSignal:
    now = datetime(2026, 11, 29, 18, 0, tzinfo=IST)
    v = GatewayVerdict("technical", "BULLISH", "POSITIONAL", 0.8, None, False, None, "ok", now, now + timedelta(minutes=15), "h", None, "e1")
    return ConsensusSignal("e1", "CRUDEOILM", "ENERGY", "BULLISH", "POSITIONAL", 0.8, [v])


def test_round_to_tick_decimal_and_side_aware():
    assert round_to_tick(Decimal("123.47"), Decimal("0.05"), "nearest") == Decimal("123.45")
    assert round_to_tick(Decimal("123.41"), Decimal("0.05"), "up") == Decimal("123.45")
    assert round_to_tick(Decimal("123.49"), Decimal("0.05"), "down") == Decimal("123.45")


def test_default_config_produces_a_trade_on_realistic_chain():
    cfg = load_config()
    spec = _crude_spec()
    chain = _black76_chain(F=6000.0, step=50.0, tick=0.1, iv=0.35, dte=35, spread_ticks=4)
    out = select_spread_legs(chain, _bullish_signal(), 6000.0, 35, 0.35, 90.0, spec, cfg)
    assert isinstance(out, SpreadChoice), f"Expected SpreadChoice, got {out}"
    assert cfg.min_credit_width <= (out.credit_pts / out.width_pts) <= cfg.max_credit_width


def test_hedge_first_entry_and_short_first_exit():
    from strategy.mcx_desk.order_manager import McxOrderManager

    om = MagicMock(spec=McxOrderManager)
    om.place_limit_with_retries.side_effect = [
        {"order_id": "ENTRY_HEDGE", "status": "COMPLETE", "fill_price": 30.0},
        {"order_id": "ENTRY_SHORT", "status": "COMPLETE", "fill_price": 90.0},
        {"order_id": "EXIT_SHORT", "status": "COMPLETE", "fill_price": 40.0},
        {"order_id": "EXIT_HEDGE", "status": "COMPLETE", "fill_price": 10.0},
    ]
    ex = McxExecutor(order_manager=om, paper_mode=False)
    spec = _crude_spec()
    choice = SpreadChoice(
        short_row={"tradingsymbol": "CRUDEOILM26DEC5800PE", "option_type": "PE", "strike": 5800.0, "bid": 90.0, "ask": 90.4, "mid": 90.2, "tick_size": 0.1},
        hedge_row={"tradingsymbol": "CRUDEOILM26DEC5650PE", "option_type": "PE", "strike": 5650.0, "bid": 29.6, "ask": 30.0, "mid": 29.8, "tick_size": 0.1},
        credit_pts=60.0,
        width_pts=150.0,
        net_edge_inr=500.0,
    )
    pos = ex.enter_position(_bullish_signal(), choice, lots=1, spec=spec, underlying_future="CRUDEOILM26DECFUT", expiry_date="2026-12-15", invalidation_level_pts=5900.0, now_ist=datetime(2026, 11, 29, 18, 5, tzinfo=IST))
    assert pos is not None
    # Hedge bought FIRST
    assert om.place_limit_with_retries.call_args_list[0].kwargs["tradingsymbol"] == "CRUDEOILM26DEC5650PE"
    assert om.place_limit_with_retries.call_args_list[1].kwargs["tradingsymbol"] == "CRUDEOILM26DEC5800PE"

    quotes = {
        "CRUDEOILM26DEC5800PE": {"bid": 39.8, "ask": 40.0},
        "CRUDEOILM26DEC5650PE": {"bid": 10.0, "ask": 10.2},
    }
    closed = ex.exit_position(pos, quotes, "TARGET", datetime(2026, 11, 29, 20, 0, tzinfo=IST))
    assert closed.status == "CLOSED"
    # Short closed FIRST
    assert om.place_limit_with_retries.call_args_list[2].kwargs["tradingsymbol"] == "CRUDEOILM26DEC5800PE"
    assert om.place_limit_with_retries.call_args_list[3].kwargs["tradingsymbol"] == "CRUDEOILM26DEC5650PE"


def test_mcx_order_manager_real_kite_client_integration():
    from strategy.mcx_desk.order_manager import McxOrderManager

    fake_kite = MagicMock()
    fake_kite.place_order.side_effect = ["OID_101", "OID_102"]

    def mock_history(order_id):
        if order_id == "OID_101":
            return [{"status": "CANCELLED", "filled_quantity": 0}]
        return [{"status": "COMPLETE", "filled_quantity": 10, "average_price": 30.5}]

    fake_kite.order_history.side_effect = mock_history

    om = McxOrderManager(fake_kite)
    res = om.place_limit_with_retries(
        tradingsymbol="CRUDEOILM26DEC5650PE",
        exchange="MCX",
        side="BUY",
        quantity=10,
        product="NRML",
        price_ladder=[30.0, 30.5],
        tick_size=0.1,
        max_wait_s=0.01,
        poll_interval_s=0.01,
    )

    assert res["status"] == "COMPLETE"
    assert res["order_id"] == "OID_102"
    assert res["fill_price"] == 30.5
    assert fake_kite.place_order.call_count == 2


def test_mcx_desk_initializes_mcx_order_manager_in_live_mode():
    from strategy.mcx_desk.desk import McxDirectionalDesk
    from strategy.mcx_desk.order_manager import McxOrderManager

    fake_kite = MagicMock()
    cfg = load_config()
    desk = McxDirectionalDesk(cfg=cfg, paper_mode=False, kite=fake_kite)
    assert isinstance(desk.executor.om, McxOrderManager)

