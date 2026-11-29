from datetime import date, datetime
from zoneinfo import ZoneInfo

from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.models import McxPosition, TradeLeg
from strategy.mcx_desk.risk import RiskManager
from strategy.mcx_desk.session import session_for

IST = ZoneInfo("Asia/Kolkata")


def _pos(horizon="INTRADAY"):
    return McxPosition(
        position_id="P1", evaluation_id="e1", symbol="CRUDEOILM", bucket="ENERGY",
        direction="BULLISH", horizon=horizon, product="MIS" if horizon == "INTRADAY" else "NRML",
        underlying_future="CRUDEOILM26DECFUT", expiry_date="2026-12-15",
        entry_time="2026-11-29T18:00:00+05:30", net_credit_pts=60.0,
        spread_width_pts=200.0, rupees_per_point=10.0,
        short_leg=TradeLeg("S", "MCX", "SELL", "PE", 5800.0, 1, 10, 90.0, 0.1),
        hedge_leg=TradeLeg("H", "MCX", "BUY", "PE", 5600.0, 1, 10, 30.0, 0.1),
        stop_cost_pts=120.0 if horizon == "INTRADAY" else 150.0,
        target_cost_pts=15.0 if horizon == "INTRADAY" else 21.0,
        invalidation_level_pts=5900.0,
    )


def test_exit_precedence_two_poll_stop_and_dst_flatten():
    cfg = load_config()
    rm = RiskManager(cfg)
    pos = _pos("INTRADAY")
    winter_sess = session_for(date(2026, 11, 29))  # flatten at 23:05
    quotes_stop = {"S": {"bid": 149.0, "ask": 150.0}, "H": {"bid": 25.0, "ask": 26.0}}  # cost = 125 >= 120

    # Precedence: BROKER_SQUAREOFF_GUARD beats STOP at 23:05
    dec_eod = rm.evaluate_exit(pos, quotes_stop, completed_5m_close=6000.0, dte=5, session=winter_sess, now_ist=datetime(2026, 11, 29, 23, 5, tzinfo=IST))
    assert dec_eod is not None and dec_eod.reason == "BROKER_SQUAREOFF_GUARD"

    # Summer DST flatten at 22:40
    summer_sess = session_for(date(2026, 7, 15))
    dec_sum = rm.evaluate_exit(pos, {"S": {"bid": 50.0, "ask": 51.0}, "H": {"bid": 10.0, "ask": 11.0}}, 6000.0, 5, summer_sess, datetime(2026, 7, 15, 22, 40, tzinfo=IST))
    assert dec_sum is not None and dec_sum.reason == "BROKER_SQUAREOFF_GUARD"

    # Two-poll confirmation on stop: 1st poll increments count, 2nd triggers STOP
    t_mid = datetime(2026, 11, 29, 19, 0, tzinfo=IST)
    assert rm.evaluate_exit(pos, quotes_stop, 6000.0, 5, winter_sess, t_mid) is None
    assert pos.stop_confirm_count == 1
    dec_stop = rm.evaluate_exit(pos, quotes_stop, 6000.0, 5, winter_sess, t_mid)
    assert dec_stop is not None and dec_stop.reason == "STOP"

    # Trail lock at +30% decay (cost <= 42) locks +10% credit (stop_cost_pts = 54)
    pos2 = _pos("INTRADAY")
    quotes_trail = {"S": {"bid": 49.0, "ask": 50.0}, "H": {"bid": 10.0, "ask": 11.0}}  # cost = 40 <= 42
    dec_trail = rm.evaluate_exit(pos2, quotes_trail, 6000.0, 5, winter_sess, t_mid)
    assert dec_trail is None
    assert pos2.trailed_to_lock is True
    assert pos2.stop_cost_pts == 54.0  # 60 * 0.90 (+10% locked)

    # Completed 5m bar invalidation (< 5900) triggers STOP immediately
    pos3 = _pos("INTRADAY")
    dec_inv = rm.evaluate_exit(pos3, {"S": {"bid": 59.0, "ask": 60.0}, "H": {"bid": 10.0, "ask": 11.0}}, 5895.0, 5, winter_sess, t_mid)
    assert dec_inv is not None and dec_inv.reason == "STOP"
