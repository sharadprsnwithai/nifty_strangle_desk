from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.models import McxPosition, TradeLeg
from strategy.mcx_desk.risk import RiskManager, RiskState
from strategy.mcx_desk.specs import CommoditySpec

IST = ZoneInfo("Asia/Kolkata")


def _spec(sym="CRUDEOILM", bucket="ENERGY", rpp=10.0, lot=10, mis=True, intra=True):
    return CommoditySpec(
        symbol=sym, bucket=bucket, lot_size=lot, rupees_per_point=rpp,
        tick_size=0.1, strike_step=50.0, mis_allowed=mis, intraday_enabled=intra,
    )


def _pos(sym="CRUDEOILM", bucket="ENERGY", width=200.0, credit=60.0, rpp=10.0):
    return McxPosition(
        position_id="P1", evaluation_id="e1", symbol=sym, bucket=bucket,
        direction="BULLISH", horizon="POSITIONAL", product="NRML",
        underlying_future=f"{sym}26DECFUT", expiry_date="2026-12-15",
        entry_time="2026-11-29T18:00:00+05:30", net_credit_pts=credit,
        spread_width_pts=width, rupees_per_point=rpp,
        short_leg=TradeLeg("S", "MCX", "SELL", "PE", 5800.0, 1, 10, 90.0, 0.1),
        hedge_leg=TradeLeg("H", "MCX", "BUY", "PE", 5600.0, 1, 10, 30.0, 0.1),
        stop_cost_pts=150.0, target_cost_pts=21.0, invalidation_level_pts=5900.0,
    )


def test_sizing_buckets_worst_case_and_persisted_cooldown():
    cfg = load_config()
    rm = RiskManager(cfg)

    # CRUDEOILM: 60 pts stop * 10 = 600 INR <= 5000 cap -> 1 lot
    assert rm.calculate_lots(_spec(), stop_loss_pts=60.0, max_loss_pts=140.0, paper_mode=True) == 1
    # NATURALGAS standard: 2.0 pts * 1250 = 2500 (fits), 5.0 pts * 1250 = 6250 (>5000) -> 0 lots
    ng = _spec("NATURALGAS", "ENERGY", rpp=1250.0, lot=1250)
    assert rm.calculate_lots(ng, stop_loss_pts=5.0, max_loss_pts=10.0, paper_mode=True) == 0

    now = datetime(2026, 11, 29, 19, 0, tzinfo=IST)
    state = RiskState(session_date="2026-11-29", week_start="2026-11-23")
    pos_energy = _pos()

    # Bucket occupied blocks NATGASMINI
    ng_mini = _spec("NATGASMINI", "ENERGY", 250.0, 250)
    ok, reason = rm.can_enter(ng_mini.symbol, "INTRADAY", 5, now, [pos_energy], state, proposed_max_loss_inr=1000.0, spec=ng_mini)
    assert ok is False and reason == "BUCKET_OCCUPIED"

    # Worst-case aggregate cap blocks PRECIOUS if combined > max_worst_case_inr (22500)
    gold = _spec("GOLDM", "PRECIOUS", 10.0, 100, mis=False, intra=False)
    ok_wc, reason_wc = rm.can_enter(gold.symbol, "POSITIONAL", 5, now, [pos_energy], state, proposed_max_loss_inr=22000.0, spec=gold)
    assert ok_wc is False and reason_wc == "WORST_CASE_CAP"

    # Precious intraday disabled by default
    ok_pi, reason_pi = rm.can_enter(gold.symbol, "INTRADAY", 5, now, [], state, proposed_max_loss_inr=1000.0, spec=gold)
    assert ok_pi is False and reason_pi == "PRECIOUS_INTRADAY_DISABLED"

    # Persisted cooldown survives roundtrip
    state.record_stop_out("CRUDEOILM", now - timedelta(minutes=30))
    restored = RiskState.from_dict(state.to_dict())
    crude = _spec()
    ok_cd, reason_cd = rm.can_enter(crude.symbol, "INTRADAY", 5, now, [], restored, proposed_max_loss_inr=1000.0, spec=crude)
    assert ok_cd is False and reason_cd == "COOLDOWN"
