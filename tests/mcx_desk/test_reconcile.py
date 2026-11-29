from strategy.mcx_desk.models import McxPosition, TradeLeg
from strategy.mcx_desk.reconcile import reconcile_positions


def _open_pos():
    return McxPosition(
        position_id="P1", evaluation_id="e1", symbol="CRUDEOILM", bucket="ENERGY",
        direction="BULLISH", horizon="INTRADAY", product="MIS",
        underlying_future="CRUDEOILM26DECFUT", expiry_date="2026-12-15",
        entry_time="2026-11-29T18:00:00+05:30", net_credit_pts=60.0,
        spread_width_pts=200.0, rupees_per_point=10.0,
        short_leg=TradeLeg("CRUDEOILM26DEC5800PE", "MCX", "SELL", "PE", 5800.0, 1, 10, 90.0, 0.1),
        hedge_leg=TradeLeg("CRUDEOILM26DEC5600PE", "MCX", "BUY", "PE", 5600.0, 1, 10, 30.0, 0.1),
        stop_cost_pts=120.0, target_cost_pts=15.0, invalidation_level_pts=5900.0,
    )


def test_reconcile_detects_unknown_missing_and_qty_mismatch():
    pos = _open_pos()

    # Exact match -> OK
    r_ok = reconcile_positions([pos], [
        {"exchange": "MCX", "tradingsymbol": "CRUDEOILM26DEC5800PE", "quantity": -10, "product": "MIS"},
        {"exchange": "MCX", "tradingsymbol": "CRUDEOILM26DEC5600PE", "quantity": 10, "product": "MIS"},
    ])
    assert r_ok.ok is True

    # Unknown broker position -> halt & alert
    r_unk = reconcile_positions([pos], [
        {"exchange": "MCX", "tradingsymbol": "CRUDEOILM26DEC5800PE", "quantity": -10, "product": "MIS"},
        {"exchange": "MCX", "tradingsymbol": "CRUDEOILM26DEC5600PE", "quantity": 10, "product": "MIS"},
        {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC130000CE", "quantity": -100, "product": "NRML"},
    ])
    assert r_unk.ok is False and "UNKNOWN_BROKER_POSITION" in r_unk.issues[0]

    # Missing at broker -> marks CLOSED_EXTERNALLY
    pos2 = _open_pos()
    r_miss = reconcile_positions([pos2], [])
    assert r_miss.ok is False
    assert pos2.status == "CLOSED_EXTERNALLY"
