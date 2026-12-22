"""Unit and parity tests for scripts/backtest_orb_option_seller.py."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

from scripts.backtest_orb_option_seller import (
    OrbSellerBacktestConfig,
    build_monthly_breakdown,
    resolve_nifty_weekly_expiry,
    run_orb_option_seller_backtest,
)
from strategy.orb_option_seller_desk import OrbOptionSellerDesk


def _make_trending_day(
    d: date,
    direction: str = "BULL",
    base: float = 25000.0,
    reverse_after_breakout: bool = False,
) -> pd.DataFrame:
    rows = []
    cur = datetime.combine(d, time(9, 15))
    end = datetime.combine(d, time(15, 20))
    px = base
    step_idx = 0
    while cur <= end:
        t = cur.time()
        if t in (time(9, 20), time(9, 25)):
            hi, lo, cl = base + 20.0, base - 20.0, base
        elif direction == "BULL":
            if reverse_after_breakout and t >= time(11, 0):
                px = base - 40.0
                hi, lo, cl = px + 5.0, px - 10.0, px
            else:
                px += 6.0
                hi, lo, cl = px + 5.0, px - 3.0, px
        else:
            if reverse_after_breakout and t >= time(11, 0):
                px = base + 40.0
                hi, lo, cl = px + 10.0, px - 5.0, px
            else:
                px -= 6.0
                hi, lo, cl = px + 3.0, px - 5.0, px
        rows.append(
            {
                "date": cur,
                "open": cl,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": 0,
                "vix": 14.0,
            }
        )
        cur += timedelta(minutes=5)
        step_idx += 1
    return pd.DataFrame(rows)


def test_parity_with_live_evaluate_signal():
    warmup = _make_trending_day(date(2026, 11, 16), direction="BULL", base=24800.0)
    trade_day = _make_trending_day(date(2026, 11, 17), direction="BULL", base=25000.0)
    bars = pd.concat([warmup, trade_day], ignore_index=True)

    cfg = OrbSellerBacktestConfig(lots=1, min_adx=20.0, skip_event_days=False)
    res = run_orb_option_seller_backtest(bars, config=cfg, start_date=date(2026, 11, 17), end_date=date(2026, 11, 17))
    assert len(res["trades"]) == 1
    bt_trade = res["trades"][0]

    # Query live evaluate_signal at the exact bar close timestamp of the backtest entry
    entry_dt = datetime.strptime(f"{bt_trade['date']} {bt_trade['entry_time']}", "%Y-%m-%d %H:%M")
    live_sig = OrbOptionSellerDesk.evaluate_signal(
        bars,
        target_date=date(2026, 11, 17),
        entry_cutoff_time=cfg.entry_cutoff_time,
        use_trend_filters=cfg.use_trend_filters,
        min_adx=cfg.min_adx,
        use_rsi_filter=cfg.use_rsi_filter,
        now_dt=entry_dt,
        candle_buffer_sec=0,
    )
    assert live_sig is not None
    assert live_sig["direction"] == bt_trade["direction"]
    assert live_sig["opt_type"] == bt_trade["opt_type"]
    assert live_sig["orb_high"] == bt_trade["range_high"]
    assert live_sig["orb_low"] == bt_trade["range_low"]


def test_single_reversal_and_no_second_reversal():
    warmup = _make_trending_day(date(2026, 11, 16), direction="BULL", base=24550.0)
    rev_day = _make_trending_day(date(2026, 11, 17), direction="BULL", base=25000.0, reverse_after_breakout=True)
    bars = pd.concat([warmup, rev_day], ignore_index=True)

    cfg = OrbSellerBacktestConfig(lots=1, min_adx=20.0, max_loss_rs=0.0, skip_event_days=False)
    res = run_orb_option_seller_backtest(bars, config=cfg, start_date=date(2026, 11, 17), end_date=date(2026, 11, 17))
    assert len(res["trades"]) == 2
    t1, t2 = res["trades"]
    assert t1["opt_type"] == "PE"
    assert t1["exit_reason"] == "SPOT_STOP_RL"
    assert t1["is_reversal"] is False
    assert t2["opt_type"] == "CE"
    assert t2["is_reversal"] is True
    assert t2["exit_reason"] == "EOD_CUTOFF"


def test_max_loss_cap_blocks_reversal():
    warmup = _make_trending_day(date(2026, 11, 16), direction="BULL", base=24550.0)
    rev_day = _make_trending_day(date(2026, 11, 17), direction="BULL", base=25000.0, reverse_after_breakout=True)
    bars = pd.concat([warmup, rev_day], ignore_index=True)

    # Tiny max_loss_rs triggers MAX_LOSS_CAP on the adverse move and blocks reversal
    cfg = OrbSellerBacktestConfig(lots=10, min_adx=20.0, max_loss_rs=100.0, profit_target_rs=0.0, skip_event_days=False)
    res = run_orb_option_seller_backtest(bars, config=cfg, start_date=date(2026, 11, 17), end_date=date(2026, 11, 17))
    assert len(res["trades"]) == 1
    assert res["trades"][0]["exit_reason"] == "MAX_LOSS_CAP"
    assert res["trades"][0]["is_reversal"] is False


def test_resolve_expiry_and_monthly_breakdown():
    # Tuesday 2026-11-17 is 0-DTE -> same day when skip_0_1_dte=False, +7d when True
    assert resolve_nifty_weekly_expiry(date(2026, 11, 17), skip_0_1_dte=False) == date(2026, 11, 17)
    assert resolve_nifty_weekly_expiry(date(2026, 11, 17), skip_0_1_dte=True) == date(2026, 11, 24)

    monthly = build_monthly_breakdown(
        [
            {"date": "2026-10-05", "is_reversal": False, "gross_pnl": 5000.0, "total_costs": 200.0, "net_pnl": 4800.0},
            {"date": "2026-11-03", "is_reversal": True, "gross_pnl": -2000.0, "total_costs": 200.0, "net_pnl": -2200.0},
        ]
    )
    assert list(monthly["month"]) == ["2026-10", "2026-11"]
    assert list(monthly["cum_net_pnl"]) == [4800.0, 2600.0]


def test_backtest_defaults_and_profit_target_exit():
    default_cfg = OrbSellerBacktestConfig()
    assert default_cfg.exit_cutoff_time == time(15, 10)
    assert default_cfg.profit_target_rs == 21000.0

    warmup = _make_trending_day(date(2026, 11, 16), direction="BULL", base=24800.0)
    trade_day = _make_trending_day(date(2026, 11, 17), direction="BULL", base=25000.0)
    bars = pd.concat([warmup, trade_day], ignore_index=True)

    # With 10 lots and a modest target, PROFIT_TARGET closes early without waiting for 15:10 EOD
    cfg_tp = OrbSellerBacktestConfig(lots=10, min_adx=20.0, profit_target_rs=5000.0, skip_event_days=False)
    res_tp = run_orb_option_seller_backtest(bars, config=cfg_tp, start_date=date(2026, 11, 17), end_date=date(2026, 11, 17))
    assert len(res_tp["trades"]) == 1
    assert res_tp["trades"][0]["exit_reason"] == "PROFIT_TARGET"

    # With profit_target_rs=0.0, holds until 15:10 EOD_CUTOFF
    cfg_no_tp = OrbSellerBacktestConfig(lots=10, min_adx=20.0, profit_target_rs=0.0, skip_event_days=False)
    res_no_tp = run_orb_option_seller_backtest(bars, config=cfg_no_tp, start_date=date(2026, 11, 17), end_date=date(2026, 11, 17))
    assert len(res_no_tp["trades"]) == 1
    assert res_no_tp["trades"][0]["exit_reason"] == "EOD_CUTOFF"


def test_backtest_dte0_trail_defaults_and_helper_parity():
    from strategy.orb_option_seller_desk import update_and_check_dte0_trail

    default_cfg = OrbSellerBacktestConfig()
    assert default_cfg.dte0_trail_arm_decay_pct == 0.60
    assert default_cfg.dte0_trail_bounce_pct == 1.00

    # Shared helper: arms at >=60% decay on 0-DTE and triggers at >=+100% bounce from trough
    trough, armed, trig = update_and_check_dte0_trail(
        entry_price=31.0,
        cur_ltp=8.25,
        trough_premium=31.0,
        trail_armed=False,
        is_dte0=True,
        arm_decay_pct=0.60,
        bounce_pct=1.00,
    )
    assert trough == 8.25
    assert armed is True
    assert trig is False

    trough, armed, trig = update_and_check_dte0_trail(
        entry_price=31.0,
        cur_ltp=16.90,
        trough_premium=trough,
        trail_armed=armed,
        is_dte0=True,
        arm_decay_pct=0.60,
        bounce_pct=1.00,
    )
    assert trig is True

    # Non-0-DTE ignores trailing SL
    _, _, trig_non_dte0 = update_and_check_dte0_trail(
        entry_price=31.0,
        cur_ltp=16.90,
        trough_premium=8.25,
        trail_armed=False,
        is_dte0=False,
        arm_decay_pct=0.60,
        bounce_pct=1.00,
    )
    assert trig_non_dte0 is False

