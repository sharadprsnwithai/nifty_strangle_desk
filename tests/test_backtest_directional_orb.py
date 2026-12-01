from datetime import datetime, time, timedelta

import pandas as pd

from scripts.backtest_directional_orb import run_directional_orb_backtest


def one_day_breakout(day="2024-01-03", spike_low=19900.0):
    start = datetime.fromisoformat(f"{day} 09:15")
    rows, prev = [], 20000.0
    for k in range(75):
        ts = start + timedelta(minutes=5 * k)
        if k < 6:  # opening range, steadily rising: 19995 - 20095 (0.5% wide)
            close = 20000.0 + 15 * (k + 1)
            rows.append((ts, prev, close + 5, prev - 5, close))
        elif k == 6:  # 09:45 breakout bar
            close = 20150.0
            rows.append((ts, prev, close + 5, prev - 5, close))
        elif k == 7:  # 09:50 bar spikes down intrabar but closes near the high
            close = 20140.0
            rows.append((ts, prev, prev + 5, spike_low, close))
        else:
            close = 20140.0
            rows.append((ts, prev, close + 5, close - 5, close))
        prev = close
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"]).assign(volume=0)


BASE = dict(orb_end_time=time(9, 45), otm_offset=100, leg_sl_pct=0.5, min_adx=0.0,
            max_orb_width_pct=0.65, use_ema_exit=False, lots=1, iv=0.13)


def test_bar_close_exits_ignore_intrabar_spike():
    res = run_directional_orb_backtest(one_day_breakout(), **BASE, intrabar_exits=False)
    assert len(res["trades"]) == 1
    t = res["trades"][0]
    assert t["direction"] == "BULL" and t["opt_type"] == "PE"
    assert t["exit_reason"] == "EOD_CUTOFF"


def test_intrabar_exits_stop_out_on_spike_through_stop():
    res = run_directional_orb_backtest(one_day_breakout(), **BASE, intrabar_exits=True)
    t = res["trades"][0]
    assert t["exit_reason"] == "LEG_SL"
    assert t["exit_time"] == "09:50"
    assert t["short_exit"] >= t["short_entry"] * 1.5 - 1e-9


def test_regime_band_skips_days_outside_opening_range_width():
    res = run_directional_orb_backtest(one_day_breakout(), **BASE, min_orb_width_pct=0.60)
    assert res["trades"] == []


def test_regime_adx_gate_skips_low_adx_opening():
    # the synthetic opening only ever rises, so its ADX saturates at 100
    assert len(run_directional_orb_backtest(one_day_breakout(), **BASE, regime_min_adx=99.0)["trades"]) == 1
    res = run_directional_orb_backtest(one_day_breakout(), **BASE, regime_min_adx=100.5)
    assert res["trades"] == []
