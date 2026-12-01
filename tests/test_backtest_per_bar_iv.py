from datetime import datetime, timedelta

import pandas as pd

from strategy.backtest import run_backtest_simulation


def flat_day_with_vix_spike(day="2024-01-03", base_vix=12.0, spike_vix=24.0):
    start = datetime.fromisoformat(f"{day} 09:15")
    rows = []
    for k in range(75):
        ts = start + timedelta(minutes=5 * k)
        vix = base_vix if ts.time() < datetime.fromisoformat(f"{day} 10:30").time() else spike_vix
        rows.append((ts, 20000.0, 20001.0, 19999.0, 20000.0, 0, vix))
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "vix"])


KW = dict(lots=1, morning_filter=False, use_atr_strikes=False, leg_sl_pct=0.70, strategy_max_loss=0.0)


def test_day_open_vix_ignores_intraday_iv_spike():
    res = run_backtest_simulation(flat_day_with_vix_spike(), per_bar_iv=False, **KW)
    t = res["trades"][0]
    assert t["ce_reason"] != "STOP_LOSS" and t["pe_reason"] != "STOP_LOSS"
    assert t["gross_pnl"] > 0  # flat spot + constant IV = theta profit


def test_per_bar_vix_reprices_legs_and_hits_stops_on_iv_spike():
    old = run_backtest_simulation(flat_day_with_vix_spike(), per_bar_iv=False, **KW)["trades"][0]
    new = run_backtest_simulation(flat_day_with_vix_spike(), per_bar_iv=True, **KW)["trades"][0]
    assert "STOP_LOSS" in (new["ce_reason"], new["pe_reason"])
    assert new["net_pnl"] < old["net_pnl"]


def test_per_bar_vix_matches_day_open_when_vix_is_constant():
    df = flat_day_with_vix_spike(spike_vix=12.0)
    old = run_backtest_simulation(df, per_bar_iv=False, **KW)["trades"][0]
    new = run_backtest_simulation(df, per_bar_iv=True, **KW)["trades"][0]
    assert new["net_pnl"] == old["net_pnl"]
