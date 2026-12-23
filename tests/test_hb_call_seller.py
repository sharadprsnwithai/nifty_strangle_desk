"""Unit tests for the Bear Call Seller (Naked & Credit Spread) backtest logic."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from scripts.backtest_hb_call_seller import (
    HbOptionSellerSimConfig,
    _norm_dates,
    compute_spread_trade_pnl,
    prepare_symbol_table,
    run_hb_option_simulation,
)


def _make_daily_series(closes: np.ndarray, start: date = date(2024, 1, 1)) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    d = start
    idx = 0
    while idx < len(closes):
        if d.weekday() < 5:
            c = float(closes[idx])
            rows.append({"date": d, "open": c * 1.002, "high": c * 1.008, "low": c * 0.992, "close": c, "volume": 1_000_000})
            idx += 1
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def test_call_config_validation_and_spread_costs() -> None:
    with pytest.raises(ValueError, match="side"):
        HbOptionSellerSimConfig(label="bad", side="XX")
    with pytest.raises(ValueError, match="hedge_wing_otm_pct"):
        HbOptionSellerSimConfig(label="bad_wing", side="CE", otm_pct=0.05, hedge_wing_otm_pct=0.04)

    naked = compute_spread_trade_pnl(short_entry=30.0, short_exit=12.0, qty=500, slippage_pct=0.015)
    spread = compute_spread_trade_pnl(
        short_entry=30.0, short_exit=12.0, qty=500, slippage_pct=0.015, wing_entry=10.0, wing_exit=3.0
    )
    assert naked["gross_pnl"] == 9000.0
    assert spread["gross_pnl"] == 5500.0  # (30-12)*500 - (10-3)*500
    assert spread["total_costs"] > naked["total_costs"]


def test_call_signal_mirror_and_oversold_squeeze_guard() -> None:
    # Steady downtrend over 280 trading days from 1000 down to 650 (below EMA200, EMA20_Low, weekly RSI < 50)
    closes = np.linspace(1000.0, 650.0, 280)
    df = _make_daily_series(closes)
    cfg_no_guard = HbOptionSellerSimConfig(label="no_sqz", side="CE", oversold_rsi_block=0.0)
    cfg_guarded = HbOptionSellerSimConfig(label="sqz_guard", side="CE", oversold_rsi_block=30.0)

    tab_raw = prepare_symbol_table(df, cfg_no_guard)
    tab_sqz = prepare_symbol_table(df, cfg_guarded)
    assert len(tab_raw) > 20
    last_d = max(tab_raw.keys())
    # In monotonic downtrend daily RSI is < 10 -> raw allows entry, oversold squeeze guard blocks it
    assert tab_raw[last_d]["entry_signal"] is True
    assert tab_sqz[last_d]["entry_signal"] is False


def test_bear_call_spread_caps_short_squeeze_and_respects_nifty_gate() -> None:
    # 270 trading days: steady bear for 250 days, then a sudden +20% overnight gap short squeeze on day 251!
    n = 270
    nifty_closes = np.concatenate([np.linspace(24000.0, 23000.0, 220), np.linspace(23000.0, 21000.0, 50)])
    stk_a = np.concatenate(
        [
            np.linspace(1000.0, 900.0, 220),
            np.linspace(900.0, 820.0, 25),
            np.array([835.0, 832.0, 825.0, 820.0, 818.0]),  # passes squeeze guard while still < EMA20_low & < EMA200
            np.full(20, 980.0),  # +20% sudden short-covering gap past both 5% short and 10% wing!
        ]
    )
    assert len(stk_a) == n
    ndf = _make_daily_series(nifty_closes)
    sdf = _make_daily_series(stk_a)
    vdf = _make_daily_series(np.full(n, 16.0))
    d_list = list(pd.to_datetime(ndf["date"]).dt.date)

    cfg_naked = HbOptionSellerSimConfig(
        label="Naked", side="CE", otm_pct=0.05, min_credit_rs=100.0, oversold_rsi_block=20.0
    )
    cfg_spread = HbOptionSellerSimConfig(
        label="Spread", side="CE", otm_pct=0.05, hedge_wing_otm_pct=0.10, min_credit_rs=50.0, oversold_rsi_block=20.0
    )
    res_n = run_hb_option_simulation({"TEST": sdf}, {"TEST": 500}, ndf, vdf, cfg_naked, d_list[240], d_list[-1], 2_000_000.0)
    res_s = run_hb_option_simulation({"TEST": sdf}, {"TEST": 500}, ndf, vdf, cfg_spread, d_list[240], d_list[-1], 2_000_000.0)

    assert res_n["summary"]["trades"] >= 1 and res_s["summary"]["trades"] >= 1
    assert res_s["summary"]["max_margin_L"] < res_n["summary"]["max_margin_L"]
    # During a +20% overnight gap squeeze, defined-risk spread loses strictly less than naked short call
    assert res_s["summary"]["net_PnL"] > res_n["summary"]["net_PnL"]

    # Bull NIFTY (> 50EMA) must keep Bear Call Seller idle (0 trades)
    nifty_bull = _make_daily_series(np.linspace(21000.0, 26000.0, n))
    res_bull = run_hb_option_simulation({"TEST": sdf}, {"TEST": 500}, nifty_bull, vdf, cfg_spread, d_list[240], d_list[-1], 2_000_000.0)
    assert res_bull["summary"]["trades"] == 0

    # Double normalization preserves trade_d idempotently
    norm1 = _norm_dates(sdf)
    norm2 = _norm_dates(norm1)
    assert norm1["trade_d"].iloc[-1] == norm2["trade_d"].iloc[-1]
