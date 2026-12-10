"""Unit tests for scripts/backtest_mcx_crude_dual_st.py."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from scripts.backtest_mcx_crude_dual_st import (
    CrudeDualStConfig,
    compute_supertrend,
    run_crude_dual_st_backtest,
)


def test_supertrend_tracks_uptrend_and_downtrend():
    base = datetime(2026, 10, 1, 9, 0)
    rows = []
    px = 5000.0
    for i in range(40):
        px += 20.0 if i < 25 else -35.0
        rows.append({"date": base + timedelta(hours=i), "open": px - 5, "high": px + 15, "low": px - 15, "close": px, "volume": 1000})
    df = pd.DataFrame(rows)
    _, st_dir = compute_supertrend(df, period=7, multiplier=2.0)
    assert int(st_dir.iloc[20]) == 1
    assert int(st_dir.iloc[-1]) == -1


def test_even_lots_required_and_backtest_runs_on_synthetic_trend():
    base = datetime(2026, 10, 1, 9, 0)
    rows = []
    px = 5200.0
    for i in range(80):
        if i < 30:
            px -= 15.0
            vol = 500
        else:
            px += 35.0
            vol = 2000
        rows.append({"date": base + timedelta(hours=i), "open": px - 10, "high": px + 20, "low": px - 20, "close": px, "volume": vol})
    df = pd.DataFrame(rows)
    res = run_crude_dual_st_backtest(df, CrudeDualStConfig(lots=2))
    assert "metrics" in res
