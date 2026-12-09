"""Unit tests for scripts/backtest_stock_option_sr_macd_rsi.py."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

from scripts.backtest_stock_option_sr_macd_rsi import (
    StockOptionSRConfig,
    backtest_single_stock,
    resolve_monthly_expiry,
)


def _make_breakout_15m(d: date) -> pd.DataFrame:
    rows = []
    # 2 warmup days of flat range around 1000
    for off in (2, 1):
        wd = d - timedelta(days=off)
        cur = datetime.combine(wd, time(9, 15))
        while cur <= datetime.combine(wd, time(15, 0)):
            rows.append(
                {
                    "date": cur,
                    "open": 1000.0,
                    "high": 1005.0,
                    "low": 995.0,
                    "close": 1000.0,
                    "volume": 10000,
                }
            )
            cur += timedelta(minutes=15)

    # Trade day: steady climb breaking resistance 1005 with volume surge -> CE trade
    cur = datetime.combine(d, time(9, 15))
    px = 1002.0
    while cur <= datetime.combine(d, time(15, 0)):
        t = cur.time()
        if t < time(10, 0):
            op, hi, lo, cl, vol = px, px + 2.0, px - 2.0, px, 10000
        else:
            op = px
            px += 4.0
            hi, lo, cl, vol = px + 1.0, op - 1.0, px, 25000
        rows.append({"date": cur, "open": op, "high": hi, "low": lo, "close": cl, "volume": vol})
        cur += timedelta(minutes=15)
    return pd.DataFrame(rows)


def test_resolve_monthly_expiry_rolls_when_dte_low():
    # 2026-11-24 is last Tuesday of Nov 2026 -> <= 3 DTE rolls to Dec 2026
    assert resolve_monthly_expiry(date(2026, 11, 24), min_dte=3) == date(2026, 12, 29)
    assert resolve_monthly_expiry(date(2026, 11, 10), min_dte=3) == date(2026, 11, 24)


def test_stock_sr_macd_rsi_triggers_call_and_exits():
    bars = _make_breakout_15m(date(2026, 11, 16))
    cfg = StockOptionSRConfig(rsi_call_min=50.0, rsi_call_max=85.0)
    trades = backtest_single_stock("TESTSTK", bars, cfg=cfg)
    assert len(trades) >= 1
    assert trades[0]["opt_type"] == "CE"
    assert trades[0]["exit_reason"] in ("TGT_HIT", "TRAIL_STOP", "EOD_EXIT", "TIME_STOP", "SL_HIT")
