"""Unit tests for EMA10 + Fibonacci Pivot Nifty Futures backtest engine."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from strategy.ema_fib_pivot_futures import (
    FuturesBacktestConfig,
    compute_daily_pivots,
    compute_futures_costs,
    run_futures_backtest,
)


def _make_two_day_bars() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    # Day 1: range 200 (high=24150, low=23950, close=24050) -> P=24050, R1=24126.4, S1=23973.6
    day1_start = datetime(2026, 10, 1, 9, 15)
    for i in range(75):
        ts = day1_start + timedelta(minutes=5 * i)
        o = 24040.0
        h = 24150.0 if i == 10 else 24060.0
        l = 23950.0 if i == 5 else 24020.0
        c = 24050.0
        rows.append({"timestamp": ts, "open": o, "high": h, "low": l, "close": c, "volume": 1000.0})

    # Day 2: trend up through P=24050 and hit R1=24088.2
    day2_start = datetime(2026, 10, 2, 9, 15)
    for i in range(75):
        ts = day2_start + timedelta(minutes=5 * i)
        if i < 3:
            o, h, l, c = 24035.0, 24045.0, 24030.0, 24036.0
        elif i in (3, 4):
            # Rising directional bars so ADX is increasing by bar 5
            o, h, l, c = 24036.0, 24048.0 + i, 24035.0, 24042.0
        elif i == 5:
            # 09:40 signal bar crossing P=24050 & EMA10 with volume spike
            o, h, l, c = 24042.0, 24062.0, 24040.0, 24060.0
            vol = 3000.0
            rows.append({"timestamp": ts, "open": o, "high": h, "low": l, "close": c, "volume": vol})
            continue
        elif i == 6:
            # 09:45 trigger bar breaking signal high 24062
            o, h, l, c = 24060.0, 24070.0, 24058.0, 24068.0
        elif i == 7:
            # 09:50 hits R1=24126.4
            o, h, l, c = 24068.0, 24130.0, 24067.0, 24128.0
        else:
            o, h, l, c = 24090.0, 24092.0, 24085.0, 24088.0
        rows.append({"timestamp": ts, "open": o, "high": h, "low": l, "close": c, "volume": 1000.0})
    return pd.DataFrame(rows)


def test_compute_daily_pivots_zero_lookahead() -> None:
    df = _make_two_day_bars()
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("Asia/Kolkata")
    pivots = compute_daily_pivots(df)
    assert datetime(2026, 10, 1).date() not in pivots
    day2_pivots = pivots[datetime(2026, 10, 2).date()]
    lvl_map = dict(day2_pivots.levels)
    assert round(lvl_map["P"], 2) == 24050.0
    assert round(lvl_map["R1"], 2) == 24126.4
    assert round(lvl_map["S1"], 2) == 23973.6


def test_config_roundtrip_preserves_extra() -> None:
    cfg = FuturesBacktestConfig.from_dict({"ema_period": 12, "custom_tag": "test"})
    assert cfg.ema_period == 12
    dumped = cfg.to_dict()
    assert dumped["custom_tag"] == "test"


def test_futures_costs_accounting() -> None:
    cfg = FuturesBacktestConfig(slippage_pts_per_side=0.75, brokerage_per_order=20.0)
    costs = compute_futures_costs(
        direction="LONG",
        raw_entry=24000.0,
        raw_exit=24100.0,
        entry_price=24000.75,
        exit_price=24099.25,
        qty=75,
        cfg=cfg,
    )
    assert costs["raw_gross_pnl"] == 7500.0
    assert costs["slippage_inr"] == 112.5
    assert costs["net_pnl"] < costs["gross_pnl"]


def test_run_futures_backtest_executes_and_hits_pivot_tp() -> None:
    df = _make_two_day_bars()
    cfg = FuturesBacktestConfig(adx_threshold=0.0, fixed_lots=1, min_rr_room_ratio=1.0)
    res = run_futures_backtest(df, cfg)
    assert not res.trades_df.empty
    first = res.trades_df.iloc[0]
    assert first["direction"] == "LONG"
    assert first["exit_reason"] == "PIVOT_TP"
    assert first["net_pnl"] > 0.0
