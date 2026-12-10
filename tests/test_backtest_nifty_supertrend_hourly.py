from datetime import datetime, timedelta
import pandas as pd
import pytest

from scripts.backtest_nifty_supertrend_hourly import (
    SupertrendBacktestConfig,
    run_supertrend_hourly_backtest,
    select_strike_from_supertrend,
)
from strategy.indicators import compute_supertrend


def test_select_strike_from_supertrend_both_directions() -> None:
    opt_pe, strike_pe = select_strike_from_supertrend(25410.0, 1, strike_step=50.0, offset_steps=2)
    assert opt_pe == "PE"
    assert strike_pe == 25300.0

    opt_ce, strike_ce = select_strike_from_supertrend(25410.0, -1, strike_step=50.0, offset_steps=2)
    assert opt_ce == "CE"
    assert strike_ce == 25500.0

    with pytest.raises(ValueError):
        select_strike_from_supertrend(25400.0, 0)


def test_config_roundtrip_preserves_extra() -> None:
    cfg = SupertrendBacktestConfig.from_dict({"st_period": 7, "custom_tag": "test-run"})
    assert cfg.st_period == 7
    d = cfg.to_dict()
    assert d["st_period"] == 7
    assert d["custom_tag"] == "test-run"


def test_compute_supertrend_flips_on_reversal() -> None:
    # 15 uptrend bars followed by 15 sharp downtrend bars
    closes = [25000.0 + i * 25.0 for i in range(15)] + [25350.0 - i * 60.0 for i in range(15)]
    df = pd.DataFrame(
        {
            "high": [c + 15.0 for c in closes],
            "low": [c - 15.0 for c in closes],
            "close": closes,
        }
    )
    st_val, st_dir = compute_supertrend(df, period=5, multiplier=1.5)
    assert len(st_val) == 30
    assert int(st_dir.iloc[10]) == 1
    assert int(st_dir.iloc[-1]) == -1


def test_backtest_entry_flip_and_eod_cutoff() -> None:
    # Build 4 days of 5m bars so Supertrend warms up in uptrend then flips down on day 4 at 12:00.
    rows = []
    start_day = datetime(2026, 11, 2, 9, 15)
    for d_idx in range(4):
        day_start = start_day + timedelta(days=d_idx)
        for m in range(0, 375, 5):
            ts = day_start + timedelta(minutes=m)
            if d_idx < 3:
                price = 25000.0 + d_idx * 80.0 + (m / 375.0) * 40.0
            else:
                # Day 4: stays bullish until 11:00, then drops sharply from 11:00 to 12:00 to flip ST
                if ts.hour < 11:
                    price = 25300.0
                elif ts.hour == 11:
                    price = 24700.0
                else:
                    price = 24650.0
            rows.append(
                {
                    "date": ts,
                    "open": price,
                    "high": price + 15.0,
                    "low": price - 15.0,
                    "close": price,
                    "vix": 14.0,
                }
            )

    bars = pd.DataFrame(rows)
    cfg = SupertrendBacktestConfig(st_period=5, st_multiplier=1.5, lots=1, lot_size=65, months=1)
    legs_df, daily_df, summary = run_supertrend_hourly_backtest(bars, cfg)

    assert not legs_df.empty
    assert summary.trading_days == 4
    day4_legs = legs_df[legs_df["trade_date"] == datetime(2026, 11, 5).date()]
    assert len(day4_legs) == 2
    assert day4_legs.iloc[0]["opt_type"] == "PE"
    assert day4_legs.iloc[0]["exit_reason"] == "ST_FLIP"
    assert day4_legs.iloc[1]["opt_type"] == "CE"
    assert day4_legs.iloc[1]["exit_reason"] == "EOD_CUTOFF"
