"""Unit tests for scripts/backtest_orb_option_seller.py."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from scripts.backtest_orb_option_seller import _expiry_for, backtest


def _make_day_bars(
    day: date,
    candles: list[tuple[int, int, float, float, float, float]],
) -> pd.DataFrame:
    rows = []
    for hour, minute, o, h, l, c in candles:
        rows.append(
            {
                "date": datetime(day.year, day.month, day.day, hour, minute),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
            }
        )
    return pd.DataFrame(rows)


def _standard_session(
    day: date,
    overrides: dict[tuple[int, int], tuple[float, float, float, float]] | None = None,
) -> pd.DataFrame:
    """Build a 09:15-15:15 5m session with a 25000-25050 range in 09:20-09:25."""
    overrides = overrides or {}
    candles: list[tuple[int, int, float, float, float, float]] = []
    cur = datetime(day.year, day.month, day.day, 9, 15)
    end = datetime(day.year, day.month, day.day, 15, 15)
    while cur <= end:
        key = (cur.hour, cur.minute)
        if key in overrides:
            o, h, l, c = overrides[key]
        elif key == (9, 15):
            # Huge volatile 09:15 candle that must be ignored
            o, h, l, c = 25000.0, 25300.0, 24700.0, 25020.0
        elif key in ((9, 20), (9, 25)):
            o, h, l, c = 25010.0, 25050.0, 25000.0, 25025.0
        else:
            o, h, l, c = 25025.0, 25040.0, 25010.0, 25025.0
        candles.append((cur.hour, cur.minute, o, h, l, c))
        cur += timedelta(minutes=5)
    return _make_day_bars(day, candles)


def test_expiry_for_supports_true_0dte_and_historical_weekdays() -> None:
    # Historical Thursday expiry (2025-07-10 is Thursday)
    thursday = date(2025, 7, 10)
    assert _expiry_for(thursday, skip_0_1_dte=False) == thursday
    assert _expiry_for(thursday, skip_0_1_dte=True) == date(2025, 7, 17)
    # 1-DTE Wednesday before Thursday expiry
    assert _expiry_for(date(2025, 7, 9), skip_0_1_dte=False) == thursday
    assert _expiry_for(date(2025, 7, 9), skip_0_1_dte=True) == date(2025, 7, 17)

    # Post-transition Tuesday expiry (2026-12-01 is Tuesday)
    tuesday = date(2026, 12, 1)
    assert _expiry_for(tuesday, skip_0_1_dte=False) == tuesday
    assert _expiry_for(tuesday, skip_0_1_dte=True) == date(2026, 12, 8)


def test_validate_bars_rejects_missing_columns() -> None:
    df = pd.DataFrame({"date": ["2026-12-01 09:20:00"], "open": [25000.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        backtest(df)


def test_ignores_first_candle_and_enters_on_next_open() -> None:
    day = date(2026, 12, 2)
    df = _standard_session(
        day,
        overrides={
            (9, 35): (25030.0, 25070.0, 25025.0, 25065.0),  # Closes > 25050
            (9, 40): (25068.0, 25090.0, 25055.0, 25080.0),  # Entry at open=25068
        },
    )
    trades, daily = backtest(
        df,
        entry_cutoff="15:00",
        cutoff="15:15",
        use_trend_filters=False,
        min_adx=0.0,
        use_rsi_filter=False,
    )
    assert len(trades) == 1
    row = trades.iloc[0]
    assert row["option_side"] == "PE"
    assert row["entry_time"] == "09:40"
    assert row["entry_spot"] == 25068.0
    assert row["range_high"] == 25050.0
    assert row["range_low"] == 25000.0
    assert row["exit_reason"] == "EOD 15:15"
    assert len(daily) == 1


def test_stop_and_single_reversal_capped_at_two_trades() -> None:
    day = date(2026, 12, 2)
    df = _standard_session(
        day,
        overrides={
            (9, 30): (25030.0, 25070.0, 25025.0, 25065.0),  # Bullish breakout
            (9, 35): (25065.0, 25075.0, 25055.0, 25060.0),  # Entry PE at 09:35
            (10, 0): (25020.0, 25025.0, 24990.0, 24995.0),  # Hits RL=25000 -> reverses to CE
            (10, 30): (25030.0, 25060.0, 25020.0, 25055.0), # Hits RH=25050 -> stops CE, no 3rd trade
        },
    )
    trades, _ = backtest(df, use_trend_filters=False, min_adx=0.0, use_rsi_filter=False)
    assert len(trades) == 2
    assert list(trades["trade_number"]) == [1, 2]
    assert list(trades["option_side"]) == ["PE", "CE"]
    assert trades.iloc[0]["exit_reason"] == "Spot stop: Range_Low"
    assert trades.iloc[1]["exit_reason"] == "Spot stop: Range_High"


def test_max_daily_loss_skips_reversal() -> None:
    day = date(2026, 12, 2)
    df = _standard_session(
        day,
        overrides={
            (9, 30): (25030.0, 25070.0, 25025.0, 25065.0),
            (9, 35): (25065.0, 25075.0, 25055.0, 25060.0),
            (10, 0): (25020.0, 25025.0, 24990.0, 24995.0),
        },
    )
    # Very tight Rs 1 cap ensures Trade 1 loss blocks Trade 2
    trades, _ = backtest(
        df,
        max_daily_loss_rs=1.0,
        use_trend_filters=False,
        min_adx=0.0,
        use_rsi_filter=False,
    )
    assert len(trades) == 1
    assert trades.iloc[0]["trade_number"] == 1


def test_entry_cutoff_blocks_late_entries() -> None:
    day = date(2026, 12, 2)
    df = _standard_session(
        day,
        overrides={
            (15, 5): (25030.0, 25070.0, 25025.0, 25065.0),  # Would enter at 15:10
        },
    )
    trades, _ = backtest(
        df,
        entry_cutoff="15:00",
        cutoff="15:15",
        use_trend_filters=False,
        min_adx=0.0,
        use_rsi_filter=False,
    )
    assert trades.empty


def test_hedge_accounting_identity_holds() -> None:
    day = date(2026, 12, 2)
    df = _standard_session(
        day,
        overrides={
            (9, 30): (25020.0, 25025.0, 24980.0, 24985.0),  # Bearish breakout < 25000
            (9, 35): (24982.0, 24990.0, 24960.0, 24970.0),  # Entry CE at 09:35
        },
    )
    trades, _ = backtest(
        df,
        use_hedge=True,
        use_trend_filters=False,
        min_adx=0.0,
        use_rsi_filter=False,
    )
    assert len(trades) == 1
    row = trades.iloc[0]
    assert row["hedge_strike"] is not None
    assert round(row["gross_pnl"] - row["fees_slippage"], 2) == row["net_pnl"]


def _trending_two_day_series(direction: str) -> pd.DataFrame:
    """Build prior-day warmup + target-day 5m bars with strong trend, ADX>=20, and aligned MTF RSI."""
    day1 = date(2026, 12, 1)
    day2 = date(2026, 12, 2)
    candles: list[tuple[datetime, float, float, float, float]] = []

    # Day 1 warmup: steady baseline around 25000 (75 bars)
    cur = datetime(day1.year, day1.month, day1.day, 9, 15)
    for i in range(75):
        base = 25000.0 + (i % 3) * 2.0
        candles.append((cur, base, base + 5.0, base - 5.0, base + 1.0))
        cur += timedelta(minutes=5)

    # Day 2: 09:15 ignored, 09:20-09:25 range [25000, 25050], then steady trend
    step = 18.0 if direction == "BULL" else -18.0
    cur = datetime(day2.year, day2.month, day2.day, 9, 15)
    for i in range(73):
        t = cur.time()
        if (t.hour, t.minute) == (9, 15):
            o, h, l, c = 25010.0, 25030.0, 24990.0, 25015.0
        elif (t.hour, t.minute) in ((9, 20), (9, 25)):
            o, h, l, c = 25010.0, 25050.0, 25000.0, 25025.0
        else:
            # Steady directional move starting at 09:30
            k = i - 2
            c = 25025.0 + k * step
            o = c - step * 0.8
            h = max(o, c) + 4.0
            l = min(o, c) - 4.0
        candles.append((cur, o, h, l, c))
        cur += timedelta(minutes=5)

    return pd.DataFrame(
        [{"date": ts, "open": o, "high": h, "low": l, "close": c} for ts, o, h, l, c in candles]
    )


def test_trend_adx_and_mtf_rsi_filters_allow_aligned_bull_and_bear() -> None:
    bull_df = _trending_two_day_series("BULL")
    bull_trades, _ = backtest(bull_df)
    assert len(bull_trades) == 1
    assert bull_trades.iloc[0]["option_side"] == "PE"

    bear_df = _trending_two_day_series("BEAR")
    bear_trades, _ = backtest(bear_df)
    assert len(bear_trades) == 1
    assert bear_trades.iloc[0]["option_side"] == "CE"


def test_filters_block_choppy_low_adx_breakout() -> None:
    day = date(2026, 12, 2)
    df = _standard_session(
        day,
        overrides={
            (9, 30): (25030.0, 25060.0, 25025.0, 25055.0),  # Raw breakout > 25050, but flat history -> low ADX/RSI
        },
    )
    trades, _ = backtest(df)
    assert trades.empty
