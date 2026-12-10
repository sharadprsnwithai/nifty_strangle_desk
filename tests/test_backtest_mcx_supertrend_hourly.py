from datetime import date, datetime, time, timedelta
import pandas as pd

from scripts.backtest_mcx_supertrend_hourly import (
    MCX_MINI_CONFIGS,
    McxSupertrendConfig,
    resolve_mcx_monthly_expiry,
    resolve_us_open_ist,
    run_mcx_supertrend_backtest,
)


def test_mcx_mini_specs_present() -> None:
    assert set(MCX_MINI_CONFIGS.keys()) == {"GOLDM", "SILVERM", "CRUDEM"}
    assert MCX_MINI_CONFIGS["CRUDEM"].spec.lot_size == 10
    assert MCX_MINI_CONFIGS["SILVERM"].spec.lot_size == 5
    assert MCX_MINI_CONFIGS["GOLDM"].spec.lot_size == 10


def test_resolve_mcx_monthly_expiry_rolls_near_expiry() -> None:
    near = resolve_mcx_monthly_expiry(date(2026, 11, 18), expiry_day=19)
    assert near.month == 12
    far = resolve_mcx_monthly_expiry(date(2026, 11, 5), expiry_day=19)
    assert far.month == 11


def test_mcx_supertrend_backtest_entry_flip_and_eod() -> None:
    rows = []
    start_day = datetime(2026, 11, 2, 9, 0)
    for d_idx in range(4):
        day_start = start_day + timedelta(days=d_idx)
        for h in range(14):  # 09:00 .. 22:00
            ts = day_start + timedelta(hours=h)
            if d_idx < 3:
                price = 6000.0 + d_idx * 80.0 + h * 4.0
            else:
                price = 6300.0 if h < 4 else 5700.0
            rows.append(
                {
                    "date": ts,
                    "open": price,
                    "high": price + 20.0,
                    "low": price - 20.0,
                    "close": price,
                    "volume": 100,
                }
            )

    bars = pd.DataFrame(rows)
    cfg = McxSupertrendConfig(symbol="CRUDEM", st_period=5, st_multiplier=1.5, lots=2, months=1)
    legs_df, daily_df, summary = run_mcx_supertrend_backtest(bars, cfg)

    assert not legs_df.empty
    assert summary.trading_days == 4
    day4 = legs_df[legs_df["trade_date"] == date(2026, 11, 5)]
    assert len(day4) == 2
    assert day4.iloc[0]["opt_type"] == "PE"
    assert day4.iloc[0]["exit_reason"] == "ST_FLIP"
    assert day4.iloc[1]["opt_type"] == "CE"
    assert day4.iloc[1]["exit_reason"] in ("EOD_CUTOFF", "SESSION_END")


def test_resolve_us_open_ist_dst_and_std() -> None:
    assert resolve_us_open_ist(date(2026, 8, 10)) == time(19, 0)
    assert resolve_us_open_ist(date(2026, 11, 10)) == time(20, 0)


def test_us_open_only_enters_at_us_open_ist() -> None:
    rows = []
    start_day = datetime(2026, 8, 10, 9, 0)  # EDT -> US open at 19:00 IST
    for d_idx in range(3):
        day_start = start_day + timedelta(days=d_idx)
        for h in range(14):
            price = 6000.0 + d_idx * 30.0 + h * 2.0
            rows.append(
                {
                    "date": day_start + timedelta(hours=h),
                    "open": price,
                    "high": price + 15.0,
                    "low": price - 15.0,
                    "close": price,
                    "volume": 100,
                }
            )
    cfg = McxSupertrendConfig(symbol="CRUDEM", st_period=5, st_multiplier=1.5, lots=2, months=1, us_open_only=True)
    legs_df, _, _ = run_mcx_supertrend_backtest(pd.DataFrame(rows), cfg)
    assert not legs_df.empty
    assert all(pd.to_datetime(legs_df["entry_time"]).dt.hour >= 19)
