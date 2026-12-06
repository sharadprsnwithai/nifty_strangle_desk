from datetime import date, datetime, timedelta
import sys

import pandas as pd
import pytest

from ml.kronos_intraday.data_builder import (
    PreparedSeries,
    build_kronos_frame,
    compute_prior_completed_atr14,
    compute_session_anchor,
    stitch_continuous_futures,
)


def test_build_kronos_frame_index_zero_pads_and_equity_synthesizes_amount():
    grid = pd.Series([datetime(2026, 12, 5, 9, 15) + timedelta(minutes=15 * i) for i in range(5)])
    df = pd.DataFrame(
        {
            "date": grid,
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [102.0, 103.0, 104.0, 105.0, 106.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [101.0, 102.0, 103.0, 104.0, 105.0],
            "volume": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    idx_out, miss_idx = build_kronos_frame(df, grid, is_index=True)
    assert miss_idx == 0
    assert list(idx_out.columns) == ["open", "high", "low", "close", "volume", "amount"]
    assert (idx_out["volume"] == 0.0).all()
    assert (idx_out["amount"] == 0.0).all()

    eq_out, miss_eq = build_kronos_frame(df, grid, is_index=False, point_multiplier=10.0)
    assert miss_eq == 0
    expected_amt_0 = ((102.0 + 99.0 + 101.0) / 3.0) * 10.0 * 10.0
    assert eq_out["amount"].iloc[0] == pytest.approx(expected_amt_0)


def test_build_kronos_frame_rejects_more_than_three_missing_bars():
    grid = pd.Series([datetime(2026, 12, 5, 9, 15) + timedelta(minutes=15 * i) for i in range(10)])
    sparse = pd.DataFrame(
        {
            "date": grid.iloc[:5],
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "volume": [100.0] * 5,
        }
    )
    with pytest.raises(ValueError, match="DATA_INCOMPLETE"):
        build_kronos_frame(sparse, grid, is_index=False, max_missing_bars=3)


def test_build_kronos_frame_fills_within_limit_and_rejects_missing_last_bar():
    grid = pd.Series([datetime(2026, 12, 5, 9, 15) + timedelta(minutes=15 * i) for i in range(5)])
    # Missing bar 1 and 2 (<= 3), last bar present
    partial = pd.DataFrame(
        {
            "date": [grid.iloc[0], grid.iloc[3], grid.iloc[4]],
            "open": [100.0, 103.0, 104.0],
            "high": [101.0, 104.0, 105.0],
            "low": [99.0, 102.0, 103.0],
            "close": [100.5, 103.5, 104.5],
            "volume": [50.0, 60.0, 70.0],
        }
    )
    filled, missing = build_kronos_frame(partial, grid, is_index=False, max_missing_bars=3)
    assert missing == 2
    assert len(filled) == 5
    assert filled["close"].iloc[1] == pytest.approx(100.5)
    assert filled["volume"].iloc[1] == pytest.approx(0.0)
    assert filled["amount"].iloc[1] == pytest.approx(0.0)

    # Missing last bar (only 1 missing bar, <= 3) must still fail
    missing_last = partial.iloc[:2].copy()
    with pytest.raises(ValueError, match="DATA_INCOMPLETE"):
        build_kronos_frame(missing_last, grid.iloc[:3], is_index=False, max_missing_bars=3)


def test_stitch_continuous_futures_eliminates_contango_roll_gap():
    t0 = datetime(2026, 11, 20, 9, 0)
    prev = pd.DataFrame(
        {
            "date": [t0, t0 + timedelta(minutes=15)],
            "open": [5000.0, 5010.0],
            "high": [5020.0, 5030.0],
            "low": [4990.0, 5000.0],
            "close": [5010.0, 5020.0],
            "volume": [100.0, 120.0],
        }
    )
    # Front contract opens at +80 contango shift at the same timestamp
    front = pd.DataFrame(
        {
            "date": [t0 + timedelta(minutes=15), t0 + timedelta(minutes=30)],
            "open": [5090.0, 5100.0],
            "high": [5110.0, 5120.0],
            "low": [5080.0, 5090.0],
            "close": [5100.0, 5110.0],
            "volume": [200.0, 210.0],
        }
    )
    stitched = stitch_continuous_futures(front_df=front, prev_df=prev)
    assert len(stitched) == 3
    # First bar adjusted by +80 so no artificial roll jump exists
    assert stitched["close"].iloc[0] == pytest.approx(5090.0)
    assert stitched["close"].iloc[1] == pytest.approx(5100.0)


def test_stitch_continuous_futures_non_overlapping_uses_open_to_prev_close():
    t0 = datetime(2026, 11, 20, 9, 0)
    prev = pd.DataFrame(
        {
            "date": [t0],
            "open": [5000.0],
            "high": [5020.0],
            "low": [4990.0],
            "close": [5010.0],
            "volume": [100.0],
        }
    )
    front = pd.DataFrame(
        {
            "date": [t0 + timedelta(minutes=15)],
            "open": [5060.0],
            "high": [5070.0],
            "low": [5050.0],
            "close": [5065.0],
            "volume": [200.0],
        }
    )
    stitched = stitch_continuous_futures(front_df=front, prev_df=prev)
    assert len(stitched) == 2
    # Shift = front.open[0] (5060) - prev.close[-1] (5010) = +50
    assert stitched["close"].iloc[0] == pytest.approx(5060.0)
    assert stitched["close"].iloc[1] == pytest.approx(5065.0)


def test_session_anchor_uses_twap_for_index_and_vwap_for_stocks():
    bars = pd.DataFrame(
        {
            "high": [102.0, 108.0],
            "low": [98.0, 104.0],
            "close": [100.0, 106.0],
            "volume": [100.0, 300.0],
        }
    )
    t_kind, twap = compute_session_anchor(bars, is_index=True)
    v_kind, vwap = compute_session_anchor(bars, is_index=False)
    assert t_kind == "TWAP"
    assert twap == pytest.approx((100.0 + 106.0) / 2.0)
    assert v_kind == "VWAP"
    assert vwap == pytest.approx((100.0 * 100.0 + 106.0 * 300.0) / 400.0)

    # Zero-volume fallback to TWAP even when is_index=False
    zero_vol_bars = bars.assign(volume=0.0)
    z_kind, z_val = compute_session_anchor(zero_vol_bars, is_index=False)
    assert z_kind == "TWAP"
    assert z_val == pytest.approx((100.0 + 106.0) / 2.0)


def test_prior_completed_atr14_excludes_today_bar():
    dates = [date(2026, 11, 1) + timedelta(days=i) for i in range(20)]
    daily = pd.DataFrame(
        {
            "date": dates,
            "high": [110.0] * 19 + [500.0],  # huge uncompleted today bar must be excluded
            "low": [100.0] * 19 + [50.0],
            "close": [105.0] * 20,
        }
    )
    atr = compute_prior_completed_atr14(daily, trade_date=dates[-1])
    assert atr == pytest.approx(10.0)


def test_prepared_series_and_no_heavy_ml_imports():
    grid = pd.Series([datetime(2026, 12, 5, 9, 15) + timedelta(minutes=15 * i) for i in range(3)])
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [0.0, 0.0, 0.0],
            "amount": [0.0, 0.0, 0.0],
        }
    )
    ps = PreparedSeries(
        symbol="NIFTY 50",
        x_df=df,
        x_timestamp=grid,
        S0=102.5,
        ref_anchor_type="TWAP",
        ref_anchor=101.0,
        atr14_daily=150.0,
        missing_bars=0,
    )
    assert ps.symbol == "NIFTY 50"
    assert "torch" not in sys.modules
    assert "lightgbm" not in sys.modules


def test_build_kronos_frame_index_without_volume_column_fills_missing_bar():
    grid = pd.Series([datetime(2026, 12, 5, 9, 15) + timedelta(minutes=15 * i) for i in range(5)])
    # Index feed without a "volume" column and with 1 missing bar (bar 1)
    partial_idx = pd.DataFrame(
        {
            "date": [grid.iloc[0], grid.iloc[2], grid.iloc[3], grid.iloc[4]],
            "open": [24000.0, 24020.0, 24030.0, 24040.0],
            "high": [24010.0, 24030.0, 24040.0, 24050.0],
            "low": [23990.0, 24010.0, 24020.0, 24030.0],
            "close": [24005.0, 24025.0, 24035.0, 24045.0],
        }
    )
    out, missing = build_kronos_frame(partial_idx, grid, is_index=True, max_missing_bars=3)
    assert missing == 1
    assert len(out) == 5
    assert list(out.columns) == ["open", "high", "low", "close", "volume", "amount"]
    assert out["close"].iloc[1] == pytest.approx(24005.0)
    assert (out["volume"] == 0.0).all()
    assert (out["amount"] == 0.0).all()
