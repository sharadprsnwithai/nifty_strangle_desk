"""Per-stock 09:20-09:30 IST ORB + TWAP/EMA/ADX/MTF-RSI signal evaluator for option buying."""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from strategy.directional_orb_desk import compute_adx14, compute_mtf_rsi

_IST = ZoneInfo("Asia/Kolkata")
_EXPECTED_RANGE_BARS = 2


def to_ist_naive(dt: datetime) -> datetime:
    """Convert timezone-aware datetimes to naive IST; leave naive datetimes unchanged."""
    if dt.tzinfo is not None:
        return dt.astimezone(_IST).replace(tzinfo=None)
    return dt


def _resolve_timestamp_column(bars_df: pd.DataFrame) -> str:
    """Resolve the timestamp column name used by Kite or backtest OHLC DataFrames."""
    if "date" in bars_df.columns:
        return "date"
    if "timestamps" in bars_df.columns:
        return "timestamps"
    return str(bars_df.columns[0])


def _to_ist_naive_series(series: pd.Series) -> pd.Series:
    """Normalize tz-aware or mixed datetime series to naive IST before MTF resampling."""
    dts = pd.to_datetime(series)
    if not pd.api.types.is_datetime64_any_dtype(dts):
        dts = pd.to_datetime(dts.map(lambda val: to_ist_naive(val) if isinstance(val, datetime) else val))
    if dts.dt.tz is not None:
        return dts.dt.tz_convert(_IST).dt.tz_localize(None)
    return dts


def _current_5m_bar_start(now_dt: datetime) -> datetime:
    """Return the naive IST start timestamp of the 5-minute bar containing now_dt."""
    naive_now = to_ist_naive(now_dt)
    return naive_now.replace(minute=(naive_now.minute // 5) * 5, second=0, microsecond=0)


def extract_opening_range(
    bars_df: pd.DataFrame,
    target_date: date,
    now_dt: datetime,
    range_start_time: time = time(9, 20),
    range_end_time: time = time(9, 30),
) -> Optional[Tuple[float, float]]:
    """Extract completed 09:20-09:30 opening range (high, low), dropping any forming bar."""
    if bars_df is None or bars_df.empty:
        return None
    ts_col = _resolve_timestamp_column(bars_df)
    dts = _to_ist_naive_series(bars_df[ts_col])
    cur_bar_start = _current_5m_bar_start(now_dt)
    day_mask = (dts.dt.date == target_date) & (dts < cur_bar_start)
    day_bars = bars_df[day_mask]
    if day_bars.empty:
        return None
    day_times = dts[day_mask].dt.time
    range_bars = day_bars[(day_times >= range_start_time) & (day_times < range_end_time)]
    if len(range_bars) == _EXPECTED_RANGE_BARS:
        return float(range_bars["high"].max()), float(range_bars["low"].min())
    return None


def evaluate_stock_orb_signal(
    bars_df: pd.DataFrame,
    target_date: Optional[date] = None,
    range_start_time: time = time(9, 20),
    range_end_time: time = time(9, 30),
    entry_cutoff_time: time = time(15, 0),
    use_trend_filters: bool = True,
    min_adx: float = 20.0,
    use_rsi_filter: bool = True,
    now_dt: Optional[datetime] = None,
    candle_buffer_sec: int = 5,
) -> Optional[Dict[str, Any]]:
    """Evaluate completed 5m stock bars for a 09:20-09:30 ORB option-buying signal.

    Mirrors ``OrbOptionSellerDesk.evaluate_signal`` indicator and candle-completion
    rules while mapping bullish breakouts to ``CE`` and bearish breakdowns to ``PE``.
    """
    if bars_df is None or bars_df.empty:
        return None

    eval_dt: Optional[datetime] = None
    if now_dt is not None:
        naive_now = to_ist_naive(now_dt)
        cur_bar_start = _current_5m_bar_start(naive_now)
        if candle_buffer_sec > 0 and (naive_now - cur_bar_start).total_seconds() < candle_buffer_sec:
            return None
        eval_dt = cur_bar_start

    ts_col = _resolve_timestamp_column(bars_df)
    norm_df = bars_df.copy()
    norm_df[ts_col] = _to_ist_naive_series(norm_df[ts_col])

    df = compute_mtf_rsi(norm_df, now_dt=eval_dt)
    if df.empty:
        return None

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["adx14"] = compute_adx14(df)

    t_date = target_date or df["dt"].dt.date.max()
    day_df = df[df["dt"].dt.date == t_date].sort_values("dt").copy()
    if day_df.empty:
        return None

    day_df["tp"] = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    day_df["twap"] = day_df["tp"].expanding().mean()

    range_bars = day_df[
        (day_df["dt"].dt.time >= range_start_time)
        & (day_df["dt"].dt.time < range_end_time)
    ]
    if len(range_bars) != _EXPECTED_RANGE_BARS:
        return None
    range_high = float(range_bars["high"].max())
    range_low = float(range_bars["low"].min())

    post_range = day_df[
        (day_df["dt"].dt.time >= range_end_time)
        & (day_df["dt"].dt.time < entry_cutoff_time)
    ]
    if post_range.empty:
        return None

    latest = post_range.iloc[-1]
    close_px = float(latest["close"])
    twap = float(latest["twap"])
    ema9 = float(latest["ema9"])
    ema21 = float(latest["ema21"])
    adx14 = float(latest["adx14"])
    rsi5 = float(latest["rsi5"])
    rsi15 = float(latest["rsi15"])
    bar_time_str = latest["dt"].strftime("%H:%M")

    if min_adx > 0 and adx14 < min_adx:
        return None

    specs = (
        (
            "BULL",
            "CE",
            close_px > range_high,
            close_px > twap and ema9 > ema21,
            rsi5 > rsi15 and rsi5 > 50.0,
        ),
        (
            "BEAR",
            "PE",
            close_px < range_low,
            close_px < twap and ema9 < ema21,
            rsi5 < rsi15 and rsi5 < 50.0,
        ),
    )
    for direction, opt_type, orb_ok, trend_ok, rsi_ok in specs:
        if not orb_ok:
            continue
        if use_trend_filters and not trend_ok:
            continue
        if use_rsi_filter and not rsi_ok:
            continue
        return {
            "direction": direction,
            "opt_type": opt_type,
            "spot": close_px,
            "orb_high": range_high,
            "orb_low": range_low,
            "twap": twap,
            "adx14": round(adx14, 1),
            "rsi5": round(rsi5, 1),
            "rsi15": round(rsi15, 1),
            "bar_time": bar_time_str,
        }
    return None
