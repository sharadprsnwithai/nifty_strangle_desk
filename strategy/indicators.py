"""Shared technical indicators for NIFTY 50 intraday desks."""
from __future__ import annotations

from datetime import datetime
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

_IST = ZoneInfo("Asia/Kolkata")

NIFTY_INDEX_TOKEN = 256265


def compute_rsi14(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder 14-period RSI on a price series."""
    s = series.astype(float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_mtf_rsi(df_5m: pd.DataFrame, now_dt: Optional[datetime] = None) -> pd.DataFrame:
    """
    Compute completed-candle 5m RSI(14) and 15m RSI(14) on 5m bars using prior days' history.
    Drops any still-forming 5m/15m bar when now_dt is provided.
    """
    df = df_5m.copy()
    ts_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else df.columns[0])
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert(_IST).dt.tz_localize(None)

    if now_dt is not None:
        cur_5m_start = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
        df = df[df["dt"] < cur_5m_start]
    if df.empty:
        return df

    df = df.sort_values("dt").drop_duplicates(subset=["dt"], keep="last").reset_index(drop=True)
    df["rsi5"] = compute_rsi14(df["close"], 14)

    df_idx = df.set_index("dt")
    df_15m = df_idx.resample("15min").agg({"close": "last"}).dropna().reset_index()
    if now_dt is not None:
        cur_15m_start = now_dt.replace(minute=(now_dt.minute // 15) * 15, second=0, microsecond=0, tzinfo=None)
        df_15m = df_15m[df_15m["dt"] < cur_15m_start]

    if df_15m.empty:
        df["rsi15"] = 50.0
        return df

    df_15m["rsi15"] = compute_rsi14(df_15m["close"], 14)
    df_15m["close_dt"] = df_15m["dt"] + pd.Timedelta(minutes=15)
    df["bar_close_dt"] = df["dt"] + pd.Timedelta(minutes=5)
    df = pd.merge_asof(
        df.sort_values("bar_close_dt"),
        df_15m[["close_dt", "rsi15"]].sort_values("close_dt"),
        left_on="bar_close_dt",
        right_on="close_dt",
        direction="backward",
    )
    df["rsi15"] = df["rsi15"].ffill().fillna(50.0)
    return df


def compute_adx14(df: pd.DataFrame) -> pd.Series:
    """Compute 14-period Wilder ADX on OHLC bars."""
    high, low, close_s = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    prev_close = close_s.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0)


def compute_supertrend(
    df: pd.DataFrame,
    period: int = 10,
    multiplier: float = 3.0,
) -> Tuple[pd.Series, pd.Series]:
    """Compute standard Wilder ATR Supertrend returning (st_val, st_dir in {+1, -1})."""
    if period <= 0:
        raise ValueError(f"period must be positive, got {period}")
    if multiplier <= 0:
        raise ValueError(f"multiplier must be positive, got {multiplier}")

    n = len(df)
    if n == 0:
        return pd.Series(dtype=float, index=df.index), pd.Series(dtype=int, index=df.index)

    high = df["high"].astype(float).to_numpy()
    low = df["low"].astype(float).to_numpy()
    close = df["close"].astype(float).to_numpy()

    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()

    hl2 = 0.5 * (high + low)
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    upper = np.copy(upper_basic)
    lower = np.copy(lower_basic)
    st_val = np.zeros(n, dtype=float)
    st_dir = np.ones(n, dtype=int)

    for i in range(1, n):
        upper[i] = (
            upper_basic[i]
            if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1])
            else upper[i - 1]
        )
        lower[i] = (
            lower_basic[i]
            if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1])
            else lower[i - 1]
        )

        if st_dir[i - 1] == 1:
            if close[i] < lower[i]:
                st_dir[i] = -1
                st_val[i] = upper[i]
            else:
                st_dir[i] = 1
                st_val[i] = lower[i]
        else:
            if close[i] > upper[i]:
                st_dir[i] = 1
                st_val[i] = lower[i]
            else:
                st_dir[i] = -1
                st_val[i] = upper[i]

    st_val[0] = lower[0]
    return pd.Series(st_val, index=df.index), pd.Series(st_dir, index=df.index)
