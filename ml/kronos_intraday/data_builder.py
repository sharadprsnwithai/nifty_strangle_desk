"""512-bar Kronos OHLCV preparation, amount synthesis, MCX roll stitching, and anchors."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Tuple

import numpy as np
import pandas as pd

from ml.kronos_intraday.contracts import KRONOS_COLUMNS

_OHLC_COLUMNS: Tuple[str, ...] = ("open", "high", "low", "close")


@dataclass(frozen=True)
class PreparedSeries:
    """Prepared 512-bar OHLCVA input frame and session metadata for one symbol."""

    symbol: str
    x_df: pd.DataFrame
    x_timestamp: pd.Series
    S0: float
    ref_anchor_type: str
    ref_anchor: float
    atr14_daily: float
    missing_bars: int


def _normalize_dt_series(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series)
    if isinstance(dt.dtype, pd.DatetimeTZDtype):
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return dt


def stitch_continuous_futures(front_df: pd.DataFrame, prev_df: pd.DataFrame) -> pd.DataFrame:
    """Back-adjusts prev_df onto front_df using additive overlap adjustment at the roll seam."""
    if prev_df.empty:
        return front_df.copy()
    if front_df.empty:
        return prev_df.copy()

    f = front_df.copy()
    p = prev_df.copy()
    f["date"] = _normalize_dt_series(f["date"])
    p["date"] = _normalize_dt_series(p["date"])
    f = f.sort_values("date").drop_duplicates("date", keep="last")
    p = p.sort_values("date").drop_duplicates("date", keep="last")

    first_front_dt = f["date"].iloc[0]
    overlap = p[p["date"] == first_front_dt]
    if not overlap.empty:
        roll_shift = float(f["close"].iloc[0]) - float(overlap["close"].iloc[-1])
    else:
        prior = p[p["date"] < first_front_dt]
        if prior.empty:
            return f.reset_index(drop=True)
        roll_shift = float(f["open"].iloc[0]) - float(prior["close"].iloc[-1])

    hist = p[p["date"] < first_front_dt].copy()
    for col in _OHLC_COLUMNS:
        hist[col] = hist[col].astype(float) + roll_shift
    return pd.concat([hist, f], ignore_index=True).sort_values("date").reset_index(drop=True)


def build_kronos_frame(
    candles_df: pd.DataFrame,
    expected_grid: pd.Series,
    is_index: bool,
    point_multiplier: float = 1.0,
    max_missing_bars: int = 3,
) -> Tuple[pd.DataFrame, int]:
    """Aligns candles to an exact expected grid, fills <= max_missing_bars, and synthesizes amount."""
    grid = _normalize_dt_series(expected_grid).reset_index(drop=True)
    if grid.empty:
        raise ValueError("DATA_INCOMPLETE: expected_grid cannot be empty")
    if candles_df.empty:
        raise ValueError("DATA_INCOMPLETE: candles_df is empty")

    src = candles_df.copy()
    src["date"] = _normalize_dt_series(src["date"])
    src = src.sort_values("date").drop_duplicates("date", keep="last").set_index("date")

    aligned = src.reindex(grid)
    missing_mask = aligned["close"].isna()
    missing_count = int(missing_mask.sum())
    if missing_count > max_missing_bars or bool(missing_mask.iloc[-1]):
        raise ValueError(
            f"DATA_INCOMPLETE: missing={missing_count} (max={max_missing_bars}), "
            f"last_bar_missing={bool(missing_mask.iloc[-1])}"
        )

    if missing_count > 0:
        filled_close = aligned["close"].ffill().bfill()
        for col in _OHLC_COLUMNS:
            aligned[col] = aligned[col].fillna(filled_close)
        if not is_index and "volume" in aligned.columns:
            aligned["volume"] = aligned["volume"].fillna(0.0)

    out = pd.DataFrame(index=range(len(grid)))
    for col in _OHLC_COLUMNS:
        out[col] = aligned[col].astype(float).to_numpy()

    if is_index:
        out["volume"] = 0.0
        out["amount"] = 0.0
    else:
        if "volume" not in aligned.columns:
            raise ValueError(
                "DATA_INCOMPLETE: missing required 'volume' column for non-index instrument"
            )
        vol = aligned["volume"].fillna(0.0).astype(float).to_numpy()
        typical = (out["high"].to_numpy() + out["low"].to_numpy() + out["close"].to_numpy()) / 3.0
        out["volume"] = vol
        out["amount"] = typical * vol * float(point_multiplier)

    return out[list(KRONOS_COLUMNS)], missing_count


def compute_session_anchor(session_bars_df: pd.DataFrame, is_index: bool) -> Tuple[str, float]:
    """Computes intraday TWAP for zero-volume indices and VWAP for volume-bearing instruments."""
    if session_bars_df.empty:
        raise ValueError("session_bars_df cannot be empty")
    typical = (
        session_bars_df["high"].astype(float)
        + session_bars_df["low"].astype(float)
        + session_bars_df["close"].astype(float)
    ) / 3.0
    if is_index:
        return "TWAP", float(typical.mean())

    vol = session_bars_df["volume"].fillna(0.0).astype(float)
    total_vol = float(vol.sum())
    if total_vol <= 0.0:
        return "TWAP", float(typical.mean())
    return "VWAP", float((typical * vol).sum() / total_vol)


def compute_prior_completed_atr14(daily_df: pd.DataFrame, trade_date: date, period: int = 14) -> float:
    """Computes 14-day ATR strictly over completed daily bars before trade_date (zero lookahead)."""
    df = daily_df.copy()
    dates = pd.to_datetime(df["date"]).dt.date
    completed = df[dates < trade_date].sort_values("date").reset_index(drop=True)
    if len(completed) < 2:
        raise ValueError(f"Insufficient completed daily bars ({len(completed)}) for ATR")

    high = completed["high"].astype(float).to_numpy()
    low = completed["low"].astype(float).to_numpy()
    prev_close = completed["close"].astype(float).shift(1).to_numpy()
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - prev_close[1:]), np.abs(low[1:] - prev_close[1:])),
    )
    sample = tr[-period:] if len(tr) >= period else tr
    return float(np.mean(sample))
