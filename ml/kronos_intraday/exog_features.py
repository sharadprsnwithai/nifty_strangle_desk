"""Strict point-in-time exogenous sequence and snapshot feature builders for NSE and MCX."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ml.kronos_intraday.contracts import SESSION_SPECS

_IST = ZoneInfo("Asia/Kolkata")
_OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
_BAR_DURATION = pd.Timedelta(minutes=15)


@dataclass(frozen=True)
class ExogBundle:
    """Point-in-time exogenous sequence tensor and static snapshot vector."""

    seq_tensor: np.ndarray  # (seq_len, 5) float32
    static_vec: np.ndarray  # (7,) float32


def _normalize_trigger_dt(trigger_dt: datetime) -> datetime:
    if isinstance(trigger_dt, pd.Timestamp):
        trigger_dt = trigger_dt.to_pydatetime()
    if trigger_dt.tzinfo is not None:
        return trigger_dt.astimezone(_IST).replace(tzinfo=None)
    return trigger_dt


def _cut_before(
    df: Optional[pd.DataFrame],
    trigger_dt: datetime,
    seq_len: Optional[int] = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=_OHLCV_COLUMNS)
    tmp = df.copy()
    dt = pd.to_datetime(tmp["date"])
    if isinstance(dt.dtype, pd.DatetimeTZDtype):
        dt = dt.dt.tz_convert(_IST).dt.tz_localize(None)
    tmp["date"] = dt
    cutoff = _normalize_trigger_dt(trigger_dt)
    # Completed 15m bars only: bar end (start + 15m) must be <= cutoff.
    tmp = (
        tmp[tmp["date"] + _BAR_DURATION <= cutoff]
        .sort_values("date")
        .drop_duplicates("date", keep="last")
    )
    if seq_len is not None:
        tmp = tmp.tail(seq_len)
    return tmp.reset_index(drop=True)


def _pad_1d(arr: np.ndarray, length: int) -> np.ndarray:
    clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(clean) >= length:
        return clean[-length:]
    pad = np.zeros(length - len(clean), dtype=np.float32)
    return np.concatenate([pad, clean])


def _log_ret_array(closes: np.ndarray, length: int) -> np.ndarray:
    if len(closes) < 2:
        return np.zeros(length, dtype=np.float32)
    valid = np.isfinite(closes)
    safe = np.where(valid, np.maximum(closes, 1e-6), np.nan)
    rets = np.concatenate([[0.0], np.diff(np.log(safe))])
    return _pad_1d(rets, length)


def _primary_log_ret_series(df: pd.DataFrame, length: int) -> np.ndarray:
    if df.empty or len(df) < 2:
        return np.zeros(length, dtype=np.float32)
    return _log_ret_array(df["close"].astype(float).to_numpy(), length)


def _aligned_log_ret_from_cut(
    aux_cut: pd.DataFrame,
    primary_dates: pd.DatetimeIndex,
    length: int,
) -> np.ndarray:
    if primary_dates.empty or aux_cut.empty:
        return np.zeros(length, dtype=np.float32)
    aux_close = aux_cut.set_index("date")["close"].astype(float)
    aligned = aux_close.reindex(primary_dates).ffill()
    return _log_ret_array(aligned.to_numpy(dtype=float), length)


def _aligned_log_ret_series(
    aux_df: Optional[pd.DataFrame],
    primary_dates: pd.DatetimeIndex,
    trigger_dt: datetime,
    length: int,
) -> np.ndarray:
    if primary_dates.empty or aux_df is None or aux_df.empty:
        return np.zeros(length, dtype=np.float32)
    return _aligned_log_ret_from_cut(_cut_before(aux_df, trigger_dt), primary_dates, length)


def _compute_nse_gap_and_orb(sym_all: pd.DataFrame, trade_date: date) -> Tuple[float, float]:
    if sym_all.empty:
        return 0.0, 0.0
    bar_dates = sym_all["date"].dt.date
    prior_bars = sym_all[bar_dates < trade_date]
    today_bars = sym_all[bar_dates == trade_date]
    if today_bars.empty:
        return 0.0, 0.0

    orb_bars = today_bars.iloc[:3]
    orb_range = float(orb_bars["high"].astype(float).max() - orb_bars["low"].astype(float).min())
    if prior_bars.empty:
        return 0.0, orb_range

    prev_close = float(prior_bars["close"].iloc[-1])
    open_0915 = float(today_bars["open"].iloc[0])
    gap = (open_0915 - prev_close) / max(prev_close, 1e-6)
    return gap, orb_range


def _volume_ratio_series(df: pd.DataFrame, length: int) -> np.ndarray:
    if df.empty or "volume" not in df.columns:
        return np.zeros(length, dtype=np.float32)
    vol = np.nan_to_num(df["volume"].astype(float).to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.sum(vol)) <= 0.0:
        return np.zeros(length, dtype=np.float32)
    return _pad_1d(vol / (float(np.mean(vol)) + 1e-6), length)


def _opt_float(mapping: Optional[Mapping[str, Any]], key: str, default: float) -> float:
    if not mapping:
        return default
    raw = mapping.get(key)
    return float(raw) if raw is not None else default


def _finite_bundle(seq_tensor: np.ndarray, static_vec: np.ndarray) -> ExogBundle:
    clean_seq = np.nan_to_num(
        seq_tensor.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    clean_static = np.nan_to_num(
        static_vec.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    return ExogBundle(seq_tensor=clean_seq, static_vec=clean_static)


def build_nse_exog_bundle(
    symbol_15m: pd.DataFrame,
    nifty_15m: pd.DataFrame,
    vix_15m: Optional[pd.DataFrame],
    trigger_dt: datetime,
    atr14_daily: float,
    option_snapshot: Optional[Mapping[str, Any]] = None,
    us_overnight_ret: float = 0.0,
) -> ExogBundle:
    """Builds point-in-time (28, 5) sequence and (7,) static vector for NSE equities/index."""
    seq_len = SESSION_SPECS["NSE"].exog_seq_len
    cutoff = _normalize_trigger_dt(trigger_dt)
    sym_all = _cut_before(symbol_15m, trigger_dt)
    sym = sym_all.tail(seq_len).reset_index(drop=True)
    primary_dates = pd.DatetimeIndex(sym["date"])
    vix_all = _cut_before(vix_15m, trigger_dt)

    sym_ret = _primary_log_ret_series(sym, seq_len)
    nif_ret = _aligned_log_ret_series(nifty_15m, primary_dates, trigger_dt, seq_len)
    rel_ret = sym_ret - nif_ret
    vix_ret = _aligned_log_ret_from_cut(vix_all, primary_dates, seq_len)
    vol_ratio = _volume_ratio_series(sym, seq_len)

    seq_tensor = np.stack([sym_ret, nif_ret, rel_ret, vix_ret, vol_ratio], axis=1)

    gap, orb_range = _compute_nse_gap_and_orb(sym_all, cutoff.date())
    orb_atr_ratio = orb_range / max(float(atr14_daily), 1e-6)
    vix_valid = vix_all["close"].dropna() if not vix_all.empty else pd.Series(dtype=float)
    vix_lvl = float(vix_valid.iloc[-1]) / 100.0 if not vix_valid.empty else 0.15
    atm_iv = _opt_float(option_snapshot, "atm_iv", vix_lvl)
    skew_25d = _opt_float(option_snapshot, "skew_25d", 0.0)
    pcr = _opt_float(option_snapshot, "pcr", 1.0)
    static_vec = np.array(
        [gap, orb_atr_ratio, vix_lvl, atm_iv, skew_25d, pcr, float(us_overnight_ret)],
        dtype=np.float32,
    )
    return _finite_bundle(seq_tensor, static_vec)


def build_mcx_exog_bundle(
    futures_15m: pd.DataFrame,
    usdinr_15m: Optional[pd.DataFrame],
    dxy_15m: Optional[pd.DataFrame],
    peer_15m: Optional[pd.DataFrame],
    trigger_dt: datetime,
    calendar_spread_pct: float = 0.0,
    atm_iv: Optional[float] = None,
    hours_to_eia: float = 48.0,
    days_to_expiry: float = 15.0,
) -> ExogBundle:
    """Builds point-in-time (32, 5) sequence and (7,) static vector for MCX commodities."""
    seq_len = SESSION_SPECS["MCX_DAY"].exog_seq_len
    fut = _cut_before(futures_15m, trigger_dt, seq_len)
    primary_dates = pd.DatetimeIndex(fut["date"])

    fut_ret = _primary_log_ret_series(fut, seq_len)
    fx_ret = _aligned_log_ret_series(usdinr_15m, primary_dates, trigger_dt, seq_len)
    dxy_ret = _aligned_log_ret_series(dxy_15m, primary_dates, trigger_dt, seq_len)
    peer_spread_ret = fut_ret - _aligned_log_ret_series(peer_15m, primary_dates, trigger_dt, seq_len)
    vol_ratio = _volume_ratio_series(fut, seq_len)

    seq_tensor = np.stack([fut_ret, fx_ret, dxy_ret, peer_spread_ret, vol_ratio], axis=1)

    trig_ist = _normalize_trigger_dt(trigger_dt)
    minutes_of_day = trig_ist.hour * 60 + trig_ist.minute
    angle = 2.0 * math.pi * (minutes_of_day / 1440.0)
    is_us_overlap = 1.0 if trig_ist.hour >= 18 else 0.0
    iv_val = float(atm_iv) if atm_iv is not None else 0.25
    static_vec = np.array(
        [
            float(calendar_spread_pct),
            iv_val,
            math.sin(angle),
            math.cos(angle),
            is_us_overlap,
            min(float(hours_to_eia), 168.0) / 168.0,
            min(float(days_to_expiry), 60.0) / 60.0,
        ],
        dtype=np.float32,
    )
    return _finite_bundle(seq_tensor, static_vec)
