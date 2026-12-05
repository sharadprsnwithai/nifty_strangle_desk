"""Strict point-in-time exogenous sequence and snapshot feature builders for NSE and MCX."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ml.kronos_intraday.contracts import SESSION_SPECS

_IST = ZoneInfo("Asia/Kolkata")
_OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class ExogBundle:
    """Point-in-time exogenous sequence tensor and static snapshot vector."""

    seq_tensor: np.ndarray  # (seq_len, 5) float32
    static_vec: np.ndarray  # (7,) float32


def _normalize_trigger_dt(trigger_dt: datetime) -> datetime:
    if trigger_dt.tzinfo is not None:
        return trigger_dt.astimezone(_IST).replace(tzinfo=None)
    return trigger_dt


def _cut_before(df: Optional[pd.DataFrame], trigger_dt: datetime, seq_len: int) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=_OHLCV_COLUMNS)
    tmp = df.copy()
    dt = pd.to_datetime(tmp["date"])
    if isinstance(dt.dtype, pd.DatetimeTZDtype):
        dt = dt.dt.tz_convert(_IST).dt.tz_localize(None)
    tmp["date"] = dt
    cutoff = _normalize_trigger_dt(trigger_dt)
    # Strictly bars whose START < trigger_dt (completed bars only)
    tmp = tmp[tmp["date"] < cutoff].sort_values("date").drop_duplicates("date", keep="last")
    return tmp.tail(seq_len).reset_index(drop=True)


def _pad_1d(arr: np.ndarray, length: int) -> np.ndarray:
    clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(clean) >= length:
        return clean[-length:]
    pad = np.zeros(length - len(clean), dtype=np.float32)
    return np.concatenate([pad, clean])


def _log_ret_series(df: pd.DataFrame, length: int) -> np.ndarray:
    if df.empty or len(df) < 2:
        return np.zeros(length, dtype=np.float32)
    closes = np.clip(df["close"].astype(float).to_numpy(), 1e-6, None)
    rets = np.concatenate([[0.0], np.diff(np.log(closes))])
    return _pad_1d(rets, length)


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
    sym = _cut_before(symbol_15m, trigger_dt, seq_len)
    nif = _cut_before(nifty_15m, trigger_dt, seq_len)
    vix = _cut_before(vix_15m, trigger_dt, seq_len)

    sym_ret = _log_ret_series(sym, seq_len)
    nif_ret = _log_ret_series(nif, seq_len)
    rel_ret = sym_ret - nif_ret
    vix_ret = _log_ret_series(vix, seq_len)
    vol_ratio = _volume_ratio_series(sym, seq_len)

    seq_tensor = np.stack([sym_ret, nif_ret, rel_ret, vix_ret, vol_ratio], axis=1)

    if len(sym) >= 4:
        prev_close = float(sym["close"].iloc[-4])
        open_0915 = float(sym["open"].iloc[-3])
        gap = (open_0915 - prev_close) / max(prev_close, 1e-6)
        orb_range = float(sym["high"].iloc[-3:].max() - sym["low"].iloc[-3:].min())
    else:
        gap = 0.0
        orb_range = 0.0
    orb_atr_ratio = orb_range / max(float(atr14_daily), 1e-6)
    vix_lvl = float(vix["close"].iloc[-1]) / 100.0 if not vix.empty else 0.15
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
    fx = _cut_before(usdinr_15m, trigger_dt, seq_len)
    dxy = _cut_before(dxy_15m, trigger_dt, seq_len)
    peer = _cut_before(peer_15m, trigger_dt, seq_len)

    fut_ret = _log_ret_series(fut, seq_len)
    fx_ret = _log_ret_series(fx, seq_len)
    dxy_ret = _log_ret_series(dxy, seq_len)
    peer_spread_ret = fut_ret - _log_ret_series(peer, seq_len)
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
