"""Pure MCX Bullion contract resolution, regime/IV gating, Donchian breakout, and ATR Chandelier signals."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from strategy.mcx_spreads.signals import (
    McxContractPair,
    _coerce_date,
    extract_bid_ask_oi,
    find_option_tradingsymbol,
)

_IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class DailyRegimeContext:
    """Strictly causal prior-day macro regime, IV percentile gate, and basis scale."""

    bull_regime: bool
    bear_regime: bool
    est_iv: float
    iv_q80: float
    iv_ok: bool
    prev_cont_close: float


@dataclass(frozen=True)
class BreakoutCandidate:
    """Validated MCX Bullion long-option entry candidate ready for execution."""

    symbol: str
    direction: str  # BULL | BEAR
    opt_type: str  # CE | PE
    opt_tsym: str
    strike: float
    opt_expiry: date
    fut_symbol: str
    fut_token: int
    dte_cal: int
    bid: float
    ask: float
    oi: int
    spot: float
    atr14: float
    est_iv: float
    iv_q80: float
    signal_bar_ts: str


def resolve_option_and_futures(
    instruments: Sequence[Dict[str, Any]],
    symbol: str,
    today: date,
    min_dte: int = 8,
) -> Optional[McxContractPair]:
    """Select earliest CE/PE expiry with calendar DTE >= min_dte paired with nearest valid FUT."""
    sym_u = symbol.upper()
    opt_expiries: List[date] = []
    futs: List[Tuple[date, str, int]] = []

    for row in instruments:
        if str(row.get("name", "")).upper() != sym_u:
            continue
        itype = str(row.get("instrument_type", "")).upper()
        exp = _coerce_date(row.get("expiry"))
        if exp is None:
            continue
        if itype in ("CE", "PE"):
            if (exp - today).days >= min_dte:
                opt_expiries.append(exp)
        elif itype == "FUT":
            tsym = str(row.get("tradingsymbol", "")).strip()
            tok = int(row.get("instrument_token", 0) or 0)
            if tsym and tok > 0:
                futs.append((exp, tsym, tok))

    if not opt_expiries or not futs:
        return None

    target_opt_exp = min(opt_expiries)
    eligible_futs = sorted((item for item in futs if item[0] >= target_opt_exp), key=lambda x: x[0])
    if not eligible_futs:
        eligible_futs = sorted(futs, key=lambda x: x[0])

    fut_exp, fut_tsym, fut_tok = eligible_futs[0]
    prefixed_fut = fut_tsym if ":" in fut_tsym else f"MCX:{fut_tsym}"
    return McxContractPair(
        opt_expiry=target_opt_exp,
        fut_symbol=prefixed_fut,
        fut_expiry=fut_exp,
        fut_token=fut_tok,
    )


def solve_itm_strike(
    spot: float,
    opt_type: str,
    strike_step: float,
    itm_steps: int = 1,
) -> float:
    """Compute 1-ITM strike (or ATM when itm_steps=0) rounded to strike_step."""
    opt_u = opt_type.upper()
    if opt_u not in ("CE", "PE"):
        raise ValueError(f"opt_type must be CE or PE, got {opt_type!r}")
    if spot <= 0 or strike_step <= 0:
        raise ValueError(f"spot and strike_step must be positive, got {spot}, {strike_step}")
    atm = float(round(spot / strike_step) * strike_step)
    if opt_u == "CE":
        return float(atm - itm_steps * strike_step)
    return float(atm + itm_steps * strike_step)


def validate_long_option_liquidity(
    opt_quote: Dict[str, Any],
    max_spread_pct: float = 0.015,
    min_oi: int = 100,
    min_premium: float = 5.0,
) -> Tuple[bool, str, float, float, int]:
    """Verify bid-ask tightness, minimum OI, and non-trivial premium before buying."""
    bid, ask, oi = extract_bid_ask_oi(opt_quote)
    if bid <= 0 or ask <= 0 or ask < bid:
        return False, f"Invalid depth bid={bid} ask={ask}", bid, ask, oi
    mid = 0.5 * (bid + ask)
    spread_pct = (ask - bid) / mid if mid > 0 else 1.0
    if spread_pct > max_spread_pct:
        return False, f"Wide spread {spread_pct:.3%} > {max_spread_pct:.3%}", bid, ask, oi
    if oi < min_oi:
        return False, f"Low OI {oi} < {min_oi}", bid, ask, oi
    if ask < min_premium:
        return False, f"Option ask {ask:.2f} < minimum {min_premium:.2f}", bid, ask, oi
    return True, "OK", bid, ask, oi


def evaluate_daily_regime_and_iv(
    daily_bars: Sequence[Dict[str, Any]],
    today: date,
    iv_ratio_to_hv20: float,
    default_iv: float,
    iv_percentile_cap: float = 0.80,
) -> Optional[DailyRegimeContext]:
    """Compute prior-day EMA(40) trend regime and rolling 60-day IV percentile cap."""
    rows: List[Tuple[date, float]] = []
    for bar in daily_bars:
        bar_date = _coerce_date(bar.get("date"))
        close_val = float(bar.get("close", 0.0) or 0.0)
        if bar_date is not None and bar_date < today and close_val > 0:
            rows.append((bar_date, close_val))

    if len(rows) < 42:
        return None

    df = pd.DataFrame(rows, columns=["trade_date", "close"]).drop_duplicates("trade_date").sort_values("trade_date")
    closes = df["close"].astype(float)
    ema40 = closes.ewm(span=40, adjust=False).mean()

    prev_close = float(closes.iloc[-1])
    prev_ema40 = float(ema40.iloc[-1])
    bull_regime = prev_close > prev_ema40
    bear_regime = prev_close < prev_ema40

    log_ret = np.log(closes / closes.shift(1))
    hv20 = log_ret.rolling(20, min_periods=5).std() * math.sqrt(252.0)
    est_iv_series = (hv20 * iv_ratio_to_hv20).clip(0.10, 0.70).fillna(default_iv)
    est_iv = float(est_iv_series.iloc[-1])

    # Trailing 60 prior days up to yesterday-1 for strict quantile comparison
    hist_iv = est_iv_series.iloc[:-1].tail(60)
    iv_q80 = float(hist_iv.quantile(iv_percentile_cap)) if len(hist_iv) >= 15 else est_iv
    iv_ok = est_iv <= iv_q80

    return DailyRegimeContext(
        bull_regime=bull_regime,
        bear_regime=bear_regime,
        est_iv=round(est_iv, 4),
        iv_q80=round(iv_q80, 4),
        iv_ok=iv_ok,
        prev_cont_close=prev_close,
    )


def _normalize_completed_intraday_bars(
    bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
    bar_minutes: int,
    basis_factor: float = 1.0,
) -> pd.DataFrame:
    """Convert raw Kite candle dicts into completed IST OHLC bars scaled by causal basis_factor."""
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame(list(bars))
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    dt = pd.to_datetime(df["date"])
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert(_IST).dt.tz_localize(None)
    df["dt"] = dt
    df = df.sort_values("dt").drop_duplicates("dt").reset_index(drop=True)

    # Filter out currently forming (incomplete) candle
    cutoff = now_ist.replace(tzinfo=None) - timedelta(minutes=bar_minutes)
    df = df[df["dt"] <= cutoff].copy()
    if df.empty:
        return pd.DataFrame()

    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float) * float(basis_factor)
    return df.reset_index(drop=True)


def compute_causal_basis_factor(
    raw_intraday_bars: Sequence[Dict[str, Any]],
    today: date,
    prev_cont_close: float,
) -> float:
    """Compute yesterday's continuous-to-active futures close ratio (clamped safely)."""
    if prev_cont_close <= 0 or not raw_intraday_bars:
        return 1.0
    prior_closes: List[Tuple[datetime, float]] = []
    for bar in raw_intraday_bars:
        dt_val = bar.get("date")
        ts = pd.Timestamp(dt_val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(_IST).tz_localize(None)
        if ts.date() < today:
            c = float(bar.get("close", 0.0) or 0.0)
            if c > 0:
                prior_closes.append((ts.to_pydatetime(), c))
    if not prior_closes:
        return 1.0
    prior_closes.sort(key=lambda x: x[0])
    act_prev = prior_closes[-1][1]
    if act_prev <= 0:
        return 1.0
    ratio = prev_cont_close / act_prev
    return max(0.85, min(1.15, ratio))


def compute_intraday_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach Wilder ATR(14) and Wilder ADX(14) to normalized OHLC bars."""
    out = df.copy()
    high = out["high"]
    low = out["low"]
    close = out["close"]
    prev_c = close.shift(1)

    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    up = high.diff()
    dn = -low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0.0), up, 0.0), index=out.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0.0), dn, 0.0), index=out.index)
    pdi = 100.0 * pdm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr14.replace(0.0, np.nan)
    mdi = 100.0 * mdm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr14.replace(0.0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    adx14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    out["tr"] = tr
    out["atr14"] = atr14
    out["adx14"] = adx14
    return out


def evaluate_breakout_signal(
    raw_intraday_bars: Sequence[Dict[str, Any]],
    regime: DailyRegimeContext,
    is_intraday: bool,
    now_ist: datetime,
    today: date,
) -> Optional[Tuple[str, float, float, str]]:
    """Return (direction, spot_close, atr14, bar_ts_iso) if latest completed candle triggers fresh breakout."""
    if not regime.iv_ok:
        return None
    if not regime.bull_regime and not regime.bear_regime:
        return None

    bar_minutes = 60 if is_intraday else 15
    don_bars = 40 if is_intraday else 220

    basis_factor = compute_causal_basis_factor(raw_intraday_bars, today, regime.prev_cont_close)
    df = _normalize_completed_intraday_bars(raw_intraday_bars, now_ist, bar_minutes, basis_factor)
    if len(df) < don_bars + 5:
        return None

    ind = compute_intraday_indicators(df)
    don_hi = ind["high"].shift(1).rolling(don_bars).max()
    don_lo = ind["low"].shift(1).rolling(don_bars).min()

    mins = ind["dt"].dt.hour * 60 + ind["dt"].dt.minute
    if is_intraday:
        win_ok = (mins >= 15 * 60 + 30) & (mins <= 20 * 60 + 30)
    else:
        win_ok = (mins >= 10 * 60) & (mins <= 21 * 60)

    rng = (ind["high"] - ind["low"]).replace(0.0, np.nan)
    impulse = (ind["tr"] >= 1.15 * ind["atr14"]) & ((ind["close"] - ind["open"]).abs() >= 0.50 * rng)
    adx_rising = ind["adx14"] > ind["adx14"].shift(1)

    l_cond = win_ok & regime.bull_regime & (ind["close"] > don_hi) & impulse & adx_rising
    s_cond = win_ok & regime.bear_regime & (ind["close"] < don_lo) & impulse & adx_rising

    last_idx = len(ind) - 1
    prev_idx = last_idx - 1
    bar_ts_iso = ind["dt"].iloc[last_idx].isoformat()
    spot_close = float(ind["close"].iloc[last_idx])
    atr_val = float(ind["atr14"].iloc[last_idx])

    if bool(l_cond.iloc[last_idx]) and not bool(l_cond.iloc[prev_idx]):
        return "BULL", spot_close, atr_val, bar_ts_iso
    if bool(s_cond.iloc[last_idx]) and not bool(s_cond.iloc[prev_idx]):
        return "BEAR", spot_close, atr_val, bar_ts_iso
    return None


def evaluate_chandelier_on_completed_bars(
    raw_intraday_bars: Sequence[Dict[str, Any]],
    entry_bar_ts: str,
    last_checked_bar_ts: str,
    opt_type: str,
    best_spot: float,
    atr_mult: float,
    now_ist: datetime,
    is_intraday: bool,
    today: date,
    prev_cont_close: float,
) -> Tuple[bool, float, int, str]:
    """Process any newly completed bars since entry and check ATR Chandelier trailing stop.

    Returns `(triggered, updated_best_spot, new_bars_count, latest_bar_ts_iso)`.
    """
    bar_minutes = 60 if is_intraday else 15
    basis_factor = compute_causal_basis_factor(raw_intraday_bars, today, prev_cont_close)
    df = _normalize_completed_intraday_bars(raw_intraday_bars, now_ist, bar_minutes, basis_factor)
    if df.empty:
        return False, best_spot, 0, last_checked_bar_ts

    ind = compute_intraday_indicators(df)
    entry_dt = pd.Timestamp(entry_bar_ts).tz_localize(None) if entry_bar_ts else ind["dt"].iloc[-1]
    last_dt = pd.Timestamp(last_checked_bar_ts).tz_localize(None) if last_checked_bar_ts else entry_dt

    new_bars = ind[ind["dt"] > last_dt]
    if new_bars.empty:
        return False, best_spot, 0, last_checked_bar_ts

    cur_best = best_spot
    bars_count = 0
    latest_ts = last_checked_bar_ts
    opt_u = opt_type.upper()

    for _, row in new_bars.iterrows():
        bars_count += 1
        latest_ts = row["dt"].isoformat()
        atr_val = float(row["atr14"]) if pd.notna(row["atr14"]) else 0.0
        if opt_u == "CE":
            cur_best = max(cur_best, float(row["high"])) if cur_best > 0 else float(row["high"])
            if atr_val > 0 and float(row["close"]) <= cur_best - atr_mult * atr_val:
                return True, cur_best, bars_count, latest_ts
        else:
            cur_best = min(cur_best, float(row["low"])) if cur_best > 0 else float(row["low"])
            if atr_val > 0 and float(row["close"]) >= cur_best + atr_mult * atr_val:
                return True, cur_best, bars_count, latest_ts

    return False, cur_best, bars_count, latest_ts


__all__ = [
    "BreakoutCandidate",
    "DailyRegimeContext",
    "compute_causal_basis_factor",
    "compute_intraday_indicators",
    "evaluate_breakout_signal",
    "evaluate_chandelier_on_completed_bars",
    "evaluate_daily_regime_and_iv",
    "find_option_tradingsymbol",
    "resolve_option_and_futures",
    "solve_itm_strike",
    "validate_long_option_liquidity",
]
