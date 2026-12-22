"""Pure 0-DTE gamma-blast signal detection, contract selection, and exit evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from strategy.indicators import compute_adx14
from strategy.mcx_option_buyer.signals import validate_long_option_liquidity
from strategy.mcx_spreads.signals import _coerce_date

_IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class SpotCoilBreakout:
    """Completed-1m spot squeeze breakout signal."""

    direction: str  # BULL | BEAR
    opt_type: str  # CE | PE
    spot_close: float
    coil_high: float
    coil_low: float
    coil_range_pct: float
    ema9: float
    ema21: float
    twap: float
    bar_ts_iso: str


@dataclass(frozen=True)
class DayBreakoutSignal:
    """Completed-5m afternoon Day-High / Day-Low breakout signal with ADX confirmation."""

    direction: str  # BULL | BEAR
    opt_type: str  # CE | PE
    spot_close: float
    broken_level: float
    day_range_pct: float
    adx14: float
    ema: float
    bar_ts_iso: str


@dataclass(frozen=True)
class GammaBlastCandidate:
    """Validated 0-DTE index long-option breakout candidate ready for execution."""

    symbol: str
    direction: str
    opt_type: str
    opt_tsym: str
    opt_exchange: str
    opt_token: int
    strike: float
    opt_expiry: date
    lot_size: int
    dte_cal: int
    bid: float
    ask: float
    oi: int
    spot: float
    coil_range_pct: float
    vol_ratio: float
    signal_bar_ts: str
    adx14: float = 0.0
    signal_mode: str = "DAY_HL_5M"


def _to_ist_naive(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(_IST).replace(tzinfo=None)
    return dt


def _normalize_completed_bars(
    bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
    bar_minutes: int = 1,
) -> pd.DataFrame:
    if not bars or bar_minutes < 1:
        return pd.DataFrame()
    df = pd.DataFrame(list(bars))
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    dts = pd.to_datetime(df["date"])
    if dts.dt.tz is not None:
        dts = dts.dt.tz_convert(_IST).dt.tz_localize(None)
    df["dt"] = dts
    df = df.sort_values("dt").drop_duplicates("dt").reset_index(drop=True)

    naive_now = _to_ist_naive(now_ist)
    cur_bar_start = naive_now.replace(
        minute=(naive_now.minute // bar_minutes) * bar_minutes,
        second=0,
        microsecond=0,
    )
    df = df[df["dt"] < cur_bar_start].copy()
    if df.empty:
        return pd.DataFrame()

    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    else:
        df["volume"] = 0.0
    return df.reset_index(drop=True)


def _normalize_completed_1m_bars(
    bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
) -> pd.DataFrame:
    return _normalize_completed_bars(bars, now_ist=now_ist, bar_minutes=1)


def resolve_zero_dte_expiry(
    instruments: Sequence[Dict[str, Any]],
    option_name: str,
    today: date,
    max_dte: int = 0,
) -> Optional[date]:
    """Return nearest CE/PE expiry where 0 <= (expiry - today).days <= max_dte."""
    name_u = option_name.upper()
    matches: List[date] = []
    for row in instruments:
        if str(row.get("name", "")).upper() != name_u:
            continue
        if str(row.get("instrument_type", "")).upper() not in ("CE", "PE"):
            continue
        exp = _coerce_date(row.get("expiry"))
        if exp is None:
            continue
        dte = (exp - today).days
        if 0 <= dte <= max_dte:
            matches.append(exp)
    return min(matches) if matches else None


def solve_strike_for_offset(
    spot: float,
    opt_type: str,
    strike_step: float,
    offset_steps: int = 0,
) -> float:
    """Compute ATM (offset=0) or OTM (offset>0) strike rounded to strike_step."""
    opt_u = opt_type.upper()
    if opt_u not in ("CE", "PE"):
        raise ValueError(f"opt_type must be CE or PE, got {opt_type!r}")
    if spot <= 0 or strike_step <= 0:
        raise ValueError(f"spot and strike_step must be positive, got {spot}, {strike_step}")
    atm = float(math.floor(spot / strike_step + 0.5) * strike_step)
    if opt_u == "CE":
        return float(atm + offset_steps * strike_step)
    return float(atm - offset_steps * strike_step)


def find_option_contract_meta(
    instruments: Sequence[Dict[str, Any]],
    option_name: str,
    expiry: date,
    opt_type: str,
    strike: float,
    exchange: str,
    default_lot_size: int,
) -> Optional[Tuple[str, int, int]]:
    """Return `(EXCH:tradingsymbol, instrument_token, lot_size)` if matched, else None."""
    name_u = option_name.upper()
    opt_u = opt_type.upper()
    for row in instruments:
        if str(row.get("name", "")).upper() != name_u:
            continue
        if str(row.get("instrument_type", "")).upper() != opt_u:
            continue
        if _coerce_date(row.get("expiry")) != expiry:
            continue
        try:
            row_strike = float(row.get("strike") or 0.0)
        except (TypeError, ValueError):
            continue
        if abs(row_strike - float(strike)) > 1e-4:
            continue
        tsym = str(row.get("tradingsymbol") or "").strip()
        tok = int(row.get("instrument_token") or 0)
        lot = int(row.get("lot_size") or default_lot_size)
        if tsym and tok > 0:
            prefixed = tsym if ":" in tsym else f"{exchange}:{tsym}"
            return prefixed, tok, lot
    return None


def find_spot_coil_breakout(
    spot_1m_bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
    coil_bars_1m: int = 20,
    coil_max_range_pct: float = 0.0022,
) -> Optional[SpotCoilBreakout]:
    """Detect a completed-1m spot breakout out of a tight intraday coil aligned with EMA9/21 and TWAP."""
    df = _normalize_completed_1m_bars(spot_1m_bars, now_ist)
    if df.empty:
        return None

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()

    today_d = _to_ist_naive(now_ist).date()
    day_df = df[df["dt"].dt.date == today_d].copy()
    if len(day_df) < coil_bars_1m + 1:
        return None

    day_df["tp"] = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    day_df["twap"] = day_df["tp"].expanding().mean()

    coil_window = day_df.iloc[-(coil_bars_1m + 1) : -1]
    latest = day_df.iloc[-1]

    close_px = float(latest["close"])
    if close_px <= 0:
        return None

    coil_hi = float(coil_window["high"].max())
    coil_lo = float(coil_window["low"].min())
    coil_range_pct = (coil_hi - coil_lo) / close_px
    if coil_range_pct > coil_max_range_pct:
        return None

    ema9 = float(latest["ema9"])
    ema21 = float(latest["ema21"])
    twap = float(latest["twap"])
    bar_ts_iso = latest["dt"].isoformat()

    if close_px > coil_hi and ema9 > ema21 and close_px >= twap:
        return SpotCoilBreakout(
            direction="BULL",
            opt_type="CE",
            spot_close=close_px,
            coil_high=coil_hi,
            coil_low=coil_lo,
            coil_range_pct=coil_range_pct,
            ema9=ema9,
            ema21=ema21,
            twap=twap,
            bar_ts_iso=bar_ts_iso,
        )
    if close_px < coil_lo and ema9 < ema21 and close_px <= twap:
        return SpotCoilBreakout(
            direction="BEAR",
            opt_type="PE",
            spot_close=close_px,
            coil_high=coil_hi,
            coil_low=coil_lo,
            coil_range_pct=coil_range_pct,
            ema9=ema9,
            ema21=ema21,
            twap=twap,
            bar_ts_iso=bar_ts_iso,
        )
    return None


def check_option_volume_surge(
    opt_1m_bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
    lookback_bars: int = 20,
    surge_mult: float = 2.5,
) -> Tuple[bool, float, float, float]:
    """Verify latest completed 1m option bar volume >= surge_mult * trailing median volume."""
    df = _normalize_completed_1m_bars(opt_1m_bars, now_ist)
    if df.empty:
        return False, 0.0, 0.0, 0.0
    today_d = _to_ist_naive(now_ist).date()
    day_df = df[df["dt"].dt.date == today_d]
    if len(day_df) < 6:
        return False, 0.0, 0.0, 0.0

    latest_vol = float(day_df["volume"].iloc[-1])
    hist = day_df["volume"].iloc[max(0, len(day_df) - 1 - lookback_bars) : -1]
    med_vol = float(hist.median()) if not hist.empty else 0.0
    if med_vol <= 0:
        return False, latest_vol, med_vol, 0.0
    ratio = latest_vol / med_vol
    return ratio >= surge_mult, latest_vol, med_vol, ratio


def check_oi_unwinding(
    cur_oi: int,
    prev_oi: int,
    peak_oi: int,
    require_oi_unwind: bool = True,
) -> Tuple[bool, str]:
    """Reject fresh option writing when tracked OI is rising above prior/peak OI."""
    if not require_oi_unwind:
        return True, "OI gate disabled"
    if prev_oi <= 0:
        return True, "Cold-start OI baseline"
    if cur_oi <= prev_oi or cur_oi < peak_oi:
        return True, f"OI unwinding/flat ({cur_oi} <= {prev_oi}, peak {peak_oi})"
    return False, f"OI expanding ({cur_oi} > {prev_oi}, peak {peak_oi})"


def validate_gamma_contract_quote(
    opt_quote: Dict[str, Any],
    *,
    min_premium: float,
    max_premium: float,
    max_spread_pct: float,
    min_oi: int,
) -> Tuple[bool, str, float, float, int]:
    """Validate bid/ask depth, spread, OI, and [min_premium, max_premium] bounds."""
    ok, reason, bid, ask, oi = validate_long_option_liquidity(
        opt_quote,
        max_spread_pct=max_spread_pct,
        min_oi=min_oi,
        min_premium=min_premium,
    )
    if not ok:
        return False, reason, bid, ask, oi
    if ask > max_premium:
        return False, f"Option ask {ask:.2f} > max {max_premium:.2f}", bid, ask, oi
    return True, "OK", bid, ask, oi


def find_day_hl_5m_breakout(
    spot_5m_bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
    min_adx: float = 20.0,
    ema_span: int = 9,
) -> Optional[DayBreakoutSignal]:
    """Detect a fresh completed-5m Day-High or Day-Low breakout confirmed by ADX(14)."""
    df = _normalize_completed_bars(spot_5m_bars, now_ist=now_ist, bar_minutes=5)
    if df.empty:
        return None

    df["adx14"] = compute_adx14(df)
    df["ema"] = df["close"].ewm(span=max(2, ema_span), adjust=False).mean()

    today_d = _to_ist_naive(now_ist).date()
    day_df = df[df["dt"].dt.date == today_d].copy()
    if len(day_df) < 13:
        return None

    prior_bars = day_df.iloc[:-1]
    prev_bar = day_df.iloc[-2]
    latest = day_df.iloc[-1]

    close_px = float(latest["close"])
    prev_close = float(prev_bar["close"])
    if close_px <= 0:
        return None

    day_hi_prev = float(prior_bars["high"].max())
    day_lo_prev = float(prior_bars["low"].min())
    day_range_pct = (day_hi_prev - day_lo_prev) / close_px
    adx14 = float(latest["adx14"])
    ema_val = float(latest["ema"])
    bar_ts_iso = latest["dt"].isoformat()

    if min_adx > 0 and adx14 < min_adx:
        return None

    specs = (
        ("BULL", "CE", close_px > day_hi_prev and prev_close <= day_hi_prev, day_hi_prev),
        ("BEAR", "PE", close_px < day_lo_prev and prev_close >= day_lo_prev, day_lo_prev),
    )
    for direction, opt_type, triggered, broken_level in specs:
        if triggered:
            return DayBreakoutSignal(
                direction=direction,
                opt_type=opt_type,
                spot_close=close_px,
                broken_level=broken_level,
                day_range_pct=day_range_pct,
                adx14=adx14,
                ema=ema_val,
                bar_ts_iso=bar_ts_iso,
            )
    return None


def evaluate_spot_ema_exit(
    spot_5m_bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
    opt_type: str,
    entry_bar_ts: str,
    ema_span: int = 9,
) -> Tuple[bool, float, float]:
    """Return `(triggered, close_px, ema_val)` when a post-entry completed 5m bar crosses EMA."""
    if ema_span <= 0:
        return False, 0.0, 0.0
    df = _normalize_completed_bars(spot_5m_bars, now_ist=now_ist, bar_minutes=5)
    if df.empty:
        return False, 0.0, 0.0

    df["ema"] = df["close"].ewm(span=max(2, ema_span), adjust=False).mean()
    today_d = _to_ist_naive(now_ist).date()
    day_df = df[df["dt"].dt.date == today_d]
    if day_df.empty:
        return False, 0.0, 0.0

    latest = day_df.iloc[-1]
    if entry_bar_ts:
        try:
            entry_dt = _to_ist_naive(datetime.fromisoformat(entry_bar_ts))
            if latest["dt"].to_pydatetime() <= entry_dt:
                return False, float(latest["close"]), float(latest["ema"])
        except ValueError:
            pass

    close_px = float(latest["close"])
    ema_val = float(latest["ema"])
    opt_u = opt_type.upper()
    broken = (opt_u == "CE" and close_px < ema_val) or (opt_u == "PE" and close_px > ema_val)
    return broken, close_px, ema_val


def evaluate_gamma_exit(
    *,
    now_ist: datetime,
    squareoff_t: time,
    entry_price: float,
    entry_time_iso: str,
    cur_bid: float,
    peak_price: float,
    trail_armed: bool,
    scaled_out: bool,
    lots: int,
    lot_size: int,
    filled_qty: int,
    hard_sl_pct: float,
    time_stop_minutes: int,
    time_stop_min_gain_pct: float,
    scale_out_trigger_pct: float,
    trail_arm_gain_pct: float,
    trail_drawdown_pct: float,
    spot_ema_broken: bool = False,
    spot_exit_reason: str = "SPOT_EMA9",
) -> Tuple[Optional[str], str, int, bool]:
    """Evaluate 0-DTE exit hierarchy returning `(action, reason, exit_qty, next_trail_armed)`.

    `action` is None, `"SCALE_OUT"`, or `"EXIT_FULL"`.
    """
    naive_now = _to_ist_naive(now_ist)
    if naive_now.time() >= squareoff_t:
        return "EXIT_FULL", "INTRADAY_EOD", filled_qty, trail_armed

    if entry_price <= 0 or cur_bid <= 0:
        return None, "", 0, trail_armed

    if cur_bid <= entry_price * (1.0 - hard_sl_pct):
        return "EXIT_FULL", "HARD_OPT_SL", filled_qty, trail_armed

    next_armed = trail_armed or (
        trail_arm_gain_pct > 0 and peak_price >= entry_price * (1.0 + trail_arm_gain_pct)
    )

    if (
        not scaled_out
        and lots >= 2
        and scale_out_trigger_pct > 0
        and filled_qty > lot_size
        and cur_bid >= entry_price * (1.0 + scale_out_trigger_pct)
    ):
        half_lots = max(1, lots // 2)
        scale_qty = min(filled_qty - lot_size, half_lots * lot_size)
        if scale_qty > 0:
            return "SCALE_OUT", "SCALE_OUT_TARGET", scale_qty, next_armed

    if next_armed and trail_drawdown_pct > 0 and cur_bid <= peak_price * (1.0 - trail_drawdown_pct):
        return "EXIT_FULL", "TRAIL_PEAK_PCT", filled_qty, next_armed

    if spot_ema_broken:
        return "EXIT_FULL", spot_exit_reason, filled_qty, next_armed

    if time_stop_minutes > 0 and entry_time_iso:
        try:
            entry_dt = _to_ist_naive(datetime.fromisoformat(entry_time_iso))
            held_min = (naive_now - entry_dt).total_seconds() / 60.0
            if held_min >= time_stop_minutes and peak_price < entry_price * (1.0 + time_stop_min_gain_pct):
                return "EXIT_FULL", "TIME_STOP", filled_qty, next_armed
        except ValueError:
            pass

    return None, "", 0, next_armed


__all__ = [
    "DayBreakoutSignal",
    "GammaBlastCandidate",
    "SpotCoilBreakout",
    "check_oi_unwinding",
    "check_option_volume_surge",
    "evaluate_gamma_exit",
    "evaluate_spot_ema_exit",
    "find_day_hl_5m_breakout",
    "find_option_contract_meta",
    "find_spot_coil_breakout",
    "resolve_zero_dte_expiry",
    "solve_strike_for_offset",
    "validate_gamma_contract_quote",
]
