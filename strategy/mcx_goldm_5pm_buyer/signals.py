"""Causal 15m Dual-EMA Cloud + Heikin-Ashi signals, liquidity checks, and peer symbol guards."""
from __future__ import annotations

import operator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from strategy.broker_utils import strip_exchange_prefix
from strategy.mcx_spreads.backtest_helpers import _round_strike, ceil_to_tick, floor_to_tick
from strategy.mcx_spreads.signals import (
    McxContractPair,
    extract_bid_ask_oi,
    find_option_tradingsymbol,
    is_mcx_session_open,
    resolve_goldm_contracts,
)
from strategy.state_store import JsonStateStore

IST = timezone(timedelta(hours=5, minutes=30))
BAR_MINUTES = 15

_DIRECTION_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("BULL", "bull_ok", "ha_bull"),
    ("BEAR", "bear_ok", "ha_bear"),
)
_ADVERSE_EMA_OPS: Dict[str, Callable[[float, float], bool]] = {
    "BULL": operator.lt,
    "BEAR": operator.gt,
}

__all__ = [
    "IST",
    "BAR_MINUTES",
    "Mcx5pmBarIndicators",
    "Mcx5pmCandidate",
    "McxContractPair",
    "_round_strike",
    "ceil_to_tick",
    "floor_to_tick",
    "is_mcx_session_open",
    "resolve_goldm_contracts",
    "find_option_tradingsymbol",
    "extract_bid_ask_oi",
    "normalize_ist_dt",
    "filter_completed_15m_bars",
    "compute_dual_ema_ha_indicators",
    "evaluate_entry_signal",
    "evaluate_ema_exit",
    "validate_option_liquidity",
    "get_active_mcx_spread_symbols",
    "get_active_mcx_5pm_buyer_symbols",
]


@dataclass(frozen=True)
class Mcx5pmBarIndicators:
    """Computed causal indicators for a single completed 15m GOLDM futures bar."""

    bar_dt: datetime
    bar_close_dt: datetime
    open: float
    high: float
    low: float
    close: float
    ha_open: float
    ha_close: float
    ema8: float
    ema21: float
    ema50: float
    ema90: float
    bull_ok: bool
    bear_ok: bool
    ha_bull: bool
    ha_bear: bool


@dataclass(frozen=True)
class Mcx5pmCandidate:
    """Validated MCX GOLDM ATM option entry candidate."""

    direction: str
    opt_type: str
    opt_tsym: str
    opt_strike: float
    opt_expiry: date
    fut_symbol: str
    fut_price: float
    opt_bid: float
    opt_ask: float
    opt_last: float
    dte_cal: int
    signal_bar_dt: datetime
    signal_bar_close_dt: datetime


def normalize_ist_dt(raw: Any) -> Optional[datetime]:
    """Normalize a datetime or ISO timestamp to timezone-aware IST."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def filter_completed_15m_bars(
    bars: Sequence[Dict[str, Any]],
    now_ist: datetime,
    guard_seconds: int = 5,
) -> List[Dict[str, Any]]:
    """Sort ascending by bar start timestamp and drop any in-progress 15m bar."""
    now_norm = normalize_ist_dt(now_ist)
    if now_norm is None:
        return []
    cutoff = now_norm - timedelta(seconds=max(0, int(guard_seconds)))
    bar_delta = timedelta(minutes=BAR_MINUTES)

    dedup: Dict[datetime, Dict[str, Any]] = {}
    for row in bars or ():
        if not isinstance(row, dict):
            continue
        dt = normalize_ist_dt(row.get("date") or row.get("timestamp"))
        if dt is None or (dt + bar_delta) > cutoff:
            continue
        o = float(row.get("open", 0.0) or 0.0)
        h = float(row.get("high", 0.0) or 0.0)
        lo = float(row.get("low", 0.0) or 0.0)
        c = float(row.get("close", 0.0) or 0.0)
        if min(o, h, lo, c) <= 0.0:
            continue
        dedup[dt] = {
            "date": dt,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": int(row.get("volume", 0) or 0),
        }

    return [dedup[k] for k in sorted(dedup)]


def _is_ema_aligned(
    close: float,
    ema8: float,
    ema21: float,
    ema50: float,
    ema90: float,
    cmp_op: Callable[[float, float], bool],
) -> bool:
    return cmp_op(ema8, ema21) and cmp_op(ema50, ema90) and cmp_op(close, ema21) and cmp_op(close, ema50)


def compute_dual_ema_ha_indicators(
    completed_bars: Sequence[Dict[str, Any]],
    min_bars: int = 90,
) -> List[Mcx5pmBarIndicators]:
    """Compute causal EMA(8/21/50/90) and Heikin-Ashi values across completed bars."""
    if len(completed_bars) < max(2, min_bars):
        return []

    alphas = (2.0 / 9.0, 2.0 / 22.0, 2.0 / 51.0, 2.0 / 91.0)
    bar_delta = timedelta(minutes=BAR_MINUTES)

    first = completed_bars[0]
    c0 = float(first["close"])
    o0 = float(first["open"])
    h0 = float(first["high"])
    l0 = float(first["low"])
    ema8 = ema21 = ema50 = ema90 = c0
    ha_open = 0.5 * (o0 + c0)
    ha_close = 0.25 * (o0 + h0 + l0 + c0)

    out: List[Mcx5pmBarIndicators] = []
    for idx, bar in enumerate(completed_bars):
        dt = normalize_ist_dt(bar.get("date"))
        if dt is None:
            continue
        o = float(bar["open"])
        h = float(bar["high"])
        lo = float(bar["low"])
        c = float(bar["close"])
        if idx > 0:
            a8, a21, a50, a90 = alphas
            ema8 = a8 * c + (1.0 - a8) * ema8
            ema21 = a21 * c + (1.0 - a21) * ema21
            ema50 = a50 * c + (1.0 - a50) * ema50
            ema90 = a90 * c + (1.0 - a90) * ema90
            ha_open = 0.5 * (ha_open + ha_close)
            ha_close = 0.25 * (o + h + lo + c)

        out.append(
            Mcx5pmBarIndicators(
                bar_dt=dt,
                bar_close_dt=dt + bar_delta,
                open=o,
                high=h,
                low=lo,
                close=c,
                ha_open=ha_open,
                ha_close=ha_close,
                ema8=ema8,
                ema21=ema21,
                ema50=ema50,
                ema90=ema90,
                bull_ok=_is_ema_aligned(c, ema8, ema21, ema50, ema90, operator.gt),
                bear_ok=_is_ema_aligned(c, ema8, ema21, ema50, ema90, operator.lt),
                ha_bull=ha_close > ha_open,
                ha_bear=ha_close < ha_open,
            )
        )
    return out


def evaluate_entry_signal(
    indicators: Sequence[Mcx5pmBarIndicators],
    now_ist: datetime,
    entry_start_ist: str = "16:30",
    entry_end_ist: str = "21:30",
) -> Optional[Tuple[str, Mcx5pmBarIndicators]]:
    """Return ('BULL'|'BEAR', curr_bar) when latest completed 15m bar fires entry."""
    if len(indicators) < 2:
        return None
    now_norm = normalize_ist_dt(now_ist)
    if now_norm is None:
        return None

    prev = indicators[-2]
    curr = indicators[-1]
    start_t = time.fromisoformat(entry_start_ist)
    end_t = time.fromisoformat(entry_end_ist)
    bar_close_t = curr.bar_close_dt.time()

    if curr.bar_close_dt.date() != now_norm.date():
        return None
    if not (start_t <= bar_close_t <= end_t):
        return None
    if curr.bar_close_dt > now_norm or (now_norm - curr.bar_close_dt) > timedelta(minutes=BAR_MINUTES, seconds=60):
        return None
    window_close_grace = datetime.combine(now_norm.date(), end_t, tzinfo=IST) + timedelta(minutes=2)
    if now_norm > window_close_grace or now_norm.time() < start_t:
        return None

    is_window_open_bar = bar_close_t == start_t
    for direction, trend_attr, ha_attr in _DIRECTION_SPECS:
        if (
            getattr(curr, trend_attr)
            and getattr(curr, ha_attr)
            and (not getattr(prev, trend_attr) or is_window_open_bar)
        ):
            return direction, curr
    return None


def evaluate_ema_exit(indicator: Mcx5pmBarIndicators, direction: str) -> bool:
    """Return True when EMA8 crosses adversely against EMA21 for direction."""
    cmp_op = _ADVERSE_EMA_OPS.get(direction)
    return cmp_op(indicator.ema8, indicator.ema21) if cmp_op is not None else False


def validate_option_liquidity(
    quote: Dict[str, Any],
    max_spread_pct: float = 0.04,
    min_oi: int = 0,
) -> Tuple[bool, str, float, float, float]:
    """Verify valid depth, tight bid-ask spread, and minimum OI for an option."""
    bid, ask, oi = extract_bid_ask_oi(quote)
    last_price = float((quote or {}).get("last_price") or 0.0)
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        return False, f"invalid depth bid={bid} ask={ask}", bid, ask, last_price
    mid = 0.5 * (bid + ask)
    spread_pct = (ask - bid) / mid if mid > 0 else 1.0
    if spread_pct > max_spread_pct:
        return False, f"wide spread {spread_pct:.3%} > {max_spread_pct:.3%}", bid, ask, last_price
    if oi < min_oi:
        return False, f"low OI {oi} < {min_oi}", bid, ask, last_price
    return True, "OK", bid, ask, last_price


def _load_active_state_symbols(
    state_filename: str,
    symbol_keys: Tuple[str, ...],
    state_dir: Optional[Path] = None,
) -> Set[str]:
    """Load bare uppercase option tradingsymbols from a non-IDLE desk state file."""
    base_dir = Path(state_dir) if state_dir is not None else Path("data")
    data = JsonStateStore(base_dir / state_filename, enable_fallback=True).load()
    if not isinstance(data, dict) or str(data.get("status") or "IDLE").upper() == "IDLE":
        return set()
    syms: Set[str] = set()
    for key in symbol_keys:
        raw = str(data.get(key) or "").strip()
        if raw:
            syms.add(strip_exchange_prefix(raw).upper())
    return syms


def get_active_mcx_spread_symbols(state_dir: Optional[Path] = None) -> Set[str]:
    """Return bare uppercase MCX option symbols currently held by McxGoldmSpreadDesk."""
    return _load_active_state_symbols(
        "mcx_goldm_spread_state.json",
        ("short_tsym", "long_tsym"),
        state_dir=state_dir,
    )


def get_active_mcx_5pm_buyer_symbols(state_dir: Optional[Path] = None) -> Set[str]:
    """Return bare uppercase MCX option symbols currently held by McxGoldm5pmBuyerDesk."""
    return _load_active_state_symbols(
        "mcx_goldm_5pm_buyer_state.json",
        ("opt_tsym",),
        state_dir=state_dir,
    )
