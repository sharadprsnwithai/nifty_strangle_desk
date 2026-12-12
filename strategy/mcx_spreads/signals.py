"""Pure MCX contract resolution, EMA(20) trend, strike solver, and liquidity checks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from strategy.holidays import is_mcx_market_open


@dataclass(frozen=True)
class McxContractPair:
    """Active MCX option expiry paired with its underlying futures contract."""

    opt_expiry: date
    fut_symbol: str
    fut_expiry: date
    fut_token: int


@dataclass(frozen=True)
class SpreadCandidate:
    """Validated credit spread entry candidate ready for execution."""

    direction: str
    opt_type: str
    short_tsym: str
    long_tsym: str
    short_strike: float
    long_strike: float
    short_bid: float
    short_ask: float
    long_bid: float
    long_ask: float
    expected_credit: float
    spot: float
    ema20: float
    prev_ema20: float
    dte_cal: int


def _coerce_date(val: Any) -> Optional[date]:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    try:
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return None
        return ts.date()
    except (ValueError, TypeError):
        return None


def is_mcx_session_open(
    now_ist: Optional[datetime] = None,
    ignore_holidays: bool = False,
) -> Tuple[bool, str]:
    """Check whether MCX commodity trading is active (delegating to MCX holiday & DST calendar)."""
    return is_mcx_market_open(now=now_ist, ignore_holidays=ignore_holidays)


def resolve_goldm_contracts(
    instruments: Sequence[Dict[str, Any]],
    symbol: str,
    today: date,
    dte_min: int = 4,
    dte_max: int = 10,
) -> Optional[McxContractPair]:
    """Find the active option expiry in [dte_min, dte_max] and earliest FUT with fut_expiry >= opt_expiry."""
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
            dte = (exp - today).days
            if dte_min <= dte <= dte_max:
                opt_expiries.append(exp)
        elif itype == "FUT":
            tsym = str(row.get("tradingsymbol", "")).strip()
            tok = int(row.get("instrument_token", 0) or 0)
            if tsym:
                futs.append((exp, tsym, tok))

    if not opt_expiries or not futs:
        return None

    target_opt_exp = min(opt_expiries)
    eligible_futs = sorted((item for item in futs if item[0] >= target_opt_exp), key=lambda x: x[0])
    if not eligible_futs:
        return None

    fut_exp, fut_tsym, fut_tok = eligible_futs[0]
    prefixed_fut = fut_tsym if ":" in fut_tsym else f"MCX:{fut_tsym}"
    return McxContractPair(
        opt_expiry=target_opt_exp,
        fut_symbol=prefixed_fut,
        fut_expiry=fut_exp,
        fut_token=fut_tok,
    )


def find_option_tradingsymbol(
    instruments: Sequence[Dict[str, Any]],
    symbol: str,
    opt_expiry: date,
    opt_type: str,
    strike: float,
) -> Optional[str]:
    """Resolve 'MCX:<TRADINGSYMBOL>' for an option contract matching expiry, type, and strike."""
    sym_u = symbol.upper()
    type_u = opt_type.upper()
    for row in instruments:
        if str(row.get("name", "")).upper() != sym_u:
            continue
        if str(row.get("instrument_type", "")).upper() != type_u:
            continue
        exp = _coerce_date(row.get("expiry"))
        if exp != opt_expiry:
            continue
        row_strike = float(row.get("strike", 0.0) or 0.0)
        if abs(row_strike - strike) < 1e-6:
            tsym = str(row.get("tradingsymbol", "")).strip()
            return tsym if ":" in tsym else f"MCX:{tsym}"
    return None


def compute_ema20_signal(
    daily_closes: Sequence[float],
    live_spot: float,
) -> Tuple[Optional[str], float, float]:
    """Evaluate EMA(20) trend + slope agreement on prior daily closes + live spot."""
    if len(daily_closes) < 20 or live_spot <= 0:
        return None, 0.0, 0.0

    series = pd.Series(list(daily_closes) + [float(live_spot)], dtype=float)
    ema = series.ewm(span=20, adjust=False).mean()
    ema_now = float(ema.iloc[-1])
    ema_prev = float(ema.iloc[-2])

    if live_spot > ema_now and ema_now > ema_prev:
        return "BULL", round(ema_now, 2), round(ema_prev, 2)
    if live_spot < ema_now and ema_now < ema_prev:
        return "BEAR", round(ema_now, 2), round(ema_prev, 2)
    return None, round(ema_now, 2), round(ema_prev, 2)


def solve_credit_spread_strikes(
    spot: float,
    opt_type: str,
    strike_step: float,
) -> Tuple[float, float]:
    """Compute (short_strike, long_strike) at ~1% and ~4% OTM for PE or CE."""
    opt_u = opt_type.upper()
    if opt_u not in ("PE", "CE"):
        raise ValueError(f"opt_type must be PE or CE, got {opt_type}")
    if spot <= 0 or strike_step <= 0:
        raise ValueError(f"spot and strike_step must be positive, got {spot}, {strike_step}")

    sign = -1.0 if opt_u == "PE" else 1.0
    short_k = float(round((spot * (1.0 + sign * 0.01)) / strike_step) * strike_step)
    long_k = float(round((spot * (1.0 + sign * 0.04)) / strike_step) * strike_step)
    if (opt_u == "PE" and long_k >= short_k) or (opt_u == "CE" and long_k <= short_k):
        long_k = float(short_k + sign * strike_step)
    return short_k, long_k


def extract_bid_ask_oi(quote: Dict[str, Any]) -> Tuple[float, float, int]:
    """Extract top-of-book (bid, ask, oi) safely from a Kite quote dictionary."""
    depth = quote.get("depth") or {}
    buys = depth.get("buy") or []
    sells = depth.get("sell") or []
    bid = float(buys[0].get("price", 0.0) or 0.0) if buys else 0.0
    ask = float(sells[0].get("price", 0.0) or 0.0) if sells else 0.0
    oi = int(quote.get("oi", 0) or 0)
    return bid, ask, oi


def validate_spread_liquidity(
    short_quote: Dict[str, Any],
    long_quote: Dict[str, Any],
    max_spread_pct: float,
    min_oi: int,
    wing_width: float,
    min_credit_width_ratio: float,
    min_credit_abs: float,
    min_depth_qty: int = 0,
) -> Tuple[bool, str, float]:
    """Verify bid-ask tightness, optional top-of-book size, minimum OI, and sufficient net credit."""
    s_bid, s_ask, s_oi = extract_bid_ask_oi(short_quote)
    l_bid, l_ask, l_oi = extract_bid_ask_oi(long_quote)

    for leg_name, quote, side_key, bid, ask, oi in (
        ("SHORT", short_quote, "buy", s_bid, s_ask, s_oi),
        ("LONG", long_quote, "sell", l_bid, l_ask, l_oi),
    ):
        if bid <= 0 or ask <= 0 or ask < bid:
            return False, f"{leg_name} invalid depth bid={bid} ask={ask}", 0.0
        if min_depth_qty > 0:
            levels = (quote.get("depth") or {}).get(side_key) or []
            if levels and isinstance(levels[0], dict) and "quantity" in levels[0]:
                top_qty = int(levels[0].get("quantity") or 0)
                if top_qty < min_depth_qty:
                    return False, f"{leg_name} thin top depth {top_qty} < {min_depth_qty}", 0.0
        mid = 0.5 * (bid + ask)
        spread_pct = (ask - bid) / mid if mid > 0 else 1.0
        if spread_pct > max_spread_pct:
            return False, f"{leg_name} wide spread {spread_pct:.3%} > {max_spread_pct:.3%}", 0.0
        if oi < min_oi:
            return False, f"{leg_name} low OI {oi} < {min_oi}", 0.0

    net_credit = round(s_bid - l_ask, 2)
    min_req = max(min_credit_abs, min_credit_width_ratio * wing_width)
    if net_credit < min_req:
        return False, f"Net credit {net_credit:.2f} < minimum {min_req:.2f}", net_credit
    return True, "OK", net_credit
