"""Black-76 option pricing, implied volatility solver, and expected move (no scipy)."""
from __future__ import annotations

import math
from typing import Optional


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black76_price(
    futures: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str,
    r: float = 0.065,
) -> float:
    if t_years <= 0 or iv <= 0 or futures <= 0 or strike <= 0:
        return 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(futures / strike) + 0.5 * iv * iv * t_years) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    df = math.exp(-r * t_years)
    if option_type.upper() == "CE":
        return df * (futures * _norm_cdf(d1) - strike * _norm_cdf(d2))
    return df * (strike * _norm_cdf(-d2) - futures * _norm_cdf(-d1))


def black76_abs_delta(
    futures: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str,
    r: float = 0.065,
) -> float:
    if t_years <= 0 or iv <= 0 or futures <= 0 or strike <= 0:
        return 0.0
    d1 = (math.log(futures / strike) + 0.5 * iv * iv * t_years) / (iv * math.sqrt(t_years))
    df = math.exp(-r * t_years)
    if option_type.upper() == "CE":
        return df * _norm_cdf(d1)
    return df * _norm_cdf(-d1)


def solve_implied_vol(
    mid_price: float,
    futures: float,
    strike: float,
    t_years: float,
    option_type: str,
    r: float = 0.065,
    tick_size: Optional[float] = None,
    min_ticks: int = 3,
) -> Optional[float]:
    if t_years <= 0 or futures <= 0 or strike <= 0 or mid_price <= 0:
        return None
    if tick_size is not None and mid_price < min_ticks * tick_size:
        return None

    opt = option_type.upper()
    df = math.exp(-r * t_years)
    intrinsic = df * max(0.0, (futures - strike) if opt == "CE" else (strike - futures))
    if mid_price <= intrinsic:
        return None

    lo, hi = 0.01, 3.0
    if black76_price(futures, strike, t_years, lo, opt, r) > mid_price:
        return None
    if black76_price(futures, strike, t_years, hi, opt, r) < mid_price:
        return None

    for _ in range(60):
        mid_v = 0.5 * (lo + hi)
        px = black76_price(futures, strike, t_years, mid_v, opt, r)
        if abs(px - mid_price) < 1e-5:
            return mid_v
        if px < mid_price:
            lo = mid_v
        else:
            hi = mid_v
    return 0.5 * (lo + hi)


def expected_move(futures: float, iv: float, hold_days: float) -> float:
    if futures <= 0 or iv <= 0 or hold_days <= 0:
        return 0.0
    return futures * iv * math.sqrt(hold_days / 365.0)
