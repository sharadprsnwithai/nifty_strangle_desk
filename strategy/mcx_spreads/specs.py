"""MCX option spread contract specifications and exact statutory charge calculations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from strategy.broker_utils import strip_exchange_prefix


@dataclass(frozen=True)
class McxSpreadInstrumentSpec:
    """Verified Kite MCX contract specification for positional option spreads."""

    name: str
    exchange: str
    contract_multiplier: int
    strike_step: float
    tick_size: float
    default_lots: int


MCX_SPREAD_SPECS: Dict[str, McxSpreadInstrumentSpec] = {
    "GOLDM": McxSpreadInstrumentSpec(
        name="GOLDM",
        exchange="MCX",
        contract_multiplier=10,
        strike_step=500.0,
        tick_size=0.50,
        default_lots=2,
    ),
    "SILVERM": McxSpreadInstrumentSpec(
        name="SILVERM",
        exchange="MCX",
        contract_multiplier=5,
        strike_step=1000.0,
        tick_size=0.50,
        default_lots=2,
    ),
}


def get_mcx_spread_spec(symbol: str) -> McxSpreadInstrumentSpec:
    """Resolve McxSpreadInstrumentSpec for a symbol name or prefixed tradingsymbol."""
    upper = strip_exchange_prefix(symbol).upper()
    if upper in MCX_SPREAD_SPECS:
        return MCX_SPREAD_SPECS[upper]
    for name in sorted(MCX_SPREAD_SPECS, key=len, reverse=True):
        if upper.startswith(name):
            return MCX_SPREAD_SPECS[name]
    raise ValueError(f"Unsupported MCX spread instrument: {symbol}")


def compute_mcx_spread_leg_charges(
    side: str,
    fill_price: float,
    multiplier: int,
    lots: int,
    pct_cap_brokerage: bool = False,
) -> Dict[str, float]:
    """Compute exact MCX per-leg option fees (Brokerage, CTT, Exchange, SEBI, Stamp, GST)."""
    side_u = side.upper()
    if side_u not in ("BUY", "SELL"):
        raise ValueError(f"side must be BUY or SELL, got {side}")
    if fill_price <= 0 or multiplier <= 0 or lots <= 0:
        return {
            "turnover": 0.0,
            "brokerage": 0.0,
            "ctt": 0.0,
            "exch": 0.0,
            "sebi": 0.0,
            "stamp": 0.0,
            "gst": 0.0,
            "total": 0.0,
        }

    turnover = float(fill_price) * int(multiplier) * int(lots)
    brokerage = min(0.0003 * turnover, 20.00) if pct_cap_brokerage else 20.00
    ctt = float(round(0.0005 * turnover, 0)) if side_u == "SELL" else 0.0
    exch = 0.000418 * turnover
    sebi = 0.000001 * turnover
    stamp = float(round(0.00003 * turnover, 0)) if side_u == "BUY" else 0.0
    gst = 0.18 * (brokerage + exch + sebi)
    total = round(brokerage + ctt + exch + sebi + stamp + gst, 2)
    return {
        "turnover": round(turnover, 2),
        "brokerage": round(brokerage, 2),
        "ctt": ctt,
        "exch": round(exch, 2),
        "sebi": round(sebi, 2),
        "stamp": stamp,
        "gst": round(gst, 2),
        "total": total,
    }
