"""Centralized underlying specifications and live strategy defaults."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from strategy.broker_utils import strip_exchange_prefix

DEFAULT_EXIT_MIN_BUFFER_RS = 1.5
DEFAULT_DECAY_TARGET_MULT = 0.20
DEFAULT_ATR_MIN_DISTANCE_PTS = 150.0
DEFAULT_PORTFOLIO_MAX_LOSS_RS = 10000.0
DEFAULT_RECONCILE_INTERVAL_SEC = 60.0
DEFAULT_ORB_EXIT_TIME_STR = "15:10"
DEFAULT_ORB_PROFIT_TARGET_RS = 0.0
DEFAULT_ORB_MTM_STEP_LOCK_ENABLED = True
DEFAULT_ORB_MTM_STEP_LOCK_PER_LOT: Tuple[Tuple[float, float], ...] = (
    (2400.0, 1200.0),
    (3600.0, 2400.0),
    (5000.0, 3600.0),
)
DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT = 0.60
DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT = 1.00


@dataclass(frozen=True)
class UnderlyingSpec:
    """Exchange/contract parameters for an index options underlying."""

    name: str
    spot_symbol: str
    index_token: Optional[int]
    strike_step: float
    freeze_qty: Optional[int]
    default_lot_size: int


UNDERLYING_SPECS: Dict[str, UnderlyingSpec] = {
    "NIFTY": UnderlyingSpec(
        name="NIFTY",
        spot_symbol="NSE:NIFTY 50",
        index_token=256265,
        strike_step=50.0,
        freeze_qty=1755,
        default_lot_size=65,
    ),
    "BANKNIFTY": UnderlyingSpec(
        name="BANKNIFTY",
        spot_symbol="NSE:NIFTY BANK",
        index_token=260105,
        strike_step=100.0,
        freeze_qty=None,
        default_lot_size=30,
    ),
}


def get_underlying_spec(underlying_or_symbol: str) -> Optional[UnderlyingSpec]:
    """Resolve UnderlyingSpec from an underlying name (NIFTY) or tradingsymbol (NFO:NIFTY26...)."""
    upper = strip_exchange_prefix(underlying_or_symbol).upper()
    if upper in UNDERLYING_SPECS:
        return UNDERLYING_SPECS[upper]
    # Check longer prefixes first (e.g. BANKNIFTY before NIFTY if extended later).
    for name in sorted(UNDERLYING_SPECS, key=len, reverse=True):
        if upper.startswith(name):
            return UNDERLYING_SPECS[name]
    return None
