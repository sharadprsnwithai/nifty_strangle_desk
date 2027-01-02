"""Immutable domain specifications and constants for the NIFTY 180 buyer desk."""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet

DESK_NAME = "DESK5_NIFTY_180_BUYER"

DEFAULT_LIVE_STATE_FILE = "data/nifty_180_buyer_state.json"
DEFAULT_PAPER_STATE_FILE = "data/nifty_180_buyer_paper_state.json"

VALID_MODES: FrozenSet[str] = frozenset({"PAPER", "LIVE"})
VALID_PRODUCTS: FrozenSet[str] = frozenset({"MIS", "NRML"})
VALID_ORDER_TYPES: FrozenSet[str] = frozenset({"LIMIT", "MARKET"})
VALID_SIDES: FrozenSet[str] = frozenset({"CE", "PE"})
VALID_STATUSES: FrozenSet[str] = frozenset(
    {
        "IDLE",
        "WATCHING",
        "ENTERING",
        "OPEN",
        "EXITING",
        "COMPLETED",
        "SKIPPED_EVENT",
        "ABORTED",
    }
)


@dataclass(frozen=True)
class Strategy180Defaults:
    """Default contract and schedule specifications for NIFTY 09:25-09:50 180 breakout."""

    underlying: str = "NIFTY"
    spot_symbol: str = "NSE:NIFTY 50"
    spot_token: int = 256265
    vix_symbol: str = "NSE:INDIA VIX"
    vix_token: int = 264969
    entry_threshold: float = 180.0
    max_entry_price: float = 205.0
    min_watch_price: float = 155.0
    sl_points: float = 20.0
    tp_points: float = 40.0
    lots: int = 10
    default_lot_size: int = 65
    strike_step: float = 50.0
    watch_hhmm: str = "09:25"
    entry_hhmm: str = "09:30"
    exit_hhmm: str = "09:50"
    entry_grace_seconds: int = 300
    hold_minutes: int = 15
    require_open_dir: bool = True
    max_open_ext_pct: float = 0.30
    spot_momentum_minutes: int = 3
    opp_decay_max_ratio: float = 0.97
    be_trigger_points: float = 15.0
    be_offset_points: float = 1.0
    stall_exit_minutes: int = 8
    stall_min_gain: float = 0.0


DEFAULT_180_SPECS: Strategy180Defaults = Strategy180Defaults()
