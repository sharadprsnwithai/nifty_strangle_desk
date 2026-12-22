"""Contract specifications for MCX Bullion option-buying instruments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from strategy.broker_utils import strip_exchange_prefix
from strategy.mcx_spreads.specs import compute_mcx_spread_leg_charges


@dataclass(frozen=True)
class McxOptionBuyerSpec:
    """Verified Kite MCX contract & volatility spec for Bullion option buying."""

    name: str
    exchange: str
    contract_multiplier: int
    strike_step: float
    tick_size: float
    default_lots: int
    iv_ratio_to_hv20: float
    default_iv: float


MCX_OPTION_BUYER_SPECS: Dict[str, McxOptionBuyerSpec] = {
    "GOLDM": McxOptionBuyerSpec(
        name="GOLDM",
        exchange="MCX",
        contract_multiplier=10,
        strike_step=500.0,
        tick_size=0.50,
        default_lots=1,
        iv_ratio_to_hv20=0.90,
        default_iv=0.20,
    ),
    "SILVERM": McxOptionBuyerSpec(
        name="SILVERM",
        exchange="MCX",
        contract_multiplier=5,
        strike_step=1000.0,
        tick_size=0.50,
        default_lots=1,
        iv_ratio_to_hv20=0.92,
        default_iv=0.32,
    ),
}


def get_mcx_option_buyer_spec(symbol: str) -> McxOptionBuyerSpec:
    """Resolve McxOptionBuyerSpec for a symbol name or prefixed tradingsymbol."""
    upper = strip_exchange_prefix(symbol).upper()
    if upper in MCX_OPTION_BUYER_SPECS:
        return MCX_OPTION_BUYER_SPECS[upper]
    for name in sorted(MCX_OPTION_BUYER_SPECS, key=len, reverse=True):
        if upper.startswith(name):
            return MCX_OPTION_BUYER_SPECS[name]
    raise ValueError(f"Unsupported MCX option-buyer instrument: {symbol}")


def compute_mcx_option_leg_charges(
    side: str,
    fill_price: float,
    multiplier: int,
    lots: int,
    pct_cap_brokerage: bool = False,
) -> Dict[str, float]:
    """Delegate MCX option fee calculation to the shared MCX statutory fee engine."""
    return compute_mcx_spread_leg_charges(
        side=side,
        fill_price=fill_price,
        multiplier=multiplier,
        lots=lots,
        pct_cap_brokerage=pct_cap_brokerage,
    )
