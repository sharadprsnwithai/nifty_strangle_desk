"""Contract specifications and statutory fee helpers for NIFTY (NFO) & SENSEX (BFO) 0-DTE option buying."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from strategy.broker_utils import strip_exchange_prefix
from strategy.costs import calculate_trade_costs


@dataclass(frozen=True)
class IndexGammaBuyerSpec:
    """Exchange, contract, and liquidity defaults for an index option-buying underlying."""

    name: str
    spot_symbol: str
    spot_token: int
    options_exchange: str
    option_name: str
    strike_step: float
    default_lot_size: int
    freeze_qty: int
    tick_size: float
    coil_max_range_pct: float
    min_premium: float
    max_premium: float


INDEX_GAMMA_BUYER_SPECS: Dict[str, IndexGammaBuyerSpec] = {
    "NIFTY": IndexGammaBuyerSpec(
        name="NIFTY",
        spot_symbol="NSE:NIFTY 50",
        spot_token=256265,
        options_exchange="NFO",
        option_name="NIFTY",
        strike_step=50.0,
        default_lot_size=65,
        freeze_qty=1755,
        tick_size=0.05,
        coil_max_range_pct=0.0022,
        min_premium=10.0,
        max_premium=300.0,
    ),
    "SENSEX": IndexGammaBuyerSpec(
        name="SENSEX",
        spot_symbol="BSE:SENSEX",
        spot_token=265,
        options_exchange="BFO",
        option_name="SENSEX",
        strike_step=100.0,
        default_lot_size=20,
        freeze_qty=1000,
        tick_size=0.05,
        coil_max_range_pct=0.0022,
        min_premium=20.0,
        max_premium=900.0,
    ),
}


def get_index_gamma_buyer_spec(symbol: str) -> IndexGammaBuyerSpec:
    """Resolve IndexGammaBuyerSpec for an index name ('NIFTY' or 'SENSEX') or tradingsymbol."""
    upper = strip_exchange_prefix(symbol).upper()
    if upper in INDEX_GAMMA_BUYER_SPECS:
        return INDEX_GAMMA_BUYER_SPECS[upper]
    for name in sorted(INDEX_GAMMA_BUYER_SPECS, key=len, reverse=True):
        if upper.startswith(name):
            return INDEX_GAMMA_BUYER_SPECS[name]
    raise ValueError(f"Unsupported index gamma-buyer instrument: {symbol}")


def calculate_long_option_costs(
    entry_price: float,
    exit_price: float,
    quantity: int,
    slippage_per_share: float = 0.0,
) -> Dict[str, float]:
    """Compute statutory NSE/BSE long-option fees and net P&L (STT on SELL exit, stamp on BUY entry)."""
    return calculate_trade_costs(
        entry_price=max(0.0, float(exit_price)),
        exit_price=max(0.0, float(entry_price)),
        quantity=abs(int(quantity)),
        slippage_per_share=max(0.0, float(slippage_per_share)),
    )


__all__ = [
    "INDEX_GAMMA_BUYER_SPECS",
    "IndexGammaBuyerSpec",
    "calculate_long_option_costs",
    "get_index_gamma_buyer_spec",
]
