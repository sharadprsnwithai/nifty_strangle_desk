"""0-DTE Index Gamma-Blast Scanner & Long-Option Buyer Desk for NIFTY (NFO) and SENSEX (BFO)."""
from __future__ import annotations

from strategy.index_gamma_buyer.desk import IndexGammaBuyerDesk, IndexQuoteFeed
from strategy.index_gamma_buyer.executor import GammaExecutionResult, IndexGammaBuyerExecutor
from strategy.index_gamma_buyer.models import (
    GammaBuyerDeskState,
    GammaBuyerPositionState,
    IndexGammaBuyerConfig,
)
from strategy.index_gamma_buyer.signals import (
    DayBreakoutSignal,
    GammaBlastCandidate,
    SpotCoilBreakout,
    check_oi_unwinding,
    check_option_volume_surge,
    evaluate_gamma_exit,
    evaluate_spot_ema_exit,
    find_day_hl_5m_breakout,
    find_option_contract_meta,
    find_spot_coil_breakout,
    resolve_zero_dte_expiry,
    solve_strike_for_offset,
    validate_gamma_contract_quote,
)
from strategy.index_gamma_buyer.specs import (
    INDEX_GAMMA_BUYER_SPECS,
    IndexGammaBuyerSpec,
    calculate_long_option_costs,
    get_index_gamma_buyer_spec,
)

__all__ = [
    "DayBreakoutSignal",
    "GammaBlastCandidate",
    "GammaBuyerDeskState",
    "GammaBuyerPositionState",
    "GammaExecutionResult",
    "INDEX_GAMMA_BUYER_SPECS",
    "IndexGammaBuyerConfig",
    "IndexGammaBuyerDesk",
    "IndexGammaBuyerExecutor",
    "IndexGammaBuyerSpec",
    "IndexQuoteFeed",
    "SpotCoilBreakout",
    "calculate_long_option_costs",
    "check_oi_unwinding",
    "check_option_volume_surge",
    "evaluate_gamma_exit",
    "evaluate_spot_ema_exit",
    "find_day_hl_5m_breakout",
    "find_option_contract_meta",
    "find_spot_coil_breakout",
    "get_index_gamma_buyer_spec",
    "resolve_zero_dte_expiry",
    "solve_strike_for_offset",
    "validate_gamma_contract_quote",
]
