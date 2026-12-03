"""Shared broker symbol parsing and net-position reconciliation helpers."""
from __future__ import annotations

import logging
from typing import Any, Tuple

from kite.client import is_token_error

logger = logging.getLogger("strategy.broker_utils")


def strip_exchange_prefix(symbol: str) -> str:
    """Strip an optional 'EXCH:' prefix (e.g. 'NFO:NIFTY...') and return bare tradingsymbol."""
    return str(symbol).split(":", 1)[-1].strip()


def get_broker_net_short(kite: Any, symbol: str) -> Tuple[int, float]:
    """
    Query net broker positions for `symbol`.
    Returns `(short_qty, avg_price)` where `short_qty > 0` when net short, `0` when flat/long.
    Raises any broker read exception (including TokenException) to the caller.
    """
    tsym = strip_exchange_prefix(symbol)
    net_positions = kite.positions().get("net", [])
    total_qty = 0
    weighted_short_val = 0.0
    total_short_rows_qty = 0
    for pos in net_positions:
        if pos.get("tradingsymbol") == tsym:
            qty = int(pos.get("quantity") or 0)
            total_qty += qty
            if qty < 0:
                abs_q = abs(qty)
                total_short_rows_qty += abs_q
                weighted_short_val += abs_q * float(pos.get("average_price") or 0.0)
    if total_qty >= 0:
        return 0, 0.0
    avg_px = (weighted_short_val / total_short_rows_qty) if total_short_rows_qty > 0 else 0.0
    return abs(total_qty), avg_px


def reconcile_pre_exit_short(
    kite: Any,
    symbol: str,
    expected_qty: int,
    label: str = "",
) -> Tuple[bool, int]:
    """
    Verify live net short quantity before submitting a buy_to_cover exit order.
    Returns `(already_flat, effective_qty)`:
    - `(True, 0)` when broker position is >= 0 (caller skips exit order).
    - `(False, min(expected_qty, abs(broker_qty)))` when still short.
    Propagates `TokenException`; on non-token API errors returns `(False, expected_qty)`.
    """
    if kite is None or not hasattr(kite, "positions"):
        return False, expected_qty
    tsym = strip_exchange_prefix(symbol)
    prefix = f"{label}: " if label else ""
    try:
        net_positions = kite.positions().get("net", [])
        if isinstance(net_positions, list):
            broker_qty = sum(
                int(pos.get("quantity") or 0)
                for pos in net_positions
                if pos.get("tradingsymbol") == tsym
            )
            if broker_qty >= 0:
                logger.warning(
                    "[LIVE] Pre-exit check: %s%s is already flat at broker (qty=%d); skipping exit order.",
                    prefix,
                    symbol,
                    broker_qty,
                )
                return True, 0
            if abs(broker_qty) < expected_qty:
                logger.warning(
                    "[LIVE] Pre-exit check: %s%s broker short qty (%d) < expected qty (%d); capping exit.",
                    prefix,
                    symbol,
                    abs(broker_qty),
                    expected_qty,
                )
                return False, abs(broker_qty)
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[LIVE] Pre-exit broker check failed for %s (%s); proceeding with exit.", symbol, exc)
    return False, expected_qty
