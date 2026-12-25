"""Shared broker symbol parsing and net-position reconciliation helpers."""
from __future__ import annotations

import logging
from typing import Any, Tuple

from kite.client import is_token_error

logger = logging.getLogger("strategy.broker_utils")


def strip_exchange_prefix(symbol: str) -> str:
    """Strip an optional 'EXCH:' prefix (e.g. 'NFO:NIFTY...') and return bare tradingsymbol."""
    return str(symbol).split(":", 1)[-1].strip()


def _normalize_side(side: str) -> str:
    """Validate and normalize a position side ('SHORT' or 'LONG')."""
    side_norm = side.upper()
    if side_norm not in ("SHORT", "LONG"):
        raise ValueError(f"Invalid side: {side!r}")
    return side_norm


def compute_net_position_from_rows(
    net_positions: Any,
    symbol: str,
    side: str = "SHORT",
) -> Tuple[int, float]:
    """Compute `(held_qty, avg_price)` for `symbol` on `side` from a broker `net` rows sequence."""
    side_norm = _normalize_side(side)
    tsym = strip_exchange_prefix(symbol)
    rows = net_positions or []
    total_qty = 0
    weighted_val = 0.0
    total_side_rows_qty = 0
    for pos in rows:
        if not isinstance(pos, dict):
            continue
        if pos.get("tradingsymbol") == tsym:
            qty = int(pos.get("quantity") or 0)
            total_qty += qty
            matches_side = (qty < 0) if side_norm == "SHORT" else (qty > 0)
            if matches_side:
                abs_q = abs(qty)
                total_side_rows_qty += abs_q
                weighted_val += abs_q * float(pos.get("average_price") or 0.0)
    is_active = (total_qty < 0) if side_norm == "SHORT" else (total_qty > 0)
    if not is_active:
        return 0, 0.0
    avg_px = (weighted_val / total_side_rows_qty) if total_side_rows_qty > 0 else 0.0
    return abs(total_qty), avg_px


def get_broker_net_position(kite: Any, symbol: str, side: str = "SHORT") -> Tuple[int, float]:
    """
    Query net broker positions for `symbol` on the requested `side` ('SHORT' or 'LONG').
    Returns `(held_qty, avg_price)` where `held_qty > 0` when net on that side, else `(0, 0.0)`.
    Raises any broker read exception (including TokenException) to the caller.
    """
    side_norm = _normalize_side(side)
    raw_book = kite.positions()
    net_positions = (raw_book.get("net") if isinstance(raw_book, dict) else None) or []
    return compute_net_position_from_rows(net_positions, symbol, side=side_norm)


def get_broker_net_short(kite: Any, symbol: str) -> Tuple[int, float]:
    """Query net short broker position for `symbol`, returning `(short_qty, avg_price)`."""
    return get_broker_net_position(kite, symbol, side="SHORT")


def get_broker_net_long(kite: Any, symbol: str) -> Tuple[int, float]:
    """Query net long broker position for `symbol`, returning `(long_qty, avg_price)`."""
    return get_broker_net_position(kite, symbol, side="LONG")


def reconcile_pre_exit_position(
    kite: Any,
    symbol: str,
    expected_qty: int,
    side: str = "SHORT",
    label: str = "",
) -> Tuple[bool, int]:
    """
    Verify live net position before submitting an exit order on `side` ('SHORT' or 'LONG').
    Returns `(already_flat, effective_qty)`:
    - `(True, 0)` when broker position is flat or on the opposite side (caller skips exit order).
    - `(False, min(expected_qty, abs(broker_qty)))` when still open on `side`.
    Propagates `TokenException`; on non-token API errors returns `(False, expected_qty)`.
    """
    side_norm = _normalize_side(side)
    if kite is None or not hasattr(kite, "positions"):
        return False, expected_qty
    tsym = strip_exchange_prefix(symbol)
    prefix = f"{label}: " if label else ""
    try:
        raw_book = kite.positions()
        net_positions = raw_book.get("net", []) if isinstance(raw_book, dict) else []
        if isinstance(net_positions, list):
            if not net_positions:
                logger.warning(
                    "[LIVE] Pre-exit check: %sKite returned an empty net-position list; proceeding with exit of %s (%d qty).",
                    prefix,
                    symbol,
                    expected_qty,
                )
                return False, expected_qty
            broker_qty = sum(
                int(pos.get("quantity") or 0)
                for pos in net_positions
                if pos.get("tradingsymbol") == tsym
            )
            already_flat = (broker_qty >= 0) if side_norm == "SHORT" else (broker_qty <= 0)
            if already_flat:
                logger.warning(
                    "[LIVE] Pre-exit check: %s%s is already flat at broker (qty=%d); skipping exit order.",
                    prefix,
                    symbol,
                    broker_qty,
                )
                return True, 0
            held_qty = abs(broker_qty)
            if held_qty < expected_qty:
                logger.warning(
                    "[LIVE] Pre-exit check: %s%s broker %s qty (%d) < expected qty (%d); capping exit.",
                    prefix,
                    symbol,
                    side_norm.lower(),
                    held_qty,
                    expected_qty,
                )
                return False, held_qty
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[LIVE] Pre-exit broker check failed for %s (%s); proceeding with exit.", symbol, exc)
    return False, expected_qty


def reconcile_pre_exit_short(
    kite: Any,
    symbol: str,
    expected_qty: int,
    label: str = "",
) -> Tuple[bool, int]:
    """Verify live net short quantity before submitting a buy-to-cover exit order."""
    return reconcile_pre_exit_position(kite, symbol, expected_qty, side="SHORT", label=label)


def reconcile_pre_exit_long(
    kite: Any,
    symbol: str,
    expected_qty: int,
    label: str = "",
) -> Tuple[bool, int]:
    """Verify live net long quantity before submitting a sell-to-close exit order."""
    return reconcile_pre_exit_position(kite, symbol, expected_qty, side="LONG", label=label)
