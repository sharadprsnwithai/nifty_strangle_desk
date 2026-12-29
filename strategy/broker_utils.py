"""Shared broker symbol parsing and net-position reconciliation helpers."""
from __future__ import annotations

import logging
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from kite.client import is_token_error

logger = logging.getLogger("strategy.broker_utils")

TERMINAL_ORDER_STATUSES: FrozenSet[str] = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})


def strip_exchange_prefix(symbol: str) -> str:
    """Strip an optional 'EXCH:' prefix (e.g. 'NFO:NIFTY...') and return bare tradingsymbol."""
    return str(symbol).split(":", 1)[-1].strip()


def _normalize_side(side: str) -> str:
    """Validate and normalize a position side ('SHORT' or 'LONG')."""
    side_norm = side.upper()
    if side_norm not in ("SHORT", "LONG"):
        raise ValueError(f"Invalid side: {side!r}")
    return side_norm


def _matches_position_row(pos: Any, tsym: str, prod_filter: str) -> bool:
    """Return True if broker position row matches `tsym` and optional `prod_filter`."""
    target_tsym = strip_exchange_prefix(tsym).upper()
    if not target_tsym or not isinstance(pos, dict):
        return False
    row_tsym = strip_exchange_prefix(str(pos.get("tradingsymbol") or "")).upper()
    if row_tsym != target_tsym:
        return False
    if prod_filter:
        row_prod = str(pos.get("product") or "").upper().strip()
        if row_prod and row_prod != prod_filter:
            return False
    return True


def compute_net_position_from_rows(
    net_positions: Any,
    symbol: str,
    side: str = "SHORT",
    product: Optional[str] = None,
) -> Tuple[int, float]:
    """Compute `(held_qty, avg_price)` for `symbol` on `side` from a broker `net` rows sequence."""
    side_norm = _normalize_side(side)
    tsym = strip_exchange_prefix(symbol)
    prod_filter = product.upper().strip() if product else ""
    rows = net_positions or []
    total_qty = 0
    weighted_val = 0.0
    total_side_rows_qty = 0
    for pos in rows:
        if not _matches_position_row(pos, tsym, prod_filter):
            continue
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


def get_broker_net_position(
    kite: Any,
    symbol: str,
    side: str = "SHORT",
    product: Optional[str] = None,
) -> Tuple[int, float]:
    """
    Query net broker positions for `symbol` on the requested `side` ('SHORT' or 'LONG').
    Returns `(held_qty, avg_price)` where `held_qty > 0` when net on that side, else `(0, 0.0)`.
    Raises any broker read exception (including TokenException) to the caller.
    """
    side_norm = _normalize_side(side)
    raw_book = kite.positions()
    net_positions = (raw_book.get("net") if isinstance(raw_book, dict) else None) or []
    return compute_net_position_from_rows(net_positions, symbol, side=side_norm, product=product)


def get_broker_net_short(
    kite: Any,
    symbol: str,
    product: Optional[str] = None,
) -> Tuple[int, float]:
    """Query net short broker position for `symbol`, returning `(short_qty, avg_price)`."""
    return get_broker_net_position(kite, symbol, side="SHORT", product=product)


def get_broker_net_long(
    kite: Any,
    symbol: str,
    product: Optional[str] = None,
) -> Tuple[int, float]:
    """Query net long broker position for `symbol`, returning `(long_qty, avg_price)`."""
    return get_broker_net_position(kite, symbol, side="LONG", product=product)


def reconcile_pre_exit_position(
    kite: Any,
    symbol: str,
    expected_qty: int,
    side: str = "SHORT",
    label: str = "",
    product: Optional[str] = None,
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
    prod_filter = product.upper().strip() if product else ""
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
                if _matches_position_row(pos, tsym, prod_filter)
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
    product: Optional[str] = None,
) -> Tuple[bool, int]:
    """Verify live net short quantity before submitting a buy-to-cover exit order."""
    return reconcile_pre_exit_position(kite, symbol, expected_qty, side="SHORT", label=label, product=product)


def reconcile_pre_exit_long(
    kite: Any,
    symbol: str,
    expected_qty: int,
    label: str = "",
    product: Optional[str] = None,
) -> Tuple[bool, int]:
    """Verify live net long quantity before submitting a sell-to-close exit order."""
    return reconcile_pre_exit_position(kite, symbol, expected_qty, side="LONG", label=label, product=product)


def apply_cumulative_fill(
    prior_filled: int,
    prior_avg_px: float,
    order_total_filled: int,
    order_avg_px: float,
    already_recorded_qty: int = 0,
    already_recorded_px: float = 0.0,
    fallback_px: float = 0.0,
    remaining_open_qty: Optional[int] = None,
) -> Tuple[int, float, int]:
    """Accumulate cumulative broker fill qty & weighted price across slice/retry cycles without backing out prior partial fills."""
    prior_q = max(0, int(prior_filled))
    rec_q = max(0, int(already_recorded_qty))
    ord_q = max(0, int(order_total_filled))

    eff_ord_px = float(order_avg_px) if order_avg_px > 0 else float(fallback_px or prior_avg_px or 0.0)
    eff_rec_px = (
        float(already_recorded_px)
        if already_recorded_px > 0
        else float(fallback_px or eff_ord_px or prior_avg_px or 0.0)
    )

    base_qty = max(0, prior_q - rec_q)
    base_val = 0.0 if base_qty == 0 else max(0.0, prior_q * float(prior_avg_px) - rec_q * eff_rec_px)

    if rec_q > 0 and ord_q <= rec_q:
        return prior_q, float(prior_avg_px), 0

    raw_delta = ord_q - rec_q
    if remaining_open_qty is not None and raw_delta > max(0, int(remaining_open_qty)):
        capped_add = max(0, int(remaining_open_qty))
        new_tot = prior_q + capped_add
        new_avg = ((prior_q * float(prior_avg_px)) + (capped_add * eff_ord_px)) / new_tot if new_tot > 0 else 0.0
        return new_tot, round(new_avg, 4), capped_add

    new_tot = base_qty + ord_q
    if new_tot <= 0:
        return 0, 0.0, max(0, -base_qty)
    new_avg = (base_val + ord_q * eff_ord_px) / new_tot
    return new_tot, round(new_avg, 4), new_tot - prior_q


def cancel_unconfirmed_working_orders(
    order_manager: Any,
    symbol: str,
    expected_tx: str,
    product: str,
    kite: Any,
    label: str,
    log_prefix: str = "[LIVE]",
) -> Tuple[bool, str]:
    """Inspect and cancel resting exchange orders matching an unconfirmed submit before reading positions."""
    orders_fn = getattr(kite, "orders", None)
    if not callable(orders_fn):
        return True, ""

    try:
        order_rows = orders_fn()
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("%s Cannot inspect orders() for %s (%s): %s", log_prefix, symbol, expected_tx, exc)
        return False, f"deferring {label} ({expected_tx}): orders() error: {exc}"

    tx_norm = expected_tx.upper()
    if not isinstance(order_rows, list):
        return False, f"deferring {label} ({tx_norm}): invalid orders() payload"

    bare = strip_exchange_prefix(symbol).upper()
    prod_norm = product.upper().strip()

    def _matching_open_oids(rows: Any) -> List[str]:
        found: List[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            oid = str(row.get("order_id") or "")
            if not oid:
                continue
            if strip_exchange_prefix(str(row.get("tradingsymbol") or "")).upper() != bare:
                continue
            tx = str(row.get("transaction_type") or "").upper()
            if tx and tx != tx_norm:
                continue
            prod = str(row.get("product") or "").upper().strip()
            if prod_norm and prod and prod != prod_norm:
                continue
            st = str(row.get("status") or "").upper()
            if st not in TERMINAL_ORDER_STATUSES:
                found.append(oid)
        return found

    open_oids = _matching_open_oids(order_rows)
    if not open_oids:
        return True, ""

    for oid in open_oids:
        try:
            order_manager.cancel_order(oid)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("%s Failed cancelling open %s order %s (%s): %s", log_prefix, tx_norm, oid, symbol, exc)

    try:
        refreshed_rows = orders_fn()
    except Exception as exc:
        if is_token_error(exc):
            raise
        return False, f"deferring {label} ({tx_norm}): cancel confirmation failed: {exc}"

    if not isinstance(refreshed_rows, list):
        return False, f"deferring {label} ({tx_norm}): invalid orders() payload"
    still_open = _matching_open_oids(refreshed_rows)
    if still_open:
        return False, f"deferring {label} ({tx_norm}): working orders {still_open} still open"
    return True, ""


def fetch_unconfirmed_net_positions(
    kite: Any,
    empty_polls_map: Dict[str, int],
    empty_key: str,
    label: str,
    log_prefix: str = "[LIVE]",
) -> Tuple[bool, str, Optional[List[Any]]]:
    """Validate and return a broker net-positions snapshot with 2-poll empty-net deferral."""
    pos_fn = getattr(kite, "positions", None)
    if kite is None or not callable(pos_fn):
        return False, f"cannot reconcile {label} without broker PositionBook", None

    try:
        pos_book = pos_fn()
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("%s Cannot inspect positions() for %s: %s", log_prefix, label, exc)
        return False, f"deferring {label}: positions() error: {exc}", None

    raw_net = pos_book.get("net") if isinstance(pos_book, dict) else None
    if not isinstance(raw_net, list):
        return False, f"cannot reconcile {label}: missing net positions list", None
    if not raw_net:
        cnt = empty_polls_map.get(empty_key, 0) + 1
        empty_polls_map[empty_key] = cnt
        if cnt < 2:
            return False, f"deferring {label}: empty broker net ({cnt}/2)", None
    empty_polls_map.pop(empty_key, None)
    return True, "", list(raw_net)
