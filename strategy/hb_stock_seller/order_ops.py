"""Shared resilient order polling, slice-exception, and UNCONFIRMED broker recovery helpers."""
from __future__ import annotations

import inspect
import logging
import time as time_mod
from typing import Any, Dict, List, Optional, Tuple, cast

from kite.client import is_token_error
from strategy.broker_utils import strip_exchange_prefix
from strategy.protocols import (
    OrderExecutionPort,
    PositionBook,
    register_order_slices,
)

logger = logging.getLogger("strategy.hb_stock_seller.executor")

TERMINAL_ORDER_STATUSES = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})
_TERMINAL_STATUSES = TERMINAL_ORDER_STATUSES


def apply_cumulative_exit_fill(
    prior_filled: int,
    prior_avg_px: float,
    order_total_filled: int,
    order_avg_px: float,
    already_recorded_qty: int = 0,
    already_recorded_px: float = 0.0,
    fallback_px: float = 0.0,
    remaining_open_qty: Optional[int] = None,
) -> Tuple[int, float, int]:
    """Accumulate cumulative exit fill delta into position totals without double counting."""
    rec_q = max(0, int(already_recorded_qty))
    tot_f = max(0, int(order_total_filled))
    max_order_qty = (int(remaining_open_qty) + rec_q) if remaining_open_qty is not None else tot_f
    cap_order_filled = min(tot_f, max_order_qty)
    eff_order_px = order_avg_px if order_avg_px > 0 else (fallback_px or already_recorded_px)

    if rec_q > 0:
        base_qty = max(0, int(prior_filled) - rec_q)
        base_val = max(0.0, int(prior_filled) * float(prior_avg_px) - rec_q * float(already_recorded_px))
        new_total = base_qty + cap_order_filled
        total_val = base_val + cap_order_filled * float(eff_order_px)
        new_avg = round(total_val / new_total, 2) if (new_total > 0 and total_val > 0) else 0.0
        new_delta = cap_order_filled - rec_q
        return new_total, new_avg, new_delta

    new_delta = max(0, cap_order_filled)
    if new_delta == 0:
        return int(prior_filled), float(prior_avg_px), 0
    new_total = int(prior_filled) + new_delta
    total_val = int(prior_filled) * float(prior_avg_px) + new_delta * float(eff_order_px)
    new_avg = round(total_val / new_total, 2) if (new_total > 0 and total_val > 0) else 0.0
    return new_total, new_avg, new_delta


def sell_without_short_rollback(
    order_manager: OrderExecutionPort,
    symbol: str,
    quantity: int,
    price: float,
    order_type: str = "LIMIT",
    buffer_pct: float = 0.05,
    min_buffer_rs: float = 0.0,
    product: Optional[str] = None,
    tick_size: float = 0.05,
) -> Dict[str, Any]:
    """Place a SELL order to close a LONG leg, disabling buy-to-cover rollback when supported."""
    sell_fn = order_manager.sell
    supports_kw = False
    try:
        sig = inspect.signature(sell_fn)
        supports_kw = "rollback_on_slice_error" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        supports_kw = False

    if supports_kw:
        return cast(Any, sell_fn)(
            symbol=symbol,
            quantity=quantity,
            price=price,
            order_type=order_type,
            buffer_pct=buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=tick_size,
            rollback_on_slice_error=False,
        )
    return sell_fn(
        symbol=symbol,
        quantity=quantity,
        price=price,
        order_type=order_type,
        buffer_pct=buffer_pct,
        min_buffer_rs=min_buffer_rs,
        product=product,
        tick_size=tick_size,
    )


def await_order_terminal(
    order_manager: OrderExecutionPort,
    order_id: str,
    fallback_price: float,
    fill_timeout_sec: float,
    poll_sleep_sec: float,
    log_tag: str = "[HB-EXEC]",
) -> Tuple[str, int, float]:
    """Poll get_order_status until terminal; cancel & re-query cumulative fills on timeout."""
    if not order_id:
        return "REJECTED", 0, 0.0
    deadline = time_mod.monotonic() + fill_timeout_sec
    last_st: Dict[str, Any] = {}

    while True:
        st = order_manager.get_order_status(order_id) or {}
        last_st = st
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str in _TERMINAL_STATUSES:
            filled = int(st.get("filled_quantity") or 0)
            avg_px = float(st.get("average_price") or (fallback_price if filled > 0 else 0.0))
            return status_str, filled, avg_px
        if time_mod.monotonic() >= deadline:
            break
        time_mod.sleep(poll_sleep_sec)

    try:
        order_manager.cancel_order(order_id)
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("%s Cancel failed for timed-out order %s: %s", log_tag, order_id, exc)

    final_st = order_manager.get_order_status(order_id) or last_st
    status_str = str(final_st.get("status", "UNKNOWN")).upper()
    filled = int(final_st.get("filled_quantity") or 0)
    avg_px = float(final_st.get("average_price") or (fallback_price if filled > 0 else 0.0))
    return status_str, filled, avg_px


def cancel_unconfirmed_working_orders(
    order_manager: OrderExecutionPort,
    opt_tsym: str,
    expected_tx: str,
    product: str,
    kite: Any,
    unresolved_label: str,
    log_tag: str = "[HB-EXEC]",
) -> Tuple[bool, str]:
    """Inspect and cancel resting exchange orders matching an UNCONFIRMED sentinel before reading positions()."""
    orders_fn = getattr(kite, "orders", None)
    if not callable(orders_fn):
        return True, ""

    try:
        order_rows = orders_fn()
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("%s Cannot inspect orders() for %s (%s): %s", log_tag, opt_tsym, expected_tx, exc)
        return False, f"deferring {unresolved_label} ({expected_tx}): orders() error: {exc}"

    if not isinstance(order_rows, list):
        return True, ""

    bare = strip_exchange_prefix(opt_tsym).upper()
    tx_norm = expected_tx.upper()
    prod_norm = product.upper()

    def _matching_open_oids(rows: Any) -> List[str]:
        found: List[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            oid = str(row.get("order_id") or "")
            if not oid:
                continue
            if str(row.get("tradingsymbol") or "").upper() != bare:
                continue
            tx = str(row.get("transaction_type") or "").upper()
            if tx and tx != tx_norm:
                continue
            prod = str(row.get("product") or "").upper()
            if prod and prod != prod_norm:
                continue
            st = str(row.get("status") or "").upper()
            if st not in _TERMINAL_STATUSES:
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
            logger.warning("%s Failed cancelling open %s order %s (%s): %s", log_tag, tx_norm, oid, opt_tsym, exc)

    try:
        refreshed_rows = orders_fn()
    except Exception as exc:
        if is_token_error(exc):
            raise
        return False, f"deferring {unresolved_label} ({tx_norm}): cancel confirmation failed: {exc}"

    still_open = _matching_open_oids(refreshed_rows) if isinstance(refreshed_rows, list) else []
    if still_open:
        return False, f"deferring {unresolved_label} ({tx_norm}): working orders {still_open} still open"
    return True, ""


def fetch_unconfirmed_positions_snapshot(
    kite: Any,
    empty_polls_map: Dict[str, int],
    empty_key: str,
    unresolved_label: str,
) -> Tuple[bool, str, Optional[List[Any]]]:
    """Validate and return a single broker net-positions snapshot with 2-poll empty-net deferral."""
    if kite is None or not isinstance(kite, PositionBook):
        return False, f"cannot reconcile {unresolved_label} without broker PositionBook", None

    pos_book = kite.positions()
    if not isinstance(pos_book, dict) or pos_book.get("net") is None:
        return False, f"cannot reconcile {unresolved_label}: missing net positions list", None
    net_rows = pos_book.get("net") or []
    if not net_rows:
        cnt = empty_polls_map.get(empty_key, 0) + 1
        empty_polls_map[empty_key] = cnt
        if cnt < 2:
            return False, f"deferring {unresolved_label}: empty broker net ({cnt}/2)", None
    empty_polls_map.pop(empty_key, None)
    return True, "", list(net_rows)


def extract_and_register_slice_exc(
    order_manager: OrderExecutionPort,
    exc: Exception,
) -> Tuple[List[str], bool, int, float]:
    """Extract slice IDs, unconfirmed flag, and partial fills from a placement exception."""
    placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", []) or []) if x]
    unconf = bool(getattr(exc, "unconfirmed_submit", False))
    if len(placed_ids) > 1:
        register_order_slices(order_manager, placed_ids[0], placed_ids)
    exc_filled = int(getattr(exc, "filled_quantity", 0) or 0)
    exc_avg = float(getattr(exc, "average_price", 0.0) or 0.0)
    return placed_ids, unconf, exc_filled, exc_avg
