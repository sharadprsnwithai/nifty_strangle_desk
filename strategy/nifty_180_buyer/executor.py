"""MIS long option execution engine and crash recovery for NIFTY 180 buyer desk."""
from __future__ import annotations

import inspect
import logging
import time as time_mod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple, cast
from zoneinfo import ZoneInfo

from kite.client import is_token_error
from strategy.broker_utils import (
    apply_cumulative_fill,
    compute_net_position_from_rows,
    reconcile_pre_exit_long,
    strip_exchange_prefix,
)
from strategy.nifty_180_buyer.models import Long180Position, Nifty180BuyerConfig, Nifty180BuyerState
from strategy.protocols import (
    OrderExecutionPort,
    clear_order_slices,
    register_order_slices,
    set_order_lot_size,
)

logger = logging.getLogger("strategy.nifty_180_buyer.executor")
_IST = ZoneInfo("Asia/Kolkata")

TERMINAL_ORDER_STATUSES: FrozenSet[str] = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})
TRANSIENT_STATUSES: FrozenSet[str] = frozenset({"ERROR", "UNKNOWN"})
URGENT_EXIT_REASONS: FrozenSet[str] = frozenset({"SL_HIT", "TIME_EXIT", "RECOVER_EXIT"})


@dataclass(frozen=True)
class ExecutionOutcome:
    """Structured result of entering, exiting, or recovering a NIFTY 180 long position."""

    success: bool
    status: str  # COMPLETE | PARTIAL | OPEN | ABORTED | ALREADY_FLAT | FAILED | UNRESOLVED
    filled_qty: int = 0
    avg_price: float = 0.0
    message: str = ""
    unresolved: bool = False


def _extract_and_register_slice_exc(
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


def _sell_without_short_rollback(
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


def _await_terminal(
    order_manager: OrderExecutionPort,
    order_id: str,
    fill_timeout_sec: float,
    poll_sleep_sec: float,
) -> Tuple[str, int, float]:
    """Poll get_order_status until terminal; cancel & re-query settled fills on timeout."""
    if not order_id:
        return "REJECTED", 0, 0.0
    deadline = time_mod.monotonic() + fill_timeout_sec
    last_st: Dict[str, Any] = {}

    while True:
        st = order_manager.get_order_status(order_id) or {}
        last_st = st
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str in TERMINAL_ORDER_STATUSES:
            filled = int(st.get("filled_quantity") or 0)
            avg_px = float(st.get("average_price") or 0.0)
            return status_str, filled, avg_px
        if time_mod.monotonic() >= deadline:
            break
        if poll_sleep_sec > 0:
            time_mod.sleep(min(poll_sleep_sec, max(0.001, deadline - time_mod.monotonic())))

    try:
        order_manager.cancel_order(order_id)
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[N180-EXEC] Cancel failed for timed-out order %s: %s", order_id, exc)

    final_st = order_manager.get_order_status(order_id) or last_st
    status_str = str(final_st.get("status", "UNKNOWN")).upper()
    filled = int(final_st.get("filled_quantity") or 0)
    avg_px = float(final_st.get("average_price") or 0.0)
    return status_str, filled, avg_px


def _cancel_unconfirmed_working_orders(
    order_manager: OrderExecutionPort,
    symbol: str,
    expected_tx: str,
    product: str,
    kite: Any,
    label: str,
) -> Tuple[bool, str]:
    """Inspect and cancel resting exchange orders matching an unconfirmed sentinel before positions()."""
    orders_fn = getattr(kite, "orders", None)
    if not callable(orders_fn):
        return True, ""

    try:
        order_rows = orders_fn()
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[N180-EXEC] Cannot inspect orders() for %s (%s): %s", symbol, expected_tx, exc)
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
            logger.warning("[N180-EXEC] Failed cancelling open %s order %s (%s): %s", tx_norm, oid, symbol, exc)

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


def _fetch_unconfirmed_net_positions(
    kite: Any,
    empty_polls_map: Dict[str, int],
    empty_key: str,
    label: str,
) -> Tuple[bool, str, Optional[List[Any]]]:
    """Validate and return a single broker net-positions snapshot with 2-poll empty-net deferral."""
    pos_fn = getattr(kite, "positions", None)
    if kite is None or not callable(pos_fn):
        return False, f"cannot reconcile {label} without broker PositionBook", None

    try:
        pos_book = pos_fn()
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[N180-EXEC] Cannot inspect positions() for %s: %s", label, exc)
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


class Long180Executor:
    """Executes long NIFTY option entries, exits, and crash/timeout recovery behind OrderExecutionPort."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        config: Nifty180BuyerConfig,
        state_persist_fn: Optional[Callable[[], Any]] = None,
        fill_timeout_sec: float = 20.0,
        poll_sleep_sec: float = 0.5,
    ) -> None:
        self.order_manager = order_manager
        self.config = config
        self.state_persist_fn = state_persist_fn
        self.fill_timeout_sec = max(0.0, float(fill_timeout_sec))
        self.poll_sleep_sec = max(0.0, float(poll_sleep_sec))
        self._unconfirmed_empty_polls: Dict[str, int] = {}

    def _persist(self) -> None:
        if callable(self.state_persist_fn):
            self.state_persist_fn()

    def _eff_mode(self, state: Optional[Nifty180BuyerState] = None) -> str:
        om_mode = str(getattr(self.order_manager, "mode", "") or "").upper()
        if om_mode:
            return om_mode
        if self.config.mode:
            return str(self.config.mode).upper()
        return str(state.mode).upper() if state is not None and state.mode else "PAPER"

    def _resolve_kite(self, kite: Any = None) -> Any:
        return kite if kite is not None else getattr(self.order_manager, "kite", None)

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(_IST).isoformat()

    def _mark_unresolved(
        self,
        pos: Long180Position,
        order_id: str,
        side: str,
        recorded_qty: int = 0,
        recorded_px: float = 0.0,
    ) -> None:
        pos.unresolved_order_id = order_id
        pos.unresolved_order_side = side
        pos.unresolved_recorded_qty = recorded_qty
        pos.unresolved_recorded_px = recorded_px
        self._persist()

    @staticmethod
    def _clear_unresolved(pos: Long180Position) -> None:
        pos.unresolved_order_id = ""
        pos.unresolved_order_side = ""
        pos.unresolved_recorded_qty = 0
        pos.unresolved_recorded_px = 0.0

    def _anchor_targets(self, pos: Long180Position) -> None:
        if pos.filled_qty > 0:
            pos.lots = max(1, pos.filled_qty // max(1, pos.lot_size))
        if pos.entry_price > 0.0:
            pos.sl_price = round(pos.entry_price - self.config.sl_points, 2)
            pos.tp_price = round(pos.entry_price + self.config.tp_points, 2)
        pos.entry_time = pos.entry_time or self._now_iso()

    def _settle_already_flat(
        self,
        pos: Long180Position,
        fallback_px: float,
        reason: str,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        rem = pos.remaining_qty
        if rem > 0:
            new_tot, new_avg, _ = apply_cumulative_fill(
                pos.exit_filled_qty,
                pos.exit_price,
                rem,
                fallback_px,
                remaining_open_qty=rem,
            )
            pos.exit_filled_qty = new_tot
            pos.exit_price = new_avg
        pos.exit_order_id = ""
        pos.exit_time = pos.exit_time or self._now_iso()
        pos.exit_reason = reason or pos.exit_reason or pos.pending_exit_reason or "ALREADY_FLAT"
        pos.pending_exit_reason = ""
        if state is not None:
            state.status = "COMPLETED"
        self._persist()
        return ExecutionOutcome(
            True,
            "ALREADY_FLAT",
            pos.exit_filled_qty,
            pos.exit_price,
            "broker already flat",
        )

    def enter_long(
        self,
        pos: Long180Position,
        price: float,
        reason: str = "NIFTY180_ENTRY",
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        """Buy NIFTY option contracts in configured product, handling timeouts, slices, and tokens."""
        if pos.unresolved_order_id:
            return self.reconcile_unresolved(pos, state=state)

        set_order_lot_size(self.order_manager, pos.lot_size)
        pos.product = self.config.product
        pos.target_qty = max(pos.target_qty, pos.lots * pos.lot_size)
        if state is not None:
            state.position = pos
            state.status = "ENTERING"
        self._persist()

        oid = ""
        exc_applied = 0
        exc_applied_px = 0.0
        try:
            res = self.order_manager.buy(
                symbol=pos.symbol,
                quantity=pos.target_qty,
                price=price,
                reason=reason,
                order_type=self.config.order_type,
                buffer_pct=self.config.limit_buffer_pct if self.config.order_type == "LIMIT" else 0.0,
                min_buffer_rs=0.0,
                product=self.config.product,
                tick_size=pos.tick_size,
            )
            oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, exc_filled, exc_avg = _extract_and_register_slice_exc(self.order_manager, exc)
            if exc_filled > 0:
                rem_entry = max(0, pos.target_qty - pos.filled_qty)
                applied = min(exc_filled, rem_entry) if rem_entry > 0 else exc_filled
                new_tot, new_avg, new_delta = apply_cumulative_fill(
                    pos.filled_qty,
                    pos.entry_price,
                    applied,
                    exc_avg,
                    fallback_px=price,
                    remaining_open_qty=rem_entry,
                )
                pos.filled_qty = new_tot
                pos.entry_price = new_avg
                exc_applied = new_delta
                exc_applied_px = exc_avg if exc_avg > 0 else price
            if is_token_error(exc):
                sentinel = "UNCONFIRMED_ENTRY" if (unconf or not placed_ids) else placed_ids[0]
                pos.order_id = placed_ids[0] if placed_ids else ""
                rec_q = exc_applied if (placed_ids and not unconf and exc_applied > 0) else 0
                rec_p = exc_applied_px if rec_q > 0 else 0.0
                self._mark_unresolved(pos, sentinel, "ENTRY", recorded_qty=rec_q, recorded_px=rec_p)
                raise
            if placed_ids and not unconf:
                oid = placed_ids[0]
            elif unconf:
                pos.order_id = placed_ids[0] if placed_ids else ""
                self._mark_unresolved(pos, "UNCONFIRMED_ENTRY", "ENTRY")
                return ExecutionOutcome(
                    False,
                    "UNRESOLVED",
                    pos.filled_qty,
                    pos.entry_price,
                    f"unconfirmed entry error: {exc}",
                    unresolved=True,
                )
            else:
                pos.filled_qty = 0
                pos.entry_price = 0.0
                pos.exit_time = self._now_iso()
                if state is not None:
                    state.status = "ABORTED"
                self._persist()
                return ExecutionOutcome(False, "ABORTED", 0, 0.0, f"entry rejected: {exc}")

        if not oid:
            pos.filled_qty = 0
            pos.entry_price = 0.0
            pos.exit_time = self._now_iso()
            if state is not None:
                state.status = "ABORTED"
            self._persist()
            return ExecutionOutcome(False, "ABORTED", 0, 0.0, "empty entry order_id")

        pos.order_id = oid
        self._persist()

        try:
            status_str, filled, avg_px = _await_terminal(
                self.order_manager,
                oid,
                fill_timeout_sec=self.fill_timeout_sec,
                poll_sleep_sec=self.poll_sleep_sec,
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(pos, oid, "ENTRY", recorded_qty=exc_applied, recorded_px=exc_applied_px)
                raise
            self._mark_unresolved(pos, oid, "ENTRY", recorded_qty=exc_applied, recorded_px=exc_applied_px)
            return ExecutionOutcome(
                False,
                "UNRESOLVED",
                pos.filled_qty,
                pos.entry_price,
                f"entry status error: {exc}",
                unresolved=True,
            )

        return self._finalize_entry_fill(
            pos,
            oid,
            status_str,
            filled,
            avg_px,
            already_recorded_qty=exc_applied,
            already_recorded_px=exc_applied_px,
            fallback_px=price,
            state=state,
        )

    def _finalize_entry_fill(
        self,
        pos: Long180Position,
        oid: str,
        status_str: str,
        filled: int,
        avg_px: float,
        already_recorded_qty: int = 0,
        already_recorded_px: float = 0.0,
        fallback_px: float = 0.0,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        if status_str in TRANSIENT_STATUSES:
            rec_q = already_recorded_qty if already_recorded_qty > 0 else pos.unresolved_recorded_qty
            rec_p = already_recorded_px if already_recorded_px > 0 else pos.unresolved_recorded_px
            self._mark_unresolved(pos, oid, "ENTRY", recorded_qty=rec_q, recorded_px=rec_p)
            return ExecutionOutcome(
                False,
                "UNRESOLVED",
                pos.filled_qty,
                pos.entry_price,
                f"entry {oid} transient {status_str}",
                unresolved=True,
            )

        if filled > 0 or already_recorded_qty > 0:
            eff_filled = max(filled, already_recorded_qty) if (filled > 0 and already_recorded_qty > 0) else filled
            rem_entry = max(0, pos.target_qty - pos.filled_qty)
            new_tot, new_avg, _ = apply_cumulative_fill(
                pos.filled_qty,
                pos.entry_price,
                eff_filled,
                avg_px,
                already_recorded_qty=already_recorded_qty,
                already_recorded_px=already_recorded_px,
                fallback_px=fallback_px,
                remaining_open_qty=rem_entry,
            )
            pos.filled_qty = new_tot
            pos.entry_price = new_avg

        if status_str not in TERMINAL_ORDER_STATUSES:
            rec_q = max(already_recorded_qty, filled)
            rec_p = avg_px if avg_px > 0 else (already_recorded_px if already_recorded_px > 0 else fallback_px)
            if pos.filled_qty > 0:
                self._anchor_targets(pos)
            self._mark_unresolved(pos, oid, "ENTRY", recorded_qty=rec_q, recorded_px=rec_p if rec_q > 0 else 0.0)
            return ExecutionOutcome(
                False,
                "UNRESOLVED",
                pos.filled_qty,
                pos.entry_price,
                f"entry {oid} still {status_str}",
                unresolved=True,
            )

        clear_order_slices(self.order_manager, oid)
        self._clear_unresolved(pos)
        if pos.filled_qty > 0:
            self._anchor_targets(pos)
            if state is not None:
                state.status = "OPEN"
            self._persist()
            out_status = "COMPLETE" if pos.filled_qty >= pos.target_qty else "PARTIAL"
            msg = "filled" if out_status == "COMPLETE" else f"partial fill adopted filled={pos.filled_qty}/{pos.target_qty}"
            return ExecutionOutcome(True, out_status, pos.filled_qty, pos.entry_price, msg)

        pos.filled_qty = 0
        pos.entry_price = 0.0
        pos.exit_time = pos.exit_time or self._now_iso()
        if state is not None:
            state.status = "ABORTED"
        self._persist()
        return ExecutionOutcome(False, "ABORTED", 0, 0.0, f"0 filled ({status_str})")

    def _submit_sell_exit(
        self,
        pos: Long180Position,
        qty: int,
        price: float,
        reason: str,
        order_type: str,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        """Place one SELL-to-close attempt, accumulate fills cumulatively, and handle errors."""
        set_order_lot_size(self.order_manager, pos.lot_size)
        eff_product = pos.product or self.config.product
        oid = ""
        exc_applied = 0
        exc_applied_px = 0.0
        try:
            res = _sell_without_short_rollback(
                self.order_manager,
                symbol=pos.symbol,
                quantity=qty,
                price=price,
                order_type=order_type,
                buffer_pct=self.config.limit_buffer_pct if order_type == "LIMIT" else 0.0,
                min_buffer_rs=0.0,
                product=eff_product,
                tick_size=pos.tick_size,
            )
            oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, exc_filled, exc_avg = _extract_and_register_slice_exc(self.order_manager, exc)
            if exc_filled > 0:
                rem_open = pos.remaining_qty
                applied = min(exc_filled, rem_open)
                new_tot, new_avg, new_delta = apply_cumulative_fill(
                    pos.exit_filled_qty,
                    pos.exit_price,
                    applied,
                    exc_avg,
                    fallback_px=price,
                    remaining_open_qty=rem_open,
                )
                pos.exit_filled_qty = new_tot
                pos.exit_price = new_avg
                exc_applied = new_delta
                exc_applied_px = exc_avg if exc_avg > 0 else price
            if is_token_error(exc):
                sentinel = "UNCONFIRMED_EXIT" if (unconf or not placed_ids) else placed_ids[0]
                pos.exit_order_id = placed_ids[0] if placed_ids else ""
                rec_q = exc_applied if (placed_ids and not unconf and exc_applied > 0) else 0
                rec_p = exc_applied_px if rec_q > 0 else 0.0
                self._mark_unresolved(pos, sentinel, "EXIT", recorded_qty=rec_q, recorded_px=rec_p)
                raise
            if placed_ids and not unconf:
                oid = placed_ids[0]
            elif unconf:
                pos.exit_order_id = placed_ids[0] if placed_ids else ""
                self._mark_unresolved(pos, "UNCONFIRMED_EXIT", "EXIT")
                return ExecutionOutcome(
                    False,
                    "UNRESOLVED",
                    pos.exit_filled_qty,
                    pos.exit_price,
                    f"unconfirmed exit error: {exc}",
                    unresolved=True,
                )
            else:
                pos.exit_order_id = ""
                if pos.remaining_qty > 0:
                    if state is not None:
                        state.status = "OPEN"
                    if pos.pending_exit_reason and pos.pending_exit_reason not in URGENT_EXIT_REASONS:
                        pos.pending_exit_reason = ""
                self._persist()
                return ExecutionOutcome(False, "FAILED", pos.exit_filled_qty, pos.exit_price, f"exit order rejected: {exc}")

        if not oid:
            pos.exit_order_id = ""
            if pos.remaining_qty > 0:
                if state is not None:
                    state.status = "OPEN"
                if pos.pending_exit_reason and pos.pending_exit_reason not in URGENT_EXIT_REASONS:
                    pos.pending_exit_reason = ""
            self._persist()
            return ExecutionOutcome(False, "FAILED", pos.exit_filled_qty, pos.exit_price, "empty exit order_id")

        pos.exit_order_id = oid
        self._persist()

        try:
            status_str, filled, avg_px = _await_terminal(
                self.order_manager,
                oid,
                fill_timeout_sec=self.fill_timeout_sec,
                poll_sleep_sec=self.poll_sleep_sec,
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(pos, oid, "EXIT", recorded_qty=exc_applied, recorded_px=exc_applied_px)
                raise
            self._mark_unresolved(pos, oid, "EXIT", recorded_qty=exc_applied, recorded_px=exc_applied_px)
            return ExecutionOutcome(
                False,
                "UNRESOLVED",
                pos.exit_filled_qty,
                pos.exit_price,
                f"exit status error: {exc}",
                unresolved=True,
            )

        return self._apply_exit_status(
            pos,
            oid,
            status_str,
            filled,
            avg_px,
            reason=reason,
            already_recorded_qty=exc_applied,
            already_recorded_px=exc_applied_px,
            fallback_px=price,
            state=state,
        )

    def _apply_exit_status(
        self,
        pos: Long180Position,
        oid: str,
        status_str: str,
        filled: int,
        avg_px: float,
        reason: str,
        already_recorded_qty: int = 0,
        already_recorded_px: float = 0.0,
        fallback_px: float = 0.0,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        if status_str in TRANSIENT_STATUSES:
            rec_q = already_recorded_qty if already_recorded_qty > 0 else pos.unresolved_recorded_qty
            rec_p = already_recorded_px if already_recorded_px > 0 else pos.unresolved_recorded_px
            self._mark_unresolved(pos, oid, "EXIT", recorded_qty=rec_q, recorded_px=rec_p)
            return ExecutionOutcome(
                False,
                "UNRESOLVED",
                pos.exit_filled_qty,
                pos.exit_price,
                f"exit {oid} transient {status_str}",
                unresolved=True,
            )

        new_delta = 0
        if filled > 0 or already_recorded_qty > 0:
            eff_filled = max(filled, already_recorded_qty) if (filled > 0 and already_recorded_qty > 0) else filled
            rem_open = pos.remaining_qty
            new_tot, new_avg, new_delta = apply_cumulative_fill(
                pos.exit_filled_qty,
                pos.exit_price,
                eff_filled,
                avg_px,
                already_recorded_qty=already_recorded_qty,
                already_recorded_px=already_recorded_px,
                fallback_px=fallback_px,
                remaining_open_qty=rem_open,
            )
            pos.exit_filled_qty = new_tot
            pos.exit_price = new_avg

        if status_str not in TERMINAL_ORDER_STATUSES:
            rec_q = max(already_recorded_qty, filled)
            rec_p = avg_px if avg_px > 0 else (already_recorded_px if already_recorded_px > 0 else fallback_px)
            self._mark_unresolved(pos, oid, "EXIT", recorded_qty=rec_q, recorded_px=rec_p if rec_q > 0 else 0.0)
            return ExecutionOutcome(
                False,
                "UNRESOLVED",
                pos.exit_filled_qty,
                pos.exit_price,
                f"exit {oid} still {status_str}",
                unresolved=True,
            )

        clear_order_slices(self.order_manager, oid)
        self._clear_unresolved(pos)
        pos.exit_order_id = ""
        if pos.remaining_qty <= 0:
            pos.exit_time = pos.exit_time or self._now_iso()
            pos.exit_reason = reason or pos.exit_reason or pos.pending_exit_reason or "EXIT"
            pos.pending_exit_reason = ""
            if state is not None:
                state.status = "COMPLETED"
            self._persist()
            return ExecutionOutcome(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, f"closed ({pos.exit_reason})")

        if state is not None:
            state.status = "OPEN"
        if pos.pending_exit_reason and pos.pending_exit_reason not in URGENT_EXIT_REASONS:
            pos.pending_exit_reason = ""
        self._persist()
        return ExecutionOutcome(
            False,
            "PARTIAL" if (new_delta > 0 or filled > 0) else "FAILED",
            pos.exit_filled_qty,
            pos.exit_price,
            f"exit remaining {pos.remaining_qty} ({status_str})",
        )

    def exit_long(
        self,
        pos: Long180Position,
        bid_price: float,
        reason: str,
        kite: Any = None,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        """Close open long position via MIS pre-exit check, LIMIT first, and urgent MARKET escalation."""
        live_kite = self._resolve_kite(kite)
        if pos.unresolved_order_id:
            res_un = self.reconcile_unresolved(pos, kite=live_kite, state=state)
            if res_un.unresolved:
                return res_un
            if pos.remaining_qty <= 0:
                return ExecutionOutcome(
                    True,
                    "COMPLETE",
                    pos.exit_filled_qty,
                    pos.exit_price,
                    "resolved prior unresolved exit",
                )

        remaining = pos.remaining_qty
        if remaining <= 0:
            pos.exit_time = pos.exit_time or self._now_iso()
            pos.exit_reason = reason or pos.exit_reason or pos.pending_exit_reason or "EXIT"
            pos.pending_exit_reason = ""
            if state is not None:
                state.status = "COMPLETED"
            self._persist()
            return ExecutionOutcome(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, "already fully exited")

        eff_product = pos.product or self.config.product
        est_px = bid_price if bid_price > 0 else (pos.last_bid or pos.last_ltp or pos.exit_price or pos.entry_price)
        if self._eff_mode(state) == "LIVE" and live_kite is not None:
            already_flat, adj_qty = reconcile_pre_exit_long(
                live_kite,
                pos.symbol,
                remaining,
                label=pos.symbol,
                product=eff_product,
            )
            if already_flat:
                return self._settle_already_flat(pos, est_px, reason, state=state)
            if adj_qty < remaining:
                delta_ext = remaining - adj_qty
                new_tot, new_avg, _ = apply_cumulative_fill(
                    pos.exit_filled_qty,
                    pos.exit_price,
                    delta_ext,
                    est_px,
                    remaining_open_qty=remaining,
                )
                pos.exit_filled_qty = new_tot
                pos.exit_price = new_avg
                remaining = pos.remaining_qty
                if remaining <= 0:
                    return self._settle_already_flat(pos, est_px, reason, state=state)

        pos.pending_exit_reason = reason
        if state is not None:
            state.status = "EXITING"
        self._persist()

        use_limit = bid_price > 0 and self.config.order_type == "LIMIT"
        init_order_type = "LIMIT" if use_limit else "MARKET"
        ref_px = (
            max(pos.tick_size, float(bid_price))
            if use_limit
            else max(pos.tick_size, float(bid_price) if bid_price > 0 else (pos.last_bid or pos.last_ltp or pos.entry_price or pos.tick_size))
        )

        res = self._submit_sell_exit(pos, remaining, ref_px, reason, order_type=init_order_type, state=state)
        if res.success or res.unresolved:
            return res

        rem_after = pos.remaining_qty
        if rem_after > 0 and reason in URGENT_EXIT_REASONS and init_order_type == "LIMIT":
            pos.pending_exit_reason = reason
            if state is not None:
                state.status = "EXITING"
            self._persist()
            logger.warning(
                "[N180-EXEC] Escalating %s urgent exit (%s) remaining %d qty to MARKET.",
                pos.symbol,
                reason,
                rem_after,
            )
            esc_res = self._submit_sell_exit(pos, rem_after, ref_px, reason, order_type="MARKET", state=state)
            if not esc_res.success and not esc_res.unresolved and res.status == "PARTIAL" and esc_res.status == "FAILED":
                return ExecutionOutcome(
                    False,
                    "PARTIAL",
                    pos.exit_filled_qty,
                    pos.exit_price,
                    esc_res.message,
                )
            return esc_res
        return res

    def _reconcile_unconfirmed(
        self,
        pos: Long180Position,
        side: str,
        kite: Any,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        eff_product = pos.product or self.config.product
        expected_tx = "BUY" if side == "ENTRY" else "SELL"
        ok_orders, order_msg = _cancel_unconfirmed_working_orders(
            self.order_manager,
            pos.symbol,
            expected_tx,
            eff_product,
            kite,
            pos.symbol,
        )
        if not ok_orders:
            out_qty = pos.exit_filled_qty if side == "EXIT" else pos.filled_qty
            out_px = pos.exit_price if side == "EXIT" else pos.entry_price
            return ExecutionOutcome(False, "UNRESOLVED", out_qty, out_px, order_msg, unresolved=True)

        ok_pos, pos_msg, net_rows = _fetch_unconfirmed_net_positions(
            kite,
            self._unconfirmed_empty_polls,
            f"N180:{pos.symbol}:{side}",
            pos.symbol,
        )
        if not ok_pos or net_rows is None:
            out_qty = pos.exit_filled_qty if side == "EXIT" else pos.filled_qty
            out_px = pos.exit_price if side == "EXIT" else pos.entry_price
            return ExecutionOutcome(False, "UNRESOLVED", out_qty, out_px, pos_msg, unresolved=True)

        net_long_qty, net_buy_px = compute_net_position_from_rows(
            net_rows,
            pos.symbol,
            side="LONG",
            product=eff_product,
        )

        if side == "ENTRY":
            self._clear_unresolved(pos)
            if pos.order_id and not pos.order_id.startswith("UNCONFIRMED_"):
                clear_order_slices(self.order_manager, pos.order_id)
            if net_long_qty > 0:
                pos.filled_qty = net_long_qty
                pos.entry_price = round(net_buy_px, 4) if net_buy_px > 0 else pos.entry_price
                self._anchor_targets(pos)
                if state is not None:
                    state.status = "OPEN"
                self._persist()
                out_st = "COMPLETE" if net_long_qty >= pos.target_qty else "PARTIAL"
                return ExecutionOutcome(
                    True,
                    out_st,
                    net_long_qty,
                    pos.entry_price,
                    "unconfirmed entry adopted from positions",
                )
            pos.filled_qty = 0
            pos.entry_price = 0.0
            pos.exit_time = pos.exit_time or self._now_iso()
            if state is not None:
                state.status = "ABORTED"
            self._persist()
            return ExecutionOutcome(False, "ABORTED", 0, 0.0, "unconfirmed entry not on broker; aborted")

        prev_oid = pos.exit_order_id
        prev_filled = 0
        prev_avg = 0.0
        if prev_oid and not prev_oid.startswith("UNCONFIRMED_"):
            try:
                st_prev = self.order_manager.get_order_status(prev_oid) or {}
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning(
                    "[N180-EXEC] Cannot inspect prior exit order %s during unconfirmed recovery: %s",
                    prev_oid,
                    exc,
                )
                st_prev = {}
            clear_order_slices(self.order_manager, prev_oid)
            prev_filled = int(st_prev.get("filled_quantity") or 0)
            prev_avg = float(st_prev.get("average_price") or 0.0)
        self._clear_unresolved(pos)
        pos.exit_order_id = ""

        rem_open = pos.remaining_qty
        delta_closed = max(0, rem_open - net_long_qty)
        if delta_closed > 0:
            est_px = (
                prev_avg
                if (prev_avg > 0 and prev_filled >= delta_closed)
                else (pos.last_bid or pos.last_ltp or pos.exit_price or pos.entry_price)
            )
            new_tot, new_avg, _ = apply_cumulative_fill(
                pos.exit_filled_qty,
                pos.exit_price,
                delta_closed,
                est_px,
                remaining_open_qty=rem_open,
            )
            pos.exit_filled_qty = new_tot
            pos.exit_price = new_avg

        if pos.remaining_qty <= 0 or net_long_qty == 0:
            pos.exit_time = pos.exit_time or self._now_iso()
            pos.exit_reason = pos.exit_reason or pos.pending_exit_reason or "RECOVER_EXIT"
            pos.pending_exit_reason = ""
            if state is not None:
                state.status = "COMPLETED"
            self._persist()
            return ExecutionOutcome(
                True,
                "COMPLETE",
                pos.exit_filled_qty,
                pos.exit_price,
                "unconfirmed exit flat on broker",
            )

        if state is not None:
            state.status = "OPEN"
        if pos.pending_exit_reason and pos.pending_exit_reason not in URGENT_EXIT_REASONS:
            pos.pending_exit_reason = ""
        self._persist()
        return ExecutionOutcome(
            False,
            "PARTIAL" if pos.exit_filled_qty > 0 else "FAILED",
            pos.exit_filled_qty,
            pos.exit_price,
            f"unconfirmed exit left {net_long_qty} long",
        )

    def reconcile_unresolved(
        self,
        pos: Long180Position,
        kite: Any = None,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        """Resolve an UNCONFIRMED sentinel or non-terminal order before any retry."""
        live_kite = self._resolve_kite(kite)
        oid = pos.unresolved_order_id
        side = pos.unresolved_order_side
        if not oid:
            out_st = state.status if state is not None else ("OPEN" if pos.remaining_qty > 0 else "COMPLETE")
            return ExecutionOutcome(True, out_st, pos.remaining_qty, pos.entry_price, "no unresolved order")

        if not side:
            if "ENTRY" in oid or (state is not None and state.status == "ENTERING"):
                side = "ENTRY"
            elif "EXIT" in oid or (state is not None and state.status == "EXITING") or pos.exit_order_id or pos.pending_exit_reason:
                side = "EXIT"
            elif pos.filled_qty == 0:
                side = "ENTRY"
            else:
                side = "EXIT"

        if oid in ("UNCONFIRMED_ENTRY", "UNCONFIRMED_EXIT"):
            return self._reconcile_unconfirmed(pos, side, live_kite, state=state)

        try:
            st = self.order_manager.get_order_status(oid) or {}
        except Exception as exc:
            if is_token_error(exc):
                raise
            out_qty = pos.exit_filled_qty if side == "EXIT" else pos.filled_qty
            out_px = pos.exit_price if side == "EXIT" else pos.entry_price
            return ExecutionOutcome(False, "UNRESOLVED", out_qty, out_px, f"reconcile status error: {exc}", unresolved=True)

        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str not in TERMINAL_ORDER_STATUSES and status_str not in TRANSIENT_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[N180-EXEC] Cancel failed during resolve of %s: %s", oid, exc)
            try:
                st = self.order_manager.get_order_status(oid) or st
            except Exception as exc:
                if is_token_error(exc):
                    raise
                out_qty = pos.exit_filled_qty if side == "EXIT" else pos.filled_qty
                out_px = pos.exit_price if side == "EXIT" else pos.entry_price
                return ExecutionOutcome(False, "UNRESOLVED", out_qty, out_px, f"reconcile status error: {exc}", unresolved=True)
            status_str = str(st.get("status", "UNKNOWN")).upper()

        filled = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)
        if side == "ENTRY":
            return self._finalize_entry_fill(
                pos,
                oid,
                status_str,
                filled,
                avg_px,
                already_recorded_qty=pos.unresolved_recorded_qty,
                already_recorded_px=pos.unresolved_recorded_px,
                fallback_px=pos.unresolved_recorded_px or pos.entry_price or pos.trigger_price,
                state=state,
            )
        return self._apply_exit_status(
            pos,
            oid,
            status_str,
            filled,
            avg_px,
            reason=pos.pending_exit_reason or "RECOVER_EXIT",
            already_recorded_qty=pos.unresolved_recorded_qty,
            already_recorded_px=pos.unresolved_recorded_px,
            fallback_px=pos.unresolved_recorded_px or pos.exit_price or pos.last_bid or pos.last_ltp or pos.entry_price,
            state=state,
        )

    def _recover_entering(
        self,
        pos: Long180Position,
        live_kite: Any,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        if pos.order_id and not pos.order_id.startswith("UNCONFIRMED_"):
            pos.unresolved_order_id = pos.order_id
            pos.unresolved_order_side = "ENTRY"
            return self.reconcile_unresolved(pos, kite=live_kite, state=state)
        if pos.filled_qty == 0 and self._eff_mode(state) == "LIVE" and live_kite is not None:
            pos.unresolved_order_id = "UNCONFIRMED_ENTRY"
            pos.unresolved_order_side = "ENTRY"
            return self.reconcile_unresolved(pos, kite=live_kite, state=state)
        if pos.filled_qty > 0:
            self._anchor_targets(pos)
            if state is not None:
                state.status = "OPEN"
            self._persist()
            out_st = "COMPLETE" if pos.filled_qty >= pos.target_qty else "PARTIAL"
            return ExecutionOutcome(True, out_st, pos.filled_qty, pos.entry_price, "recovered ENTERING with fill")
        pos.exit_time = pos.exit_time or self._now_iso()
        if state is not None:
            state.status = "ABORTED"
        self._persist()
        return ExecutionOutcome(False, "ABORTED", 0, 0.0, "aborted interrupted ENTERING")

    def _recover_exiting(
        self,
        pos: Long180Position,
        live_kite: Any,
        current_bid: float,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        fallback_px = (
            current_bid
            if current_bid > 0
            else (pos.unresolved_recorded_px or pos.exit_price or pos.last_bid or pos.last_ltp or pos.entry_price)
        )
        if pos.exit_order_id and not pos.exit_order_id.startswith("UNCONFIRMED_"):
            try:
                st = self.order_manager.get_order_status(pos.exit_order_id) or {}
            except Exception as exc:
                if is_token_error(exc):
                    raise
                self._mark_unresolved(
                    pos,
                    pos.exit_order_id,
                    "EXIT",
                    recorded_qty=pos.unresolved_recorded_qty,
                    recorded_px=pos.unresolved_recorded_px,
                )
                return ExecutionOutcome(
                    False,
                    "UNRESOLVED",
                    pos.exit_filled_qty,
                    pos.exit_price,
                    f"recover status error: {exc}",
                    unresolved=True,
                )
            status_str = str(st.get("status", "UNKNOWN")).upper()
            if status_str not in TERMINAL_ORDER_STATUSES:
                pos.unresolved_order_id = pos.exit_order_id
                pos.unresolved_order_side = "EXIT"
                return self.reconcile_unresolved(pos, kite=live_kite, state=state)
            filled = int(st.get("filled_quantity") or 0)
            avg_px = float(st.get("average_price") or 0.0)
            res = self._apply_exit_status(
                pos,
                pos.exit_order_id,
                status_str,
                filled,
                avg_px,
                reason=pos.pending_exit_reason or "RECOVER_EXIT",
                already_recorded_qty=pos.unresolved_recorded_qty,
                already_recorded_px=pos.unresolved_recorded_px,
                fallback_px=pos.unresolved_recorded_px or fallback_px,
                state=state,
            )
            if pos.remaining_qty <= 0 or res.unresolved:
                return res

        eff_product = pos.product or self.config.product
        if not pos.exit_order_id and self._eff_mode(state) == "LIVE" and live_kite is not None and pos.remaining_qty > 0:
            ok_orders, order_msg = _cancel_unconfirmed_working_orders(
                self.order_manager,
                pos.symbol,
                "SELL",
                eff_product,
                live_kite,
                pos.symbol,
            )
            if not ok_orders:
                self._mark_unresolved(pos, "UNCONFIRMED_EXIT", "EXIT")
                return ExecutionOutcome(False, "UNRESOLVED", pos.exit_filled_qty, pos.exit_price, order_msg, unresolved=True)

        if self._eff_mode(state) == "LIVE" and live_kite is not None and pos.remaining_qty > 0:
            already_flat, adj_qty = reconcile_pre_exit_long(
                live_kite,
                pos.symbol,
                pos.remaining_qty,
                label=pos.symbol,
                product=eff_product,
            )
            if already_flat:
                return self._settle_already_flat(
                    pos,
                    fallback_px,
                    pos.pending_exit_reason or "RECOVER_EXIT",
                    state=state,
                )
            if adj_qty < pos.remaining_qty:
                delta_ext = pos.remaining_qty - adj_qty
                new_tot, new_avg, _ = apply_cumulative_fill(
                    pos.exit_filled_qty,
                    pos.exit_price,
                    delta_ext,
                    fallback_px,
                    remaining_open_qty=pos.remaining_qty,
                )
                pos.exit_filled_qty = new_tot
                pos.exit_price = new_avg

        if pos.remaining_qty <= 0:
            pos.exit_order_id = ""
            pos.exit_time = pos.exit_time or self._now_iso()
            pos.exit_reason = pos.exit_reason or pos.pending_exit_reason or "RECOVER_EXIT"
            pos.pending_exit_reason = ""
            if state is not None:
                state.status = "COMPLETED"
            self._persist()
            return ExecutionOutcome(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, "recovered EXITING complete")

        if pos.pending_exit_reason and pos.pending_exit_reason not in URGENT_EXIT_REASONS:
            pos.pending_exit_reason = ""
        if state is not None:
            state.status = "OPEN"
        self._persist()
        return ExecutionOutcome(True, "OPEN", pos.remaining_qty, pos.entry_price, "recovered interrupted EXITING to OPEN")

    def recover_interrupted(
        self,
        pos: Long180Position,
        kite: Any = None,
        current_bid: float = 0.0,
        state: Optional[Nifty180BuyerState] = None,
    ) -> ExecutionOutcome:
        """Recover a position interrupted across restarts in ENTERING or EXITING state."""
        live_kite = self._resolve_kite(kite)
        if pos.unresolved_order_id:
            was_exit_side = (
                pos.unresolved_order_side == "EXIT"
                or "EXIT" in pos.unresolved_order_id
                or (state is not None and state.status == "EXITING")
            )
            res = self.reconcile_unresolved(pos, kite=live_kite, state=state)
            if res.unresolved:
                return res
            if was_exit_side and pos.filled_qty > 0 and pos.remaining_qty > 0:
                return ExecutionOutcome(True, "OPEN", pos.remaining_qty, pos.entry_price, res.message)
            if state is not None and state.status in ("OPEN", "COMPLETED", "ABORTED"):
                return res
            if pos.filled_qty == 0 or pos.remaining_qty == 0 or (not pos.pending_exit_reason and not pos.exit_order_id):
                return res

        if state is not None:
            is_entering = state.status == "ENTERING"
            is_exiting = state.status == "EXITING"
        else:
            is_exiting = pos.filled_qty > 0 and pos.remaining_qty > 0 and bool(
                pos.exit_order_id or pos.pending_exit_reason or pos.exit_filled_qty > 0
            )
            is_entering = (not is_exiting) and (pos.filled_qty == 0)

        if is_entering:
            return self._recover_entering(pos, live_kite, state=state)
        if is_exiting:
            return self._recover_exiting(pos, live_kite, current_bid, state=state)
        if pos.filled_qty > 0 and pos.remaining_qty <= 0:
            if state is not None:
                state.status = "COMPLETED"
            self._persist()
            return ExecutionOutcome(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, "already exited")
        return ExecutionOutcome(True, "OPEN", pos.remaining_qty, pos.entry_price, "no recovery needed")
