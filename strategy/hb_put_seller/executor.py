"""Order execution, timeout recovery, and pre-exit reconciliation for High-Beta Put Seller."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time as time_mod
from typing import Any, Dict, Optional, Tuple

from kite.client import is_token_error
from strategy.broker_utils import reconcile_pre_exit_short
from strategy.hb_put_seller.models import HbPutDeskState, ShortPutPosition
from strategy.protocols import OrderExecutionPort, clear_order_slices, set_order_lot_size
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.hb_put_seller.executor")

_TERMINAL_STATUSES = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})
_URGENT_EXIT_REASONS = frozenset({"EMA20_LOW_SL", "PRE_EXPIRY"})


@dataclass(frozen=True)
class LegExecutionResult:
    """Outcome of a single short-put entry or buy-to-cover exit attempt."""

    ok: bool
    status: str  # COMPLETE | PARTIAL | UNRESOLVED | FAILED | ALREADY_FLAT
    filled_qty: int
    avg_price: float
    order_id: str
    error: str = ""


class HbPutExecutor:
    """Executes single-leg NRML short-put entries and exits with cumulative-fill tracking."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        state_store: JsonStateStore,
        product: str = "NRML",
        fill_timeout_sec: float = 10.0,
        poll_sleep_sec: float = 0.25,
    ) -> None:
        self.order_manager = order_manager
        self.state_store = state_store
        self.product = product.upper()
        self.fill_timeout_sec = max(0.01, float(fill_timeout_sec))
        self.poll_sleep_sec = max(0.005, float(poll_sleep_sec))

    def _await_order_terminal(
        self,
        order_id: str,
        fallback_price: float,
    ) -> Tuple[str, int, float]:
        """Poll get_order_status until terminal; cancel & re-query cumulative fills on timeout."""
        if not order_id:
            return "REJECTED", 0, 0.0
        deadline = time_mod.monotonic() + self.fill_timeout_sec
        last_st: Dict[str, Any] = {}

        while True:
            st = self.order_manager.get_order_status(order_id) or {}
            last_st = st
            status_str = str(st.get("status", "UNKNOWN")).upper()
            if status_str in _TERMINAL_STATUSES:
                filled = int(st.get("filled_quantity") or 0)
                avg_px = float(st.get("average_price") or (fallback_price if filled > 0 else 0.0))
                return status_str, filled, avg_px
            if time_mod.monotonic() >= deadline:
                break
            time_mod.sleep(self.poll_sleep_sec)

        try:
            self.order_manager.cancel_order(order_id)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[HB-EXEC] Cancel failed for timed-out order %s: %s", order_id, exc)

        final_st = self.order_manager.get_order_status(order_id) or last_st
        status_str = str(final_st.get("status", "UNKNOWN")).upper()
        filled = int(final_st.get("filled_quantity") or 0)
        avg_px = float(final_st.get("average_price") or (fallback_price if filled > 0 else 0.0))
        return status_str, filled, avg_px

    def reconcile_unresolved(self, pos: ShortPutPosition, state: HbPutDeskState) -> Tuple[bool, str]:
        """Verify any prior unresolved order reaches terminal state and account for cumulative fills."""
        oid = pos.unresolved_order_id
        if not oid:
            return True, ""

        st = self.order_manager.get_order_status(oid) or {}
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str not in _TERMINAL_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[HB-EXEC] Cancel during unresolved reconcile failed (%s): %s", oid, exc)
            st = self.order_manager.get_order_status(oid) or st
            status_str = str(st.get("status", "UNKNOWN")).upper()

        if status_str not in _TERMINAL_STATUSES:
            return False, f"order {oid} ({pos.unresolved_order_side}) still {status_str}"

        filled = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)
        side = pos.unresolved_order_side.upper()

        if side == "ENTRY":
            if filled > 0:
                if avg_px > 0:
                    pos.entry_price = avg_px
                pos.filled_qty = max(pos.filled_qty, filled)
                pos.status = "OPEN"
            elif pos.filled_qty <= 0:
                pos.status = "ABORTED"
            else:
                pos.status = "OPEN"
        elif side == "EXIT":
            if filled > 0:
                prev_exited = pos.exit_filled_qty
                total_exited = prev_exited + filled
                if total_exited > 0 and avg_px > 0:
                    pos.exit_price = round(
                        ((pos.exit_price * prev_exited) + (avg_px * filled)) / total_exited,
                        2,
                    )
                pos.exit_filled_qty = total_exited
                pos.filled_qty = max(0, pos.filled_qty - filled)
            pos.status = "CLOSED" if pos.filled_qty == 0 else "OPEN"

        pos.unresolved_order_id = ""
        pos.unresolved_order_side = ""
        clear_order_slices(self.order_manager, oid)
        self.state_store.save(state.to_dict())
        return True, f"reconciled {side} {oid} ({status_str}, filled={filled})"

    def enter_short_put(
        self,
        pos: ShortPutPosition,
        state: HbPutDeskState,
        sell_price: float,
    ) -> LegExecutionResult:
        """Place NRML SELL order for 1 lot (or lots * lot_size) with restart-safe state updates."""
        set_order_lot_size(self.order_manager, pos.lot_size)
        pos.status = "ENTERING"
        state.positions[pos.underlying] = pos
        self.state_store.save(state.to_dict())

        try:
            res = self.order_manager.sell(
                symbol=pos.opt_tsym,
                quantity=pos.target_qty,
                price=sell_price,
                reason="HB_PUT_ENTRY",
                order_type="LIMIT",
                product=self.product,
                tick_size=pos.tick_size,
                buffer_pct=0.02,
            )
        except Exception as exc:
            if is_token_error(exc):
                raise
            placed_ids = list(getattr(exc, "placed_order_ids", []) or [])
            if placed_ids or getattr(exc, "unconfirmed_submit", False):
                oid = str(placed_ids[0]) if placed_ids else "UNCONFIRMED_ENTRY"
                pos.entry_order_id = oid
                pos.unresolved_order_id = oid
                pos.unresolved_order_side = "ENTRY"
                self.state_store.save(state.to_dict())
                return LegExecutionResult(False, "UNRESOLVED", 0, 0.0, oid, str(exc))
            state.positions.pop(pos.underlying, None)
            self.state_store.save(state.to_dict())
            return LegExecutionResult(False, "FAILED", 0, 0.0, "", str(exc))

        oid = str(res.get("order_id", ""))
        pos.entry_order_id = oid
        self.state_store.save(state.to_dict())

        status_str, filled, avg_px = self._await_order_terminal(oid, sell_price)
        if status_str not in _TERMINAL_STATUSES:
            pos.unresolved_order_id = oid
            pos.unresolved_order_side = "ENTRY"
            self.state_store.save(state.to_dict())
            return LegExecutionResult(False, "UNRESOLVED", filled, avg_px, oid, f"entry status={status_str}")

        clear_order_slices(self.order_manager, oid)
        if filled <= 0:
            state.positions.pop(pos.underlying, None)
            self.state_store.save(state.to_dict())
            return LegExecutionResult(False, "FAILED", 0, 0.0, oid, f"entry {status_str} with 0 fill")

        pos.filled_qty = filled
        pos.entry_price = round(avg_px if avg_px > 0 else sell_price, 2)
        pos.status = "OPEN"
        self.state_store.save(state.to_dict())
        leg_status = "COMPLETE" if filled >= pos.target_qty else "PARTIAL"
        return LegExecutionResult(True, leg_status, filled, pos.entry_price, oid)

    def exit_short_put(
        self,
        pos: ShortPutPosition,
        state: HbPutDeskState,
        buyback_price: float,
        reason: str,
        kite: Any,
    ) -> LegExecutionResult:
        """Close short put via pre-exit broker reconciliation and LIMIT -> MARKET escalation on urgent exits."""
        resolved, msg = self.reconcile_unresolved(pos, state)
        if not resolved:
            return LegExecutionResult(False, "UNRESOLVED", 0, 0.0, pos.unresolved_order_id, msg)
        if pos.filled_qty <= 0 or pos.status == "CLOSED":
            return LegExecutionResult(True, "ALREADY_FLAT", 0, pos.exit_price, "")

        if self.order_manager.mode == "LIVE":
            already_flat, effective_qty = reconcile_pre_exit_short(
                kite, pos.opt_tsym, pos.filled_qty, label=f"HB-{pos.underlying}"
            )
            if already_flat:
                pos.filled_qty = 0
                pos.status = "CLOSED"
                self.state_store.save(state.to_dict())
                return LegExecutionResult(True, "ALREADY_FLAT", 0, buyback_price, "")
            if 0 < effective_qty < pos.filled_qty:
                pos.filled_qty = effective_qty
                self.state_store.save(state.to_dict())
        else:
            effective_qty = pos.filled_qty

        set_order_lot_size(self.order_manager, pos.lot_size)
        pos.status = "EXITING"
        pos.pending_exit_reason = reason
        self.state_store.save(state.to_dict())

        attempts = [("LIMIT", 0.03)]
        if reason in _URGENT_EXIT_REASONS:
            attempts.append(("MARKET", 0.05))

        for order_type, buf in attempts:
            rem_qty = min(effective_qty, pos.filled_qty)
            if rem_qty <= 0:
                pos.status = "CLOSED"
                self.state_store.save(state.to_dict())
                return LegExecutionResult(True, "COMPLETE", 0, pos.exit_price, "")

            try:
                res = self.order_manager.buy_to_cover(
                    symbol=pos.opt_tsym,
                    quantity=rem_qty,
                    price=buyback_price,
                    reason=reason,
                    order_type=order_type,
                    product=self.product,
                    tick_size=pos.tick_size,
                    buffer_pct=buf,
                )
            except Exception as exc:
                if is_token_error(exc):
                    raise
                placed_ids = list(getattr(exc, "placed_order_ids", []) or [])
                if placed_ids or getattr(exc, "unconfirmed_submit", False):
                    oid = str(placed_ids[0]) if placed_ids else "UNCONFIRMED_EXIT"
                    pos.exit_order_id = oid
                    pos.unresolved_order_id = oid
                    pos.unresolved_order_side = "EXIT"
                    self.state_store.save(state.to_dict())
                    return LegExecutionResult(False, "UNRESOLVED", 0, 0.0, oid, str(exc))
                logger.warning("[HB-EXEC] Exit %s (%s) failed for %s: %s", order_type, reason, pos.opt_tsym, exc)
                continue

            oid = str(res.get("order_id", ""))
            pos.exit_order_id = oid
            self.state_store.save(state.to_dict())

            status_str, filled, avg_px = self._await_order_terminal(oid, buyback_price)
            if status_str not in _TERMINAL_STATUSES:
                pos.unresolved_order_id = oid
                pos.unresolved_order_side = "EXIT"
                self.state_store.save(state.to_dict())
                return LegExecutionResult(False, "UNRESOLVED", filled, avg_px, oid, f"exit status={status_str}")

            clear_order_slices(self.order_manager, oid)
            if filled > 0:
                prev_ex = pos.exit_filled_qty
                new_ex = prev_ex + filled
                px_used = avg_px if avg_px > 0 else buyback_price
                pos.exit_price = round(((pos.exit_price * prev_ex) + (px_used * filled)) / new_ex, 2)
                pos.exit_filled_qty = new_ex
                pos.filled_qty = max(0, pos.filled_qty - filled)
                if pos.filled_qty == 0:
                    pos.status = "CLOSED"
                    pos.pending_exit_reason = ""
                    self.state_store.save(state.to_dict())
                    return LegExecutionResult(True, "COMPLETE", new_ex, pos.exit_price, oid)
                pos.status = "OPEN"
                self.state_store.save(state.to_dict())

        pos.status = "OPEN" if pos.filled_qty > 0 else "CLOSED"
        self.state_store.save(state.to_dict())
        return LegExecutionResult(False, "PARTIAL" if pos.exit_filled_qty > 0 else "FAILED", pos.exit_filled_qty, pos.exit_price, pos.exit_order_id, "exit incomplete")
