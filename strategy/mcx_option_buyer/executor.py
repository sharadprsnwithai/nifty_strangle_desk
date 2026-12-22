"""Crash-safe single-leg long-option execution with partial-fill & unresolved-order recovery."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time as time_mod
from typing import Any, Dict, Optional, Tuple

from kite.client import is_token_error
from strategy.broker_utils import reconcile_pre_exit_long
from strategy.mcx_option_buyer.models import OptionBuyerPositionState
from strategy.mcx_option_buyer.signals import BreakoutCandidate
from strategy.mcx_option_buyer.specs import McxOptionBuyerSpec
from strategy.protocols import OrderExecutionPort, PositionBook, clear_order_slices, set_order_lot_size
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_option_buyer.executor")

_TERMINAL_STATUSES = {"COMPLETE", "CANCELLED", "REJECTED"}


@dataclass(frozen=True)
class LongExecutionResult:
    """Outcome of a single-leg long option entry or exit attempt."""

    ok: bool
    fill_price: float
    filled_qty: int
    order_id: str
    error: Optional[str] = None


class McxOptionBuyerExecutor:
    """Executes long MCX option entries and exits with restart-safe order reconciliation."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        spec: McxOptionBuyerSpec,
        state_store: JsonStateStore,
        product: str = "NRML",
        fill_timeout_sec: float = 10.0,
        poll_sleep_sec: float = 0.25,
    ) -> None:
        self.order_manager = order_manager
        self.spec = spec
        self.state_store = state_store
        self.product = product.upper()
        self.fill_timeout_sec = max(0.01, float(fill_timeout_sec))
        self.poll_sleep_sec = max(0.005, float(poll_sleep_sec))

    def _await_order_terminal(self, order_res: Dict[str, Any], fallback_price: float) -> Tuple[str, int, float]:
        oid = str(order_res.get("order_id", ""))
        deadline = time_mod.monotonic() + self.fill_timeout_sec
        last_status: Dict[str, Any] = {}

        while True:
            st = self.order_manager.get_order_status(oid)
            last_status = st or {}
            status_str = str(last_status.get("status", "UNKNOWN")).upper()
            if status_str in _TERMINAL_STATUSES:
                filled = int(last_status.get("filled_quantity") or 0)
                avg_px = float(last_status.get("average_price") or fallback_price)
                return status_str, filled, avg_px
            if time_mod.monotonic() >= deadline:
                logger.warning(
                    "[MCX-BUY-EXEC] Order %s timed out after %.2fs (last_status=%s); requesting cancel.",
                    oid,
                    self.fill_timeout_sec,
                    last_status.get("status", "UNKNOWN"),
                )
                break
            time_mod.sleep(self.poll_sleep_sec)

        try:
            self.order_manager.cancel_order(oid)
        except Exception as exc:
            logger.warning("[MCX-BUY-EXEC] Cancel attempt failed for %s: %s", oid, exc)

        final_st = self.order_manager.get_order_status(oid) or last_status
        status_str = str(final_st.get("status", "UNKNOWN")).upper()
        filled = int(final_st.get("filled_quantity") or 0)
        avg_px = float(final_st.get("average_price") or fallback_price)
        return status_str, filled, avg_px

    @staticmethod
    def _accumulate_exit_fill(state: OptionBuyerPositionState, filled: int, fill_px: float) -> None:
        if filled <= 0:
            return
        prev_q = state.exit_filled_qty
        prev_p = state.exit_price
        new_q = prev_q + filled
        state.exit_price = round(((prev_p * prev_q) + (fill_px * filled)) / new_q, 4)
        state.exit_filled_qty = new_q

    def reconcile_unresolved_order(
        self,
        state: OptionBuyerPositionState,
        desk_state_saver: Any,
    ) -> Tuple[bool, str]:
        """Confirm any prior timed-out order is terminal before issuing a retry."""
        oid = state.unresolved_order_id
        if not oid:
            return True, ""

        st = self.order_manager.get_order_status(oid) or {}
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str not in _TERMINAL_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
                logger.warning("[MCX-BUY-EXEC] Cancel retry failed for %s: %s", oid, exc)
            st = self.order_manager.get_order_status(oid) or st
            status_str = str(st.get("status", "UNKNOWN")).upper()

        if status_str not in _TERMINAL_STATUSES:
            return False, f"Prior order {oid} still non-terminal ({status_str}); deferring retry"

        filled = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)
        side = state.unresolved_order_side
        if side == "ENTRY":
            state.filled_qty = filled
            if avg_px > 0:
                state.entry_price = avg_px
            if filled > 0:
                state.status = "OPEN"
            else:
                state.reset_active_leg()
        elif side == "EXIT":
            state.filled_qty = max(0, state.filled_qty - filled)
            self._accumulate_exit_fill(state, filled, avg_px)

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        desk_state_saver()
        logger.info(
            "[MCX-BUY-EXEC] Reconciled prior order %s (%s): status=%s, filled=%d, avg=%.2f -> status=%s, held=%d.",
            oid,
            side,
            status_str,
            filled,
            avg_px,
            state.status,
            state.filled_qty,
        )
        return True, ""

    def enter_long(
        self,
        state: OptionBuyerPositionState,
        candidate: BreakoutCandidate,
        lots: int,
        desk_state_saver: Any,
    ) -> LongExecutionResult:
        """Buy long MCX option via marketable LIMIT order and persist exact fill."""
        resolved, err = self.reconcile_unresolved_order(state, desk_state_saver)
        if not resolved:
            return LongExecutionResult(False, 0.0, 0, state.entry_order_id, err)

        set_order_lot_size(self.order_manager, 1)
        state.status = "ENTERING"
        state.symbol = self.spec.name
        state.direction = candidate.direction
        state.opt_type = candidate.opt_type
        state.opt_tsym = candidate.opt_tsym
        state.strike = candidate.strike
        state.lots = lots
        state.contract_multiplier = self.spec.contract_multiplier
        desk_state_saver()

        try:
            res = self.order_manager.buy(
                symbol=candidate.opt_tsym,
                quantity=lots,
                price=candidate.ask,
                reason=f"DONCHIAN_{candidate.direction}",
                order_type="LIMIT",
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=0.02,
            )
            oid = str(res.get("order_id", ""))
            state.entry_order_id = oid
            status_str, filled, fill_px = self._await_order_terminal(res, candidate.ask)
            if status_str not in _TERMINAL_STATUSES:
                state.unresolved_order_id = oid
                state.unresolved_order_side = "ENTRY"
                desk_state_saver()
                return LongExecutionResult(False, 0.0, filled, oid, f"Entry order unresolved ({status_str})")

            if filled <= 0:
                state.reset_active_leg()
                desk_state_saver()
                return LongExecutionResult(False, 0.0, 0, oid, f"Entry order {status_str} with 0 filled")

            state.status = "OPEN"
            state.filled_qty = filled
            state.lots = filled
            state.entry_price = round(fill_px, 4)
            state.best_spot = candidate.spot
            state.last_spot = candidate.spot
            state.last_opt_bid = candidate.bid
            desk_state_saver()
            return LongExecutionResult(True, state.entry_price, filled, oid, None)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[MCX-BUY-EXEC] Entry failed for %s: %s", candidate.opt_tsym, exc)
            state.reset_active_leg()
            desk_state_saver()
            return LongExecutionResult(False, 0.0, 0, state.entry_order_id, str(exc))

    def exit_long(
        self,
        state: OptionBuyerPositionState,
        bid_price: float,
        reason: str,
        desk_state_saver: Any,
    ) -> LongExecutionResult:
        """Sell-to-close open long MCX option with pre-exit broker reconciliation."""
        resolved, err = self.reconcile_unresolved_order(state, desk_state_saver)
        if not resolved:
            return LongExecutionResult(False, state.exit_price, 0, state.exit_order_id, err)

        if state.filled_qty > 0 and getattr(self.order_manager, "mode", "PAPER") == "LIVE":
            kite = getattr(self.order_manager, "kite", None)
            if isinstance(kite, PositionBook):
                already_flat, remaining = reconcile_pre_exit_long(kite, state.opt_tsym, state.filled_qty, label=self.spec.name)
                if already_flat:
                    remaining = 0
                if remaining != state.filled_qty:
                    state.filled_qty = remaining
                    desk_state_saver()

        if state.filled_qty <= 0:
            final_px = state.exit_price or bid_price
            final_qty = state.exit_filled_qty
            clear_order_slices(self.order_manager, state.entry_order_id, state.exit_order_id, state.unresolved_order_id)
            state.reset_active_leg()
            desk_state_saver()
            return LongExecutionResult(True, final_px, final_qty, state.exit_order_id, None)

        set_order_lot_size(self.order_manager, 1)
        state.status = "EXITING"
        state.pending_exit_reason = reason
        desk_state_saver()

        try:
            qty_rem = state.filled_qty
            res = self.order_manager.sell(
                symbol=state.opt_tsym,
                quantity=qty_rem,
                price=max(self.spec.tick_size, bid_price),
                order_type="LIMIT",
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=0.02,
                rollback_on_slice_error=False,
            )
            oid = str(res.get("order_id", ""))
            state.exit_order_id = oid
            status_str, filled, fill_px = self._await_order_terminal(res, bid_price)
            if status_str not in _TERMINAL_STATUSES:
                state.unresolved_order_id = oid
                state.unresolved_order_side = "EXIT"
                desk_state_saver()
                return LongExecutionResult(False, state.exit_price, filled, oid, f"Exit order unresolved ({status_str})")

            state.filled_qty = max(0, qty_rem - filled)
            self._accumulate_exit_fill(state, filled, fill_px)
            desk_state_saver()

            if state.filled_qty > 0 or status_str != "COMPLETE":
                return LongExecutionResult(
                    False,
                    state.exit_price,
                    state.exit_filled_qty,
                    oid,
                    f"Exit incomplete ({status_str}, remaining={state.filled_qty})",
                )

            final_px = state.exit_price
            final_qty = state.exit_filled_qty
            clear_order_slices(self.order_manager, state.entry_order_id, state.exit_order_id, state.unresolved_order_id)
            state.reset_active_leg()
            desk_state_saver()
            return LongExecutionResult(True, final_px, final_qty, oid, None)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[MCX-BUY-EXEC] Exit failed for %s (%s): %s", state.opt_tsym, reason, exc)
            desk_state_saver()
            return LongExecutionResult(False, state.exit_price, state.exit_filled_qty, state.exit_order_id, str(exc))
