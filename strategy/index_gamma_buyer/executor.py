"""Restart-safe single-leg NFO/BFO long-option executor supporting unit quantities and scale-outs."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time as time_mod
from typing import Any, Callable, Dict, List, Optional, Tuple

from kite.client import is_token_error
from strategy.broker_utils import get_broker_net_long, reconcile_pre_exit_long
from strategy.index_gamma_buyer.models import GammaBuyerPositionState
from strategy.index_gamma_buyer.signals import GammaBlastCandidate
from strategy.index_gamma_buyer.specs import IndexGammaBuyerSpec
from strategy.protocols import (
    OrderExecutionPort,
    PositionBook,
    clear_order_slices,
    register_order_slices,
    set_order_lot_size,
)

logger = logging.getLogger("strategy.index_gamma_buyer.executor")

_TERMINAL_STATUSES = {"COMPLETE", "CANCELLED", "REJECTED"}


@dataclass(frozen=True)
class GammaExecutionResult:
    """Outcome of a long index-option entry, scale-out, or exit attempt."""

    ok: bool
    fill_price: float
    filled_qty: int
    order_id: str
    error: Optional[str] = None


class IndexGammaBuyerExecutor:
    """Executes long NIFTY/SENSEX option entries, partial scale-outs, and exits."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        spec: IndexGammaBuyerSpec,
        product: str = "MIS",
        fill_timeout_sec: float = 10.0,
        poll_sleep_sec: float = 0.25,
    ) -> None:
        self.order_manager = order_manager
        self.spec = spec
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
                    "[GAMMA-BUY-EXEC] Order %s timed out after %.2fs (last_status=%s); requesting cancel.",
                    oid,
                    self.fill_timeout_sec,
                    last_status.get("status", "UNKNOWN"),
                )
                break
            time_mod.sleep(self.poll_sleep_sec)

        try:
            self.order_manager.cancel_order(oid)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[GAMMA-BUY-EXEC] Cancel attempt failed for %s: %s", oid, exc)

        final_st = self.order_manager.get_order_status(oid) or last_status
        status_str = str(final_st.get("status", "UNKNOWN")).upper()
        filled = int(final_st.get("filled_quantity") or 0)
        avg_px = float(final_st.get("average_price") or fallback_price)
        return status_str, filled, avg_px

    @staticmethod
    def _accumulate_exit_fill(state: GammaBuyerPositionState, filled: int, fill_px: float) -> None:
        if filled <= 0:
            return
        prev_q = state.exit_filled_qty
        prev_p = state.exit_price
        new_q = prev_q + filled
        state.exit_price = round(((prev_p * prev_q) + (fill_px * filled)) / new_q, 4)
        state.exit_filled_qty = new_q

    def reconcile_unresolved_order(
        self,
        state: GammaBuyerPositionState,
        desk_state_saver: Callable[[], Any],
    ) -> Tuple[bool, str]:
        """Confirm any prior timed-out order is terminal before issuing a new order."""
        oid = state.unresolved_order_id
        if not oid:
            return True, ""

        side = state.unresolved_order_side
        slice_ids = state.entry_order_ids if side == "ENTRY" else state.exit_order_ids
        if slice_ids:
            register_order_slices(self.order_manager, oid, slice_ids)

        st = self.order_manager.get_order_status(oid) or {}
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str not in _TERMINAL_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[GAMMA-BUY-EXEC] Cancel retry failed for %s: %s", oid, exc)
            st = self.order_manager.get_order_status(oid) or st
            status_str = str(st.get("status", "UNKNOWN")).upper()

        if status_str not in _TERMINAL_STATUSES:
            return False, f"Prior order {oid} still non-terminal ({status_str}); deferring retry"

        filled = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)
        if side == "ENTRY":
            if filled <= 0 and getattr(self.order_manager, "mode", "PAPER") == "LIVE":
                kite = getattr(self.order_manager, "kite", None)
                if isinstance(kite, PositionBook) and state.opt_tsym:
                    broker_qty, broker_px = get_broker_net_long(kite, state.opt_tsym)
                    if broker_qty > 0:
                        filled = broker_qty
                        if broker_px > 0:
                            avg_px = broker_px
            state.filled_qty = filled
            if avg_px > 0:
                state.entry_price = round(avg_px, 4)
                state.peak_price = max(state.peak_price, state.entry_price)
            if filled > 0:
                state.lots = max(1, filled // max(1, state.lot_size))
                state.status = "OPEN"
            else:
                clear_order_slices(self.order_manager, state.entry_order_id, oid)
                state.reset_active_leg()
        elif side == "EXIT":
            state.filled_qty = max(0, state.filled_qty - filled)
            state.lots = max(0, state.filled_qty // max(1, state.lot_size))
            self._accumulate_exit_fill(state, filled, avg_px or state.last_opt_bid)
            if state.pending_exit_reason == "SCALE_OUT_TARGET" and filled > 0:
                state.scaled_out = True
                if state.filled_qty > 0:
                    state.status = "OPEN"
                    state.pending_exit_reason = ""

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        desk_state_saver()
        logger.info(
            "[GAMMA-BUY-EXEC] Reconciled prior order %s (%s): status=%s, filled=%d, avg=%.2f -> status=%s, held=%d.",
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
        state: GammaBuyerPositionState,
        candidate: GammaBlastCandidate,
        lots: int,
        desk_state_saver: Callable[[], Any],
    ) -> GammaExecutionResult:
        """Buy long index option via marketable LIMIT order and persist exact fill."""
        resolved, err = self.reconcile_unresolved_order(state, desk_state_saver)
        if not resolved:
            return GammaExecutionResult(False, 0.0, 0, state.entry_order_id, err)

        lot_size = max(1, int(candidate.lot_size))
        qty = lots * lot_size
        set_order_lot_size(self.order_manager, lot_size)
        state.status = "ENTERING"
        state.symbol = self.spec.name
        state.direction = candidate.direction
        state.opt_type = candidate.opt_type
        state.opt_tsym = candidate.opt_tsym
        state.opt_exchange = candidate.opt_exchange
        state.opt_token = candidate.opt_token
        state.strike = candidate.strike
        state.opt_expiry = candidate.opt_expiry.isoformat()
        state.lot_size = lot_size
        state.lots = lots
        desk_state_saver()

        try:
            res = self.order_manager.buy(
                symbol=candidate.opt_tsym,
                quantity=qty,
                price=candidate.ask,
                reason=f"GAMMA_BLAST_{candidate.direction}",
                order_type="LIMIT",
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=0.03,
            )
            oid = str(res.get("order_id", ""))
            oids: List[str] = [str(x) for x in (res.get("order_ids") or []) if x] if isinstance(res, dict) else []
            state.entry_order_id = oid
            state.entry_order_ids = oids
            desk_state_saver()

            status_str, filled, fill_px = self._await_order_terminal(res, candidate.ask)
            if status_str not in _TERMINAL_STATUSES:
                state.unresolved_order_id = oid
                state.unresolved_order_side = "ENTRY"
                desk_state_saver()
                return GammaExecutionResult(False, 0.0, filled, oid, f"Entry order unresolved ({status_str})")

            if filled <= 0 and getattr(self.order_manager, "mode", "PAPER") == "LIVE":
                kite = getattr(self.order_manager, "kite", None)
                if isinstance(kite, PositionBook):
                    broker_qty, broker_px = get_broker_net_long(kite, candidate.opt_tsym)
                    if broker_qty > 0:
                        filled = broker_qty
                        if broker_px > 0:
                            fill_px = broker_px

            if filled <= 0:
                clear_order_slices(self.order_manager, oid)
                state.reset_active_leg()
                desk_state_saver()
                return GammaExecutionResult(False, 0.0, 0, oid, f"Entry order {status_str} with 0 filled")

            clear_order_slices(self.order_manager, oid)
            state.status = "OPEN"
            state.filled_qty = filled
            state.lots = max(1, filled // lot_size)
            state.entry_price = round(fill_px, 4)
            state.peak_price = max(state.entry_price, candidate.bid)
            state.last_spot = candidate.spot
            state.last_opt_bid = candidate.bid
            state.entry_order_id = ""
            state.entry_order_ids = []
            desk_state_saver()
            return GammaExecutionResult(True, state.entry_price, filled, oid, None)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[GAMMA-BUY-EXEC] Entry failed for %s: %s", candidate.opt_tsym, exc)
            placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or []) if x]
            if placed_ids:
                state.entry_order_ids = placed_ids
                state.unresolved_order_id = placed_ids[0]
                state.unresolved_order_side = "ENTRY"
                desk_state_saver()
                return GammaExecutionResult(False, 0.0, 0, placed_ids[0], str(exc))
            state.reset_active_leg()
            desk_state_saver()
            return GammaExecutionResult(False, 0.0, 0, state.entry_order_id, str(exc))

    def exit_long(
        self,
        state: GammaBuyerPositionState,
        bid_price: float,
        reason: str,
        desk_state_saver: Callable[[], Any],
        exit_qty: Optional[int] = None,
    ) -> GammaExecutionResult:
        """Sell-to-close open long index option (partial scale-out or full exit)."""
        resolved, err = self.reconcile_unresolved_order(state, desk_state_saver)
        if not resolved:
            return GammaExecutionResult(False, state.exit_price, 0, state.exit_order_id, err)

        lot_size = max(1, int(state.lot_size or self.spec.default_lot_size))
        set_order_lot_size(self.order_manager, lot_size)

        if state.filled_qty > 0 and getattr(self.order_manager, "mode", "PAPER") == "LIVE":
            kite = getattr(self.order_manager, "kite", None)
            if isinstance(kite, PositionBook):
                already_flat, remaining = reconcile_pre_exit_long(
                    kite, state.opt_tsym, state.filled_qty, label=self.spec.name
                )
                if already_flat:
                    remaining = 0
                if remaining != state.filled_qty:
                    state.filled_qty = remaining
                    state.lots = max(0, remaining // lot_size)
                    desk_state_saver()

        if state.filled_qty <= 0:
            final_px = state.exit_price or bid_price
            final_qty = state.exit_filled_qty
            clear_order_slices(self.order_manager, state.entry_order_id, state.exit_order_id, state.unresolved_order_id)
            state.reset_active_leg()
            desk_state_saver()
            return GammaExecutionResult(True, final_px, final_qty, state.exit_order_id, None)

        target_qty = state.filled_qty if exit_qty is None else min(state.filled_qty, max(1, int(exit_qty)))
        is_scale_out = target_qty < state.filled_qty

        if not is_scale_out:
            state.status = "EXITING"
            state.pending_exit_reason = reason
            desk_state_saver()

        try:
            res = self.order_manager.sell(
                symbol=state.opt_tsym,
                quantity=target_qty,
                price=max(self.spec.tick_size, bid_price),
                order_type="LIMIT",
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=0.03,
                rollback_on_slice_error=False,
            )
            oid = str(res.get("order_id", ""))
            oids: List[str] = [str(x) for x in (res.get("order_ids") or []) if x] if isinstance(res, dict) else []
            state.exit_order_id = oid
            state.exit_order_ids = oids
            desk_state_saver()

            status_str, filled, fill_px = self._await_order_terminal(res, bid_price)
            if status_str not in _TERMINAL_STATUSES:
                state.unresolved_order_id = oid
                state.unresolved_order_side = "EXIT"
                if is_scale_out:
                    state.pending_exit_reason = reason
                desk_state_saver()
                return GammaExecutionResult(False, state.exit_price, filled, oid, f"Exit order unresolved ({status_str})")

            clear_order_slices(self.order_manager, oid)
            state.filled_qty = max(0, state.filled_qty - filled)
            state.lots = max(0, state.filled_qty // lot_size)
            self._accumulate_exit_fill(state, filled, fill_px)
            state.exit_order_id = ""
            state.exit_order_ids = []

            if is_scale_out:
                if filled > 0:
                    state.scaled_out = True
                desk_state_saver()
                return GammaExecutionResult(filled > 0, fill_px, filled, oid, None if filled > 0 else f"Scale-out {status_str}")

            desk_state_saver()
            if state.filled_qty > 0 or status_str != "COMPLETE":
                return GammaExecutionResult(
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
            return GammaExecutionResult(True, final_px, final_qty, oid, None)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[GAMMA-BUY-EXEC] Exit failed for %s (%s): %s", state.opt_tsym, reason, exc)
            placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or []) if x]
            if placed_ids:
                state.exit_order_ids = placed_ids
                state.unresolved_order_id = placed_ids[0]
                state.unresolved_order_side = "EXIT"
            desk_state_saver()
            return GammaExecutionResult(False, state.exit_price, state.exit_filled_qty, state.exit_order_id, str(exc))


__all__ = ["GammaExecutionResult", "IndexGammaBuyerExecutor"]
