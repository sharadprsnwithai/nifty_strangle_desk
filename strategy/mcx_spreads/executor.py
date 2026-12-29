"""Margin-safe NRML spread execution (hedge-first entry, short-first exit)."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time as time_mod
from typing import Any, Callable, Dict, Optional, Tuple

from kite.client import is_token_error
from strategy.broker_utils import (
    TERMINAL_ORDER_STATUSES,
    cancel_unconfirmed_working_orders,
    compute_net_position_from_rows,
    fetch_unconfirmed_net_positions,
    reconcile_pre_exit_long,
    reconcile_pre_exit_short,
)
from strategy.mcx_spreads.models import SpreadPositionState
from strategy.mcx_spreads.signals import SpreadCandidate
from strategy.mcx_spreads.specs import McxSpreadInstrumentSpec
from strategy.protocols import OrderExecutionPort, PositionBook, clear_order_slices
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_spreads.executor")

_TERMINAL_STATUSES = TERMINAL_ORDER_STATUSES


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of a two-leg spread entry or exit attempt."""

    ok: bool
    short_fill: float
    long_fill: float
    long_order_id: str
    short_order_id: str
    error: Optional[str] = None


class McxSpreadExecutor:
    """Executes defined-risk MCX option spreads with strict leg-sequencing guarantees."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        spec: McxSpreadInstrumentSpec,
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
        self._unconfirmed_empty_polls: Dict[str, int] = {}

    def _await_order_terminal(self, order_res: Dict[str, Any], fallback_price: float) -> Tuple[str, int, float]:
        """Poll get_order_status until terminal; cancel & re-check cumulative fills on timeout."""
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
                    "[MCX-EXEC] Order %s timed out after %.2fs (last_status=%s); requesting cancel.",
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
            logger.warning("[MCX-EXEC] Cancel attempt failed for timed-out order %s: %s", oid, exc)

        final_st = self.order_manager.get_order_status(oid) or last_status
        status_str = str(final_st.get("status", "UNKNOWN")).upper()
        filled = int(final_st.get("filled_quantity") or 0)
        avg_px = float(final_st.get("average_price") or fallback_price)
        if status_str not in _TERMINAL_STATUSES:
            logger.warning(
                "[MCX-EXEC] Order %s remained non-terminal after cancel timeout (status=%s, filled=%d, avg=%.2f).",
                oid,
                status_str,
                filled,
                avg_px,
            )
        return status_str, filled, avg_px

    def _record_token_unresolved(self, state: SpreadPositionState, exc: Exception, side: str) -> None:
        """Persist an unresolved order ID or UNCONFIRMED_* sentinel when a TokenException interrupts submission."""
        if state.unresolved_order_id:
            return
        placed = getattr(exc, "placed_order_ids", None)
        if isinstance(placed, list) and placed:
            state.unresolved_order_id = str(placed[0])
            state.unresolved_order_side = side
            self.state_store.save(state.to_dict())
        elif isinstance(getattr(self.order_manager, "kite", None), PositionBook):
            state.unresolved_order_id = f"UNCONFIRMED_{side}"
            state.unresolved_order_side = side
            self.state_store.save(state.to_dict())

    def _promote_matched_short_entry(self, state: SpreadPositionState) -> None:
        """Promote ENTERING_SHORT once short and long quantities match with zero unresolved orders."""
        if (
            state.status == "ENTERING_SHORT"
            and state.short_filled_qty > 0
            and state.short_filled_qty == state.long_filled_qty
            and not state.unresolved_order_id
        ):
            state.lots = state.short_filled_qty
            state.long_exit_filled_qty = 0
            state.long_exit_price = 0.0
            state.short_exit_filled_qty = 0
            state.short_exit_price = 0.0
            state.entry_credit = round(state.short_entry_price - state.long_entry_price, 2)
            if state.entry_credit <= 0:
                state.status = "EXITING_SHORT"
                state.pending_exit_reason = "NON_POSITIVE_CREDIT"
            else:
                state.status = "OPEN"

    def _await_tracked_order(
        self,
        state: SpreadPositionState,
        order_res: Dict[str, Any],
        fallback_price: float,
        side: str,
        oid: str,
    ) -> Tuple[str, int, float]:
        """Await terminal order status, persisting `unresolved_order_id` if a TokenException interrupts."""
        try:
            return self._await_order_terminal(order_res, fallback_price)
        except Exception as exc:
            if is_token_error(exc) and oid:
                state.unresolved_order_id = oid
                state.unresolved_order_side = side
                self.state_store.save(state.to_dict())
            raise

    def _sell_long_wing(
        self,
        symbol: str,
        quantity: int,
        price: float,
        on_order_id: Optional[Callable[[str], None]] = None,
        state: Optional[SpreadPositionState] = None,
        tracked_side: str = "EXIT_LONG",
    ) -> Tuple[str, str, int, float]:
        res = self.order_manager.sell(
            symbol=symbol,
            quantity=quantity,
            price=price,
            order_type="LIMIT",
            product=self.product,
            tick_size=self.spec.tick_size,
            buffer_pct=0.02,
            rollback_on_slice_error=False,
        )
        oid = str(res.get("order_id", ""))
        if on_order_id is not None and oid:
            on_order_id(oid)
        if state is not None:
            status_str, filled, avg_px = self._await_tracked_order(state, res, price, tracked_side, oid)
        else:
            status_str, filled, avg_px = self._await_order_terminal(res, price)
        return oid, status_str, filled, avg_px

    def _persist_exit_long_oid(self, state: SpreadPositionState, oid: str) -> None:
        state.exit_long_order_id = oid
        self.state_store.save(state.to_dict())

    def _trim_excess_long_wing(
        self,
        state: SpreadPositionState,
        sell_price: float,
        *,
        is_rollback: bool = False,
    ) -> None:
        """Sell down unhedged long contracts while safely tracking unresolved/unconfirmed trims."""
        qty = state.long_filled_qty if is_rollback else max(0, state.long_filled_qty - state.short_filled_qty)
        if qty <= 0 or not state.long_tsym:
            return
        op_desc = "Rolling back long wing" if is_rollback else "Trimming excess long wing"
        logger.warning(
            "[MCX-EXEC] %s %s (qty=%d, bid=%.2f).",
            op_desc,
            state.long_tsym,
            qty,
            sell_price,
        )
        try:
            oid, status_s, filled_q, _ = self._sell_long_wing(
                state.long_tsym,
                qty,
                sell_price,
                on_order_id=lambda order_id: self._persist_exit_long_oid(state, order_id),
                state=state,
                tracked_side="TRIM_LONG",
            )
            if status_s not in _TERMINAL_STATUSES and oid:
                state.unresolved_order_id = oid
                state.unresolved_order_side = "TRIM_LONG"
                self.state_store.save(state.to_dict())
                logger.warning(
                    "[MCX-EXEC] %s unresolved (%s, oid=%s, status=%s, partial_filled=%d/%d).",
                    op_desc,
                    state.long_tsym,
                    oid,
                    status_s,
                    filled_q,
                    qty,
                )
                return
            state.long_filled_qty = max(0, state.long_filled_qty - filled_q)
            self.state_store.save(state.to_dict())
            logger.info(
                "[MCX-EXEC] %s %s: sold=%d, remaining_long=%d, short=%d.",
                op_desc,
                state.long_tsym,
                filled_q,
                state.long_filled_qty,
                state.short_filled_qty,
            )
        except Exception as exc:
            if is_token_error(exc):
                self._record_token_unresolved(state, exc, "TRIM_LONG")
                raise
            if getattr(exc, "unconfirmed_submit", False):
                state.unresolved_order_id = "UNCONFIRMED_TRIM_LONG"
                state.unresolved_order_side = "TRIM_LONG"
                self.state_store.save(state.to_dict())
                self._reconcile_unconfirmed(state, "TRIM_LONG", fallback_px=sell_price)
                return
            logger.error(
                "[MCX-EXEC] %s failed for %s (remaining=%d): %s",
                op_desc,
                state.long_tsym,
                state.long_filled_qty,
                exc,
            )

    def _rollback_long_wing(self, state: SpreadPositionState, sell_price: float) -> None:
        self._trim_excess_long_wing(state, sell_price, is_rollback=True)

    def enter_spread(
        self,
        state: SpreadPositionState,
        candidate: SpreadCandidate,
        lots: int,
    ) -> ExecutionResult:
        """Enter spread hedge-first (BUY long wing -> verify COMPLETE -> SELL short leg)."""
        resolved, err = self._reconcile_unresolved_order(state)
        if not resolved:
            logger.warning(
                "[MCX-EXEC] Entry blocked pending prior order %s (%s): %s",
                state.unresolved_order_id,
                state.unresolved_order_side,
                err,
            )
            return ExecutionResult(False, 0.0, 0.0, state.long_order_id, state.short_order_id, err)

        if state.status == "OPEN" and state.short_filled_qty > 0:
            return ExecutionResult(
                True,
                state.short_entry_price,
                state.long_entry_price,
                state.long_order_id,
                state.short_order_id,
                None,
            )
        if state.status in ("EXITING_SHORT", "EXITING_LONG"):
            abort_reason = state.pending_exit_reason or "NON_POSITIVE_CREDIT"
            s_px = state.short_entry_price or candidate.short_ask
            l_px = state.long_entry_price or candidate.long_bid
            self.exit_spread(state, s_px, l_px, abort_reason)
            return ExecutionResult(False, s_px, l_px, state.long_order_id, state.short_order_id, f"Entry aborted ({abort_reason})")
        if 0 < state.long_filled_qty < lots:
            prior_l_qty = state.long_filled_qty
            prior_l_px = state.long_entry_price
            prior_l_oid = state.long_order_id
            self._rollback_long_wing(state, candidate.long_bid)
            if state.long_filled_qty == 0 and state.short_filled_qty == 0 and not state.unresolved_order_id:
                state.reset_active_leg()
            self.state_store.save(state.to_dict())
            return ExecutionResult(False, 0.0, prior_l_px, prior_l_oid, "", f"Long leg incomplete (RECONCILED, {prior_l_qty}/{lots})")

        already_hedged = state.long_filled_qty >= lots
        if not already_hedged:
            state.status = "ENTERING_HEDGE"
        state.symbol = self.spec.name
        state.direction = candidate.direction
        state.opt_type = candidate.opt_type
        state.short_tsym = candidate.short_tsym
        state.long_tsym = candidate.long_tsym
        state.short_strike = candidate.short_strike
        state.long_strike = candidate.long_strike
        state.lots = lots
        state.contract_multiplier = self.spec.contract_multiplier
        state.extra["pending_short_bid"] = candidate.short_bid
        state.extra["pending_long_bid"] = candidate.long_bid
        state.extra["pending_dte_cal"] = candidate.dte_cal
        state.extra["pending_ema20"] = candidate.ema20
        state.extra["entry_alert_sent"] = False
        self.state_store.save(state.to_dict())

        long_oid = state.long_order_id if already_hedged else ""
        short_oid = ""
        long_fill = (state.long_entry_price or candidate.long_ask) if already_hedged else 0.0
        filled_l = state.long_filled_qty if already_hedged else 0
        short_fill = 0.0

        if not already_hedged:
            logger.info(
                "[MCX-EXEC] Starting %s %s entry (%d lots, %d DTE): BUY %s @ <=%.2f -> SELL %s @ >=%.2f (exp_credit=%.2f).",
                candidate.direction,
                self.spec.name,
                lots,
                candidate.dte_cal,
                candidate.long_tsym,
                candidate.long_ask,
                candidate.short_tsym,
                candidate.short_bid,
                candidate.expected_credit,
            )
            try:
                long_res = self.order_manager.buy(
                    symbol=candidate.long_tsym,
                    quantity=lots,
                    price=candidate.long_ask,
                    reason="HEDGE_ENTRY",
                    order_type="LIMIT",
                    product=self.product,
                    tick_size=self.spec.tick_size,
                    buffer_pct=0.015,
                )
                long_oid = str(long_res.get("order_id", ""))
                state.long_order_id = long_oid
                self.state_store.save(state.to_dict())
                status_l, filled_l, long_fill = self._await_tracked_order(state, long_res, candidate.long_ask, "ENTRY_LONG", long_oid)
                if status_l not in _TERMINAL_STATUSES:
                    state.unresolved_order_id = long_oid
                    state.unresolved_order_side = "ENTRY_LONG"
                    self.state_store.save(state.to_dict())
                    logger.warning(
                        "[MCX-EXEC] Long wing entry unresolved (oid=%s, symbol=%s, status=%s, filled=%d/%d).",
                        long_oid,
                        candidate.long_tsym,
                        status_l,
                        filled_l,
                        lots,
                    )
                    return ExecutionResult(False, 0.0, long_fill, long_oid, "", f"Long leg unresolved ({status_l})")

                state.long_filled_qty = filled_l
                state.long_entry_price = long_fill
                self.state_store.save(state.to_dict())

                if status_l != "COMPLETE" or filled_l < lots:
                    logger.warning(
                        "[MCX-EXEC] Long wing entry incomplete (oid=%s, symbol=%s, status=%s, filled=%d/%d); aborting entry.",
                        long_oid,
                        candidate.long_tsym,
                        status_l,
                        filled_l,
                        lots,
                    )
                    self._rollback_long_wing(state, candidate.long_bid)
                    if state.long_filled_qty == 0 and state.short_filled_qty == 0 and not state.unresolved_order_id:
                        state.reset_active_leg()
                    self.state_store.save(state.to_dict())
                    return ExecutionResult(False, 0.0, long_fill, long_oid, "", f"Long leg incomplete ({status_l}, {filled_l}/{lots})")
            except Exception as exc:
                if is_token_error(exc):
                    self._record_token_unresolved(state, exc, "ENTRY_LONG")
                    raise
                if getattr(exc, "unconfirmed_submit", False):
                    state.unresolved_order_id = "UNCONFIRMED_ENTRY_LONG"
                    state.unresolved_order_side = "ENTRY_LONG"
                    self.state_store.save(state.to_dict())
                    ok_unconf, unconf_msg = self._reconcile_unconfirmed(state, "ENTRY_LONG", fallback_px=candidate.long_ask)
                    if not ok_unconf:
                        return ExecutionResult(False, 0.0, long_fill, long_oid, "", unconf_msg)
                logger.warning("[MCX-EXEC] Long wing entry failed for %s: %s", candidate.long_tsym, exc)
                self._rollback_long_wing(state, candidate.long_bid)
                if state.long_filled_qty == 0 and state.short_filled_qty == 0 and not state.unresolved_order_id:
                    state.reset_active_leg()
                self.state_store.save(state.to_dict())
                return ExecutionResult(False, 0.0, long_fill, long_oid, "", str(exc))

        state.status = "ENTERING_SHORT"
        self.state_store.save(state.to_dict())
        logger.info(
            "[MCX-EXEC] Long wing COMPLETE (%s, oid=%s, qty=%d @ %.2f); submitting short sell %s @ >=%.2f.",
            candidate.long_tsym,
            long_oid,
            filled_l,
            long_fill,
            candidate.short_tsym,
            candidate.short_bid,
        )

        try:
            short_res = self.order_manager.sell(
                symbol=candidate.short_tsym,
                quantity=lots,
                price=candidate.short_bid,
                order_type="LIMIT",
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=0.015,
            )
            short_oid = str(short_res.get("order_id", ""))
            state.short_order_id = short_oid
            self.state_store.save(state.to_dict())
            status_s, filled_s, short_fill = self._await_tracked_order(state, short_res, candidate.short_bid, "ENTRY_SHORT", short_oid)
            if status_s not in _TERMINAL_STATUSES:
                state.unresolved_order_id = short_oid
                state.unresolved_order_side = "ENTRY_SHORT"
                self.state_store.save(state.to_dict())
                logger.warning(
                    "[MCX-EXEC] Short entry unresolved (oid=%s, symbol=%s, status=%s, filled=%d/%d, hedged_long=%d).",
                    short_oid,
                    candidate.short_tsym,
                    status_s,
                    filled_s,
                    lots,
                    state.long_filled_qty,
                )
                return ExecutionResult(False, short_fill, long_fill, long_oid, short_oid, f"Short leg unresolved ({status_s})")

            state.short_filled_qty = filled_s
            state.short_entry_price = short_fill

            if status_s != "COMPLETE" or filled_s < lots:
                # Keep matched hedge for any filled short lots; trim excess unhedged long lots.
                excess_long = max(0, state.long_filled_qty - state.short_filled_qty)
                logger.warning(
                    "[MCX-EXEC] Short entry incomplete (oid=%s, symbol=%s, status=%s, filled=%d/%d, excess_long=%d).",
                    short_oid,
                    candidate.short_tsym,
                    status_s,
                    filled_s,
                    lots,
                    excess_long,
                )
                if excess_long > 0:
                    self._trim_excess_long_wing(state, candidate.long_bid, is_rollback=False)
                if (
                    state.short_filled_qty > 0
                    and state.long_filled_qty == state.short_filled_qty
                    and not state.unresolved_order_id
                ):
                    entry_credit = round(short_fill - long_fill, 2)
                    if entry_credit > 0:
                        state.status = "OPEN"
                        state.lots = state.short_filled_qty
                        state.long_exit_filled_qty = 0
                        state.long_exit_price = 0.0
                        state.entry_credit = entry_credit
                        self.state_store.save(state.to_dict())
                        logger.info(
                            "[MCX-EXEC] Spread OPEN after partial short match (%s): lots=%d, credit=%.2f.",
                            self.spec.name,
                            state.lots,
                            state.entry_credit,
                        )
                        return ExecutionResult(True, short_fill, long_fill, long_oid, short_oid, None)
                if state.long_filled_qty == 0 and state.short_filled_qty == 0 and not state.unresolved_order_id:
                    state.reset_active_leg()
                self.state_store.save(state.to_dict())
                return ExecutionResult(False, short_fill, long_fill, long_oid, short_oid, f"Short leg incomplete ({status_s}, {filled_s}/{lots})")

            entry_credit = round(short_fill - long_fill, 2)
            if entry_credit <= 0:
                logger.warning(
                    "[MCX-EXEC] Non-positive net credit (%.2f = %.2f - %.2f) on filled spread; exiting immediately.",
                    entry_credit,
                    short_fill,
                    long_fill,
                )
                state.status = "OPEN"
                state.entry_credit = entry_credit
                self.state_store.save(state.to_dict())
                self.exit_spread(state, short_fill, long_fill, "NON_POSITIVE_CREDIT")
                return ExecutionResult(
                    False, short_fill, long_fill, long_oid, short_oid, f"Non-positive net credit ({entry_credit:.2f})"
                )

            state.status = "OPEN"
            state.long_exit_filled_qty = 0
            state.long_exit_price = 0.0
            state.entry_credit = entry_credit
            self.state_store.save(state.to_dict())
            logger.info(
                "[MCX-EXEC] Spread OPEN (%s): short=%s qty=%d @ %.2f (oid=%s) | long=%s qty=%d @ %.2f (oid=%s) | credit=%.2f.",
                self.spec.name,
                candidate.short_tsym,
                filled_s,
                short_fill,
                short_oid,
                candidate.long_tsym,
                state.long_filled_qty,
                long_fill,
                long_oid,
                state.entry_credit,
            )
            return ExecutionResult(True, short_fill, long_fill, long_oid, short_oid, None)
        except Exception as exc:
            if is_token_error(exc):
                self._record_token_unresolved(state, exc, "ENTRY_SHORT")
                raise
            if getattr(exc, "unconfirmed_submit", False):
                state.unresolved_order_id = "UNCONFIRMED_ENTRY_SHORT"
                state.unresolved_order_side = "ENTRY_SHORT"
                self.state_store.save(state.to_dict())
                ok_unconf, unconf_msg = self._reconcile_unconfirmed(state, "ENTRY_SHORT", fallback_px=candidate.short_bid)
                if not ok_unconf:
                    return ExecutionResult(False, short_fill, long_fill, long_oid, short_oid, unconf_msg)
                if state.status in ("OPEN", "EXITING_SHORT") and state.short_filled_qty > 0:
                    if state.entry_credit <= 0:
                        logger.warning(
                            "[MCX-EXEC] Non-positive net credit (%.2f) on adopted unconfirmed spread; exiting immediately.",
                            state.entry_credit,
                        )
                        self.exit_spread(state, state.short_entry_price, long_fill, "NON_POSITIVE_CREDIT")
                        return ExecutionResult(
                            False,
                            state.short_entry_price,
                            long_fill,
                            long_oid,
                            short_oid,
                            f"Non-positive net credit ({state.entry_credit:.2f})",
                        )
                    logger.warning(
                        "[MCX-EXEC] Adopted unconfirmed short fill for %s (matched=%d @ %.2f); keeping hedge.",
                        candidate.short_tsym,
                        state.short_filled_qty,
                        state.short_entry_price,
                    )
                    return ExecutionResult(True, state.short_entry_price, long_fill, long_oid, short_oid, None)
            logger.warning(
                "[MCX-EXEC] Short sell failed for %s (%s); rolling back long wing.",
                candidate.short_tsym,
                exc,
            )
            self._rollback_long_wing(state, candidate.long_bid)
            if state.long_filled_qty == 0 and state.short_filled_qty == 0 and not state.unresolved_order_id:
                state.reset_active_leg()
            self.state_store.save(state.to_dict())
            return ExecutionResult(False, short_fill, long_fill, long_oid, short_oid, str(exc))

    @staticmethod
    def _accumulate_exit_fill(state: SpreadPositionState, is_short: bool, filled: int, fill_px: float) -> None:
        if filled <= 0 or fill_px <= 0:
            return
        if is_short:
            prev_q = state.short_exit_filled_qty
            prev_p = state.short_exit_price
            new_q = prev_q + filled
            state.short_exit_price = round(((prev_p * prev_q) + (fill_px * filled)) / new_q, 4)
            state.short_exit_filled_qty = new_q
        else:
            prev_q = state.long_exit_filled_qty
            prev_p = state.long_exit_price
            new_q = prev_q + filled
            state.long_exit_price = round(((prev_p * prev_q) + (fill_px * filled)) / new_q, 4)
            state.long_exit_filled_qty = new_q

    def _resolve_unconfirmed_exit_px(self, state: SpreadPositionState, *, is_short: bool, fallback_px: float) -> float:
        """Resolve exact order average_price (if known) or saved ask/bid fallback for unconfirmed closes."""
        oid = state.exit_short_order_id if is_short else state.exit_long_order_id
        if oid and not oid.startswith("UNCONFIRMED_"):
            try:
                st = self.order_manager.get_order_status(oid) or {}
            except Exception as exc:
                if is_token_error(exc):
                    raise
                st = {}
            avg_px = float(st.get("average_price") or 0.0)
            if avg_px > 0.0:
                return avg_px
        if fallback_px > 0.0:
            return fallback_px
        ref_key = "last_exit_short_ref" if is_short else "last_exit_long_ref"
        return float(state.extra.get(ref_key) or 0.0)

    def _reconcile_unconfirmed(
        self,
        state: SpreadPositionState,
        side: str,
        fallback_px: float = 0.0,
    ) -> Tuple[bool, str]:
        """Cancel resting orders and verify broker positions for an UNCONFIRMED_* submit."""
        kite = getattr(self.order_manager, "kite", None)
        if not isinstance(kite, PositionBook):
            return False, f"cannot reconcile {state.unresolved_order_id} without broker PositionBook"

        is_long_sym = side in ("ENTRY_LONG", "EXIT_LONG", "TRIM_LONG")
        symbol = state.long_tsym if is_long_sym else state.short_tsym
        expected_tx = "BUY" if side in ("ENTRY_LONG", "EXIT_SHORT") else "SELL"
        pos_side = "LONG" if is_long_sym else "SHORT"
        label = f"MCX:{symbol}:{side}"

        ok_orders, order_msg = cancel_unconfirmed_working_orders(
            self.order_manager,
            symbol,
            expected_tx,
            self.product,
            kite,
            label,
            log_prefix="[MCX-EXEC]",
        )
        if not ok_orders:
            return False, order_msg

        ok_pos, pos_msg, net_rows = fetch_unconfirmed_net_positions(
            kite,
            self._unconfirmed_empty_polls,
            label,
            label,
            log_prefix="[MCX-EXEC]",
        )
        if not ok_pos or net_rows is None:
            return False, pos_msg

        net_qty, avg_px = compute_net_position_from_rows(net_rows, symbol, side=pos_side, product=self.product)
        state.unresolved_order_id = ""
        state.unresolved_order_side = ""

        if side == "ENTRY_LONG":
            cap = state.lots if state.lots > 0 else net_qty
            state.long_filled_qty = min(net_qty, cap) if net_qty > 0 else 0
            if net_qty > 0 and avg_px > 0:
                state.long_entry_price = round(avg_px, 4)
        elif side == "ENTRY_SHORT":
            matched = min(net_qty, state.long_filled_qty) if net_qty > 0 else 0
            if matched > 0:
                short_ref = fallback_px or float(state.extra.get("pending_short_bid") or 0.0)
                short_px = round(avg_px, 4) if avg_px > 0 else short_ref
                state.short_filled_qty = matched
                state.lots = matched
                if short_px > 0:
                    state.short_entry_price = short_px
                state.entry_credit = round(state.short_entry_price - state.long_entry_price, 2)
                if state.long_filled_qty > matched:
                    trim_bid = float(state.extra.get("pending_long_bid") or 0.0)
                    if trim_bid > 0:
                        self._trim_excess_long_wing(state, trim_bid, is_rollback=False)
                self._promote_matched_short_entry(state)
            else:
                state.short_filled_qty = 0
        elif side == "TRIM_LONG":
            state.long_filled_qty = min(state.long_filled_qty, max(0, net_qty))
            self._promote_matched_short_entry(state)
        elif side == "EXIT_SHORT":
            prev_q = state.short_filled_qty
            new_q = min(prev_q, max(0, net_qty))
            delta_closed = max(0, prev_q - new_q)
            if delta_closed > 0:
                est_px = self._resolve_unconfirmed_exit_px(state, is_short=True, fallback_px=fallback_px)
                self._accumulate_exit_fill(state, True, delta_closed, est_px)
            state.short_filled_qty = new_q
        elif side == "EXIT_LONG":
            prev_q = state.long_filled_qty
            new_q = min(prev_q, max(0, net_qty))
            delta_closed = max(0, prev_q - new_q)
            if delta_closed > 0:
                est_px = self._resolve_unconfirmed_exit_px(state, is_short=False, fallback_px=fallback_px)
                self._accumulate_exit_fill(state, False, delta_closed, est_px)
            state.long_filled_qty = new_q

        self.state_store.save(state.to_dict())
        logger.info(
            "[MCX-EXEC] Reconciled unconfirmed %s (%s): broker_net=%d, avg=%.2f -> status=%s (short=%d, long=%d).",
            side,
            symbol,
            net_qty,
            avg_px,
            state.status,
            state.short_filled_qty,
            state.long_filled_qty,
        )
        return True, ""

    def _reconcile_unresolved_order(self, state: SpreadPositionState) -> Tuple[bool, str]:
        """Confirm any prior timed-out order is terminal before issuing a retry order."""
        oid = state.unresolved_order_id
        if not oid:
            return True, ""
        if oid.startswith("UNCONFIRMED_"):
            return self._reconcile_unconfirmed(state, state.unresolved_order_side)

        st = self.order_manager.get_order_status(oid) or {}
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str not in _TERMINAL_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[MCX-EXEC] Cancel retry failed for unresolved order %s: %s", oid, exc)
            st = self.order_manager.get_order_status(oid) or st
            status_str = str(st.get("status", "UNKNOWN")).upper()

        if status_str not in _TERMINAL_STATUSES:
            logger.warning(
                "[MCX-EXEC] Prior order %s (%s) still non-terminal (status=%s); deferring retry.",
                oid,
                state.unresolved_order_side,
                status_str,
            )
            return False, f"Prior order {oid} still non-terminal ({status_str}); deferring retry"

        filled = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)
        side = state.unresolved_order_side
        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        if side == "EXIT_SHORT":
            state.short_filled_qty = max(0, state.short_filled_qty - filled)
            self._accumulate_exit_fill(state, True, filled, avg_px)
        elif side == "EXIT_LONG":
            state.long_filled_qty = max(0, state.long_filled_qty - filled)
            self._accumulate_exit_fill(state, False, filled, avg_px)
        elif side == "TRIM_LONG":
            state.long_filled_qty = max(0, state.long_filled_qty - filled)
            self._promote_matched_short_entry(state)
        elif side == "ENTRY_LONG":
            state.long_filled_qty = filled
            if avg_px > 0:
                state.long_entry_price = avg_px
        elif side == "ENTRY_SHORT":
            state.short_filled_qty = filled
            if avg_px > 0:
                state.short_entry_price = avg_px
            if state.short_filled_qty > 0 and state.short_filled_qty < state.long_filled_qty:
                trim_bid = float(state.extra.get("pending_long_bid") or 0.0)
                if trim_bid > 0:
                    self._trim_excess_long_wing(state, trim_bid, is_rollback=False)
            self._promote_matched_short_entry(state)

        self.state_store.save(state.to_dict())
        logger.info(
            "[MCX-EXEC] Reconciled prior order %s (%s): status=%s, filled=%d, avg=%.2f -> state=%s (short=%d, long=%d).",
            oid,
            side,
            status_str,
            filled,
            avg_px,
            state.status,
            state.short_filled_qty,
            state.long_filled_qty,
        )
        return True, ""

    def _sync_live_pre_exit_qty(self, state: SpreadPositionState, *, is_short: bool) -> None:
        """Reconcile expected open leg quantity against live broker positions before exit submission."""
        expected = state.short_filled_qty if is_short else state.long_filled_qty
        if expected <= 0 or getattr(self.order_manager, "mode", "PAPER") != "LIVE":
            return
        kite = getattr(self.order_manager, "kite", None)
        if not isinstance(kite, PositionBook):
            return
        symbol = state.short_tsym if is_short else state.long_tsym
        reconcile_fn = reconcile_pre_exit_short if is_short else reconcile_pre_exit_long
        already_flat, remaining = reconcile_fn(
            kite,
            symbol,
            expected,
            label=f"MCX-{self.spec.name}",
            product=self.product,
        )
        effective = 0 if already_flat else max(0, min(expected, remaining))
        if effective != expected:
            if is_short:
                state.short_filled_qty = effective
            else:
                state.long_filled_qty = effective
            self.state_store.save(state.to_dict())

    def exit_spread(
        self,
        state: SpreadPositionState,
        short_ask: float,
        long_bid: float,
        reason: str,
    ) -> ExecutionResult:
        """Exit spread short-first (BUY TO COVER short leg -> verify zero short -> SELL long wing)."""
        short_oid = state.exit_short_order_id
        long_oid = state.exit_long_order_id
        if short_ask > 0:
            state.extra["last_exit_short_ref"] = short_ask
        if long_bid > 0:
            state.extra["last_exit_long_ref"] = long_bid

        resolved, err = self._reconcile_unresolved_order(state)
        if not resolved:
            logger.warning(
                "[MCX-EXEC] Exit (%s) deferred pending prior order %s (%s): %s",
                reason,
                state.unresolved_order_id,
                state.unresolved_order_side,
                err,
            )
            return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, err)

        if state.short_filled_qty > 0 or state.long_filled_qty > 0:
            logger.info(
                "[MCX-EXEC] Starting spread exit (%s): short=%s (qty=%d @ <=%.2f), long=%s (qty=%d @ >=%.2f).",
                reason,
                state.short_tsym,
                state.short_filled_qty,
                short_ask,
                state.long_tsym,
                state.long_filled_qty,
                long_bid,
            )

        self._sync_live_pre_exit_qty(state, is_short=True)

        if state.short_filled_qty > 0:
            state.status = "EXITING_SHORT"
            self.state_store.save(state.to_dict())
            try:
                qty_s = state.short_filled_qty
                s_res = self.order_manager.buy_to_cover(
                    symbol=state.short_tsym,
                    quantity=qty_s,
                    price=short_ask,
                    reason=reason,
                    order_type="LIMIT",
                    product=self.product,
                    tick_size=self.spec.tick_size,
                    buffer_pct=0.02,
                )
                short_oid = str(s_res.get("order_id", ""))
                state.exit_short_order_id = short_oid
                self.state_store.save(state.to_dict())
                status_s, filled_s, short_fill = self._await_tracked_order(state, s_res, short_ask, "EXIT_SHORT", short_oid)
                if status_s not in _TERMINAL_STATUSES:
                    state.unresolved_order_id = short_oid
                    state.unresolved_order_side = "EXIT_SHORT"
                    self.state_store.save(state.to_dict())
                    logger.warning(
                        "[MCX-EXEC] Short exit unresolved (oid=%s, symbol=%s, status=%s, filled=%d/%d, surviving_long=%d).",
                        short_oid,
                        state.short_tsym,
                        status_s,
                        filled_s,
                        qty_s,
                        state.long_filled_qty,
                    )
                    return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, f"Short buyback unresolved ({status_s})")

                state.short_filled_qty = max(0, qty_s - filled_s)
                self._accumulate_exit_fill(state, True, filled_s, short_fill)
                self.state_store.save(state.to_dict())
                if state.short_filled_qty > 0 or status_s != "COMPLETE":
                    logger.warning(
                        "[MCX-EXEC] Short exit incomplete (%s, oid=%s, status=%s, remaining_short=%d, surviving_long=%d).",
                        state.short_tsym,
                        short_oid,
                        status_s,
                        state.short_filled_qty,
                        state.long_filled_qty,
                    )
                    return ExecutionResult(
                        False,
                        state.short_exit_price,
                        state.long_exit_price,
                        long_oid,
                        short_oid,
                        f"Short buyback incomplete ({status_s}, remaining={state.short_filled_qty})",
                    )
            except Exception as exc:
                if is_token_error(exc):
                    self._record_token_unresolved(state, exc, "EXIT_SHORT")
                    raise
                if getattr(exc, "unconfirmed_submit", False):
                    state.unresolved_order_id = "UNCONFIRMED_EXIT_SHORT"
                    state.unresolved_order_side = "EXIT_SHORT"
                    self.state_store.save(state.to_dict())
                    ok_unconf, unconf_msg = self._reconcile_unconfirmed(state, "EXIT_SHORT", fallback_px=short_ask)
                    if not ok_unconf:
                        return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, unconf_msg)
                    if state.short_filled_qty > 0:
                        return ExecutionResult(
                            False,
                            state.short_exit_price,
                            state.long_exit_price,
                            long_oid,
                            short_oid,
                            f"Short buyback unconfirmed; remaining={state.short_filled_qty} reconciled for retry",
                        )
                else:
                    logger.warning("[MCX-EXEC] Short buyback failed for %s (%s): %s", state.short_tsym, reason, exc)
                    self.state_store.save(state.to_dict())
                    return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, str(exc))

        self._sync_live_pre_exit_qty(state, is_short=False)

        if state.long_filled_qty > 0:
            if short_oid:
                logger.info(
                    "[MCX-EXEC] Short leg covered (%s, oid=%s, avg=%.2f); selling long wing %s qty=%d @ >=%.2f.",
                    state.short_tsym,
                    short_oid,
                    state.short_exit_price,
                    state.long_tsym,
                    state.long_filled_qty,
                    long_bid,
                )
            state.status = "EXITING_LONG"
            self.state_store.save(state.to_dict())
            try:
                qty_l = state.long_filled_qty
                long_oid, status_l, filled_l, long_fill = self._sell_long_wing(
                    state.long_tsym,
                    qty_l,
                    long_bid,
                    on_order_id=lambda oid: self._persist_exit_long_oid(state, oid),
                    state=state,
                )
                state.exit_long_order_id = long_oid
                if status_l not in _TERMINAL_STATUSES:
                    state.unresolved_order_id = long_oid
                    state.unresolved_order_side = "EXIT_LONG"
                    self.state_store.save(state.to_dict())
                    logger.warning(
                        "[MCX-EXEC] Long exit unresolved (oid=%s, symbol=%s, status=%s, filled=%d/%d).",
                        long_oid,
                        state.long_tsym,
                        status_l,
                        filled_l,
                        qty_l,
                    )
                    return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, f"Long exit unresolved ({status_l})")

                state.long_filled_qty = max(0, qty_l - filled_l)
                self._accumulate_exit_fill(state, False, filled_l, long_fill)
                self.state_store.save(state.to_dict())
                if state.long_filled_qty > 0 or status_l != "COMPLETE":
                    logger.warning(
                        "[MCX-EXEC] Long exit incomplete (%s, oid=%s, status=%s, remaining_long=%d).",
                        state.long_tsym,
                        long_oid,
                        status_l,
                        state.long_filled_qty,
                    )
                    return ExecutionResult(
                        False,
                        state.short_exit_price,
                        state.long_exit_price,
                        long_oid,
                        short_oid,
                        f"Long exit incomplete ({status_l}, remaining={state.long_filled_qty})",
                    )
            except Exception as exc:
                if is_token_error(exc):
                    self._record_token_unresolved(state, exc, "EXIT_LONG")
                    raise
                if getattr(exc, "unconfirmed_submit", False):
                    state.unresolved_order_id = "UNCONFIRMED_EXIT_LONG"
                    state.unresolved_order_side = "EXIT_LONG"
                    self.state_store.save(state.to_dict())
                    ok_unconf, unconf_msg = self._reconcile_unconfirmed(state, "EXIT_LONG", fallback_px=long_bid)
                    if not ok_unconf:
                        return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, unconf_msg)
                    if state.long_filled_qty > 0:
                        return ExecutionResult(
                            False,
                            state.short_exit_price,
                            state.long_exit_price,
                            long_oid,
                            short_oid,
                            f"Long exit unconfirmed; remaining={state.long_filled_qty} reconciled for retry",
                        )
                else:
                    logger.warning("[MCX-EXEC] Long wing exit failed for %s (%s): %s", state.long_tsym, reason, exc)
                    self.state_store.save(state.to_dict())
                    return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, str(exc))

        final_short_fill = state.short_exit_price
        final_long_fill = state.long_exit_price
        clear_order_slices(self.order_manager, state.long_order_id, state.short_order_id, state.unresolved_order_id, short_oid, long_oid)
        state.reset_active_leg()
        for temp_key in (
            "pending_short_bid",
            "pending_long_bid",
            "pending_dte_cal",
            "pending_ema20",
            "entry_alert_sent",
            "last_exit_short_ref",
            "last_exit_long_ref",
        ):
            state.extra.pop(temp_key, None)
        self.state_store.save(state.to_dict())
        logger.info(
            "[MCX-EXEC] Spread EXITED (%s): short_avg=%.2f (oid=%s) | long_avg=%.2f (oid=%s) -> state=IDLE.",
            reason,
            final_short_fill,
            short_oid,
            final_long_fill,
            long_oid,
        )
        return ExecutionResult(True, final_short_fill, final_long_fill, long_oid, short_oid, None)
