"""Margin-safe NRML spread execution (hedge-first entry, short-first exit)."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time as time_mod
from typing import Any, Dict, Optional, Tuple

from kite.client import is_token_error
from strategy.broker_utils import (
    get_broker_net_short,
    reconcile_pre_exit_long,
    reconcile_pre_exit_short,
)
from strategy.mcx_spreads.models import SpreadPositionState
from strategy.mcx_spreads.signals import SpreadCandidate
from strategy.mcx_spreads.specs import McxSpreadInstrumentSpec
from strategy.protocols import OrderExecutionPort, PositionBook, clear_order_slices
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_spreads.executor")

_TERMINAL_STATUSES = {"COMPLETE", "CANCELLED", "REJECTED"}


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

    def _sell_long_wing(self, symbol: str, quantity: int, price: float) -> Tuple[str, str, int, float]:
        res = self.order_manager.sell(
            symbol=symbol,
            quantity=quantity,
            price=price,
            order_type="LIMIT",
            product=self.product,
            tick_size=self.spec.tick_size,
            buffer_pct=0.02,
        )
        oid = str(res.get("order_id", ""))
        status_str, filled, avg_px = self._await_order_terminal(res, price)
        return oid, status_str, filled, avg_px

    def _rollback_long_wing(self, state: SpreadPositionState, sell_price: float) -> None:
        if state.long_filled_qty <= 0 or not state.long_tsym:
            return
        logger.warning(
            "[MCX-EXEC] Rolling back long wing %s (qty=%d, bid=%.2f).",
            state.long_tsym,
            state.long_filled_qty,
            sell_price,
        )
        try:
            rb_oid, rb_status, rb_filled, _ = self._sell_long_wing(state.long_tsym, state.long_filled_qty, sell_price)
            if rb_status not in _TERMINAL_STATUSES and rb_oid:
                state.unresolved_order_id = rb_oid
                state.unresolved_order_side = "EXIT_LONG"
            state.long_filled_qty = max(0, state.long_filled_qty - rb_filled)
            if state.long_filled_qty > 0:
                logger.warning(
                    "[MCX-EXEC] Partial long wing rollback for %s: sold=%d, remaining=%d.",
                    state.long_tsym,
                    rb_filled,
                    state.long_filled_qty,
                )
            else:
                logger.info(
                    "[MCX-EXEC] Long wing rollback completed for %s (sold=%d).",
                    state.long_tsym,
                    rb_filled,
                )
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.error("[MCX-EXEC] Long wing rollback failed for %s (remaining=%d): %s", state.long_tsym, state.long_filled_qty, exc)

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
        self.state_store.save(state.to_dict())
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

        long_oid = ""
        short_oid = ""
        long_fill = 0.0
        short_fill = 0.0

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
            status_l, filled_l, long_fill = self._await_order_terminal(long_res, candidate.long_ask)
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
                if state.long_filled_qty == 0 and state.short_filled_qty == 0:
                    state.reset_active_leg()
                self.state_store.save(state.to_dict())
                return ExecutionResult(False, 0.0, long_fill, long_oid, "", f"Long leg incomplete ({status_l}, {filled_l}/{lots})")
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[MCX-EXEC] Long wing entry failed for %s: %s", candidate.long_tsym, exc)
            self._rollback_long_wing(state, candidate.long_bid)
            if state.long_filled_qty == 0 and state.short_filled_qty == 0:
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
            status_s, filled_s, short_fill = self._await_order_terminal(short_res, candidate.short_bid)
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
                    try:
                        trim_oid, trim_status, trim_filled, _ = self._sell_long_wing(
                            candidate.long_tsym, excess_long, candidate.long_bid
                        )
                        if trim_status not in _TERMINAL_STATUSES and trim_oid:
                            state.unresolved_order_id = trim_oid
                            state.unresolved_order_side = "EXIT_LONG"
                        state.long_filled_qty = max(0, state.long_filled_qty - trim_filled)
                        logger.info(
                            "[MCX-EXEC] Trimmed excess long wing %s: sold=%d, remaining_long=%d, short=%d.",
                            candidate.long_tsym,
                            trim_filled,
                            state.long_filled_qty,
                            state.short_filled_qty,
                        )
                    except Exception as rb_exc:
                        if is_token_error(rb_exc):
                            raise
                        logger.error("[MCX-EXEC] Failed trimming excess long hedge: %s", rb_exc)
                if (
                    state.short_filled_qty > 0
                    and state.long_filled_qty == state.short_filled_qty
                    and not state.unresolved_order_id
                ):
                    entry_credit = round(short_fill - long_fill, 2)
                    if entry_credit > 0:
                        state.status = "OPEN"
                        state.lots = state.short_filled_qty
                        state.entry_credit = entry_credit
                        self.state_store.save(state.to_dict())
                        logger.info(
                            "[MCX-EXEC] Spread OPEN after partial short match (%s): lots=%d, credit=%.2f.",
                            self.spec.name,
                            state.lots,
                            state.entry_credit,
                        )
                        return ExecutionResult(True, short_fill, long_fill, long_oid, short_oid, None)
                if state.long_filled_qty == 0 and state.short_filled_qty == 0:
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
                raise
            if getattr(exc, "unconfirmed_submit", False):
                kite = getattr(self.order_manager, "kite", None)
                if isinstance(kite, PositionBook):
                    try:
                        live_short, broker_short_px = get_broker_net_short(kite, candidate.short_tsym)
                    except Exception:
                        live_short, broker_short_px = 0, 0.0
                    if live_short > 0:
                        matched = min(live_short, state.long_filled_qty)
                        short_px = broker_short_px if broker_short_px > 0 else candidate.short_bid
                        state.short_filled_qty = matched
                        state.lots = matched
                        state.short_entry_price = short_px
                        state.entry_credit = round(short_px - long_fill, 2)
                        state.status = "OPEN"
                        self.state_store.save(state.to_dict())
                        logger.warning(
                            "[MCX-EXEC] Adopted unconfirmed short fill for %s (broker_short=%d, matched=%d); keeping hedge.",
                            candidate.short_tsym,
                            live_short,
                            matched,
                        )
                        return ExecutionResult(True, short_px, long_fill, long_oid, short_oid, None)
            logger.warning(
                "[MCX-EXEC] Short sell failed for %s (%s); rolling back long wing.",
                candidate.short_tsym,
                exc,
            )
            self._rollback_long_wing(state, candidate.long_bid)
            if state.long_filled_qty == 0 and state.short_filled_qty == 0:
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

    def _reconcile_unresolved_order(self, state: SpreadPositionState) -> Tuple[bool, str]:
        """Confirm any prior timed-out order is terminal before issuing a retry order."""
        oid = state.unresolved_order_id
        if not oid:
            return True, ""

        st = self.order_manager.get_order_status(oid) or {}
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str not in _TERMINAL_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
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
        if side == "EXIT_SHORT":
            state.short_filled_qty = max(0, state.short_filled_qty - filled)
            self._accumulate_exit_fill(state, True, filled, avg_px)
        elif side == "EXIT_LONG":
            state.long_filled_qty = max(0, state.long_filled_qty - filled)
            self._accumulate_exit_fill(state, False, filled, avg_px)
        elif side == "ENTRY_LONG":
            state.long_filled_qty = filled
            if avg_px > 0:
                state.long_entry_price = avg_px
        elif side == "ENTRY_SHORT":
            state.short_filled_qty = filled
            if avg_px > 0:
                state.short_entry_price = avg_px
            if state.lots > 0 and state.short_filled_qty == state.long_filled_qty == state.lots:
                state.status = "OPEN"
                state.entry_credit = round(state.short_entry_price - state.long_entry_price, 2)

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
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

        if state.short_filled_qty > 0 and getattr(self.order_manager, "mode", "PAPER") == "LIVE":
            kite = getattr(self.order_manager, "kite", None)
            if isinstance(kite, PositionBook):
                still_open_s, remaining_s = reconcile_pre_exit_short(kite, state.short_tsym, state.short_filled_qty)
                if not still_open_s:
                    remaining_s = 0
                if remaining_s != state.short_filled_qty:
                    state.short_filled_qty = remaining_s
                    self.state_store.save(state.to_dict())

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
                status_s, filled_s, short_fill = self._await_order_terminal(s_res, short_ask)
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
                    raise
                logger.warning("[MCX-EXEC] Short buyback failed for %s (%s): %s", state.short_tsym, reason, exc)
                self.state_store.save(state.to_dict())
                return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, str(exc))

        if state.long_filled_qty > 0 and getattr(self.order_manager, "mode", "PAPER") == "LIVE":
            kite = getattr(self.order_manager, "kite", None)
            if isinstance(kite, PositionBook):
                still_open_l, remaining_l = reconcile_pre_exit_long(kite, state.long_tsym, state.long_filled_qty)
                if not still_open_l:
                    remaining_l = 0
                if remaining_l != state.long_filled_qty:
                    state.long_filled_qty = remaining_l
                    self.state_store.save(state.to_dict())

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
                long_oid, status_l, filled_l, long_fill = self._sell_long_wing(state.long_tsym, qty_l, long_bid)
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
                    raise
                logger.warning("[MCX-EXEC] Long wing exit failed for %s (%s): %s", state.long_tsym, reason, exc)
                self.state_store.save(state.to_dict())
                return ExecutionResult(False, state.short_exit_price, state.long_exit_price, long_oid, short_oid, str(exc))

        final_short_fill = state.short_exit_price
        final_long_fill = state.long_exit_price
        clear_order_slices(self.order_manager, state.long_order_id, state.short_order_id, state.unresolved_order_id, short_oid, long_oid)
        state.reset_active_leg()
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
