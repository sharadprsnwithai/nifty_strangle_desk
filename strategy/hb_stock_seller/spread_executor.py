"""Two-leg NIFTY Bear Call Credit Spread executor with hedge-first entry and short-first exit."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from typing import Any, Callable, Dict, Optional
from zoneinfo import ZoneInfo

from kite.client import is_token_error
from strategy.broker_utils import (
    compute_net_position_from_rows,
    reconcile_pre_exit_long,
    reconcile_pre_exit_short,
)
from strategy.hb_stock_seller.models import BearCallSpreadPosition, HbStockSellerConfig
from strategy.hb_stock_seller.order_ops import (
    TERMINAL_ORDER_STATUSES,
    apply_cumulative_exit_fill,
    await_order_terminal,
    cancel_unconfirmed_working_orders,
    extract_and_register_slice_exc,
    fetch_unconfirmed_positions_snapshot,
    sell_without_short_rollback,
)
from strategy.protocols import OrderExecutionPort, clear_order_slices, set_order_lot_size

logger = logging.getLogger("strategy.hb_stock_seller.spread_executor")
_IST = ZoneInfo("Asia/Kolkata")

BEAR_URGENT_EXIT_REASONS = frozenset(
    {
        "PREM_SL",
        "EMA20_BREAK",
        "PRE_EXPIRY",
        "NON_POSITIVE_CREDIT",
        "ABORT_SHORT_FAILED",
        "ABORT_INCOMPLETE_HEDGE",
        "ABORT_ORPHAN_LONG",
        "UNHEDGED_SHORT_EMERGENCY",
        "ORPHAN_LONG_CLEANUP",
    }
)


@dataclass(frozen=True)
class SpreadExecutionResult:
    """Structured outcome of entering, exiting, or recovering a 2-leg Call Credit Spread."""

    success: bool
    status: str  # OPEN | CLOSED | ABORTED | PARTIAL_RECOVERY | UNRESOLVED | ALREADY_FLAT | FAILED
    short_filled_qty: int = 0
    long_filled_qty: int = 0
    short_entry_price: float = 0.0
    long_entry_price: float = 0.0
    short_exit_price: float = 0.0
    long_exit_price: float = 0.0
    entry_credit: float = 0.0
    message: str = ""
    unresolved: bool = False

    @property
    def ok(self) -> bool:
        return self.success


class BearSpreadExecutor:
    """Executes hedge-first entries, short-first exits, and leg-independent recovery."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        config: HbStockSellerConfig,
        state_persist_fn: Optional[Callable[[], Any]] = None,
        fill_timeout_sec: float = 8.0,
        poll_sleep_sec: float = 0.5,
    ) -> None:
        self.order_manager = order_manager
        self.config = config
        self.state_persist_fn = state_persist_fn
        self.fill_timeout_sec = fill_timeout_sec
        self.poll_sleep_sec = poll_sleep_sec
        self._unconfirmed_empty_polls: Dict[str, int] = {}

    def _persist(self) -> None:
        if callable(self.state_persist_fn):
            self.state_persist_fn()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(_IST).isoformat()

    def _mark_unresolved(
        self,
        spread: BearCallSpreadPosition,
        order_id: str,
        side: str,
        recorded_qty: int = 0,
        recorded_px: float = 0.0,
    ) -> None:
        spread.unresolved_order_id = order_id
        spread.unresolved_order_side = side
        spread.unresolved_recorded_qty = recorded_qty
        spread.unresolved_recorded_px = recorded_px
        self._persist()

    def _clear_unresolved(self, spread: BearCallSpreadPosition) -> None:
        spread.unresolved_order_id = ""
        spread.unresolved_order_side = ""
        spread.unresolved_recorded_qty = 0
        spread.unresolved_recorded_px = 0.0

    def _result(self, spread: BearCallSpreadPosition, success: bool, status: str, message: str, unresolved: bool = False) -> SpreadExecutionResult:
        return SpreadExecutionResult(
            success=success,
            status=status,
            short_filled_qty=spread.short_filled_qty,
            long_filled_qty=spread.long_filled_qty,
            short_entry_price=spread.short_entry_price,
            long_entry_price=spread.long_entry_price,
            short_exit_price=spread.short_exit_price,
            long_exit_price=spread.long_exit_price,
            entry_credit=spread.entry_credit,
            message=message,
            unresolved=unresolved,
        )

    def enter_bear_spread(
        self,
        spread: BearCallSpreadPosition,
        long_ask: float,
        short_bid: float,
    ) -> SpreadExecutionResult:
        """Execute hedge-first entry: BUY protective OTM CE wing, then SELL closer OTM CE."""
        set_order_lot_size(self.order_manager, spread.lot_size)
        spread.target_qty = max(spread.target_qty, spread.lots * spread.lot_size)
        spread.status = "ENTERING_HEDGE"
        self._persist()

        # 1) Long hedge wing first
        long_oid = ""
        try:
            res = self.order_manager.buy(
                symbol=spread.long_tsym,
                quantity=spread.target_qty,
                price=long_ask,
                reason="HEDGE_WING",
                order_type="LIMIT",
                buffer_pct=0.04,
                min_buffer_rs=0.25,
                product=self.config.product,
                tick_size=spread.tick_size,
            )
            long_oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, exc_filled, exc_avg = extract_and_register_slice_exc(self.order_manager, exc)
            if exc_filled > 0:
                spread.long_filled_qty = exc_filled
                spread.long_entry_price = exc_avg or long_ask
            if is_token_error(exc):
                sentinel = "UNCONFIRMED_ENTRY_LONG" if (unconf or not placed_ids) else placed_ids[0]
                spread.long_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_ENTRY_LONG"
                self._mark_unresolved(spread, sentinel, "ENTRY_LONG", recorded_qty=exc_filled if not unconf else 0, recorded_px=exc_avg if not unconf else 0.0)
                raise
            if placed_ids and not unconf:
                long_oid = placed_ids[0]
            elif unconf:
                spread.long_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_ENTRY_LONG"
                self._mark_unresolved(spread, "UNCONFIRMED_ENTRY_LONG", "ENTRY_LONG")
                return self._result(spread, False, "UNRESOLVED", f"unconfirmed long wing error: {exc}", unresolved=True)
            else:
                if spread.long_filled_qty > 0:
                    return self._abort_unshorted_long(spread, max(0.05, long_ask * 0.95), "ABORT_INCOMPLETE_HEDGE")
                spread.status = "ABORTED"
                spread.exit_time = self._now_iso()
                self._persist()
                return self._result(spread, False, "ABORTED", f"long wing rejected: {exc}")

        if not long_oid:
            spread.status = "ABORTED"
            spread.exit_time = self._now_iso()
            self._persist()
            return self._result(spread, False, "ABORTED", "empty long wing order_id")

        spread.long_order_id = long_oid
        self._persist()

        try:
            l_status, l_filled, l_avg = await_order_terminal(
                self.order_manager,
                long_oid,
                fallback_price=long_ask,
                fill_timeout_sec=self.fill_timeout_sec,
                poll_sleep_sec=self.poll_sleep_sec,
                log_tag="[HB-BEAR-EXEC]",
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(spread, long_oid, "ENTRY_LONG")
                raise
            self._mark_unresolved(spread, long_oid, "ENTRY_LONG")
            return self._result(spread, False, "UNRESOLVED", f"long wing status error: {exc}", unresolved=True)

        if l_status not in TERMINAL_ORDER_STATUSES:
            if l_filled > 0:
                spread.long_filled_qty = l_filled
                spread.long_entry_price = l_avg or long_ask
            self._mark_unresolved(spread, long_oid, "ENTRY_LONG", recorded_qty=l_filled, recorded_px=l_avg)
            return self._result(spread, False, "UNRESOLVED", f"long wing {long_oid} still {l_status}", unresolved=True)

        clear_order_slices(self.order_manager, long_oid)
        spread.long_filled_qty = l_filled
        spread.long_entry_price = (l_avg or long_ask) if l_filled > 0 else 0.0
        if l_filled == 0:
            spread.status = "ABORTED"
            spread.exit_time = self._now_iso()
            self._persist()
            return self._result(spread, False, "ABORTED", f"long wing 0 filled ({l_status})")
        if l_filled < spread.target_qty:
            logger.warning(
                "[HB-BEAR-EXEC] Incomplete hedge fill %d/%d on %s; rolling back long wing.",
                l_filled, spread.target_qty, spread.long_tsym,
            )
            return self._abort_unshorted_long(spread, max(0.05, long_ask * 0.95), "ABORT_INCOMPLETE_HEDGE")

        # 2) Short closer-OTM CE leg only after full hedge wing confirmed
        return self._enter_short_after_hedge(spread, short_bid, long_ask)

    def _enter_short_after_hedge(
        self,
        spread: BearCallSpreadPosition,
        short_bid: float,
        long_ask_ref: float,
    ) -> SpreadExecutionResult:
        spread.status = "ENTERING_SHORT"
        self._persist()

        short_oid = ""
        try:
            res = self.order_manager.sell(
                symbol=spread.short_tsym,
                quantity=spread.long_filled_qty,
                price=short_bid,
                order_type="LIMIT",
                buffer_pct=0.02,
                min_buffer_rs=0.25,
                product=self.config.product,
                tick_size=spread.tick_size,
            )
            short_oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, _, _ = extract_and_register_slice_exc(self.order_manager, exc)
            if is_token_error(exc):
                sentinel = "UNCONFIRMED_ENTRY_SHORT" if (unconf or not placed_ids) else placed_ids[0]
                spread.short_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_ENTRY_SHORT"
                self._mark_unresolved(spread, sentinel, "ENTRY_SHORT")
                raise
            if placed_ids and not unconf:
                short_oid = placed_ids[0]
            elif unconf:
                # CRITICAL: never liquidate the hedge wing while the short order may have landed!
                spread.short_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_ENTRY_SHORT"
                self._mark_unresolved(spread, "UNCONFIRMED_ENTRY_SHORT", "ENTRY_SHORT")
                return self._result(spread, False, "UNRESOLVED", f"unconfirmed short entry error: {exc}", unresolved=True)
            else:
                logger.warning("[HB-BEAR-EXEC] Short leg rejected (%s); closing orphan long wing.", exc)
                return self._abort_unshorted_long(spread, max(0.05, long_ask_ref * 0.95), "ABORT_SHORT_FAILED")

        if not short_oid:
            return self._abort_unshorted_long(spread, max(0.05, long_ask_ref * 0.95), "ABORT_SHORT_FAILED")

        spread.short_order_id = short_oid
        self._persist()

        try:
            s_status, s_filled, s_avg = await_order_terminal(
                self.order_manager,
                short_oid,
                fallback_price=short_bid,
                fill_timeout_sec=self.fill_timeout_sec,
                poll_sleep_sec=self.poll_sleep_sec,
                log_tag="[HB-BEAR-EXEC]",
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(spread, short_oid, "ENTRY_SHORT")
                raise
            self._mark_unresolved(spread, short_oid, "ENTRY_SHORT")
            return self._result(spread, False, "UNRESOLVED", f"short entry status error: {exc}", unresolved=True)

        return self._finalize_short_entry(
            spread, short_oid, s_status, s_filled, s_avg, fallback_short_px=short_bid, fallback_long_bid=max(0.05, long_ask_ref * 0.95)
        )

    def _finalize_short_entry(
        self,
        spread: BearCallSpreadPosition,
        short_oid: str,
        s_status: str,
        s_filled: int,
        s_avg: float,
        fallback_short_px: float = 0.0,
        fallback_long_bid: float = 0.0,
    ) -> SpreadExecutionResult:
        eff_short_px = s_avg if s_avg > 0 else fallback_short_px
        if s_status in ("ERROR", "UNKNOWN"):
            self._mark_unresolved(
                spread,
                short_oid,
                "ENTRY_SHORT",
                recorded_qty=spread.unresolved_recorded_qty,
                recorded_px=spread.unresolved_recorded_px,
            )
            return self._result(spread, False, "UNRESOLVED", f"short entry {short_oid} status {s_status}", unresolved=True)
        if s_status not in TERMINAL_ORDER_STATUSES:
            if s_filled > 0:
                spread.short_filled_qty = s_filled
                spread.short_entry_price = eff_short_px
            self._mark_unresolved(spread, short_oid, "ENTRY_SHORT", recorded_qty=s_filled, recorded_px=eff_short_px if s_filled > 0 else 0.0)
            return self._result(spread, False, "UNRESOLVED", f"short entry {short_oid} still {s_status}", unresolved=True)

        clear_order_slices(self.order_manager, short_oid)
        self._clear_unresolved(spread)
        if s_filled <= 0:
            return self._abort_unshorted_long(spread, fallback_long_bid or max(0.05, spread.long_entry_price * 0.95), "ABORT_SHORT_FAILED")

        spread.short_filled_qty = s_filled
        spread.short_entry_price = eff_short_px
        if s_filled < spread.long_filled_qty:
            excess_long = spread.long_filled_qty - s_filled
            self._trim_excess_long(spread, excess_long, fallback_long_bid or max(0.05, spread.long_entry_price * 0.95))

        spread.lots = max(1, spread.short_filled_qty // max(1, spread.lot_size))
        spread.target_qty = spread.short_filled_qty
        spread.entry_credit = round(spread.short_entry_price - spread.long_entry_price, 2)
        spread.entry_time = spread.entry_time or self._now_iso()

        if spread.entry_credit <= 0.0:
            logger.warning(
                "[HB-BEAR-EXEC] Non-positive net credit %.2f (short=%.2f, long=%.2f); auto-exiting spread.",
                spread.entry_credit, spread.short_entry_price, spread.long_entry_price,
            )
            spread.status = "OPEN"
            self._persist()
            return self.exit_bear_spread(
                spread,
                short_ask=max(0.05, spread.short_entry_price * 1.02),
                long_bid=fallback_long_bid or max(0.05, spread.long_entry_price * 0.95),
                reason="NON_POSITIVE_CREDIT",
            )

        spread.status = "OPEN"
        self._persist()
        return self._result(spread, True, "OPEN", f"spread opened {spread.short_tsym}/{spread.long_tsym}")

    def _trim_excess_long(self, spread: BearCallSpreadPosition, excess_qty: int, fallback_bid: float) -> None:
        """Sell excess unshorted long wing qty so long_filled_qty matches short_filled_qty."""
        if excess_qty <= 0:
            return
        try:
            res = sell_without_short_rollback(
                self.order_manager,
                symbol=spread.long_tsym,
                quantity=excess_qty,
                price=fallback_bid,
                order_type="MARKET",
                product=self.config.product,
                tick_size=spread.tick_size,
            )
            oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
            if oid:
                _, filled, _ = await_order_terminal(
                    self.order_manager, oid, fallback_bid, self.fill_timeout_sec, self.poll_sleep_sec, "[HB-BEAR-EXEC]"
                )
                clear_order_slices(self.order_manager, oid)
                if filled > 0:
                    spread.long_filled_qty = max(spread.short_filled_qty, spread.long_filled_qty - filled)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[HB-BEAR-EXEC] Excess long trim failed (%s); spread remains hedged (%d/%d).", exc, spread.short_filled_qty, spread.long_filled_qty)

    def _abort_unshorted_long(self, spread: BearCallSpreadPosition, fallback_bid: float, reason: str) -> SpreadExecutionResult:
        spread.pending_exit_reason = reason
        res = self._exit_long_leg(spread, max(0, spread.long_filled_qty - spread.long_exit_filled_qty), fallback_bid, reason, urgent=True)
        if res.success:
            spread.status = "ABORTED"
            spread.exit_time = spread.exit_time or self._now_iso()
            self._persist()
            return self._result(spread, False, "ABORTED", f"aborted after closing long wing ({reason})")
        return self._result(spread, False, res.status, f"abort long cleanup incomplete: {res.message}", unresolved=res.unresolved)

    def _exit_short_leg(
        self,
        spread: BearCallSpreadPosition,
        qty: int,
        price: float,
        reason: str,
        order_type: str,
    ) -> SpreadExecutionResult:
        set_order_lot_size(self.order_manager, spread.lot_size)
        oid = ""
        exc_applied = 0
        exc_applied_px = 0.0
        try:
            res = self.order_manager.buy_to_cover(
                symbol=spread.short_tsym,
                quantity=qty,
                price=price,
                reason=reason,
                order_type=order_type,
                buffer_pct=0.04 if order_type == "LIMIT" else 0.0,
                min_buffer_rs=0.50 if order_type == "LIMIT" else 0.0,
                product=self.config.product,
                tick_size=spread.tick_size,
            )
            oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, exc_filled, exc_avg = extract_and_register_slice_exc(self.order_manager, exc)
            if exc_filled > 0:
                rem_short = max(0, spread.short_filled_qty - spread.short_exit_filled_qty)
                applied = min(exc_filled, rem_short)
                new_tot, new_avg, new_delta = apply_cumulative_exit_fill(
                    spread.short_exit_filled_qty, spread.short_exit_price, applied, exc_avg, fallback_px=price
                )
                spread.short_exit_filled_qty = new_tot
                spread.short_exit_price = new_avg
                exc_applied = new_delta
                exc_applied_px = exc_avg if exc_avg > 0 else price
            if is_token_error(exc):
                sentinel = "UNCONFIRMED_EXIT_SHORT" if (unconf or not placed_ids) else placed_ids[0]
                spread.exit_short_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_EXIT_SHORT"
                rec_q = exc_applied if (placed_ids and not unconf and exc_applied > 0) else 0
                rec_p = exc_applied_px if rec_q > 0 else 0.0
                self._mark_unresolved(spread, sentinel, "EXIT_SHORT", recorded_qty=rec_q, recorded_px=rec_p)
                raise
            if placed_ids and not unconf:
                oid = placed_ids[0]
            elif unconf:
                spread.exit_short_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_EXIT_SHORT"
                self._mark_unresolved(spread, "UNCONFIRMED_EXIT_SHORT", "EXIT_SHORT")
                return self._result(spread, False, "UNRESOLVED", f"unconfirmed short exit error: {exc}", unresolved=True)
            else:
                spread.exit_short_order_id = ""
                if spread.short_exit_filled_qty < spread.short_filled_qty:
                    spread.status = "OPEN"
                    if spread.pending_exit_reason and spread.pending_exit_reason not in BEAR_URGENT_EXIT_REASONS:
                        spread.pending_exit_reason = ""
                self._persist()
                return self._result(spread, False, "FAILED", f"short exit rejected: {exc}")

        if not oid:
            spread.exit_short_order_id = ""
            if spread.short_exit_filled_qty < spread.short_filled_qty:
                spread.status = "OPEN"
                if spread.pending_exit_reason and spread.pending_exit_reason not in BEAR_URGENT_EXIT_REASONS:
                    spread.pending_exit_reason = ""
            self._persist()
            return self._result(spread, False, "FAILED", "empty short exit order_id")

        spread.exit_short_order_id = oid
        self._persist()
        try:
            st_str, filled, avg_px = await_order_terminal(
                self.order_manager, oid, price, self.fill_timeout_sec, self.poll_sleep_sec, "[HB-BEAR-EXEC]"
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(spread, oid, "EXIT_SHORT", recorded_qty=exc_applied, recorded_px=exc_applied_px)
                raise
            self._mark_unresolved(spread, oid, "EXIT_SHORT", recorded_qty=exc_applied, recorded_px=exc_applied_px)
            return self._result(spread, False, "UNRESOLVED", f"short exit status error: {exc}", unresolved=True)

        return self._apply_short_exit_status(
            spread,
            oid,
            st_str,
            filled,
            avg_px,
            already_recorded_qty=exc_applied,
            already_recorded_px=exc_applied_px,
            fallback_px=price,
        )

    def _apply_short_exit_status(
        self,
        spread: BearCallSpreadPosition,
        oid: str,
        st_str: str,
        filled: int,
        avg_px: float,
        already_recorded_qty: int = 0,
        already_recorded_px: float = 0.0,
        fallback_px: float = 0.0,
    ) -> SpreadExecutionResult:
        if st_str in ("ERROR", "UNKNOWN"):
            rec_q = already_recorded_qty if already_recorded_qty > 0 else spread.unresolved_recorded_qty
            rec_p = already_recorded_px if already_recorded_px > 0 else spread.unresolved_recorded_px
            self._mark_unresolved(spread, oid, "EXIT_SHORT", recorded_qty=rec_q, recorded_px=rec_p)
            return self._result(spread, False, "UNRESOLVED", f"short exit {oid} transient {st_str}", unresolved=True)

        if filled > 0 or already_recorded_qty > 0:
            rem_short = max(0, spread.short_filled_qty - spread.short_exit_filled_qty)
            new_tot, new_avg, _ = apply_cumulative_exit_fill(
                spread.short_exit_filled_qty,
                spread.short_exit_price,
                filled,
                avg_px,
                already_recorded_qty=already_recorded_qty,
                already_recorded_px=already_recorded_px,
                fallback_px=fallback_px,
                remaining_open_qty=rem_short,
            )
            spread.short_exit_filled_qty = new_tot
            spread.short_exit_price = new_avg

        if st_str not in TERMINAL_ORDER_STATUSES:
            rec_q = max(already_recorded_qty, filled)
            rec_p = avg_px if avg_px > 0 else (already_recorded_px if already_recorded_px > 0 else fallback_px)
            self._mark_unresolved(spread, oid, "EXIT_SHORT", recorded_qty=rec_q, recorded_px=rec_p if rec_q > 0 else 0.0)
            return self._result(spread, False, "UNRESOLVED", f"short exit {oid} still {st_str}", unresolved=True)

        clear_order_slices(self.order_manager, oid)
        self._clear_unresolved(spread)
        spread.exit_short_order_id = ""
        if spread.short_exit_filled_qty >= spread.short_filled_qty:
            spread.status = "EXITING_LONG"
            self._persist()
            return self._result(spread, True, "EXITING_LONG", "short leg exited")
        spread.status = "OPEN"
        if spread.pending_exit_reason and spread.pending_exit_reason not in BEAR_URGENT_EXIT_REASONS:
            spread.pending_exit_reason = ""
        self._persist()
        rem = spread.short_filled_qty - spread.short_exit_filled_qty
        return self._result(spread, False, "PARTIAL_RECOVERY" if spread.short_exit_filled_qty > 0 else "FAILED", f"short remaining {rem}/{spread.short_filled_qty}")

    def _exit_long_leg(
        self,
        spread: BearCallSpreadPosition,
        qty: int,
        price: float,
        reason: str,
        urgent: bool = True,
    ) -> SpreadExecutionResult:
        if qty <= 0:
            final_status = "ABORTED" if (reason or spread.pending_exit_reason).startswith("ABORT_") else "CLOSED"
            spread.status = final_status
            spread.exit_time = spread.exit_time or self._now_iso()
            if reason:
                spread.pending_exit_reason = reason
            self._persist()
            return self._result(spread, True, final_status, "long leg already flat")

        spread.status = "EXITING_LONG"
        self._persist()
        order_type = "MARKET" if (urgent or price <= 0) else "LIMIT"
        ref_px = price if price > 0 else (spread.long_entry_price or 0.5)
        res = self._submit_long_sell(spread, qty, ref_px, reason, order_type)
        if res.success or res.unresolved:
            return res
        rem = max(0, spread.long_filled_qty - spread.long_exit_filled_qty)
        if rem > 0 and order_type == "LIMIT":
            return self._submit_long_sell(spread, rem, ref_px, reason, "MARKET")
        return res

    def _submit_long_sell(
        self,
        spread: BearCallSpreadPosition,
        qty: int,
        price: float,
        reason: str,
        order_type: str,
    ) -> SpreadExecutionResult:
        set_order_lot_size(self.order_manager, spread.lot_size)
        oid = ""
        exc_applied = 0
        exc_applied_px = 0.0
        try:
            res = sell_without_short_rollback(
                self.order_manager,
                symbol=spread.long_tsym,
                quantity=qty,
                price=price,
                order_type=order_type,
                buffer_pct=0.04 if order_type == "LIMIT" else 0.0,
                min_buffer_rs=0.25 if order_type == "LIMIT" else 0.0,
                product=self.config.product,
                tick_size=spread.tick_size,
            )
            oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, exc_filled, exc_avg = extract_and_register_slice_exc(self.order_manager, exc)
            if exc_filled > 0:
                rem_long = max(0, spread.long_filled_qty - spread.long_exit_filled_qty)
                applied = min(exc_filled, rem_long)
                new_tot, new_avg, new_delta = apply_cumulative_exit_fill(
                    spread.long_exit_filled_qty, spread.long_exit_price, applied, exc_avg, fallback_px=price
                )
                spread.long_exit_filled_qty = new_tot
                spread.long_exit_price = new_avg
                exc_applied = new_delta
                exc_applied_px = exc_avg if exc_avg > 0 else price
            if is_token_error(exc):
                sentinel = "UNCONFIRMED_EXIT_LONG" if (unconf or not placed_ids) else placed_ids[0]
                spread.exit_long_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_EXIT_LONG"
                rec_q = exc_applied if (placed_ids and not unconf and exc_applied > 0) else 0
                rec_p = exc_applied_px if rec_q > 0 else 0.0
                self._mark_unresolved(spread, sentinel, "EXIT_LONG", recorded_qty=rec_q, recorded_px=rec_p)
                raise
            if placed_ids and not unconf:
                oid = placed_ids[0]
            elif unconf:
                spread.exit_long_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_EXIT_LONG"
                self._mark_unresolved(spread, "UNCONFIRMED_EXIT_LONG", "EXIT_LONG")
                return self._result(spread, False, "UNRESOLVED", f"unconfirmed long exit error: {exc}", unresolved=True)
            else:
                spread.exit_long_order_id = ""
                self._persist()
                return self._result(spread, False, "FAILED", f"long exit rejected: {exc}")

        if not oid:
            spread.exit_long_order_id = ""
            self._persist()
            return self._result(spread, False, "FAILED", "empty long exit order_id")

        spread.exit_long_order_id = oid
        self._persist()
        try:
            st_str, filled, avg_px = await_order_terminal(
                self.order_manager, oid, price, self.fill_timeout_sec, self.poll_sleep_sec, "[HB-BEAR-EXEC]"
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(spread, oid, "EXIT_LONG", recorded_qty=exc_applied, recorded_px=exc_applied_px)
                raise
            self._mark_unresolved(spread, oid, "EXIT_LONG", recorded_qty=exc_applied, recorded_px=exc_applied_px)
            return self._result(spread, False, "UNRESOLVED", f"long exit status error: {exc}", unresolved=True)

        return self._apply_long_exit_status(
            spread,
            oid,
            st_str,
            filled,
            avg_px,
            already_recorded_qty=exc_applied,
            already_recorded_px=exc_applied_px,
            fallback_px=price,
            reason=reason,
        )

    def _apply_long_exit_status(
        self,
        spread: BearCallSpreadPosition,
        oid: str,
        st_str: str,
        filled: int,
        avg_px: float,
        already_recorded_qty: int = 0,
        already_recorded_px: float = 0.0,
        fallback_px: float = 0.0,
        reason: str = "",
    ) -> SpreadExecutionResult:
        if st_str in ("ERROR", "UNKNOWN"):
            rec_q = already_recorded_qty if already_recorded_qty > 0 else spread.unresolved_recorded_qty
            rec_p = already_recorded_px if already_recorded_px > 0 else spread.unresolved_recorded_px
            self._mark_unresolved(spread, oid, "EXIT_LONG", recorded_qty=rec_q, recorded_px=rec_p)
            return self._result(spread, False, "UNRESOLVED", f"long exit {oid} transient {st_str}", unresolved=True)

        if filled > 0 or already_recorded_qty > 0:
            rem_long = max(0, spread.long_filled_qty - spread.long_exit_filled_qty)
            new_tot, new_avg, _ = apply_cumulative_exit_fill(
                spread.long_exit_filled_qty,
                spread.long_exit_price,
                filled,
                avg_px,
                already_recorded_qty=already_recorded_qty,
                already_recorded_px=already_recorded_px,
                fallback_px=fallback_px,
                remaining_open_qty=rem_long,
            )
            spread.long_exit_filled_qty = new_tot
            spread.long_exit_price = new_avg

        if st_str not in TERMINAL_ORDER_STATUSES:
            rec_q = max(already_recorded_qty, filled)
            rec_p = avg_px if avg_px > 0 else (already_recorded_px if already_recorded_px > 0 else fallback_px)
            self._mark_unresolved(spread, oid, "EXIT_LONG", recorded_qty=rec_q, recorded_px=rec_p if rec_q > 0 else 0.0)
            return self._result(spread, False, "UNRESOLVED", f"long exit {oid} still {st_str}", unresolved=True)

        clear_order_slices(self.order_manager, oid)
        self._clear_unresolved(spread)
        spread.exit_long_order_id = ""
        if spread.long_exit_filled_qty >= spread.long_filled_qty:
            final_status = "ABORTED" if (reason or spread.pending_exit_reason).startswith("ABORT_") else "CLOSED"
            spread.status = final_status
            spread.exit_time = spread.exit_time or self._now_iso()
            if reason:
                spread.pending_exit_reason = reason
            self._persist()
            return self._result(spread, True, final_status, f"spread closed ({spread.pending_exit_reason})")

        self._persist()
        rem = spread.long_filled_qty - spread.long_exit_filled_qty
        return self._result(spread, False, "PARTIAL_RECOVERY" if spread.long_exit_filled_qty > 0 else "FAILED", f"long remaining {rem}/{spread.long_filled_qty}")

    def exit_bear_spread(
        self,
        spread: BearCallSpreadPosition,
        short_ask: float,
        long_bid: float,
        reason: str,
        kite: Any = None,
    ) -> SpreadExecutionResult:
        """Short-first exit: close short CE leg completely before selling the protective long CE wing."""
        short_was_flat = False
        short_rem = max(0, spread.short_filled_qty - spread.short_exit_filled_qty)
        if self.config.mode == "LIVE" and kite is not None and short_rem > 0:
            s_flat, adj_short = reconcile_pre_exit_short(kite, spread.short_tsym, short_rem)
            est_short_px = short_ask if short_ask > 0 else (spread.last_short_ask or spread.short_entry_price)
            if s_flat:
                new_tot, new_avg, _ = apply_cumulative_exit_fill(
                    spread.short_exit_filled_qty, spread.short_exit_price, short_rem, est_short_px
                )
                spread.short_exit_filled_qty = new_tot
                spread.short_exit_price = new_avg
                short_rem = 0
                short_was_flat = True
            elif adj_short < short_rem:
                delta_s = short_rem - adj_short
                new_tot, new_avg, _ = apply_cumulative_exit_fill(
                    spread.short_exit_filled_qty, spread.short_exit_price, delta_s, est_short_px
                )
                spread.short_exit_filled_qty = new_tot
                spread.short_exit_price = new_avg
                short_rem = adj_short
            elif adj_short > short_rem:
                short_rem = adj_short
                spread.short_filled_qty = spread.short_exit_filled_qty + short_rem

        spread.pending_exit_reason = reason
        if short_rem > 0:
            spread.status = "EXITING_SHORT"
            self._persist()
            ref_short = short_ask if short_ask > 0 else (spread.last_short_ask or spread.short_entry_price or 1.0)
            s_res = self._exit_short_leg(spread, short_rem, ref_short, reason, order_type="LIMIT" if short_ask > 0 else "MARKET")
            if not s_res.success:
                if s_res.unresolved:
                    return s_res
                rem_after = max(0, spread.short_filled_qty - spread.short_exit_filled_qty)
                if rem_after > 0 and reason in BEAR_URGENT_EXIT_REASONS:
                    s_res = self._exit_short_leg(spread, rem_after, ref_short, reason, order_type="MARKET")
                if not s_res.success:
                    return s_res

        # Short leg is now flat — check and close long wing safely
        long_rem = max(0, spread.long_filled_qty - spread.long_exit_filled_qty)
        if self.config.mode == "LIVE" and kite is not None and long_rem > 0:
            l_flat, adj_long = reconcile_pre_exit_long(kite, spread.long_tsym, long_rem)
            est_long_px = long_bid if long_bid > 0 else (spread.last_long_bid or spread.long_entry_price)
            if l_flat:
                new_tot, new_avg, _ = apply_cumulative_exit_fill(
                    spread.long_exit_filled_qty, spread.long_exit_price, long_rem, est_long_px
                )
                spread.long_exit_filled_qty = new_tot
                spread.long_exit_price = new_avg
                spread.status = "ABORTED" if (reason or spread.pending_exit_reason).startswith("ABORT_") else "CLOSED"
                spread.exit_time = spread.exit_time or self._now_iso()
                self._persist()
                return self._result(spread, True, "ALREADY_FLAT" if short_was_flat else spread.status, "spread flat on broker")
            if adj_long < long_rem:
                delta_l = long_rem - adj_long
                new_tot, new_avg, _ = apply_cumulative_exit_fill(
                    spread.long_exit_filled_qty, spread.long_exit_price, delta_l, est_long_px
                )
                spread.long_exit_filled_qty = new_tot
                spread.long_exit_price = new_avg
                long_rem = adj_long
            elif adj_long > long_rem:
                long_rem = adj_long
                spread.long_filled_qty = spread.long_exit_filled_qty + long_rem

        if long_rem <= 0:
            spread.status = "ABORTED" if (reason or spread.pending_exit_reason).startswith("ABORT_") else "CLOSED"
            spread.exit_time = spread.exit_time or self._now_iso()
            self._persist()
            return self._result(spread, True, "ALREADY_FLAT" if short_was_flat else spread.status, f"spread closed ({reason})")

        ref_long = long_bid if long_bid > 0 else (spread.last_long_bid or spread.long_entry_price or 0.5)
        return self._exit_long_leg(spread, long_rem, ref_long, reason, urgent=True)

    def _reconcile_unconfirmed(self, spread: BearCallSpreadPosition, side: str, kite: Any) -> SpreadExecutionResult:
        spec = {
            "ENTRY_LONG": (spread.long_tsym, "BUY", "LONG"),
            "ENTRY_SHORT": (spread.short_tsym, "SELL", "SHORT"),
            "EXIT_SHORT": (spread.short_tsym, "BUY", "SHORT"),
            "EXIT_LONG": (spread.long_tsym, "SELL", "LONG"),
        }
        leg_tsym, expected_tx, broker_side = spec[side]
        ok_orders, o_msg = cancel_unconfirmed_working_orders(
            self.order_manager, leg_tsym, expected_tx, self.config.product, kite, leg_tsym, "[HB-BEAR-EXEC]"
        )
        if not ok_orders:
            return self._result(spread, False, "UNRESOLVED", o_msg, unresolved=True)

        ok_pos, p_msg, net_rows = fetch_unconfirmed_positions_snapshot(
            kite, self._unconfirmed_empty_polls, f"BEAR:{spread.underlying}:{side}", leg_tsym
        )
        if not ok_pos or net_rows is None:
            return self._result(spread, False, "UNRESOLVED", p_msg, unresolved=True)

        net_qty, avg_px = compute_net_position_from_rows(net_rows, leg_tsym, side=broker_side)
        self._clear_unresolved(spread)

        if side == "ENTRY_LONG":
            if spread.long_order_id and not spread.long_order_id.startswith("UNCONFIRMED_"):
                clear_order_slices(self.order_manager, spread.long_order_id)
            spread.long_filled_qty = net_qty
            spread.long_entry_price = avg_px or spread.long_entry_price
            if net_qty > 0:
                return self._abort_unshorted_long(spread, max(0.05, spread.long_entry_price * 0.95), "ABORT_ORPHAN_LONG")
            spread.status = "ABORTED"
            spread.exit_time = self._now_iso()
            self._persist()
            return self._result(spread, False, "ABORTED", "unconfirmed long entry left 0 qty")

        if side == "ENTRY_SHORT":
            if spread.short_order_id and not spread.short_order_id.startswith("UNCONFIRMED_"):
                clear_order_slices(self.order_manager, spread.short_order_id)
            if net_qty > 0:
                return self._finalize_short_entry(
                    spread, spread.short_order_id, "COMPLETE", net_qty, avg_px or spread.short_entry_price
                )
            return self._abort_unshorted_long(spread, max(0.05, spread.long_entry_price * 0.95), "ABORT_SHORT_FAILED")

        if side == "EXIT_SHORT":
            prev_oid = spread.exit_short_order_id
            prev_filled, prev_avg = 0, 0.0
            if prev_oid and not prev_oid.startswith("UNCONFIRMED_"):
                st_prev = self.order_manager.get_order_status(prev_oid) or {}
                clear_order_slices(self.order_manager, prev_oid)
                prev_filled = int(st_prev.get("filled_quantity") or 0)
                prev_avg = float(st_prev.get("average_price") or 0.0)
            spread.exit_short_order_id = ""
            rem_short = max(0, spread.short_filled_qty - spread.short_exit_filled_qty)
            delta_closed = max(0, rem_short - net_qty)
            if delta_closed > 0:
                est_px = prev_avg if (prev_avg > 0 and prev_filled >= delta_closed) else (spread.last_short_ask or spread.short_entry_price)
                new_tot, new_avg, _ = apply_cumulative_exit_fill(
                    spread.short_exit_filled_qty, spread.short_exit_price, delta_closed, est_px
                )
                spread.short_exit_filled_qty = new_tot
                spread.short_exit_price = new_avg
            if net_qty == 0:
                spread.status = "EXITING_LONG"
                self._persist()
                long_rem = max(0, spread.long_filled_qty - spread.long_exit_filled_qty)
                return self._exit_long_leg(spread, long_rem, spread.last_long_bid or spread.long_entry_price, spread.pending_exit_reason or "RECOVER_EXIT", urgent=True)
            spread.status = "OPEN"
            if spread.pending_exit_reason and spread.pending_exit_reason not in BEAR_URGENT_EXIT_REASONS:
                spread.pending_exit_reason = ""
            self._persist()
            return self._result(spread, False, "PARTIAL_RECOVERY", f"unconfirmed short exit left {net_qty} short")

        # EXIT_LONG
        prev_oid = spread.exit_long_order_id
        prev_filled, prev_avg = 0, 0.0
        if prev_oid and not prev_oid.startswith("UNCONFIRMED_"):
            st_prev = self.order_manager.get_order_status(prev_oid) or {}
            clear_order_slices(self.order_manager, prev_oid)
            prev_filled = int(st_prev.get("filled_quantity") or 0)
            prev_avg = float(st_prev.get("average_price") or 0.0)
        spread.exit_long_order_id = ""
        rem_long = max(0, spread.long_filled_qty - spread.long_exit_filled_qty)
        delta_closed = max(0, rem_long - net_qty)
        if delta_closed > 0:
            est_px = prev_avg if (prev_avg > 0 and prev_filled >= delta_closed) else (spread.last_long_bid or spread.long_entry_price)
            new_tot, new_avg, _ = apply_cumulative_exit_fill(
                spread.long_exit_filled_qty, spread.long_exit_price, delta_closed, est_px
            )
            spread.long_exit_filled_qty = new_tot
            spread.long_exit_price = new_avg
        if net_qty == 0:
            final_status = "ABORTED" if (spread.pending_exit_reason or "").startswith("ABORT_") else "CLOSED"
            spread.status = final_status
            spread.exit_time = spread.exit_time or self._now_iso()
            self._persist()
            return self._result(spread, True, final_status, "unconfirmed long exit flat on broker")
        spread.status = "EXITING_LONG"
        self._persist()
        return self._result(spread, False, "PARTIAL_RECOVERY", f"unconfirmed long exit left {net_qty} long")

    def reconcile_unresolved_spread(self, spread: BearCallSpreadPosition, kite: Any = None) -> SpreadExecutionResult:
        """Resolve any UNCONFIRMED sentinel or non-terminal order on either spread leg."""
        oid = spread.unresolved_order_id
        side = spread.unresolved_order_side
        if not oid:
            return self._result(spread, True, spread.status, "no unresolved spread order")
        if not side:
            if "ENTRY_LONG" in oid or spread.status == "ENTERING_HEDGE":
                side = "ENTRY_LONG"
            elif "ENTRY_SHORT" in oid or spread.status == "ENTERING_SHORT":
                side = "ENTRY_SHORT"
            elif "EXIT_SHORT" in oid or spread.status == "EXITING_SHORT":
                side = "EXIT_SHORT"
            elif "EXIT_LONG" in oid or spread.status == "EXITING_LONG":
                side = "EXIT_LONG"
            else:
                return self._result(spread, True, spread.status, "no unresolved spread side")

        if oid.startswith("UNCONFIRMED_"):
            return self._reconcile_unconfirmed(spread, side, kite)

        st = self.order_manager.get_order_status(oid) or {}
        st_str = str(st.get("status", "UNKNOWN")).upper()
        if st_str not in TERMINAL_ORDER_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
            st = self.order_manager.get_order_status(oid) or st
            st_str = str(st.get("status", "UNKNOWN")).upper()

        filled = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)

        if side == "ENTRY_LONG":
            if st_str not in TERMINAL_ORDER_STATUSES:
                return self._result(spread, False, "UNRESOLVED", f"long wing {oid} still {st_str}", unresolved=True)
            clear_order_slices(self.order_manager, oid)
            self._clear_unresolved(spread)
            spread.long_filled_qty = filled
            spread.long_entry_price = avg_px or spread.long_entry_price
            if filled > 0:
                return self._abort_unshorted_long(spread, max(0.05, spread.long_entry_price * 0.95), "ABORT_ORPHAN_LONG")
            spread.status = "ABORTED"
            spread.exit_time = self._now_iso()
            self._persist()
            return self._result(spread, False, "ABORTED", f"resolved long wing 0 filled ({st_str})")

        if side == "ENTRY_SHORT":
            return self._finalize_short_entry(spread, oid, st_str, filled, avg_px)

        if side == "EXIT_SHORT":
            s_res = self._apply_short_exit_status(
                spread, oid, st_str, filled, avg_px,
                already_recorded_qty=spread.unresolved_recorded_qty,
                already_recorded_px=spread.unresolved_recorded_px,
                fallback_px=spread.last_short_ask or spread.short_entry_price,
            )
            if s_res.success:
                return self.exit_bear_spread(
                    spread,
                    short_ask=spread.last_short_ask or spread.short_entry_price,
                    long_bid=spread.last_long_bid or spread.long_entry_price,
                    reason=spread.pending_exit_reason or "RECOVER_EXIT",
                    kite=kite,
                )
            return s_res

        return self._apply_long_exit_status(
            spread, oid, st_str, filled, avg_px,
            already_recorded_qty=spread.unresolved_recorded_qty,
            already_recorded_px=spread.unresolved_recorded_px,
            fallback_px=spread.last_long_bid or spread.long_entry_price,
            reason=spread.pending_exit_reason,
        )

    def recover_interrupted_spread(
        self,
        spread: BearCallSpreadPosition,
        current_short_ask: float = 0.0,
        current_long_bid: float = 0.0,
        kite: Any = None,
    ) -> SpreadExecutionResult:
        """Recover a 2-leg Bear Call Spread across process restarts without naked exposure."""
        if spread.unresolved_order_id:
            res = self.reconcile_unresolved_spread(spread, kite=kite)
            if res.unresolved or spread.status in ("OPEN", "CLOSED", "ABORTED"):
                return res

        if spread.status == "ENTERING_HEDGE":
            if spread.long_order_id and spread.long_filled_qty == 0:
                spread.unresolved_order_id = spread.long_order_id
                spread.unresolved_order_side = "ENTRY_LONG"
                return self.reconcile_unresolved_spread(spread, kite=kite)
            if not spread.long_order_id and spread.long_filled_qty == 0 and self.config.mode == "LIVE" and kite is not None:
                spread.unresolved_order_id = "UNCONFIRMED_ENTRY_LONG"
                spread.unresolved_order_side = "ENTRY_LONG"
                return self.reconcile_unresolved_spread(spread, kite=kite)
            if spread.long_filled_qty > 0:
                return self._abort_unshorted_long(spread, current_long_bid or max(0.05, spread.long_entry_price * 0.95), "ABORT_ORPHAN_LONG")
            spread.status = "ABORTED"
            spread.exit_time = self._now_iso()
            self._persist()
            return self._result(spread, False, "ABORTED", "aborted interrupted ENTERING_HEDGE")

        if spread.status == "ENTERING_SHORT":
            if spread.short_order_id:
                spread.unresolved_order_id = spread.short_order_id
                spread.unresolved_order_side = "ENTRY_SHORT"
                return self.reconcile_unresolved_spread(spread, kite=kite)
            if self.config.mode == "LIVE" and kite is not None:
                spread.unresolved_order_id = "UNCONFIRMED_ENTRY_SHORT"
                spread.unresolved_order_side = "ENTRY_SHORT"
                return self.reconcile_unresolved_spread(spread, kite=kite)
            if spread.long_filled_qty > 0 and spread.short_filled_qty == 0:
                return self._abort_unshorted_long(spread, current_long_bid or max(0.05, spread.long_entry_price * 0.95), "ABORT_SHORT_FAILED")

        if spread.status in ("EXITING_SHORT", "EXITING_LONG"):
            is_short_exit = spread.status == "EXITING_SHORT"
            pending_oid = spread.exit_short_order_id if is_short_exit else spread.exit_long_order_id
            pending_side = "EXIT_SHORT" if is_short_exit else "EXIT_LONG"
            if pending_oid:
                st = self.order_manager.get_order_status(pending_oid) or {}
                st_str = str(st.get("status", "UNKNOWN")).upper()
                filled = int(st.get("filled_quantity") or 0)
                avg_px = float(st.get("average_price") or 0.0)
                if st_str not in TERMINAL_ORDER_STATUSES:
                    spread.unresolved_order_id = pending_oid
                    spread.unresolved_order_side = pending_side
                    res = self.reconcile_unresolved_spread(spread, kite=kite)
                    if res.unresolved or spread.status in ("CLOSED", "ABORTED", "OPEN"):
                        return res
                elif is_short_exit:
                    s_res = self._apply_short_exit_status(
                        spread,
                        pending_oid,
                        st_str,
                        filled,
                        avg_px,
                        already_recorded_qty=spread.unresolved_recorded_qty,
                        already_recorded_px=spread.unresolved_recorded_px,
                        fallback_px=current_short_ask or spread.last_short_ask or spread.short_entry_price,
                    )
                    if spread.status == "OPEN" and not spread.pending_exit_reason:
                        return s_res
                else:
                    l_res = self._apply_long_exit_status(
                        spread,
                        pending_oid,
                        st_str,
                        filled,
                        avg_px,
                        already_recorded_qty=spread.unresolved_recorded_qty,
                        already_recorded_px=spread.unresolved_recorded_px,
                        fallback_px=current_long_bid or spread.last_long_bid or spread.long_entry_price,
                        reason=spread.pending_exit_reason,
                    )
                    if l_res.success:
                        return l_res
            elif self.config.mode == "LIVE" and kite is not None:
                leg_tsym = spread.short_tsym if is_short_exit else spread.long_tsym
                expected_tx = "BUY" if is_short_exit else "SELL"
                ok_orders, o_msg = cancel_unconfirmed_working_orders(
                    self.order_manager, leg_tsym, expected_tx, self.config.product, kite, leg_tsym, "[HB-BEAR-EXEC]"
                )
                if not ok_orders:
                    self._mark_unresolved(spread, f"UNCONFIRMED_{pending_side}", pending_side)
                    return self._result(spread, False, "UNRESOLVED", o_msg, unresolved=True)
            return self.exit_bear_spread(
                spread,
                short_ask=current_short_ask or spread.last_short_ask or spread.short_entry_price,
                long_bid=current_long_bid or spread.last_long_bid or spread.long_entry_price,
                reason=spread.pending_exit_reason or "RECOVER_EXIT",
                kite=kite,
            )

        return self._result(spread, True, spread.status, "no spread recovery needed")
