"""Single-leg High-Beta short OTM Put order lifecycle executor."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from typing import Any, Callable, Dict, Optional, Tuple, Union
from zoneinfo import ZoneInfo

from kite.client import is_token_error
from strategy.broker_utils import compute_net_position_from_rows, reconcile_pre_exit_short
from strategy.hb_stock_seller.models import HbStockDeskState, HbStockSellerConfig, ShortPutPosition
from strategy.hb_stock_seller.order_ops import (
    TERMINAL_ORDER_STATUSES,
    apply_cumulative_exit_fill,
    await_order_terminal,
    cancel_unconfirmed_working_orders,
    extract_and_register_slice_exc,
    fetch_unconfirmed_positions_snapshot,
)
from strategy.protocols import OrderExecutionPort, clear_order_slices, set_order_lot_size
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.hb_stock_seller.executor")
_IST = ZoneInfo("Asia/Kolkata")

URGENT_EXIT_REASONS = frozenset({"PREM_SL", "PRE_EXPIRY", "EARNINGS_EXIT", "EARNINGS_PREEXIT", "EMA20_LOW_SL", "ABORT_ENTRY_FAILED"})


@dataclass(frozen=True)
class LegExecutionResult:
    """Structured result of entering, exiting, or recovering a short put position."""

    success: bool
    status: str  # OPEN | CLOSED | ABORTED | PARTIAL_RECOVERY | UNRESOLVED | ALREADY_FLAT | FAILED
    filled_qty: int = 0
    avg_price: float = 0.0
    message: str = ""
    unresolved: bool = False

    @property
    def ok(self) -> bool:
        return self.success

    @property
    def error(self) -> str:
        return "" if self.success else self.message


class HbStockExecutor:
    """Executes single-leg short OTM Put entries, exits, and crash/timeout recovery."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        store_or_config: Union[HbStockSellerConfig, JsonStateStore, None] = None,
        state_persist_fn: Optional[Callable[[], Any]] = None,
        fill_timeout_sec: float = 8.0,
        poll_sleep_sec: float = 0.5,
        product: str = "NRML",
        *,
        config: Optional[HbStockSellerConfig] = None,
    ) -> None:
        self.order_manager = order_manager
        resolved = config if config is not None else store_or_config
        if isinstance(resolved, JsonStateStore):
            self.store: Optional[JsonStateStore] = resolved
            self.config = HbStockSellerConfig(
                mode=str(getattr(order_manager, "mode", "PAPER")).upper(),
                product=str(getattr(order_manager, "product", product)).upper(),
            )
        elif isinstance(resolved, HbStockSellerConfig):
            self.store = None
            self.config = resolved
        else:
            self.store = None
            self.config = HbStockSellerConfig(
                mode=str(getattr(order_manager, "mode", "PAPER")).upper(),
                product=str(getattr(order_manager, "product", product)).upper(),
            )
        self.state_persist_fn = state_persist_fn
        self.fill_timeout_sec = fill_timeout_sec
        self.poll_sleep_sec = poll_sleep_sec
        self._unconfirmed_empty_polls: Dict[str, int] = {}

    def _persist(self, state: Optional[HbStockDeskState] = None) -> None:
        if callable(self.state_persist_fn):
            self.state_persist_fn()
        elif self.store is not None and state is not None:
            self.store.save(state.to_dict())

    def _eff_mode(self, state: Optional[HbStockDeskState] = None) -> str:
        if state is not None and state.mode:
            return str(state.mode).upper()
        return str(self.config.mode).upper()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(_IST).isoformat()

    def _mark_unresolved(
        self,
        pos: ShortPutPosition,
        order_id: str,
        side: str,
        recorded_qty: int = 0,
        recorded_px: float = 0.0,
        state: Optional[HbStockDeskState] = None,
    ) -> None:
        pos.unresolved_order_id = order_id
        pos.unresolved_order_side = side
        pos.unresolved_recorded_qty = recorded_qty
        pos.unresolved_recorded_px = recorded_px
        self._persist(state)

    def _clear_unresolved(self, pos: ShortPutPosition) -> None:
        pos.unresolved_order_id = ""
        pos.unresolved_order_side = ""
        pos.unresolved_recorded_qty = 0
        pos.unresolved_recorded_px = 0.0

    def enter_short_put(
        self,
        pos: ShortPutPosition,
        state_or_price: Union[HbStockDeskState, float, int, None] = None,
        bid_price: Optional[float] = None,
    ) -> LegExecutionResult:
        """Sell OTM monthly PE contract; supports `(pos, bid_price)` and `(pos, state, bid_price)`."""
        if isinstance(state_or_price, HbStockDeskState):
            state_or_price.positions[pos.underlying] = pos
            state: Optional[HbStockDeskState] = state_or_price
            price = float(bid_price or 0.0)
        else:
            state = None
            price = float(bid_price if bid_price is not None else (state_or_price or 0.0))

        set_order_lot_size(self.order_manager, pos.lot_size)
        pos.status = "ENTERING"
        pos.target_qty = max(pos.target_qty, pos.lots * pos.lot_size)
        self._persist(state)

        oid = ""
        try:
            res = self.order_manager.sell(
                symbol=pos.opt_tsym,
                quantity=pos.target_qty,
                price=price,
                order_type="LIMIT",
                buffer_pct=0.02,
                min_buffer_rs=0.25,
                product=self.config.product,
                tick_size=pos.tick_size,
            )
            oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, _, _ = extract_and_register_slice_exc(self.order_manager, exc)
            if is_token_error(exc):
                sentinel = placed_ids[0] if placed_ids else "UNCONFIRMED_ENTRY"
                pos.entry_order_id = sentinel
                self._mark_unresolved(pos, sentinel, "ENTRY", state=state)
                raise
            if placed_ids and not unconf:
                oid = placed_ids[0]
            elif unconf:
                pos.entry_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_ENTRY"
                self._mark_unresolved(pos, "UNCONFIRMED_ENTRY", "ENTRY", state=state)
                return LegExecutionResult(False, "UNRESOLVED", 0, 0.0, f"unconfirmed entry error: {exc}", unresolved=True)
            else:
                pos.status = "ABORTED"
                pos.exit_time = self._now_iso()
                self._persist(state)
                return LegExecutionResult(False, "ABORTED", 0, 0.0, f"entry rejected: {exc}")

        if not oid:
            pos.status = "ABORTED"
            pos.exit_time = self._now_iso()
            self._persist(state)
            return LegExecutionResult(False, "ABORTED", 0, 0.0, "empty entry order_id")

        pos.entry_order_id = oid
        self._persist(state)

        try:
            status_str, filled, avg_px = await_order_terminal(
                self.order_manager,
                oid,
                fallback_price=price,
                fill_timeout_sec=self.fill_timeout_sec,
                poll_sleep_sec=self.poll_sleep_sec,
                log_tag="[HB-STOCK-EXEC]",
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(pos, oid, "ENTRY", state=state)
                raise
            self._mark_unresolved(pos, oid, "ENTRY", state=state)
            return LegExecutionResult(False, "UNRESOLVED", pos.filled_qty, pos.entry_price, f"entry status error: {exc}", unresolved=True)

        return self._finalize_entry_fill(pos, oid, status_str, filled, avg_px, price, state=state)

    def _finalize_entry_fill(
        self,
        pos: ShortPutPosition,
        oid: str,
        status_str: str,
        filled: int,
        avg_px: float,
        fallback_px: float = 0.0,
        state: Optional[HbStockDeskState] = None,
    ) -> LegExecutionResult:
        eff_px = avg_px if avg_px > 0 else fallback_px
        if status_str in ("ERROR", "UNKNOWN"):
            self._mark_unresolved(
                pos,
                oid,
                "ENTRY",
                recorded_qty=pos.unresolved_recorded_qty,
                recorded_px=pos.unresolved_recorded_px,
                state=state,
            )
            return LegExecutionResult(False, "UNRESOLVED", pos.filled_qty, pos.entry_price, f"entry {oid} status {status_str}", unresolved=True)
        if status_str not in TERMINAL_ORDER_STATUSES:
            if filled > 0:
                pos.filled_qty = filled
                pos.entry_price = eff_px
            self._mark_unresolved(
                pos, oid, "ENTRY",
                recorded_qty=filled if filled > 0 else 0,
                recorded_px=eff_px if filled > 0 else 0.0,
                state=state,
            )
            return LegExecutionResult(False, "UNRESOLVED", filled, eff_px, f"entry {oid} still {status_str}", unresolved=True)

        clear_order_slices(self.order_manager, oid)
        self._clear_unresolved(pos)
        if filled > 0:
            pos.filled_qty = filled
            pos.entry_price = eff_px
            pos.lots = max(1, filled // max(1, pos.lot_size))
            pos.status = "OPEN"
            pos.entry_time = pos.entry_time or self._now_iso()
            self._persist(state)
            msg = "filled" if filled >= pos.target_qty else f"partial fill adopted filled={filled}/{pos.target_qty}"
            return LegExecutionResult(True, "COMPLETE", filled, pos.entry_price, msg)

        pos.filled_qty = 0
        pos.entry_price = 0.0
        pos.status = "ABORTED"
        pos.exit_time = pos.exit_time or self._now_iso()
        if state is not None:
            state.positions.pop(pos.underlying, None)
        self._persist(state)
        return LegExecutionResult(False, "ABORTED", 0, 0.0, f"0 filled ({status_str})")

    def _submit_buy_to_cover(
        self,
        pos: ShortPutPosition,
        qty: int,
        price: float,
        reason: str,
        order_type: str,
        state: Optional[HbStockDeskState] = None,
    ) -> LegExecutionResult:
        """Place one BUY_TO_COVER attempt, accumulate fills cumulatively, and handle errors."""
        set_order_lot_size(self.order_manager, pos.lot_size)
        oid = ""
        exc_applied = 0
        exc_applied_px = 0.0
        try:
            res = self.order_manager.buy_to_cover(
                symbol=pos.opt_tsym,
                quantity=qty,
                price=price,
                reason=reason,
                order_type=order_type,
                buffer_pct=0.04 if order_type == "LIMIT" else 0.0,
                min_buffer_rs=0.50 if order_type == "LIMIT" else 0.0,
                product=self.config.product,
                tick_size=pos.tick_size,
            )
            oid = str(res.get("order_id") or "") if isinstance(res, dict) else ""
        except Exception as exc:
            placed_ids, unconf, exc_filled, exc_avg = extract_and_register_slice_exc(self.order_manager, exc)
            if exc_filled > 0:
                applied = min(exc_filled, pos.filled_qty)
                new_tot, new_avg, new_delta = apply_cumulative_exit_fill(
                    pos.exit_filled_qty, pos.exit_price, applied, exc_avg, fallback_px=price
                )
                pos.exit_filled_qty = new_tot
                pos.exit_price = new_avg
                pos.filled_qty = max(0, pos.filled_qty - new_delta)
                exc_applied = new_delta
                exc_applied_px = exc_avg if exc_avg > 0 else price
            if is_token_error(exc):
                if placed_ids and unconf:
                    pos.exit_order_id = placed_ids[0]
                    sentinel = "UNCONFIRMED_EXIT"
                elif placed_ids:
                    pos.exit_order_id = placed_ids[0]
                    sentinel = placed_ids[0]
                else:
                    pos.exit_order_id = "UNCONFIRMED_EXIT"
                    sentinel = "UNCONFIRMED_EXIT"
                rec_q = exc_applied if (placed_ids and not unconf and exc_applied > 0) else 0
                rec_p = exc_applied_px if rec_q > 0 else 0.0
                self._mark_unresolved(pos, sentinel, "EXIT", recorded_qty=rec_q, recorded_px=rec_p, state=state)
                raise
            if placed_ids and not unconf:
                oid = placed_ids[0]
            elif unconf:
                pos.exit_order_id = placed_ids[0] if placed_ids else "UNCONFIRMED_EXIT"
                self._mark_unresolved(pos, "UNCONFIRMED_EXIT", "EXIT", state=state)
                return LegExecutionResult(False, "UNRESOLVED", pos.exit_filled_qty, pos.exit_price, f"unconfirmed exit error: {exc}", unresolved=True)
            else:
                if pos.filled_qty > 0:
                    pos.status = "OPEN"
                    pos.exit_order_id = ""
                self._persist(state)
                return LegExecutionResult(False, "FAILED", pos.exit_filled_qty, pos.exit_price, f"exit order rejected: {exc}")

        if not oid:
            pos.status = "OPEN"
            self._persist(state)
            return LegExecutionResult(False, "FAILED", pos.exit_filled_qty, pos.exit_price, "empty exit order_id")

        pos.exit_order_id = oid
        self._persist(state)

        try:
            status_str, filled, avg_px = await_order_terminal(
                self.order_manager,
                oid,
                fallback_price=price,
                fill_timeout_sec=self.fill_timeout_sec,
                poll_sleep_sec=self.poll_sleep_sec,
                log_tag="[HB-STOCK-EXEC]",
            )
        except Exception as exc:
            if is_token_error(exc):
                self._mark_unresolved(pos, oid, "EXIT", recorded_qty=exc_applied, recorded_px=exc_applied_px, state=state)
                raise
            self._mark_unresolved(pos, oid, "EXIT", recorded_qty=exc_applied, recorded_px=exc_applied_px, state=state)
            return LegExecutionResult(False, "UNRESOLVED", pos.exit_filled_qty, pos.exit_price, f"exit status error: {exc}", unresolved=True)

        return self._apply_exit_status(
            pos,
            oid,
            status_str,
            filled,
            avg_px,
            reason,
            already_recorded_qty=exc_applied,
            already_recorded_px=exc_applied_px,
            fallback_px=price,
            state=state,
        )

    def _apply_exit_status(
        self,
        pos: ShortPutPosition,
        oid: str,
        status_str: str,
        filled: int,
        avg_px: float,
        reason: str,
        already_recorded_qty: int = 0,
        already_recorded_px: float = 0.0,
        fallback_px: float = 0.0,
        state: Optional[HbStockDeskState] = None,
    ) -> LegExecutionResult:
        if status_str in ("ERROR", "UNKNOWN"):
            rec_q = already_recorded_qty if already_recorded_qty > 0 else pos.unresolved_recorded_qty
            rec_p = already_recorded_px if already_recorded_px > 0 else pos.unresolved_recorded_px
            self._mark_unresolved(pos, oid, "EXIT", recorded_qty=rec_q, recorded_px=rec_p, state=state)
            return LegExecutionResult(False, "UNRESOLVED", pos.exit_filled_qty, pos.exit_price, f"exit {oid} transient {status_str}", unresolved=True)

        if filled > 0 or (already_recorded_qty > 0):
            new_tot, new_avg, new_delta = apply_cumulative_exit_fill(
                pos.exit_filled_qty,
                pos.exit_price,
                filled,
                avg_px,
                already_recorded_qty=already_recorded_qty,
                already_recorded_px=already_recorded_px,
                fallback_px=fallback_px,
                remaining_open_qty=pos.filled_qty,
            )
            pos.exit_filled_qty = new_tot
            pos.exit_price = new_avg
            if new_delta > 0:
                pos.filled_qty = max(0, pos.filled_qty - new_delta)
        else:
            new_delta = 0

        if status_str not in TERMINAL_ORDER_STATUSES:
            rec_q = max(already_recorded_qty, filled)
            rec_p = avg_px if avg_px > 0 else (already_recorded_px if already_recorded_px > 0 else fallback_px)
            self._mark_unresolved(pos, oid, "EXIT", recorded_qty=rec_q, recorded_px=rec_p if rec_q > 0 else 0.0, state=state)
            return LegExecutionResult(False, "UNRESOLVED", pos.exit_filled_qty, pos.exit_price, f"exit {oid} still {status_str}", unresolved=True)

        clear_order_slices(self.order_manager, oid)
        self._clear_unresolved(pos)
        if pos.filled_qty <= 0:
            pos.filled_qty = 0
            pos.status = "CLOSED"
            pos.exit_time = pos.exit_time or self._now_iso()
            pos.pending_exit_reason = reason or pos.pending_exit_reason
            self._persist(state)
            return LegExecutionResult(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, f"closed ({reason})")

        # Remaining open short qty stays in pos.filled_qty; clear exit_order_id for next retry
        pos.status = "OPEN"
        pos.exit_order_id = ""
        if pos.pending_exit_reason and pos.pending_exit_reason not in URGENT_EXIT_REASONS:
            pos.pending_exit_reason = ""
        self._persist(state)
        return LegExecutionResult(
            False,
            "PARTIAL" if (new_delta > 0 or filled > 0) else "FAILED",
            pos.exit_filled_qty,
            pos.exit_price,
            f"exit remaining {pos.filled_qty} ({status_str})",
        )

    def exit_short_put(
        self,
        pos: ShortPutPosition,
        state_or_ask: Union[HbStockDeskState, float, int, None] = None,
        price_or_reason: Union[float, int, str, None] = None,
        reason_or_kite: Any = None,
        kite: Any = None,
        *,
        ask_price: Optional[float] = None,
        reason: Optional[str] = None,
    ) -> LegExecutionResult:
        """Close short Put; supports `(pos, ask, reason, kite)` and `(pos, state, ask, reason, kite)`."""
        if isinstance(state_or_ask, HbStockDeskState):
            state: Optional[HbStockDeskState] = state_or_ask
            eff_ask = float(ask_price if ask_price is not None else (price_or_reason or 0.0))
            eff_reason = str(reason if reason is not None else (reason_or_kite or ""))
            live_kite = kite
        else:
            state = None
            eff_ask = float(ask_price if ask_price is not None else (state_or_ask or 0.0))
            eff_reason = str(reason if reason is not None else (price_or_reason or ""))
            live_kite = reason_or_kite if reason_or_kite is not None else kite

        remaining = max(0, pos.filled_qty)
        if remaining <= 0:
            pos.filled_qty = 0
            pos.status = "CLOSED"
            pos.exit_time = pos.exit_time or self._now_iso()
            pos.pending_exit_reason = eff_reason or pos.pending_exit_reason
            self._persist(state)
            return LegExecutionResult(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, "already fully exited")

        if self._eff_mode(state) == "LIVE" and live_kite is not None:
            already_flat, adj_qty = reconcile_pre_exit_short(live_kite, pos.opt_tsym, remaining)
            if already_flat:
                pos.filled_qty = 0
                pos.status = "CLOSED"
                pos.exit_time = pos.exit_time or self._now_iso()
                pos.pending_exit_reason = eff_reason or pos.pending_exit_reason
                self._persist(state)
                return LegExecutionResult(True, "ALREADY_FLAT", 0, 0.0, "broker already flat before exit")
            if adj_qty != remaining:
                remaining = adj_qty
                pos.filled_qty = adj_qty

        pos.status = "EXITING"
        pos.pending_exit_reason = eff_reason
        self._persist(state)

        ref_px = eff_ask if eff_ask > 0 else (pos.last_opt_ltp or pos.entry_price or 1.0)
        res = self._submit_buy_to_cover(pos, remaining, ref_px, eff_reason, order_type="LIMIT" if eff_ask > 0 else "MARKET", state=state)
        if res.success or res.unresolved:
            return res

        rem_after = max(0, pos.filled_qty)
        if rem_after > 0 and eff_reason in URGENT_EXIT_REASONS:
            pos.status = "EXITING"
            pos.pending_exit_reason = eff_reason
            self._persist(state)
            logger.warning(
                "[HB-STOCK-EXEC] Escalating %s urgent exit (%s) remaining %d qty to MARKET.",
                pos.underlying, eff_reason, rem_after,
            )
            return self._submit_buy_to_cover(pos, rem_after, ref_px, eff_reason, order_type="MARKET", state=state)
        return res

    def _reconcile_unconfirmed(
        self,
        pos: ShortPutPosition,
        side: str,
        kite: Any,
        state: Optional[HbStockDeskState] = None,
    ) -> LegExecutionResult:
        expected_tx = "SELL" if side == "ENTRY" else "BUY"
        ok_orders, order_msg = cancel_unconfirmed_working_orders(
            self.order_manager, pos.opt_tsym, expected_tx, self.config.product, kite, pos.opt_tsym, "[HB-STOCK-EXEC]"
        )
        if not ok_orders:
            return LegExecutionResult(False, "UNRESOLVED", pos.exit_filled_qty if side == "EXIT" else pos.filled_qty, 0.0, order_msg, unresolved=True)

        ok_pos, pos_msg, net_rows = fetch_unconfirmed_positions_snapshot(
            kite, self._unconfirmed_empty_polls, f"PUT:{pos.underlying}:{pos.opt_tsym}", pos.opt_tsym
        )
        if not ok_pos or net_rows is None:
            return LegExecutionResult(False, "UNRESOLVED", pos.exit_filled_qty if side == "EXIT" else pos.filled_qty, 0.0, pos_msg, unresolved=True)

        net_short_qty, net_sell_px = compute_net_position_from_rows(net_rows, pos.opt_tsym, side="SHORT")
        self._clear_unresolved(pos)
        if side == "ENTRY":
            if pos.entry_order_id and pos.entry_order_id != "UNCONFIRMED_ENTRY":
                clear_order_slices(self.order_manager, pos.entry_order_id)
            if net_short_qty > 0:
                pos.filled_qty = net_short_qty
                pos.entry_price = net_sell_px or pos.entry_price
                pos.lots = max(1, net_short_qty // max(1, pos.lot_size))
                pos.status = "OPEN"
                pos.entry_time = pos.entry_time or self._now_iso()
                self._persist(state)
                return LegExecutionResult(True, "COMPLETE", net_short_qty, pos.entry_price, "unconfirmed entry adopted from positions")
            pos.filled_qty = 0
            pos.status = "ABORTED"
            pos.exit_time = self._now_iso()
            if state is not None:
                state.positions.pop(pos.underlying, None)
            self._persist(state)
            return LegExecutionResult(False, "ABORTED", 0, 0.0, "unconfirmed entry not on broker; aborted")

        # EXIT reconciliation: incorporate any slice order fill prices if recorded cleanly
        if pos.exit_order_id and pos.exit_order_id != "UNCONFIRMED_EXIT":
            st_prev = self.order_manager.get_order_status(pos.exit_order_id) or {}
            clear_order_slices(self.order_manager, pos.exit_order_id)
            prev_filled = int(st_prev.get("filled_quantity") or 0)
            prev_avg = float(st_prev.get("average_price") or 0.0)
        else:
            prev_filled, prev_avg = 0, 0.0

        delta_closed = max(0, pos.filled_qty - net_short_qty)
        if delta_closed > 0:
            est_px = prev_avg if (prev_avg > 0 and prev_filled >= delta_closed) else (pos.last_opt_ltp or pos.entry_price)
            new_tot, new_avg, _ = apply_cumulative_exit_fill(
                pos.exit_filled_qty, pos.exit_price, delta_closed, est_px
            )
            pos.exit_filled_qty = new_tot
            pos.exit_price = new_avg
        pos.filled_qty = net_short_qty
        if net_short_qty == 0:
            pos.exit_order_id = ""
            pos.status = "CLOSED"
            pos.exit_time = pos.exit_time or self._now_iso()
            self._persist(state)
            return LegExecutionResult(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, "unconfirmed exit flat on broker")

        pos.status = "OPEN"
        pos.exit_order_id = ""
        if pos.pending_exit_reason and pos.pending_exit_reason not in URGENT_EXIT_REASONS:
            pos.pending_exit_reason = ""
        self._persist(state)
        return LegExecutionResult(False, "PARTIAL", pos.exit_filled_qty, pos.exit_price, f"unconfirmed exit left {net_short_qty} short")

    def reconcile_unresolved_order(
        self,
        pos: ShortPutPosition,
        kite: Any = None,
        state: Optional[HbStockDeskState] = None,
    ) -> LegExecutionResult:
        """Resolve an UNCONFIRMED sentinel or non-terminal order before any retry."""
        oid = pos.unresolved_order_id
        side = pos.unresolved_order_side
        if not oid:
            return LegExecutionResult(True, pos.status, pos.filled_qty, pos.entry_price, "no unresolved order")
        if not side:
            if "ENTRY" in oid or pos.status == "ENTERING":
                side = "ENTRY"
            elif "EXIT" in oid or pos.status == "EXITING":
                side = "EXIT"
            else:
                return LegExecutionResult(True, pos.status, pos.filled_qty, pos.entry_price, "no unresolved side")

        if oid in ("UNCONFIRMED_ENTRY", "UNCONFIRMED_EXIT"):
            return self._reconcile_unconfirmed(pos, side, kite, state=state)

        st = self.order_manager.get_order_status(oid) or {}
        status_str = str(st.get("status", "UNKNOWN")).upper()
        if status_str not in TERMINAL_ORDER_STATUSES:
            try:
                self.order_manager.cancel_order(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[HB-STOCK-EXEC] Cancel failed during resolve of %s: %s", oid, exc)
            st = self.order_manager.get_order_status(oid) or st
            status_str = str(st.get("status", "UNKNOWN")).upper()

        filled = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)
        if side == "ENTRY":
            return self._finalize_entry_fill(pos, oid, status_str, filled, avg_px, fallback_px=pos.entry_price, state=state)
        return self._apply_exit_status(
            pos,
            oid,
            status_str,
            filled,
            avg_px,
            reason=pos.pending_exit_reason or "RESOLVED_EXIT",
            already_recorded_qty=pos.unresolved_recorded_qty,
            already_recorded_px=pos.unresolved_recorded_px,
            fallback_px=pos.last_opt_ltp or pos.entry_price,
            state=state,
        )

    def reconcile_unresolved(
        self,
        pos: ShortPutPosition,
        state: Optional[HbStockDeskState] = None,
        kite: Any = None,
    ) -> Tuple[bool, str]:
        """Legacy tuple wrapper resolving unresolved order status and returning ``(resolved, msg)``."""
        res = self.reconcile_unresolved_order(pos, kite=kite, state=state)
        return (not res.unresolved), res.message

    def recover_interrupted_order(
        self,
        pos: ShortPutPosition,
        state: Optional[HbStockDeskState] = None,
        kite: Any = None,
        current_ask: float = 0.0,
    ) -> Tuple[bool, str]:
        """Legacy tuple wrapper recovering interrupted ENTERING/EXITING state across restarts."""
        res = self.recover_interrupted_position(pos, current_ask=current_ask, kite=kite, state=state)
        return (not res.unresolved), res.message

    def recover_interrupted_position(
        self,
        pos: ShortPutPosition,
        current_ask: float = 0.0,
        kite: Any = None,
        state: Optional[HbStockDeskState] = None,
    ) -> LegExecutionResult:
        """Recover a short Put position interrupted in ENTERING/EXITING state across restarts."""
        if pos.unresolved_order_id:
            res = self.reconcile_unresolved_order(pos, kite=kite, state=state)
            if res.unresolved or pos.status in ("OPEN", "CLOSED", "ABORTED"):
                return res

        if pos.status == "ENTERING":
            if pos.entry_order_id:
                pos.unresolved_order_id = pos.entry_order_id
                pos.unresolved_order_side = "ENTRY"
                res = self.reconcile_unresolved_order(pos, kite=kite, state=state)
                if res.unresolved or pos.status in ("OPEN", "ABORTED"):
                    return res
            elif pos.filled_qty == 0 and self._eff_mode(state) == "LIVE" and kite is not None:
                pos.unresolved_order_id = "UNCONFIRMED_ENTRY"
                pos.unresolved_order_side = "ENTRY"
                return self.reconcile_unresolved_order(pos, kite=kite, state=state)
            if pos.filled_qty > 0:
                pos.status = "OPEN"
                pos.entry_time = pos.entry_time or self._now_iso()
                self._persist(state)
                return LegExecutionResult(True, "COMPLETE", pos.filled_qty, pos.entry_price, "recovered ENTERING with fill")
            pos.status = "ABORTED"
            pos.exit_time = self._now_iso()
            if state is not None:
                state.positions.pop(pos.underlying, None)
            self._persist(state)
            return LegExecutionResult(False, "ABORTED", 0, 0.0, "aborted interrupted ENTERING")

        if pos.status == "EXITING":
            if pos.exit_order_id:
                st = self.order_manager.get_order_status(pos.exit_order_id) or {}
                if str(st.get("status", "UNKNOWN")).upper() not in TERMINAL_ORDER_STATUSES:
                    pos.unresolved_order_id = pos.exit_order_id
                    pos.unresolved_order_side = "EXIT"
                    res = self.reconcile_unresolved_order(pos, kite=kite, state=state)
                    if res.unresolved or pos.status == "CLOSED":
                        return res
                else:
                    filled = int(st.get("filled_quantity") or 0)
                    avg_px = float(st.get("average_price") or 0.0)
                    res = self._apply_exit_status(
                        pos,
                        pos.exit_order_id,
                        str(st.get("status", "COMPLETE")).upper(),
                        filled,
                        avg_px,
                        reason=pos.pending_exit_reason or "RECOVER_EXIT",
                        already_recorded_qty=pos.unresolved_recorded_qty,
                        already_recorded_px=pos.unresolved_recorded_px,
                        fallback_px=pos.last_opt_ltp or pos.entry_price,
                        state=state,
                    )
                    if pos.status == "CLOSED" or res.unresolved:
                        return res
            # No exit order in flight: cancel any unconfirmed working BUY orders first, then reconcile broker positions
            if not pos.exit_order_id and self._eff_mode(state) == "LIVE" and kite is not None and pos.filled_qty > 0:
                ok_orders, order_msg = cancel_unconfirmed_working_orders(
                    self.order_manager, pos.opt_tsym, "BUY", self.config.product, kite, pos.opt_tsym, "[HB-STOCK-EXEC]"
                )
                if not ok_orders:
                    self._mark_unresolved(pos, "UNCONFIRMED_EXIT", "EXIT", state=state)
                    return LegExecutionResult(False, "UNRESOLVED", pos.exit_filled_qty, pos.exit_price, order_msg, unresolved=True)
            if self._eff_mode(state) == "LIVE" and kite is not None and pos.filled_qty > 0:
                already_flat, adj_qty = reconcile_pre_exit_short(kite, pos.opt_tsym, pos.filled_qty)
                if already_flat:
                    rem = pos.filled_qty
                    est_px = pos.exit_price or pos.last_opt_ltp or pos.entry_price
                    if rem > 0:
                        new_tot, new_avg, _ = apply_cumulative_exit_fill(
                            pos.exit_filled_qty, pos.exit_price, rem, est_px
                        )
                        pos.exit_filled_qty = new_tot
                        pos.exit_price = new_avg
                    pos.filled_qty = 0
                    pos.status = "CLOSED"
                    pos.exit_time = pos.exit_time or self._now_iso()
                    self._persist(state)
                    return LegExecutionResult(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, "broker flat on recover")
                if adj_qty < pos.filled_qty:
                    delta_ext = pos.filled_qty - adj_qty
                    est_px = pos.last_opt_ltp or pos.entry_price
                    new_tot, new_avg, _ = apply_cumulative_exit_fill(
                        pos.exit_filled_qty, pos.exit_price, delta_ext, est_px
                    )
                    pos.exit_filled_qty = new_tot
                    pos.exit_price = new_avg
                pos.filled_qty = adj_qty
            if pos.filled_qty <= 0:
                pos.filled_qty = 0
                pos.status = "CLOSED"
                pos.exit_time = pos.exit_time or self._now_iso()
                self._persist(state)
                return LegExecutionResult(True, "COMPLETE", pos.exit_filled_qty, pos.exit_price, "recovered EXITING complete")
            pos.status = "OPEN"
            self._persist(state)
            return LegExecutionResult(True, "OPEN", pos.filled_qty, pos.entry_price, "recovered interrupted EXITING to OPEN")

        return LegExecutionResult(True, pos.status, pos.filled_qty, pos.entry_price, "no recovery needed")


# Backward-compat alias
HbPutExecutor = HbStockExecutor
