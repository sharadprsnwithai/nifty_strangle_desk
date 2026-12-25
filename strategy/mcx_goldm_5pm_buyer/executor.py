"""Execution engine for single-leg MCX GOLDM option entries, resting TP, and guarded exits."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
import time as time_mod
from typing import Any, Dict, Optional, Tuple

from kite.client import is_token_error
from strategy.broker_utils import reconcile_pre_exit_long
from strategy.mcx_goldm_5pm_buyer.models import Mcx5pmPositionState
from strategy.mcx_goldm_5pm_buyer.signals import Mcx5pmCandidate, ceil_to_tick, floor_to_tick
from strategy.mcx_spreads.specs import McxSpreadInstrumentSpec, compute_mcx_spread_leg_charges
from strategy.protocols import OrderExecutionPort, PositionBook, clear_order_slices, set_order_lot_size
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_goldm_5pm_buyer.executor")

_TERMINAL_STATUSES = frozenset({"COMPLETE", "REJECTED", "CANCELLED"})


@dataclass(frozen=True)
class Mcx5pmExecutionResult:
    """Result summary for an entry or exit execution attempt."""

    ok: bool
    fill_price: float
    filled_qty: int
    order_id: str
    tp_order_id: str = ""
    error: str = ""
    tp_filled_during_cancel: bool = False
    partial_fill: bool = False
    already_flat_externally: bool = False


class Mcx5pmExecutor:
    """Handles NRML option BUY entry, resting LIVE TP SELL, cancel-before-exit, and recovery."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        spec: McxSpreadInstrumentSpec,
        state_store: JsonStateStore,
        product: str = "NRML",
        terminal_timeout_sec: float = 10.0,
        poll_sleep_sec: float = 0.25,
    ) -> None:
        self.order_manager = order_manager
        self.spec = spec
        self.state_store = state_store
        self.product = product
        self.terminal_timeout_sec = terminal_timeout_sec
        self.poll_sleep_sec = poll_sleep_sec
        # MCX option orders use quantity = lots (order manager must not split into NIFTY slices).
        set_order_lot_size(self.order_manager, 1)

    def _is_live(self) -> bool:
        return str(getattr(self.order_manager, "mode", "PAPER")).upper() == "LIVE"

    def _compute_entry_charges(self, fill_price: float, filled_qty: int) -> float:
        return round(
            compute_mcx_spread_leg_charges("BUY", fill_price, self.spec.contract_multiplier, filled_qty)["total"],
            2,
        )

    def _apply_exit_fill(
        self,
        state: Mcx5pmPositionState,
        filled: int,
        fill_price: float,
    ) -> int:
        effective_filled = min(filled, state.filled_qty) if (filled > 0 and state.filled_qty > 0) else max(0, filled)
        if effective_filled > 0:
            state.filled_qty = max(0, state.filled_qty - effective_filled)
            self.accumulate_exit_fill(state, effective_filled, fill_price)
        return effective_filled

    def _await_order_terminal(
        self,
        order_res: Dict[str, Any],
        fallback_price: float,
    ) -> Tuple[str, int, float]:
        oid = str((order_res or {}).get("order_id", ""))
        status = str((order_res or {}).get("status", "")).upper()
        filled = int((order_res or {}).get("filled_quantity", 0) or 0)
        avg_px = float((order_res or {}).get("average_price", 0.0) or 0.0)

        if status in _TERMINAL_STATUSES or not oid or not self._is_live():
            return status, filled, (avg_px if avg_px > 0 else fallback_price)

        deadline = time_mod.monotonic() + self.terminal_timeout_sec
        while status not in _TERMINAL_STATUSES and time_mod.monotonic() < deadline:
            time_mod.sleep(self.poll_sleep_sec)
            try:
                st = self.order_manager.get_order_status(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[MCX-5PM-EXEC] get_order_status(%s) error: %s", oid, exc)
                continue
            status = str((st or {}).get("status", status)).upper()
            filled = int((st or {}).get("filled_quantity", filled) or filled)
            polled_px = float((st or {}).get("average_price", 0.0) or 0.0)
            if polled_px > 0:
                avg_px = polled_px
        return status, filled, (avg_px if avg_px > 0 else fallback_price)

    def accumulate_exit_fill(
        self,
        state: Mcx5pmPositionState,
        new_filled_qty: int,
        new_fill_price: float,
    ) -> None:
        """Compute quantity-weighted exit fill price across partial exits and TP fills."""
        if new_filled_qty <= 0 or new_fill_price <= 0.0:
            return
        prev_q = state.exit_filled_qty
        total_q = prev_q + new_filled_qty
        state.exit_price = round((state.exit_price * prev_q + new_fill_price * new_filled_qty) / total_q, 4)
        state.exit_filled_qty = total_q

    def place_tp_order(self, state: Mcx5pmPositionState) -> Optional[str]:
        """Place resting LIVE SELL LIMIT take-profit order at state.tp_price (buffer_pct=0)."""
        if not self._is_live() or state.tp_price <= 0.0 or state.filled_qty <= 0 or state.tp_order_id:
            return state.tp_order_id or None
        set_order_lot_size(self.order_manager, 1)
        res = self.order_manager.sell(
            symbol=state.opt_tsym,
            quantity=state.filled_qty,
            price=state.tp_price,
            order_type="LIMIT",
            product=self.product,
            tick_size=self.spec.tick_size,
            buffer_pct=0.0,
            rollback_on_slice_error=False,
        )
        tp_oid = str((res or {}).get("order_id", ""))
        state.tp_order_id = tp_oid
        self.state_store.save(state.to_dict())
        return tp_oid or None

    def reconcile_unresolved_order(self, state: Mcx5pmPositionState) -> Tuple[bool, str]:
        """Reconcile any persisted in-flight order before submitting a new entry/exit order."""
        oid = state.unresolved_order_id
        side = state.unresolved_order_side
        if not oid:
            return True, ""

        try:
            st = self.order_manager.get_order_status(oid)
        except Exception as exc:
            if is_token_error(exc):
                raise
            return False, f"Failed polling unresolved order {oid} ({side}): {exc}"

        status_str = str((st or {}).get("status", "")).upper()
        filled = int((st or {}).get("filled_quantity", 0) or 0)
        avg_px = float((st or {}).get("average_price", 0.0) or 0.0)
        if status_str not in _TERMINAL_STATUSES:
            return False, f"Order {oid} ({side}) still {status_str or 'PENDING'} (filled={filled})"

        if side == "ENTRY":
            state.filled_qty = max(state.filled_qty, filled)
            if avg_px > 0:
                state.entry_price = avg_px
            if state.filled_qty > 0:
                state.status = "OPEN"
                state.entry_charges = self._compute_entry_charges(state.entry_price, state.filled_qty)
            else:
                state.reset_active_leg()
        elif side in ("EXIT", "TP_RESTING"):
            if filled > 0:
                self._apply_exit_fill(state, filled, avg_px or state.tp_price)
            if side == "TP_RESTING":
                state.tp_order_id = ""
            if state.filled_qty > 0:
                state.status = "OPEN"
            else:
                clear_order_slices(self.order_manager, state.opt_tsym)

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        self.state_store.save(state.to_dict())
        return True, ""

    def enter_long(
        self,
        state: Mcx5pmPositionState,
        candidate: Mcx5pmCandidate,
        lots: int,
        tp_pct: float,
        option_sl_pct: float,
        now_ist: datetime,
        entry_buffer_pct: float = 0.015,
    ) -> Mcx5pmExecutionResult:
        """Buy candidate MCX option (NRML, quantity=lots) and place resting LIVE TP."""
        resolved, err = self.reconcile_unresolved_order(state)
        if not resolved:
            return Mcx5pmExecutionResult(False, 0.0, 0, "", error=err)

        set_order_lot_size(self.order_manager, 1)
        state.status = "ENTERING"
        state.symbol = self.spec.name
        state.contract_multiplier = self.spec.contract_multiplier
        state.direction = candidate.direction
        state.opt_type = candidate.opt_type
        state.opt_tsym = candidate.opt_tsym
        state.opt_strike = candidate.opt_strike
        state.opt_expiry = candidate.opt_expiry.isoformat()
        state.fut_symbol = candidate.fut_symbol
        state.entry_bar_dt = candidate.signal_bar_close_dt.isoformat()
        state.last_eval_bar_dt = candidate.signal_bar_close_dt.isoformat()
        self.state_store.save(state.to_dict())

        oid = ""
        try:
            res = self.order_manager.buy(
                symbol=candidate.opt_tsym,
                quantity=lots,
                price=candidate.opt_ask,
                reason=f"MCX_5PM_{candidate.opt_type}",
                order_type="LIMIT",
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=entry_buffer_pct,
            )
            oid = str((res or {}).get("order_id", ""))
            state.entry_order_id = oid
            status, filled, fill_px = self._await_order_terminal(res, candidate.opt_ask)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[MCX-5PM-EXEC] Entry buy failed for %s: %s", candidate.opt_tsym, exc)
            state.reset_active_leg()
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(False, 0.0, 0, oid, error=str(exc))

        if status not in _TERMINAL_STATUSES:
            state.unresolved_order_id = oid
            state.unresolved_order_side = "ENTRY"
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(False, fill_px, filled, oid, error=f"Entry unresolved ({status})")

        if filled <= 0:
            state.reset_active_leg()
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(False, fill_px, 0, oid, error=f"Entry {status} with 0 filled")

        state.status = "OPEN"
        state.filled_qty = filled
        state.entry_price = fill_px
        state.entry_time = now_ist.isoformat()
        state.entry_charges = self._compute_entry_charges(fill_px, filled)
        state.tp_price = ceil_to_tick(fill_px * (1.0 + tp_pct), self.spec.tick_size)
        state.sl_price = (
            floor_to_tick(fill_px * (1.0 - option_sl_pct), self.spec.tick_size) if option_sl_pct > 0 else 0.0
        )
        self.state_store.save(state.to_dict())

        tp_oid = ""
        try:
            tp_oid = self.place_tp_order(state) or ""
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning(
                "[MCX-5PM-EXEC] Resting TP placement failed for %s @ %.2f (%s); will monitor via quotes.",
                state.opt_tsym,
                state.tp_price,
                exc,
            )

        return Mcx5pmExecutionResult(
            ok=True,
            fill_price=fill_px,
            filled_qty=filled,
            order_id=oid,
            tp_order_id=tp_oid,
            partial_fill=(filled < lots),
        )

    def cancel_resting_tp_before_exit(
        self,
        state: Mcx5pmPositionState,
        fallback_bid: float,
    ) -> Tuple[bool, int, float]:
        """Cancel resting LIVE TP order and reconcile fills before any manual exit SELL.

        Returns (already_flat_or_deferred, tp_filled_qty, tp_fill_price).
        """
        if not self._is_live() or not state.tp_order_id:
            return False, 0, 0.0

        tp_oid = state.tp_order_id
        try:
            self.order_manager.cancel_order(tp_oid)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[MCX-5PM-EXEC] cancel_order(%s) notice: %s; re-reading status.", tp_oid, exc)

        status, filled, avg_px = self._await_order_terminal(
            {"order_id": tp_oid, "status": "OPEN"},
            state.tp_price or fallback_bid,
        )
        if status not in _TERMINAL_STATUSES:
            state.unresolved_order_id = tp_oid
            state.unresolved_order_side = "TP_RESTING"
            self.state_store.save(state.to_dict())
            return True, filled, avg_px

        effective_filled = self._apply_exit_fill(state, filled, avg_px)
        state.tp_order_id = ""
        self.state_store.save(state.to_dict())
        if state.filled_qty == 0:
            clear_order_slices(self.order_manager, state.opt_tsym)
        return state.filled_qty == 0, effective_filled, avg_px

    def exit_long(
        self,
        state: Mcx5pmPositionState,
        bid_price: float,
        reason: str,
        exit_buffer_pct: float = 0.02,
    ) -> Mcx5pmExecutionResult:
        """Exit remaining long option quantity after cancelling any resting TP order."""
        resolved, err = self.reconcile_unresolved_order(state)
        if not resolved:
            return Mcx5pmExecutionResult(False, state.exit_price, state.exit_filled_qty, state.exit_order_id, error=err)

        flat_or_deferred, tp_qty, tp_px = self.cancel_resting_tp_before_exit(state, bid_price)
        if state.unresolved_order_id:
            return Mcx5pmExecutionResult(
                False,
                state.exit_price,
                state.exit_filled_qty,
                state.unresolved_order_id,
                error=f"Resting TP {state.unresolved_order_id} unresolved after cancel",
            )
        if flat_or_deferred and state.filled_qty == 0:
            return Mcx5pmExecutionResult(
                ok=True,
                fill_price=state.exit_price or tp_px,
                filled_qty=state.exit_filled_qty or tp_qty,
                order_id=state.exit_order_id,
                tp_filled_during_cancel=True,
            )

        if state.filled_qty > 0 and self._is_live():
            kite = getattr(self.order_manager, "kite", None)
            if isinstance(kite, PositionBook):
                already_flat, remaining = reconcile_pre_exit_long(
                    kite, state.opt_tsym, state.filled_qty, label="MCX-5PM"
                )
                if already_flat:
                    remaining = 0
                if remaining != state.filled_qty:
                    state.filled_qty = remaining
                    self.state_store.save(state.to_dict())

        if state.filled_qty <= 0:
            clear_order_slices(self.order_manager, state.opt_tsym)
            already_flat = state.exit_filled_qty == 0
            return Mcx5pmExecutionResult(
                True,
                state.exit_price,
                state.exit_filled_qty,
                state.exit_order_id,
                already_flat_externally=already_flat,
            )

        set_order_lot_size(self.order_manager, 1)
        state.status = "EXITING"
        self.state_store.save(state.to_dict())
        qty_to_sell = state.filled_qty
        exit_oid = state.exit_order_id
        try:
            logger.info(
                "[%s] Submitting exit SELL (%s): %s x %d @ %.2f",
                getattr(self.order_manager, "mode", "PAPER"),
                reason,
                state.opt_tsym,
                qty_to_sell,
                bid_price,
            )
            res = self.order_manager.sell(
                symbol=state.opt_tsym,
                quantity=qty_to_sell,
                price=bid_price,
                order_type="LIMIT",
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=exit_buffer_pct,
                rollback_on_slice_error=False,
            )
            exit_oid = str((res or {}).get("order_id", ""))
            state.exit_order_id = exit_oid
            status, filled, fill_px = self._await_order_terminal(res, bid_price)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[MCX-5PM-EXEC] Exit sell failed (%s, %s): %s", reason, state.opt_tsym, exc)
            state.status = "OPEN"
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(False, state.exit_price, state.exit_filled_qty, exit_oid, error=str(exc))

        if status not in _TERMINAL_STATUSES:
            state.unresolved_order_id = exit_oid
            state.unresolved_order_side = "EXIT"
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(
                False, state.exit_price, state.exit_filled_qty, exit_oid, error=f"Exit unresolved ({status})"
            )

        self._apply_exit_fill(state, filled, fill_px)

        if state.filled_qty == 0:
            clear_order_slices(self.order_manager, state.opt_tsym)
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(True, state.exit_price, state.exit_filled_qty, exit_oid)

        state.status = "OPEN"
        self.state_store.save(state.to_dict())
        return Mcx5pmExecutionResult(
            False,
            state.exit_price,
            state.exit_filled_qty,
            exit_oid,
            error=f"Exit incomplete ({status}, remaining={state.filled_qty})",
        )
