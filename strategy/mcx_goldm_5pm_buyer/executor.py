"""Execution engine for single-leg MCX GOLDM option entries, resting TP, and guarded exits."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
import time as time_mod
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from kite.client import is_token_error
from strategy.broker_utils import reconcile_pre_exit_long, strip_exchange_prefix
from strategy.mcx_goldm_5pm_buyer.models import Mcx5pmPositionState
from strategy.mcx_goldm_5pm_buyer.signals import IST, Mcx5pmCandidate, ceil_to_tick, floor_to_tick
from strategy.mcx_spreads.specs import McxSpreadInstrumentSpec, compute_mcx_spread_leg_charges
from strategy.protocols import (
    OrderExecutionPort,
    PositionBook,
    clear_order_slices,
    register_order_slices,
    set_order_lot_size,
)
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_goldm_5pm_buyer.executor")

_TERMINAL_STATUSES = frozenset({"COMPLETE", "REJECTED", "CANCELLED"})


def sum_mcx_broker_long(
    net_rows: Sequence[Dict[str, Any]],
    bare_tsym: str,
    allow_empty_exchange: bool = False,
) -> Tuple[int, float]:
    """Sum MCX net quantity for bare_tsym and return (net_qty, positive_row_weighted_avg_price)."""
    bare_upper = strip_exchange_prefix(bare_tsym).upper()
    net_qty = 0
    pos_qty = 0
    pos_val = 0.0
    for row in net_rows:
        if not isinstance(row, dict):
            continue
        exch = str(row.get("exchange", "") or "").upper()
        if exch != "MCX" and not (allow_empty_exchange and not exch):
            continue
        if strip_exchange_prefix(str(row.get("tradingsymbol", "") or "")).upper() != bare_upper:
            continue
        qty = int(row.get("quantity", 0) or 0)
        net_qty += qty
        if qty > 0:
            pos_qty += qty
            pos_val += qty * float(row.get("average_price", 0.0) or 0.0)
    avg_px = (pos_val / pos_qty) if pos_qty > 0 else 0.0
    return net_qty, avg_px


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

    def apply_exit_fill(
        self,
        state: Mcx5pmPositionState,
        filled: int,
        fill_price: float,
    ) -> int:
        """Apply validated exit fill quantity/price without double-counting or corrupting 0-price fills."""
        if filled <= 0 or fill_price <= 0.0:
            return 0
        if state.filled_qty <= 0 and state.exit_filled_qty > 0:
            return 0
        effective_filled = min(filled, state.filled_qty) if state.filled_qty > 0 else filled
        if effective_filled > 0:
            state.filled_qty = max(0, state.filled_qty - effective_filled)
            self.accumulate_exit_fill(state, effective_filled, fill_price)
        return effective_filled

    def _apply_exit_fill(
        self,
        state: Mcx5pmPositionState,
        filled: int,
        fill_price: float,
    ) -> int:
        return self.apply_exit_fill(state, filled, fill_price)

    @staticmethod
    def record_retired_order_ids(state: Mcx5pmPositionState, *order_ids: str) -> None:
        """Record non-active order IDs on state.extra so slice cleanup never leaks retired orders."""
        raw = state.extra.get("_retired_order_ids")
        retired: List[str] = [str(x) for x in raw if x] if isinstance(raw, list) else []
        for oid in order_ids:
            if oid and oid not in retired:
                retired.append(oid)
        if retired:
            state.extra["_retired_order_ids"] = retired

    @staticmethod
    def _record_retired_order_ids(state: Mcx5pmPositionState, *order_ids: str) -> None:
        Mcx5pmExecutor.record_retired_order_ids(state, *order_ids)

    def clear_state_order_slices(self, state: Mcx5pmPositionState, *extra_order_ids: str) -> None:
        """Clear all tracked and retired slice mappings from OrderManager."""
        raw_retired = state.extra.pop("_retired_order_ids", None)
        retired = [str(x) for x in raw_retired if x] if isinstance(raw_retired, list) else []
        seen: List[str] = []
        for oid in (state.entry_order_id, state.tp_order_id, state.exit_order_id, *retired, *extra_order_ids):
            if oid and oid not in seen:
                seen.append(oid)
        if seen:
            clear_order_slices(self.order_manager, *seen)

    def _clear_state_order_slices(self, state: Mcx5pmPositionState, *extra_order_ids: str) -> None:
        self.clear_state_order_slices(state, *extra_order_ids)

    def _known_leg_order_ids(self, state: Mcx5pmPositionState) -> Set[str]:
        known: Set[str] = set()
        for oid in (state.entry_order_id, state.tp_order_id, state.exit_order_id, state.unresolved_order_id):
            if oid:
                known.add(str(oid))
        for key in ("_retired_order_ids", "_today_order_ids"):
            raw = state.extra.get(key)
            if isinstance(raw, list):
                for oid in raw:
                    if oid:
                        known.add(str(oid))
        sliced_map = getattr(self.order_manager, "_sliced_orders", None)
        if isinstance(sliced_map, dict):
            for primary in list(known):
                for cid in sliced_map.get(primary, ()):
                    if cid:
                        known.add(str(cid))
        return known

    def find_matching_broker_order(
        self,
        orders: Sequence[Dict[str, Any]],
        opt_tsym: str,
        tx_type: str,
        exclude_ids: Optional[Set[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Find newest working or filled terminal broker order matching symbol, product, and side."""
        bare = strip_exchange_prefix(opt_tsym).upper()
        prod = self.product.upper()
        tx_norm = tx_type.upper()
        excluded = exclude_ids or set()
        working: List[Dict[str, Any]] = []
        terminal: List[Dict[str, Any]] = []
        for row in orders or ():
            if not isinstance(row, dict):
                continue
            oid = str(row.get("order_id") or "")
            if not oid or oid in excluded:
                continue
            exch = str(row.get("exchange") or "").upper()
            if exch and exch != "MCX":
                continue
            if strip_exchange_prefix(str(row.get("tradingsymbol") or "")).upper() != bare:
                continue
            if str(row.get("product") or "").upper() != prod:
                continue
            if str(row.get("transaction_type") or "").upper() != tx_norm:
                continue
            st_str = str(row.get("status") or "").upper()
            if st_str not in _TERMINAL_STATUSES:
                working.append(row)
            else:
                terminal.append(row)
        if working:
            return working[-1]
        filled_terminal = [r for r in terminal if int(r.get("filled_quantity") or 0) > 0]
        if filled_terminal:
            return filled_terminal[-1]
        if terminal:
            return terminal[-1]
        return None

    @staticmethod
    def _clear_pending_entry_params(state: Mcx5pmPositionState) -> None:
        state.extra.pop("_pending_tp_pct", None)
        state.extra.pop("_pending_sl_pct", None)

    def _finalize_open_entry(
        self,
        state: Mcx5pmPositionState,
        tp_pct: float = 0.0,
        option_sl_pct: float = 0.0,
        now_ist: Optional[datetime] = None,
    ) -> None:
        state.status = "OPEN"
        if not state.entry_time:
            eff_now = now_ist if now_ist is not None else datetime.now(IST)
            state.entry_time = eff_now.isoformat()
        state.entry_charges = self._compute_entry_charges(state.entry_price, state.filled_qty)
        if state.entry_price > 0.0:
            eff_tp_pct = tp_pct if tp_pct > 0 else float(state.extra.get("_pending_tp_pct", 0.0) or 0.0)
            eff_sl_pct = option_sl_pct if option_sl_pct > 0 else float(state.extra.get("_pending_sl_pct", 0.0) or 0.0)
            if state.tp_price <= 0.0 and eff_tp_pct > 0.0:
                state.tp_price = ceil_to_tick(state.entry_price * (1.0 + eff_tp_pct), self.spec.tick_size)
            if state.sl_price <= 0.0 and eff_sl_pct > 0.0:
                state.sl_price = floor_to_tick(state.entry_price * (1.0 - eff_sl_pct), self.spec.tick_size)
            self._clear_pending_entry_params(state)

    def _handle_entry_exception(
        self,
        state: Mcx5pmPositionState,
        submitted_oid: str,
        lots: int,
        tp_pct: float,
        option_sl_pct: float,
        now_ist: datetime,
        exc: Exception,
    ) -> Mcx5pmExecutionResult:
        if is_token_error(exc):
            raise
        placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or ()) if x]
        unconfirmed = bool(getattr(exc, "unconfirmed_submit", False))
        exc_filled = int(getattr(exc, "filled_quantity", 0) or 0)
        exc_avg_px = float(getattr(exc, "average_price", 0.0) or 0.0)
        logger.warning("[MCX-5PM-EXEC] Entry buy failed for %s: %s", state.opt_tsym, exc)

        if submitted_oid or placed_ids:
            primary = placed_ids[0] if placed_ids else submitted_oid
            if len(placed_ids) > 1:
                register_order_slices(self.order_manager, primary, placed_ids)
                self.record_retired_order_ids(state, *placed_ids[1:])
            if placed_ids and unconfirmed:
                state.extra["_unconfirmed_extra_slice"] = "UNCONFIRMED_ENTRY"
            state.entry_order_id = primary
            state.unresolved_order_id = primary
            state.unresolved_order_side = "ENTRY"
            if exc_filled > 0:
                state.filled_qty = max(state.filled_qty, exc_filled)
                if exc_avg_px > 0.0:
                    state.entry_price = exc_avg_px
                if len(placed_ids) <= 1 and not unconfirmed:
                    self._finalize_open_entry(state, tp_pct=tp_pct, option_sl_pct=option_sl_pct, now_ist=now_ist)
                else:
                    state.status = "OPEN"
                    if not state.entry_time:
                        state.entry_time = now_ist.isoformat()
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(
                False,
                state.entry_price,
                state.filled_qty,
                primary,
                error=str(exc),
                partial_fill=(0 < state.filled_qty < lots),
            )

        if unconfirmed or exc_filled > 0 or state.unresolved_order_side.startswith("UNCONFIRMED_"):
            state.unresolved_order_id = ""
            if unconfirmed or state.unresolved_order_side.startswith("UNCONFIRMED_"):
                state.unresolved_order_side = state.unresolved_order_side or "UNCONFIRMED_ENTRY"
                if unconfirmed:
                    state.unresolved_order_side = "UNCONFIRMED_ENTRY"
            else:
                state.unresolved_order_side = ""
            if exc_filled > 0:
                state.filled_qty = max(state.filled_qty, exc_filled)
                if exc_avg_px > 0.0:
                    state.entry_price = exc_avg_px
                self._finalize_open_entry(state, tp_pct=tp_pct, option_sl_pct=option_sl_pct, now_ist=now_ist)
            if unconfirmed:
                logger.critical("[MCX-5PM-EXEC] Unconfirmed ENTRY submit for %s; blocking duplicate entry.", state.opt_tsym)
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(
                False,
                state.entry_price,
                state.filled_qty,
                "",
                error=str(exc),
                partial_fill=(0 < state.filled_qty < lots),
            )

        self._clear_pending_entry_params(state)
        state.reset_active_leg()
        self.state_store.save(state.to_dict())
        return Mcx5pmExecutionResult(False, 0.0, 0, "", error=str(exc))

    def _handle_exit_exception(
        self,
        state: Mcx5pmPositionState,
        submitted_oid: str,
        reason: str,
        exc: Exception,
        retries: int = 0,
    ) -> Mcx5pmExecutionResult:
        if is_token_error(exc):
            raise
        placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or ()) if x]
        unconfirmed = bool(getattr(exc, "unconfirmed_submit", False))
        exc_filled = int(getattr(exc, "filled_quantity", 0) or 0)
        exc_avg_px = float(getattr(exc, "average_price", 0.0) or 0.0)
        logger.warning("[MCX-5PM-EXEC] Exit sell failed (%s, %s): %s", reason, state.opt_tsym, exc)

        if submitted_oid or placed_ids:
            primary = placed_ids[0] if placed_ids else submitted_oid
            if len(placed_ids) > 1:
                register_order_slices(self.order_manager, primary, placed_ids)
                self.record_retired_order_ids(state, *placed_ids[1:])
            if state.exit_order_id and state.exit_order_id != primary:
                self.record_retired_order_ids(state, state.exit_order_id)
            if placed_ids and unconfirmed:
                state.extra["_unconfirmed_extra_slice"] = "UNCONFIRMED_EXIT"
            state.exit_order_id = primary
            state.unresolved_order_id = primary
            state.unresolved_order_side = "EXIT"
            state.status = "EXITING"
            state.extra["_exit_retries"] = retries + 1
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(False, state.exit_price, state.exit_filled_qty, primary, error=str(exc))

        if unconfirmed or state.unresolved_order_side.startswith("UNCONFIRMED_"):
            state.unresolved_order_id = ""
            state.unresolved_order_side = "UNCONFIRMED_EXIT" if unconfirmed else state.unresolved_order_side
            state.status = "EXITING"
            state.extra["_exit_retries"] = retries + 1
            self.state_store.save(state.to_dict())
            if unconfirmed:
                logger.critical("[MCX-5PM-EXEC] Unconfirmed EXIT submit for %s; blocking duplicate exit.", state.opt_tsym)
            return Mcx5pmExecutionResult(False, state.exit_price, state.exit_filled_qty, "", error=str(exc))

        if exc_filled > 0 and exc_avg_px > 0.0:
            self.apply_exit_fill(state, exc_filled, exc_avg_px)

        if state.filled_qty == 0 and state.exit_filled_qty > 0 and state.exit_price > 0.0:
            state.extra.pop("_exit_retries", None)
            self.clear_state_order_slices(state)
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(True, state.exit_price, state.exit_filled_qty, state.exit_order_id)

        state.status = "OPEN"
        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        state.extra["_exit_retries"] = retries + 1
        self.state_store.save(state.to_dict())
        return Mcx5pmExecutionResult(False, state.exit_price, state.exit_filled_qty, "", error=str(exc))

    def _cancel_and_repoll(
        self,
        oid: str,
        status: str,
        filled: int,
        avg_px: float,
    ) -> Tuple[str, int, float, bool]:
        cancel_ok = True
        try:
            cancel_ok = bool(self.order_manager.cancel_order(oid))
        except Exception as exc:
            if is_token_error(exc):
                raise
            cancel_ok = False
            logger.warning("[MCX-5PM-EXEC] Cancel attempt failed for order %s: %s", oid, exc)

        attempts = 2 if cancel_ok else 1
        for attempt in range(attempts):
            if attempt > 0 and self.poll_sleep_sec > 0:
                time_mod.sleep(min(self.poll_sleep_sec, 0.25))
            try:
                st = self.order_manager.get_order_status(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[MCX-5PM-EXEC] Post-cancel get_order_status(%s) error: %s", oid, exc)
                break
            if isinstance(st, dict):
                status = str(st.get("status", status) or status).upper()
                if st.get("filled_quantity") is not None:
                    filled = int(st.get("filled_quantity") or 0)
                polled_px = float(st.get("average_price") or st.get("fill_price") or 0.0)
                if polled_px > 0.0:
                    avg_px = polled_px
                if status in _TERMINAL_STATUSES:
                    break
        return status, filled, avg_px, cancel_ok

    def _await_order_terminal(
        self,
        order_res: Dict[str, Any],
        fallback_price: float,
    ) -> Tuple[str, int, float]:
        oid = str((order_res or {}).get("order_id", ""))
        status = str((order_res or {}).get("status", "")).upper()
        filled = int((order_res or {}).get("filled_quantity", 0) or 0)
        avg_px = float((order_res or {}).get("average_price") or (order_res or {}).get("fill_price") or 0.0)

        if status in _TERMINAL_STATUSES or not oid or not self._is_live():
            return status, filled, (avg_px if avg_px > 0 else fallback_price)

        deadline = time_mod.monotonic() + self.terminal_timeout_sec
        while True:
            try:
                st = self.order_manager.get_order_status(oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[MCX-5PM-EXEC] get_order_status(%s) error: %s", oid, exc)
                st = None
            if isinstance(st, dict):
                status = str(st.get("status", status) or status).upper()
                if st.get("filled_quantity") is not None:
                    filled = int(st.get("filled_quantity") or 0)
                polled_px = float(st.get("average_price") or st.get("fill_price") or 0.0)
                if polled_px > 0.0:
                    avg_px = polled_px
                if status in _TERMINAL_STATUSES:
                    return status, filled, (avg_px if avg_px > 0 else fallback_price)
            if time_mod.monotonic() >= deadline:
                logger.warning(
                    "[MCX-5PM-EXEC] Order %s timed out after %.2fs (status=%s); requesting cancel.",
                    oid,
                    self.terminal_timeout_sec,
                    status or "UNKNOWN",
                )
                break
            if self.poll_sleep_sec > 0:
                time_mod.sleep(self.poll_sleep_sec)

        status, filled, avg_px, _ = self._cancel_and_repoll(oid, status, filled, avg_px)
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
        if (
            not self._is_live()
            or state.tp_price <= 0.0
            or state.filled_qty <= 0
            or state.tp_order_id
            or state.unresolved_order_side == "UNCONFIRMED_TP"
        ):
            return state.tp_order_id or None
        set_order_lot_size(self.order_manager, 1)
        try:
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
            tp_status = str((res or {}).get("status", "")).upper()
            if not tp_oid:
                if tp_status not in _TERMINAL_STATUSES:
                    state.unresolved_order_id = ""
                    state.unresolved_order_side = "UNCONFIRMED_TP"
                    self.state_store.save(state.to_dict())
                    logger.critical(
                        "[MCX-5PM-EXEC] Resting TP for %s returned non-terminal status (%s) with empty order_id.",
                        state.opt_tsym,
                        tp_status,
                    )
                return None
            state.tp_order_id = tp_oid
            self.state_store.save(state.to_dict())
            return tp_oid
        except Exception as exc:
            if is_token_error(exc):
                raise
            placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or ()) if x]
            unconfirmed = bool(getattr(exc, "unconfirmed_submit", False))
            if placed_ids:
                primary = placed_ids[0]
                if len(placed_ids) > 1:
                    register_order_slices(self.order_manager, primary, placed_ids)
                    self._record_retired_order_ids(state, *placed_ids[1:])
                state.tp_order_id = primary
                self.state_store.save(state.to_dict())
            elif unconfirmed:
                state.unresolved_order_id = ""
                state.unresolved_order_side = "UNCONFIRMED_TP"
                self.state_store.save(state.to_dict())
                logger.critical(
                    "[MCX-5PM-EXEC] Unconfirmed resting TP submit for %s @ %.2f (%s); blocking duplicate TP.",
                    state.opt_tsym,
                    state.tp_price,
                    exc,
                )
            else:
                logger.warning(
                    "[MCX-5PM-EXEC] Resting TP placement failed for %s @ %.2f (%s); will monitor via quotes.",
                    state.opt_tsym,
                    state.tp_price,
                    exc,
                )
            return state.tp_order_id or None

    def resolve_unconfirmed_tp_before_exit(self, state: Mcx5pmPositionState) -> Tuple[bool, str]:
        """Inspect kite.orders() for a resting SELL TP order when UNCONFIRMED_TP is active."""
        if not self._is_live() or state.unresolved_order_side != "UNCONFIRMED_TP" or state.unresolved_order_id:
            return True, ""
        kite = getattr(self.order_manager, "kite", None)
        if kite is None or not hasattr(kite, "orders"):
            return False, "Unconfirmed TP requires kite.orders() verification before exit"
        try:
            broker_orders = kite.orders()
        except Exception as exc:
            if is_token_error(exc):
                raise
            return False, f"Failed reading kite.orders() for UNCONFIRMED_TP: {exc}"
        if not isinstance(broker_orders, list):
            return False, "Invalid kite.orders() payload for UNCONFIRMED_TP"
        matched = self.find_matching_broker_order(
            broker_orders, state.opt_tsym, "SELL", self._known_leg_order_ids(state)
        )
        if matched is not None:
            state.tp_order_id = str(matched.get("order_id") or "")
        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        self.state_store.save(state.to_dict())
        return True, ""

    def _reconcile_unconfirmed_side(
        self,
        state: Mcx5pmPositionState,
        side: str,
        tp_pct: float = 0.0,
        option_sl_pct: float = 0.0,
        now_ist: Optional[datetime] = None,
        place_tp: bool = True,
    ) -> Tuple[bool, str]:
        kite = getattr(self.order_manager, "kite", None)
        if kite is None or not hasattr(kite, "orders"):
            return False, f"Unconfirmed live submit ({side}) requires verification"
        try:
            broker_orders = kite.orders()
        except Exception as exc:
            if is_token_error(exc):
                raise
            return False, f"Failed reading broker orders for {side}: {exc}"
        if not isinstance(broker_orders, list):
            return False, f"Invalid broker orders response for {side}"

        tx_type = "BUY" if side == "UNCONFIRMED_ENTRY" else "SELL"
        matched = self.find_matching_broker_order(
            broker_orders, state.opt_tsym, tx_type, self._known_leg_order_ids(state)
        )
        if matched is not None:
            m_oid = str(matched.get("order_id") or "")
            m_status = str(matched.get("status") or "").upper()
            m_filled = int(matched.get("filled_quantity") or 0)
            m_avg_px = float(matched.get("average_price") or matched.get("fill_price") or 0.0)
            if side == "UNCONFIRMED_ENTRY":
                if state.entry_order_id and state.entry_order_id != m_oid:
                    self.record_retired_order_ids(state, state.entry_order_id)
                state.entry_order_id = m_oid
            elif side == "UNCONFIRMED_EXIT":
                if state.exit_order_id and state.exit_order_id != m_oid:
                    self.record_retired_order_ids(state, state.exit_order_id)
                state.exit_order_id = m_oid
            else:
                state.tp_order_id = m_oid

            if m_status not in _TERMINAL_STATUSES:
                m_status, m_filled, m_avg_px, cancel_ok = self._cancel_and_repoll(m_oid, m_status, m_filled, m_avg_px)
                if m_status not in _TERMINAL_STATUSES:
                    concrete = (
                        "ENTRY"
                        if side == "UNCONFIRMED_ENTRY"
                        else ("TP_RESTING" if side == "UNCONFIRMED_TP" else "EXIT")
                    )
                    state.unresolved_order_id = m_oid
                    state.unresolved_order_side = concrete
                    self.state_store.save(state.to_dict())
                    return False, f"Order {m_oid} ({concrete}) still {m_status or 'PENDING'} (cancel_ok={cancel_ok})"

            if side == "UNCONFIRMED_ENTRY":
                if m_filled > 0:
                    if state.filled_qty > 0 and state.entry_price > 0.0 and m_avg_px > 0.0:
                        tot = state.filled_qty + m_filled
                        state.entry_price = round((state.entry_price * state.filled_qty + m_avg_px * m_filled) / tot, 4)
                    elif m_avg_px > 0.0:
                        state.entry_price = m_avg_px
                    state.filled_qty += m_filled
            elif side == "UNCONFIRMED_EXIT":
                if m_filled > 0 and m_avg_px > 0.0:
                    self.apply_exit_fill(state, m_filled, m_avg_px)
            else:
                tp_px = m_avg_px if m_avg_px > 0.0 else state.tp_price
                if m_filled > 0 and tp_px > 0.0:
                    self.apply_exit_fill(state, m_filled, tp_px)
                if state.filled_qty > 0:
                    self.record_retired_order_ids(state, m_oid)
                state.tp_order_id = ""

        if not isinstance(kite, PositionBook):
            return False, f"Unconfirmed live submit ({side}) requires PositionBook verification"
        try:
            pos_book = kite.positions()
        except Exception as exc:
            if is_token_error(exc):
                raise
            return False, f"Failed reading broker positions for {side}: {exc}"
        if not isinstance(pos_book, dict) or not isinstance(pos_book.get("net"), list):
            return False, f"Invalid broker positions response for {side}"

        broker_qty, broker_avg_px = sum_mcx_broker_long(
            pos_book["net"], state.opt_tsym, allow_empty_exchange=True
        )
        if broker_qty < 0:
            return False, f"Unexpected short broker qty {broker_qty} for {state.opt_tsym}"

        if side == "UNCONFIRMED_ENTRY":
            if broker_qty == 0:
                self._clear_pending_entry_params(state)
                self.clear_state_order_slices(state)
                state.reset_active_leg()
                self.state_store.save(state.to_dict())
                return True, ""
            state.filled_qty = broker_qty
            if state.entry_price <= 0.0 and broker_avg_px > 0.0:
                state.entry_price = broker_avg_px
            state.unresolved_order_id = ""
            state.unresolved_order_side = ""
            self._finalize_open_entry(state, tp_pct=tp_pct, option_sl_pct=option_sl_pct, now_ist=now_ist)
            self.state_store.save(state.to_dict())
            if place_tp and self._is_live() and state.tp_price > 0.0 and not state.tp_order_id:
                self.place_tp_order(state)
            return True, ""

        if side == "UNCONFIRMED_EXIT":
            state.filled_qty = max(0, min(state.filled_qty, broker_qty))
            state.unresolved_order_id = ""
            state.unresolved_order_side = ""
            if state.filled_qty == 0:
                state.extra.pop("_exit_retries", None)
                self.clear_state_order_slices(state)
            else:
                state.status = "OPEN"
                if int(state.extra.get("_exit_retries", 0) or 0) < 1:
                    state.extra["_exit_retries"] = 1
            self.state_store.save(state.to_dict())
            return True, ""

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        if state.filled_qty == 0:
            state.extra.pop("_exit_retries", None)
            self.clear_state_order_slices(state)
        self.state_store.save(state.to_dict())
        return True, ""

    def reconcile_unresolved_order(
        self,
        state: Mcx5pmPositionState,
        tp_pct: float = 0.0,
        option_sl_pct: float = 0.0,
        now_ist: Optional[datetime] = None,
        place_tp: bool = True,
    ) -> Tuple[bool, str]:
        """Reconcile any persisted in-flight order before submitting a new entry/exit order."""
        oid = state.unresolved_order_id
        side = state.unresolved_order_side
        if side.startswith("UNCONFIRMED_") and not oid:
            return self._reconcile_unconfirmed_side(
                state, side, tp_pct=tp_pct, option_sl_pct=option_sl_pct, now_ist=now_ist, place_tp=place_tp
            )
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
        avg_px = float((st or {}).get("average_price") or (st or {}).get("fill_price") or 0.0)
        if status_str not in _TERMINAL_STATUSES:
            status_str, filled, avg_px, cancel_ok = self._cancel_and_repoll(oid, status_str, filled, avg_px)
            if status_str not in _TERMINAL_STATUSES:
                return (
                    False,
                    f"Order {oid} ({side}) still {status_str or 'PENDING'} (filled={filled}, cancel_ok={cancel_ok})",
                )

        extra_unconf = str(state.extra.pop("_unconfirmed_extra_slice", "") or "")
        should_place_tp = False
        if side == "ENTRY":
            state.filled_qty = max(state.filled_qty, filled)
            if avg_px > 0:
                state.entry_price = avg_px
            if extra_unconf:
                state.status = "OPEN" if state.filled_qty > 0 else "ENTERING"
                state.unresolved_order_id = ""
                state.unresolved_order_side = extra_unconf
                self.state_store.save(state.to_dict())
                return self._reconcile_unconfirmed_side(
                    state,
                    extra_unconf,
                    tp_pct=tp_pct,
                    option_sl_pct=option_sl_pct,
                    now_ist=now_ist,
                    place_tp=place_tp,
                )
            if state.filled_qty > 0:
                self._finalize_open_entry(state, tp_pct=tp_pct, option_sl_pct=option_sl_pct, now_ist=now_ist)
                should_place_tp = place_tp and self._is_live() and state.tp_price > 0.0 and not state.tp_order_id
            else:
                self._clear_pending_entry_params(state)
                self.clear_state_order_slices(state, oid)
                state.reset_active_leg()
        elif side in ("EXIT", "TP_RESTING"):
            fallback_px = state.tp_price if side == "TP_RESTING" else 0.0
            eff_px = avg_px if avg_px > 0.0 else fallback_px
            if filled > 0:
                self.apply_exit_fill(state, filled, eff_px)
            if side == "TP_RESTING":
                if state.filled_qty > 0:
                    self.record_retired_order_ids(state, oid)
                state.tp_order_id = ""
            if extra_unconf:
                state.status = "EXITING"
                state.unresolved_order_id = ""
                state.unresolved_order_side = extra_unconf
                self.state_store.save(state.to_dict())
                return self._reconcile_unconfirmed_side(
                    state,
                    extra_unconf,
                    tp_pct=tp_pct,
                    option_sl_pct=option_sl_pct,
                    now_ist=now_ist,
                    place_tp=place_tp,
                )
            if state.filled_qty > 0:
                state.status = "OPEN"
                if side == "EXIT" and int(state.extra.get("_exit_retries", 0) or 0) < 1:
                    state.extra["_exit_retries"] = 1
            else:
                state.extra.pop("_exit_retries", None)
                self.clear_state_order_slices(state, oid)

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        self.state_store.save(state.to_dict())
        if should_place_tp:
            self.place_tp_order(state)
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
        resolved, err = self.reconcile_unresolved_order(
            state, tp_pct=tp_pct, option_sl_pct=option_sl_pct, now_ist=now_ist
        )
        if not resolved:
            return Mcx5pmExecutionResult(False, 0.0, 0, "", error=err)
        if state.filled_qty > 0 or state.status == "OPEN":
            return Mcx5pmExecutionResult(
                False,
                state.entry_price,
                state.filled_qty,
                state.entry_order_id,
                tp_order_id=state.tp_order_id,
                error=f"Position already open (status={state.status}, qty={state.filled_qty})",
            )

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
        state.extra["_pending_tp_pct"] = float(tp_pct)
        state.extra["_pending_sl_pct"] = float(option_sl_pct)
        self.state_store.save(state.to_dict())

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
        except Exception as exc:
            return self._handle_entry_exception(state, "", lots, tp_pct, option_sl_pct, now_ist, exc)

        submitted_oid = str((res or {}).get("order_id", ""))
        res_status = str((res or {}).get("status", "")).upper()
        if not submitted_oid and res_status not in _TERMINAL_STATUSES:
            state.unresolved_order_id = ""
            state.unresolved_order_side = "UNCONFIRMED_ENTRY"
            logger.critical(
                "[MCX-5PM-EXEC] Entry buy for %s returned non-terminal status (%s) with empty order_id.",
                candidate.opt_tsym,
                res_status,
            )
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(
                False,
                float((res or {}).get("average_price", 0.0) or 0.0),
                int((res or {}).get("filled_quantity", 0) or 0),
                "",
                error=f"Entry returned {res_status or 'NON_TERMINAL'} without order_id",
            )
        if submitted_oid:
            state.entry_order_id = submitted_oid
            state.unresolved_order_id = submitted_oid
            state.unresolved_order_side = "ENTRY"
            self.state_store.save(state.to_dict())

        try:
            status, filled, fill_px = self._await_order_terminal(res, candidate.opt_ask)
        except Exception as exc:
            return self._handle_entry_exception(state, submitted_oid, lots, tp_pct, option_sl_pct, now_ist, exc)

        if status not in _TERMINAL_STATUSES:
            state.unresolved_order_id = submitted_oid
            state.unresolved_order_side = "ENTRY" if submitted_oid else "UNCONFIRMED_ENTRY"
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(False, fill_px, filled, submitted_oid, error=f"Entry unresolved ({status})")

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        if filled <= 0:
            self._clear_pending_entry_params(state)
            state.reset_active_leg()
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(False, fill_px, 0, submitted_oid, error=f"Entry {status} with 0 filled")

        state.filled_qty = filled
        state.entry_price = fill_px
        self._finalize_open_entry(state, tp_pct=tp_pct, option_sl_pct=option_sl_pct, now_ist=now_ist)
        self.state_store.save(state.to_dict())

        tp_oid = self.place_tp_order(state) or ""
        return Mcx5pmExecutionResult(
            ok=True,
            fill_price=fill_px,
            filled_qty=filled,
            order_id=submitted_oid,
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
        if state.filled_qty == 0:
            self._clear_state_order_slices(state, tp_oid)
        else:
            self._record_retired_order_ids(state, tp_oid)
        self.state_store.save(state.to_dict())
        return state.filled_qty == 0, effective_filled, avg_px

    def exit_long(
        self,
        state: Mcx5pmPositionState,
        bid_price: float,
        reason: str,
        exit_buffer_pct: float = 0.02,
    ) -> Mcx5pmExecutionResult:
        """Exit remaining long option quantity after cancelling any resting TP order."""
        ok_tp, err_tp = self.resolve_unconfirmed_tp_before_exit(state)
        if not ok_tp:
            return Mcx5pmExecutionResult(False, state.exit_price, state.exit_filled_qty, state.exit_order_id, error=err_tp)

        resolved, err = self.reconcile_unresolved_order(state, place_tp=False)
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
        if flat_or_deferred and state.filled_qty == 0 and state.exit_filled_qty > 0 and state.exit_price > 0.0:
            state.extra.pop("_exit_retries", None)
            self.state_store.save(state.to_dict())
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
            state.extra.pop("_exit_retries", None)
            self.clear_state_order_slices(state)
            self.state_store.save(state.to_dict())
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
        retries = int(state.extra.get("_exit_retries", 0) or 0)
        order_type = "MARKET" if (reason in ("EOD", "EOD_CARRYOVER") or retries >= 1) else "LIMIT"
        try:
            logger.info(
                "[%s] Submitting exit SELL (%s, %s, retry=%d): %s x %d @ %.2f",
                getattr(self.order_manager, "mode", "PAPER"),
                reason,
                order_type,
                retries,
                state.opt_tsym,
                qty_to_sell,
                bid_price,
            )
            res = self.order_manager.sell(
                symbol=state.opt_tsym,
                quantity=qty_to_sell,
                price=bid_price,
                order_type=order_type,
                product=self.product,
                tick_size=self.spec.tick_size,
                buffer_pct=exit_buffer_pct,
                rollback_on_slice_error=False,
            )
        except Exception as exc:
            return self._handle_exit_exception(state, "", reason, exc, retries=retries)

        submitted_oid = str((res or {}).get("order_id", ""))
        res_status = str((res or {}).get("status", "")).upper()
        if not submitted_oid and res_status not in _TERMINAL_STATUSES:
            state.unresolved_order_id = ""
            state.unresolved_order_side = "UNCONFIRMED_EXIT"
            state.extra["_exit_retries"] = retries + 1
            logger.critical(
                "[MCX-5PM-EXEC] Exit sell for %s returned non-terminal status (%s) with empty order_id.",
                state.opt_tsym,
                res_status,
            )
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(
                False,
                state.exit_price,
                state.exit_filled_qty,
                "",
                error=f"Exit returned {res_status or 'NON_TERMINAL'} without order_id",
            )
        if submitted_oid:
            if state.exit_order_id and state.exit_order_id != submitted_oid:
                self.record_retired_order_ids(state, state.exit_order_id)
            state.exit_order_id = submitted_oid
            state.unresolved_order_id = submitted_oid
            state.unresolved_order_side = "EXIT"
            self.state_store.save(state.to_dict())

        try:
            status, filled, fill_px = self._await_order_terminal(res, bid_price)
        except Exception as exc:
            return self._handle_exit_exception(state, submitted_oid, reason, exc, retries=retries)

        if status not in _TERMINAL_STATUSES:
            state.unresolved_order_id = submitted_oid
            state.unresolved_order_side = "EXIT" if submitted_oid else "UNCONFIRMED_EXIT"
            state.extra["_exit_retries"] = retries + 1
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(
                False, state.exit_price, state.exit_filled_qty, submitted_oid, error=f"Exit unresolved ({status})"
            )

        state.unresolved_order_id = ""
        state.unresolved_order_side = ""
        self.apply_exit_fill(state, filled, fill_px)

        if state.filled_qty == 0 and state.exit_filled_qty > 0 and state.exit_price > 0.0:
            state.extra.pop("_exit_retries", None)
            self.clear_state_order_slices(state)
            self.state_store.save(state.to_dict())
            return Mcx5pmExecutionResult(True, state.exit_price, state.exit_filled_qty, submitted_oid)

        state.status = "OPEN"
        state.extra["_exit_retries"] = retries + 1
        self.state_store.save(state.to_dict())
        return Mcx5pmExecutionResult(
            False,
            state.exit_price,
            state.exit_filled_qty,
            submitted_oid,
            error=f"Exit incomplete ({status}, remaining={state.filled_qty})",
        )
