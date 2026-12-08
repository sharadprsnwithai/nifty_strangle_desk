"""Order verification, broker adoption, execution, and reconciliation helpers for StockOrbBuyerDesk."""

from __future__ import annotations

import logging
import time as py_time
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from kite.client import is_token_error
from stock_orb_buyer_desk.contracts import OptionContractSpec, resolve_4itm_option_contract
from stock_orb_buyer_desk.formatter import (
    format_stock_orb_already_flat,
    format_stock_orb_broker_reconciled,
    format_stock_orb_entry,
    format_stock_orb_entry_failed,
    format_stock_orb_entry_unresolved,
    format_stock_orb_exit,
    format_stock_orb_partial_exit,
)
from stock_orb_buyer_desk.models import StockOrbConfig, StockOrbDeskState, StockPositionState, UniverseSnapshot
from stock_orb_buyer_desk.ports import StockOrderPort
from strategy.broker_utils import get_broker_net_long, strip_exchange_prefix
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from strategy.protocols import set_order_lot_size

logger = logging.getLogger("stock_orb_buyer_desk.execution")

_IST = ZoneInfo("Asia/Kolkata")
DESK_LEDGER_NAME = "STOCK_ORB_OPTION_BUYER"

_TERMINAL_ORDER_STATUSES = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})
_CONFIRMED_NOT_WORKING_EXACT = frozenset({"TIMEOUT_CANCELLED", "MISSING_ORDER_ID"})
_CONFIRMED_NOT_WORKING_PREFIXES = ("REJECTED:", "CANCELLED:")
_ESCALATABLE_EXIT_EXACT = frozenset({"TIMEOUT_CANCELLED", "TIMEOUT_PARTIAL"})
_ESCALATABLE_EXIT_PREFIXES = ("CANCELLED:", "REJECTED:")

VerifyOrderFn = Callable[[str, float, int, int], Tuple[bool, int, float, str]]
AdoptLongFn = Callable[[Any, StockPositionState, float, float], int]
RecoverSlicesFn = Callable[[Any, str, int, List[str], float], Tuple[int, float]]


def is_exit_confirmed_terminal(verify_msg: str) -> bool:
    """Return True only when the prior exit order is confirmed cancelled or terminal."""
    msg = verify_msg.strip().upper()
    if msg in _ESCALATABLE_EXIT_EXACT:
        return True
    return msg.startswith(_ESCALATABLE_EXIT_PREFIXES)


def is_entry_confirmed_not_working(verify_msg: str, pending_order_id: Optional[str]) -> bool:
    """Return True only when an entry failure cannot leave an active order on the exchange."""
    msg = verify_msg.strip().upper()
    if msg.startswith(_CONFIRMED_NOT_WORKING_PREFIXES):
        return True
    if msg in _CONFIRMED_NOT_WORKING_EXACT:
        return not pending_order_id or msg == "TIMEOUT_CANCELLED"
    if msg.startswith("ORDER_ERROR:") and not pending_order_id:
        return True
    return False


def record_premium_observation(pos: StockPositionState, price: float) -> None:
    """Update peak/trough premium bounds and delegate ledger observation tracking."""
    if price <= 0:
        return
    anchor = pos.entry_price if pos.entry_price > 0 else price
    pos.peak_premium = max(pos.peak_premium if pos.peak_premium is not None else anchor, price)
    pos.trough_premium = min(pos.trough_premium if pos.trough_premium is not None else anchor, price)
    obs: Dict[str, Any] = {
        "entry_price": anchor,
        "observed_high": pos.extra.get("observed_high", anchor),
        "observed_low": pos.extra.get("observed_low", anchor),
    }
    observe_premium(obs, price)
    pos.extra["observed_high"] = obs["observed_high"]
    pos.extra["observed_low"] = obs["observed_low"]


def latest_completed_bar_dt(bars_df: pd.DataFrame, cur_bar_start: datetime) -> Optional[datetime]:
    """Return the newest completed bar timestamp strictly before ``cur_bar_start``."""
    if bars_df is None or bars_df.empty:
        return None
    ts_col = "date" if "date" in bars_df.columns else ("timestamps" if "timestamps" in bars_df.columns else bars_df.columns[0])
    bar_dts = pd.to_datetime(bars_df[ts_col])
    if bar_dts.dt.tz is not None:
        bar_dts = bar_dts.dt.tz_convert(_IST).dt.tz_localize(None)
    completed = bar_dts[bar_dts < cur_bar_start]
    if completed.empty:
        return None
    latest = completed.max()
    return latest.to_pydatetime() if hasattr(latest, "to_pydatetime") else latest


def clear_pending_fields(pos: StockPositionState) -> None:
    """Clear transient pending entry order metadata after entry resolution."""
    pos.pending_order_id = None
    pos.pending_symbol = None
    pos.pending_direction = None
    pos.pending_opt_type = None
    pos.pending_quantity = 0


def reset_position_to_idle(pos: StockPositionState) -> None:
    """Reset a position back to IDLE when no broker exposure or working order exists."""
    pos.status = "IDLE"
    pos.trades_today = 0
    pos.symbol = None
    pos.strike = None
    pos.expiry = None
    pos.direction = None
    pos.opt_type = None
    pos.lots = 0
    pos.quantity = 0
    pos.entry_price = 0.0
    pos.target_price = 0.0
    pos.sl_price = 0.0
    pos.current_ltp = 0.0
    pos.exit_pending_reason = None
    pos.pending_exit_order_id = None
    pos.pending_exit_booked_qty = 0
    clear_pending_fields(pos)


def apply_open_fill(
    pos: StockPositionState,
    filled_qty: int,
    fill_px: float,
    target_pct: float,
    sl_pct: float,
) -> None:
    """Promote a filled entry into OPEN status and compute +target / -SL price levels."""
    pos.status = "OPEN"
    pos.lots = max(1, filled_qty // max(1, pos.lot_size)) if pos.lot_size > 0 else max(1, pos.lots)
    pos.quantity = filled_qty
    pos.entry_price = fill_px
    pos.target_price = round(fill_px * (1.0 + target_pct), 2)
    pos.sl_price = round(fill_px * (1.0 - sl_pct), 2)
    pos.current_ltp = fill_px
    pos.peak_premium = fill_px
    pos.trough_premium = fill_px
    clear_pending_fields(pos)


def prepare_pending_position(
    existing: Optional[StockPositionState],
    stock_sym: str,
    contract: OptionContractSpec,
    signal: Dict[str, Any],
    lots: int,
    qty: int,
    ltp: float,
    ref_dt: datetime,
) -> StockPositionState:
    """Build or update an ENTRY_PENDING StockPositionState prior to placing a buy order."""
    pos = existing or StockPositionState.empty(stock_sym)
    pos.status, pos.trades_today, pos.exit_pending_reason = "ENTRY_PENDING", 1, None
    pos.range_high, pos.range_low = float(signal["orb_high"]), float(signal["orb_low"])
    pos.last_adx14 = float(signal.get("adx14") or pos.last_adx14 or 0.0)
    pos.last_rsi5 = float(signal["rsi5"]) if signal.get("rsi5") is not None else pos.last_rsi5
    pos.last_rsi15 = float(signal["rsi15"]) if signal.get("rsi15") is not None else pos.last_rsi15
    pos.symbol, pos.strike, pos.expiry = contract.symbol, contract.strike, str(contract.expiry)
    pos.direction, pos.opt_type = str(signal["direction"]), str(signal["opt_type"])
    pos.lots, pos.lot_size, pos.tick_size, pos.quantity = lots, contract.lot_size, contract.tick_size, qty
    pos.entry_price, pos.current_ltp, pos.spot_ltp = ltp, ltp, float(signal["spot"])
    pos.entry_time = ref_dt.strftime("%H:%M:%S")
    pos.pending_symbol, pos.pending_direction = contract.symbol, pos.direction
    pos.pending_opt_type, pos.pending_quantity = pos.opt_type, qty
    return pos


def verify_order_fill(
    order_manager: StockOrderPort,
    mode: str,
    order_id: str,
    fallback_price: float,
    expected_qty: int = 0,
    timeout_sec: int = 15,
    *,
    time_fn: Callable[[], float] = py_time.time,
    sleep_fn: Callable[[float], None] = py_time.sleep,
) -> Tuple[bool, int, float, str]:
    """Poll order status up to ``timeout_sec``, cancelling on timeout and confirming terminal state."""
    if mode == "PAPER" or str(order_id).startswith("PAPER_"):
        st = order_manager.get_order_status(order_id) if order_id else {}
        raw_fq = st.get("filled_quantity")
        fq = int(raw_fq) if raw_fq is not None else expected_qty
        raw_ap = st.get("average_price")
        ap = float(raw_ap) if raw_ap is not None and float(raw_ap) > 0 else fallback_price
        return (fq > 0), fq, ap, "PAPER_OK"
    if not order_id:
        return False, 0, fallback_price, "MISSING_ORDER_ID"

    try:
        deadline = time_fn() + max(0, timeout_sec)
        while True:
            st = order_manager.get_order_status(order_id)
            if not st:
                return False, 0, fallback_price, "EMPTY_HISTORY"
            status = str(st.get("status", "")).upper()
            filled_qty = int(st.get("filled_quantity") or 0)
            avg_px = float(st.get("average_price") or 0.0)
            px = avg_px if avg_px > 0 else fallback_price
            if status == "COMPLETE":
                return (filled_qty > 0), filled_qty, px, "COMPLETE"
            if status in ("REJECTED", "CANCELLED"):
                return (filled_qty > 0), filled_qty, px, f"{status}: {st.get('status_message', '')}"
            if status == "ERROR":
                return False, filled_qty, px, f"ERROR: {st.get('status_message', '')}"
            if time_fn() >= deadline:
                break
            sleep_fn(1)

        cancel_ok = True
        try:
            cancel_ok = bool(order_manager.cancel_order(order_id))
        except Exception as cancel_err:
            if is_token_error(cancel_err):
                raise
            cancel_ok = False
            logger.warning("Cancel order %s on timeout failed: %s", order_id, cancel_err)

        st = order_manager.get_order_status(order_id) or {}
        post_status = str(st.get("status", "")).upper()
        filled_qty = int(st.get("filled_quantity") or 0)
        avg_px = float(st.get("average_price") or 0.0)
        px = avg_px if avg_px > 0 else fallback_price
        if post_status == "COMPLETE":
            return (filled_qty > 0), filled_qty, px, "COMPLETE"
        if not cancel_ok and post_status not in _TERMINAL_ORDER_STATUSES:
            return False, filled_qty, px, "TIMEOUT_CANCEL_FAILED"
        if post_status in ("CANCELLED", "REJECTED") and filled_qty == 0:
            return False, 0, px, f"{post_status}: {st.get('status_message', '')}"
        if filled_qty > 0:
            return True, filled_qty, px, "TIMEOUT_PARTIAL"
        return False, 0, px, "TIMEOUT_CANCELLED"
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("Order history check failed for %s: %s", order_id, exc)
        return False, 0, fallback_price, f"VERIFY_ERROR: {exc}"


def cancel_unconfirmed_pending_order(order_manager: StockOrderPort, order_id: str) -> bool:
    """Ensure a pending LIVE order is terminal or cancelled before adopting/resetting state."""
    try:
        st = order_manager.get_order_status(order_id)
        status = str((st or {}).get("status", "")).upper()
        if status in _TERMINAL_ORDER_STATUSES:
            return True
        if order_manager.cancel_order(order_id):
            return True
        post_st = order_manager.get_order_status(order_id)
        post_status = str((post_st or {}).get("status", "")).upper()
        return post_status in _TERMINAL_ORDER_STATUSES
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[STOCK-ORB-LIVE] Failed to cancel pending order %s: %s", order_id, exc)
        return False


def resolve_pending_exit_order(
    order_manager: StockOrderPort,
    state: StockOrbDeskState,
    state_dir: Path,
    mode: str,
    pos: StockPositionState,
    symbol: str,
    entry_px: float,
    fallback_px: float,
    reason: str,
    ref_dt: datetime,
    *,
    save_fn: Callable[[], None],
    notify_fn: Callable[[str], None],
) -> bool:
    """Confirm prior unresolved LIVE exit order(s) terminal, book cumulative unbooked fills, and clear pending state."""
    if mode != "LIVE" or not pos.pending_exit_order_id:
        return True
    order_ids = [oid.strip() for oid in pos.pending_exit_order_id.split(",") if oid.strip()]
    for oid in order_ids:
        if not cancel_unconfirmed_pending_order(order_manager, oid):
            logger.warning(
                "[STOCK-ORB-LIVE] Prior exit order %s for %s is still unresolved; deferring retry.",
                oid,
                pos.symbol or pos.stock,
            )
            return False

    cumulative_filled = 0
    weighted_val = 0.0
    for oid in order_ids:
        try:
            st = order_manager.get_order_status(oid) or {}
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[STOCK-ORB-LIVE] Could not inspect terminal exit order %s: %s", oid, exc)
            return False
        if str(st.get("status", "")).upper() == "ERROR":
            logger.warning("[STOCK-ORB-LIVE] Exit order %s status returned ERROR; deferring retry.", oid)
            return False
        fq = int(st.get("filled_quantity") or 0)
        ap = float(st.get("average_price") or 0.0)
        if fq > 0:
            cumulative_filled += fq
            weighted_val += fq * (ap if ap > 0 else fallback_px)

    already_booked = max(0, int(pos.pending_exit_booked_qty or 0))
    open_qty = max(0, int(pos.quantity or 0))
    new_filled = max(0, min(open_qty, cumulative_filled - already_booked))
    if new_filled > 0:
        avg_px = round(weighted_val / cumulative_filled, 2) if (cumulative_filled > 0 and weighted_val > 0) else fallback_px
        rem_after = max(0, open_qty - new_filled)
        finalize_exit(
            state, state_dir, mode, pos, symbol,
            new_filled, rem_after, avg_px, entry_px, reason, ref_dt,
            save_fn=save_fn, notify_fn=notify_fn,
        )

    if pos.pending_exit_order_id is not None or pos.pending_exit_booked_qty != 0:
        pos.pending_exit_order_id = None
        pos.pending_exit_booked_qty = 0
        save_fn()
    return True


def apply_pre_exit_reconciliation(
    state: StockOrbDeskState,
    state_dir: Path,
    mode: str,
    pos: StockPositionState,
    symbol: str,
    expected_qty: int,
    already_flat: bool,
    effective_qty: int,
    entry_px: float,
    ltp_hint: Optional[float],
    reason: str,
    ref_dt: datetime,
    *,
    save_fn: Callable[[], None],
    notify_fn: Callable[[str], None],
) -> bool:
    """Book externally closed broker quantity or mark CLOSED if already flat; returns True if flat."""
    ref_px = float(ltp_hint if (ltp_hint is not None and ltp_hint > 0) else (pos.current_ltp or entry_px))
    if already_flat:
        flat_pnl = round((ref_px - entry_px) * expected_qty, 2) if (entry_px > 0 and expected_qty > 0) else 0.0
        pos.status, pos.quantity, pos.exit_pending_reason = "CLOSED", 0, None
        pos.pending_exit_order_id, pos.pending_exit_booked_qty = None, 0
        pos.exit_price, pos.exit_time = ref_px, ref_dt.strftime("%H:%M:%S")
        pos.exit_reason = f"{reason}_BROKER_ALREADY_FLAT"
        pos.realized_pnl = round(pos.realized_pnl + flat_pnl, 2)
        state.realized_pnl = round(state.realized_pnl + flat_pnl, 2)
        save_fn()
        append_buyer_ledger(state, state_dir, mode, pos, symbol, expected_qty, entry_px, ref_px, pos.exit_reason, flat_pnl, ref_dt)
        notify_fn(format_stock_orb_already_flat(symbol, reason, flat_pnl))
        return True

    if 0 < effective_qty < expected_qty:
        closed_delta = expected_qty - effective_qty
        delta_pnl = round((ref_px - entry_px) * closed_delta, 2) if entry_px > 0 else 0.0
        pos.quantity = effective_qty
        pos.realized_pnl = round(pos.realized_pnl + delta_pnl, 2)
        state.realized_pnl = round(state.realized_pnl + delta_pnl, 2)
        save_fn()
        append_buyer_ledger(
            state, state_dir, mode, pos, symbol, closed_delta, entry_px, ref_px,
            f"{reason}_BROKER_PARTIAL_RECONCILED", delta_pnl, ref_dt,
        )
    else:
        pos.quantity = effective_qty
    return False


def adopt_broker_long(
    kite: Any,
    mode: str,
    pos: StockPositionState,
    target_pct: float,
    sl_pct: float,
) -> int:
    """Check broker net long qty for ``pos`` and promote to OPEN if positive; returns -1 on error."""
    symbol = pos.symbol or pos.pending_symbol
    if mode != "LIVE" or not symbol:
        return 0
    try:
        long_qty, avg_px = get_broker_net_long(kite, symbol)
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.error("[STOCK-ORB-LIVE] Could not read broker positions for %s: %s", symbol, exc)
        return -1
    if long_qty > 0:
        fill_px = avg_px if avg_px > 0 else float(pos.entry_price or 0.0)
        pos.symbol = symbol
        apply_open_fill(pos, long_qty, fill_px, target_pct, sl_pct)
    return long_qty


def recover_exit_slice_fills(
    kite: Any,
    mode: str,
    symbol: str,
    initial_open_qty: int,
    order_ids: List[str],
    fallback_ltp: float,
    verify_fn: VerifyOrderFn,
) -> Tuple[int, float]:
    """Reconcile filled exit quantities across order IDs and live broker net-long reduction."""
    filled_qty = 0
    weighted_px = 0.0
    for oid in order_ids:
        if not oid:
            continue
        ok, q, px, _ = verify_fn(str(oid), fallback_ltp, 0, 5)
        if ok and q > 0:
            weighted_px += px * q
            filled_qty += q
    order_avg_px = (weighted_px / filled_qty) if (filled_qty > 0 and weighted_px > 0) else fallback_ltp
    if mode == "LIVE":
        broker_ok = True
        try:
            remaining_long, _ = get_broker_net_long(kite, symbol)
        except Exception as exc:
            if is_token_error(exc):
                raise
            broker_ok = False
            remaining_long = max(0, initial_open_qty - filled_qty)
        if broker_ok:
            confirmed_closed = max(0, initial_open_qty - remaining_long)
            if confirmed_closed > filled_qty:
                weighted_px += (confirmed_closed - filled_qty) * fallback_ltp
                filled_qty = confirmed_closed
                order_avg_px = (weighted_px / filled_qty) if (filled_qty > 0 and weighted_px > 0) else fallback_ltp
            elif confirmed_closed < filled_qty:
                filled_qty = confirmed_closed
                if filled_qty <= 0:
                    order_avg_px = fallback_ltp
    return min(initial_open_qty, filled_qty), order_avg_px


def reconcile_rem_before_escalation(
    kite: Any,
    mode: str,
    symbol: str,
    rem_qty: int,
    ref_px: float,
) -> Tuple[int, int, float]:
    """Verify remaining live broker long qty before submitting a MARKET escalation sell."""
    if mode != "LIVE" or rem_qty <= 0:
        return rem_qty, 0, 0.0
    try:
        broker_long, _ = get_broker_net_long(kite, symbol)
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("[STOCK-ORB-LIVE] Could not cross-check remaining long before escalation for %s: %s", symbol, exc)
        return rem_qty, 0, 0.0
    capped_rem = max(0, min(rem_qty, broker_long))
    extra_filled = rem_qty - capped_rem
    return capped_rem, extra_filled, extra_filled * ref_px


def execute_and_verify_entry(
    kite: Any,
    order_manager: StockOrderPort,
    mode: str,
    pos: StockPositionState,
    symbol: str,
    qty: int,
    ltp: float,
    order_type: str,
    buffer_pct: float,
    tick_size: float,
    target_pct: float,
    sl_pct: float,
    *,
    verify_fn: VerifyOrderFn,
    adopt_fn: AdoptLongFn,
    save_fn: Callable[[], None],
    notify_fn: Callable[[str], None],
) -> Tuple[bool, int, float]:
    """Submit an entry buy order, verify completion, and protect against unresolved orders."""
    try:
        order_res = order_manager.buy(
            symbol=symbol, quantity=qty, price=ltp, reason="ENTRY",
            order_type=order_type, buffer_pct=buffer_pct, tick_size=tick_size,
        )
        order_id = str(order_res.get("order_id") or "")
        if order_id:
            pos.pending_order_id = order_id
            save_fn()
        ok, filled_qty, fill_px, fill_msg = verify_fn(order_id, ltp, qty, 15)
    except Exception as exc:
        if is_token_error(exc):
            raise
        placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or []) if x]
        if placed_ids and not pos.pending_order_id:
            pos.pending_order_id = placed_ids[0]
            save_fn()
        ok, filled_qty, fill_px, fill_msg = False, 0, ltp, f"ORDER_ERROR: {exc}"

    if ok and filled_qty > 0:
        if fill_msg == "TIMEOUT_PARTIAL" and mode == "LIVE":
            try:
                long_qty, avg_px = get_broker_net_long(kite, symbol)
                if long_qty > filled_qty:
                    filled_qty, fill_px = long_qty, (avg_px if avg_px > 0 else fill_px)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[STOCK-ORB-LIVE] Could not cross-check partial entry %s: %s", symbol, exc)
        return True, filled_qty, fill_px

    if not is_entry_confirmed_not_working(fill_msg, pos.pending_order_id):
        if filled_qty > 0 and fill_px > 0:
            pos.entry_price = fill_px
        save_fn()
        notify_fn(format_stock_orb_entry_unresolved(mode, symbol, fill_msg))
        return False, 0, ltp

    adopted = adopt_fn(kite, pos, target_pct, sl_pct)
    if adopted > 0:
        return True, adopted, pos.entry_price
    if adopted < 0:
        save_fn()
        notify_fn(format_stock_orb_entry_unresolved(mode, symbol, fill_msg))
        return False, 0, ltp
    reset_position_to_idle(pos)
    save_fn()
    notify_fn(format_stock_orb_entry_failed(mode, symbol, fill_msg))
    return False, 0, ltp


def attempt_sell_leg(
    kite: Any,
    order_manager: StockOrderPort,
    mode: str,
    pos: StockPositionState,
    symbol: str,
    leg_qty: int,
    exit_ref_px: float,
    leg_order_type: str,
    leg_reason: str,
    eff_buf: float,
    *,
    verify_fn: VerifyOrderFn,
    recover_fn: RecoverSlicesFn,
    save_fn: Callable[[], None],
) -> Tuple[int, float, str]:
    """Place one exit sell order leg, verify fill, or recover partial slice fills."""
    try:
        res = order_manager.sell(
            symbol=symbol, quantity=leg_qty, price=exit_ref_px,
            order_type=leg_order_type, buffer_pct=eff_buf, tick_size=pos.tick_size or 0.05,
            rollback_on_slice_error=False,
        )
        primary_id = str(res.get("order_id") or "")
        track_live = mode == "LIVE" and bool(primary_id) and not primary_id.startswith("PAPER_")
        if track_live:
            pos.pending_exit_order_id = primary_id
            pos.pending_exit_booked_qty = 0
            save_fn()
        ok, fq, fpx, verify_msg = verify_fn(primary_id, exit_ref_px, leg_qty, 15)
        is_terminal = verify_msg.strip().upper() in ("COMPLETE", "PAPER_OK") or is_exit_confirmed_terminal(verify_msg)
        if ok and fq > 0:
            booked_q, booked_px = min(leg_qty, fq), fpx
        elif verify_msg == "TIMEOUT_CANCEL_FAILED":
            booked_q, booked_px = min(leg_qty, fq), (fpx if fq > 0 else exit_ref_px)
        else:
            ids = [primary_id] if primary_id else []
            booked_q, booked_px = recover_fn(kite, symbol, leg_qty, ids, exit_ref_px)

        if is_terminal and pos.pending_exit_order_id is not None:
            pos.pending_exit_order_id = None
            pos.pending_exit_booked_qty = 0
            save_fn()
        elif not is_terminal and track_live:
            pos.pending_exit_booked_qty = booked_q
            save_fn()
        return booked_q, booked_px, verify_msg
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.error("[%s] Exit order failure for %s (%s): %s", mode, symbol, leg_reason, exc)
        placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or []) if x]
        rec_q, rec_px = recover_fn(kite, symbol, leg_qty, placed_ids, exit_ref_px)
        if mode == "LIVE" and placed_ids:
            any_unresolved = any(not cancel_unconfirmed_pending_order(order_manager, oid) for oid in placed_ids)
            if any_unresolved:
                pos.pending_exit_order_id = ",".join(placed_ids)
                pos.pending_exit_booked_qty = rec_q
                save_fn()
        return rec_q, rec_px, f"ERROR: {exc}"


def append_buyer_ledger(
    state: StockOrbDeskState,
    state_dir: Path,
    mode: str,
    pos: StockPositionState,
    symbol: str,
    qty: int,
    entry_px: float,
    exit_px: float,
    reason: str,
    pnl: float,
    now_dt: datetime,
) -> None:
    """Append a completed or partial stock-option trade row to trade_ledger.csv."""
    append_trade_ledger(
        {
            "date": state.date,
            "desk": DESK_LEDGER_NAME,
            "mode": mode,
            "direction": pos.direction,
            "instrument": symbol,
            "lots": pos.lots,
            "quantity": qty,
            "entry_time": pos.entry_time,
            "exit_time": now_dt.strftime("%H:%M:%S"),
            "entry_price": entry_px,
            "exit_price": exit_px,
            "why_taken": f"{pos.stock} ORB_4ITM ADX={pos.last_adx14:.1f}",
            "exit_reason": reason,
            "realized_pnl": pnl,
        },
        ledger_path=state_dir / "trade_ledger.csv",
    )


def finalize_exit(
    state: StockOrbDeskState,
    state_dir: Path,
    mode: str,
    pos: StockPositionState,
    symbol: str,
    total_filled: int,
    rem_qty: int,
    avg_fill_px: float,
    entry_px: float,
    reason: str,
    ref_dt: datetime,
    *,
    save_fn: Callable[[], None],
    notify_fn: Callable[[str], None],
) -> bool:
    """Book partial or final exit P&L, persist state, record ledger/diagnostics, and notify."""
    slice_pnl = round((avg_fill_px - entry_px) * total_filled, 2)
    if rem_qty > 0:
        pos.quantity = rem_qty
        pos.realized_pnl = round(pos.realized_pnl + slice_pnl, 2)
        pos.exit_pending_reason = reason
        state.realized_pnl = round(state.realized_pnl + slice_pnl, 2)
        save_fn()
        append_buyer_ledger(state, state_dir, mode, pos, symbol, total_filled, entry_px, avg_fill_px, f"{reason}_PARTIAL", slice_pnl, ref_dt)
        notify_fn(format_stock_orb_partial_exit(mode, symbol, total_filled, rem_qty))
        return False

    total_trade_pnl = round(pos.realized_pnl + slice_pnl, 2)
    pos.status, pos.quantity, pos.exit_pending_reason = "CLOSED", 0, None
    pos.pending_exit_order_id, pos.pending_exit_booked_qty = None, 0
    pos.exit_price, pos.exit_time, pos.exit_reason = avg_fill_px, ref_dt.strftime("%H:%M:%S"), reason
    pos.realized_pnl = total_trade_pnl
    state.realized_pnl = round(state.realized_pnl + slice_pnl, 2)
    save_fn()
    record_exit_diagnostic(
        state_dir,
        {
            "desk": DESK_LEDGER_NAME, "mode": mode, "stock": pos.stock, "symbol": symbol,
            "entry_price": entry_px, "exit_price": avg_fill_px, "pnl": slice_pnl,
            "total_trade_pnl": total_trade_pnl, "peak_premium": pos.peak_premium,
            "trough_premium": pos.trough_premium, "reason": reason,
        },
    )
    append_buyer_ledger(state, state_dir, mode, pos, symbol, total_filled, entry_px, avg_fill_px, reason, slice_pnl, ref_dt)
    notify_fn(format_stock_orb_exit(mode, reason, symbol, total_filled, avg_fill_px, entry_px, slice_pnl))
    return True


def fetch_ltp_batch(kite: Any, symbols: Sequence[str]) -> Dict[str, float]:
    """Fetch last_price for all non-empty symbols in one batched kite.ltp call."""
    unique_syms = list(dict.fromkeys(sym for sym in symbols if sym))
    if not unique_syms:
        return {}
    try:
        raw = kite.ltp(unique_syms) or {}
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("Failed to fetch batched LTP for %d symbols: %s", len(unique_syms), exc)
        return {}
    out: Dict[str, float] = {}
    for sym in unique_syms:
        node = raw.get(sym)
        if not isinstance(node, dict):
            continue
        try:
            px = float(node.get("last_price") or 0.0)
        except (TypeError, ValueError):
            continue
        if px > 0:
            out[sym] = px
    return out


def execute_exit_sell_legs(
    kite: Any,
    order_manager: StockOrderPort,
    state: StockOrbDeskState,
    state_dir: Path,
    mode: str,
    pos: StockPositionState,
    symbol: str,
    effective_qty: int,
    entry_px: float,
    exit_ref_px: float,
    reason: str,
    order_type: str,
    eff_buf: float,
    ref_dt: datetime,
    *,
    verify_fn: VerifyOrderFn,
    recover_fn: RecoverSlicesFn,
    save_fn: Callable[[], None],
    notify_fn: Callable[[str], None],
) -> bool:
    """Submit primary exit leg, escalate confirmed-terminal remainder to MARKET, and finalize."""
    total_filled, total_val, rem_qty = 0, 0.0, effective_qty
    fq1, px1, msg1 = attempt_sell_leg(
        kite, order_manager, mode, pos, symbol, rem_qty, exit_ref_px,
        order_type, reason, eff_buf, verify_fn=verify_fn, recover_fn=recover_fn, save_fn=save_fn,
    )
    if fq1 > 0:
        total_filled, total_val, rem_qty = fq1, fq1 * px1, max(0, rem_qty - fq1)

    if rem_qty > 0 and order_type.upper() != "MARKET" and is_exit_confirmed_terminal(msg1):
        rem_qty, extra_fq, extra_val = reconcile_rem_before_escalation(
            kite, mode, symbol, rem_qty, px1 if fq1 > 0 else exit_ref_px,
        )
        total_filled += extra_fq
        total_val += extra_val
        if rem_qty > 0:
            fq2, px2, _ = attempt_sell_leg(
                kite, order_manager, mode, pos, symbol, rem_qty, exit_ref_px,
                "MARKET", f"{reason}_MARKET_ESC", eff_buf,
                verify_fn=verify_fn, recover_fn=recover_fn, save_fn=save_fn,
            )
            if fq2 > 0:
                total_filled += fq2
                total_val += fq2 * px2
                rem_qty = max(0, rem_qty - fq2)

    if total_filled <= 0:
        return False
    return finalize_exit(
        state, state_dir, mode, pos, symbol,
        total_filled, rem_qty, round(total_val / total_filled, 2), entry_px, reason, ref_dt,
        save_fn=save_fn, notify_fn=notify_fn,
    )


def reconcile_live_positions(
    kite: Any,
    state: StockOrbDeskState,
    state_dir: Path,
    mode: str,
    ref_dt: datetime,
    *,
    save_fn: Callable[[], None],
    notify_fn: Callable[[str], None],
) -> bool:
    """Query kite.positions() once and close any LIVE positions no longer long at broker."""
    open_positions = [pos for pos in state.positions.values() if pos.status == "OPEN"]
    try:
        raw_positions = kite.positions()
    except Exception as exc:
        if is_token_error(exc):
            raise
        logger.warning("Broker position reconciliation skipped: %s", exc)
        return True

    net_positions = raw_positions.get("net", []) if isinstance(raw_positions, dict) else []
    if not isinstance(net_positions, list):
        return True
    qty_by_tsym: Dict[str, int] = {}
    for row in net_positions:
        if isinstance(row, dict) and row.get("tradingsymbol"):
            tsym = str(row["tradingsymbol"]).strip()
            qty_by_tsym[tsym] = qty_by_tsym.get(tsym, 0) + int(row.get("quantity") or 0)

    changed = False
    for pos in open_positions:
        symbol = str(pos.symbol or "")
        if qty_by_tsym.get(strip_exchange_prefix(symbol), 0) > 0:
            continue
        entry_px, open_qty = float(pos.entry_price or 0.0), int(pos.quantity or 0)
        exit_px = float(pos.current_ltp or 0.0) or entry_px
        pnl = round((exit_px - entry_px) * open_qty, 2) if (entry_px > 0 and open_qty > 0) else 0.0
        pos.status, pos.quantity, pos.exit_pending_reason = "CLOSED", 0, None
        pos.pending_exit_order_id, pos.pending_exit_booked_qty = None, 0
        pos.exit_price, pos.exit_time, pos.exit_reason = exit_px, ref_dt.strftime("%H:%M:%S"), "BROKER_RECONCILED"
        pos.realized_pnl = round(pos.realized_pnl + pnl, 2)
        state.realized_pnl = round(state.realized_pnl + pnl, 2)
        changed = True
        append_buyer_ledger(state, state_dir, mode, pos, symbol, open_qty, entry_px, exit_px, "BROKER_RECONCILED", pnl, ref_dt)
        notify_fn(format_stock_orb_broker_reconciled(symbol, pnl))

    if changed:
        save_fn()
    return any(pos.status == "OPEN" for pos in state.positions.values())


@dataclass(frozen=True)
class StepParams:
    """Resolved per-cycle execution parameters derived from overrides or StockOrbConfig."""

    lots: int
    max_concurrent: int
    target_pct: float
    sl_pct: float
    skip_0_1_dte: bool
    max_loss_rs: float
    entry_cutoff_time: time
    exit_cutoff_time: time
    use_trend_filters: bool
    min_adx: float
    use_rsi_filter: bool
    order_type: str
    limit_buffer_pct: float
    candle_buffer_sec: int
    skip_event_days: bool

    @classmethod
    def from_config(cls, cfg: StockOrbConfig, **overrides: Any) -> StepParams:
        def _pick(name: str, default: Any) -> Any:
            val = overrides.get(name)
            return default if val is None else val

        return cls(
            lots=max(1, int(_pick("lots", cfg.lots))),
            max_concurrent=max(1, int(_pick("max_concurrent", cfg.max_concurrent))),
            target_pct=float(_pick("target_pct", cfg.target_pct)),
            sl_pct=float(_pick("sl_pct", cfg.sl_pct)),
            skip_0_1_dte=bool(_pick("skip_0_1_dte", cfg.skip_0_1_dte)),
            max_loss_rs=float(_pick("max_loss_rs", cfg.max_loss_rs)),
            entry_cutoff_time=_pick("entry_cutoff_time", cfg.entry_cutoff_time),
            exit_cutoff_time=_pick("exit_cutoff_time", cfg.exit_cutoff_time),
            use_trend_filters=bool(_pick("use_trend_filters", cfg.use_trend_filters)),
            min_adx=float(_pick("min_adx", cfg.min_adx)),
            use_rsi_filter=bool(_pick("use_rsi_filter", cfg.use_rsi_filter)),
            order_type=str(_pick("order_type", cfg.order_type)).upper(),
            limit_buffer_pct=float(_pick("limit_buffer_pct", cfg.limit_buffer_pct)),
            candle_buffer_sec=int(_pick("candle_buffer_sec", cfg.candle_buffer_sec)),
            skip_event_days=bool(_pick("skip_event_days", cfg.skip_event_days)),
        )


def compute_desk_status(
    state: StockOrbDeskState,
    universe: Optional[UniverseSnapshot],
    now_t: time,
    exit_cutoff_time: time,
) -> str:
    """Compute overall multi-stock desk lifecycle status after a step cycle."""
    positions = list(state.positions.values())
    if any(p.status == "OPEN" for p in positions):
        return "OPEN"
    if any(p.status == "ENTRY_PENDING" for p in positions):
        return "ENTRY_PENDING"
    if state.skipped_event:
        return "SKIPPED_EVENT_DAY"
    if state.halted_for_day:
        return "HALTED"
    if now_t >= exit_cutoff_time:
        return "CLOSED"
    if universe is not None and universe.stocks:
        if all((p := state.positions.get(e.symbol)) is not None and p.status == "CLOSED" for e in universe.stocks):
            return "CLOSED"
    elif positions and all(p.status == "CLOSED" for p in positions):
        return "CLOSED"
    return "IDLE"


def enter_long_position(
    kite: Any,
    order_manager: StockOrderPort,
    state: StockOrbDeskState,
    mode: str,
    instruments: List[Dict[str, Any]],
    stock_sym: str,
    signal: Dict[str, Any],
    eff_lots: int,
    eff_target: float,
    eff_sl: float,
    eff_skip_dte: bool,
    eff_ot: str,
    eff_buf: float,
    ref_dt: datetime,
    *,
    verify_fn: VerifyOrderFn,
    adopt_fn: AdoptLongFn,
    save_fn: Callable[[], None],
    notify_fn: Callable[[str], None],
) -> bool:
    """Resolve 4-ITM contract, persist ENTRY_PENDING, buy option, and confirm fill."""
    existing = state.positions.get(stock_sym)
    if existing is not None and (existing.status != "IDLE" or existing.trades_today >= 1):
        return False

    try:
        contract = resolve_4itm_option_contract(
            instruments=instruments, underlying=stock_sym, spot=float(signal["spot"]),
            opt_type=str(signal["opt_type"]), today_date=ref_dt.date(), skip_0_1_dte=eff_skip_dte,
        )
    except ValueError as exc:
        logger.warning("Skipping %s entry; 4-ITM contract unavailable: %s", stock_sym, exc)
        return False

    set_order_lot_size(order_manager, contract.lot_size)
    qty = eff_lots * contract.lot_size
    ltp = fetch_ltp_batch(kite, [contract.symbol]).get(contract.symbol, 0.0)
    if ltp <= 0:
        logger.warning("[%s] Skipping %s entry: %s LTP is %.2f", mode, stock_sym, contract.symbol, ltp)
        return False

    pos = prepare_pending_position(existing, stock_sym, contract, signal, eff_lots, qty, ltp, ref_dt)
    state.positions[stock_sym] = pos
    save_fn()

    filled_ok, filled_qty, fill_px = execute_and_verify_entry(
        kite, order_manager, mode, pos, contract.symbol, qty, ltp,
        eff_ot, eff_buf, contract.tick_size, eff_target, eff_sl,
        verify_fn=verify_fn, adopt_fn=adopt_fn, save_fn=save_fn, notify_fn=notify_fn,
    )
    if not filled_ok:
        return False

    apply_open_fill(pos, filled_qty, fill_px, eff_target, eff_sl)
    save_fn()
    notify_fn(
        format_stock_orb_entry(
            mode=mode, stock=stock_sym, direction=str(signal["direction"]),
            symbol=contract.symbol, filled_qty=filled_qty, fill_px=fill_px,
            target_px=pos.target_price, sl_px=pos.sl_price, spot=float(signal.get("spot") or 0.0),
            orb_low=float(signal.get("orb_low") or 0.0), orb_high=float(signal.get("orb_high") or 0.0),
            adx14=pos.last_adx14, rsi5=pos.last_rsi5, rsi15=pos.last_rsi15,
        )
    )
    return True

