"""Broker position reconciliation and residual short recovery for StrangleDesk."""
from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from kite.client import is_token_error
from notifications.formatters import format_strangle_re_adopted
from strategy.option_chain import _normalize_date, get_active_orb_symbols, resolve_target_expiry
from strategy.protocols import set_order_lot_size
from strategy.specs import DEFAULT_DECAY_TARGET_MULT

logger = logging.getLogger("strategy.desk")


class StrangleReconciler:
    """Synchronizes local strangle state with live broker positions on Kite."""

    def __init__(self, desk: Any) -> None:
        self.desk = desk

    def reopen_residual_legs(
        self,
        state: Dict[str, Any],
        net_map: Dict[str, Dict[str, Any]],
        leg_sl_pct: float = 0.50,
    ) -> bool:
        """
        Re-adopt any short legs still open at the broker after an interrupted or
        aborted entry so the monitoring loop protects them instead of abandoning risk.
        """
        eff_sl_pct = float(state["leg_sl_pct"]) if state.get("leg_sl_pct") is not None else leg_sl_pct
        reopened = False
        max_broker_qty = 0
        for leg_name in ("ce", "pe"):
            leg = state.get(leg_name) or {}
            symbol = leg.get("symbol")
            if not symbol:
                continue
            broker_pos = net_map.get(symbol) or {}
            broker_qty = abs(int(broker_pos.get("quantity") or 0))
            if broker_qty <= 0:
                continue
            max_broker_qty = max(max_broker_qty, broker_qty)
            if leg.get("status") == "OPEN":
                continue
            entry_px = float(broker_pos.get("average_price") or leg.get("entry_price") or 0.0)
            if entry_px <= 0:
                entry_px = float(broker_pos.get("last_price") or 0.0)
            state[leg_name] = {
                "symbol": symbol,
                "strike": leg.get("strike"),
                "entry_price": entry_px,
                "sl_price": round(entry_px * (1.0 + eff_sl_pct), 2),
                "target_price": round(entry_px * DEFAULT_DECAY_TARGET_MULT, 2),
                "status": "OPEN",
                "product": broker_pos.get("product") or leg.get("product"),
                "order_id": leg.get("order_id"),
                "exit_price": None,
                "exit_reason": None,
            }
            reopened = True
            logger.critical(
                "Reconciliation: %s leg %s is STILL SHORT %d qty at the broker after a %s session. "
                "Re-adopted for management (entry %.2f, SL %.2f, target %.2f).",
                leg_name.upper(),
                symbol,
                broker_qty,
                state.get("status"),
                entry_px,
                state[leg_name]["sl_price"],
                state[leg_name]["target_price"],
            )
            if self.desk.notifier:
                self.desk.notifier.send_message(
                    format_strangle_re_adopted(leg_name, symbol, broker_qty, state[leg_name]["sl_price"])
                )
        if reopened:
            for leg_name in ("ce", "pe"):
                leg = state.get(leg_name) or {}
                if leg.get("symbol") and leg.get("status") != "OPEN":
                    leg["status"] = "CLOSED"
                    leg["exit_reason"] = leg.get("exit_reason") or "NOT_FILLED"
                    if leg.get("exit_price") is None:
                        leg["entry_price"] = 0.0
                        leg["exit_price"] = 0.0
            state["status"] = "OPEN"
            state["leg_sl_pct"] = eff_sl_pct
            state.pop("reason", None)
            if max_broker_qty > 0:
                state["quantity"] = max(int(state.get("quantity") or 0), max_broker_qty)
        return reopened

    @staticmethod
    def _reconcile_closed_leg_if_needed(
        leg: Dict[str, Any],
        leg_label: str,
        sym: Optional[str],
        net_map: Dict[str, Dict[str, Any]],
    ) -> Tuple[bool, bool]:
        """Mark a single leg CLOSED if flat on Kite; returns `(is_closed_at_broker, changed)`."""
        broker_pos = net_map.get(sym, {}) if sym else {}
        is_closed = broker_pos.get("quantity", 0) == 0
        if not (is_closed and leg.get("status") == "OPEN"):
            return is_closed, False

        broker_buy_px = float(broker_pos.get("buy_price") or 0.0)
        reconciled_px = (
            broker_buy_px
            or float(broker_pos.get("last_price") or 0.0)
            or float(leg.get("last_ltp") or 0.0)
            or float(leg.get("entry_price") or 0.0)
        )
        leg["status"] = "CLOSED"
        leg["exit_reason"] = "BROKER_RECONCILED"
        has_partial_exit = int(leg.get("exit_filled_qty") or 0) > 0
        if (leg.get("exit_price") is None or (has_partial_exit and broker_buy_px > 0)) and reconciled_px > 0:
            leg["exit_price"] = reconciled_px
        logger.info(
            "Reconciliation: %s leg %s is flat on Kite. Marked CLOSED (@ %.2f).",
            leg_label,
            sym,
            leg.get("exit_price") or 0.0,
        )
        return True, True

    def _reconcile_existing_session(
        self,
        state: Dict[str, Any],
        net_map: Dict[str, Dict[str, Any]],
        eff_sl_pct: float,
    ) -> Dict[str, Any]:
        if state.get("status") in ("ABORTED", "ENTRY_PENDING"):
            if self.desk._reopen_residual_legs(state, net_map, leg_sl_pct=eff_sl_pct):
                self.desk.save_state(state)
                return state
            if state.get("status") == "ENTRY_PENDING":
                logger.warning("Pending strangle entry found flat at broker; marking ABORTED.")
                state["status"] = "ABORTED"
                state["reason"] = "ENTRY_PENDING_FLAT_AT_BROKER"
                self.desk.save_state(state)
                return state

        ce_leg = state.get("ce") or {}
        pe_leg = state.get("pe") or {}
        ce_closed, ce_changed = self._reconcile_closed_leg_if_needed(ce_leg, "CE", ce_leg.get("symbol"), net_map)
        pe_closed, pe_changed = self._reconcile_closed_leg_if_needed(pe_leg, "PE", pe_leg.get("symbol"), net_map)
        changed = ce_changed or pe_changed

        if ce_closed and pe_closed:
            state["status"] = "COMPLETED"
            qty = int(state.get("quantity") or 0)
            if qty > 0:
                state["realized_pnl"] = self.desk._get_current_day_pnl(state, qty)
            self.desk._record_completed_ledger(state, "BROKER_RECONCILED")
            changed = True
            logger.warning("Reconciliation: Both strangle legs are closed on Kite. Synchronizing local state to COMPLETED.")

        if changed:
            self.desk.save_state(state)
        return state

    def _adopt_orphan_strangle(
        self,
        kite: Any,
        net_positions: List[Dict[str, Any]],
        target_expiry: Optional[date],
        underlying: str,
        today_str: str,
        today_date: date,
        eff_sl_pct: float,
    ) -> Optional[Dict[str, Any]]:
        has_candidate = any(
            p.get("exchange") == "NFO" and int(p.get("quantity", 0)) < 0 for p in net_positions
        )
        if not has_candidate:
            return None

        instruments = kite.instruments("NFO")
        if target_expiry is not None:
            candidate_expiries = [target_expiry]
        else:
            default_exp = resolve_target_expiry(instruments, underlying=underlying)
            candidate_expiries = [today_date, default_exp] if today_date != default_exp else [default_exp]

        peer_orb_syms = get_active_orb_symbols(self.desk.state_file.parent, today_str=today_str)
        for scan_expiry in candidate_expiries:
            inst_map = {
                i["tradingsymbol"]: i
                for i in instruments
                if i.get("name") == underlying and _normalize_date(i.get("expiry")) == scan_expiry
            }
            open_ce: List[Dict[str, Any]] = []
            open_pe: List[Dict[str, Any]] = []
            for p in net_positions:
                sym = p.get("tradingsymbol", "")
                qty = p.get("quantity", 0)
                if sym in peer_orb_syms:
                    continue
                if p.get("exchange") == "NFO" and sym in inst_map and qty < 0:
                    inst = inst_map[sym]
                    leg_info = {
                        "symbol": sym,
                        "strike": float(inst.get("strike", 0.0)),
                        "quantity": abs(qty),
                        "product": p.get("product", "MIS"),
                        "entry_price": float(p.get("average_price") or p.get("sell_price") or 0.0),
                        "lot_size": int(inst.get("lot_size", 65)),
                    }
                    if inst.get("instrument_type") == "CE":
                        open_ce.append(leg_info)
                    elif inst.get("instrument_type") == "PE":
                        open_pe.append(leg_info)

            if not (open_ce and open_pe):
                continue
            if len(open_ce) > 1 or len(open_pe) > 1 or open_ce[0]["quantity"] != open_pe[0]["quantity"]:
                logger.warning(
                    "Reconciliation: Skipping non-strangle/mismatched short positions for expiry %s "
                    "(CE legs=%d qty=%s, PE legs=%d qty=%s).",
                    scan_expiry,
                    len(open_ce),
                    [x["quantity"] for x in open_ce],
                    len(open_pe),
                    [x["quantity"] for x in open_pe],
                )
                continue

            ce_leg = open_ce[0]
            pe_leg = open_pe[0]
            qty = ce_leg["quantity"]
            lot_size = ce_leg["lot_size"]
            set_order_lot_size(self.desk.order_manager, lot_size)
            total_lots = qty // lot_size

            ce_entry = ce_leg["entry_price"]
            pe_entry = pe_leg["entry_price"]
            ce_sl = round(ce_entry * (1.0 + eff_sl_pct), 2)
            ce_tgt = round(ce_entry * DEFAULT_DECAY_TARGET_MULT, 2)
            pe_sl = round(pe_entry * (1.0 + eff_sl_pct), 2)
            pe_tgt = round(pe_entry * DEFAULT_DECAY_TARGET_MULT, 2)

            logger.info(
                "Reconciliation: Found open broker strangle positions on Kite (%s): "
                "CE %s x %d @ Rs %.2f [%s] (SL: %.2f, Tgt: %.2f), "
                "PE %s x %d @ Rs %.2f [%s] (SL: %.2f, Tgt: %.2f). Adopting into active state.",
                scan_expiry,
                ce_leg["symbol"], qty, ce_entry, ce_leg["product"], ce_sl, ce_tgt,
                pe_leg["symbol"], qty, pe_entry, pe_leg["product"], pe_sl, pe_tgt,
            )

            adopted = {
                "status": "OPEN",
                "mode": getattr(self.desk.order_manager, "mode", "LIVE"),
                "date": today_str,
                "underlying": underlying,
                "expiry": str(scan_expiry),
                "lots": total_lots,
                "lot_size": lot_size,
                "leg_sl_pct": eff_sl_pct,
                "quantity": qty,
                "product": ce_leg["product"],
                "ce": {
                    "symbol": ce_leg["symbol"],
                    "strike": ce_leg["strike"],
                    "entry_price": ce_entry,
                    "sl_price": ce_sl,
                    "target_price": ce_tgt,
                    "status": "OPEN",
                    "product": ce_leg["product"],
                    "order_id": None,
                    "exit_price": None,
                    "exit_reason": None,
                },
                "pe": {
                    "symbol": pe_leg["symbol"],
                    "strike": pe_leg["strike"],
                    "entry_price": pe_entry,
                    "sl_price": pe_sl,
                    "target_price": pe_tgt,
                    "status": "OPEN",
                    "product": pe_leg["product"],
                    "order_id": None,
                    "exit_price": None,
                    "exit_reason": None,
                },
            }
            self.desk.save_state(adopted)
            return adopted
        return None

    def reconcile_with_broker(
        self,
        kite: Optional[Any] = None,
        state: Optional[Dict[str, Any]] = None,
        target_expiry: Optional[date] = None,
        underlying: str = "NIFTY",
        leg_sl_pct: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Reconcile persisted strangle state with live Kite net positions."""
        import strategy.strangle_desk as facade

        if kite is None:
            kite = getattr(self.desk.order_manager, "kite", None)
        if kite is None:
            return state
        if state is None:
            state = self.desk.load_state()

        eff_sl_pct = (
            float(leg_sl_pct)
            if leg_sl_pct is not None
            else float(state["leg_sl_pct"])
            if (isinstance(state, dict) and state.get("leg_sl_pct") is not None)
            else 0.50
        )

        try:
            raw_pos = kite.positions()
            net_positions = raw_pos.get("net", []) if isinstance(raw_pos, dict) else []
            net_map = {
                p.get("tradingsymbol", ""): p
                for p in net_positions
                if p.get("exchange") == "NFO"
            }

            now_dt = facade.datetime.now()
            today_str = now_dt.strftime("%Y-%m-%d")

            if not net_positions:
                logger.warning(
                    "Reconciliation: Kite returned an empty net-position list. Skipping closed-leg "
                    "inference this cycle to avoid abandoning live short legs."
                )
                return state

            if (
                state is not None
                and state.get("date") == today_str
                and state.get("status") in ("OPEN", "ABORTED", "ENTRY_PENDING")
            ):
                return self._reconcile_existing_session(state, net_map, eff_sl_pct)

            if (
                state is None
                or state.get("date") != today_str
                or (
                    state.get("status") not in ("OPEN", "COMPLETED", "ABORTED")
                    and not str(state.get("status", "")).startswith("SKIPPED_")
                )
            ):
                adopted = self._adopt_orphan_strangle(
                    kite, net_positions, target_expiry, underlying, today_str, now_dt.date(), eff_sl_pct
                )
                if adopted is not None:
                    return adopted
            return state
        except Exception as e:
            if is_token_error(e):
                raise
            err_str = str(e).lower()
            if "too many requests" in err_str or "429" in err_str:
                logger.warning("Broker position reconciliation rate-limited by Kite (Too many requests). Backing off.")
            else:
                logger.warning("Broker position reconciliation failed: %s", e)
            return state

    def reconcile_safely(
        self,
        kite: Optional[Any],
        state: Optional[Dict[str, Any]],
        underlying: str = "NIFTY",
        leg_sl_pct: Optional[float] = None,
        check_market_hours: bool = False,
        ignore_holidays: bool = False,
    ) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
        """Reconcile with broker, refreshing Kite session once on TokenException."""
        try:
            return kite, self.desk.reconcile_with_broker(
                kite, state, underlying=underlying, leg_sl_pct=leg_sl_pct
            )
        except Exception as e:
            if is_token_error(e):
                logger.warning("Token error during broker reconciliation (%s). Refreshing session...", e)
                kite = self.desk._ensure_kite_session(
                    kite,
                    force_login=True,
                    check_market_hours=check_market_hours,
                    ignore_holidays=ignore_holidays,
                )
                try:
                    return kite, self.desk.reconcile_with_broker(
                        kite, state, underlying=underlying, leg_sl_pct=leg_sl_pct
                    )
                except Exception as retry_err:
                    logger.warning("Broker reconciliation retry failed after session refresh: %s", retry_err)
                    return kite, state
            logger.warning("Broker reconciliation failed: %s", e)
            return kite, state
