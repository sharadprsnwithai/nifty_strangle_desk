"""Intraday monitoring, leg exits, untested-leg rolling, and EOD square-off for StrangleDesk."""
from __future__ import annotations

import logging
from datetime import time as dt_time
from typing import Any, Dict, Optional, Set, Tuple

from kite.client import is_token_error
from notifications.formatters import (
    format_strangle_already_flat,
    format_strangle_completed,
    format_strangle_cutoff_exit,
    format_strangle_decay_target,
    format_strangle_exit_failed,
    format_strangle_exit_rejected,
    format_strangle_exit_timeout,
    format_strangle_incomplete_escalated_exit,
    format_strangle_leg_sl,
    format_strangle_partial_exit,
    format_strangle_portfolio_single_leg,
    format_strangle_portfolio_stop,
    format_strangle_roll,
)
from strategy.broker_utils import reconcile_pre_exit_short
from strategy.ledger import observe_premium, record_exit_diagnostic
from strategy.option_chain import _normalize_date, get_active_orb_symbols
from strategy.specs import (
    DEFAULT_DECAY_TARGET_MULT,
    DEFAULT_PORTFOLIO_MAX_LOSS_RS,
    DEFAULT_RECONCILE_INTERVAL_SEC,
    get_underlying_spec,
)

logger = logging.getLogger("strategy.desk")


def get_current_day_pnl(state: Dict[str, Any], qty: int) -> float:
    """Compute current realized day P&L from closed strangle legs and rolled P&L."""
    ce_pnl = 0.0
    pe_pnl = 0.0
    rolled_pnl = float(state.get("rolled_realized_pnl") or 0.0)
    ce = state.get("ce", {})
    pe = state.get("pe", {})
    if ce and ce.get("status") == "CLOSED" and ce.get("exit_price") is not None:
        ce_pnl = (float(ce["entry_price"]) - float(ce["exit_price"])) * qty
    if pe and pe.get("status") == "CLOSED" and pe.get("exit_price") is not None:
        pe_pnl = (float(pe["entry_price"]) - float(pe["exit_price"])) * qty
    return rolled_pnl + ce_pnl + pe_pnl


def _compute_live_pnl(state: Dict[str, Any], qty: int, ce_ltp: float, pe_ltp: float) -> Tuple[float, float, float]:
    """Compute `(ce_pnl, pe_pnl, total_strategy_pnl)` accounting for partial exit fills."""
    pnls: Dict[str, float] = {}
    for name, ltp in (("ce", ce_ltp), ("pe", pe_ltp)):
        leg = state[name]
        entry = float(leg["entry_price"])
        if leg.get("status") == "OPEN":
            done_qty = int(leg.get("exit_filled_qty") or 0)
            exit_val = float(leg["exit_price"]) if leg.get("exit_price") is not None else ltp
            pnls[name] = (entry - exit_val) * done_qty + (entry - ltp) * max(0, qty - done_qty)
        else:
            exit_val = float(leg["exit_price"]) if leg.get("exit_price") is not None else ltp
            pnls[name] = (entry - exit_val) * qty
    total = float(state.get("rolled_realized_pnl") or 0.0) + pnls["ce"] + pnls["pe"]
    return pnls["ce"], pnls["pe"], total


class StrangleMonitor:
    """Manages active intraday strangle positions through SL, decay target, rolling, and cutoff exit."""

    def __init__(self, desk: Any) -> None:
        self.desk = desk

    def _escalate_unfilled_to_market(
        self,
        leg_name: str,
        symbol: str,
        qty: int,
        still_left: int,
        total_done: int,
        exit_price: float,
        prev_exit_px: float,
        reason: str,
        leg_product: str,
        leg_state: Dict[str, Any],
        state: Dict[str, Any],
    ) -> Tuple[bool, Optional[str], float]:
        """Submit MARKET buy-to-cover for unfilled remainder; returns `(ok, order_id, avg_exit_px)`."""
        mkt_res = self.desk.order_manager.buy_to_cover(
            symbol, still_left, exit_price, reason=reason, order_type="MARKET", product=leg_product
        )
        mkt_id = mkt_res.get("order_id") if isinstance(mkt_res, dict) else None
        if not mkt_id:
            return False, None, exit_price

        mkt_st = self.desk.wait_for_order_completion(mkt_id, timeout_seconds=10, poll_seconds=1)
        mkt_filled = int(mkt_st.get("filled_quantity") or 0)
        if mkt_st.get("status") == "COMPLETE" or mkt_filled > 0:
            fill_qty = still_left if mkt_st.get("status") == "COMPLETE" and mkt_filled == 0 else mkt_filled
            if fill_qty > 0:
                mkt_px = (
                    float(mkt_st["average_price"])
                    if mkt_st.get("average_price") is not None and float(mkt_st["average_price"]) > 0
                    else exit_price
                )
                new_total = total_done + fill_qty
                prev_sum_px = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else prev_exit_px
                avg_px = round(((total_done * prev_sum_px) + (fill_qty * mkt_px)) / new_total, 2) if new_total > 0 else mkt_px
                leg_state["exit_price"] = avg_px
                leg_state["exit_filled_qty"] = new_total
                self.desk.save_state(state)
                if new_total >= qty or mkt_st.get("status") == "COMPLETE":
                    return True, mkt_id, avg_px

        cur_filled = int(leg_state.get("exit_filled_qty") or 0)
        if mkt_st.get("status") != "COMPLETE" and cur_filled < qty:
            logger.error("MARKET escalation failed or incomplete for %s (%s): %s", symbol, reason, mkt_st)
            if cur_filled > 0 and self.desk.notifier:
                self.desk.notifier.send_message(
                    format_strangle_incomplete_escalated_exit(leg_name, symbol, cur_filled, qty)
                )
            return False, mkt_id, float(leg_state.get("exit_price") or exit_price)
        return True, mkt_id, float(leg_state.get("exit_price") or exit_price)

    def _recover_exit_exception(
        self,
        exc: Exception,
        leg_name: str,
        symbol: str,
        qty: int,
        exit_price: float,
        reason: str,
        state: Dict[str, Any],
    ) -> None:
        try:
            leg_state = state.setdefault(leg_name, {})
            placed = list(getattr(exc, "placed_order_ids", None) or [])
            recovered_qty = int(leg_state.get("exit_filled_qty") or 0)
            recovered_px = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else 0.0
            recovered_value = recovered_qty * recovered_px
            newly_filled = 0
            for failed_oid in placed:
                st = self.desk.order_manager.get_order_status(str(failed_oid))
                fq = int(st.get("filled_quantity") or 0)
                if fq <= 0:
                    continue
                px = float(st.get("average_price") or 0.0) or exit_price
                recovered_value += fq * px
                newly_filled += fq
            if newly_filled > 0:
                total = recovered_qty + newly_filled
                leg_state["exit_filled_qty"] = total
                leg_state["exit_price"] = round(recovered_value / total, 2)
                self.desk.save_state(state)
                logger.critical(
                    "[LIVE] Exit for %s partially filled %d/%d qty before failing. Recorded for retry.",
                    symbol,
                    total,
                    qty,
                )
                if self.desk.notifier:
                    self.desk.notifier.send_message(
                        format_strangle_partial_exit(leg_name, symbol, total, qty, recorded=True)
                    )
        except Exception as track_err:
            logger.critical(
                "Could not record partial exit fills for %s (%s); position may be over-bought on retry: %s",
                symbol,
                leg_name.upper(),
                track_err,
            )
        logger.error("Failed to execute %s exit for %s (%s): %s", reason, leg_name.upper(), symbol, exc)
        if self.desk.notifier:
            self.desk.notifier.send_message(format_strangle_exit_failed(leg_name, symbol, reason, exc))

    def safe_exit_leg(
        self,
        leg_name: str,
        symbol: str,
        qty: int,
        exit_price: float,
        reason: str,
        order_type: str,
        limit_buffer_pct: float,
        state: Dict[str, Any],
        min_buffer_rs: float = 1.5,
        escalate_to_market: bool = False,
    ) -> bool:
        """
        Safely execute buy_to_cover for one strangle leg, persisting partial fills
        and optionally escalating unfilled limit orders to MARKET.
        """
        import strategy.strangle_desk as facade

        try:
            leg_state = state.setdefault(leg_name, {})
            trigger_time = facade.datetime.now().astimezone().isoformat()
            prev_filled = int(leg_state.get("exit_filled_qty") or 0)
            prev_exit_px = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else 0.0
            remaining_qty = max(0, qty - prev_filled)
            if remaining_qty == 0:
                leg_state["status"] = "CLOSED"
                leg_state["exit_reason"] = reason
                self.desk.save_state(state)
                return True

            leg_product = str(
                leg_state.get("product")
                or state.get("product")
                or getattr(self.desk.order_manager, "product", "MIS")
                or "MIS"
            )
            btc_kwargs: Dict[str, Any] = {
                "reason": reason,
                "order_type": order_type,
                "buffer_pct": limit_buffer_pct,
                "product": leg_product,
            }
            if min_buffer_rs > 0.0:
                btc_kwargs["min_buffer_rs"] = min_buffer_rs

            mode = getattr(self.desk.order_manager, "mode", "PAPER")
            kite_client = getattr(self.desk.order_manager, "kite", None)
            if mode == "LIVE" and kite_client is not None and hasattr(kite_client, "positions"):
                already_flat, remaining_qty = reconcile_pre_exit_short(
                    kite_client, symbol, remaining_qty, label=leg_name.upper()
                )
                if already_flat:
                    leg_state["status"] = "CLOSED"
                    leg_state["exit_reason"] = "BROKER_RECONCILED"
                    leg_state["exit_price"] = exit_price
                    leg_state["exit_time"] = facade.datetime.now().strftime("%H:%M:%S")
                    self.desk.save_state(state)
                    if self.desk.notifier:
                        self.desk.notifier.send_message(format_strangle_already_flat(leg_name, symbol, reason))
                    return True

            order_res = self.desk.order_manager.buy_to_cover(symbol, remaining_qty, exit_price, **btc_kwargs)
            order_id = order_res.get("order_id") if isinstance(order_res, dict) else None

            actual_exit_price = exit_price
            if mode == "LIVE" and order_id:
                status_res = self.desk.wait_for_order_completion(order_id, timeout_seconds=10, poll_seconds=1)
                order_status = status_res.get("status")
                if order_status == "COMPLETE":
                    fill_px = (
                        float(status_res["average_price"])
                        if status_res.get("average_price") is not None and float(status_res["average_price"]) > 0
                        else exit_price
                    )
                    total_done = prev_filled + remaining_qty
                    actual_exit_price = (
                        round(((prev_filled * prev_exit_px) + (remaining_qty * fill_px)) / total_done, 2)
                        if total_done > 0
                        else fill_px
                    )
                    leg_state["exit_filled_qty"] = total_done
                elif order_status in ("REJECTED", "CANCELLED"):
                    err_msg = status_res.get("status_message") or f"Order ended in {order_status}"
                    part_filled = int(status_res.get("filled_quantity") or 0)
                    total_done = prev_filled + part_filled
                    if part_filled > 0:
                        part_px = (
                            float(status_res["average_price"])
                            if status_res.get("average_price") is not None and float(status_res["average_price"]) > 0
                            else exit_price
                        )
                        actual_exit_price = (
                            round(((prev_filled * prev_exit_px) + (part_filled * part_px)) / total_done, 2)
                            if total_done > 0
                            else part_px
                        )
                        leg_state["exit_price"] = actual_exit_price
                        leg_state["exit_filled_qty"] = total_done
                        self.desk.save_state(state)
                    still_left = max(0, qty - total_done)
                    if still_left == 0:
                        actual_exit_price = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else exit_price
                    elif escalate_to_market and order_type.upper() != "MARKET":
                        logger.warning(
                            "Exit order %s (%s) %s (%d/%d filled). Escalating %d qty to MARKET...",
                            order_id, symbol, order_status, total_done, qty, still_left,
                        )
                        ok, esc_oid, esc_px = self._escalate_unfilled_to_market(
                            leg_name, symbol, qty, still_left, total_done, exit_price,
                            prev_exit_px, reason, leg_product, leg_state, state,
                        )
                        if not ok:
                            return False
                        order_id = esc_oid or order_id
                        actual_exit_price = esc_px
                    else:
                        logger.error("Exit order %s for %s (%s) was %s: %s", order_id, leg_name.upper(), symbol, order_status, err_msg)
                        if self.desk.notifier:
                            self.desk.notifier.send_message(
                                format_strangle_exit_rejected(leg_name, symbol, reason, str(order_status), err_msg)
                            )
                        return False
                else:
                    logger.warning("Exit order %s for %s still pending (%s) after 10s. Cancelling resting order...", order_id, symbol, order_status)
                    self.desk.order_manager.cancel_order(order_id)
                    cancel_res = self.desk.wait_for_order_completion(order_id, timeout_seconds=5, poll_seconds=1, execute_once=True)
                    filled_qty = int(cancel_res.get("filled_quantity") or 0)
                    total_done = prev_filled + filled_qty
                    if filled_qty > 0:
                        part_px = (
                            float(cancel_res["average_price"])
                            if cancel_res.get("average_price") is not None and float(cancel_res["average_price"]) > 0
                            else exit_price
                        )
                        actual_exit_price = (
                            round(((prev_filled * prev_exit_px) + (filled_qty * part_px)) / total_done, 2)
                            if total_done > 0
                            else part_px
                        )
                        leg_state["exit_price"] = actual_exit_price
                        leg_state["exit_filled_qty"] = total_done
                        self.desk.save_state(state)
                    if total_done >= qty:
                        actual_exit_price = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else exit_price
                    elif escalate_to_market and order_type.upper() != "MARKET":
                        still_left = max(0, qty - total_done)
                        logger.warning("Escalating remaining %d/%d of %s (%s) via MARKET...", still_left, qty, symbol, reason)
                        ok, esc_oid, esc_px = self._escalate_unfilled_to_market(
                            leg_name, symbol, qty, still_left, total_done, exit_price,
                            prev_exit_px, reason, leg_product, leg_state, state,
                        )
                        if not ok:
                            return False
                        order_id = esc_oid or order_id
                        actual_exit_price = esc_px
                    elif filled_qty > 0:
                        logger.warning("Exit order %s partially filled (%d/%d).", order_id, filled_qty, qty)
                        if self.desk.notifier:
                            self.desk.notifier.send_message(
                                format_strangle_partial_exit(leg_name, symbol, total_done, qty, recorded=False)
                            )
                        return False
                    else:
                        if self.desk.notifier:
                            self.desk.notifier.send_message(format_strangle_exit_timeout(leg_name, symbol))
                        return False
            else:
                leg_state["exit_filled_qty"] = qty

            leg_state["status"] = "CLOSED"
            leg_state["exit_price"] = actual_exit_price
            leg_state["exit_reason"] = reason
            if order_id:
                leg_state["exit_order_id"] = order_id
            self.desk.save_state(state)
            record_exit_diagnostic(self.desk.state_file.parent, {
                "desk": "STRANGLE", "mode": mode, "date": state.get("date"), "symbol": symbol,
                "quantity": qty, "entry_price": leg_state.get("entry_price"), "exit_price": actual_exit_price,
                "entry_time": leg_state.get("entry_time", state.get("entry_time")), "trigger_time": trigger_time,
                "trigger_quote": leg_state.get("sample_quote"), "exit_reference": exit_price, "reason": reason,
                "active_stop": leg_state.get("sl_price"),
                "observed_high": leg_state.get("observed_high"), "observed_low": leg_state.get("observed_low"),
                "portfolio_loss_trigger": state.get("portfolio_loss_trigger"),
            })
            return True
        except Exception as e:
            self._recover_exit_exception(e, leg_name, symbol, qty, exit_price, reason, state)
            return False

    def roll_untested_leg(
        self,
        leg_name: str,
        opt_type: str,
        qty: int,
        kite: Optional[Any],
        state: Dict[str, Any],
        order_type: str,
        limit_buffer_pct: float,
        order_timeout: int,
        leg_sl_pct: float = 0.70,
    ) -> bool:
        """Roll a decayed/untested leg closer to ATM spot and record its realized P&L."""
        import strategy.strangle_desk as facade

        try:
            if kite is None:
                logger.warning("Cannot roll %s leg: Kite client is None.", leg_name.upper())
                return False

            underlying = str(state.get("underlying") or "NIFTY")
            spec = get_underlying_spec(underlying)
            spot_sym = spec.spot_symbol if spec is not None else "NSE:NIFTY 50"
            step_size = spec.strike_step if spec is not None else 50.0

            spot_quote = kite.ltp([spot_sym])
            spot_ltp = float(spot_quote.get(spot_sym, {}).get("last_price") or 0.0)
            if spot_ltp <= 0:
                logger.warning("Cannot roll %s leg: invalid %s LTP (%.2f).", leg_name.upper(), spot_sym, spot_ltp)
                return False

            atm_strike = round(spot_ltp / step_size) * step_size
            target_expiry = state.get("expiry")
            norm_target_expiry = _normalize_date(target_expiry)
            instruments = kite.instruments("NFO")
            peer_orb_syms = get_active_orb_symbols(self.desk.state_file.parent, today_str=state.get("date"))
            step_dir = step_size if opt_type.upper() == "CE" else -step_size
            candidates = []
            chosen_strike = atm_strike
            for step in range(6):
                try_strike = atm_strike + step * step_dir
                step_candidates = [
                    inst for inst in instruments
                    if inst.get("name") == underlying
                    and inst.get("instrument_type") == opt_type.upper()
                    and float(inst.get("strike") or 0) == float(try_strike)
                    and (
                        not target_expiry
                        or (
                            _normalize_date(inst.get("expiry")) == norm_target_expiry
                            if norm_target_expiry is not None
                            else str(inst.get("expiry"))[:10] == str(target_expiry)[:10]
                        )
                    )
                    and inst.get("tradingsymbol") not in peer_orb_syms
                ]
                if step_candidates:
                    candidates = step_candidates
                    chosen_strike = try_strike
                    if step > 0:
                        logger.info(
                            "Roll strike collision avoided with ORB desk: shifted %s roll from %.0f to %.0f.",
                            opt_type.upper(), atm_strike, chosen_strike,
                        )
                    break
            if not candidates:
                logger.warning(
                    "Cannot roll %s leg: no NFO instrument found for %s %s %.0f (%s).",
                    leg_name.upper(), underlying, opt_type, atm_strike, target_expiry,
                )
                return False

            atm_strike = chosen_strike
            new_sym = candidates[0]["tradingsymbol"]
            new_quotes = kite.ltp([f"NFO:{new_sym}"])
            new_ltp = self.desk._extract_ltp(new_quotes, new_sym, default=0.0)
            if new_ltp <= 0:
                logger.warning("Cannot roll %s leg: invalid LTP for %s (%.2f).", leg_name.upper(), new_sym, new_ltp)
                return False

            old_leg = state.get(leg_name, {})
            old_entry = float(old_leg.get("entry_price") or 0.0)
            old_exit = float(old_leg.get("exit_price") or 0.0)
            leg_realized = (old_entry - old_exit) * qty

            leg_product = old_leg.get("product") or state.get("product") or getattr(self.desk.order_manager, "product", "MIS")
            sell_res = self.desk.order_manager.sell(
                new_sym, qty, new_ltp, order_type=order_type, buffer_pct=limit_buffer_pct, product=leg_product
            )
            order_id = sell_res.get("order_id") if isinstance(sell_res, dict) else None
            exec_px = new_ltp
            mode = getattr(self.desk.order_manager, "mode", "PAPER")
            if mode == "LIVE" and order_id:
                st = self.desk.wait_for_order_completion(order_id, timeout_seconds=order_timeout, poll_seconds=2)
                if st.get("status") not in ("COMPLETE", "REJECTED", "CANCELLED") or int(st.get("pending_quantity") or 0) > 0:
                    try:
                        self.desk.order_manager.cancel_order(order_id)
                    except Exception as cancel_err:
                        logger.warning("Cancel timed-out roll order %s failed: %s", order_id, cancel_err)
                    st = self.desk.wait_for_order_completion(order_id, timeout_seconds=5, poll_seconds=1, execute_once=True)

                filled_qty = int(st.get("filled_quantity") or 0)
                if st.get("status") != "COMPLETE" or (0 < filled_qty < qty):
                    logger.error(
                        "Roll sell order %s for %s incomplete (%s, filled=%d/%d).",
                        order_id, new_sym, st, filled_qty, qty,
                    )
                    if filled_qty > 0:
                        logger.warning("Squaring off %d partial roll fill for %s immediately.", filled_qty, new_sym)
                        self.desk.order_manager.buy_to_cover(
                            new_sym, filled_qty, new_ltp, reason="ROLL_PARTIAL_ABORT", order_type="MARKET", product=leg_product
                        )
                    return False
                if st.get("average_price") and float(st["average_price"]) > 0:
                    exec_px = float(st["average_price"])

            state["rolled_realized_pnl"] = float(state.get("rolled_realized_pnl") or 0.0) + leg_realized
            state[leg_name] = {
                "symbol": new_sym,
                "strike": float(atm_strike),
                "entry_price": exec_px,
                "entry_time": facade.datetime.now().strftime("%H:%M:%S"),
                "sl_price": round(exec_px * (1.0 + leg_sl_pct), 2),
                "target_price": round(exec_px * DEFAULT_DECAY_TARGET_MULT, 2),
                "status": "OPEN",
                "product": leg_product,
                "order_id": order_id,
            }
            state["rolled"] = True
            self.desk.save_state(state)
            logger.info(
                "Rolled %s leg to ATM %s @ Rs %.2f (New Target: Rs %.2f).",
                leg_name.upper(), new_sym, exec_px, state[leg_name]["target_price"],
            )
            if self.desk.notifier:
                self.desk.notifier.send_message(
                    format_strangle_roll(leg_name, new_sym, exec_px, state[leg_name]["target_price"])
                )
            return True
        except Exception as e:
            logger.error("Failed to roll %s leg: %s", leg_name.upper(), e)
            return False

    def _arm_cost_trail_if_needed(
        self,
        leg_name: str,
        leg_ltp: float,
        leg_entry: float,
        state: Dict[str, Any],
    ) -> None:
        state[leg_name]["cost_trail_pending"] = True
        if leg_ltp < leg_entry:
            state[leg_name]["sl_price"] = leg_entry
            state[leg_name]["cost_trail_pending"] = False
            logger.info("Trailed %s stop-loss to cost/breakeven: %.2f", leg_name.upper(), leg_entry)
        self.desk.save_state(state)

    def _handle_cutoff_tick(
        self,
        kite: Optional[Any],
        state: Dict[str, Any],
        qty: int,
        ce_sym: str,
        pe_sym: str,
        exit_time_str: str,
        order_type: str,
        limit_buffer_pct: float,
    ) -> bool:
        """Close all open legs on intraday cutoff. Returns True when both legs are CLOSED."""
        logger.info("Intraday %s cutoff reached. Closing all open strangle legs.", exit_time_str)
        quotes: Dict[str, Any] = {}
        if kite is not None:
            try:
                quotes = kite.ltp([
                    f"NFO:{ce_sym}" if ":" not in ce_sym else ce_sym,
                    f"NFO:{pe_sym}" if ":" not in pe_sym else pe_sym,
                ])
            except Exception as e:
                logger.warning("Could not fetch final quotes at cutoff: %s", e)

        ce_fallback = state["ce"].get("last_ltp") or state["ce"]["entry_price"]
        pe_fallback = state["pe"].get("last_ltp") or state["pe"]["entry_price"]
        ce_ltp = self.desk._extract_ltp(quotes, ce_sym, default=ce_fallback)
        pe_ltp = self.desk._extract_ltp(quotes, pe_sym, default=pe_fallback)

        for name, symbol in (("ce", ce_sym), ("pe", pe_sym)):
            if state[name].get("status") == "OPEN":
                price = self.desk._extract_ltp(quotes, symbol)
                state[name]["sample_quote"] = price if price > 0 else None
                observe_premium(state[name], price)

        if state["ce"].get("status") == "OPEN":
            self.desk._safe_exit_leg(
                "ce", ce_sym, qty, ce_ltp, "TIME_EXIT", order_type, limit_buffer_pct,
                state, min_buffer_rs=1.5, escalate_to_market=True,
            )
        if state["pe"].get("status") == "OPEN":
            self.desk._safe_exit_leg(
                "pe", pe_sym, qty, pe_ltp, "TIME_EXIT", order_type, limit_buffer_pct,
                state, min_buffer_rs=1.5, escalate_to_market=True,
            )

        if state["ce"].get("status") == "CLOSED" and state["pe"].get("status") == "CLOSED":
            total_day_pnl = self.desk._get_current_day_pnl(state, qty)
            state["status"] = "COMPLETED"
            state["realized_pnl"] = total_day_pnl
            self.desk._record_completed_ledger(state)
            self.desk.save_state(state)
            if self.desk.notifier:
                ce_fin = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else ce_ltp
                pe_fin = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else pe_ltp
                self.desk.notifier.send_message(
                    format_strangle_cutoff_exit(exit_time_str, ce_fin, pe_fin, total_day_pnl)
                )
            return True
        return False

    def _evaluate_portfolio_max_loss(
        self,
        state: Dict[str, Any],
        qty: int,
        ce_sym: str,
        pe_sym: str,
        ce_ltp: float,
        pe_ltp: float,
        ce_entry: float,
        pe_entry: float,
        ce_pnl: float,
        pe_pnl: float,
        total_strategy_pnl: float,
        effective_max_loss: Optional[float],
        use_leg_sl: bool,
        trail_to_cost: bool,
        order_type: str,
        limit_buffer_pct: float,
    ) -> Tuple[bool, Set[str]]:
        """Evaluate strategy-level loss cap; returns `(single_leg_exited_this_tick, attempted_exit_legs)`."""
        attempted_exit_legs: Set[str] = set()
        if effective_max_loss is None or total_strategy_pnl > -effective_max_loss:
            return False, attempted_exit_legs

        if not use_leg_sl:
            logger.warning(
                "Total strategy loss Rs %.2f >= limit Rs %.2f. Triggering immediate portfolio exit for all open legs simultaneously.",
                abs(total_strategy_pnl), effective_max_loss,
            )
            closed_ok = True
            for leg_name, sym, ltp in (("ce", ce_sym, ce_ltp), ("pe", pe_sym, pe_ltp)):
                if state[leg_name].get("status") == "OPEN":
                    attempted_exit_legs.add(leg_name)
                    if not self.desk._safe_exit_leg(
                        leg_name, sym, qty, ltp, "STRATEGY_MAX_LOSS_10K",
                        order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True,
                    ):
                        closed_ok = False
            if self.desk.notifier and closed_ok:
                total_day_pnl = self.desk._get_current_day_pnl(state, qty)
                self.desk.notifier.send_message(
                    format_strangle_portfolio_stop(
                        total_strategy_pnl,
                        effective_max_loss,
                        "Exited all open legs!",
                        total_day_pnl,
                    )
                )
            return False, attempted_exit_legs

        ce_open = state["ce"].get("status") == "OPEN"
        pe_open = state["pe"].get("status") == "OPEN"
        if ce_open and pe_open:
            lose_name, lose_sym, lose_ltp, lose_entry, lose_pnl = (
                ("ce", ce_sym, ce_ltp, ce_entry, ce_pnl)
                if ce_pnl < pe_pnl
                else ("pe", pe_sym, pe_ltp, pe_entry, pe_pnl)
            )
            win_name, win_ltp, win_entry = (
                ("pe", pe_ltp, pe_entry) if lose_name == "ce" else ("ce", ce_ltp, ce_entry)
            )
            logger.warning(
                "Combined loss Rs %.2f >= limit Rs %.2f. Exiting losing %s leg (PnL: Rs %.2f). %s remains OPEN.",
                abs(total_strategy_pnl), effective_max_loss, lose_name.upper(), lose_pnl, win_name.upper(),
            )
            attempted_exit_legs.add(lose_name)
            if self.desk._safe_exit_leg(
                lose_name, lose_sym, qty, lose_ltp, "SINGLE_LEG_10K_EXIT",
                order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True,
            ):
                if trail_to_cost and state[win_name].get("status") == "OPEN":
                    self._arm_cost_trail_if_needed(win_name, win_ltp, win_entry, state)
                if self.desk.notifier:
                    total_day_pnl = self.desk._get_current_day_pnl(state, qty)
                    lose_fin = (
                        float(state[lose_name]["exit_price"])
                        if state[lose_name].get("exit_price") is not None
                        else lose_ltp
                    )
                    lose_realized = (lose_entry - lose_fin) * qty
                    self.desk.notifier.send_message(
                        format_strangle_portfolio_single_leg(
                            total_strategy_pnl,
                            effective_max_loss,
                            lose_name.upper(),
                            lose_fin,
                            lose_realized,
                            win_name.upper(),
                            win_entry,
                            total_day_pnl,
                        )
                    )
                return True, attempted_exit_legs
            return False, attempted_exit_legs

        for leg_name, sym, ltp in (("ce", ce_sym, ce_ltp), ("pe", pe_sym, pe_ltp)):
            if state[leg_name].get("status") == "OPEN":
                attempted_exit_legs.add(leg_name)
                if self.desk._safe_exit_leg(
                    leg_name, sym, qty, ltp, "STRATEGY_MAX_LOSS_10K",
                    order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True,
                ):
                    if self.desk.notifier:
                        total_day_pnl = self.desk._get_current_day_pnl(state, qty)
                        self.desk.notifier.send_message(
                            format_strangle_portfolio_stop(
                                total_strategy_pnl,
                                effective_max_loss,
                                f"Exited remaining {leg_name.upper()} leg!",
                                total_day_pnl,
                            )
                        )
        return False, attempted_exit_legs

    def _evaluate_individual_legs(
        self,
        kite: Optional[Any],
        state: Dict[str, Any],
        qty: int,
        ce_sym: str,
        pe_sym: str,
        ce_ltp: float,
        pe_ltp: float,
        ce_entry: float,
        pe_entry: float,
        attempted_exit_legs: Set[str],
        use_leg_sl: bool,
        leg_sl_pct: float,
        trail_to_cost: bool,
        roll_untested: bool,
        order_type: str,
        limit_buffer_pct: float,
        order_timeout: int,
    ) -> None:
        for l_name, l_ltp, l_entry in (("ce", ce_ltp, ce_entry), ("pe", pe_ltp, pe_entry)):
            leg_d = state[l_name]
            cur_sl = float(leg_d["sl_price"]) if leg_d.get("sl_price") is not None else l_entry
            if leg_d.get("status") == "OPEN" and leg_d.get("cost_trail_pending") and cur_sl > l_entry:
                if l_ltp < l_entry:
                    leg_d["sl_price"] = l_entry
                    leg_d["cost_trail_pending"] = False
                    self.desk.save_state(state)
                    logger.info("Locked pending cost trail for %s @ Rs %.2f", l_name.upper(), l_entry)

        leg_configs = (
            ("ce", "pe", "CE", ce_sym, ce_ltp, ce_entry, pe_sym, pe_ltp, pe_entry),
            ("pe", "ce", "PE", pe_sym, pe_ltp, pe_entry, ce_sym, ce_ltp, ce_entry),
        )
        for leg_name, other_name, opt_type, sym, ltp, leg_entry, other_sym, other_ltp, other_entry in leg_configs:
            if state[leg_name].get("status") != "OPEN" or leg_name in attempted_exit_legs:
                continue
            leg_label = leg_name.upper()
            other_label = other_name.upper()
            leg_sl = state[leg_name].get("sl_price")
            leg_target = state[leg_name].get("target_price")

            if use_leg_sl and leg_sl is not None and ltp >= leg_sl:
                logger.warning("%s Stop-Loss hit! LTP: %.2f >= SL: %.2f. Exiting %s leg only.", leg_label, ltp, leg_sl, leg_label)
                sl_retry = int(state[leg_name].get("sl_retry_count") or 0)
                if self.desk._safe_exit_leg(
                    leg_name, sym, qty, ltp, "STOP_LOSS", order_type, limit_buffer_pct,
                    state, min_buffer_rs=1.5, escalate_to_market=(sl_retry >= 1),
                ):
                    if trail_to_cost and state[other_name].get("status") == "OPEN":
                        if state[other_name].get("symbol") != other_sym:
                            other_entry = float(state[other_name].get("entry_price") or other_entry)
                            other_ltp = float(state[other_name].get("last_ltp") or other_entry)
                        self._arm_cost_trail_if_needed(other_name, other_ltp, other_entry, state)
                    if self.desk.notifier:
                        leg_fin = float(state[leg_name]["exit_price"]) if state[leg_name].get("exit_price") is not None else ltp
                        leg_pnl = (leg_entry - leg_fin) * qty
                        total_day_pnl = self.desk._get_current_day_pnl(state, qty)
                        trail_note = (
                            f"\n{other_label} leg stop loss trailed to cost (₹{other_entry:.2f})."
                            if (trail_to_cost and state[other_name].get("status") == "OPEN" and state[other_name].get("sl_price") == other_entry)
                            else ""
                        )
                        self.desk.notifier.send_message(
                            format_strangle_leg_sl(
                                leg_label, sym, leg_fin, float(leg_sl), other_label, trail_note, leg_pnl, total_day_pnl
                            )
                        )
                else:
                    state[leg_name]["sl_retry_count"] = sl_retry + 1
                    self.desk.save_state(state)

            elif leg_target is not None and ltp <= leg_target:
                logger.info("%s Decay Target reached! LTP: %.2f <= Target: %.2f.", leg_label, ltp, leg_target)
                if self.desk._safe_exit_leg(
                    leg_name, sym, qty, ltp, "DECAY_TARGET", order_type, limit_buffer_pct, state, min_buffer_rs=1.5
                ):
                    closed_leg_entry = leg_entry
                    leg_fin = float(state[leg_name]["exit_price"]) if state[leg_name].get("exit_price") is not None else ltp
                    if state[other_name].get("status") == "OPEN":
                        comb_pnl = (
                            ((closed_leg_entry - leg_fin) + (other_entry - other_ltp)) * qty
                            + float(state.get("rolled_realized_pnl") or 0.0)
                        )
                        if roll_untested and comb_pnl <= 0 and not state.get("rolled"):
                            rolled_ok = self.desk._roll_untested_leg(
                                leg_name, opt_type, qty, kite, state, order_type, limit_buffer_pct,
                                order_timeout, leg_sl_pct=leg_sl_pct,
                            )
                            if not rolled_ok and not use_leg_sl:
                                self.desk._safe_exit_leg(
                                    other_name, other_sym, qty, other_ltp, "CO_TARGET_EXIT",
                                    order_type, limit_buffer_pct, state, min_buffer_rs=1.5,
                                )
                        elif not use_leg_sl:
                            self.desk._safe_exit_leg(
                                other_name, other_sym, qty, other_ltp, "CO_TARGET_EXIT",
                                order_type, limit_buffer_pct, state, min_buffer_rs=1.5,
                            )
                    if self.desk.notifier:
                        leg_pnl = (closed_leg_entry - leg_fin) * qty
                        total_day_pnl = self.desk._get_current_day_pnl(state, qty)
                        self.desk.notifier.send_message(
                            format_strangle_decay_target(leg_label, sym, leg_fin, float(leg_target), leg_pnl, total_day_pnl)
                        )

    def run_monitoring_loop(
        self,
        state: Dict[str, Any],
        kite: Optional[Any],
        mode: str,
        underlying: str,
        lots: int,
        poll_seconds: int,
        execute_once: bool,
        strategy_max_loss: Optional[float],
        use_leg_sl: bool,
        leg_sl_pct: float,
        trail_to_cost: bool,
        roll_untested: bool,
        order_type: str,
        limit_buffer_pct: float,
        order_timeout: int,
        exit_time_str: str,
        check_market_hours: bool,
        ignore_holidays: bool,
    ) -> Dict[str, Any]:
        """Monitor active open legs until COMPLETED, reconciled flat, or execute_once returns."""
        import strategy.strangle_desk as facade

        if kite is None:
            kite = getattr(self.desk.order_manager, "kite", None)

        exit_h, exit_m = map(int, exit_time_str.split(":"))
        cutoff_time = dt_time(exit_h, exit_m)
        last_intraday_reconcile_ts = facade.time.time()
        qty = int(state.get("quantity") or (lots * int(state.get("lot_size") or 65)))

        while state.get("status") == "OPEN":
            ce_sym = state["ce"]["symbol"]
            pe_sym = state["pe"]["symbol"]

            if (
                mode == "LIVE"
                and kite is not None
                and not execute_once
                and (facade.time.time() - last_intraday_reconcile_ts) >= DEFAULT_RECONCILE_INTERVAL_SEC
            ):
                kite, reconciled = self.desk._reconcile_broker_safely(
                    kite, state, underlying=underlying, leg_sl_pct=leg_sl_pct,
                    check_market_hours=check_market_hours, ignore_holidays=ignore_holidays,
                )
                if isinstance(reconciled, dict):
                    state = reconciled
                last_intraday_reconcile_ts = facade.time.time()
                if state.get("status") != "OPEN":
                    break

            if facade.datetime.now().time() >= cutoff_time:
                done = self._handle_cutoff_tick(
                    kite, state, qty, ce_sym, pe_sym, exit_time_str, order_type, limit_buffer_pct
                )
                if done or execute_once:
                    break
                facade.time.sleep(poll_seconds)
                continue

            if kite is None:
                raise ValueError("KiteConnect instance required to poll live quotes.")

            symbols_to_query = [
                f"NFO:{ce_sym}" if ":" not in ce_sym else ce_sym,
                f"NFO:{pe_sym}" if ":" not in pe_sym else pe_sym,
            ]
            try:
                quotes = kite.ltp(symbols_to_query)
            except Exception as e:
                if is_token_error(e):
                    logger.warning("Token error during live quote polling (%s). Refreshing session...", e)
                    try:
                        kite = self.desk._ensure_kite_session(kite, force_login=True)
                        quotes = kite.ltp(symbols_to_query)
                    except Exception as retry_err:
                        logger.error("Failed to fetch live quotes after re-authentication: %s", retry_err)
                        if execute_once:
                            break
                        facade.time.sleep(poll_seconds)
                        continue
                else:
                    logger.error("Failed to fetch live quotes: %s", e)
                    if execute_once:
                        break
                    facade.time.sleep(poll_seconds)
                    continue

            ce_ltp = self.desk._extract_ltp(quotes, ce_sym, default=state["ce"].get("last_ltp") or state["ce"]["entry_price"])
            pe_ltp = self.desk._extract_ltp(quotes, pe_sym, default=state["pe"].get("last_ltp") or state["pe"]["entry_price"])
            for name, symbol in (("ce", ce_sym), ("pe", pe_sym)):
                if state[name].get("status") == "OPEN":
                    price = self.desk._extract_ltp(quotes, symbol)
                    state[name]["sample_quote"] = price if price > 0 else None
                    observe_premium(state[name], price)
            state["portfolio_loss_trigger"] = strategy_max_loss
            state["ce"]["last_ltp"] = ce_ltp
            state["pe"]["last_ltp"] = pe_ltp

            ce_entry = float(state["ce"]["entry_price"])
            pe_entry = float(state["pe"]["entry_price"])
            ce_pnl, pe_pnl, total_strategy_pnl = _compute_live_pnl(state, qty, ce_ltp, pe_ltp)
            logger.info(
                "Tick | CE (%s): LTP=%.2f, P&L=Rs %.2f [%s] | PE (%s): LTP=%.2f, P&L=Rs %.2f [%s] | Total Strangle P&L=Rs %.2f",
                ce_sym, ce_ltp, ce_pnl, state["ce"].get("status"),
                pe_sym, pe_ltp, pe_pnl, state["pe"].get("status"),
                total_strategy_pnl,
            )

            if strategy_max_loss is None:
                effective_max_loss: Optional[float] = DEFAULT_PORTFOLIO_MAX_LOSS_RS
            elif strategy_max_loss <= 0:
                effective_max_loss = None
            else:
                effective_max_loss = strategy_max_loss

            single_leg_exited_this_tick, attempted_exit_legs = self._evaluate_portfolio_max_loss(
                state, qty, ce_sym, pe_sym, ce_ltp, pe_ltp, ce_entry, pe_entry,
                ce_pnl, pe_pnl, total_strategy_pnl, effective_max_loss,
                use_leg_sl, trail_to_cost, order_type, limit_buffer_pct,
            )

            if not single_leg_exited_this_tick:
                self._evaluate_individual_legs(
                    kite, state, qty, ce_sym, pe_sym, ce_ltp, pe_ltp, ce_entry, pe_entry,
                    attempted_exit_legs, use_leg_sl, leg_sl_pct, trail_to_cost, roll_untested,
                    order_type, limit_buffer_pct, order_timeout,
                )

            if state["ce"].get("status") == "CLOSED" and state["pe"].get("status") == "CLOSED":
                logger.info("Both strangle legs closed. Marking session as COMPLETED.")
                state["status"] = "COMPLETED"
                gross_pnl = self.desk._get_current_day_pnl(state, qty)
                state["realized_pnl"] = gross_pnl
                self.desk._record_completed_ledger(state)
                if self.desk.notifier:
                    ce_fin = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else float(state["ce"]["entry_price"])
                    pe_fin = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else float(state["pe"]["entry_price"])
                    self.desk.notifier.send_message(
                        format_strangle_completed(
                            state["ce"].get("exit_reason"),
                            (float(state["ce"]["entry_price"]) - ce_fin) * qty,
                            state["pe"].get("exit_reason"),
                            (float(state["pe"]["entry_price"]) - pe_fin) * qty,
                            gross_pnl,
                        )
                    )

            self.desk.save_state(state)

            if execute_once or state.get("status") == "COMPLETED":
                if execute_once:
                    logger.info("execute_once=True: exiting monitoring loop after single evaluation.")
                break

            facade.time.sleep(poll_seconds)

        return state
