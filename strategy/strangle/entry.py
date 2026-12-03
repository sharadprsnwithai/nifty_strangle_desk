"""Pre-entry regime gates, morning trend filter, and dual-leg strangle entry execution."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dt_time
from typing import Any, Dict, Optional, Tuple

from kite.client import is_token_error
from notifications.formatters import (
    format_strangle_entry,
    format_strangle_entry_abort,
    format_strangle_error,
    format_strangle_skipped_adr,
    format_strangle_skipped_event,
    format_strangle_skipped_regime,
    format_strangle_skipped_trend,
)
from strategy.models import LegState, StrangleState
from strategy.option_chain import get_active_orb_symbols
from strategy.protocols import set_order_lot_size
from strategy.specs import DEFAULT_DECAY_TARGET_MULT, get_underlying_spec

logger = logging.getLogger("strategy.desk")


def _evaluate_ohlc_range(
    open_price: float,
    high_price: float,
    low_price: float,
    threshold_pct: float,
    source: str,
) -> Tuple[bool, Dict[str, Any]]:
    range_pts = high_price - low_price
    range_pct = (range_pts / open_price) * 100.0 if open_price > 0 else 0.0
    is_triggered = range_pct >= threshold_pct
    details = {
        "open": open_price,
        "high": high_price,
        "low": low_price,
        "range_pts": round(range_pts, 2),
        "range_pct": round(range_pct, 2),
        "threshold_pct": threshold_pct,
        "triggered": is_triggered,
        "source": source,
    }
    return is_triggered, details


class StrangleEntryExecutor:
    """Validates pre-entry filters and places/rolls back dual-leg strangle entry orders."""

    def __init__(self, desk: Any) -> None:
        self.desk = desk

    def check_morning_trend_filter(
        self,
        kite: Any,
        underlying: str = "NIFTY",
        threshold_pct: float = 0.60,
        enforce_quote_window: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Inspect 09:15 to 10:00 morning price action for `underlying`.
        If `(high - low) / open >= threshold_pct`, trigger trend-day skip.
        """
        import strategy.strangle_desk as facade

        spec = get_underlying_spec(underlying)
        token = spec.index_token if spec is not None else None
        now_dt = facade.datetime.now()
        today = now_dt.date()
        from_dt = datetime.combine(today, dt_time(9, 15))
        to_dt = datetime.combine(today, dt_time(10, 0))

        try:
            if token and hasattr(kite, "historical_data"):
                candles = kite.historical_data(
                    token,
                    from_date=from_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    to_date=to_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    interval="5minute",
                )
                if candles:
                    parsed_candles = []
                    for c in candles:
                        c_dt = c.get("date")
                        if isinstance(c_dt, str):
                            try:
                                c_dt = datetime.fromisoformat(c_dt)
                            except (ValueError, TypeError):
                                c_dt = None
                        parsed_candles.append((c_dt, c))
                    valid_candles = [
                        c for c_dt, c in parsed_candles if isinstance(c_dt, datetime) and c_dt.time() < dt_time(10, 0)
                    ]
                    if not valid_candles:
                        valid_candles = [
                            c for c_dt, c in parsed_candles if isinstance(c_dt, datetime) and c_dt.time() <= dt_time(10, 5)
                        ]
                    if not valid_candles:
                        valid_candles = candles

                    open_px = float(valid_candles[0]["open"])
                    high_px = max(float(c["high"]) for c in valid_candles)
                    low_px = min(float(c["low"]) for c in valid_candles)
                    is_triggered, details = _evaluate_ohlc_range(
                        open_px, high_px, low_px, threshold_pct, source="historical_5m"
                    )
                    logger.info(
                        "Morning Trend Filter Check: Open=%.1f, High=%.1f, Low=%.1f => Range=%.1f pts (%.2f%%) "
                        "vs Threshold=%.2f%% (Triggered: %s)",
                        open_px, high_px, low_px, details["range_pts"], details["range_pct"], threshold_pct, is_triggered,
                    )
                    return is_triggered, details
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("Failed to fetch 5m candles for morning filter (%s); checking quote OHLC...", e)

        try:
            sym = spec.spot_symbol if spec is not None else f"NSE:{underlying}"
            if hasattr(kite, "quote") and (not enforce_quote_window or now_dt.time() <= dt_time(10, 15)):
                q_data = kite.quote([sym]).get(sym, {})
                ohlc = q_data.get("ohlc", {})
                open_px = float(ohlc.get("open") or 0.0)
                high_px = float(ohlc.get("high") or 0.0)
                low_px = float(ohlc.get("low") or 0.0)
                if open_px > 0.0 and high_px > 0.0 and low_px > 0.0:
                    is_triggered, details = _evaluate_ohlc_range(
                        open_px, high_px, low_px, threshold_pct, source="quote_ohlc"
                    )
                    logger.info(
                        "Morning Trend Filter (Quote OHLC): Open=%.1f, High=%.1f, Low=%.1f => Range=%.1f pts (%.2f%%) "
                        "vs Threshold=%.2f%% (Triggered: %s)",
                        open_px, high_px, low_px, details["range_pts"], details["range_pct"], threshold_pct, is_triggered,
                    )
                    return is_triggered, details
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("Quote OHLC lookup failed for morning filter: %s", e)

        return False, {"triggered": False, "reason": "No morning OHLC available"}

    def cleanup_unpaired_entry_leg(
        self,
        survivor_side: str,
        survivor_info: Dict[str, Any],
        survivor_order: Any,
        err_msg: str,
        mode: str,
        order_type: str,
        limit_buffer_pct: float,
        strikes: Dict[str, Any],
        ce_info: Dict[str, Any],
        pe_info: Dict[str, Any],
        today_str: str,
        underlying: str,
        leg_sl_pct: float,
    ) -> Dict[str, Any]:
        """Cancel or flatten a lone entry leg when its sibling leg order placement raises."""
        logger.error(err_msg)
        if self.desk.notifier:
            self.desk.notifier.send_message(format_strangle_error(err_msg))
        order_id = survivor_order.get("order_id") if isinstance(survivor_order, dict) else None
        if order_id:
            try:
                self.desk.order_manager.cancel_order(order_id)
                leg_status = self.desk.wait_for_order_completion(
                    order_id, timeout_seconds=5, poll_seconds=1, execute_once=True
                )
                filled = int(leg_status.get("filled_quantity") or 0)
                if filled > 0:
                    logger.warning(
                        "%s leg was partially/fully filled (%d qty). Buying back to close exposure...",
                        survivor_side,
                        filled,
                    )
                    leg_prod = getattr(self.desk.order_manager, "product", "MIS")
                    rb_res = self.desk.order_manager.buy_to_cover(
                        symbol=survivor_info["symbol"],
                        quantity=filled,
                        price=survivor_info["ltp"],
                        reason="ABORT_CLEANUP",
                        order_type=order_type,
                        buffer_pct=limit_buffer_pct,
                        product=leg_prod,
                    )
                    rb_id = rb_res.get("order_id") if isinstance(rb_res, dict) else None
                    if mode == "LIVE" and isinstance(rb_id, str):
                        rb_st = self.desk.wait_for_order_completion(rb_id, timeout_seconds=10, poll_seconds=1)
                        if rb_st.get("status") != "COMPLETE" and order_type.upper() != "MARKET":
                            self.desk.order_manager.cancel_order(rb_id)
                            rb_post = self.desk.wait_for_order_completion(
                                rb_id, timeout_seconds=5, poll_seconds=1, execute_once=True
                            )
                            rem_rb = max(0, filled - int(rb_post.get("filled_quantity") or 0))
                            if rem_rb > 0:
                                self.desk.order_manager.buy_to_cover(
                                    symbol=survivor_info["symbol"],
                                    quantity=rem_rb,
                                    price=survivor_info["ltp"],
                                    reason="ABORT_CLEANUP",
                                    order_type="MARKET",
                                    product=leg_prod,
                                )
            except Exception as clean_err:
                logger.error("Failed to clean up %s leg after sibling entry failure: %s", survivor_side, clean_err)

        aborted_state = {
            "status": "ABORTED",
            "reason": err_msg,
            "date": today_str,
            "underlying": underlying,
            "leg_sl_pct": leg_sl_pct,
            "expiry": str(strikes.get("expiry")) if isinstance(strikes, dict) else None,
            "ce": {"symbol": ce_info["symbol"], "strike": ce_info.get("strike"), "status": "ABORTED"},
            "pe": {"symbol": pe_info["symbol"], "strike": pe_info.get("strike"), "status": "ABORTED"},
        }
        self.desk.save_state(aborted_state)
        return aborted_state

    def evaluate_pre_entry_gates(
        self,
        kite: Optional[Any],
        today_str: str,
        underlying: str,
        dry_run: bool,
        skip_event_days: bool,
        max_adr14: float,
        enforce_regime: bool,
        morning_filter: bool,
        morning_filter_pct: float,
        check_market_hours: bool,
    ) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
        """Run event, ADR, regime, and morning trend gates before entering a fresh strangle."""
        import strategy.strangle_desk as facade

        if skip_event_days and not dry_run and underlying == "NIFTY":
            event_name = facade.event_day_name(facade.datetime.now().date(), extra_file=self.desk.event_file)
            if event_name:
                err_msg = f"NIFTY event day ({event_name}). Skipping Strangle Desk new entry today."
                logger.warning(err_msg)
                if self.desk.notifier:
                    self.desk.notifier.send_message(format_strangle_skipped_event(event_name))
                skipped_state = {
                    "status": "SKIPPED_EVENT_DAY",
                    "reason": err_msg,
                    "date": today_str,
                    "underlying": underlying,
                    "event_name": event_name,
                }
                self.desk.save_state(skipped_state)
                return kite, skipped_state

        if kite is None:
            raise ValueError("KiteConnect instance required to discover strikes and fetch live quotes.")

        kite = self.desk._ensure_kite_session(kite)

        if max_adr14 > 0 and not dry_run:
            adr14 = facade.fetch_daily_adr(kite, period=14, default_adr=0.0)
            if adr14 > max_adr14:
                err_msg = (
                    f"14-Day ADR Regime Filter triggered: NIFTY 14-day ADR is "
                    f"{adr14:.1f} pts > max {max_adr14:.0f} pts. Skipping Desk 1 Strangle today."
                )
                logger.warning(err_msg)
                if self.desk.notifier:
                    self.desk.notifier.send_message(format_strangle_skipped_adr(adr14, max_adr14))
                skipped_adr_state: Dict[str, Any] = {
                    "status": "SKIPPED_TREND_DAY",
                    "reason": err_msg,
                    "date": today_str,
                    "underlying": underlying,
                    "filter_details": {"adr14": adr14, "max_adr14": max_adr14},
                }
                self.desk.save_state(skipped_adr_state)
                return kite, skipped_adr_state

        if enforce_regime and not dry_run and underlying == "NIFTY":
            regime = self.desk.get_regime(kite=kite)
            if regime != "NON_DIRECTIONAL":
                regime = regime or "CASH_SKIP"
                reason_msg = (
                    f"10:00 AM NIFTY regime is '{regime}'. "
                    f"Skipping Strangle Desk today ({'Directional ORB active' if regime == 'DIRECTIONAL' else 'Capital preservation / High risk'})."
                )
                logger.warning(reason_msg)
                if self.desk.notifier:
                    self.desk.notifier.send_message(format_strangle_skipped_regime(regime, reason_msg))
                skip_status = "SKIPPED_CASH_REGIME" if regime == "CASH_SKIP" else f"SKIPPED_{regime}_REGIME"
                skipped_state = {
                    "status": skip_status,
                    "reason": reason_msg,
                    "date": today_str,
                    "underlying": underlying,
                    "regime": regime,
                }
                self.desk.save_state(skipped_state)
                return kite, skipped_state

        if morning_filter and not dry_run:
            filter_kwargs: Dict[str, Any] = {"underlying": underlying, "threshold_pct": morning_filter_pct}
            if check_market_hours:
                filter_kwargs["enforce_quote_window"] = True
            is_trend_day, filter_details = self.desk.check_morning_trend_filter(kite, **filter_kwargs)
            if is_trend_day:
                err_msg = (
                    f"Morning Trend Filter triggered: NIFTY 09:15-10:00 range was "
                    f"{filter_details.get('range_pts')} pts ({filter_details.get('range_pct')}%) "
                    f">= threshold {morning_filter_pct}%. Skipping session today to preserve capital."
                )
                logger.warning(err_msg)
                if self.desk.notifier:
                    self.desk.notifier.send_message(
                        format_strangle_skipped_trend(
                            filter_details.get("range_pts"),
                            filter_details.get("range_pct"),
                            morning_filter_pct,
                        )
                    )
                skipped_state = {
                    "status": "SKIPPED_TREND_DAY",
                    "reason": err_msg,
                    "date": today_str,
                    "underlying": underlying,
                    "filter_details": filter_details,
                }
                self.desk.save_state(skipped_state)
                return kite, skipped_state

        return kite, None

    def discover_strikes(
        self,
        kite: Any,
        today_str: str,
        underlying: str,
        target_price: float,
        strike_mode: str,
        atr_multiplier: float,
        lots: int,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Resolve CE/PE strikes while avoiding collisions with active ORB positions."""
        import strategy.strangle_desk as facade

        logger.info(
            "Discovering strikes (Mode: %s, ATR Mult: %.2fx, Target Price: Rs %.1f)...",
            strike_mode,
            atr_multiplier,
            target_price,
        )
        strike_kwargs: Dict[str, Any] = {
            "underlying": underlying,
            "target_price": target_price,
            "strike_mode": strike_mode,
            "atr_multiplier": atr_multiplier,
            "lots": lots,
        }
        peer_orb_syms = (
            get_active_orb_symbols(self.desk.state_file.parent, today_str=today_str)
            if underlying == "NIFTY"
            else set()
        )
        if peer_orb_syms:
            logger.info("Excluding active ORB desk symbol(s) from strangle selection: %s", sorted(peer_orb_syms))
            strike_kwargs["exclude_symbols"] = peer_orb_syms
        try:
            strikes = facade.find_strangle_strikes(kite, **strike_kwargs)
        except Exception as e:
            if is_token_error(e):
                logger.warning("Token error during strike discovery (%s). Refreshing token and retrying...", e)
                kite = self.desk._ensure_kite_session(kite, force_login=True)
                strikes = facade.find_strangle_strikes(kite, **strike_kwargs)
            else:
                raise
        return kite, strikes

    def place_and_await_dual_entry(
        self,
        kite: Any,
        strikes: Dict[str, Any],
        mode: str,
        today_str: str,
        underlying: str,
        strike_mode: str,
        atr_multiplier: float,
        leg_sl_pct: float,
        strategy_max_loss: Optional[float],
        use_leg_sl: bool,
        exit_time_str: str,
        order_type: str,
        limit_buffer_pct: float,
        order_timeout: int,
        poll_seconds: int,
        execute_once: bool,
    ) -> Tuple[Any, Dict[str, Any], bool]:
        """
        Execute dual-leg CE & PE sells with pre-order ENTRY_PENDING persistence and
        atomic rollback on partial/failed entry. Returns `(kite, state, entered_ok)`.
        """
        import strategy.strangle_desk as facade

        ce_info = strikes["ce"]
        pe_info = strikes["pe"]
        total_qty = strikes["total_quantity"]
        inst_lot_size = int(strikes.get("lot_size") or 65)
        set_order_lot_size(self.desk.order_manager, inst_lot_size)

        pending_state = {
            "status": "ENTRY_PENDING",
            "mode": mode,
            "date": today_str,
            "underlying": underlying,
            "expiry": str(strikes["expiry"]),
            "lots": strikes.get("total_lots"),
            "lot_size": inst_lot_size,
            "leg_sl_pct": leg_sl_pct,
            "portfolio_loss_trigger": strategy_max_loss,
            "quantity": total_qty,
            "entry_time": facade.datetime.now().strftime("%H:%M:%S"),
            "why_taken": f"10:00 Strangle ({strike_mode} {atr_multiplier:.2f}x) | Spot={strikes.get('spot', 0):.1f}",
            "ce": {
                "symbol": ce_info["symbol"],
                "strike": ce_info.get("strike"),
                "entry_price": ce_info["ltp"],
                "status": "ENTRY_PENDING",
            },
            "pe": {
                "symbol": pe_info["symbol"],
                "strike": pe_info.get("strike"),
                "entry_price": pe_info["ltp"],
                "status": "ENTRY_PENDING",
            },
        }
        self.desk.save_state(pending_state)

        def _place_leg_order(leg_sym: str, leg_ltp: float) -> Dict[str, Any]:
            return self.desk.order_manager.sell(
                leg_sym, total_qty, leg_ltp, order_type=order_type, buffer_pct=limit_buffer_pct
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_ce = executor.submit(_place_leg_order, ce_info["symbol"], ce_info["ltp"])
            future_pe = executor.submit(_place_leg_order, pe_info["symbol"], pe_info["ltp"])

        ce_order = None
        pe_order = None
        ce_err = None
        pe_err = None

        try:
            ce_order = future_ce.result()
        except Exception as e:
            ce_err = e

        try:
            pe_order = future_pe.result()
        except Exception as e:
            pe_err = e

        if getattr(self.desk.order_manager, "kite", None) is not None:
            kite = self.desk.order_manager.kite

        if ce_err and pe_err:
            err_msg = f"Failed to place CE entry order ({ce_info['symbol']}): {ce_err} (PE also failed: {pe_err})"
            logger.error(err_msg)
            if self.desk.notifier:
                self.desk.notifier.send_message(format_strangle_error(err_msg))
            aborted_state = {
                "status": "ABORTED",
                "reason": err_msg,
                "date": today_str,
                "underlying": underlying,
                "leg_sl_pct": leg_sl_pct,
                "expiry": str(strikes.get("expiry")) if isinstance(strikes, dict) else None,
                "ce": {"symbol": ce_info["symbol"], "strike": ce_info.get("strike"), "status": "ABORTED"},
                "pe": {"symbol": pe_info["symbol"], "strike": pe_info.get("strike"), "status": "ABORTED"},
            }
            self.desk.save_state(aborted_state)
            return kite, aborted_state, False

        if ce_err and not pe_err:
            err_msg = f"Failed to place CE entry order ({ce_info['symbol']}): {ce_err}. Squaring off PE leg..."
            aborted = self.desk._cleanup_unpaired_entry_leg(
                "PE", pe_info, pe_order, err_msg, mode, order_type, limit_buffer_pct,
                strikes, ce_info, pe_info, today_str, underlying, leg_sl_pct,
            )
            return kite, aborted, False

        if pe_err and not ce_err:
            err_msg = f"Failed to place PE entry order ({pe_info['symbol']}) after CE placed: {pe_err}. Squaring off CE leg..."
            aborted = self.desk._cleanup_unpaired_entry_leg(
                "CE", ce_info, ce_order, err_msg, mode, order_type, limit_buffer_pct,
                strikes, ce_info, pe_info, today_str, underlying, leg_sl_pct,
            )
            return kite, aborted, False

        ce_id = ce_order.get("order_id") if isinstance(ce_order, dict) else None
        pe_id = pe_order.get("order_id") if isinstance(pe_order, dict) else None
        logger.info("Placed entry orders (CE: %s, PE: %s). Waiting up to %d s for execution...", ce_id, pe_id, order_timeout)

        statuses = self.desk.wait_for_orders_completion(
            [ce_id, pe_id],
            timeout_seconds=order_timeout,
            poll_seconds=poll_seconds,
            execute_once=execute_once,
        )
        ce_status = statuses.get(ce_id, {})
        pe_status = statuses.get(pe_id, {})

        ce_filled = int(ce_status.get("filled_quantity") or 0)
        pe_filled = int(pe_status.get("filled_quantity") or 0)
        ce_done = (ce_status.get("status") == "COMPLETE") and (ce_filled == total_qty)
        pe_done = (pe_status.get("status") == "COMPLETE") and (pe_filled == total_qty)

        if not (ce_done and pe_done):
            logger.warning(
                "Entry orders failed to fully complete within %d s (CE: status=%s, filled=%d/%d; "
                "PE: status=%s, filled=%d/%d). Aborting session.",
                order_timeout,
                ce_status.get("status"), ce_filled, total_qty,
                pe_status.get("status"), pe_filled, total_qty,
            )
            if ce_status.get("status") not in ("COMPLETE", "REJECTED", "CANCELLED") or ce_status.get("pending_quantity", 0) > 0:
                self.desk.order_manager.cancel_order(ce_id)
                ce_post = self.desk.wait_for_order_completion(ce_id, timeout_seconds=5, poll_seconds=1, execute_once=True)
                ce_filled = max(ce_filled, int(ce_post.get("filled_quantity") or 0))
            if pe_status.get("status") not in ("COMPLETE", "REJECTED", "CANCELLED") or pe_status.get("pending_quantity", 0) > 0:
                self.desk.order_manager.cancel_order(pe_id)
                pe_post = self.desk.wait_for_order_completion(pe_id, timeout_seconds=5, poll_seconds=1, execute_once=True)
                pe_filled = max(pe_filled, int(pe_post.get("filled_quantity") or 0))

            exit_quotes: Dict[str, Any] = {}
            if kite is not None:
                try:
                    exit_quotes = kite.ltp([
                        f"NFO:{ce_info['symbol']}" if ":" not in ce_info["symbol"] else ce_info["symbol"],
                        f"NFO:{pe_info['symbol']}" if ":" not in pe_info["symbol"] else pe_info["symbol"],
                    ])
                except Exception as e:
                    logger.warning("Could not fetch latest quotes for abort square-off: %s", e)

            ce_exit_ltp = self.desk._extract_ltp(exit_quotes, ce_info["symbol"], default=ce_info["ltp"])
            pe_exit_ltp = self.desk._extract_ltp(exit_quotes, pe_info["symbol"], default=pe_info["ltp"])

            for leg_sym, leg_filled, leg_exit_ltp, leg_side_lbl in (
                (ce_info["symbol"], ce_filled, ce_exit_ltp, "CE"),
                (pe_info["symbol"], pe_filled, pe_exit_ltp, "PE"),
            ):
                if leg_filled <= 0:
                    continue
                abort_reason = "ABORT_PARTIAL_FILL" if leg_filled < total_qty else "ABORT_UNMATCHED_LEG"
                logger.warning("Exiting %d filled shares of %s %s (%s)", leg_filled, leg_side_lbl, leg_sym, abort_reason)
                rb_res = self.desk.order_manager.buy_to_cover(
                    leg_sym, leg_filled, leg_exit_ltp, reason=abort_reason, order_type=order_type, buffer_pct=limit_buffer_pct
                )
                rb_id = rb_res.get("order_id") if isinstance(rb_res, dict) else None
                if mode == "LIVE" and isinstance(rb_id, str):
                    rb_st = self.desk.wait_for_order_completion(rb_id, timeout_seconds=10, poll_seconds=1)
                    if rb_st.get("status") != "COMPLETE" and order_type.upper() != "MARKET":
                        self.desk.order_manager.cancel_order(rb_id)
                        rb_post = self.desk.wait_for_order_completion(
                            rb_id, timeout_seconds=5, poll_seconds=1, execute_once=True
                        )
                        rem_rb = max(0, leg_filled - int(rb_post.get("filled_quantity") or 0))
                        if rem_rb > 0:
                            self.desk.order_manager.buy_to_cover(
                                leg_sym, rem_rb, leg_exit_ltp, reason=abort_reason, order_type="MARKET"
                            )

            if self.desk.notifier:
                self.desk.notifier.send_message(
                    format_strangle_entry_abort(
                        mode=mode,
                        order_timeout=order_timeout,
                        ce_symbol=ce_info["symbol"],
                        ce_status=ce_status.get("status"),
                        ce_filled=ce_filled,
                        pe_symbol=pe_info["symbol"],
                        pe_status=pe_status.get("status"),
                        pe_filled=pe_filled,
                        total_qty=total_qty,
                    )
                )

            aborted_state = {
                "status": "ABORTED",
                "reason": "ENTRY_ORDER_TIMEOUT",
                "date": today_str,
                "underlying": underlying,
                "leg_sl_pct": leg_sl_pct,
                "expiry": str(strikes["expiry"]),
                "ce": {
                    "symbol": ce_info["symbol"],
                    "order_id": ce_id,
                    "status": ce_status.get("status"),
                    "filled_quantity": ce_filled,
                    "total_quantity": total_qty,
                },
                "pe": {
                    "symbol": pe_info["symbol"],
                    "order_id": pe_id,
                    "status": pe_status.get("status"),
                    "filled_quantity": pe_filled,
                    "total_quantity": total_qty,
                },
            }
            self.desk.save_state(aborted_state)
            return kite, aborted_state, False

        ce_exec_price = float(ce_status.get("average_price") or ce_info["ltp"])
        pe_exec_price = float(pe_status.get("average_price") or pe_info["ltp"])
        if ce_exec_price <= 0:
            ce_exec_price = ce_info["ltp"]
        if pe_exec_price <= 0:
            pe_exec_price = pe_info["ltp"]

        ce_sl = round(ce_exec_price * (1.0 + leg_sl_pct), 2)
        ce_tgt = round(ce_exec_price * DEFAULT_DECAY_TARGET_MULT, 2)
        pe_sl = round(pe_exec_price * (1.0 + leg_sl_pct), 2)
        pe_tgt = round(pe_exec_price * DEFAULT_DECAY_TARGET_MULT, 2)

        if self.desk.notifier:
            risk_cap_str = (
                f"Max Rs {strategy_max_loss:,.0f} portfolio loss"
                if (strategy_max_loss is not None and strategy_max_loss > 0)
                else "None"
            )
            exit_rule_desc = (
                f"Single-Leg {leg_sl_pct*100:.0f}% SL | Target: 80% decay | Cutoff: {exit_time_str} IST"
                if use_leg_sl
                else f"Portfolio SL: {risk_cap_str} | Target: 80% decay (both exit) | Cutoff: {exit_time_str} IST"
            )
            self.desk.notifier.send_message(
                format_strangle_entry(
                    mode=mode,
                    underlying=underlying,
                    expiry=strikes["expiry"],
                    total_qty=total_qty,
                    total_lots=strikes["total_lots"],
                    order_type=order_type,
                    limit_buffer_pct=limit_buffer_pct,
                    ce_symbol=ce_info["symbol"],
                    ce_price=ce_exec_price,
                    ce_tgt=ce_tgt,
                    pe_symbol=pe_info["symbol"],
                    pe_price=pe_exec_price,
                    pe_tgt=pe_tgt,
                    exit_rule_desc=exit_rule_desc,
                )
            )

        state = StrangleState(
            status="OPEN",
            mode=mode,
            date=today_str,
            underlying=underlying,
            expiry=str(strikes["expiry"]),
            lots=strikes["total_lots"],
            lot_size=int(strikes.get("lot_size", 65)),
            leg_sl_pct=leg_sl_pct,
            portfolio_loss_trigger=strategy_max_loss,
            quantity=total_qty,
            entry_time=facade.datetime.now().strftime("%H:%M:%S"),
            why_taken=f"10:00 Strangle ({strike_mode} {atr_multiplier:.2f}x) | Spot={strikes.get('spot', 0):.1f}",
            ce=LegState(
                symbol=ce_info["symbol"],
                strike=ce_info["strike"],
                entry_price=ce_exec_price,
                sl_price=ce_sl,
                target_price=ce_tgt,
                status="OPEN",
                order_id=ce_id,
                order_ids=ce_order["order_ids"] if isinstance(ce_order, dict) and ce_order.get("order_ids") else None,
            ),
            pe=LegState(
                symbol=pe_info["symbol"],
                strike=pe_info["strike"],
                entry_price=pe_exec_price,
                sl_price=pe_sl,
                target_price=pe_tgt,
                status="OPEN",
                order_id=pe_id,
                order_ids=pe_order["order_ids"] if isinstance(pe_order, dict) and pe_order.get("order_ids") else None,
            ),
        ).to_dict()
        self.desk.save_state(state)
        return kite, state, True
