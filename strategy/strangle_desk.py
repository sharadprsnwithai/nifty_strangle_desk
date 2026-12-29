import os
import json
import logging
import time
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from zoneinfo import ZoneInfo
from kite.client import is_token_error
from notifications.formatters import (
    format_daily_desk_plan,
    format_state_fallback_warning,
    format_strangle_already_flat,
    format_strangle_completed,
    format_strangle_cutoff_exit,
    format_strangle_decay_target,
    format_strangle_entry,
    format_strangle_entry_abort,
    format_strangle_error,
    format_strangle_exit_failed,
    format_strangle_exit_rejected,
    format_strangle_exit_timeout,
    format_strangle_incomplete_escalated_exit,
    format_strangle_leg_sl,
    format_strangle_partial_exit,
    format_strangle_portfolio_single_leg,
    format_strangle_portfolio_stop,
    format_strangle_quote_error,
    format_strangle_re_adopted,
    format_strangle_roll,
    format_strangle_skipped_adr,
    format_strangle_skipped_event,
    format_strangle_skipped_regime,
    format_strangle_skipped_trend,
)
from strategy.broker_utils import reconcile_pre_exit_short, strip_exchange_prefix
from strategy.protocols import OrderExecutionPort, clear_order_slices, register_order_slices, set_order_lot_size
from strategy.state_store import JsonStateStore
from strategy.option_chain import (
    DEFAULT_MIN_LEG_PREMIUM,
    find_strangle_strikes,
    resolve_target_expiry,
    resolve_upcoming_expiries,
    _normalize_date,
    fetch_daily_adr,
    get_active_orb_symbols,
)
from strategy.holidays import is_trading_holiday
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from notifications.telegram import TelegramNotifier

logger = logging.getLogger("strategy.desk")
_IST = ZoneInfo("Asia/Kolkata")


def _now_ist_naive() -> datetime:
    """Return naive IST datetime while preserving patched datetime.now() in tests."""
    try:
        now_val = datetime.now(_IST)
        return now_val.replace(tzinfo=None) if getattr(now_val, "tzinfo", None) is not None else now_val
    except TypeError:
        return datetime.now()


def get_default_strangle_state_file(mode: str = "LIVE") -> Path:
    env_file = os.getenv("STRANGLE_STATE_FILE")
    if env_file:
        return Path(env_file).resolve()
    filename = "paper_trades_today.json" if str(mode).upper() == "PAPER" else "trades_today.json"
    data_dir = os.getenv("DATA_DIR")
    if data_dir:
        return Path(data_dir).resolve() / filename
    return Path(__file__).resolve().parent.parent / "data" / filename


DEFAULT_STATE_FILE = get_default_strangle_state_file()


def _candle_slot_key(now_dt: datetime, interval_minutes: int) -> str:
    """Return the ISO start timestamp of the N-minute candle containing now_dt."""
    total_minutes = now_dt.hour * 60 + now_dt.minute
    slot = (total_minutes // interval_minutes) * interval_minutes
    return now_dt.replace(hour=slot // 60, minute=slot % 60, second=0, microsecond=0, tzinfo=None).isoformat()


def _has_pending_exit_retry(state: Dict[str, Any]) -> bool:
    """True when a triggered exit failed or a leg is partially exited, so it must retry on the next poll."""
    if state.get("exit_pending_retry"):
        return True
    for leg_key in ("ce", "pe"):
        leg = state.get(leg_key)
        if (
            isinstance(leg, dict)
            and leg.get("status") == "OPEN"
            and (int(leg.get("exit_filled_qty") or 0) > 0 or int(leg.get("sl_retry_count") or 0) > 0)
        ):
            return True
    return False


def _should_evaluate_candle_pnl(
    state: Dict[str, Any], now_dt: datetime, candle_interval_minutes: int
) -> Tuple[bool, Optional[str]]:
    """Gate PnL/SL/target checks to once per completed candle, unless an exit retry is pending."""
    if candle_interval_minutes <= 0:
        return True, None
    cur_slot = _candle_slot_key(now_dt, candle_interval_minutes)
    if _has_pending_exit_retry(state):
        return True, cur_slot
    last_slot = state.get("last_pnl_eval_bar")
    if last_slot and cur_slot <= str(last_slot):
        return False, cur_slot
    return True, cur_slot


class StrangleDesk:
    """Manages strategy state, persistence, recovery, and intraday execution."""

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        state_file: Optional[Path] = None,
        notifier: Optional[TelegramNotifier] = None,
        regime_file: Optional[Path | str] = None,
        regime_classifier: Optional[Any] = None,
        event_file: Optional[Path | str] = None,
    ):
        self.order_manager = order_manager
        om_mode = getattr(order_manager, "mode", "LIVE") if order_manager is not None else "LIVE"
        self.state_file = Path(state_file).resolve() if state_file else get_default_strangle_state_file(mode=om_mode)
        self.notifier = notifier
        self.regime_file = Path(regime_file) if regime_file is not None else (self.state_file.parent / "nifty_regime.json")
        self.regime_classifier = regime_classifier
        self.event_file = Path(event_file) if event_file is not None else DEFAULT_EVENT_FILE
        self._store = JsonStateStore(self.state_file, enable_fallback=True, on_fallback=self._handle_state_fallback)
        self.state: Optional[Dict[str, Any]] = None
        self._nfo_instruments_cache_date: Optional[date] = None
        self._nfo_instruments_cache: Optional[List[Dict[str, Any]]] = None

    def _get_nfo_instruments(self, kite: Any, today_d: date) -> List[Dict[str, Any]]:
        if self._nfo_instruments_cache_date == today_d and self._nfo_instruments_cache:
            return self._nfo_instruments_cache
        instruments = list(kite.instruments("NFO") or [])
        self._nfo_instruments_cache = instruments
        self._nfo_instruments_cache_date = today_d
        return instruments

    def get_regime(self, kite: Any = None, now_dt: Optional[datetime] = None) -> Optional[str]:
        """
        Check or evaluate the NIFTY regime for today.
        Returns 'DIRECTIONAL', 'NON_DIRECTIONAL', 'CASH_SKIP', or None if unresolved.
        """
        ref_dt = now_dt or datetime.now()
        today = ref_dt.date()

        if self.regime_file and self.regime_file.exists():
            try:
                data = json.loads(self.regime_file.read_text(encoding="utf-8"))
                ts = data.get("timestamp", "")
                if data.get("source") == "OPENING_RANGE_V1" and ts and datetime.fromisoformat(ts).date() == today:
                    return str(data.get("regime", "")).upper() or None
            except Exception as e:
                logger.warning("Error reading regime file %s: %s", self.regime_file, e)

        if self.regime_classifier is not None and kite is not None:
            try:
                dec = self.regime_classifier.evaluate_0945(kite=kite, now_dt=ref_dt)
                return dec.regime
            except Exception as e:
                logger.warning("Error evaluating regime via classifier in StrangleDesk: %s", e)

        return None

    def _handle_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        if self.notifier:
            try:
                self.notifier.send_message(format_state_fallback_warning(primary, err, fallback))
            except Exception as notify_err:
                logger.warning("Telegram state-fallback alert failed: %s", notify_err)

    def _get_store(self) -> JsonStateStore:
        store = getattr(self, "_store", None)
        resolved = Path(self.state_file).resolve()
        if store is None or store.state_file != resolved:
            store = JsonStateStore(resolved, enable_fallback=True, on_fallback=self._handle_state_fallback)
            self._store = store
        return store

    def _get_fallback_file(self) -> Path:
        return self._get_store().fallback_file

    def save_state(self, state: Dict[str, Any]) -> None:
        """Atomically saves strangle state to disk with fallback resilience against filesystem/mount errors."""
        self.state = state
        self._get_store().save(state)

    def load_state(self) -> Optional[Dict[str, Any]]:
        loaded = self._get_store().load()
        if loaded is None:
            return None
        self.state = loaded
        return self.state

    def clear_state(self) -> None:
        self._get_store().clear()
        self.state = None

    def _record_completed_ledger(self, state: Dict[str, Any], exit_reason: str = "") -> None:
        """Persist a completed strangle session once to trade_ledger.csv."""
        if state.get("ledger_recorded"):
            return
        ce = state.get("ce") or {}
        pe = state.get("pe") or {}
        ce_entry = float(ce.get("entry_price") or 0.0)
        pe_entry = float(pe.get("entry_price") or 0.0)
        ce_exit_raw = ce.get("exit_price")
        pe_exit_raw = pe.get("exit_price")
        ce_exit = float(ce_exit_raw) if ce_exit_raw is not None else ce_entry
        pe_exit = float(pe_exit_raw) if pe_exit_raw is not None else pe_entry
        reason = exit_reason or f"CE:{ce.get('exit_reason', 'CLOSED')} | PE:{pe.get('exit_reason', 'CLOSED')}"
        append_trade_ledger(
            {
                "date": state.get("date", ""),
                "desk": "DESK1_STRANGLE",
                "mode": state.get("mode", getattr(self.order_manager, "mode", "")),
                "direction": "STRANGLE",
                "instrument": f"{ce.get('symbol', '')} + {pe.get('symbol', '')}",
                "lots": state.get("lots", ""),
                "quantity": state.get("quantity", 0),
                "entry_time": state.get("entry_time", ""),
                "exit_time": datetime.now().strftime("%H:%M:%S"),
                "entry_price": round(ce_entry + pe_entry, 2),
                "exit_price": round(ce_exit + pe_exit, 2),
                "why_taken": state.get("why_taken", ""),
                "exit_reason": reason,
                "realized_pnl": round(float(state.get("realized_pnl") or 0.0), 2),
            },
            ledger_path=self.state_file.parent / "trade_ledger.csv",
        )
        state["ledger_recorded"] = True

    @staticmethod
    def _print_plan(
        strikes: Dict[str, Any],
        mode: str = "PAPER",
        exit_time_str: str = "15:15",
        use_leg_sl: bool = True,
        strategy_max_loss: Optional[float] = 0.0,
    ) -> None:
        ce_info = strikes["ce"]
        pe_info = strikes["pe"]
        print("\n" + "=" * 65)
        print(f"  [+] 10:00 AM NIFTY STRANGLE PLAN ({mode} MODE)")
        print("=" * 65)
        print(f"Target Expiry : {strikes['expiry']}")
        if strikes.get("switched_from_expiry"):
            min_prem = float(strikes.get("min_leg_premium") or DEFAULT_MIN_LEG_PREMIUM)
            print(
                f"Expiry Switch : Moved both legs from {strikes['switched_from_expiry']} "
                f"to next week {strikes['expiry']} (leg LTP < Rs {min_prem:.0f})"
            )
        print(f"Order Sizing  : {strikes['total_lots']} lots ({strikes['total_quantity']} qty)")
        print(f"CALL Leg      : {ce_info['symbol']} @ Rs {ce_info['ltp']:.2f} | Target: Rs {ce_info['target_price']:.2f} (80% decay)")
        print(f"PUT Leg       : {pe_info['symbol']} @ Rs {pe_info['ltp']:.2f} | Target: Rs {pe_info['target_price']:.2f} (80% decay)")
        loss_rules = []
        if use_leg_sl:
            loss_rules.append("Per-leg SL")
        if strategy_max_loss is not None and strategy_max_loss > 0:
            loss_rules.append(f"Portfolio loss stop Rs {strategy_max_loss:,.0f}")
        loss_rule_text = " + ".join(loss_rules) if loss_rules else "No loss stop"
        print(f"Exit Rules    : {loss_rule_text} | Target: 80% decay | Cutoff: {exit_time_str} IST")
        print("=" * 65 + "\n")

    @staticmethod
    def _resolve_avg_price(status_res: Dict[str, Any], fallback: float) -> float:
        """Return positive executed average_price from order status, else fallback."""
        raw_px = status_res.get("average_price")
        if raw_px is None:
            return fallback
        px = float(raw_px)
        return px if px > 0 else fallback

    @staticmethod
    def _extract_ltp(quotes: Dict[str, Any], sym: str, default: float = 0.0) -> float:
        data = quotes.get(f"NFO:{sym}") or quotes.get(sym) or {}
        if isinstance(data, dict):
            raw_ltp = data.get("last_price")
            return float(raw_ltp) if raw_ltp is not None else default
        if isinstance(data, (int, float)):
            return float(data)
        return default

    def _safe_exit_leg(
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
        Safely executes buy_to_cover for a single strangle leg.
        Tracks partial exit fills (`exit_filled_qty`) so retries never over-buy,
        verifies order completion on Kite before marking CLOSED, and optionally
        escalates unfilled exits to MARKET.
        """
        try:
            leg_state = state.setdefault(leg_name, {})
            trigger_time = _now_ist_naive().isoformat()
            prev_filled = int(leg_state.get("exit_filled_qty") or 0)
            prev_exit_px = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else 0.0
            remaining_qty = max(0, qty - prev_filled)
            if remaining_qty == 0:
                clear_order_slices(self.order_manager, leg_state.get("order_id"), leg_state.get("exit_order_id"))
                leg_state["status"] = "CLOSED"
                leg_state["exit_reason"] = reason
                leg_state.pop("exit_pending_reason", None)
                leg_state.pop("exit_order_id", None)
                leg_state.pop("exit_order_ids", None)
                leg_state.pop("exit_order_recorded_qty", None)
                self.save_state(state)
                return True

            leg_product = (
                leg_state.get("product")
                or state.get("product")
                or getattr(self.order_manager, "product", "MIS")
            )
            btc_kwargs: Dict[str, Any] = {
                "reason": reason,
                "order_type": order_type,
                "buffer_pct": limit_buffer_pct,
                "product": leg_product,
            }
            if min_buffer_rs > 0.0:
                btc_kwargs["min_buffer_rs"] = min_buffer_rs

            mode = getattr(self.order_manager, "mode", "PAPER")
            kite_client = getattr(self.order_manager, "kite", None)
            if mode == "LIVE":
                prev_exit_oid = str(leg_state.get("exit_order_id") or "")
                if prev_exit_oid:
                    register_order_slices(self.order_manager, prev_exit_oid, leg_state.get("exit_order_ids") or [])
                    prev_st = self.order_manager.get_order_status(prev_exit_oid)
                    if str(prev_st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                        self.order_manager.cancel_order(prev_exit_oid)
                        prev_st = self.wait_for_order_completion(prev_exit_oid, timeout_seconds=3, poll_seconds=1)
                    if str(prev_st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                        logger.warning(
                            "[LIVE] Prior exit order %s for %s is still non-terminal (%s); deferring new exit.",
                            prev_exit_oid, symbol, prev_st.get("status"),
                        )
                        return False
                    recorded_for_oid = int(leg_state.get("exit_order_recorded_qty") or 0)
                    oid_filled = int(prev_st.get("filled_quantity") or 0)
                    delta_filled = max(0, oid_filled - recorded_for_oid)
                    if delta_filled > 0:
                        delta_px = self._resolve_avg_price(prev_st, exit_price)
                        new_total = prev_filled + delta_filled
                        prev_exit_px = round(((prev_filled * prev_exit_px) + (delta_filled * delta_px)) / new_total, 2) if new_total > 0 else delta_px
                        prev_filled = new_total
                        leg_state["exit_price"] = prev_exit_px
                        leg_state["exit_filled_qty"] = prev_filled
                        remaining_qty = max(0, qty - prev_filled)
                    clear_order_slices(self.order_manager, prev_exit_oid)
                    leg_state.pop("exit_order_id", None)
                    leg_state.pop("exit_order_ids", None)
                    leg_state.pop("exit_order_recorded_qty", None)
                    self.save_state(state)
                    if remaining_qty == 0:
                        leg_state["status"] = "CLOSED"
                        leg_state["exit_reason"] = reason
                        leg_state.pop("exit_pending_reason", None)
                        self.save_state(state)
                        return True

            if mode == "LIVE" and kite_client is not None and hasattr(kite_client, "positions"):
                pre_exit_product = leg_product if isinstance(leg_product, str) else None
                already_flat, remaining_qty = reconcile_pre_exit_short(
                    kite_client,
                    symbol,
                    remaining_qty,
                    label=f"STRANGLE-{leg_name.upper()}",
                    product=pre_exit_product,
                )
                if already_flat:
                    clear_order_slices(self.order_manager, leg_state.get("order_id"), leg_state.get("exit_order_id"))
                    leg_state["status"] = "CLOSED"
                    leg_state["exit_reason"] = "BROKER_RECONCILED"
                    blended_flat_px = (
                        round(((prev_filled * prev_exit_px) + (max(0, qty - prev_filled) * exit_price)) / qty, 2)
                        if (prev_filled > 0 and prev_exit_px > 0 and qty > 0)
                        else exit_price
                    )
                    leg_state["exit_price"] = blended_flat_px
                    leg_state["exit_time"] = _now_ist_naive().strftime("%H:%M:%S")
                    leg_state.pop("exit_pending_reason", None)
                    clear_order_slices(self.order_manager, prev_exit_oid)
                    leg_state.pop("exit_order_id", None)
                    leg_state.pop("exit_order_ids", None)
                    leg_state.pop("exit_order_recorded_qty", None)
                    self.save_state(state)
                    if self.notifier is not None:
                        self.notifier.send_message(
                            format_strangle_already_flat(leg_name, symbol, reason)
                        )
                    return True

            order_res = self.order_manager.buy_to_cover(
                symbol, remaining_qty, exit_price, **btc_kwargs
            )
            order_id = order_res.get("order_id") if isinstance(order_res, dict) else None
            order_ids = order_res.get("order_ids") if isinstance(order_res, dict) else None

            actual_exit_price = exit_price
            if mode == "LIVE" and order_id:
                status_res = self.wait_for_order_completion(order_id, timeout_seconds=10, poll_seconds=1)
                order_status = status_res.get("status")
                if order_status == "COMPLETE":
                    fill_px = self._resolve_avg_price(status_res, exit_price)
                    total_done = prev_filled + remaining_qty
                    actual_exit_price = round(((prev_filled * prev_exit_px) + (remaining_qty * fill_px)) / total_done, 2) if total_done > 0 else fill_px
                    leg_state["exit_filled_qty"] = total_done
                elif order_status in ("REJECTED", "CANCELLED"):
                    err_msg = status_res.get("status_message") or f"Order ended in {order_status}"
                    part_filled = int(status_res.get("filled_quantity") or 0)
                    total_done = prev_filled + part_filled
                    if part_filled > 0:
                        part_px = self._resolve_avg_price(status_res, exit_price)
                        actual_exit_price = round(((prev_filled * prev_exit_px) + (part_filled * part_px)) / total_done, 2) if total_done > 0 else part_px
                        leg_state["exit_price"] = actual_exit_price
                        leg_state["exit_filled_qty"] = total_done
                        self.save_state(state)
                    still_left = max(0, qty - total_done)
                    if still_left == 0:
                        actual_exit_price = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else exit_price
                    elif escalate_to_market and order_type.upper() != "MARKET":
                        logger.warning("Exit order %s (%s) %s (%d/%d filled). Escalating %d qty to MARKET...", order_id, symbol, order_status, total_done, qty, still_left)
                        esc_ok, esc_id, actual_exit_price = self._escalate_exit_to_market(
                            leg_name, symbol, qty, total_done, exit_price, reason, leg_product, state, leg_state, from_timeout=False
                        )
                        if esc_id:
                            order_id = esc_id
                        if not esc_ok:
                            return False
                    else:
                        logger.error("Exit order %s for %s (%s) was %s: %s", order_id, leg_name.upper(), symbol, order_status, err_msg)
                        if self.notifier:
                            self.notifier.send_message(
                                format_strangle_exit_rejected(leg_name, symbol, reason, str(order_status), err_msg)
                            )
                        return False
                else:
                    logger.warning("Exit order %s for %s still pending (%s) after 10s. Cancelling resting order...", order_id, symbol, order_status)
                    self.order_manager.cancel_order(order_id)
                    cancel_res = self.wait_for_order_completion(order_id, timeout_seconds=5, poll_seconds=1)
                    post_status = str(cancel_res.get("status") or "").upper()
                    filled_qty = int(cancel_res.get("filled_quantity") or 0)
                    total_done = prev_filled + filled_qty
                    if filled_qty > 0:
                        part_px = self._resolve_avg_price(cancel_res, exit_price)
                        actual_exit_price = round(((prev_filled * prev_exit_px) + (filled_qty * part_px)) / total_done, 2) if total_done > 0 else part_px
                        leg_state["exit_price"] = actual_exit_price
                        leg_state["exit_filled_qty"] = total_done
                        self.save_state(state)
                    if total_done >= qty:
                        actual_exit_price = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else exit_price
                    elif post_status not in ("COMPLETE", "REJECTED", "CANCELLED"):
                        leg_state["exit_order_id"] = order_id
                        if order_ids:
                            leg_state["exit_order_ids"] = list(order_ids)
                        leg_state["exit_order_recorded_qty"] = filled_qty
                        self.save_state(state)
                        logger.warning(
                            "Exit order %s for %s remained non-terminal (%s) after cancel; deferring retry.",
                            order_id, symbol, post_status,
                        )
                        return False
                    elif escalate_to_market and order_type.upper() != "MARKET":
                        still_left = max(0, qty - total_done)
                        logger.warning("Escalating remaining %d/%d of %s (%s) via MARKET...", still_left, qty, symbol, reason)
                        esc_ok, esc_id, actual_exit_price = self._escalate_exit_to_market(
                            leg_name, symbol, qty, total_done, exit_price, reason, leg_product, state, leg_state, from_timeout=True
                        )
                        if esc_id:
                            order_id = esc_id
                        if not esc_ok:
                            return False
                    elif filled_qty > 0:
                        logger.warning("Exit order %s partially filled (%d/%d).", order_id, filled_qty, qty)
                        if self.notifier:
                            self.notifier.send_message(
                                format_strangle_partial_exit(leg_name, symbol, total_done, qty, recorded=False)
                            )
                        return False
                    else:
                        if self.notifier:
                            self.notifier.send_message(format_strangle_exit_timeout(leg_name, symbol))
                        return False
            else:
                leg_state["exit_filled_qty"] = qty

            clear_order_slices(self.order_manager, leg_state.get("order_id"), order_id)
            leg_state["status"] = "CLOSED"
            leg_state["exit_price"] = actual_exit_price
            leg_state["exit_reason"] = reason
            leg_state.pop("exit_pending_reason", None)
            leg_state.pop("exit_order_id", None)
            leg_state.pop("exit_order_ids", None)
            leg_state.pop("exit_order_recorded_qty", None)
            if order_id:
                leg_state["exit_order_id"] = order_id
            self.save_state(state)
            record_exit_diagnostic(self.state_file.parent, {
                "desk": "STRANGLE", "mode": mode, "date": state.get("date"), "symbol": symbol,
                "quantity": qty, "entry_price": leg_state.get("entry_price"), "exit_price": actual_exit_price,
                "entry_time": leg_state.get("entry_time", state.get("entry_time")), "trigger_time": trigger_time,
                "trigger_quote": leg_state.get("sample_quote"), "exit_reference": exit_price, "reason": reason, "active_stop": leg_state.get("sl_price"),
                "observed_high": leg_state.get("observed_high"), "observed_low": leg_state.get("observed_low"),
                "portfolio_loss_trigger": state.get("portfolio_loss_trigger"),
            })
            return True
        except Exception as e:
            # A freeze-slice failure can leave part of the exit filled on the exchange.
            # Record what actually filled so the next tick buys only the remainder; without
            # this, a retry would over-buy and leave an unintended long position.
            try:
                leg_state = state.setdefault(leg_name, {})
                placed = list(getattr(e, "placed_order_ids", None) or [])
                recovered_qty = int(leg_state.get("exit_filled_qty") or 0)
                recovered_px = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else 0.0
                recovered_value = recovered_qty * recovered_px
                newly_filled = 0
                for failed_oid in placed:
                    st = self.order_manager.get_order_status(str(failed_oid))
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
                    self.save_state(state)
                    logger.critical(
                        "[LIVE] Exit for %s partially filled %d/%d qty before failing. Recorded for retry.",
                        symbol, total, qty,
                    )
                    if self.notifier:
                        self.notifier.send_message(
                            format_strangle_partial_exit(leg_name, symbol, total, qty, recorded=True)
                        )
            except Exception as track_err:
                if is_token_error(track_err):
                    raise
                logger.critical(
                    "Could not record partial exit fills for %s (%s); position may be over-bought on retry: %s",
                    symbol, leg_name.upper(), track_err,
                )
            if is_token_error(e):
                raise
            logger.error("Failed to execute %s exit for %s (%s): %s", reason, leg_name.upper(), symbol, e)
            if self.notifier:
                self.notifier.send_message(format_strangle_exit_failed(leg_name, symbol, reason, e))
            return False

    def _escalate_exit_to_market(
        self,
        leg_name: str,
        symbol: str,
        qty: int,
        total_done: int,
        exit_price: float,
        reason: str,
        leg_product: Optional[str],
        state: Dict[str, Any],
        leg_state: Dict[str, Any],
        *,
        from_timeout: bool,
    ) -> Tuple[bool, Optional[str], float]:
        """Submit MARKET buy_to_cover for unfilled exit remainder, cancelling/persisting on non-terminal."""
        still_left = max(0, qty - total_done)
        fallback_px = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else exit_price
        if still_left == 0:
            return True, leg_state.get("exit_order_id"), fallback_px

        mkt_res = self.order_manager.buy_to_cover(
            symbol, still_left, exit_price, reason=reason, order_type="MARKET", product=leg_product
        )
        mkt_id = mkt_res.get("order_id") if isinstance(mkt_res, dict) else None
        if not mkt_id:
            return False, None, fallback_px

        mkt_ids = mkt_res.get("order_ids") if isinstance(mkt_res, dict) else None
        leg_state["exit_order_id"] = mkt_id
        if mkt_ids:
            leg_state["exit_order_ids"] = list(mkt_ids)
        else:
            leg_state.pop("exit_order_ids", None)
        leg_state["exit_order_recorded_qty"] = 0
        self.save_state(state)

        mkt_st = self.wait_for_order_completion(mkt_id, timeout_seconds=10, poll_seconds=1)
        mkt_status = str(mkt_st.get("status") or "").upper()
        if mkt_status not in ("COMPLETE", "REJECTED", "CANCELLED"):
            logger.warning(
                "Escalated MARKET exit %s for %s still non-terminal (%s); cancelling...",
                mkt_id, symbol, mkt_status or "UNKNOWN",
            )
            self.order_manager.cancel_order(mkt_id)
            mkt_st = self.wait_for_order_completion(mkt_id, timeout_seconds=5, poll_seconds=1)
            mkt_status = str(mkt_st.get("status") or "").upper()

        mkt_filled = int(mkt_st.get("filled_quantity") or 0)
        eff_filled = still_left if mkt_status == "COMPLETE" and mkt_filled <= 0 else mkt_filled
        actual_px = fallback_px
        if eff_filled > 0:
            fill_px = self._resolve_avg_price(mkt_st, exit_price)
            new_total = min(qty, total_done + eff_filled)
            added = max(0, new_total - total_done)
            prev_sum_px = float(leg_state["exit_price"]) if leg_state.get("exit_price") is not None else 0.0
            actual_px = round(((total_done * prev_sum_px) + (added * fill_px)) / new_total, 2) if new_total > 0 else fill_px
            leg_state["exit_price"] = actual_px
            leg_state["exit_filled_qty"] = new_total
            self.save_state(state)

        done_now = int(leg_state.get("exit_filled_qty") or total_done)
        if mkt_status not in ("COMPLETE", "REJECTED", "CANCELLED"):
            leg_state["exit_order_recorded_qty"] = mkt_filled
            self.save_state(state)
            logger.warning("Escalated exit order %s for %s remained non-terminal (%s); deferring retry.", mkt_id, symbol, mkt_status)
            return False, mkt_id, actual_px

        clear_order_slices(self.order_manager, mkt_id)
        leg_state.pop("exit_order_id", None)
        leg_state.pop("exit_order_ids", None)
        leg_state.pop("exit_order_recorded_qty", None)
        self.save_state(state)

        if (mkt_status == "COMPLETE" and done_now >= qty) or mkt_filled >= still_left or done_now >= qty:
            return True, mkt_id, actual_px

        if from_timeout:
            if self.notifier:
                self.notifier.send_message(
                    format_strangle_incomplete_escalated_exit(leg_name, symbol, done_now, qty)
                )
        else:
            logger.error("MARKET escalation failed for %s (%s): %s", symbol, reason, mkt_st)
        return False, mkt_id, actual_px

    @staticmethod
    def _get_current_day_pnl(state: Dict[str, Any], qty: int) -> float:
        """Computes current realized day P&L from closed strangle legs and any rolled leg."""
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

    def _roll_untested_leg(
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
        """
        Rolls an untested/decayed leg closer to ATM spot when the strangle is underwater.
        Books the closed leg's realized P&L into `rolled_realized_pnl`, sells the ATM strike
        for the same expiry, and updates `state[leg_name]`.
        """
        try:
            if kite is None:
                logger.warning("Cannot roll %s leg: Kite client is None.", leg_name.upper())
                return False

            spot_quote = kite.ltp(["NSE:NIFTY 50"])
            spot_ltp = float(spot_quote.get("NSE:NIFTY 50", {}).get("last_price") or 0.0)
            if spot_ltp <= 0:
                logger.warning("Cannot roll %s leg: invalid NIFTY 50 LTP (%.2f).", leg_name.upper(), spot_ltp)
                return False

            atm_strike = round(spot_ltp / 50.0) * 50.0
            target_expiry = state.get("expiry")
            norm_target_expiry = _normalize_date(target_expiry)
            instruments = kite.instruments("NFO")
            peer_orb_syms = get_active_orb_symbols(self.state_file.parent, today_str=state.get("date"))
            step_dir = 50.0 if opt_type.upper() == "CE" else -50.0
            candidates = []
            chosen_strike = atm_strike
            for step in range(6):
                try_strike = atm_strike + step * step_dir
                step_candidates = [
                    inst for inst in instruments
                    if inst.get("name") == "NIFTY"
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
                        logger.info("Roll strike collision avoided with ORB desk: shifted %s roll from %.0f to %.0f.", opt_type.upper(), atm_strike, chosen_strike)
                    break
            if not candidates:
                logger.warning("Cannot roll %s leg: no NFO instrument found for NIFTY %s %.0f (%s).", leg_name.upper(), opt_type, atm_strike, target_expiry)
                return False

            atm_strike = chosen_strike

            new_sym = candidates[0]["tradingsymbol"]
            new_quotes = kite.ltp([f"NFO:{new_sym}"])
            new_ltp = self._extract_ltp(new_quotes, new_sym, default=0.0)
            if new_ltp <= 0:
                logger.warning("Cannot roll %s leg: invalid LTP for %s (%.2f).", leg_name.upper(), new_sym, new_ltp)
                return False

            old_leg = state.get(leg_name, {})
            old_entry = float(old_leg.get("entry_price") or 0.0)
            old_exit = float(old_leg.get("exit_price") or 0.0)
            leg_realized = (old_entry - old_exit) * qty

            leg_product = old_leg.get("product") or state.get("product") or getattr(self.order_manager, "product", "MIS")
            sell_res = self.order_manager.sell(
                new_sym, qty, new_ltp, order_type=order_type, buffer_pct=limit_buffer_pct, product=leg_product
            )
            order_id = sell_res.get("order_id") if isinstance(sell_res, dict) else None
            exec_px = new_ltp
            mode = getattr(self.order_manager, "mode", "PAPER")

            def _persist_rolled_leg(px_val: float, pending_roll: bool = False) -> None:
                state["rolled_realized_pnl"] = float(state.get("rolled_realized_pnl") or 0.0) + leg_realized
                leg_payload: Dict[str, Any] = {
                    "symbol": new_sym,
                    "strike": float(atm_strike),
                    "entry_price": px_val,
                    "entry_time": datetime.now().strftime("%H:%M:%S"),
                    "sl_price": round(px_val * (1.0 + leg_sl_pct), 2),
                    "target_price": round(px_val * 0.20, 2),
                    "status": "OPEN",
                    "product": leg_product,
                    "order_id": order_id,
                }
                if pending_roll:
                    leg_payload["pending_roll"] = True
                state[leg_name] = leg_payload
                state["rolled"] = True
                self.save_state(state)

            if mode == "LIVE" and order_id:
                try:
                    st = self.wait_for_order_completion(order_id, timeout_seconds=order_timeout, poll_seconds=2)
                    if st.get("status") not in ("COMPLETE", "REJECTED", "CANCELLED") or int(st.get("pending_quantity") or 0) > 0:
                        try:
                            self.order_manager.cancel_order(order_id)
                        except Exception as cancel_err:
                            if is_token_error(cancel_err):
                                raise
                            logger.warning("Cancel timed-out roll order %s failed: %s", order_id, cancel_err)
                        st = self.wait_for_order_completion(order_id, timeout_seconds=5, poll_seconds=1, execute_once=True)

                    filled_qty = int(st.get("filled_quantity") or 0)
                    if st.get("status") != "COMPLETE" or (0 < filled_qty < qty):
                        logger.error(
                            "Roll sell order %s for %s incomplete (%s, filled=%d/%d).",
                            order_id, new_sym, st, filled_qty, qty,
                        )
                        if filled_qty > 0:
                            logger.warning("Squaring off %d partial roll fill for %s immediately.", filled_qty, new_sym)
                            try:
                                self.order_manager.buy_to_cover(
                                    new_sym, filled_qty, new_ltp, reason="ROLL_PARTIAL_ABORT", order_type="MARKET", product=leg_product
                                )
                            except Exception as rb_err:
                                partial_px = float(st.get("average_price") or 0.0) or new_ltp
                                _persist_rolled_leg(partial_px, pending_roll=True)
                                if is_token_error(rb_err):
                                    raise
                                logger.error("Failed to square off partial roll fill %s: %s", new_sym, rb_err)
                        elif str(st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                            _persist_rolled_leg(new_ltp, pending_roll=True)
                        return False
                    if st.get("average_price") and float(st["average_price"]) > 0:
                        exec_px = float(st["average_price"])
                except Exception as roll_live_err:
                    _persist_rolled_leg(new_ltp, pending_roll=True)
                    if is_token_error(roll_live_err):
                        raise
                    raise

            _persist_rolled_leg(exec_px, pending_roll=False)
            logger.info("Rolled %s leg to ATM %s @ Rs %.2f (New Target: Rs %.2f).", leg_name.upper(), new_sym, exec_px, state[leg_name]["target_price"])
            if self.notifier:
                self.notifier.send_message(
                    format_strangle_roll(leg_name, new_sym, exec_px, float(state[leg_name]["target_price"]))
                )
            return True
        except Exception as e:
            if is_token_error(e):
                raise
            logger.error("Failed to roll %s leg: %s", leg_name.upper(), e)
            return False

    def wait_for_orders_completion(
        self,
        order_ids: List[str],
        timeout_seconds: int = 300,
        poll_seconds: int = 5,
        execute_once: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """
        Polls order status for multiple order IDs concurrently until all reach
        terminal status (COMPLETE, REJECTED, CANCELLED) or timeout_seconds elapses.
        """
        start_time = time.time()
        terminal_statuses = {"COMPLETE", "REJECTED", "CANCELLED"}
        results: Dict[str, Dict[str, Any]] = {}

        while True:
            all_terminal = True
            for oid in order_ids:
                if oid not in results or results[oid].get("status") not in terminal_statuses:
                    results[oid] = self.order_manager.get_order_status(oid)
                if results[oid].get("status") not in terminal_statuses:
                    all_terminal = False

            if all_terminal:
                return results

            elapsed = time.time() - start_time
            if elapsed >= timeout_seconds or execute_once:
                logger.warning(
                    "Order completion wait reached timeout (%d s). Non-terminal order statuses: %s",
                    timeout_seconds,
                    {oid: results[oid].get("status") for oid in order_ids if results[oid].get("status") not in terminal_statuses}
                )
                return results

            sleep_dur = min(poll_seconds, max(0.5, timeout_seconds - elapsed))
            time.sleep(sleep_dur)

    def wait_for_order_completion(
        self,
        order_id: str,
        timeout_seconds: int = 300,
        poll_seconds: int = 5,
        execute_once: bool = False
    ) -> Dict[str, Any]:
        """
        Convenience wrapper to wait for a single order's completion.
        """
        res = self.wait_for_orders_completion(
            [order_id],
            timeout_seconds=timeout_seconds,
            poll_seconds=poll_seconds,
            execute_once=execute_once
        )
        return res.get(order_id, {})

    def _ensure_kite_session(
        self,
        kite: Optional[Any] = None,
        force_login: bool = False,
        check_market_hours: bool = False,
        ignore_holidays: bool = False,
    ) -> Any:
        """
        Validates that the provided KiteConnect client has a live, valid session.
        If the access token has expired or is invalidated, triggers automated TOTP re-authentication.
        """
        if kite is None:
            kite = getattr(self.order_manager, "kite", None)

        from kite.client import ensure_kite_session
        try:
            active_kite = ensure_kite_session(
                kite,
                force_login=force_login,
                check_market_hours=check_market_hours,
                ignore_holidays=ignore_holidays,
            )
            if active_kite and hasattr(self, "order_manager") and self.order_manager is not None:
                self.order_manager.kite = active_kite
            return active_kite or kite
        except Exception as e:
            logger.error("Failed to re-authenticate Kite session for Strangle Desk: %s", e)
            raise

    def perform_daily_morning_login(self, kite: Optional[Any] = None) -> Any:
        """
        Ensures a fresh daily Zerodha Kite access token at/after 08:00 AM IST.
        When an existing Kite client is supplied (e.g. scheduler restart mid-day),
        validates / adopts any already-valid .env token first via ensure_kite_session()
        so peer strategy containers are not logged out. When called with kite=None,
        performs an explicit fresh TOTP login.
        """
        logger.info("Executing daily morning TOTP login (08:00 AM IST schedule)...")
        if kite is not None:
            active_kite = self._ensure_kite_session(kite, force_login=False)
            if active_kite is not None:
                try:
                    profile = active_kite.profile()
                    logger.info(
                        "Daily session check OK for %s (%s).",
                        profile.get("user_name", "Trader"),
                        profile.get("user_id"),
                    )
                    return active_kite
                except Exception as prof_err:
                    err_s = str(prof_err).lower()
                    if not is_token_error(prof_err) and ("429" in err_s or "too many" in err_s or "timeout" in err_s or "connection" in err_s):
                        logger.warning("Transient error during morning profile check (%s); preserving active client.", prof_err)
                        return active_kite

        from kite.client import get_kite_client
        new_kite = get_kite_client(force_login=True)
        if hasattr(self.order_manager, "kite"):
            self.order_manager.kite = new_kite

        try:
            profile = new_kite.profile()
            user_desc = f"{profile.get('user_name', 'Trader')} ({profile.get('user_id')})"
            logger.info("Daily morning TOTP login successful for %s.", user_desc)
        except Exception as e:
            logger.warning("Could not fetch profile after morning login: %s", e)

        return new_kite

    def _reopen_residual_legs(
        self,
        state: Dict[str, Any],
        net_map: Dict[str, Dict[str, Any]],
        nfo_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """
        An aborted (or otherwise closed) session can still leave a leg filled at the broker
        if the abort square-off failed. Those legs must never be abandoned: re-open them in
        state so the normal monitoring loop protects them (leg SL / decay target / cutoff exit).
        """
        reopened = False
        max_broker_qty = 0
        for leg_name in ("ce", "pe"):
            leg = state.get(leg_name) or {}
            symbol = leg.get("symbol")
            if not symbol:
                continue
            leg_prod = leg.get("product") or state.get("product")
            broker_pos = (
                self._lookup_nfo_net_row(nfo_rows, str(symbol), leg_prod)
                if nfo_rows is not None
                else (net_map.get(strip_exchange_prefix(str(symbol)).upper()) or {})
            )
            broker_qty = abs(int(broker_pos.get("quantity") or 0))
            if broker_qty <= 0:
                if leg.get("status") != "CLOSED" or leg.get("entry_price") is None:
                    leg["status"] = "CLOSED"
                    leg.setdefault("entry_price", 0.0)
                    leg.setdefault("exit_price", 0.0)
                    leg.setdefault("exit_reason", "ABORT_NOT_FILLED")
                    state[leg_name] = leg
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
                "sl_price": round(entry_px * 1.50, 2),
                "target_price": round(entry_px * 0.20, 2),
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
                leg_name.upper(), symbol, broker_qty, state.get("status"), entry_px,
                state[leg_name]["sl_price"], state[leg_name]["target_price"],
            )
            if self.notifier:
                self.notifier.send_message(
                    format_strangle_re_adopted(leg_name, symbol, broker_qty, float(state[leg_name]["sl_price"]))
                )
        if reopened:
            state["status"] = "OPEN"
            state.pop("reason", None)
            if max_broker_qty > 0:
                state["quantity"] = max(int(state.get("quantity") or 0), max_broker_qty)
        return reopened

    @staticmethod
    def _lookup_nfo_net_row(
        nfo_rows: List[Dict[str, Any]],
        symbol: Optional[str],
        product: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Aggregate matching NFO broker position rows for `symbol` with optional `product` isolation."""
        tsym = strip_exchange_prefix(str(symbol or "")).upper()
        if not tsym:
            return {}
        prod_filter = product.upper().strip() if isinstance(product, str) else ""
        agg: Dict[str, Any] = {}
        for p in nfo_rows:
            if strip_exchange_prefix(str(p.get("tradingsymbol") or "")).upper() != tsym:
                continue
            row_prod = str(p.get("product") or "").upper().strip()
            if prod_filter and row_prod and row_prod != prod_filter:
                continue
            if not agg:
                agg = dict(p)
            else:
                agg["quantity"] = int(agg.get("quantity") or 0) + int(p.get("quantity") or 0)
                if not agg.get("average_price") and p.get("average_price"):
                    agg["average_price"] = p.get("average_price")
                if not agg.get("buy_price") and p.get("buy_price"):
                    agg["buy_price"] = p.get("buy_price")
        return agg

    def reconcile_with_broker(
        self,
        kite: Optional[Any] = None,
        state: Optional[Dict[str, Any]] = None,
        target_expiry: Optional[date] = None,
        underlying: str = "NIFTY",
        use_leg_sl: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Reconciles local trade state with actual open net positions on Zerodha Kite.
        - If state records an active strangle but both legs are closed on Kite,
          marks the session COMPLETED locally.
        - If state has an active strangle and one leg is closed, updates that leg to CLOSED.
        - If state is None (or IDLE) but open short NIFTY options (both or single surviving leg)
          exist on Kite, reconstructs and adopts them into state.
        """
        if kite is None:
            kite = getattr(self.order_manager, "kite", None)
        if kite is None:
            return state

        if state is None:
            state = self.load_state()

        try:
            raw_pos = kite.positions()
            net_positions = raw_pos.get("net", []) if isinstance(raw_pos, dict) else []
            nfo_rows = [
                p for p in net_positions
                if isinstance(p, dict) and str(p.get("exchange") or "").upper().strip() == "NFO"
            ]
            net_map: Dict[str, Dict[str, Any]] = {}
            for p in nfo_rows:
                tsym_key = strip_exchange_prefix(str(p.get("tradingsymbol") or "")).upper()
                if not tsym_key:
                    continue
                if tsym_key not in net_map:
                    net_map[tsym_key] = dict(p)
                else:
                    existing = net_map[tsym_key]
                    existing["quantity"] = int(existing.get("quantity") or 0) + int(p.get("quantity") or 0)
                    if not existing.get("average_price") and p.get("average_price"):
                        existing["average_price"] = p.get("average_price")
                    if not existing.get("buy_price") and p.get("buy_price"):
                        existing["buy_price"] = p.get("buy_price")

            today_str = _now_ist_naive().strftime("%Y-%m-%d")

            # A transient/empty positions payload must never be read as "everything is flat":
            # that would mark live short legs CLOSED and stop the desk from protecting them.
            if not net_positions:
                logger.warning(
                    "Reconciliation: Kite returned an empty net-position list. Skipping closed-leg "
                    "inference this cycle to avoid abandoning live short legs."
                )
                return state

            # 1. Existing open trade: check if broker has closed legs
            if state is not None and state.get("date") == today_str and state.get("status") in ("OPEN", "ABORTED"):
                # An aborted entry whose square-off failed leaves a real short at the broker.
                # Re-adopt it before doing anything else so it gets SL/target/cutoff protection.
                if state.get("status") == "ABORTED" and self._reopen_residual_legs(state, net_map, nfo_rows=nfo_rows):
                    self.save_state(state)
                    return state

                ce_sym = state.get("ce", {}).get("symbol")
                pe_sym = state.get("pe", {}).get("symbol")
                ce_prod = state.get("ce", {}).get("product") or state.get("product")
                pe_prod = state.get("pe", {}).get("product") or state.get("product")
                ce_pos = self._lookup_nfo_net_row(nfo_rows, ce_sym, ce_prod)
                pe_pos = self._lookup_nfo_net_row(nfo_rows, pe_sym, pe_prod)
                ce_qty = int(ce_pos.get("quantity") or 0)
                pe_qty = int(pe_pos.get("quantity") or 0)

                ce_closed = (ce_qty == 0)
                pe_closed = (pe_qty == 0)

                changed = False
                if not ce_closed and state.get("ce", {}).get("pending_roll"):
                    state["ce"].pop("pending_roll", None)
                    changed = True
                if not pe_closed and state.get("pe", {}).get("pending_roll"):
                    state["pe"].pop("pending_roll", None)
                    changed = True

                if ce_closed and state.get("ce", {}).get("status") == "OPEN":
                    if state["ce"].pop("pending_roll", False):
                        state["ce"]["status"] = "CLOSED"
                        state["ce"]["exit_reason"] = "ROLL_NOT_FILLED"
                        state["ce"]["exit_price"] = float(state["ce"].get("entry_price") or 0.0)
                    else:
                        broker_buy_px = float(ce_pos.get("buy_price") or 0.0)
                        reconciled_ce_px = (
                            broker_buy_px
                            or float(ce_pos.get("last_price") or 0.0)
                            or float(state["ce"].get("last_ltp") or 0.0)
                            or float(state["ce"].get("entry_price") or 0.0)
                        )
                        state["ce"]["status"] = "CLOSED"
                        state["ce"]["exit_reason"] = "BROKER_RECONCILED"
                        has_partial_exit = int(state["ce"].get("exit_filled_qty") or 0) > 0
                        if (state["ce"].get("exit_price") is None or (has_partial_exit and broker_buy_px > 0)) and reconciled_ce_px > 0:
                            state["ce"]["exit_price"] = reconciled_ce_px
                    changed = True
                    logger.info("Reconciliation: CE leg %s is flat on Kite. Marked CLOSED (@ %.2f).", ce_sym, state["ce"].get("exit_price") or 0.0)

                if pe_closed and state.get("pe", {}).get("status") == "OPEN":
                    if state["pe"].pop("pending_roll", False):
                        state["pe"]["status"] = "CLOSED"
                        state["pe"]["exit_reason"] = "ROLL_NOT_FILLED"
                        state["pe"]["exit_price"] = float(state["pe"].get("entry_price") or 0.0)
                    else:
                        broker_buy_px = float(pe_pos.get("buy_price") or 0.0)
                        reconciled_pe_px = (
                            broker_buy_px
                            or float(pe_pos.get("last_price") or 0.0)
                            or float(state["pe"].get("last_ltp") or 0.0)
                            or float(state["pe"].get("entry_price") or 0.0)
                        )
                        state["pe"]["status"] = "CLOSED"
                        state["pe"]["exit_reason"] = "BROKER_RECONCILED"
                        has_partial_exit = int(state["pe"].get("exit_filled_qty") or 0) > 0
                        if (state["pe"].get("exit_price") is None or (has_partial_exit and broker_buy_px > 0)) and reconciled_pe_px > 0:
                            state["pe"]["exit_price"] = reconciled_pe_px
                    changed = True
                    logger.info("Reconciliation: PE leg %s is flat on Kite. Marked CLOSED (@ %.2f).", pe_sym, state["pe"].get("exit_price") or 0.0)

                if ce_closed and pe_closed:
                    clear_order_slices(
                        self.order_manager,
                        state.get("ce", {}).get("order_id"),
                        state.get("ce", {}).get("exit_order_id"),
                        state.get("pe", {}).get("order_id"),
                        state.get("pe", {}).get("exit_order_id"),
                    )
                    state["status"] = "COMPLETED"
                    qty = int(state.get("quantity") or 0)
                    if qty > 0:
                        state["realized_pnl"] = self._get_current_day_pnl(state, qty)
                    self._record_completed_ledger(state, "BROKER_RECONCILED")
                    changed = True
                    logger.warning("Reconciliation: Both strangle legs are closed on Kite. Synchronizing local state to COMPLETED.")

                if changed:
                    self.save_state(state)
                return state

            # 2. No active trade locally: check if broker has open short strangle positions
            if state is None or state.get("date") != today_str or (
                state.get("status") not in ("OPEN", "COMPLETED", "ABORTED")
                and not str(state.get("status", "")).startswith("SKIPPED_")
            ):
                # Short-circuit: If broker has no short NFO positions at all, avoid fetching instruments
                has_candidate_positions = any(
                    p.get("exchange") == "NFO" and int(p.get("quantity", 0)) < 0
                    for p in net_positions
                )
                if not has_candidate_positions:
                    return state

                # Fetch instruments to identify target expiry (check 0-DTE too if an open expiry position exists today)
                today_exp = _now_ist_naive().date()
                instruments = self._get_nfo_instruments(kite, today_exp)
                if target_expiry is not None:
                    candidate_expiries = [target_expiry]
                else:
                    default_exp = resolve_target_expiry(instruments, today_date=today_exp, underlying=underlying)
                    upcoming_exps = resolve_upcoming_expiries(instruments, today_date=today_exp, underlying=underlying)
                    candidate_expiries = [today_exp] if today_exp != default_exp else []
                    if default_exp not in candidate_expiries:
                        candidate_expiries.append(default_exp)
                    next_exp = next((e for e in upcoming_exps if e > default_exp), None)
                    if next_exp is not None and next_exp not in candidate_expiries:
                        candidate_expiries.append(next_exp)

                for scan_expiry in candidate_expiries:
                    inst_map = {
                        strip_exchange_prefix(str(i.get("tradingsymbol") or "")).upper(): i
                        for i in instruments
                        if i.get("name") == underlying
                        and _normalize_date(i.get("expiry")) == scan_expiry
                    }

                    open_ce = []
                    open_pe = []

                    peer_orb_norm = {
                        strip_exchange_prefix(s).upper()
                        for s in get_active_orb_symbols(self.state_file.parent, today_str=today_str)
                    }
                    for p in nfo_rows:
                        sym = str(p.get("tradingsymbol") or "")
                        norm_sym = strip_exchange_prefix(sym).upper()
                        qty = int(p.get("quantity") or 0)
                        if not norm_sym or norm_sym in peer_orb_norm:
                            continue
                        if norm_sym in inst_map and qty < 0:
                            inst = inst_map[norm_sym]
                            itype = inst.get("instrument_type")
                            leg_info = {
                                "symbol": sym or norm_sym,
                                "strike": float(inst.get("strike", 0.0)),
                                "quantity": abs(qty),
                                "product": p.get("product", "MIS"),
                                "entry_price": float(p.get("average_price") or p.get("sell_price") or 0.0),
                                "lot_size": int(inst.get("lot_size", 65))
                            }
                            if itype == "CE":
                                open_ce.append(leg_info)
                            elif itype == "PE":
                                open_pe.append(leg_info)

                    if open_ce or open_pe:
                        if len(open_ce) > 1 or len(open_pe) > 1 or (open_ce and open_pe and open_ce[0]["quantity"] != open_pe[0]["quantity"]):
                            logger.warning(
                                "Reconciliation: Skipping non-strangle/mismatched short positions for expiry %s "
                                "(CE legs=%d qty=%s, PE legs=%d qty=%s).",
                                scan_expiry, len(open_ce), [x["quantity"] for x in open_ce],
                                len(open_pe), [x["quantity"] for x in open_pe]
                            )
                            continue

                        ref_leg = open_ce[0] if open_ce else open_pe[0]
                        qty = ref_leg["quantity"]
                        lot_size = ref_leg["lot_size"]
                        set_order_lot_size(self.order_manager, lot_size)
                        total_lots = max(1, qty // max(1, lot_size))

                        def _adopted_leg(leg_list: List[Dict[str, Any]], default_product: str) -> Dict[str, Any]:
                            if not leg_list:
                                return {
                                    "symbol": "",
                                    "strike": 0.0,
                                    "entry_price": 0.0,
                                    "sl_price": None,
                                    "target_price": None,
                                    "status": "CLOSED",
                                    "product": default_product,
                                    "order_id": None,
                                    "exit_price": 0.0,
                                    "exit_reason": "BROKER_RECONCILED",
                                }
                            lg = leg_list[0]
                            ent = lg["entry_price"]
                            return {
                                "symbol": lg["symbol"],
                                "strike": lg["strike"],
                                "entry_price": ent,
                                "sl_price": round(ent * 1.50, 2) if use_leg_sl else None,
                                "target_price": round(ent * 0.20, 2),
                                "status": "OPEN",
                                "product": lg["product"],
                                "order_id": None,
                                "exit_price": None,
                                "exit_reason": None,
                            }

                        ce_dict = _adopted_leg(open_ce, ref_leg["product"])
                        pe_dict = _adopted_leg(open_pe, ref_leg["product"])
                        logger.info(
                            "Reconciliation: Adopting broker short position(s) on Kite (%s): CE=%s [%s], PE=%s [%s].",
                            scan_expiry,
                            ce_dict["symbol"] or "CLOSED", ce_dict["status"],
                            pe_dict["symbol"] or "CLOSED", pe_dict["status"],
                        )

                        state = {
                            "status": "OPEN",
                            "mode": getattr(self.order_manager, "mode", "LIVE"),
                            "date": today_str,
                            "underlying": underlying,
                            "expiry": str(scan_expiry),
                            "lots": total_lots,
                            "lot_size": lot_size,
                            "quantity": qty,
                            "product": ref_leg["product"],
                            "ce": ce_dict,
                            "pe": pe_dict,
                        }
                        self.save_state(state)
                        break

            return state
        except Exception as e:
            if is_token_error(e):
                raise
            err_str = str(e).lower()
            if "too many requests" in err_str or "429" in err_str:
                logger.warning("Broker position reconciliation rate-limited by Kite (Too many requests). Backing off.")
                time.sleep(1.0)
            else:
                logger.warning("Broker position reconciliation failed: %s", e)
            return state

    def check_available_equity_margin(self) -> Dict[str, Any]:
        """
        Queries available equity / F&O margin from Kite Connect.
        Returns status ('OK', 'DISABLED', 'ERROR', or 'UNKNOWN') and available cash.
        """
        kite = getattr(self.order_manager, "kite", None)
        if not kite:
            return {"status": "UNKNOWN", "available_cash": 0.0}
        try:
            margins = kite.margins("equity")
            if not isinstance(margins, dict):
                return {"status": "UNKNOWN", "available_cash": 0.0}
            available = float(
                margins.get("available", {}).get("live_balance", 0.0)
                or margins.get("available", {}).get("cash", 0.0)
                or margins.get("net", 0.0)
                or 0.0
            )
            enabled = bool(margins.get("enabled", True))
            return {
                "status": "OK" if enabled else "DISABLED",
                "available_cash": available,
                "raw": margins
            }
        except Exception as e:
            logger.warning("Failed to query equity margins from Kite: %s", e)
            return {"status": "ERROR", "error": str(e), "available_cash": 0.0}

    def check_morning_trend_filter(
        self,
        kite: Any,
        underlying: str = "NIFTY",
        threshold_pct: float = 0.60,
        enforce_quote_window: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Inspects 09:15 to 10:00 morning price action for underlying.
        Returns (is_trend_day, details_dict).
        If (high - low) / open >= threshold_pct, triggers trend day filter to skip session.
        """
        token = 256265 if underlying == "NIFTY" else (260105 if underlying == "BANKNIFTY" else None)
        now_dt = datetime.now()
        today = now_dt.date()
        from_dt = datetime.combine(today, dt_time(9, 15))
        to_dt = datetime.combine(today, dt_time(10, 0))

        try:
            if token and hasattr(kite, "historical_data"):
                candles = kite.historical_data(
                    token,
                    from_date=from_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    to_date=to_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    interval="5minute"
                )
                if candles:
                    parsed_candles = []
                    for c in candles:
                        c_dt = c.get("date")
                        if isinstance(c_dt, str):
                            try:
                                c_dt = datetime.fromisoformat(c_dt)
                            except Exception:
                                c_dt = None
                        parsed_candles.append((c_dt, c))
                    valid_candles = [c for c_dt, c in parsed_candles if isinstance(c_dt, datetime) and c_dt.time() < dt_time(10, 0)]
                    if not valid_candles:
                        valid_candles = [c for c_dt, c in parsed_candles if isinstance(c_dt, datetime) and c_dt.time() <= dt_time(10, 5)]
                    if not valid_candles:
                        valid_candles = candles

                    open_price = float(valid_candles[0]["open"])
                    high_price = max(float(c["high"]) for c in valid_candles)
                    low_price = min(float(c["low"]) for c in valid_candles)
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
                        "source": "historical_5m"
                    }
                    logger.info(
                        "Morning Trend Filter Check: Open=%.1f, High=%.1f, Low=%.1f => Range=%.1f pts (%.2f%%) vs Threshold=%.2f%% (Triggered: %s)",
                        open_price, high_price, low_price, range_pts, range_pct, threshold_pct, is_triggered
                    )
                    return is_triggered, details
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("Failed to fetch 5m candles for morning filter (%s); checking quote OHLC...", e)

        # Fallback to quote/OHLC only near the morning entry window when enforce_quote_window=True
        try:
            sym = "NSE:NIFTY 50" if underlying == "NIFTY" else ("NSE:NIFTY BANK" if underlying == "BANKNIFTY" else f"NSE:{underlying}")
            if hasattr(kite, "quote") and (not enforce_quote_window or now_dt.time() <= dt_time(10, 15)):
                q_data = kite.quote([sym]).get(sym, {})
                ohlc = q_data.get("ohlc", {})
                open_price = float(ohlc.get("open") or 0.0)
                high_price = float(ohlc.get("high") or 0.0)
                low_price = float(ohlc.get("low") or 0.0)
                if open_price > 0.0 and high_price > 0.0 and low_price > 0.0:
                    range_pts = high_price - low_price
                    range_pct = (range_pts / open_price) * 100.0
                    is_triggered = range_pct >= threshold_pct
                    details = {
                        "open": open_price,
                        "high": high_price,
                        "low": low_price,
                        "range_pts": round(range_pts, 2),
                        "range_pct": round(range_pct, 2),
                        "threshold_pct": threshold_pct,
                        "triggered": is_triggered,
                        "source": "quote_ohlc"
                    }
                    logger.info(
                        "Morning Trend Filter (Quote OHLC): Open=%.1f, High=%.1f, Low=%.1f => Range=%.1f pts (%.2f%%) vs Threshold=%.2f%% (Triggered: %s)",
                        open_price, high_price, low_price, range_pts, range_pct, threshold_pct, is_triggered
                    )
                    return is_triggered, details
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("Quote OHLC lookup failed for morning filter: %s", e)

        logger.warning("Morning OHLC and 5m candles unavailable for %s; failing closed to protect capital.", underlying)
        return True, {"triggered": True, "reason": "No morning OHLC available (fail-closed)"}

    def run_session(
        self,
        underlying: str = "NIFTY",
        lots: int = 10,
        poll_seconds: int = 5,
        dry_run: bool = False,
        execute_once: bool = False,
        kite: Optional[Any] = None,
        strategy_max_loss: Optional[float] = 0.0,
        use_leg_sl: bool = True,
        leg_sl_pct: float = 0.70,
        trail_to_cost: bool = False,
        roll_untested: bool = True,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        ignore_holidays: bool = False,
        order_timeout: int = 300,
        check_market_hours: bool = False,
        morning_filter: bool = True,
        morning_filter_pct: float = 0.60,
        strike_mode: str = "ATR",
        atr_multiplier: float = 1.25,
        target_price: float = 30.0,
        exit_time_str: str = "15:15",
        max_adr14: float = 0.0,
        enforce_regime: bool = True,
        skip_event_days: bool = True,
        candle_interval_minutes: int = 5,
        min_leg_premium: float = DEFAULT_MIN_LEG_PREMIUM,
    ) -> Optional[Dict[str, Any]]:
        """
        Executes and monitors the 10:00 AM Short Strangle intraday session.
        Handles holiday skip, morning trend filter skip (>0.60% range), dynamic ATR strike discovery,
        dual-leg entry, live quote polling, optional per-leg and portfolio loss stops,
        breakeven trailing on winning leg, decay target, and configured square-off cutoff.
        """
        if not ignore_holidays:
            is_holiday, reason = is_trading_holiday()
            if is_holiday:
                logger.info("Exchange is closed today (%s). Skipping session.", reason)
                # Exchange closed notification removed per policy
                return {"status": "HOLIDAY", "reason": reason}

        # Market Hours & Cutoff Validation (prevent placing regular orders outside NSE trading hours / after cutoff)
        mode = getattr(self.order_manager, "mode", "PAPER")
        now_time = datetime.now().time()
        exit_h, exit_m = map(int, exit_time_str.split(":"))
        cutoff_time = dt_time(exit_h, exit_m)
        if (
            mode == "LIVE"
            and not dry_run
            and not ignore_holidays
            and check_market_hours
            and (now_time < dt_time(9, 15) or now_time > dt_time(15, 30))
        ):
            err_msg = (
                f"Cannot execute LIVE strangle orders: NSE market is closed. "
                f"Current time: {now_time.strftime('%H:%M:%S')} IST. Regular trading hours are 09:15 - 15:30 IST."
            )
            logger.warning(err_msg)
            # Market closed warning removed per policy
            return {"status": "MARKET_CLOSED", "reason": err_msg}

        state = self.load_state()
        today_str = datetime.now().strftime("%Y-%m-%d")

        if state is not None:
            if state.get("mode") and state.get("mode") != mode:
                logger.warning(
                    "Loaded state belongs to %s mode (%s != %s). Ignoring mismatched state file.",
                    state.get("mode"), state.get("mode"), mode
                )
                state = None
            elif state.get("date") != today_str:
                logger.info("Existing state from prior date (%s != %s). Initializing fresh session.", state.get("date"), today_str)
                self.clear_state()
                state = None
            elif state.get("status") == "COMPLETED" or str(state.get("status", "")).startswith("SKIPPED_"):
                logger.info("Session for today (%s) is already %s.", today_str, state.get("status"))
                return state
            # NOTE: an ABORTED session is deliberately NOT short-circuited here. An aborted
            # entry can still hold a filled leg if the square-off failed, so it must fall
            # through to reconcile_with_broker() below, which re-adopts any residual short.

        if state is None and check_market_hours and not dry_run and now_time >= cutoff_time:
            err_msg = (
                f"Cannot enter new strangle session at {now_time.strftime('%H:%M:%S')} IST "
                f"(at or after configured cutoff {exit_time_str} IST)."
            )
            logger.warning(err_msg)
            return {"status": "AFTER_CUTOFF", "reason": err_msg}

        if kite is None:
            kite = getattr(self.order_manager, "kite", None)

        if mode == "LIVE" and not dry_run and kite is not None:
            kite = self._ensure_kite_session(kite)
            state = self.reconcile_with_broker(kite, state, underlying=underlying, use_leg_sl=use_leg_sl)

        if state is not None and str(state.get("status", "")).startswith("SKIPPED_"):
            return state

        if state is None:
            if skip_event_days and not dry_run and underlying == "NIFTY":
                event_name = event_day_name(datetime.now().date(), extra_file=self.event_file)
                if event_name:
                    err_msg = f"NIFTY event day ({event_name}). Skipping Strangle Desk new entry today."
                    logger.warning(err_msg)
                    if self.notifier:
                        self.notifier.send_message(format_strangle_skipped_event(event_name))
                    skipped_state: Dict[str, Any] = {
                        "status": "SKIPPED_EVENT_DAY",
                        "reason": err_msg,
                        "date": today_str,
                        "underlying": underlying,
                        "event_name": event_name,
                    }
                    self.save_state(skipped_state)
                    return skipped_state

            if kite is None:
                raise ValueError("KiteConnect instance required to discover strikes and fetch live quotes.")

            kite = self._ensure_kite_session(kite)

            # Evaluate 14-Day ADR Regime Filter (skip Desk 1 in high-range trending regimes)
            if max_adr14 > 0 and not dry_run:
                adr14 = fetch_daily_adr(kite, period=14, default_adr=0.0)
                if adr14 > max_adr14:
                    err_msg = (
                        f"14-Day ADR Regime Filter triggered: NIFTY 14-day ADR is "
                        f"{adr14:.1f} pts > max {max_adr14:.0f} pts. Skipping Desk 1 Strangle today."
                    )
                    logger.warning(err_msg)
                    if self.notifier:
                        self.notifier.send_message(format_strangle_skipped_adr(adr14, max_adr14))
                    skipped_state = {
                        "status": "SKIPPED_TREND_DAY",
                        "reason": err_msg,
                        "date": today_str,
                        "underlying": underlying,
                        "filter_details": {"adr14": adr14, "max_adr14": max_adr14},
                    }
                    self.save_state(skipped_state)
                    return skipped_state

            # Evaluate 09:45 AM NIFTY regime Filter (Directional ORB active or Cash Skip)
            if enforce_regime and not dry_run and underlying == "NIFTY":
                regime = self.get_regime(kite=kite)
                if regime != "NON_DIRECTIONAL":
                    regime = regime or "CASH_SKIP"
                    reason_msg = (
                        f"10:00 AM NIFTY regime is '{regime}'. "
                        f"Skipping Strangle Desk today ({'Directional ORB active' if regime == 'DIRECTIONAL' else 'Capital preservation / High risk'})."
                    )
                    logger.warning(reason_msg)
                    if self.notifier:
                        self.notifier.send_message(format_strangle_skipped_regime(regime, reason_msg))
                    skip_status = "SKIPPED_CASH_REGIME" if regime == "CASH_SKIP" else f"SKIPPED_{regime}_REGIME"
                    skipped_state = {
                        "status": skip_status,
                        "reason": reason_msg,
                        "date": today_str,
                        "underlying": underlying,
                        "regime": regime,
                    }
                    self.save_state(skipped_state)
                    return skipped_state

            # Evaluate Morning Range Trend Filter (skips violent morning moves >= 0.60%)
            if morning_filter and not dry_run:
                filter_kwargs: Dict[str, Any] = {"underlying": underlying, "threshold_pct": morning_filter_pct}
                if check_market_hours:
                    filter_kwargs["enforce_quote_window"] = True
                is_trend_day, filter_details = self.check_morning_trend_filter(
                    kite, **filter_kwargs
                )
                if is_trend_day:
                    err_msg = (
                        f"Morning Trend Filter triggered: NIFTY 09:15-10:00 range was "
                        f"{filter_details.get('range_pts')} pts ({filter_details.get('range_pct')}%) "
                        f">= threshold {morning_filter_pct}%. Skipping session today to preserve capital."
                    )
                    logger.warning(err_msg)
                    if self.notifier:
                        self.notifier.send_message(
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
                        "filter_details": filter_details
                    }
                    self.save_state(skipped_state)
                    return skipped_state

            logger.info(
                "Discovering strikes (Mode: %s, ATR Mult: %.2fx, Target Price: Rs %.1f, Min Leg Prem: Rs %.1f)...",
                strike_mode, atr_multiplier, target_price, min_leg_premium,
            )
            strike_kwargs: Dict[str, Any] = {
                "underlying": underlying,
                "target_price": target_price,
                "strike_mode": strike_mode,
                "atr_multiplier": atr_multiplier,
                "lots": lots,
            }
            if min_leg_premium != DEFAULT_MIN_LEG_PREMIUM:
                strike_kwargs["min_leg_premium"] = min_leg_premium
            peer_orb_syms = get_active_orb_symbols(self.state_file.parent, today_str=today_str) if underlying == "NIFTY" else set()
            if peer_orb_syms:
                logger.info("Excluding active ORB desk symbol(s) from strangle selection: %s", sorted(peer_orb_syms))
                strike_kwargs["exclude_symbols"] = peer_orb_syms
            try:
                strikes = find_strangle_strikes(kite, **strike_kwargs)
            except Exception as e:
                if is_token_error(e):
                    logger.warning("Token error during strike discovery (%s). Refreshing token and retrying...", e)
                    kite = self._ensure_kite_session(kite, force_login=True)
                    strikes = find_strangle_strikes(kite, **strike_kwargs)
                else:
                    raise

            mode = getattr(self.order_manager, "mode", "PAPER")
            self._print_plan(
                strikes,
                mode=mode,
                exit_time_str=exit_time_str,
                use_leg_sl=use_leg_sl,
                strategy_max_loss=strategy_max_loss,
            )

            if dry_run:
                logger.info("Dry-run complete. Strike plan displayed above. No orders submitted.")
                return {"status": "DRY_RUN", "strikes": strikes}

            ce_info = strikes["ce"]
            pe_info = strikes["pe"]
            total_qty = strikes["total_quantity"]
            entry_started_at = _now_ist_naive()
            set_order_lot_size(self.order_manager, int(strikes.get("lot_size") or 65))
            entering_state: Dict[str, Any] = {
                "status": "ENTERING",
                "mode": mode,
                "date": today_str,
                "underlying": underlying,
                "expiry": str(strikes.get("expiry") or ""),
                "lots": lots,
                "lot_size": int(strikes.get("lot_size") or 65),
                "quantity": total_qty,
                "product": getattr(self.order_manager, "product", "MIS"),
                "ce": {"symbol": ce_info["symbol"], "strike": ce_info.get("strike"), "status": "PENDING", "entry_price": ce_info.get("ltp", 0.0)},
                "pe": {"symbol": pe_info["symbol"], "strike": pe_info.get("strike"), "status": "PENDING", "entry_price": pe_info.get("ltp", 0.0)},
            }
            self.save_state(entering_state)

            # Place CE and PE entry orders concurrently to eliminate execution latency & unhedged delta
            from concurrent.futures import ThreadPoolExecutor

            def _place_leg_order(leg_sym: str, leg_ltp: float) -> Dict[str, Any]:
                return self.order_manager.sell(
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

            if getattr(self.order_manager, "kite", None) is not None:
                kite = self.order_manager.kite

            # Handle failures
            if ce_err and pe_err:
                if is_token_error(ce_err):
                    raise ce_err
                if is_token_error(pe_err):
                    raise pe_err
                err_msg = f"Failed to place CE entry order ({ce_info['symbol']}): {ce_err} (PE also failed: {pe_err})"
                logger.error(err_msg)
                if self.notifier:
                    self.notifier.send_message(format_strangle_error(err_msg))
                aborted_state = {
                    "status": "ABORTED",
                    "reason": err_msg,
                    "date": today_str,
                    "underlying": underlying,
                    "expiry": str(strikes.get("expiry")) if isinstance(strikes, dict) else None,
                    "ce": {"symbol": ce_info["symbol"], "status": "ERROR", "filled_quantity": 0, "total_quantity": total_qty, "entry_price": 0.0},
                    "pe": {"symbol": pe_info["symbol"], "status": "ERROR", "filled_quantity": 0, "total_quantity": total_qty, "entry_price": 0.0},
                }
                self.save_state(aborted_state)
                return aborted_state

            if ce_err and not pe_err:
                err_msg = f"Failed to place CE entry order ({ce_info['symbol']}): {ce_err}. Squaring off PE leg..."
                logger.error(err_msg)
                if self.notifier:
                    self.notifier.send_message(format_strangle_error(err_msg))
                pe_id = pe_order.get("order_id") if isinstance(pe_order, dict) else None
                pe_filled = 0
                pe_status: Dict[str, Any] = {}

                def _save_ce_abort_state() -> Dict[str, Any]:
                    aborted = {
                        "status": "ABORTED",
                        "reason": err_msg,
                        "date": today_str,
                        "underlying": underlying,
                        "expiry": str(strikes.get("expiry")) if isinstance(strikes, dict) else None,
                        "ce": {"symbol": ce_info["symbol"], "status": "ERROR", "filled_quantity": 0, "total_quantity": total_qty, "entry_price": 0.0},
                        "pe": {"symbol": pe_info["symbol"], "order_id": pe_id, "status": pe_status.get("status", "UNKNOWN"), "filled_quantity": pe_filled, "total_quantity": total_qty, "entry_price": float(pe_status.get("average_price") or pe_info["ltp"]) if pe_filled > 0 else 0.0},
                    }
                    self.save_state(aborted)
                    return aborted

                if pe_id:
                    try:
                        self.order_manager.cancel_order(pe_id)
                        pe_status = self.wait_for_order_completion(pe_id, timeout_seconds=5, poll_seconds=1)
                        pe_filled = int(pe_status.get("filled_quantity") or 0)
                        if pe_filled > 0:
                            logger.warning("PE leg was partially/fully filled (%d qty). Buying back to close exposure...", pe_filled)
                            leg_prod = getattr(self.order_manager, "product", "MIS")
                            rb_res = self.order_manager.buy_to_cover(
                                symbol=pe_info["symbol"],
                                quantity=pe_filled,
                                price=pe_info["ltp"],
                                reason="ABORT_CLEANUP",
                                order_type=order_type,
                                buffer_pct=limit_buffer_pct,
                                product=leg_prod,
                            )
                            rb_id = rb_res.get("order_id") if isinstance(rb_res, dict) else None
                            if mode == "LIVE" and isinstance(rb_id, str):
                                rb_st = self.wait_for_order_completion(rb_id, timeout_seconds=10, poll_seconds=1)
                                if rb_st.get("status") != "COMPLETE" and order_type.upper() != "MARKET":
                                    self.order_manager.cancel_order(rb_id)
                                    rb_post = self.wait_for_order_completion(rb_id, timeout_seconds=5, poll_seconds=1)
                                    rem_rb = max(0, pe_filled - int(rb_post.get("filled_quantity") or 0))
                                    if rem_rb > 0:
                                        mkt_rb = self.order_manager.buy_to_cover(
                                            symbol=pe_info["symbol"],
                                            quantity=rem_rb,
                                            price=pe_info["ltp"],
                                            reason="ABORT_CLEANUP",
                                            order_type="MARKET",
                                            product=leg_prod,
                                        )
                                        mkt_rb_id = mkt_rb.get("order_id") if isinstance(mkt_rb, dict) else None
                                        if isinstance(mkt_rb_id, str):
                                            self.wait_for_order_completion(mkt_rb_id, timeout_seconds=10, poll_seconds=1)
                    except Exception as clean_err:
                        _save_ce_abort_state()
                        if is_token_error(clean_err):
                            raise
                        logger.error("Failed to clean up PE leg after CE entry failure: %s", clean_err)
                aborted_state = _save_ce_abort_state()
                if is_token_error(ce_err):
                    raise ce_err
                return aborted_state

            if pe_err and not ce_err:
                err_msg = f"Failed to place PE entry order ({pe_info['symbol']}) after CE placed: {pe_err}. Squaring off CE leg..."
                logger.error(err_msg)
                if self.notifier:
                    self.notifier.send_message(format_strangle_error(err_msg))
                ce_id = ce_order.get("order_id") if isinstance(ce_order, dict) else None
                ce_filled = 0
                ce_status: Dict[str, Any] = {}

                def _save_pe_abort_state() -> Dict[str, Any]:
                    aborted = {
                        "status": "ABORTED",
                        "reason": err_msg,
                        "date": today_str,
                        "underlying": underlying,
                        "expiry": str(strikes.get("expiry")) if isinstance(strikes, dict) else None,
                        "ce": {"symbol": ce_info["symbol"], "order_id": ce_id, "status": ce_status.get("status", "UNKNOWN"), "filled_quantity": ce_filled, "total_quantity": total_qty, "entry_price": float(ce_status.get("average_price") or ce_info["ltp"]) if ce_filled > 0 else 0.0},
                        "pe": {"symbol": pe_info["symbol"], "status": "ERROR", "filled_quantity": 0, "total_quantity": total_qty, "entry_price": 0.0},
                    }
                    self.save_state(aborted)
                    return aborted

                if ce_id:
                    try:
                        self.order_manager.cancel_order(ce_id)
                        ce_status = self.wait_for_order_completion(ce_id, timeout_seconds=5, poll_seconds=1)
                        ce_filled = int(ce_status.get("filled_quantity") or 0)
                        if ce_filled > 0:
                            logger.warning("CE leg was partially/fully filled (%d qty). Buying back to close exposure...", ce_filled)
                            leg_prod = getattr(self.order_manager, "product", "MIS")
                            rb_res = self.order_manager.buy_to_cover(
                                symbol=ce_info["symbol"],
                                quantity=ce_filled,
                                price=ce_info["ltp"],
                                reason="ABORT_CLEANUP",
                                order_type=order_type,
                                buffer_pct=limit_buffer_pct,
                                product=leg_prod,
                            )
                            rb_id = rb_res.get("order_id") if isinstance(rb_res, dict) else None
                            if mode == "LIVE" and isinstance(rb_id, str):
                                rb_st = self.wait_for_order_completion(rb_id, timeout_seconds=10, poll_seconds=1)
                                if rb_st.get("status") != "COMPLETE" and order_type.upper() != "MARKET":
                                    self.order_manager.cancel_order(rb_id)
                                    rb_post = self.wait_for_order_completion(rb_id, timeout_seconds=5, poll_seconds=1)
                                    rem_rb = max(0, ce_filled - int(rb_post.get("filled_quantity") or 0))
                                    if rem_rb > 0:
                                        mkt_rb = self.order_manager.buy_to_cover(
                                            symbol=ce_info["symbol"],
                                            quantity=rem_rb,
                                            price=ce_info["ltp"],
                                            reason="ABORT_CLEANUP",
                                            order_type="MARKET",
                                            product=leg_prod,
                                        )
                                        mkt_rb_id = mkt_rb.get("order_id") if isinstance(mkt_rb, dict) else None
                                        if isinstance(mkt_rb_id, str):
                                            self.wait_for_order_completion(mkt_rb_id, timeout_seconds=10, poll_seconds=1)
                    except Exception as clean_err:
                        _save_pe_abort_state()
                        if is_token_error(clean_err):
                            raise
                        logger.error("Failed to clean up CE leg after PE entry failure: %s", clean_err)
                aborted_state = _save_pe_abort_state()
                if is_token_error(pe_err):
                    raise pe_err
                return aborted_state

            ce_id_raw = ce_order.get("order_id") if isinstance(ce_order, dict) else None
            pe_id_raw = pe_order.get("order_id") if isinstance(pe_order, dict) else None
            ce_id = str(ce_id_raw) if ce_id_raw else ""
            pe_id = str(pe_id_raw) if pe_id_raw else ""
            logger.info("Placed entry orders (CE: %s, PE: %s). Waiting up to %d s for execution...", ce_id or None, pe_id or None, order_timeout)

            wait_ids = [oid for oid in (ce_id, pe_id) if oid]
            statuses = self.wait_for_orders_completion(
                wait_ids,
                timeout_seconds=order_timeout,
                poll_seconds=poll_seconds,
                execute_once=execute_once
            )
            ce_status = statuses.get(ce_id, {}) if ce_id else {}
            pe_status = statuses.get(pe_id, {}) if pe_id else {}

            ce_filled = int(ce_status.get("filled_quantity") or 0)
            pe_filled = int(pe_status.get("filled_quantity") or 0)
            ce_done = (ce_status.get("status") == "COMPLETE") and (ce_filled == total_qty)
            pe_done = (pe_status.get("status") == "COMPLETE") and (pe_filled == total_qty)

            if not (ce_done and pe_done):
                logger.warning(
                    "Entry orders failed to fully complete within %d s (CE: status=%s, filled=%d/%d; PE: status=%s, filled=%d/%d). Aborting session.",
                    order_timeout,
                    ce_status.get("status"),
                    ce_filled,
                    total_qty,
                    pe_status.get("status"),
                    pe_filled,
                    total_qty
                )
                # 1. Cancel remaining open/pending order quantity on exchange and re-read settled fill count
                if ce_id and (ce_status.get("status") not in ("COMPLETE", "REJECTED", "CANCELLED") or ce_status.get("pending_quantity", 0) > 0):
                    self.order_manager.cancel_order(ce_id)
                    ce_post = self.wait_for_order_completion(ce_id, timeout_seconds=5, poll_seconds=1)
                    ce_filled = max(ce_filled, int(ce_post.get("filled_quantity") or 0))
                if pe_id and (pe_status.get("status") not in ("COMPLETE", "REJECTED", "CANCELLED") or pe_status.get("pending_quantity", 0) > 0):
                    self.order_manager.cancel_order(pe_id)
                    pe_post = self.wait_for_order_completion(pe_id, timeout_seconds=5, poll_seconds=1)
                    pe_filled = max(pe_filled, int(pe_post.get("filled_quantity") or 0))

                # 2. Fetch latest quotes to exit any filled quantities
                exit_quotes: Dict[str, Any] = {}
                if kite is not None:
                    try:
                        exit_quotes = kite.ltp([
                            f"NFO:{ce_info['symbol']}" if ":" not in ce_info['symbol'] else ce_info['symbol'],
                            f"NFO:{pe_info['symbol']}" if ":" not in pe_info['symbol'] else pe_info['symbol']
                        ])
                    except Exception as e:
                        logger.warning("Could not fetch latest quotes for abort square-off: %s", e)

                ce_exit_ltp = self._extract_ltp(exit_quotes, ce_info['symbol'], default=ce_info['ltp'])
                pe_exit_ltp = self._extract_ltp(exit_quotes, pe_info['symbol'], default=pe_info['ltp'])

                # 3. Square off any filled positions immediately (and verify completion / escalate in LIVE)
                for leg_sym, leg_filled, leg_exit_ltp, leg_side_lbl in (
                    (ce_info["symbol"], ce_filled, ce_exit_ltp, "CE"),
                    (pe_info["symbol"], pe_filled, pe_exit_ltp, "PE"),
                ):
                    if leg_filled <= 0:
                        continue
                    abort_reason = "ABORT_PARTIAL_FILL" if leg_filled < total_qty else "ABORT_UNMATCHED_LEG"
                    logger.warning("Exiting %d filled shares of %s %s (%s)", leg_filled, leg_side_lbl, leg_sym, abort_reason)
                    rb_res = self.order_manager.buy_to_cover(
                        leg_sym, leg_filled, leg_exit_ltp, reason=abort_reason, order_type=order_type, buffer_pct=limit_buffer_pct
                    )
                    rb_id = rb_res.get("order_id") if isinstance(rb_res, dict) else None
                    if mode == "LIVE" and isinstance(rb_id, str):
                        rb_st = self.wait_for_order_completion(rb_id, timeout_seconds=10, poll_seconds=1)
                        if rb_st.get("status") != "COMPLETE" and order_type.upper() != "MARKET":
                            self.order_manager.cancel_order(rb_id)
                            rb_post = self.wait_for_order_completion(rb_id, timeout_seconds=5, poll_seconds=1, execute_once=True)
                            rem_rb = max(0, leg_filled - int(rb_post.get("filled_quantity") or 0))
                            if rem_rb > 0:
                                self.order_manager.buy_to_cover(
                                    leg_sym, rem_rb, leg_exit_ltp, reason=abort_reason, order_type="MARKET"
                                )

                # 4. Telegram alert
                if self.notifier:
                    abort_msg = format_strangle_entry_abort(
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
                    self.notifier.send_message(abort_msg)

                aborted_state = {
                    "status": "ABORTED",
                    "reason": "ENTRY_ORDER_TIMEOUT",
                    "date": today_str,
                    "underlying": underlying,
                    "expiry": str(strikes["expiry"]),
                    "ce": {
                        "symbol": ce_info["symbol"],
                        "order_id": ce_id,
                        "status": ce_status.get("status"),
                        "filled_quantity": ce_filled,
                        "total_quantity": total_qty
                    },
                    "pe": {
                        "symbol": pe_info["symbol"],
                        "order_id": pe_id,
                        "status": pe_status.get("status"),
                        "filled_quantity": pe_filled,
                        "total_quantity": total_qty
                    }
                }
                self.save_state(aborted_state)
                return aborted_state

            # Both legs fully completed
            ce_exec_price = float(ce_status.get("average_price") or ce_info["ltp"])
            pe_exec_price = float(pe_status.get("average_price") or pe_info["ltp"])
            if ce_exec_price <= 0:
                ce_exec_price = ce_info["ltp"]
            if pe_exec_price <= 0:
                pe_exec_price = pe_info["ltp"]

            ce_sl = round(ce_exec_price * (1.0 + leg_sl_pct), 2)
            ce_tgt = round(ce_exec_price * 0.20, 2)
            pe_sl = round(pe_exec_price * (1.0 + leg_sl_pct), 2)
            pe_tgt = round(pe_exec_price * 0.20, 2)

            if self.notifier:
                active_loss_stops = []
                if use_leg_sl:
                    active_loss_stops.append(f"Per-leg {leg_sl_pct*100:.0f}% SL")
                if strategy_max_loss is not None and strategy_max_loss > 0:
                    active_loss_stops.append(f"Portfolio loss stop Rs {strategy_max_loss:,.0f}")
                loss_rule_desc = " + ".join(active_loss_stops) if active_loss_stops else "No loss stop"
                exit_rule_desc = f"{loss_rule_desc} | Target: 80% decay | Cutoff: {exit_time_str} IST"
                expiry_note = ""
                if strikes.get("switched_from_expiry"):
                    min_prem = float(strikes.get("min_leg_premium") or min_leg_premium)
                    expiry_note = f" (next-wk from {strikes['switched_from_expiry']}: leg LTP &lt; Rs {min_prem:.0f})"
                entry_msg = format_strangle_entry(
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
                    expiry_note=expiry_note,
                )
                self.notifier.send_message(entry_msg)

            state = {
                "status": "OPEN",
                "mode": mode,
                "date": today_str,
                "underlying": underlying,
                "expiry": str(strikes["expiry"]),
                "lots": strikes["total_lots"],
                "lot_size": strikes.get("lot_size", 65),
                "portfolio_loss_trigger": strategy_max_loss,
                "quantity": total_qty,
                "entry_time": entry_started_at.strftime("%H:%M:%S"),
                **({"last_pnl_eval_bar": _candle_slot_key(entry_started_at, candle_interval_minutes)} if candle_interval_minutes > 0 else {}),
                "why_taken": (
                    f"10:00 Strangle ({strike_mode} {atr_multiplier:.2f}x"
                    + (f", NextWk from {strikes['switched_from_expiry']}" if strikes.get("switched_from_expiry") else "")
                    + f") | Spot={strikes.get('spot', 0):.1f}"
                ),
                "ce": {
                    "symbol": ce_info["symbol"],
                    "strike": ce_info["strike"],
                    "entry_price": ce_exec_price,
                    "sl_price": ce_sl,
                    "target_price": ce_tgt,
                    "status": "OPEN",
                    "order_id": ce_id,
                    **({"order_ids": ce_order["order_ids"]} if isinstance(ce_order, dict) and ce_order.get("order_ids") else {}),
                    "exit_price": None,
                    "exit_reason": None
                },
                "pe": {
                    "symbol": pe_info["symbol"],
                    "strike": pe_info["strike"],
                    "entry_price": pe_exec_price,
                    "sl_price": pe_sl,
                    "target_price": pe_tgt,
                    "status": "OPEN",
                    "order_id": pe_id,
                    **({"order_ids": pe_order["order_ids"]} if isinstance(pe_order, dict) and pe_order.get("order_ids") else {}),
                    "exit_price": None,
                    "exit_reason": None
                }
            }
            self.save_state(state)

        # Monitoring Loop
        if kite is None:
            kite = getattr(self.order_manager, "kite", None)

        exit_h, exit_m = map(int, exit_time_str.split(":"))
        cutoff_time = dt_time(exit_h, exit_m)
        last_intraday_reconcile_ts = time.time()

        qty = int(state.get("quantity") or (lots * int(state.get("lot_size") or 65)))
        exit_results: List[bool] = []

        def _tracked_exit(*exit_args: Any, **exit_kwargs: Any) -> bool:
            ok = bool(self._safe_exit_leg(*exit_args, **exit_kwargs))
            exit_results.append(ok)
            return ok

        while state.get("status") == "OPEN":
            # Re-read the leg contracts every tick. _roll_untested_leg replaces a leg with a
            # new ATM strike, so a symbol captured once before the loop would keep polling the
            # OLD (already closed) contract: the new short would never be managed, and the
            # decay-target branch would buy back a leg we no longer hold (opening a naked long).
            ce_sym = state["ce"]["symbol"]
            pe_sym = state["pe"]["symbol"]
            # Periodic intraday broker reconciliation (LIVE) so manual Kite exits aren't re-entered
            if mode == "LIVE" and kite is not None and not execute_once and (time.time() - last_intraday_reconcile_ts) >= 60.0:
                reconciled = self.reconcile_with_broker(kite, state, underlying=underlying)
                if isinstance(reconciled, dict):
                    state = reconciled
                last_intraday_reconcile_ts = time.time()
                if state.get("status") != "OPEN":
                    break

            # Current time check: configured intraday cutoff (default 14:45 IST)
            if datetime.now().time() >= cutoff_time:
                logger.info("Intraday %s cutoff reached. Closing all open strangle legs.", exit_time_str)
                quotes: Dict[str, Any] = {}
                if kite is not None:
                    try:
                        quotes = kite.ltp([f"NFO:{ce_sym}" if ":" not in ce_sym else ce_sym,
                                           f"NFO:{pe_sym}" if ":" not in pe_sym else pe_sym])
                    except Exception as e:
                        logger.warning("Could not fetch final quotes at cutoff: %s", e)

                ce_fallback = state["ce"].get("last_ltp") or state["ce"].get("entry_price") or 0.0
                pe_fallback = state["pe"].get("last_ltp") or state["pe"].get("entry_price") or 0.0
                ce_ltp = self._extract_ltp(quotes, ce_sym, default=ce_fallback)
                pe_ltp = self._extract_ltp(quotes, pe_sym, default=pe_fallback)

                for name, symbol in (("ce", ce_sym), ("pe", pe_sym)):
                    if state[name].get("status") == "OPEN":
                        price = self._extract_ltp(quotes, symbol)
                        state[name]["sample_quote"] = price if price > 0 else None
                        observe_premium(state[name], price)

                from concurrent.futures import ThreadPoolExecutor

                cutoff_targets = [
                    (leg_n, leg_s, leg_p)
                    for leg_n, leg_s, leg_p in (("ce", ce_sym, ce_ltp), ("pe", pe_sym, pe_ltp))
                    if state[leg_n].get("status") == "OPEN"
                ]
                if len(cutoff_targets) == 2:
                    with ThreadPoolExecutor(max_workers=2) as exit_pool:
                        futs = [
                            exit_pool.submit(
                                self._safe_exit_leg,
                                leg_n, leg_s, qty, leg_p, "TIME_EXIT",
                                order_type, limit_buffer_pct, state, 1.5, True,
                            )
                            for leg_n, leg_s, leg_p in cutoff_targets
                        ]
                        for fut in futs:
                            fut.result()
                else:
                    for leg_n, leg_s, leg_p in cutoff_targets:
                        self._safe_exit_leg(leg_n, leg_s, qty, leg_p, "TIME_EXIT", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True)

                if state["ce"].get("status") == "CLOSED" and state["pe"].get("status") == "CLOSED":
                    total_day_pnl = self._get_current_day_pnl(state, qty)
                    state["status"] = "COMPLETED"
                    state["realized_pnl"] = total_day_pnl
                    self._record_completed_ledger(state)
                    self.save_state(state)
                    if self.notifier:
                        ce_fin = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else ce_ltp
                        pe_fin = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else pe_ltp
                        self.notifier.send_message(
                            format_strangle_cutoff_exit(exit_time_str, ce_fin, pe_fin, total_day_pnl)
                        )
                    break

                if execute_once:
                    break
                time.sleep(poll_seconds)
                continue

            # Evaluate PnL/SL/target only once per completed candle (cutoff above still fires every poll)
            should_eval_pnl, cur_candle_slot = _should_evaluate_candle_pnl(state, datetime.now(), candle_interval_minutes)
            if not should_eval_pnl:
                if execute_once:
                    break
                time.sleep(poll_seconds)
                continue

            # Fetch live quotes
            if kite is None:
                raise ValueError("KiteConnect instance required to poll live quotes.")

            try:
                symbols_to_query = [f"NFO:{ce_sym}" if ":" not in ce_sym else ce_sym,
                                    f"NFO:{pe_sym}" if ":" not in pe_sym else pe_sym]
                quotes = kite.ltp(symbols_to_query)
            except Exception as e:
                if is_token_error(e):
                    logger.warning("Token error during live quote polling (%s). Refreshing session...", e)
                    try:
                        kite = self._ensure_kite_session(kite, force_login=True)
                        quotes = kite.ltp(symbols_to_query)
                    except Exception as retry_err:
                        logger.error("Failed to fetch live quotes after re-authentication: %s", retry_err)
                        if execute_once:
                            break
                        time.sleep(poll_seconds)
                        continue
                else:
                    logger.error("Failed to fetch live quotes: %s", e)
                    if isinstance(e, RuntimeError) and self.notifier is not None:
                        self.notifier.send_message(format_strangle_quote_error(str(e)))
                    if execute_once:
                        break
                    time.sleep(poll_seconds)
                    continue

            ce_ltp = self._extract_ltp(quotes, ce_sym, default=state["ce"].get("last_ltp") or state["ce"].get("entry_price") or 0.0)
            pe_ltp = self._extract_ltp(quotes, pe_sym, default=state["pe"].get("last_ltp") or state["pe"].get("entry_price") or 0.0)
            for name, symbol in (("ce", ce_sym), ("pe", pe_sym)):
                if state[name].get("status") == "OPEN":
                    price = self._extract_ltp(quotes, symbol)
                    state[name]["sample_quote"] = price if price > 0 else None
                    observe_premium(state[name], price)
            state["portfolio_loss_trigger"] = strategy_max_loss
            state["ce"]["last_ltp"] = ce_ltp
            state["pe"]["last_ltp"] = pe_ltp

            ce_status = state["ce"].get("status")
            pe_status = state["pe"].get("status")
            ce_entry = float(state["ce"].get("entry_price") or 0.0)
            pe_entry = float(state["pe"].get("entry_price") or 0.0)
            ce_done_qty = int(state["ce"].get("exit_filled_qty") or 0)
            pe_done_qty = int(state["pe"].get("exit_filled_qty") or 0)
            ce_exit_val = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else ce_ltp
            pe_exit_val = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else pe_ltp
            ce_pnl = (
                ((ce_entry - ce_exit_val) * ce_done_qty + (ce_entry - ce_ltp) * max(0, qty - ce_done_qty))
                if ce_status == "OPEN"
                else (ce_entry - ce_exit_val) * qty
            )
            pe_pnl = (
                ((pe_entry - pe_exit_val) * pe_done_qty + (pe_entry - pe_ltp) * max(0, qty - pe_done_qty))
                if pe_status == "OPEN"
                else (pe_entry - pe_exit_val) * qty
            )
            total_strategy_pnl = ce_pnl + pe_pnl
            logger.info(
                "Tick | CE (%s): LTP=%.2f, P&L=Rs %.2f [%s] | PE (%s): LTP=%.2f, P&L=Rs %.2f [%s] | Total Strangle P&L=Rs %.2f",
                ce_sym, ce_ltp, ce_pnl, ce_status,
                pe_sym, pe_ltp, pe_pnl, pe_status,
                total_strategy_pnl
            )

            exit_results.clear()

            # 1. Evaluate strategy-level portfolio stop loss (circuit breaker)
            if strategy_max_loss is None or strategy_max_loss <= 0:
                effective_max_loss = None
            else:
                effective_max_loss = strategy_max_loss
            single_leg_exited_this_tick = False
            attempted_exit_legs = set()
            for pending_leg, pending_sym, pending_ltp in (("ce", ce_sym, ce_ltp), ("pe", pe_sym, pe_ltp)):
                if state[pending_leg].get("status") == "OPEN" and state[pending_leg].get("exit_pending_reason") == "CO_TARGET_EXIT":
                    co_retry = int(state[pending_leg].get("co_retry_count") or 0)
                    attempted_exit_legs.add(pending_leg)
                    if not _tracked_exit(
                        pending_leg, pending_sym, qty, pending_ltp, "CO_TARGET_EXIT",
                        order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=(co_retry >= 1),
                    ):
                        state[pending_leg]["co_retry_count"] = co_retry + 1
                        self.save_state(state)

            if effective_max_loss is not None and total_strategy_pnl <= -effective_max_loss:
                if use_leg_sl:
                    # In single-leg mode, exit ONLY the losing leg and arm cost trail (never cascade in the same tick!)
                    if state["ce"].get("status") == "OPEN" and state["pe"].get("status") == "OPEN":
                        if ce_pnl < pe_pnl:
                            logger.warning(
                                "Combined loss Rs %.2f >= limit Rs %.2f. Exiting losing CE leg (PnL: Rs %.2f). PE remains OPEN.",
                                abs(total_strategy_pnl), effective_max_loss, ce_pnl
                            )
                            attempted_exit_legs.add("ce")
                            if _tracked_exit("ce", ce_sym, qty, ce_ltp, "SINGLE_LEG_10K_EXIT", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True):
                                single_leg_exited_this_tick = True
                                if trail_to_cost and state["pe"].get("status") == "OPEN":
                                    state["pe"]["cost_trail_pending"] = True
                                    if pe_ltp < pe_entry:
                                        state["pe"]["sl_price"] = pe_entry
                                        state["pe"]["cost_trail_pending"] = False
                                    self.save_state(state)
                                if self.notifier:
                                    total_day_pnl = self._get_current_day_pnl(state, qty)
                                    ce_fin = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else ce_ltp
                                    ce_realized_pnl = (ce_entry - ce_fin) * qty
                                    self.notifier.send_message(
                                        format_strangle_portfolio_single_leg(
                                            total_strategy_pnl,
                                            effective_max_loss,
                                            "CE",
                                            ce_fin,
                                            ce_realized_pnl,
                                            "PE",
                                            pe_entry,
                                            total_day_pnl,
                                        )
                                    )
                        else:
                            logger.warning(
                                "Combined loss Rs %.2f >= limit Rs %.2f. Exiting losing PE leg (PnL: Rs %.2f). CE remains OPEN.",
                                abs(total_strategy_pnl), effective_max_loss, pe_pnl
                            )
                            attempted_exit_legs.add("pe")
                            if _tracked_exit("pe", pe_sym, qty, pe_ltp, "SINGLE_LEG_10K_EXIT", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True):
                                single_leg_exited_this_tick = True
                                if trail_to_cost and state["ce"].get("status") == "OPEN":
                                    state["ce"]["cost_trail_pending"] = True
                                    if ce_ltp < ce_entry:
                                        state["ce"]["sl_price"] = ce_entry
                                        state["ce"]["cost_trail_pending"] = False
                                    self.save_state(state)
                                if self.notifier:
                                    total_day_pnl = self._get_current_day_pnl(state, qty)
                                    pe_fin = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else pe_ltp
                                    pe_realized_pnl = (pe_entry - pe_fin) * qty
                                    self.notifier.send_message(
                                        format_strangle_portfolio_single_leg(
                                            total_strategy_pnl,
                                            effective_max_loss,
                                            "PE",
                                            pe_fin,
                                            pe_realized_pnl,
                                            "CE",
                                            ce_entry,
                                            total_day_pnl,
                                        )
                                    )
                    elif state["ce"].get("status") == "OPEN":
                        attempted_exit_legs.add("ce")
                        if _tracked_exit("ce", ce_sym, qty, ce_ltp, "STRATEGY_MAX_LOSS_10K", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True) and self.notifier:
                            total_day_pnl = self._get_current_day_pnl(state, qty)
                            self.notifier.send_message(
                                format_strangle_portfolio_stop(
                                    total_strategy_pnl, effective_max_loss, "Exited remaining CE leg!", total_day_pnl
                                )
                            )
                    elif state["pe"].get("status") == "OPEN":
                        attempted_exit_legs.add("pe")
                        if _tracked_exit("pe", pe_sym, qty, pe_ltp, "STRATEGY_MAX_LOSS_10K", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True) and self.notifier:
                            total_day_pnl = self._get_current_day_pnl(state, qty)
                            self.notifier.send_message(
                                format_strangle_portfolio_stop(
                                    total_strategy_pnl, effective_max_loss, "Exited remaining PE leg!", total_day_pnl
                                )
                            )
                else:
                    logger.warning(
                        "Total strategy loss Rs %.2f >= limit Rs %.2f. Triggering immediate portfolio exit for all open legs simultaneously.",
                        abs(total_strategy_pnl), effective_max_loss
                    )
                    ce_closed_ok = True
                    pe_closed_ok = True
                    if state["ce"].get("status") == "OPEN":
                        attempted_exit_legs.add("ce")
                        ce_closed_ok = _tracked_exit("ce", ce_sym, qty, ce_ltp, "STRATEGY_MAX_LOSS_10K", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True)
                    if state["pe"].get("status") == "OPEN":
                        attempted_exit_legs.add("pe")
                        pe_closed_ok = _tracked_exit("pe", pe_sym, qty, pe_ltp, "STRATEGY_MAX_LOSS_10K", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=True)
                    if self.notifier and ce_closed_ok and pe_closed_ok:
                        total_day_pnl = self._get_current_day_pnl(state, qty)
                        self.notifier.send_message(
                            format_strangle_portfolio_stop(
                                total_strategy_pnl, effective_max_loss, "Exited all open legs!", total_day_pnl
                            )
                        )

            # Skip leg SL check on same tick after SINGLE_LEG_10K_EXIT to prevent instant cascade double-exit
            if not single_leg_exited_this_tick:
                # 2. Apply any pending cost trail once surviving leg moves below entry
                for l_name, l_ltp, l_entry in (("ce", ce_ltp, ce_entry), ("pe", pe_ltp, pe_entry)):
                    leg_d = state[l_name]
                    cur_sl = float(leg_d["sl_price"]) if leg_d.get("sl_price") is not None else l_entry
                    if (
                        leg_d.get("status") == "OPEN"
                        and leg_d.get("cost_trail_pending")
                        and cur_sl > l_entry
                        and l_ltp < l_entry
                    ):
                        leg_d["sl_price"] = l_entry
                        leg_d["cost_trail_pending"] = False
                        self.save_state(state)
                        logger.info("Locked pending cost trail for %s @ Rs %.2f", l_name.upper(), l_entry)

                # 3. Evaluate individual CE leg
                if state["ce"].get("status") == "OPEN" and "ce" not in attempted_exit_legs:
                    ce_sl = state["ce"].get("sl_price")
                    ce_target = state["ce"].get("target_price")

                    if use_leg_sl and ce_sl is not None and ce_ltp >= ce_sl:
                        logger.warning("CE Stop-Loss hit! LTP: %.2f >= SL: %.2f. Exiting CE leg only.", ce_ltp, ce_sl)
                        sl_retry = int(state["ce"].get("sl_retry_count") or 0)
                        if _tracked_exit("ce", ce_sym, qty, ce_ltp, "STOP_LOSS", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=(sl_retry >= 1)):
                            if trail_to_cost and state["pe"].get("status") == "OPEN":
                                state["pe"]["cost_trail_pending"] = True
                                if pe_ltp < pe_entry:
                                    state["pe"]["sl_price"] = pe_entry
                                    state["pe"]["cost_trail_pending"] = False
                                    logger.info("Trailed PE stop-loss to cost/breakeven: %.2f", pe_entry)
                                self.save_state(state)
                            if self.notifier:
                                ce_fin = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else ce_ltp
                                leg_pnl = (ce_entry - ce_fin) * qty
                                total_day_pnl = self._get_current_day_pnl(state, qty)
                                trail_note = f"\nPE leg stop loss trailed to cost (₹{pe_entry:.2f})." if (trail_to_cost and state['pe'].get('status') == 'OPEN' and state['pe'].get('sl_price') == pe_entry) else ""
                                self.notifier.send_message(
                                    format_strangle_leg_sl(
                                        "CE", ce_sym, ce_fin, float(ce_sl), "PE", trail_note, leg_pnl, total_day_pnl
                                    )
                                )
                        else:
                            state["ce"]["sl_retry_count"] = sl_retry + 1
                            self.save_state(state)

                    elif ce_target is not None and ce_ltp <= ce_target:
                        logger.info("CE Decay Target reached! LTP: %.2f <= Target: %.2f.", ce_ltp, ce_target)
                        if _tracked_exit("ce", ce_sym, qty, ce_ltp, "DECAY_TARGET", order_type, limit_buffer_pct, state, min_buffer_rs=1.5):
                            ce_fin = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else ce_ltp
                            if state["pe"].get("status") == "OPEN":
                                comb_pnl = ((ce_entry - ce_fin) + (pe_entry - pe_ltp)) * qty + float(state.get("rolled_realized_pnl") or 0.0)
                                if roll_untested and comb_pnl <= 0 and not state.get("rolled"):
                                    if not self._roll_untested_leg("ce", "CE", qty, kite, state, order_type, limit_buffer_pct, order_timeout, leg_sl_pct=leg_sl_pct) and not use_leg_sl:
                                        state["pe"]["exit_pending_reason"] = "CO_TARGET_EXIT"
                                        self.save_state(state)
                                        _tracked_exit("pe", pe_sym, qty, pe_ltp, "CO_TARGET_EXIT", order_type, limit_buffer_pct, state, min_buffer_rs=1.5)
                                elif not use_leg_sl:
                                    state["pe"]["exit_pending_reason"] = "CO_TARGET_EXIT"
                                    self.save_state(state)
                                    _tracked_exit("pe", pe_sym, qty, pe_ltp, "CO_TARGET_EXIT", order_type, limit_buffer_pct, state, min_buffer_rs=1.5)
                            if self.notifier:
                                ce_entry = float(state["ce"]["entry_price"])
                                leg_pnl = (ce_entry - ce_fin) * qty
                                total_day_pnl = self._get_current_day_pnl(state, qty)
                                self.notifier.send_message(
                                    format_strangle_decay_target("CE", ce_sym, ce_fin, float(ce_target), leg_pnl, total_day_pnl)
                                )

                # 4. Evaluate individual PE leg
                if state["pe"].get("status") == "OPEN" and "pe" not in attempted_exit_legs:
                    pe_sl = state["pe"].get("sl_price")
                    pe_target = state["pe"].get("target_price")

                    if use_leg_sl and pe_sl is not None and pe_ltp >= pe_sl:
                        logger.warning("PE Stop-Loss hit! LTP: %.2f >= SL: %.2f. Exiting PE leg only.", pe_ltp, pe_sl)
                        sl_retry = int(state["pe"].get("sl_retry_count") or 0)
                        if _tracked_exit("pe", pe_sym, qty, pe_ltp, "STOP_LOSS", order_type, limit_buffer_pct, state, min_buffer_rs=1.5, escalate_to_market=(sl_retry >= 1)):
                            if trail_to_cost and state["ce"].get("status") == "OPEN":
                                state["ce"]["cost_trail_pending"] = True
                                if ce_ltp < ce_entry:
                                    state["ce"]["sl_price"] = ce_entry
                                    state["ce"]["cost_trail_pending"] = False
                                    logger.info("Trailed CE stop-loss to cost/breakeven: %.2f", ce_entry)
                                self.save_state(state)
                            if self.notifier:
                                pe_fin = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else pe_ltp
                                leg_pnl = (pe_entry - pe_fin) * qty
                                total_day_pnl = self._get_current_day_pnl(state, qty)
                                trail_note = f"\nCE leg stop loss trailed to cost (₹{ce_entry:.2f})." if (trail_to_cost and state['ce'].get('status') == 'OPEN' and state['ce'].get('sl_price') == ce_entry) else ""
                                self.notifier.send_message(
                                    format_strangle_leg_sl(
                                        "PE", pe_sym, pe_fin, float(pe_sl), "CE", trail_note, leg_pnl, total_day_pnl
                                    )
                                )
                        else:
                            state["pe"]["sl_retry_count"] = sl_retry + 1
                            self.save_state(state)

                    elif pe_target is not None and pe_ltp <= pe_target:
                        logger.info("PE Decay Target reached! LTP: %.2f <= Target: %.2f.", pe_ltp, pe_target)
                        if _tracked_exit("pe", pe_sym, qty, pe_ltp, "DECAY_TARGET", order_type, limit_buffer_pct, state, min_buffer_rs=1.5):
                            pe_fin = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else pe_ltp
                            if state["ce"].get("status") == "OPEN":
                                comb_pnl = ((ce_entry - ce_ltp) + (pe_entry - pe_fin)) * qty + float(state.get("rolled_realized_pnl") or 0.0)
                                if roll_untested and comb_pnl <= 0 and not state.get("rolled"):
                                    if not self._roll_untested_leg("pe", "PE", qty, kite, state, order_type, limit_buffer_pct, order_timeout, leg_sl_pct=leg_sl_pct) and not use_leg_sl:
                                        state["ce"]["exit_pending_reason"] = "CO_TARGET_EXIT"
                                        self.save_state(state)
                                        _tracked_exit("ce", ce_sym, qty, ce_ltp, "CO_TARGET_EXIT", order_type, limit_buffer_pct, state, min_buffer_rs=1.5)
                                elif not use_leg_sl:
                                    state["ce"]["exit_pending_reason"] = "CO_TARGET_EXIT"
                                    self.save_state(state)
                                    _tracked_exit("ce", ce_sym, qty, ce_ltp, "CO_TARGET_EXIT", order_type, limit_buffer_pct, state, min_buffer_rs=1.5)
                            if self.notifier:
                                pe_entry = float(state["pe"]["entry_price"])
                                leg_pnl = (pe_entry - pe_fin) * qty
                                total_day_pnl = self._get_current_day_pnl(state, qty)
                                self.notifier.send_message(
                                    format_strangle_decay_target("PE", pe_sym, pe_fin, float(pe_target), leg_pnl, total_day_pnl)
                                )

            # If both legs closed, complete session
            if state["ce"].get("status") == "CLOSED" and state["pe"].get("status") == "CLOSED":
                logger.info("Both strangle legs closed. Marking session as COMPLETED.")
                state["status"] = "COMPLETED"
                gross_pnl = self._get_current_day_pnl(state, qty)
                state["realized_pnl"] = gross_pnl
                self._record_completed_ledger(state)
                if self.notifier:
                    ce_fin = float(state["ce"]["exit_price"]) if state["ce"].get("exit_price") is not None else float(state["ce"].get("entry_price") or 0.0)
                    pe_fin = float(state["pe"]["exit_price"]) if state["pe"].get("exit_price") is not None else float(state["pe"].get("entry_price") or 0.0)
                    ce_pnl = (float(state["ce"].get("entry_price") or 0.0) - ce_fin) * qty
                    pe_pnl = (float(state["pe"].get("entry_price") or 0.0) - pe_fin) * qty
                    summary_msg = format_strangle_completed(
                        state["ce"]["exit_reason"], ce_pnl, state["pe"]["exit_reason"], pe_pnl, gross_pnl
                    )
                    self.notifier.send_message(summary_msg)

            if candle_interval_minutes > 0:
                exit_failed = not all(exit_results)
                state["exit_pending_retry"] = exit_failed
                if not exit_failed and cur_candle_slot is not None:
                    state["last_pnl_eval_bar"] = cur_candle_slot

            self.save_state(state)

            if execute_once:
                logger.info("execute_once=True: exiting monitoring loop after single evaluation.")
                break

            if state.get("status") == "COMPLETED":
                break

            time.sleep(poll_seconds)

        return state

    def run_scheduler(
        self,
        underlying: str = "NIFTY",
        lots: int = 10,
        poll_seconds: int = 5,
        kite: Optional[Any] = None,
        strategy_max_loss: Optional[float] = 0.0,
        use_leg_sl: bool = True,
        leg_sl_pct: float = 0.70,
        trail_to_cost: bool = False,
        roll_untested: bool = True,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        ignore_holidays: bool = False,
        order_timeout: int = 300,
        entry_time_str: str = "10:00",
        exit_time_str: str = "15:15",
        idle_sleep_seconds: int = 15,
        max_iterations: Optional[int] = None,
        morning_filter: bool = True,
        morning_filter_pct: float = 0.60,
        strike_mode: str = "ATR",
        atr_multiplier: float = 1.25,
        target_price: float = 30.0,
        max_adr14: float = 0.0,
        check_market_hours: bool = False,
        enforce_regime: bool = True,
        skip_event_days: bool = True,
        candle_interval_minutes: int = 5,
        min_leg_premium: float = DEFAULT_MIN_LEG_PREMIUM,
    ) -> None:
        """
        Runs the automated daily daemon scheduler for the 10:00 AM Short Strangle Desk.
        - Continuously runs in background (ideal for Docker Compose and Cloud VPS)
        - Logs hourly heartbeat with market status
        - Skips weekends and official NSE trading holidays
        - If active trade exists for today: resumes monitoring until completion
        - At 10:00 AM IST: executes option chain scan, places dual-leg entry, and starts monitoring loop
        - At the configured exit cutoff: closes any remaining open positions
        - Outside market hours (e.g. evening 18:33 IST): sleeps peacefully and never submits orders
        """
        mode = getattr(self.order_manager, "mode", "PAPER")
        logger.info(
            "Starting 10:00 AM Strangle Desk Daemon [%s] (Lots: %d, Entry: %s IST, Cutoff: %s IST)...",
            mode, lots, entry_time_str, exit_time_str
        )
        # Daemon started notification removed per policy (alerts only on entry, exit, sl)

        entry_h, entry_m = map(int, entry_time_str.split(":"))
        exit_h, exit_m = map(int, exit_time_str.split(":"))
        cutoff_time = dt_time(exit_h, exit_m)
        last_heartbeat_hour: int = -1
        last_holiday_date: Optional[date] = None
        last_totp_login_date: Optional[date] = None
        last_sod_plan_date: Optional[date] = None
        last_idle_reconcile_time: float = 0.0
        last_phase_logged: Optional[str] = None
        iteration = 0

        while True:
            if max_iterations is not None and iteration >= max_iterations:
                logger.info("Reached max iterations (%d). Stopping scheduler.", max_iterations)
                break
            iteration += 1

            now = _now_ist_naive()
            today_d = now.date()
            current_t = now.time()

            # Heartbeat once per hour
            if now.hour != last_heartbeat_hour:
                last_heartbeat_hour = now.hour
                heartbeat_state = self.load_state() or {}
                hol_closed, _ = is_trading_holiday(check_date=today_d) if not ignore_holidays else (False, None)
                market_status = "OPEN" if (dt_time(9, 15) <= current_t <= dt_time(15, 30) and not hol_closed) else "CLOSED"
                logger.info(
                    "Strangle scheduler heartbeat [%s] | Market: %s | Today State: %s | Realized P&L: Rs %.2f",
                    now.strftime("%Y-%m-%d %H:%M:%S"),
                    market_status,
                    heartbeat_state.get("status", "IDLE"),
                    float(heartbeat_state.get("realized_pnl", 0.0))
                )

            # Check weekends and holidays
            if not ignore_holidays:
                is_holiday, reason = is_trading_holiday(check_date=today_d)
                if is_holiday:
                    if last_holiday_date != today_d:
                        logger.info("Exchange is closed today (%s: %s). Scheduler waiting for next trading day.", today_d, reason)
                        last_holiday_date = today_d
                    time.sleep(idle_sleep_seconds)
                    continue

            # Morning 08:00 AM IST TOTP Login Renewal:
            # Renew Zerodha access token once per day at or after 08:00 AM IST on trading days.
            # Ensures all daily activities (10:00 AM entry, order fills, quotes) use freshly minted credentials.
            if current_t >= dt_time(8, 0) and last_totp_login_date != today_d:
                try:
                    kite = self.perform_daily_morning_login(kite)
                    last_totp_login_date = today_d
                except Exception as e:
                    logger.error("Failed daily 08:00 AM morning TOTP login: %s", e, exc_info=True)

            # Start-of-Day Desk Plan Telegram alert (once per trading day when ADR regime gate is enabled)
            if (
                max_adr14 > 0
                and dt_time(9, 15) <= current_t <= dt_time(15, 30)
                and last_sod_plan_date != today_d
                and kite is not None
            ):
                try:
                    adr14 = fetch_daily_adr(kite, period=14, default_adr=0.0)
                    last_sod_plan_date = today_d
                    plan_msg = format_daily_desk_plan(today_d, adr14, max_adr14)
                    if adr14 > max_adr14:
                        logger.info("Daily Desk Plan (%s): ADR14=%.1f > %.0f -> Desk 1 PAUSED, Desk 4 ACTIVE", today_d, adr14, max_adr14)
                    else:
                        logger.info("Daily Desk Plan (%s): ADR14=%.1f <= %.0f -> BOTH Desk 1 & Desk 4 ACTIVE", today_d, adr14, max_adr14)
                    if self.notifier:
                        self.notifier.send_message(plan_msg)
                except Exception as e:
                    logger.warning("Failed to send start-of-day desk plan: %s", e)

            # Check today's state
            state = self.load_state()
            today_str = today_d.strftime("%Y-%m-%d")

            # 1. If an active trade already exists for today, resume monitoring it!
            if state is not None and state.get("date") == today_str and state.get("status") == "OPEN":
                logger.info("Resuming active session from today (%s)...", today_str)
                try:
                    self.run_session(
                        underlying=underlying,
                        lots=lots,
                        poll_seconds=poll_seconds,
                        kite=kite,
                        strategy_max_loss=strategy_max_loss,
                        use_leg_sl=use_leg_sl,
                        leg_sl_pct=leg_sl_pct,
                        trail_to_cost=trail_to_cost,
                        roll_untested=roll_untested,
                        order_type=order_type,
                        limit_buffer_pct=limit_buffer_pct,
                        ignore_holidays=ignore_holidays,
                        order_timeout=order_timeout,
                        morning_filter=morning_filter,
                        morning_filter_pct=morning_filter_pct,
                        strike_mode=strike_mode,
                        atr_multiplier=atr_multiplier,
                        target_price=target_price,
                        exit_time_str=exit_time_str,
                        max_adr14=max_adr14,
                        check_market_hours=check_market_hours,
                        enforce_regime=enforce_regime,
                        skip_event_days=skip_event_days,
                        candle_interval_minutes=candle_interval_minutes,
                        min_leg_premium=min_leg_premium,
                    )
                except Exception as e:
                    logger.exception("Error during active strangle session: %s", e)
                time.sleep(idle_sleep_seconds)
                continue

            # 2. If today's session is already completed or skipped by a pre-entry gate,
            #    wait for the next trading day.
            #    NOTE: ABORTED is deliberately excluded. An aborted entry can still hold a
            #    filled leg, so it must reach the broker reconciliation in step 4, which
            #    re-adopts any residual short for management instead of abandoning it.
            if state is not None and state.get("date") == today_str and (
                state.get("status") == "COMPLETED"
                or str(state.get("status", "")).startswith("SKIPPED_")
            ):
                phase_key = f"DONE:{today_str}:{state.get('status')}"
                if last_phase_logged != phase_key:
                    logger.info("Today's session (%s) is %s. Waiting for next trading day.", today_str, state.get("status"))
                    last_phase_logged = phase_key
                time.sleep(idle_sleep_seconds)
                continue

            # 3. Market Hours Guard: Outside regular NSE trading hours (09:15 - 15:30 IST) or on weekends, sleep peacefully
            is_market_hours = (dt_time(9, 15) <= current_t <= dt_time(15, 30)) and (now.weekday() < 5 or ignore_holidays)
            if not is_market_hours:
                phase_key = f"CLOSED:{today_str}"
                if last_phase_logged != phase_key:
                    logger.info("Market closed (current IST: %s). Scheduler sleeping until market open.", now.strftime("%H:%M:%S"))
                    last_phase_logged = phase_key
                time.sleep(idle_sleep_seconds)
                continue

            # 4. During Market Hours: Reconcile with broker positions in LIVE mode
            mode = getattr(self.order_manager, "mode", "PAPER")
            if mode == "LIVE" and kite is not None:
                # If an active trade exists locally, reconcile every loop to detect external broker exits.
                # If state is None / idle, throttle queries to at most once per 60s to conserve API limits.
                should_reconcile = True
                if (
                    (state is None or state.get("status") not in ("OPEN",))
                    and last_idle_reconcile_time
                    and (time.time() - last_idle_reconcile_time) < 60.0
                ):
                    should_reconcile = False

                if should_reconcile:
                    kite = self._ensure_kite_session(kite, check_market_hours=True, ignore_holidays=ignore_holidays)
                    state = self.reconcile_with_broker(kite, state, underlying=underlying, use_leg_sl=use_leg_sl)
                    last_idle_reconcile_time = time.time()
                    if state is not None and state.get("date") == today_str and state.get("status") == "OPEN":
                        continue

            # 5. If before 10:00 AM (e.g. 09:15-09:59 IST), wait for entry time
            if current_t < dt_time(entry_h, entry_m):
                phase_key = f"PRE_ENTRY:{today_str}"
                if last_phase_logged != phase_key:
                    logger.info("Market open; waiting for %s IST entry window (current: %s).", entry_time_str, now.strftime("%H:%M:%S"))
                    last_phase_logged = phase_key
                time.sleep(idle_sleep_seconds)
                continue

            # 6. If within 5-minute entry window on trading days (safe across hour boundaries and before cutoff):
            entry_window_start = dt_time(entry_h, entry_m)
            end_total_m = min(entry_h * 60 + entry_m + 5, 23 * 60 + 59)
            entry_window_end = dt_time(end_total_m // 60, end_total_m % 60)
            if entry_window_start <= current_t <= entry_window_end and current_t < cutoff_time:
                logger.info("Triggering 10:00 AM Strangle entry for %s...", today_str)
                try:
                    kite = self._ensure_kite_session(kite, check_market_hours=True, ignore_holidays=ignore_holidays)
                    session_res = self.run_session(
                        underlying=underlying,
                        lots=lots,
                        poll_seconds=poll_seconds,
                        kite=kite,
                        strategy_max_loss=strategy_max_loss,
                        use_leg_sl=use_leg_sl,
                        leg_sl_pct=leg_sl_pct,
                        trail_to_cost=trail_to_cost,
                        roll_untested=roll_untested,
                        order_type=order_type,
                        limit_buffer_pct=limit_buffer_pct,
                        ignore_holidays=ignore_holidays,
                        order_timeout=order_timeout,
                        morning_filter=morning_filter,
                        morning_filter_pct=morning_filter_pct,
                        strike_mode=strike_mode,
                        atr_multiplier=atr_multiplier,
                        target_price=target_price,
                        exit_time_str=exit_time_str,
                        max_adr14=max_adr14,
                        check_market_hours=check_market_hours,
                        enforce_regime=enforce_regime,
                        skip_event_days=skip_event_days,
                        candle_interval_minutes=candle_interval_minutes,
                        min_leg_premium=min_leg_premium,
                    )
                    if isinstance(session_res, dict) and (
                        session_res.get("status") in ("ABORTED", "COMPLETED")
                        or str(session_res.get("status", "")).startswith("SKIPPED_")
                    ):
                        logger.info("Strangle session returned %s. Pausing before next scheduler cycle.", session_res.get("status"))
                except Exception as e:
                    logger.exception("Error during 10:00 AM strangle session: %s", e)
                time.sleep(idle_sleep_seconds)
                continue

            # 7. Outside entry window during market hours (e.g. started after 10:05 IST with IDLE state): sleep
            phase_key = f"POST_WINDOW:{today_str}"
            if last_phase_logged != phase_key:
                logger.info(
                    "Entry window (%02d:%02d-%02d:%02d IST) has passed for %s and no open position found; idle until next trading day.",
                    entry_h, entry_m, end_total_m // 60, end_total_m % 60, today_str,
                )
                last_phase_logged = phase_key
            time.sleep(idle_sleep_seconds)
