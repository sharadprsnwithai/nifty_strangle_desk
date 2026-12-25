"""Strategy desk orchestrator for the MCX GOLDM 5 PM option buying strategy."""
from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Set, Tuple, runtime_checkable

from kite.client import is_token_error
from notifications.formatters import (
    format_mcx_5pm_entry,
    format_mcx_5pm_error,
    format_mcx_5pm_exit,
    format_mcx_5pm_partial,
    format_mcx_5pm_reconciled,
    format_mcx_5pm_unresolved,
    format_state_fallback_warning,
)
from strategy.broker_utils import strip_exchange_prefix
from strategy.ledger import DEFAULT_LEDGER_FILE, append_trade_ledger
from strategy.mcx_goldm_5pm_buyer.executor import (
    Mcx5pmExecutionResult,
    Mcx5pmExecutor,
    _TERMINAL_STATUSES,
    sum_mcx_broker_long,
)
from strategy.mcx_goldm_5pm_buyer.models import Mcx5pmBuyerConfig, Mcx5pmPositionState
from strategy.mcx_goldm_5pm_buyer.signals import (
    BAR_MINUTES,
    IST,
    Mcx5pmBarIndicators,
    Mcx5pmCandidate,
    McxContractPair,
    _round_strike,
    ceil_to_tick,
    compute_dual_ema_ha_indicators,
    evaluate_ema_exit,
    evaluate_entry_signal,
    extract_bid_ask_oi,
    filter_completed_15m_bars,
    find_option_tradingsymbol,
    floor_to_tick,
    get_active_mcx_spread_symbols,
    is_mcx_session_open,
    normalize_ist_dt,
    resolve_goldm_contracts,
    validate_option_liquidity,
)
from strategy.mcx_spreads.specs import McxSpreadInstrumentSpec, compute_mcx_spread_leg_charges, get_mcx_spread_spec
from strategy.protocols import OrderExecutionPort, PositionBook
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.mcx_goldm_5pm_buyer.desk")


@runtime_checkable
class Mcx5pmQuoteFeed(Protocol):
    """Minimal Kite market-data protocol required by McxGoldm5pmBuyerDesk."""

    def instruments(self, exchange: str) -> Any: ...
    def quote(self, symbols: Any) -> Any: ...
    def ltp(self, symbols: Any) -> Any: ...
    def historical_data(self, *args: Any, **kwargs: Any) -> Any: ...


def _default_now_ist() -> datetime:
    return datetime.now(IST)


def _floor_15m_slot(dt_ist: datetime) -> datetime:
    minute = (dt_ist.minute // BAR_MINUTES) * BAR_MINUTES
    return dt_ist.replace(minute=minute, second=0, microsecond=0)


def _compute_dte_cal(opt_expiry: str, today: date) -> int:
    if not opt_expiry:
        return 0
    try:
        return (date.fromisoformat(opt_expiry) - today).days
    except ValueError:
        return 0


class McxGoldm5pmBuyerDesk:
    """5-second polling MCX GOLDM evening option buying desk."""

    def __init__(
        self,
        kite: Any,
        order_manager: OrderExecutionPort,
        config: Mcx5pmBuyerConfig,
        notifier: Any = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        session_refresher: Optional[Callable[..., Any]] = None,
        ledger_path: Path = DEFAULT_LEDGER_FILE,
    ) -> None:
        self.kite = kite
        self.order_manager = order_manager
        self.config = config
        self.spec: McxSpreadInstrumentSpec = get_mcx_spread_spec(config.symbol)
        self.notifier = notifier
        self.now_fn = now_fn or _default_now_ist
        self.session_refresher = session_refresher
        self.ledger_path = Path(ledger_path)

        self.state_store = JsonStateStore(
            Path(config.state_file),
            on_fallback=self._handle_state_fallback,
        )
        self.executor = Mcx5pmExecutor(
            order_manager=order_manager,
            spec=self.spec,
            state_store=self.state_store,
            product=config.product,
        )
        self.state = Mcx5pmPositionState(
            symbol=self.spec.name,
            contract_multiplier=self.spec.contract_multiplier,
            mode=config.mode,
        )
        self._instruments_cache: List[Dict[str, Any]] = []
        self._instruments_cache_date: Optional[date] = None
        self._bars_cache: List[Dict[str, Any]] = []
        self._bars_cache_slot: Optional[datetime] = None
        self._bars_cache_token: Optional[int] = None
        self._last_reconcile_at: Optional[datetime] = None
        self._empty_reconcile_count: int = 0
        self._last_entry_fail_at: Optional[datetime] = None
        self._last_unresolved_alert_key: str = ""
        self._skip_gate_day: Optional[date] = None
        self._skip_gate_key: str = ""
        self._session_refreshed_date: Optional[date] = None
        self._startup_reconciled: bool = False
        self.load_state()

    def _log_prefix(self) -> str:
        return f"[MCX-5PM-{self.config.mode} {self.spec.name}]"

    def _handle_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        logger.warning(
            "%s Primary state save failed at %s (%s); fell back to %s.",
            self._log_prefix(),
            primary,
            err,
            fallback,
        )
        self._notify(format_state_fallback_warning(primary, err, fallback))

    def _notify(self, html_msg: str) -> None:
        if self.notifier is None:
            return
        send_fn = getattr(self.notifier, "send_message", None)
        if callable(send_fn):
            try:
                send_fn(html_msg)
            except Exception as exc:
                logger.warning("%s Telegram notification failed: %s", self._log_prefix(), exc)

    def _alert_unresolved_once(self, prev_oid: str, prev_side: str, err: str) -> None:
        alert_key = prev_oid or prev_side
        if self._last_unresolved_alert_key != alert_key:
            self._last_unresolved_alert_key = alert_key
            self._notify(format_mcx_5pm_unresolved(self.config.mode, self.state.opt_tsym, prev_side, prev_oid, err))

    def _log_skip_gate(self, today: date, key: str, msg: str, level: int = logging.INFO) -> None:
        if self._skip_gate_day != today or self._skip_gate_key != key:
            self._skip_gate_day = today
            self._skip_gate_key = key
            logger.log(level, "%s %s", self._log_prefix(), msg)

    def _record_retired_order_id(self, order_id: str) -> None:
        self.executor.record_retired_order_ids(self.state, order_id)

    def _clear_state_order_slices(self, *extra_order_ids: str) -> None:
        """Clear slice mappings for all tracked/retired order IDs (never tradingsymbols)."""
        self.executor.clear_state_order_slices(self.state, *extra_order_ids)

    def _archive_today_order_ids(self, *extra_order_ids: str) -> None:
        raw_retired = self.state.extra.get("_retired_order_ids")
        retired = [str(x) for x in raw_retired if x] if isinstance(raw_retired, list) else []
        raw_today = self.state.extra.get("_today_order_ids")
        today_ids: List[str] = [str(x) for x in raw_today if x] if isinstance(raw_today, list) else []
        for oid in (
            self.state.entry_order_id,
            self.state.tp_order_id,
            self.state.exit_order_id,
            *retired,
            *extra_order_ids,
        ):
            if oid and str(oid) not in today_ids:
                today_ids.append(str(oid))
        if today_ids:
            self.state.extra["_today_order_ids"] = today_ids

    def _reset_and_clear_leg(self, *extra_order_ids: str) -> None:
        self._archive_today_order_ids(*extra_order_ids)
        self._clear_state_order_slices(*extra_order_ids)
        self.state.reset_active_leg()
        self.save_state()

    def load_state(self) -> None:
        raw = self.state_store.load()
        if raw:
            loaded = Mcx5pmPositionState.from_dict(raw)
            if loaded.mode and loaded.mode != self.config.mode:
                logger.warning(
                    "%s State mode mismatch (state=%s vs desk=%s) in %s; resetting to fresh IDLE state.",
                    self._log_prefix(),
                    loaded.mode,
                    self.config.mode,
                    self.state_store.state_file,
                )
                return
            self.state = loaded
            logger.info(
                "%s Loaded state (%s): status=%s, trades_today=%d, opt=%s (%d).",
                self._log_prefix(),
                self.state_store.state_file,
                self.state.status,
                self.state.trades_today,
                self.state.opt_tsym or "-",
                self.state.filled_qty,
            )
        else:
            logger.info("%s Initialized fresh IDLE state (%s).", self._log_prefix(), self.state_store.state_file)

    def save_state(self) -> bool:
        return self.state_store.save(self.state.to_dict())

    def _refresh_kite_session(self, force_login: bool = False) -> Any:
        if self.session_refresher is None:
            return self.kite
        refreshed = self.session_refresher(self.kite, force_login=force_login)
        if refreshed is not None:
            self.kite = refreshed
            if self.config.mode == "LIVE" and hasattr(self.order_manager, "kite"):
                self.order_manager.kite = refreshed
        return self.kite

    def _maybe_refresh_daily_session(self, now_ist: datetime) -> None:
        if self.session_refresher is None:
            return
        today = now_ist.date()
        if self._session_refreshed_date == today or now_ist.time() < time(16, 0):
            return
        try:
            self._refresh_kite_session(force_login=False)
            self._session_refreshed_date = today
        except Exception as exc:
            if is_token_error(exc):
                raise
            self._session_refreshed_date = today
            logger.warning("%s Proactive daily Kite session refresh failed: %s", self._log_prefix(), exc)

    def _call_kite(self, op_desc: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            if is_token_error(exc) and self.session_refresher is not None:
                logger.warning("%s Token error during %s; refreshing Kite session...", self._log_prefix(), op_desc)
                self._refresh_kite_session(force_login=False)
                return fn()
            raise

    def _get_mcx_instruments(self, today: date) -> List[Dict[str, Any]]:
        if self._instruments_cache_date == today and self._instruments_cache:
            return self._instruments_cache
        rows = self._call_kite("MCX instruments", lambda: self.kite.instruments("MCX"))
        self._instruments_cache = list(rows or [])
        self._instruments_cache_date = today
        return self._instruments_cache

    def _get_completed_bars(self, fut_token: int, now_ist: datetime) -> List[Dict[str, Any]]:
        cutoff = now_ist - timedelta(seconds=max(0, self.config.bar_close_guard_sec))
        current_slot = _floor_15m_slot(cutoff)
        if (
            self._bars_cache_token != fut_token
            or self._bars_cache_slot is None
            or current_slot > self._bars_cache_slot
        ):
            start_dt = now_ist - timedelta(days=self.config.bars_lookback_days)
            raw_bars = self._call_kite(
                "15m futures history",
                lambda: self.kite.historical_data(fut_token, start_dt, now_ist, "15minute"),
            )
            self._bars_cache = filter_completed_15m_bars(
                raw_bars or [],
                now_ist,
                guard_seconds=self.config.bar_close_guard_sec,
            )
            self._bars_cache_slot = current_slot
            self._bars_cache_token = fut_token
        return self._bars_cache

    def _hydrate_promoted_entry(self, avg_px: float, now_ist: datetime) -> None:
        if self.state.entry_price <= 0.0 and avg_px > 0.0:
            self.state.entry_price = avg_px
        if self.state.entry_price <= 0.0:
            return
        if not self.state.entry_time:
            self.state.entry_time = now_ist.isoformat()
        if self.state.entry_charges <= 0.0 and self.state.filled_qty > 0:
            mult = self.state.contract_multiplier or self.spec.contract_multiplier
            self.state.entry_charges = round(
                compute_mcx_spread_leg_charges("BUY", self.state.entry_price, mult, self.state.filled_qty)["total"],
                2,
            )
        if self.state.tp_price <= 0.0 and self.config.tp_pct > 0.0:
            self.state.tp_price = ceil_to_tick(self.state.entry_price * (1.0 + self.config.tp_pct), self.spec.tick_size)
        if self.state.sl_price <= 0.0 and self.config.option_sl_pct > 0.0:
            self.state.sl_price = floor_to_tick(
                self.state.entry_price * (1.0 - self.config.option_sl_pct), self.spec.tick_size
            )

    def _finalize_closed_trade(
        self,
        reason: str,
        now_ist: datetime,
        exit_bar_dt: Optional[datetime] = None,
        extra_order_ids: Tuple[str, ...] = (),
    ) -> Dict[str, Any]:
        lots = self.state.exit_filled_qty or self.config.lots
        entry_px = self.state.entry_price
        exit_px = self.state.exit_price
        mult = self.state.contract_multiplier or self.spec.contract_multiplier

        entry_ch = self.state.entry_charges or round(
            compute_mcx_spread_leg_charges("BUY", entry_px, mult, lots)["total"], 2
        )
        exit_ch = round(compute_mcx_spread_leg_charges("SELL", exit_px, mult, lots)["total"], 2)
        total_costs = round(entry_ch + exit_ch, 2)
        gross_pnl = round((exit_px - entry_px) * mult * lots, 2)
        net_pnl = round(gross_pnl - total_costs, 2)

        opt_tsym = self.state.opt_tsym
        trade_record: Dict[str, Any] = {
            "date": now_ist.date().isoformat(),
            "symbol": self.spec.name,
            "direction": self.state.direction,
            "opt_type": self.state.opt_type,
            "opt_tsym": opt_tsym,
            "opt_strike": self.state.opt_strike,
            "opt_expiry": self.state.opt_expiry,
            "lots": lots,
            "qty": lots * mult,
            "entry_price": entry_px,
            "exit_price": exit_px,
            "gross_pnl": gross_pnl,
            "costs": total_costs,
            "net_pnl": net_pnl,
            "reason": reason,
            "entry_time": self.state.entry_time,
            "exit_time": now_ist.isoformat(),
        }
        self.state.closed_trades.append(trade_record)
        self.state.realized_net_pnl_today = round(self.state.realized_net_pnl_today + net_pnl, 2)
        self.state.last_exit_dt = now_ist.isoformat()
        if exit_bar_dt is not None:
            self.state.last_exit_bar_dt = exit_bar_dt.isoformat()

        self._reset_and_clear_leg(*extra_order_ids)
        append_trade_ledger(
            {
                "date": now_ist.date().isoformat(),
                "desk": f"MCX_{self.spec.name}_5PM_BUYER",
                "mode": self.config.mode,
                "direction": trade_record["direction"],
                "instrument": opt_tsym,
                "lots": lots,
                "quantity": lots * mult,
                "entry_time": trade_record["entry_time"],
                "exit_time": trade_record["exit_time"],
                "entry_price": entry_px,
                "exit_price": round(exit_px, 2),
                "why_taken": f"EMA_HA_{trade_record['direction']}",
                "exit_reason": reason,
                "realized_pnl": net_pnl,
            },
            ledger_path=self.ledger_path,
        )
        self._notify(format_mcx_5pm_exit(self.config.mode, reason, opt_tsym, lots, entry_px, exit_px, net_pnl, total_costs))
        logger.info(
            "%s EXITED %s (%s): entry=%.2f exit=%.2f lots=%d net_pnl=%+.2f (costs=%.2f)",
            self._log_prefix(),
            opt_tsym,
            reason,
            entry_px,
            exit_px,
            lots,
            net_pnl,
            total_costs,
        )
        return {"action": "EXITED", "reason": reason, "opt_tsym": opt_tsym, "net_pnl": net_pnl, "costs": total_costs}

    def _apply_resting_tp_status(
        self,
        tp_oid: str,
        st: Dict[str, Any],
        now_ist: datetime,
    ) -> Optional[Dict[str, Any]]:
        status = str((st or {}).get("status", "")).upper()
        filled = int((st or {}).get("filled_quantity", 0) or 0)
        avg_px = float((st or {}).get("average_price") or (st or {}).get("fill_price") or 0.0) or self.state.tp_price

        if status == "COMPLETE" or (status in ("CANCELLED", "REJECTED") and filled > 0):
            if self.state.filled_qty > 0 or self.state.exit_filled_qty == 0:
                self.executor.apply_exit_fill(self.state, filled, avg_px)
            self.state.tp_order_id = ""
            if self.state.filled_qty == 0:
                if self.state.exit_filled_qty > 0 and self.state.exit_price > 0.0:
                    return self._finalize_closed_trade("TP_TARGET", now_ist, extra_order_ids=(tp_oid,))
                opt_tsym = self.state.opt_tsym
                self._reset_and_clear_leg(tp_oid)
                self._notify(format_mcx_5pm_reconciled(opt_tsym, 0, 0, "resting TP closed without valid fill; reset IDLE"))
                return {"action": "RECONCILED_FLAT", "opt_tsym": opt_tsym}
            self._record_retired_order_id(tp_oid)
            self.save_state()
        elif status in ("CANCELLED", "REJECTED"):
            logger.warning(
                "%s Resting TP %s ended %s with 0 filled; falling back to quote TP check.",
                self._log_prefix(),
                tp_oid,
                status,
            )
            self._record_retired_order_id(tp_oid)
            self.state.tp_order_id = ""
            self.save_state()
        return None

    def _try_check_resting_tp(self, now_ist: datetime) -> Optional[Dict[str, Any]]:
        if self.config.mode != "LIVE" or not self.state.tp_order_id:
            return None
        tp_oid = self.state.tp_order_id
        try:
            st = self.order_manager.get_order_status(tp_oid)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("%s Resting TP status poll failed (%s): %s", self._log_prefix(), tp_oid, exc)
            return None
        return self._apply_resting_tp_status(tp_oid, st, now_ist)

    def _check_empty_net_guard(self, label: str, opt_tsym: str) -> bool:
        """Require 2 consecutive empty net-position lists before treating broker as flat."""
        self._empty_reconcile_count += 1
        if self._empty_reconcile_count < 2:
            logger.warning(
                "%s %s: Kite returned empty net list (%d/2); deferring state reset for %s.",
                self._log_prefix(),
                label,
                self._empty_reconcile_count,
                opt_tsym,
            )
            return False
        self._empty_reconcile_count = 0
        return True

    def _resolve_flat_broker_with_resting_tp(
        self,
        now_ist: datetime,
        prev_qty: int,
        note: str,
    ) -> Dict[str, Any]:
        """Confirm resting TP is terminal/cancelled before resetting a flat broker position."""
        opt_tsym = self.state.opt_tsym
        prev_status = self.state.status
        if (
            self.config.mode == "LIVE"
            and not self.state.tp_order_id
            and self.state.unresolved_order_side == "UNCONFIRMED_TP"
            and not self.state.unresolved_order_id
        ):
            ok_tp, err_tp = self.executor.resolve_unconfirmed_tp_before_exit(self.state)
            if not ok_tp:
                self._last_reconcile_at = None
                self._alert_unresolved_once("", "UNCONFIRMED_TP", err_tp)
                return {"action": "UNRESOLVED", "order_id": "", "side": "UNCONFIRMED_TP", "error": err_tp}

        tp_oid_before = self.state.tp_order_id
        tp_filled_during_cancel = 0

        if self.config.mode == "LIVE" and tp_oid_before:
            tp_done = self._try_check_resting_tp(now_ist)
            if tp_done is not None:
                return tp_done
            if self.state.tp_order_id:
                tp_oid_before = self.state.tp_order_id
                try:
                    _, tp_filled_during_cancel, _ = self.executor.cancel_resting_tp_before_exit(
                        self.state, self.state.tp_price or self.state.entry_price
                    )
                except Exception as exc:
                    if is_token_error(exc):
                        raise
                    err = f"Failed cancelling resting TP {tp_oid_before}: {exc}"
                    logger.warning("%s %s", self._log_prefix(), err)
                    self._last_reconcile_at = None
                    self._alert_unresolved_once(tp_oid_before, "TP_RESTING", err)
                    return {"action": "UNRESOLVED", "order_id": tp_oid_before, "side": "TP_RESTING", "error": err}
                if (
                    self.state.tp_order_id
                    or self.state.unresolved_order_id
                    or self.state.unresolved_order_side.startswith("UNCONFIRMED_")
                ):
                    oid = self.state.unresolved_order_id or self.state.tp_order_id
                    side = self.state.unresolved_order_side or "TP_RESTING"
                    msg = f"Resting TP {oid} still active/unresolved after cancel attempt"
                    self._last_reconcile_at = None
                    self._alert_unresolved_once(oid, side, msg)
                    return {"action": "UNRESOLVED", "order_id": oid, "side": side, "error": msg}

        extra_ids = (tp_oid_before,) if tp_oid_before else ()
        if tp_filled_during_cancel > 0 and self.state.filled_qty == 0 and self.state.exit_filled_qty > 0:
            return self._finalize_closed_trade("TP_TARGET", now_ist, extra_order_ids=extra_ids)
        if prev_status == "EXITING" and self.state.exit_filled_qty > 0 and self.state.exit_price > 0.0:
            return self._finalize_closed_trade("RECOVERED_EXIT", now_ist, extra_order_ids=extra_ids)
        if self.state.exit_filled_qty > 0:
            note = f"{note} (prior exit_filled_qty={self.state.exit_filled_qty})"
        self._reset_and_clear_leg(*extra_ids)
        self._notify(format_mcx_5pm_reconciled(opt_tsym, prev_qty, 0, note))
        return {"action": "RECONCILED_FLAT", "opt_tsym": opt_tsym}

    def _read_positions_net(self) -> Optional[List[Dict[str, Any]]]:
        try:
            pos_book = self._call_kite("positions", self.kite.positions)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("%s Reconciliation: failed reading Kite positions (%s).", self._log_prefix(), exc)
            return None
        if not isinstance(pos_book, dict) or "net" not in pos_book or pos_book.get("net") is None:
            return None
        net_rows = pos_book.get("net")
        return list(net_rows) if isinstance(net_rows, list) else None

    def _reconcile_live_position(self, now_ist: datetime) -> Optional[Dict[str, Any]]:
        """Verify LIVE MCX net quantity against Kite positions at startup and every reconcile_interval_sec."""
        if self.config.mode != "LIVE" or not isinstance(self.kite, PositionBook):
            return None
        due = (
            self._last_reconcile_at is None
            or (now_ist - self._last_reconcile_at).total_seconds() >= self.config.reconcile_interval_sec
        )
        if not due:
            return None

        net_rows = self._read_positions_net()
        if net_rows is None:
            return None
        opt_tsym = self.state.opt_tsym
        bare = strip_exchange_prefix(opt_tsym).upper()

        if not net_rows:
            if not self._check_empty_net_guard("Reconciliation", opt_tsym):
                return None
            self._last_reconcile_at = now_ist
            return self._resolve_flat_broker_with_resting_tp(
                now_ist, self.state.filled_qty, "broker flat across 2 consecutive polls; reset IDLE"
            )

        self._last_reconcile_at = now_ist
        self._empty_reconcile_count = 0
        broker_qty, _ = sum_mcx_broker_long(net_rows, bare)
        if broker_qty < 0:
            logger.warning(
                "%s Reconciliation: unexpected short qty %d on %s; preserving state.",
                self._log_prefix(),
                broker_qty,
                bare,
            )
            return None
        if broker_qty == 0:
            return self._resolve_flat_broker_with_resting_tp(
                now_ist, self.state.filled_qty, "broker net qty=0; reset IDLE"
            )

        if 0 < broker_qty < self.state.filled_qty and self.state.tp_order_id:
            tp_oid = self.state.tp_order_id
            try:
                st = self.order_manager.get_order_status(tp_oid)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning(
                    "%s Reconciliation: TP %s unreadable during qty drop (%d -> %d); deferring sync (%s).",
                    self._log_prefix(),
                    tp_oid,
                    self.state.filled_qty,
                    broker_qty,
                    exc,
                )
                return None
            tp_status = str((st or {}).get("status", "")).upper()
            if tp_status not in ("COMPLETE", "CANCELLED", "REJECTED"):
                logger.warning(
                    "%s Reconciliation: deferring downward sync (%d -> %d) while resting TP %s is %s.",
                    self._log_prefix(),
                    self.state.filled_qty,
                    broker_qty,
                    tp_oid,
                    tp_status or "PENDING",
                )
                return None
            tp_done = self._apply_resting_tp_status(tp_oid, st, now_ist)
            if tp_done is not None:
                return tp_done

        if broker_qty != self.state.filled_qty:
            prev_qty = self.state.filled_qty
            self.state.filled_qty = broker_qty
            self.save_state()
            self._notify(format_mcx_5pm_reconciled(opt_tsym, prev_qty, broker_qty, "synced filled_qty from broker"))
        return None

    def _recover_unresolved_order(self, now_ist: datetime) -> Optional[Dict[str, Any]]:
        prev_oid = self.state.unresolved_order_id
        prev_side = self.state.unresolved_order_side
        resolved, err = self.executor.reconcile_unresolved_order(
            self.state,
            tp_pct=self.config.tp_pct,
            option_sl_pct=self.config.option_sl_pct,
            now_ist=now_ist,
        )
        if not resolved:
            self._alert_unresolved_once(prev_oid, prev_side, err)
            return {"action": "UNRESOLVED", "order_id": prev_oid, "side": prev_side, "error": err}

        self._last_unresolved_alert_key = ""
        if prev_side in ("ENTRY", "UNCONFIRMED_ENTRY") and self.state.status == "OPEN" and self.state.filled_qty > 0:
            self.state.trades_today += 1
            self.save_state()
            dte_cal = _compute_dte_cal(self.state.opt_expiry, now_ist.date())
            self._notify(
                format_mcx_5pm_entry(
                    self.config.mode,
                    self.state.opt_tsym,
                    self.state.direction,
                    self.state.filled_qty,
                    self.state.entry_price,
                    self.state.tp_price,
                    0.0,
                    dte_cal,
                    self.state.tp_order_id,
                )
            )
            if 0 < self.state.filled_qty < self.config.lots:
                self._notify(
                    format_mcx_5pm_partial(
                        self.config.mode,
                        self.state.opt_tsym,
                        self.config.lots,
                        self.state.filled_qty,
                        self.state.entry_price,
                    )
                )
            if self.state.unresolved_order_side.startswith("UNCONFIRMED_"):
                unconf_side = self.state.unresolved_order_side
                msg = f"Unconfirmed live submit ({unconf_side}) after entry recovery"
                self._alert_unresolved_once("", unconf_side, msg)
                return {"action": "UNRESOLVED", "order_id": "", "side": unconf_side, "error": msg}
        elif (
            prev_side in ("EXIT", "TP_RESTING", "UNCONFIRMED_EXIT", "UNCONFIRMED_TP")
            and self.state.filled_qty == 0
            and self.state.opt_tsym
        ):
            extra_ids = (prev_oid,) if prev_oid else ()
            if self.state.exit_filled_qty > 0 and self.state.exit_price > 0.0:
                reason = "TP_TARGET" if prev_side in ("TP_RESTING", "UNCONFIRMED_TP") else "RECOVERED_EXIT"
                return self._finalize_closed_trade(reason, now_ist, extra_order_ids=extra_ids)
            opt_tsym = self.state.opt_tsym
            self._reset_and_clear_leg(*extra_ids)
            self._notify(
                format_mcx_5pm_reconciled(opt_tsym, 0, 0, f"unresolved {prev_side} closed with 0 fills; reset IDLE")
            )
            return {"action": "RECONCILED_FLAT", "opt_tsym": opt_tsym, "reason": prev_side}
        return None

    def _recover_stale_state(self, now_ist: datetime) -> Optional[Dict[str, Any]]:
        """Conservatively recover stale ENTERING/EXITING/OPEN state with 0 filled_qty."""
        prev_status = self.state.status
        opt_tsym = self.state.opt_tsym
        if self.config.mode != "LIVE" or not opt_tsym:
            if prev_status == "EXITING" and self.state.exit_filled_qty > 0 and self.state.exit_price > 0.0:
                return self._finalize_closed_trade("RECOVERED_EXIT", now_ist)
            logger.warning(
                "%s Clearing stale %s state with 0 filled_qty for %s.",
                self._log_prefix(),
                prev_status,
                opt_tsym or "-",
            )
            self._reset_and_clear_leg()
            return None

        if not isinstance(self.kite, PositionBook):
            msg = "Cannot verify stale LIVE state without PositionBook"
            logger.warning("%s %s (%s, %s).", self._log_prefix(), msg, prev_status, opt_tsym)
            return {"action": "UNRESOLVED", "opt_tsym": opt_tsym, "error": msg}

        net_rows = self._read_positions_net()
        if net_rows is None:
            return {
                "action": "UNRESOLVED",
                "opt_tsym": opt_tsym,
                "error": f"Unable to read broker positions for stale {prev_status} recovery",
            }
        if not net_rows:
            if not self._check_empty_net_guard(f"Stale {prev_status} recovery", opt_tsym):
                return {
                    "action": "HOLD",
                    "opt_tsym": opt_tsym,
                    "reason": "Waiting for second empty positions poll before clearing stale state",
                }
            return self._resolve_flat_broker_with_resting_tp(
                now_ist, 0, f"stale {prev_status} flat across 2 consecutive polls; reset IDLE"
            )

        self._empty_reconcile_count = 0
        broker_qty, avg_px = sum_mcx_broker_long(net_rows, strip_exchange_prefix(opt_tsym).upper())
        if broker_qty > 0:
            self.state.status = "OPEN"
            self.state.filled_qty = broker_qty
            if prev_status == "ENTERING":
                self.state.trades_today += 1
            self._hydrate_promoted_entry(avg_px, now_ist)
            self._last_reconcile_at = now_ist
            self.save_state()
            if prev_status == "ENTERING" and self.state.tp_price > 0.0 and not self.state.unresolved_order_side:
                self.executor.place_tp_order(self.state)
            self._notify(
                format_mcx_5pm_reconciled(
                    opt_tsym, 0, broker_qty, f"promoted stale {prev_status} to OPEN from broker qty"
                )
            )
            return None
        if broker_qty < 0:
            msg = f"Unexpected short broker qty {broker_qty} during stale {prev_status} recovery"
            logger.warning("%s %s (%s).", self._log_prefix(), msg, opt_tsym)
            return {"action": "UNRESOLVED", "opt_tsym": opt_tsym, "error": msg}

        return self._resolve_flat_broker_with_resting_tp(
            now_ist, 0, f"stale {prev_status} broker net qty=0; reset IDLE"
        )

    def _get_live_option_exit_price(self) -> Tuple[float, float]:
        quotes = self._call_kite("option exit quote", lambda: self.kite.quote([self.state.opt_tsym]))
        q = (quotes or {}).get(self.state.opt_tsym) or {}
        bid, _, _ = extract_bid_ask_oi(q)
        last_px = float(q.get("last_price") or 0.0)
        mark_px = bid if bid > 0.0 else last_px
        return bid, mark_px

    def _handle_exit_result(
        self,
        res: Mcx5pmExecutionResult,
        reason: str,
        now_ist: datetime,
        exit_bar_dt: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        if not res.ok:
            if self.state.unresolved_order_id or self.state.unresolved_order_side.startswith("UNCONFIRMED_"):
                self._alert_unresolved_once(self.state.unresolved_order_id, self.state.unresolved_order_side, res.error)
            else:
                logger.warning("%s Exit failed (%s, %s): %s", self._log_prefix(), reason, self.state.opt_tsym, res.error)
            return {"action": "EXIT_FAILED", "reason": reason, "error": res.error}
        if res.already_flat_externally:
            opt_tsym = self.state.opt_tsym
            prev_qty = self.state.filled_qty
            self._reset_and_clear_leg()
            self._notify(format_mcx_5pm_reconciled(opt_tsym, prev_qty, 0, f"already flat at broker before {reason} exit"))
            return {"action": "RECONCILED_FLAT", "opt_tsym": opt_tsym, "reason": reason}
        eff_reason = "TP_TARGET" if res.tp_filled_during_cancel else reason
        return self._finalize_closed_trade(eff_reason, now_ist, exit_bar_dt=exit_bar_dt)

    def _probe_unconfirmed_tp_nonblocking(self) -> None:
        if (
            self.config.mode != "LIVE"
            or self.state.tp_order_id
            or self.state.unresolved_order_side != "UNCONFIRMED_TP"
            or self.state.unresolved_order_id
            or not hasattr(self.kite, "orders")
        ):
            return
        try:
            broker_orders = self._call_kite("orders", self.kite.orders)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("%s Non-blocking UNCONFIRMED_TP orders() check failed: %s", self._log_prefix(), exc)
            return
        if not isinstance(broker_orders, list):
            return
        matched = self.executor.find_matching_broker_order(
            broker_orders, self.state.opt_tsym, "SELL", self.executor._known_leg_order_ids(self.state)
        )
        if matched is not None:
            self.state.tp_order_id = str(matched.get("order_id") or "")
            self.state.unresolved_order_side = ""
            self.state.unresolved_order_id = ""
            self.save_state()

    def _monitor_open_position(self, now_ist: datetime, pair: Optional[McxContractPair]) -> Dict[str, Any]:
        self._probe_unconfirmed_tp_nonblocking()
        tp_done = self._try_check_resting_tp(now_ist)
        if tp_done is not None:
            return tp_done

        reconciled = self._reconcile_live_position(now_ist)
        if reconciled is not None:
            return reconciled

        exit_t = time.fromisoformat(self.config.exit_time_ist)
        carryover = bool(self.state.trade_date and now_ist.date().isoformat() > self.state.trade_date)
        bid_px, mark_px = self._get_live_option_exit_price()
        exec_px = bid_px if bid_px > 0.0 else (mark_px if mark_px > 0.0 else self.state.entry_price)

        if carryover or now_ist.time() >= exit_t:
            reason = "EOD_CARRYOVER" if carryover else "EOD"
            res = self.executor.exit_long(
                self.state, bid_price=exec_px, reason=reason, exit_buffer_pct=self.config.exit_order_buffer_pct
            )
            return self._handle_exit_result(res, reason, now_ist)

        tp_trigger = self.state.tp_price > 0.0 and mark_px >= self.state.tp_price
        if tp_trigger and (self.config.mode == "PAPER" or not self.state.tp_order_id):
            res = self.executor.exit_long(self.state, bid_price=mark_px, reason="TP_TARGET", exit_buffer_pct=0.0)
            return self._handle_exit_result(res, "TP_TARGET", now_ist)

        if self.config.option_sl_pct > 0.0 and self.state.sl_price > 0.0 and 0.0 < mark_px <= self.state.sl_price:
            res = self.executor.exit_long(
                self.state, bid_price=exec_px, reason="SL_OPTION", exit_buffer_pct=self.config.exit_order_buffer_pct
            )
            return self._handle_exit_result(res, "SL_OPTION", now_ist)

        if pair is not None:
            completed = self._get_completed_bars(pair.fut_token, now_ist)
            inds = compute_dual_ema_ha_indicators(completed)
            if inds:
                curr: Mcx5pmBarIndicators = inds[-1]
                entry_dt = normalize_ist_dt(self.state.entry_time)
                last_eval = normalize_ist_dt(self.state.last_eval_bar_dt)
                after_entry = entry_dt is None or curr.bar_close_dt > entry_dt
                fresh_bar = last_eval is None or curr.bar_close_dt > last_eval
                if after_entry and fresh_bar:
                    if evaluate_ema_exit(curr, self.state.direction):
                        res = self.executor.exit_long(
                            self.state,
                            bid_price=exec_px,
                            reason="EMA_EXIT",
                            exit_buffer_pct=self.config.exit_order_buffer_pct,
                        )
                        if self.state.filled_qty == 0:
                            self.state.last_eval_bar_dt = curr.bar_close_dt.isoformat()
                            self.save_state()
                        return self._handle_exit_result(res, "EMA_EXIT", now_ist, exit_bar_dt=curr.bar_close_dt)
                    self.state.last_eval_bar_dt = curr.bar_close_dt.isoformat()
                    self.save_state()

        return {"action": "HOLD", "opt_tsym": self.state.opt_tsym, "mark_px": mark_px, "tp_price": self.state.tp_price}

    def _resolve_entry_candidate(
        self,
        now_ist: datetime,
        pair: McxContractPair,
        dry_run: bool = False,
    ) -> Tuple[Optional[Mcx5pmCandidate], Optional[Dict[str, Any]]]:
        completed = self._get_completed_bars(pair.fut_token, now_ist)
        inds = compute_dual_ema_ha_indicators(completed)
        sig = evaluate_entry_signal(
            inds,
            now_ist,
            entry_start_ist=self.config.entry_start_ist,
            entry_end_ist=self.config.entry_end_ist,
        )
        if sig is None:
            return None, {"action": "IDLE", "reason": "No 15m Dual-EMA + HA signal"}

        direction, curr_bar = sig
        last_sig_dt = normalize_ist_dt(self.state.last_signal_bar_dt)
        last_exit_dt = normalize_ist_dt(self.state.last_exit_dt)
        if last_sig_dt is not None and curr_bar.bar_close_dt <= last_sig_dt:
            return None, {"action": "IDLE", "reason": "Signal bar already processed"}
        if last_exit_dt is not None and curr_bar.bar_close_dt <= last_exit_dt:
            return None, {"action": "IDLE", "reason": "Exit cooldown on current bar"}

        fut_ltp = curr_bar.close
        try:
            ltp_res = self._call_kite("fut ltp", lambda: self.kite.ltp(pair.fut_symbol))
            live_px = float((ltp_res or {}).get(pair.fut_symbol, {}).get("last_price", 0.0) or 0.0)
            if live_px > 0.0:
                fut_ltp = live_px
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning(
                "%s Futures LTP fetch failed (%s); falling back to bar close %.2f.",
                self._log_prefix(),
                exc,
                curr_bar.close,
            )

        opt_type = "CE" if direction == "BULL" else "PE"
        atm_strike = _round_strike(fut_ltp, self.spec.strike_step)
        instruments = self._get_mcx_instruments(now_ist.date())
        opt_tsym = find_option_tradingsymbol(instruments, self.spec.name, pair.opt_expiry, opt_type, atm_strike)
        if not opt_tsym:
            msg = f"Missing option symbol for {opt_type} {atm_strike:.0f} ({pair.opt_expiry.isoformat()})"
            self._log_skip_gate(now_ist.date(), "MISSING_OPT", msg, level=logging.WARNING)
            return None, {"action": "IDLE", "reason": msg}

        peer_syms = get_active_mcx_spread_symbols(Path(self.config.state_file).parent)
        if strip_exchange_prefix(opt_tsym).upper() in peer_syms:
            if not dry_run:
                self.state.last_signal_bar_dt = curr_bar.bar_close_dt.isoformat()
                self.save_state()
            msg = f"Skipping {opt_tsym}: held concurrently by mcx-goldm-spread-desk"
            self._log_skip_gate(now_ist.date(), "PEER_COLLISION", msg, level=logging.WARNING)
            return None, {"action": "SKIPPED_PEER_COLLISION", "reason": msg, "opt_tsym": opt_tsym}

        opt_quotes = self._call_kite("option entry quote", lambda: self.kite.quote([opt_tsym]))
        q = (opt_quotes or {}).get(opt_tsym) or {}
        ok, liq_reason, bid, ask, last_px = validate_option_liquidity(
            q, max_spread_pct=self.config.max_spread_pct, min_oi=self.config.min_oi
        )
        if not ok:
            if not dry_run:
                self.state.last_signal_bar_dt = curr_bar.bar_close_dt.isoformat()
                self.save_state()
            self._log_skip_gate(now_ist.date(), "SKIPPED_LIQ", f"{opt_tsym} {liq_reason}", level=logging.WARNING)
            return None, {"action": "SKIPPED_LIQUIDITY", "reason": liq_reason, "opt_tsym": opt_tsym}

        candidate = Mcx5pmCandidate(
            direction=direction,
            opt_type=opt_type,
            opt_tsym=opt_tsym,
            opt_strike=atm_strike,
            opt_expiry=pair.opt_expiry,
            fut_symbol=pair.fut_symbol,
            fut_price=fut_ltp,
            opt_bid=bid,
            opt_ask=ask,
            opt_last=last_px,
            dte_cal=(pair.opt_expiry - now_ist.date()).days,
            signal_bar_dt=curr_bar.bar_dt,
            signal_bar_close_dt=curr_bar.bar_close_dt,
        )
        return candidate, None

    def _is_within_entry_scan_bounds(self, now_ist: datetime) -> bool:
        entry_start_t = time.fromisoformat(self.config.entry_start_ist)
        entry_end_t = time.fromisoformat(self.config.entry_end_ist)
        scan_start = datetime.combine(now_ist.date(), entry_start_t, tzinfo=IST) - timedelta(minutes=1)
        scan_end = datetime.combine(now_ist.date(), entry_end_t, tzinfo=IST) + timedelta(minutes=2)
        return scan_start <= now_ist <= scan_end

    def _evaluate_entry(self, now_ist: datetime, pair: Optional[McxContractPair], dry_run: bool) -> Dict[str, Any]:
        if not self._is_within_entry_scan_bounds(now_ist):
            return {"action": "IDLE", "reason": "Outside entry window"}

        if pair is None:
            msg = f"No {self.spec.name} expiry in {self.config.dte_min}-{self.config.dte_max} DTE"
            self._log_skip_gate(now_ist.date(), "NO_EXPIRY", msg)
            return {"action": "IDLE", "reason": msg}

        effective_trades = (
            0 if (dry_run and self.state.trade_date != now_ist.date().isoformat()) else self.state.trades_today
        )
        if effective_trades >= self.config.max_trades_per_day:
            msg = f"Daily cap reached ({effective_trades}/{self.config.max_trades_per_day})"
            self._log_skip_gate(now_ist.date(), "MAX_TRADES", msg)
            return {"action": "IDLE", "reason": msg}

        if self._last_entry_fail_at is not None and 0.0 <= (now_ist - self._last_entry_fail_at).total_seconds() < 60.0:
            return {"action": "IDLE", "reason": "Entry failure cooldown active"}

        candidate, skip_result = self._resolve_entry_candidate(now_ist, pair, dry_run=dry_run)
        if candidate is None:
            return skip_result or {"action": "IDLE", "reason": "No entry candidate"}

        if dry_run:
            return {
                "action": "DRY_RUN_SIGNAL",
                "direction": candidate.direction,
                "opt_tsym": candidate.opt_tsym,
                "ask": candidate.opt_ask,
                "fut_ltp": candidate.fut_price,
            }

        self.state.last_signal_bar_dt = candidate.signal_bar_close_dt.isoformat()
        self.save_state()
        ent = self.executor.enter_long(
            self.state,
            candidate,
            lots=self.config.lots,
            tp_pct=self.config.tp_pct,
            option_sl_pct=self.config.option_sl_pct,
            now_ist=now_ist,
            entry_buffer_pct=self.config.entry_order_buffer_pct,
        )
        if not ent.ok:
            self._last_entry_fail_at = now_ist
            if self.state.unresolved_order_id or self.state.unresolved_order_side.startswith("UNCONFIRMED_"):
                self._alert_unresolved_once(self.state.unresolved_order_id, self.state.unresolved_order_side, ent.error)
            else:
                self._notify(format_mcx_5pm_error(f"Entry failed for {candidate.opt_tsym}: {ent.error}"))
            return {"action": "ENTRY_FAILED", "opt_tsym": candidate.opt_tsym, "error": ent.error}

        self.state.trades_today += 1
        self.save_state()
        self._notify(
            format_mcx_5pm_entry(
                self.config.mode,
                candidate.opt_tsym,
                candidate.direction,
                ent.filled_qty,
                ent.fill_price,
                self.state.tp_price,
                candidate.fut_price,
                candidate.dte_cal,
                ent.tp_order_id,
            )
        )
        if ent.partial_fill:
            self._notify(
                format_mcx_5pm_partial(
                    self.config.mode, candidate.opt_tsym, self.config.lots, ent.filled_qty, ent.fill_price
                )
            )
        return {
            "action": "ENTERED",
            "direction": candidate.direction,
            "opt_tsym": candidate.opt_tsym,
            "filled_qty": ent.filled_qty,
            "entry_price": ent.fill_price,
            "tp_price": self.state.tp_price,
        }

    def _find_todays_desk_buy_order(
        self,
        orders: List[Dict[str, Any]],
        bare_tsym: str,
        now_ist: datetime,
    ) -> Optional[Dict[str, Any]]:
        excluded = self.executor._known_leg_order_ids(self.state)
        last_exit = normalize_ist_dt(self.state.last_exit_dt)
        prod = self.config.product.upper()
        for row in reversed(orders):
            if not isinstance(row, dict):
                continue
            oid = str(row.get("order_id") or "")
            if not oid or oid in excluded:
                continue
            exch = str(row.get("exchange") or "").upper()
            if exch and exch != "MCX":
                continue
            if strip_exchange_prefix(str(row.get("tradingsymbol") or "")).upper() != bare_tsym:
                continue
            if str(row.get("product") or "").upper() != prod:
                continue
            if str(row.get("transaction_type") or "").upper() != "BUY":
                continue
            if int(row.get("filled_quantity") or 0) <= 0:
                continue
            ts_norm = normalize_ist_dt(row.get("order_timestamp"))
            if ts_norm is not None:
                if ts_norm.date() != now_ist.date():
                    continue
                if last_exit is not None and ts_norm <= last_exit:
                    continue
            return row
        return None

    def _startup_idle_broker_check(
        self,
        now_ist: datetime,
        instruments: List[Dict[str, Any]],
        pair: Optional[McxContractPair],
    ) -> None:
        if self.config.mode != "LIVE" or self._startup_reconciled:
            return
        if self.state.status != "IDLE" or not isinstance(self.kite, PositionBook):
            self._startup_reconciled = True
            return

        net_rows = self._read_positions_net()
        if net_rows is None:
            return

        peer_syms = get_active_mcx_spread_symbols(Path(self.config.state_file).parent)
        seen_bare: Set[str] = set()
        candidates: List[Tuple[str, int, float]] = []
        for row in net_rows:
            if not isinstance(row, dict) or str(row.get("exchange", "")).upper() != "MCX":
                continue
            bare = strip_exchange_prefix(str(row.get("tradingsymbol", ""))).upper()
            if (
                not bare
                or bare in seen_bare
                or bare in peer_syms
                or not bare.startswith(self.spec.name)
                or not (bare.endswith("CE") or bare.endswith("PE"))
            ):
                continue
            seen_bare.add(bare)
            qty, avg_px = sum_mcx_broker_long(net_rows, bare)
            if qty > 0:
                candidates.append((bare, qty, avg_px))
        if not candidates:
            self._startup_reconciled = True
            return

        inst_by_sym: Dict[str, Dict[str, Any]] = {
            strip_exchange_prefix(str(r.get("tradingsymbol", ""))).upper(): r
            for r in instruments
            if isinstance(r, dict) and str(r.get("exchange", "")).upper() == "MCX"
        }
        broker_orders: List[Dict[str, Any]] = []
        if hasattr(self.kite, "orders"):
            try:
                raw_orders = self._call_kite("startup orders", self.kite.orders)
                if isinstance(raw_orders, list):
                    broker_orders = raw_orders
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("%s Startup orders() lookup failed: %s", self._log_prefix(), exc)
                return
        self._startup_reconciled = True

        for bare, net_qty, avg_px in candidates:
            inst = inst_by_sym.get(bare)
            inst_exp = inst.get("expiry") if isinstance(inst, dict) else None
            expiry_str = inst_exp.isoformat() if isinstance(inst_exp, date) else str(inst_exp or "")
            matches_active_expiry = pair is not None and expiry_str == pair.opt_expiry.isoformat()
            buy_row = self._find_todays_desk_buy_order(broker_orders, bare, now_ist) if matches_active_expiry else None
            if matches_active_expiry and buy_row is not None and pair is not None:
                opt_type = str(inst.get("instrument_type") or bare[-2:]).upper() if isinstance(inst, dict) else bare[-2:]
                strike = float((inst or {}).get("strike") or 0.0)
                order_px = float(buy_row.get("average_price") or buy_row.get("fill_price") or 0.0)
                self.state.status = "OPEN"
                self.state.trade_date = now_ist.date().isoformat()
                self.state.trades_today += 1
                self.state.direction = "BULL" if opt_type == "CE" else "BEAR"
                self.state.opt_type = opt_type
                self.state.opt_tsym = f"MCX:{bare}"
                self.state.opt_strike = strike
                self.state.opt_expiry = pair.opt_expiry.isoformat()
                self.state.fut_symbol = pair.fut_symbol
                self.state.entry_order_id = str(buy_row.get("order_id") or "")
                self.state.filled_qty = net_qty
                self.state.entry_price = order_px if order_px > 0.0 else avg_px
                self._hydrate_promoted_entry(self.state.entry_price, now_ist)
                open_sell = self.executor.find_matching_broker_order(
                    broker_orders,
                    self.state.opt_tsym,
                    "SELL",
                    self.executor._known_leg_order_ids(self.state),
                )
                if open_sell is not None and str(open_sell.get("status") or "").upper() not in _TERMINAL_STATUSES:
                    self.state.tp_order_id = str(open_sell.get("order_id") or "")
                self._last_reconcile_at = now_ist
                self.save_state()
                if not self.state.tp_order_id and self.state.tp_price > 0.0:
                    self.executor.place_tp_order(self.state)
                self._notify(
                    format_mcx_5pm_reconciled(
                        self.state.opt_tsym, 0, net_qty, "adopted unpersisted LIVE desk position at startup"
                    )
                )
                return

            msg = f"external/manual MCX GOLDM option {bare} ({net_qty} lots) detected; leaving untouched"
            logger.warning("%s %s", self._log_prefix(), msg)
            self._notify(
                format_mcx_5pm_reconciled(f"MCX:{bare}", 0, net_qty, "external/manual position untouched")
            )

    def step(self, dry_run: bool = False) -> Dict[str, Any]:
        """Execute one desk evaluation step (recovery -> monitor -> entry)."""
        now_ist = normalize_ist_dt(self.now_fn()) or _default_now_ist()
        is_open, session_reason = is_mcx_session_open(now_ist, ignore_holidays=self.config.ignore_holidays)
        if not is_open:
            return {"action": "SESSION_CLOSED", "reason": session_reason}

        if dry_run:
            if self.state.status != "IDLE":
                return {
                    "action": "DRY_RUN_SKIPPED",
                    "reason": f"Non-IDLE state ({self.state.status})",
                    "opt_tsym": self.state.opt_tsym,
                }
            instruments = self._get_mcx_instruments(now_ist.date())
            pair = resolve_goldm_contracts(
                instruments,
                self.spec.name,
                today=now_ist.date(),
                dte_min=self.config.dte_min,
                dte_max=self.config.dte_max,
            )
            return self._evaluate_entry(now_ist, pair, dry_run=True)

        self._maybe_refresh_daily_session(now_ist)

        today_str = now_ist.date().isoformat()
        if self.state.trade_date != today_str and self.state.status == "IDLE":
            self.state.reset_day(today_str)
            self.save_state()

        if self.state.unresolved_order_id or self.state.unresolved_order_side in ("UNCONFIRMED_ENTRY", "UNCONFIRMED_EXIT"):
            recovered = self._recover_unresolved_order(now_ist)
            if recovered is not None:
                return recovered

        if (
            self.state.status in ("ENTERING", "EXITING", "OPEN")
            and self.state.filled_qty == 0
            and not self.state.unresolved_order_id
            and self.state.unresolved_order_side not in ("UNCONFIRMED_ENTRY", "UNCONFIRMED_EXIT")
        ):
            stale_res = self._recover_stale_state(now_ist)
            if stale_res is not None:
                return stale_res

        instruments = self._get_mcx_instruments(now_ist.date())
        pair = resolve_goldm_contracts(
            instruments,
            self.spec.name,
            today=now_ist.date(),
            dte_min=self.config.dte_min,
            dte_max=self.config.dte_max,
        )

        self._startup_idle_broker_check(now_ist, instruments, pair)

        if self.state.status != "IDLE" and self.state.filled_qty > 0:
            return self._monitor_open_position(now_ist, pair)

        return self._evaluate_entry(now_ist, pair, dry_run=dry_run)
