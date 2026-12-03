"""Facade coordinator for the 10:00 AM Short Strangle desk."""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kite.client import is_token_error
from notifications.formatters import format_daily_desk_plan, format_state_fallback_warning
from notifications.telegram import TelegramNotifier
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.holidays import is_trading_holiday
from strategy.ledger import append_trade_ledger
from strategy.models import StrangleState
from strategy.option_chain import fetch_daily_adr, find_strangle_strikes
from strategy.protocols import OrderExecutionPort, SessionRefresher
from strategy.specs import DEFAULT_RECONCILE_INTERVAL_SEC
from strategy.state_store import JsonStateStore
from strategy.strangle.entry import StrangleEntryExecutor
from strategy.strangle.monitor import StrangleMonitor, get_current_day_pnl
from strategy.strangle.reconciler import StrangleReconciler

logger = logging.getLogger("strategy.desk")

__all__ = [
    "DEFAULT_EVENT_FILE",
    "DEFAULT_STATE_FILE",
    "StrangleDesk",
    "event_day_name",
    "fetch_daily_adr",
    "find_strangle_strikes",
    "get_default_strangle_state_file",
    "is_trading_holiday",
]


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
        session_refresher: Optional[SessionRefresher] = None,
    ):
        self.order_manager = order_manager
        om_mode = getattr(order_manager, "mode", "LIVE") if order_manager is not None else "LIVE"
        self.state_file = Path(state_file).resolve() if state_file else get_default_strangle_state_file(mode=om_mode)
        self.notifier = notifier
        self.regime_file = Path(regime_file) if regime_file is not None else (self.state_file.parent / "nifty_regime.json")
        self.regime_classifier = regime_classifier
        self.event_file = Path(event_file) if event_file is not None else DEFAULT_EVENT_FILE
        self.session_refresher = session_refresher
        self.state: Optional[Dict[str, Any]] = None
        self._store = JsonStateStore(
            self.state_file,
            enable_fallback=True,
            on_fallback=self._notify_state_fallback,
        )
        self._reconciler = StrangleReconciler(self)
        self._entry = StrangleEntryExecutor(self)
        self._monitor = StrangleMonitor(self)

    def _get_reconciler(self) -> StrangleReconciler:
        rec = getattr(self, "_reconciler", None)
        if rec is None:
            rec = StrangleReconciler(self)
            self._reconciler = rec
        return rec

    def _get_entry_executor(self) -> StrangleEntryExecutor:
        ent = getattr(self, "_entry", None)
        if ent is None:
            ent = StrangleEntryExecutor(self)
            self._entry = ent
        return ent

    def _get_monitor(self) -> StrangleMonitor:
        mon = getattr(self, "_monitor", None)
        if mon is None:
            mon = StrangleMonitor(self)
            self._monitor = mon
        return mon

    def _notify_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        if self.notifier:
            self.notifier.send_message(format_state_fallback_warning(primary, err, fallback))

    def get_regime(self, kite: Any = None, now_dt: Optional[datetime] = None) -> Optional[str]:
        """Return 'DIRECTIONAL', 'NON_DIRECTIONAL', 'CASH_SKIP', or None if unresolved."""
        ref_dt = now_dt or datetime.now()
        today = ref_dt.date()

        if self.regime_file and self.regime_file.exists():
            try:
                data = json.loads(self.regime_file.read_text(encoding="utf-8"))
                ts = data.get("timestamp", "")
                if data.get("source") == "OPENING_RANGE_V1" and ts and datetime.fromisoformat(ts).date() == today:
                    return str(data.get("regime", "")).upper() or None
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
                logger.warning("Error reading regime file %s: %s", self.regime_file, e)

        if self.regime_classifier is not None and kite is not None:
            try:
                dec = self.regime_classifier.evaluate_0945(kite=kite, now_dt=ref_dt)
                return dec.regime
            except Exception as e:
                logger.warning("Error evaluating regime via classifier in StrangleDesk: %s", e)

        return None

    def _get_fallback_file(self) -> Path:
        store = getattr(self, "_store", None) or JsonStateStore(self.state_file, enable_fallback=True)
        return store.fallback_file

    def save_state(self, state: Dict[str, Any]) -> None:
        """Atomically save strangle state to disk with temp fallback resilience."""
        self.state = state
        store = getattr(self, "_store", None) or JsonStateStore(
            self.state_file, enable_fallback=True, on_fallback=self._notify_state_fallback
        )
        store.save(state)

    def load_state(self) -> Optional[Dict[str, Any]]:
        store = getattr(self, "_store", None) or JsonStateStore(self.state_file, enable_fallback=True)
        self.state = store.load()
        return self.state

    def clear_state(self) -> None:
        store = getattr(self, "_store", None) or JsonStateStore(self.state_file, enable_fallback=True)
        store.clear()
        self.state = None

    def typed_state(self) -> Optional[StrangleState]:
        """Return a typed StrangleState snapshot when state is populated."""
        return StrangleState.from_dict(self.state) if isinstance(self.state, dict) else None

    def _record_completed_ledger(self, state: Dict[str, Any], exit_reason: str = "") -> None:
        """Persist a completed strangle session once to trade_ledger.csv."""
        if state.get("ledger_recorded"):
            return
        ce = state.get("ce") or {}
        pe = state.get("pe") or {}
        ce_entry = float(ce.get("entry_price") or 0.0)
        pe_entry = float(pe.get("entry_price") or 0.0)
        ce_raw_exit = ce.get("exit_price")
        pe_raw_exit = pe.get("exit_price")
        ce_exit = float(ce_raw_exit) if ce_raw_exit is not None else ce_entry
        pe_exit = float(pe_raw_exit) if pe_raw_exit is not None else pe_entry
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
    def _print_plan(strikes: Dict[str, Any], mode: str = "PAPER", exit_time_str: str = "15:15") -> None:
        ce_info = strikes["ce"]
        pe_info = strikes["pe"]
        print("\n" + "=" * 65)
        print(f"  [+] 10:00 AM NIFTY STRANGLE PLAN ({mode} MODE)")
        print("=" * 65)
        print(f"Target Expiry : {strikes['expiry']}")
        print(f"Order Sizing  : {strikes['total_lots']} lots ({strikes['total_quantity']} qty)")
        print(f"CALL Leg      : {ce_info['symbol']} @ Rs {ce_info['ltp']:.2f} | Target: Rs {ce_info['target_price']:.2f} (80% decay)")
        print(f"PUT Leg       : {pe_info['symbol']} @ Rs {pe_info['ltp']:.2f} | Target: Rs {pe_info['target_price']:.2f} (80% decay)")
        print(f"Exit Rules    : Single-Leg SL (configurable, --leg-sl-pct) | Target: 80% decay | Cutoff: {exit_time_str} IST")
        print("=" * 65 + "\n")

    @staticmethod
    def _extract_ltp(quotes: Dict[str, Any], sym: str, default: float = 0.0) -> float:
        data = quotes.get(f"NFO:{sym}") or quotes.get(sym) or {}
        if isinstance(data, dict):
            return float(data.get("last_price", default))
        if isinstance(data, (int, float)):
            return float(data)
        return default

    @staticmethod
    def _get_current_day_pnl(state: Dict[str, Any], qty: int) -> float:
        return get_current_day_pnl(state, qty)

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
        return self._get_monitor().safe_exit_leg(
            leg_name, symbol, qty, exit_price, reason, order_type, limit_buffer_pct,
            state, min_buffer_rs=min_buffer_rs, escalate_to_market=escalate_to_market,
        )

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
        return self._get_monitor().roll_untested_leg(
            leg_name, opt_type, qty, kite, state, order_type, limit_buffer_pct,
            order_timeout, leg_sl_pct=leg_sl_pct,
        )

    def wait_for_orders_completion(
        self,
        order_ids: List[str],
        timeout_seconds: int = 300,
        poll_seconds: int = 5,
        execute_once: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Poll order status until all reach terminal state or timeout elapses."""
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
                    {oid: results[oid].get("status") for oid in order_ids if results[oid].get("status") not in terminal_statuses},
                )
                return results

            sleep_dur = min(poll_seconds, max(0.5, timeout_seconds - elapsed))
            time.sleep(sleep_dur)

    def wait_for_order_completion(
        self,
        order_id: str,
        timeout_seconds: int = 300,
        poll_seconds: int = 5,
        execute_once: bool = False,
    ) -> Dict[str, Any]:
        """Wait for a single order to reach terminal status."""
        res = self.wait_for_orders_completion(
            [order_id], timeout_seconds=timeout_seconds, poll_seconds=poll_seconds, execute_once=execute_once
        )
        return res.get(order_id, {})

    def _ensure_kite_session(
        self,
        kite: Optional[Any] = None,
        force_login: bool = False,
        check_market_hours: bool = False,
        ignore_holidays: bool = False,
    ) -> Any:
        """Validate live session or refresh via TOTP/env token when expired."""
        if kite is None:
            kite = getattr(self.order_manager, "kite", None)

        from kite.client import ensure_kite_session
        refresher = getattr(self, "session_refresher", None) or ensure_kite_session
        try:
            active_kite = refresher(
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
            return kite

    def perform_daily_morning_login(self, kite: Optional[Any] = None) -> Any:
        """Ensure a fresh daily Zerodha Kite access token at/after 08:00 AM IST."""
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
                    if not is_token_error(prof_err) and any(k in err_s for k in ("429", "too many", "timeout", "connection")):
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
        self, state: Dict[str, Any], net_map: Dict[str, Dict[str, Any]], leg_sl_pct: float = 0.50
    ) -> bool:
        return self._get_reconciler().reopen_residual_legs(state, net_map, leg_sl_pct=leg_sl_pct)

    def reconcile_with_broker(
        self,
        kite: Optional[Any] = None,
        state: Optional[Dict[str, Any]] = None,
        target_expiry: Optional[date] = None,
        underlying: str = "NIFTY",
        leg_sl_pct: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        return self._get_reconciler().reconcile_with_broker(
            kite=kite, state=state, target_expiry=target_expiry, underlying=underlying, leg_sl_pct=leg_sl_pct
        )

    def _reconcile_broker_safely(
        self,
        kite: Optional[Any],
        state: Optional[Dict[str, Any]],
        underlying: str = "NIFTY",
        leg_sl_pct: Optional[float] = None,
        check_market_hours: bool = False,
        ignore_holidays: bool = False,
    ) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
        return self._get_reconciler().reconcile_safely(
            kite, state, underlying=underlying, leg_sl_pct=leg_sl_pct,
            check_market_hours=check_market_hours, ignore_holidays=ignore_holidays,
        )

    def check_available_equity_margin(self) -> Dict[str, Any]:
        """Query available equity / F&O margin from Kite Connect."""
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
            return {"status": "OK" if enabled else "DISABLED", "available_cash": available, "raw": margins}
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
        return self._get_entry_executor().check_morning_trend_filter(
            kite, underlying=underlying, threshold_pct=threshold_pct, enforce_quote_window=enforce_quote_window
        )

    def _cleanup_unpaired_entry_leg(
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
        return self._get_entry_executor().cleanup_unpaired_entry_leg(
            survivor_side, survivor_info, survivor_order, err_msg, mode, order_type, limit_buffer_pct,
            strikes, ce_info, pe_info, today_str, underlying, leg_sl_pct,
        )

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
    ) -> Optional[Dict[str, Any]]:
        """Execute and monitor a 10:00 AM Short Strangle intraday session."""
        if not ignore_holidays:
            is_holiday, reason = is_trading_holiday()
            if is_holiday:
                logger.info("Exchange is closed today (%s). Skipping session.", reason)
                return {"status": "HOLIDAY", "reason": reason}

        mode = getattr(self.order_manager, "mode", "PAPER")
        now_time = datetime.now().time()
        exit_h, exit_m = map(int, exit_time_str.split(":"))
        cutoff_time = dt_time(exit_h, exit_m)
        if mode == "LIVE" and not dry_run and not ignore_holidays and check_market_hours:
            if now_time < dt_time(9, 15) or now_time > dt_time(15, 30):
                err_msg = (
                    f"Cannot execute LIVE strangle orders: NSE market is closed. "
                    f"Current time: {now_time.strftime('%H:%M:%S')} IST. Regular trading hours are 09:15 - 15:30 IST."
                )
                logger.warning(err_msg)
                return {"status": "MARKET_CLOSED", "reason": err_msg}

        state = self.load_state()
        today_str = datetime.now().strftime("%Y-%m-%d")

        if state is not None:
            if state.get("mode") and state.get("mode") != mode:
                logger.warning(
                    "Loaded state belongs to %s mode (%s != %s). Ignoring mismatched state file.",
                    state.get("mode"), state.get("mode"), mode,
                )
                state = None
            elif state.get("date") != today_str:
                logger.info("Existing state from prior date (%s != %s). Initializing fresh session.", state.get("date"), today_str)
                self.clear_state()
                state = None
            elif state.get("status") == "COMPLETED" or str(state.get("status", "")).startswith("SKIPPED_"):
                logger.info("Session for today (%s) is already %s.", today_str, state.get("status"))
                return state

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
            kite, state = self._reconcile_broker_safely(kite, state, underlying=underlying, leg_sl_pct=leg_sl_pct)

        if state is not None and str(state.get("status", "")).startswith("SKIPPED_"):
            return state

        if state is None:
            entry_exec = self._get_entry_executor()
            kite, skip_state = entry_exec.evaluate_pre_entry_gates(
                kite, today_str, underlying, dry_run, skip_event_days, max_adr14,
                enforce_regime, morning_filter, morning_filter_pct, check_market_hours,
            )
            if skip_state is not None:
                return skip_state

            kite, strikes = entry_exec.discover_strikes(
                kite, today_str, underlying, target_price, strike_mode, atr_multiplier, lots
            )
            mode = getattr(self.order_manager, "mode", "PAPER")
            self._print_plan(strikes, mode=mode, exit_time_str=exit_time_str)

            if dry_run:
                logger.info("Dry-run complete. Strike plan displayed above. No orders submitted.")
                return {"status": "DRY_RUN", "strikes": strikes}

            kite, state, entered = entry_exec.place_and_await_dual_entry(
                kite, strikes, mode, today_str, underlying, strike_mode, atr_multiplier,
                leg_sl_pct, strategy_max_loss, use_leg_sl, exit_time_str,
                order_type, limit_buffer_pct, order_timeout, poll_seconds, execute_once,
            )
            if not entered:
                return state

        return self._get_monitor().run_monitoring_loop(
            state=state,
            kite=kite,
            mode=mode,
            underlying=underlying,
            lots=lots,
            poll_seconds=poll_seconds,
            execute_once=execute_once,
            strategy_max_loss=strategy_max_loss,
            use_leg_sl=use_leg_sl,
            leg_sl_pct=leg_sl_pct,
            trail_to_cost=trail_to_cost,
            roll_untested=roll_untested,
            order_type=order_type,
            limit_buffer_pct=limit_buffer_pct,
            order_timeout=order_timeout,
            exit_time_str=exit_time_str,
            check_market_hours=check_market_hours,
            ignore_holidays=ignore_holidays,
        )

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
    ) -> None:
        """Run the automated daily daemon scheduler for the 10:00 AM Short Strangle Desk."""
        mode = getattr(self.order_manager, "mode", "PAPER")
        logger.info(
            "Starting 10:00 AM Strangle Desk Daemon [%s] (Lots: %d, Entry: %s IST, Cutoff: %s IST)...",
            mode, lots, entry_time_str, exit_time_str,
        )

        entry_h, entry_m = map(int, entry_time_str.split(":"))
        exit_h, exit_m = map(int, exit_time_str.split(":"))
        cutoff_time = dt_time(exit_h, exit_m)
        last_heartbeat_hour = -1
        last_holiday_date: Optional[date] = None
        last_totp_login_date: Optional[date] = None
        last_sod_plan_date: Optional[date] = None
        last_idle_reconcile_time = 0.0
        last_phase_logged: Optional[str] = None
        iteration = 0

        session_kwargs: Dict[str, Any] = {
            "underlying": underlying,
            "lots": lots,
            "poll_seconds": poll_seconds,
            "strategy_max_loss": strategy_max_loss,
            "use_leg_sl": use_leg_sl,
            "leg_sl_pct": leg_sl_pct,
            "trail_to_cost": trail_to_cost,
            "roll_untested": roll_untested,
            "order_type": order_type,
            "limit_buffer_pct": limit_buffer_pct,
            "ignore_holidays": ignore_holidays,
            "order_timeout": order_timeout,
            "morning_filter": morning_filter,
            "morning_filter_pct": morning_filter_pct,
            "strike_mode": strike_mode,
            "atr_multiplier": atr_multiplier,
            "target_price": target_price,
            "exit_time_str": exit_time_str,
            "max_adr14": max_adr14,
            "check_market_hours": check_market_hours,
            "enforce_regime": enforce_regime,
            "skip_event_days": skip_event_days,
        }

        while True:
            if max_iterations is not None and iteration >= max_iterations:
                logger.info("Reached max iterations (%d). Stopping scheduler.", max_iterations)
                break
            iteration += 1

            now = datetime.now()
            today_d = now.date()
            current_t = now.time()

            if now.hour != last_heartbeat_hour:
                last_heartbeat_hour = now.hour
                hb_state = self.load_state() or {}
                hol_closed, _ = is_trading_holiday(check_date=today_d) if not ignore_holidays else (False, None)
                market_status = "OPEN" if (dt_time(9, 15) <= current_t <= dt_time(15, 30) and not hol_closed) else "CLOSED"
                logger.info(
                    "Strangle scheduler heartbeat [%s] | Market: %s | Today State: %s | Realized P&L: Rs %.2f",
                    now.strftime("%Y-%m-%d %H:%M:%S"),
                    market_status,
                    hb_state.get("status", "IDLE"),
                    float(hb_state.get("realized_pnl", 0.0)),
                )

            if not ignore_holidays:
                is_holiday, reason = is_trading_holiday(check_date=today_d)
                if is_holiday:
                    if last_holiday_date != today_d:
                        logger.info("Exchange is closed today (%s: %s). Scheduler waiting for next trading day.", today_d, reason)
                        last_holiday_date = today_d
                    time.sleep(idle_sleep_seconds)
                    continue

            if current_t >= dt_time(8, 0) and last_totp_login_date != today_d:
                try:
                    kite = self.perform_daily_morning_login(kite)
                    last_totp_login_date = today_d
                except Exception as e:
                    logger.error("Failed daily 08:00 AM morning TOTP login: %s", e, exc_info=True)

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

            state = self.load_state()
            today_str = today_d.strftime("%Y-%m-%d")

            if state is not None and state.get("date") == today_str and state.get("status") == "OPEN":
                logger.info("Resuming active session from today (%s)...", today_str)
                try:
                    self.run_session(kite=kite, **session_kwargs)
                except Exception as e:
                    logger.exception("Error during active strangle session: %s", e)
                time.sleep(idle_sleep_seconds)
                continue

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

            is_market_hours = (dt_time(9, 15) <= current_t <= dt_time(15, 30)) and (now.weekday() < 5 or ignore_holidays)
            if not is_market_hours:
                phase_key = f"CLOSED:{today_str}"
                if last_phase_logged != phase_key:
                    logger.info("Market closed (current IST: %s). Scheduler sleeping until market open.", now.strftime("%H:%M:%S"))
                    last_phase_logged = phase_key
                time.sleep(idle_sleep_seconds)
                continue

            mode = getattr(self.order_manager, "mode", "PAPER")
            if mode == "LIVE" and kite is not None:
                should_reconcile = True
                if state is None or state.get("status") not in ("OPEN",):
                    if last_idle_reconcile_time and (time.time() - last_idle_reconcile_time) < DEFAULT_RECONCILE_INTERVAL_SEC:
                        should_reconcile = False

                if should_reconcile:
                    kite = self._ensure_kite_session(kite, check_market_hours=True, ignore_holidays=ignore_holidays)
                    kite, state = self._reconcile_broker_safely(
                        kite, state, underlying=underlying, leg_sl_pct=leg_sl_pct,
                        check_market_hours=True, ignore_holidays=ignore_holidays,
                    )
                    last_idle_reconcile_time = time.time()
                    if state is not None and state.get("date") == today_str and state.get("status") == "OPEN":
                        continue

            if current_t < dt_time(entry_h, entry_m):
                phase_key = f"PRE_ENTRY:{today_str}"
                if last_phase_logged != phase_key:
                    logger.info("Market open; waiting for %s IST entry window (current: %s).", entry_time_str, now.strftime("%H:%M:%S"))
                    last_phase_logged = phase_key
                time.sleep(idle_sleep_seconds)
                continue

            entry_window_start = dt_time(entry_h, entry_m)
            end_total_m = min(entry_h * 60 + entry_m + 5, 23 * 60 + 59)
            entry_window_end = dt_time(end_total_m // 60, end_total_m % 60)
            if entry_window_start <= current_t <= entry_window_end and current_t < cutoff_time:
                logger.info("Triggering 10:00 AM Strangle entry for %s...", today_str)
                try:
                    kite = self._ensure_kite_session(kite, check_market_hours=True, ignore_holidays=ignore_holidays)
                    session_res = self.run_session(kite=kite, **session_kwargs)
                    if isinstance(session_res, dict) and (
                        session_res.get("status") in ("ABORTED", "COMPLETED")
                        or str(session_res.get("status", "")).startswith("SKIPPED_")
                    ):
                        logger.info("Strangle session returned %s. Pausing before next scheduler cycle.", session_res.get("status"))
                except Exception as e:
                    logger.exception("Error during 10:00 AM strangle session: %s", e)
                time.sleep(idle_sleep_seconds)
                continue

            phase_key = f"POST_WINDOW:{today_str}"
            if last_phase_logged != phase_key:
                logger.info(
                    "Entry window (%02d:%02d-%02d:%02d IST) has passed for %s and no open position found; idle until next trading day.",
                    entry_h, entry_m, end_total_m // 60, end_total_m % 60, today_str,
                )
                last_phase_logged = phase_key
            time.sleep(idle_sleep_seconds)
