"""Intraday NIFTY 09:25-09:50 180 breakout option-buying desk orchestrator."""
from __future__ import annotations

import contextlib
import logging
import time as time_mod
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, TypeVar, runtime_checkable
from zoneinfo import ZoneInfo

from kite.client import ensure_kite_session, is_token_error
from notifications.formatters import (
    format_nifty_180_already_flat,
    format_nifty_180_entry,
    format_nifty_180_error,
    format_nifty_180_exit,
    format_nifty_180_partial,
    format_nifty_180_unresolved,
    format_state_fallback_warning,
)
from strategy.broker_utils import (
    apply_cumulative_fill,
    compute_net_position_from_rows,
    strip_exchange_prefix,
)
from strategy.costs import calculate_long_option_costs
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.holidays import is_market_open
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from strategy.nifty_180_buyer.executor import Long180Executor, URGENT_EXIT_REASONS
from strategy.nifty_180_buyer.models import (
    Long180Position,
    Nifty180BuyerConfig,
    Nifty180BuyerState,
)
from strategy.nifty_180_buyer.signals import (
    _parse_ist_naive,
    _safe_float,
    compute_effective_exit_time,
    evaluate_0930_trigger,
    evaluate_breakeven_sl,
    evaluate_open_exit_reason,
    extract_leg_quote,
    resolve_spot_reference,
    select_0925_watch_candidates,
    select_buy_ref_price,
    select_exit_bid_price,
)
from strategy.nifty_180_buyer.specs import (
    DEFAULT_180_SPECS,
    DEFAULT_LIVE_STATE_FILE,
    DEFAULT_PAPER_STATE_FILE,
    DESK_NAME,
)
from strategy.option_chain import (
    get_active_orb_symbols,
    get_active_strangle_symbols,
)
from strategy.protocols import OrderExecutionPort, QuoteFeed, SessionRefresher
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.nifty_180_buyer.desk")
_IST = ZoneInfo("Asia/Kolkata")
_T = TypeVar("_T")
_SPOT_SAMPLE_INTERVAL_SEC = 15.0
_SPOT_HISTORY_KEEP_MINUTES = 15


def _call_optional_kite_method(kite: Any, method_name: str, *args: Any) -> Any:
    """Invoke an optional Kite method (e.g., 'quote', 'ohlc', 'positions') cleanly."""
    fn = getattr(kite, method_name, None)
    if callable(fn):
        return fn(*args)
    return {}


def _sanitize_ask(ask: float, ltp: float) -> float:
    """Reject spoofed asks exceeding 2x LTP (when LTP is positive)."""
    if ask <= 0.0:
        return 0.0
    if ltp > 0.0 and ask > 2.0 * ltp:
        return 0.0
    return ask


@runtime_checkable
class AlertNotifier(Protocol):
    """Minimal alert notification port decoupled from concrete transport classes."""

    def send_message(self, message: str) -> Any: ...


def _lookup_symbol_payload(mapping: Dict[str, Any], symbol: str) -> Optional[Dict[str, Any]]:
    bare = strip_exchange_prefix(symbol)
    for key in (symbol, f"NFO:{bare}", bare):
        val = mapping.get(key)
        if isinstance(val, dict):
            return val
    return None


def _extract_last_price(mapping: Dict[str, Any], symbol: str) -> float:
    payload = _lookup_symbol_payload(mapping, symbol)
    if payload is None:
        return 0.0
    return max(0.0, _safe_float(payload.get("last_price"), 0.0))


class Nifty180BuyerDesk:
    """Orchestrates NIFTY 09:25 watchlist scan, 09:30-09:35 >180 entry, and rolling 15m/09:50 MIS exit."""

    def __init__(
        self,
        config: Nifty180BuyerConfig,
        kite: Optional[QuoteFeed],
        order_manager: OrderExecutionPort,
        notifier: Optional[AlertNotifier] = None,
        state_store: Optional[JsonStateStore] = None,
        session_refresher: Optional[SessionRefresher] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        sleep_fn: Callable[[float], Any] = time_mod.sleep,
        executor: Optional[Long180Executor] = None,
        ledger_path: Optional[Path] = None,
        event_file: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.kite = kite
        self.order_manager = order_manager
        self.notifier = notifier
        self.session_refresher: SessionRefresher = session_refresher or (
            lambda client: ensure_kite_session(client, force_login=False)
        )
        self.now_fn = now_fn or (lambda: datetime.now(_IST))
        self.sleep_fn = sleep_fn

        default_rel = DEFAULT_LIVE_STATE_FILE if config.mode == "LIVE" else DEFAULT_PAPER_STATE_FILE
        state_path = Path(config.state_file) if config.state_file else Path(default_rel)
        self.state_store = state_store or JsonStateStore(
            state_path,
            enable_fallback=True,
            on_fallback=self._on_state_fallback,
        )
        self.ledger_path = (
            Path(ledger_path) if ledger_path is not None else (self.state_store.state_file.parent / "trade_ledger.csv")
        )
        self.diagnostics_dir = self.state_store.state_file.parent
        self.event_file = Path(event_file) if event_file is not None else DEFAULT_EVENT_FILE

        self.executor = executor or Long180Executor(
            order_manager=self.order_manager,
            config=self.config,
            state_persist_fn=self._save_state,
            fill_timeout_sec=float(self.config.order_timeout_seconds),
            now_fn=self.now_fn,
        )

        self._instruments_cache_date: Optional[date] = None
        self._instruments_cache: List[Dict[str, Any]] = []
        self._vix_ma_cache_date: Optional[date] = None
        self._vix_ma_cache_window: int = 0
        self._vix_ma_cache_value: Optional[float] = None
        self._reconcile_empty_polls: Dict[str, int] = {}
        self._last_skip_log_key: Optional[Tuple[date, str, str]] = None
        self._last_unresolved_alert: Optional[Tuple[str, str]] = None
        self._last_upward_reconcile_alert: Optional[Tuple[str, int, int]] = None
        self._last_urgent_exit_alert: Optional[Tuple[str, str, str]] = None
        self._spot_backfill_last_attempt: Optional[datetime] = None

        self.state = self._load_initial_state()

    def _log_prefix(self) -> str:
        return f"[N180-{self.config.mode}]"

    def _log_skip_gate(self, day: date, gate: str, detail: str, level: int = logging.INFO) -> None:
        key = (day, gate, detail)
        if self._last_skip_log_key != key:
            logger.log(level, "%s %s: %s", self._log_prefix(), gate, detail)
            self._last_skip_log_key = key
        else:
            logger.debug("%s %s: %s", self._log_prefix(), gate, detail)

    def _on_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        logger.warning("%s Primary state save failed at %s (%s); fell back to %s.", self._log_prefix(), primary, err, fallback)
        self._notify(format_state_fallback_warning(primary, err, fallback))

    def _save_state(self) -> bool:
        store = getattr(self, "state_store", None)
        if store is None:
            return False
        return store.save(self.state.to_dict())

    def _load_initial_state(self) -> Nifty180BuyerState:
        raw = self.state_store.load()
        if isinstance(raw, dict):
            loaded = Nifty180BuyerState.from_dict(raw)
            if loaded.mode and loaded.mode != self.config.mode:
                logger.warning(
                    "%s State mode mismatch (state=%s vs config=%s); resetting to IDLE.",
                    self._log_prefix(),
                    loaded.mode,
                    self.config.mode,
                )
                return Nifty180BuyerState(mode=self.config.mode)
            loaded.mode = self.config.mode
            return loaded
        return Nifty180BuyerState(mode=self.config.mode)

    def _notify(self, html_msg: str) -> None:
        if not self.config.telegram_enabled or self.notifier is None:
            return
        send_fn = getattr(self.notifier, "send_message", None)
        if callable(send_fn):
            try:
                send_fn(html_msg)
            except Exception as exc:
                logger.warning("%s Telegram send failed: %s", self._log_prefix(), exc)

    def _notify_unresolved_once(self, side: str, pos: Long180Position, detail: str) -> None:
        key = (pos.unresolved_order_id or side, detail)
        if self._last_unresolved_alert == key:
            return
        self._last_unresolved_alert = key
        self._notify(format_nifty_180_unresolved(self.config.mode, side, pos.symbol, detail))

    def _now_ist(self) -> datetime:
        dt = self.now_fn()
        return dt.replace(tzinfo=_IST) if dt.tzinfo is None else dt.astimezone(_IST)

    def _live_kite(self) -> Any:
        return self.kite if self.config.mode == "LIVE" else None

    def _apply_refreshed_kite(self, refreshed: Any) -> None:
        if refreshed is None:
            return
        self.kite = refreshed
        if hasattr(self.order_manager, "kite"):
            self.order_manager.kite = refreshed

    def _call_kite(self, op_desc: str, fn: Callable[[], _T]) -> _T:
        try:
            return fn()
        except Exception as exc:
            if not is_token_error(exc):
                raise
            logger.warning("%s Token error during %s; refreshing Kite session...", self._log_prefix(), op_desc)
            refreshed = self.session_refresher(self.kite)
            self._apply_refreshed_kite(refreshed)
            return fn()

    def _require_kite(self) -> QuoteFeed:
        if self.kite is None:
            raise RuntimeError("Kite client is not initialized")
        return self.kite

    def _get_nfo_instruments(self, today: date) -> List[Dict[str, Any]]:
        if self._instruments_cache_date == today and self._instruments_cache:
            return self._instruments_cache
        kite = self._require_kite()
        rows = list(self._call_kite("instruments(NFO)", lambda: kite.instruments("NFO")) or [])
        if rows:
            self._instruments_cache = rows
            self._instruments_cache_date = today
        return rows

    def _fetch_quotes_and_ltps(self, symbols: Sequence[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        clean = [sym for sym in dict.fromkeys(symbols) if sym]
        if not clean:
            return {}, {}
        kite = self._require_kite()
        quotes_map: Dict[str, Any] = {}
        ltps_map: Dict[str, Any] = {}
        ltp_fn = getattr(kite, "ltp", None)

        for idx in range(0, len(clean), 100):
            batch = clean[idx : idx + 100]

            def _fetch_q(syms: List[str] = batch) -> Any:
                return _call_optional_kite_method(self._require_kite(), "quote", syms)

            def _fetch_l(syms: List[str] = batch) -> Dict[str, Any]:
                return self._require_kite().ltp(syms)

            if callable(getattr(kite, "quote", None)):
                try:
                    raw_q = self._call_kite(f"quote({len(batch)})", _fetch_q)
                    if isinstance(raw_q, dict):
                        quotes_map.update(raw_q)
                except Exception as exc:
                    if is_token_error(exc) or not callable(ltp_fn):
                        raise
                    logger.warning("%s Transient quote() error (%s); falling back to ltp().", self._log_prefix(), exc)
            if callable(ltp_fn):
                raw_l = self._call_kite(f"ltp({len(batch)})", _fetch_l)
                if isinstance(raw_l, dict):
                    ltps_map.update(raw_l)

        return quotes_map, ltps_map

    def _fetch_symbol_ltp(self, symbol: str, op_desc: str) -> float:
        kite = self._require_kite()
        ltp_fn = getattr(kite, "ltp", None)
        if callable(ltp_fn):
            raw = self._call_kite(op_desc, lambda: self._require_kite().ltp([symbol]))
            if isinstance(raw, dict):
                px = _extract_last_price(raw, symbol)
                if px > 0.0:
                    return px
        quotes_map, _ = self._fetch_quotes_and_ltps([symbol])
        return _extract_last_price(quotes_map, symbol)

    def _fetch_spot_ltp_and_open(self, cached_open: float = 0.0) -> Tuple[float, float]:
        """Fetch live NIFTY spot LTP and today's 09:15 session open (from quote/ohlc)."""
        sym = DEFAULT_180_SPECS.spot_symbol
        spot_ltp = 0.0
        spot_open = cached_open if cached_open > 0.0 else 0.0
        kite = self._require_kite()

        for op_desc, attr_name in (("spot quote", "quote"), ("spot ohlc", "ohlc")):
            if attr_name == "ohlc" and spot_open > 0.0:
                break
            if not callable(getattr(kite, attr_name, None)):
                continue

            def _fetch_spot(method_name: str = attr_name) -> Any:
                return _call_optional_kite_method(self._require_kite(), method_name, [sym])

            try:
                raw = self._call_kite(op_desc, _fetch_spot)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.debug("%s %s() fallback (%s)", self._log_prefix(), op_desc, exc)
                continue
            if isinstance(raw, dict):
                payload = _lookup_symbol_payload(raw, sym)
                if isinstance(payload, dict):
                    spot_ltp = max(spot_ltp, _safe_float(payload.get("last_price"), 0.0))
                    ohlc = payload.get("ohlc")
                    if isinstance(ohlc, dict):
                        op = _safe_float(ohlc.get("open"), 0.0)
                        if op > 0.0:
                            spot_open = op

        if spot_ltp <= 0.0:
            spot_ltp = self._fetch_symbol_ltp(sym, "spot ltp")
        return spot_ltp, spot_open

    def _record_spot_sample(
        self,
        now_ist: datetime,
        spot_ltp: float,
        *,
        min_interval_sec: float = _SPOT_SAMPLE_INTERVAL_SEC,
        force: bool = False,
    ) -> bool:
        """Append today's NIFTY 50 spot sample to ``state.spot_history`` when fresh."""
        if spot_ltp <= 0.0:
            return False
        now_naive = now_ist.astimezone(_IST).replace(tzinfo=None) if now_ist.tzinfo is not None else now_ist
        today = now_naive.date()
        keep_mins = max(_SPOT_HISTORY_KEEP_MINUTES, self.config.spot_momentum_minutes + 5)
        cutoff = now_naive - timedelta(minutes=keep_mins)

        cleaned: Dict[str, float] = {}
        latest_dt: Optional[datetime] = None
        for ts_str, raw_px in self.state.spot_history.items():
            dt = _parse_ist_naive(ts_str)
            px = _safe_float(raw_px, 0.0)
            if dt is None or dt.date() != today or dt < cutoff or px <= 0.0:
                continue
            cleaned[ts_str] = px
            if latest_dt is None or dt > latest_dt:
                latest_dt = dt

        if not force and latest_dt is not None and (now_naive - latest_dt).total_seconds() < min_interval_sec:
            if len(cleaned) != len(self.state.spot_history):
                self.state.spot_history = cleaned
            return False

        cleaned[now_ist.isoformat()] = round(float(spot_ltp), 2)
        self.state.spot_history = cleaned
        return True

    def _has_recent_spot_sample(self, now_ist: datetime, max_age_seconds: float = _SPOT_SAMPLE_INTERVAL_SEC) -> bool:
        now_naive = now_ist.astimezone(_IST).replace(tzinfo=None) if now_ist.tzinfo is not None else now_ist
        today = now_naive.date()
        for ts_str in self.state.spot_history:
            dt = _parse_ist_naive(ts_str)
            if dt is not None and dt.date() == today and 0.0 <= (now_naive - dt).total_seconds() < max_age_seconds:
                return True
        return False

    def _backfill_spot_history(self, now_ist: datetime) -> None:
        """Backfill completed 1-minute NIFTY 50 spot bars on cold start/restart within trigger window."""
        now_naive = now_ist.astimezone(_IST).replace(tzinfo=None) if now_ist.tzinfo is not None else now_ist
        last_att = getattr(self, "_spot_backfill_last_attempt", None)
        if last_att is not None and (now_naive - last_att).total_seconds() < 30.0:
            return
        self._spot_backfill_last_attempt = now_naive

        if self.kite is None:
            return
        hist_fn = getattr(self.kite, "historical_data", None)
        if not callable(hist_fn):
            return

        lookback = max(10, self.config.spot_momentum_minutes + 5)
        start_dt = (now_naive - timedelta(minutes=lookback)).replace(second=0, microsecond=0)
        today = now_naive.date()

        def _fetch_spot_hist() -> Any:
            return _call_optional_kite_method(
                self._require_kite(),
                "historical_data",
                DEFAULT_180_SPECS.spot_token,
                start_dt,
                now_naive,
                "minute",
            )

        try:
            raw_bars = self._call_kite("spot minute historical_data", _fetch_spot_hist)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("%s Failed to backfill NIFTY 50 1m bars for momentum check: %s", self._log_prefix(), exc)
            return

        if not isinstance(raw_bars, list) or not raw_bars:
            return

        changed = False
        for row in raw_bars:
            if not isinstance(row, dict):
                continue
            raw_dt = row.get("date")
            bar_dt: Optional[datetime] = None
            if isinstance(raw_dt, datetime):
                bar_dt = raw_dt.astimezone(_IST).replace(tzinfo=None) if raw_dt.tzinfo is not None else raw_dt
            elif isinstance(raw_dt, str):
                bar_dt = _parse_ist_naive(raw_dt)
            if bar_dt is None or bar_dt.date() != today:
                continue
            # Strictly ingest completed 1-minute candles (bar_dt + 1m <= now) to prevent intrabar lookahead.
            if bar_dt + timedelta(minutes=1) > now_naive:
                continue
            open_px = _safe_float(row.get("open"), 0.0)
            close_px = _safe_float(row.get("close"), 0.0)
            if open_px > 0.0:
                self.state.spot_history.setdefault(bar_dt.replace(tzinfo=_IST).isoformat(), round(open_px, 2))
                changed = True
            if close_px > 0.0:
                end_dt = (bar_dt + timedelta(seconds=55)).replace(tzinfo=_IST)
                self.state.spot_history.setdefault(end_dt.isoformat(), round(close_px, 2))
                changed = True
        if changed:
            self._save_state()

    def _resolve_spot_momentum_ref(self, now_ist: datetime) -> float:
        """Resolve spot price from ``spot_momentum_minutes`` ago, backfilling via historical bars if needed."""
        if self.config.spot_momentum_minutes <= 0:
            return 0.0
        ref = resolve_spot_reference(self.state.spot_history, now_ist, self.config.spot_momentum_minutes)
        if ref is not None:
            return ref
        self._backfill_spot_history(now_ist)
        ref = resolve_spot_reference(self.state.spot_history, now_ist, self.config.spot_momentum_minutes)
        return ref if ref is not None else 0.0

    def _fetch_vix_prior_ma(self, today: date, window_days: int) -> Optional[float]:
        """Compute the prior ``window_days`` completed daily India VIX closing simple moving average."""
        if window_days <= 0:
            return None
        if (
            self._vix_ma_cache_date == today
            and self._vix_ma_cache_window == window_days
            and self._vix_ma_cache_value is not None
        ):
            return self._vix_ma_cache_value

        kite = self._require_kite()
        hist_fn = getattr(kite, "historical_data", None)
        if not callable(hist_fn):
            return None

        start_dt = today - timedelta(days=max(45, window_days * 2 + 15))
        end_dt = today - timedelta(days=1)

        def _fetch_hist() -> Any:
            return _call_optional_kite_method(
                self._require_kite(),
                "historical_data",
                DEFAULT_180_SPECS.vix_token,
                start_dt,
                end_dt,
                "day",
            )

        try:
            raw_bars = self._call_kite("vix historical_data", _fetch_hist)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("%s Failed to fetch India VIX historical daily bars: %s", self._log_prefix(), exc)
            return None

        if not isinstance(raw_bars, list) or not raw_bars:
            return None

        by_day: Dict[date, float] = {}
        for row in raw_bars:
            if not isinstance(row, dict):
                continue
            raw_dt = row.get("date")
            bar_date: Optional[date] = None
            if isinstance(raw_dt, datetime):
                dt_ist = raw_dt.astimezone(_IST) if raw_dt.tzinfo is not None else raw_dt
                bar_date = dt_ist.date()
            elif isinstance(raw_dt, date):
                bar_date = raw_dt
            elif isinstance(raw_dt, str) and len(raw_dt.strip()) >= 10:
                with contextlib.suppress(ValueError):
                    bar_date = date.fromisoformat(raw_dt.strip()[:10])
            if bar_date is None or bar_date >= today:
                continue
            close_px = _safe_float(row.get("close"), 0.0)
            if close_px > 0.0:
                by_day[bar_date] = close_px

        if len(by_day) < window_days:
            return None
        sorted_closes = [by_day[d] for d in sorted(by_day)[-window_days:]]
        ma_val = sum(sorted_closes) / float(window_days)
        self._vix_ma_cache_date = today
        self._vix_ma_cache_window = window_days
        self._vix_ma_cache_value = ma_val
        return ma_val

    def _has_active_or_unresolved_position(self) -> bool:
        pos = self.state.position
        if pos is not None and pos.unresolved_order_id:
            return True
        return pos is not None and self.state.status in ("ENTERING", "OPEN", "EXITING")

    def _maybe_rollover_day(self, today_iso: str) -> None:
        if not self.state.date:
            self.state.date = today_iso
            self._save_state()
            return
        if self.state.date == today_iso:
            return
        if self._has_active_or_unresolved_position():
            logger.warning(
                "%s Retaining prior-day (%s) active/unresolved state (status=%s) until settled.",
                self._log_prefix(),
                self.state.date,
                self.state.status,
            )
            return
        logger.info("%s Rolling over state from %s to %s (IDLE).", self._log_prefix(), self.state.date, today_iso)
        self.state = Nifty180BuyerState(date=today_iso, mode=self.config.mode, status="IDLE")
        self._instruments_cache_date = None
        self._instruments_cache = []
        self._vix_ma_cache_date = None
        self._vix_ma_cache_window = 0
        self._vix_ma_cache_value = None
        self._reconcile_empty_polls.clear()
        self._last_skip_log_key = None
        self._last_unresolved_alert = None
        self._last_upward_reconcile_alert = None
        self._last_urgent_exit_alert = None
        self._spot_backfill_last_attempt = None
        self._save_state()

    def _check_event_day_block(self, today: date) -> Optional[Dict[str, Any]]:
        if not self.config.skip_event_days:
            return None
        ev_name = event_day_name(today, extra_file=self.event_file)
        if not ev_name:
            return None
        self.state.status = "SKIPPED_EVENT"
        self.state.extra["skip_reason"] = f"EVENT_DAY: {ev_name}"
        self._save_state()
        self._log_skip_gate(today, "SKIPPED_EVENT", ev_name)
        return {"action": "SKIPPED_EVENT", "reason": ev_name, "status": "SKIPPED_EVENT"}

    def _send_entry_alerts(self, pos: Long180Position) -> None:
        if pos.extra.get("entry_alert_sent"):
            return
        pos.extra["entry_alert_sent"] = True
        self._save_state()
        if pos.filled_qty < pos.target_qty:
            self._notify(
                format_nifty_180_partial(self.config.mode, "ENTRY", pos.symbol, pos.filled_qty, pos.target_qty)
            )
        eff_date = self._now_ist().date()
        if self.state.date:
            with contextlib.suppress(ValueError):
                eff_date = date.fromisoformat(self.state.date)
        eff_exit_str = compute_effective_exit_time(pos.entry_time, eff_date, self.config).strftime("%H:%M")
        self._notify(
            format_nifty_180_entry(
                mode=self.config.mode,
                opt_type=pos.opt_type,
                symbol=pos.symbol,
                qty=pos.filled_qty,
                lots=pos.lots,
                entry_price=pos.entry_price,
                watch_price=pos.watch_price,
                trigger_price=pos.trigger_price,
                sl_price=pos.sl_price,
                tp_price=pos.tp_price,
                expiry=pos.expiry,
                exit_time_str=eff_exit_str,
            )
        )

    def _record_closed_trade(self, pos: Long180Position, exit_reason: str, now_ist: datetime) -> float:
        if pos.extra.get("trade_recorded"):
            return float(pos.extra.get("recorded_net_pnl") or 0.0)

        qty = pos.exit_filled_qty if pos.exit_filled_qty > 0 else pos.filled_qty
        cost_info = calculate_long_option_costs(
            entry_price=max(0.0, float(pos.entry_price)),
            exit_price=max(0.0, float(pos.exit_price)),
            quantity=max(0, int(qty)),
            slippage_per_share=0.0,
        )
        gross_pnl = float(cost_info["gross_pnl"])
        costs = float(cost_info["total_costs"])
        net_pnl = float(cost_info["net_pnl"])

        final_reason = exit_reason or pos.exit_reason or "EXIT"
        trade_date = self.state.date or now_ist.date().isoformat()
        entry_time_str = pos.entry_time or now_ist.isoformat()
        exit_time_str = pos.exit_time or now_ist.isoformat()
        lots = max(1, qty // max(1, pos.lot_size)) if qty > 0 else pos.lots

        trade_rec: Dict[str, Any] = {
            "date": trade_date,
            "desk": DESK_NAME,
            "mode": self.config.mode,
            "direction": f"LONG_{pos.opt_type}",
            "instrument": pos.symbol,
            "lots": lots,
            "quantity": qty,
            "entry_time": entry_time_str,
            "exit_time": exit_time_str,
            "entry_price": round(pos.entry_price, 4),
            "exit_price": round(pos.exit_price, 4),
            "gross_pnl": gross_pnl,
            "costs": costs,
            "realized_pnl": net_pnl,
            "exit_reason": final_reason,
        }
        self.state.closed_trades.append(trade_rec)
        self.state.realized_pnl = round(float(self.state.realized_pnl) + net_pnl, 2)
        pos.exit_reason = final_reason
        pos.exit_time = exit_time_str
        pos.extra["trade_recorded"] = True
        pos.extra["recorded_net_pnl"] = net_pnl
        self.state.status = "COMPLETED"
        self._save_state()

        append_trade_ledger(
            {
                "date": trade_date,
                "desk": DESK_NAME,
                "mode": self.config.mode,
                "direction": f"LONG_{pos.opt_type}",
                "instrument": pos.symbol,
                "lots": lots,
                "quantity": qty,
                "entry_time": entry_time_str,
                "exit_time": exit_time_str,
                "entry_price": round(pos.entry_price, 4),
                "exit_price": round(pos.exit_price, 4),
                "why_taken": (
                    f"09:25={pos.watch_price:.2f} -> 09:30={pos.trigger_price:.2f} "
                    f"(> {self.config.entry_threshold:.1f})"
                ),
                "exit_reason": final_reason,
                "realized_pnl": net_pnl,
            },
            ledger_path=self.ledger_path,
        )
        record_exit_diagnostic(
            self.diagnostics_dir,
            {
                "desk": DESK_NAME,
                "mode": self.config.mode,
                "date": trade_date,
                "symbol": pos.symbol,
                "opt_type": pos.opt_type,
                "quantity": qty,
                "entry_price": round(pos.entry_price, 4),
                "exit_price": round(pos.exit_price, 4),
                "sl_price": pos.sl_price,
                "tp_price": pos.tp_price,
                "watch_price": pos.watch_price,
                "trigger_price": pos.trigger_price,
                "entry_time": entry_time_str,
                "exit_time": exit_time_str,
                "exit_reference": pos.last_bid or pos.last_ltp,
                "reason": final_reason,
                "observed_high": pos.observed_high,
                "observed_low": pos.observed_low,
                "gross_pnl": gross_pnl,
                "costs": costs,
                "net_pnl": net_pnl,
                "entry_bid": _safe_float(pos.extra.get("entry_bid"), 0.0),
                "entry_ask": _safe_float(pos.extra.get("entry_ask"), 0.0),
                "entry_spread_pct": _safe_float(pos.extra.get("entry_spread_pct"), 0.0),
                "entry_slippage": (
                    round(
                        pos.entry_price
                        - (
                            _sanitize_ask(
                                _safe_float(pos.extra.get("entry_ask"), 0.0),
                                _safe_float(pos.extra.get("entry_ltp"), 0.0),
                            )
                            or pos.trigger_price
                        ),
                        4,
                    )
                    if (pos.entry_price > 0.0 and pos.trigger_price > 0.0)
                    else 0.0
                ),
                "exit_bid": _safe_float(pos.extra.get("exit_bid"), 0.0) or pos.last_bid,
                "exit_ask": _safe_float(pos.extra.get("exit_ask"), 0.0),
                "exit_spread_pct": _safe_float(pos.extra.get("exit_spread_pct"), 0.0),
                "exit_slippage": (
                    round((_safe_float(pos.extra.get("exit_bid"), 0.0) or pos.last_bid) - pos.exit_price, 4)
                    if (pos.exit_price > 0.0 and (_safe_float(pos.extra.get("exit_bid"), 0.0) or pos.last_bid) > 0.0)
                    else 0.0
                ),
            },
        )
        self._notify(
            format_nifty_180_exit(
                mode=self.config.mode,
                reason=final_reason,
                symbol=pos.symbol,
                qty=qty,
                entry_price=pos.entry_price,
                exit_price=pos.exit_price,
                net_pnl=net_pnl,
                costs=costs,
            )
        )
        return net_pnl

    def _record_already_flat(self, pos: Long180Position, reason: str, now_ist: datetime) -> Dict[str, Any]:
        old_notifier = self.notifier
        try:
            self.notifier = None  # Pre-flight ruling: suppress normal exit alert on ALREADY_FLAT
            net_pnl = self._record_closed_trade(pos, reason, now_ist)
        finally:
            self.notifier = old_notifier
        self._notify(format_nifty_180_already_flat(pos.symbol, reason, net_pnl))
        return {
            "action": "ALREADY_FLAT",
            "symbol": pos.symbol,
            "reason": reason,
            "net_pnl": net_pnl,
            "status": "COMPLETED",
        }

    def _settle_external_flat(self, pos: Long180Position, now_ist: datetime, reason: str) -> Dict[str, Any]:
        rem = pos.remaining_qty
        if rem > 0:
            est_px = pos.last_bid or pos.last_ltp or pos.exit_price or pos.entry_price
            new_tot, new_avg, _ = apply_cumulative_fill(
                pos.exit_filled_qty,
                pos.exit_price,
                rem,
                est_px,
                remaining_open_qty=rem,
            )
            pos.exit_filled_qty = new_tot
            pos.exit_price = new_avg
        pos.exit_order_id = ""
        pos.pending_exit_reason = ""
        pos.exit_time = pos.exit_time or now_ist.isoformat()
        net_pnl = self._record_closed_trade(pos, reason, now_ist)
        return {
            "action": "RECONCILED_FLAT",
            "symbol": pos.symbol,
            "reason": reason,
            "net_pnl": net_pnl,
            "status": "COMPLETED",
        }

    def _recover_active_or_unresolved(self, now_ist: datetime) -> Optional[Dict[str, Any]]:
        pos = self.state.position
        if pos is None:
            if self.state.status in ("ENTERING", "EXITING"):
                self.state.status = "COMPLETED"
                self._save_state()
                return {"action": "RECOVERED_EMPTY", "status": "COMPLETED"}
            return None

        if not (pos.unresolved_order_id or self.state.status in ("ENTERING", "EXITING")):
            return None

        was_entering = (self.state.status == "ENTERING") or (pos.unresolved_order_side == "ENTRY")
        outcome = self._call_kite(
            "recover_interrupted",
            lambda: self.executor.recover_interrupted(
                pos,
                kite=self._live_kite(),
                current_bid=pos.last_bid or pos.last_ltp,
                state=self.state,
            ),
        )
        if outcome.unresolved:
            side = pos.unresolved_order_side or ("ENTRY" if was_entering else "EXIT")
            self._notify_unresolved_once(side, pos, outcome.message)
            return {
                "action": "WAITING_UNRESOLVED",
                "symbol": pos.symbol,
                "detail": outcome.message,
                "status": self.state.status,
            }

        self._last_unresolved_alert = None
        if outcome.status == "ABORTED":
            self.state.status = "COMPLETED"
            self.state.extra["skip_reason"] = outcome.message
            self._save_state()
            return {"action": "ENTRY_ABORTED_RECOVERED", "symbol": pos.symbol, "status": "COMPLETED"}

        if outcome.status == "ALREADY_FLAT":
            return self._record_already_flat(pos, pos.exit_reason or "RECOVER_EXIT", now_ist)

        if self.state.status == "COMPLETED" or pos.remaining_qty <= 0:
            reason = pos.exit_reason or pos.pending_exit_reason or "RECOVER_EXIT"
            net_pnl = self._record_closed_trade(pos, reason, now_ist)
            return {"action": "EXITED", "symbol": pos.symbol, "reason": reason, "net_pnl": net_pnl, "status": "COMPLETED"}

        if self.state.status == "OPEN":
            if pos.observed_high <= 0.0 and pos.entry_price > 0.0:
                pos.observed_high = pos.entry_price
            if pos.observed_low <= 0.0 and pos.entry_price > 0.0:
                pos.observed_low = pos.entry_price
            if was_entering:
                self._send_entry_alerts(pos)
            else:
                self._save_state()
        return None

    def _reconcile_live_positions(self, pos: Long180Position, now_ist: datetime) -> Tuple[bool, Optional[Dict[str, Any]]]:
        if self.config.mode != "LIVE" or self.kite is None or not callable(getattr(self.kite, "positions", None)):
            return True, None

        def _fetch_positions() -> Any:
            return _call_optional_kite_method(self._require_kite(), "positions")

        pos_book = self._call_kite("positions", _fetch_positions)
        if not isinstance(pos_book, dict) or not isinstance(pos_book.get("net"), list):
            logger.warning("%s Reconciliation skipped: invalid positions() payload.", self._log_prefix())
            if (
                self.config.mode == "LIVE"
                and self.config.product == "MIS"
                and self.state.date
                and self.state.date < now_ist.date().isoformat()
            ):
                return False, {
                    "action": "HOLD",
                    "symbol": pos.symbol,
                    "reason": "RECONCILE_INVALID_POSITIONS",
                    "status": "OPEN",
                }
            return True, None

        net_rows = pos_book["net"]
        if not net_rows:
            cnt = self._reconcile_empty_polls.get(pos.symbol, 0) + 1
            self._reconcile_empty_polls[pos.symbol] = cnt
            if cnt < 2:
                logger.warning("%s Broker net positions empty (%d/2); deferring external flat close.", self._log_prefix(), cnt)
                return True, None
            self._reconcile_empty_polls.pop(pos.symbol, None)
            reason = pos.pending_exit_reason or "RECONCILED_FLAT"
            return False, self._settle_external_flat(pos, now_ist, reason)

        self._reconcile_empty_polls.pop(pos.symbol, None)
        broker_long_qty, broker_avg_px = compute_net_position_from_rows(
            net_rows,
            pos.symbol,
            side="LONG",
            product=self.config.product,
        )
        if broker_long_qty == 0:
            reason = pos.pending_exit_reason or "RECONCILED_FLAT"
            return False, self._settle_external_flat(pos, now_ist, reason)

        rem_local = pos.remaining_qty
        if broker_long_qty < rem_local:
            delta_closed = rem_local - broker_long_qty
            est_px = pos.last_bid or pos.last_ltp or pos.exit_price or pos.entry_price
            new_tot, new_avg, _ = apply_cumulative_fill(
                pos.exit_filled_qty,
                pos.exit_price,
                delta_closed,
                est_px,
                remaining_open_qty=rem_local,
            )
            pos.exit_filled_qty = new_tot
            pos.exit_price = new_avg
            self._save_state()
            self._notify(
                format_nifty_180_partial(
                    self.config.mode,
                    "EXIT",
                    pos.symbol,
                    pos.exit_filled_qty,
                    pos.filled_qty,
                )
            )
        elif broker_long_qty > rem_local:
            target_cap = pos.target_qty if pos.target_qty > 0 else (pos.exit_filled_qty + broker_long_qty)
            new_filled = min(target_cap, pos.exit_filled_qty + broker_long_qty)
            prev_filled = pos.filled_qty
            if new_filled > prev_filled:
                pos.filled_qty = new_filled
                if broker_avg_px > 0.0 and (
                    pos.entry_price <= 0.0 or (pos.exit_filled_qty + broker_long_qty) <= target_cap
                ):
                    pos.entry_price = round(broker_avg_px, 4)
                    if pos.sl_price <= 0.0 or prev_filled == 0 or pos.exit_filled_qty == 0:
                        if pos.extra.get("be_locked"):
                            pos.sl_price = round(
                                max(pos.sl_price, pos.entry_price + self.config.be_offset_points),
                                2,
                            )
                        else:
                            pos.sl_price = round(pos.entry_price - self.config.sl_points, 2)
                        pos.tp_price = round(pos.entry_price + self.config.tp_points, 2)
            pos.lots = max(1, pos.filled_qty // max(1, pos.lot_size))
            self._save_state()
            detail = (
                f"broker_long_qty={broker_long_qty} > local_remaining={rem_local}; "
                f"capped filled_qty at {pos.filled_qty}/{target_cap}"
            )
            logger.warning("%s %s (%s)", self._log_prefix(), detail, pos.symbol)
            alert_key = (pos.symbol, broker_long_qty, pos.filled_qty)
            if self._last_upward_reconcile_alert != alert_key:
                self._last_upward_reconcile_alert = alert_key
                self._notify(format_nifty_180_unresolved(self.config.mode, "RECONCILE", pos.symbol, detail))

        return True, None

    def _scan_0925_watchlist(self, now_ist: datetime) -> Dict[str, Any]:
        today = now_ist.date()
        instruments = self._get_nfo_instruments(today)
        spot_ltp, spot_open = self._fetch_spot_ltp_and_open(cached_open=self.state.open_spot)
        if spot_ltp <= 0.0:
            self._log_skip_gate(today, "INVALID_SPOT", "NIFTY 50 spot LTP unavailable; retrying within watch window")
            return {"action": "SCAN_NO_CANDIDATES", "reason": "INVALID_SPOT", "status": self.state.status}
        if spot_open > 0.0:
            self.state.open_spot = spot_open
        self._record_spot_sample(now_ist, spot_ltp, force=True)

        state_dir = self.state_store.state_file.parent
        today_iso = today.isoformat()
        excluded = (
            get_active_orb_symbols(state_dir, today_iso)
            | get_active_strangle_symbols(state_dir, today_iso)
        )

        watch_ce, watch_pe, msg = select_0925_watch_candidates(
            instruments=instruments,
            quote_fn=self._fetch_quotes_and_ltps,
            spot_ltp=spot_ltp,
            today=today,
            cfg=self.config,
            now_iso=now_ist.isoformat(),
            excluded_symbols=excluded,
        )
        if msg == "SKIP_DTE0":
            self.state.status = "COMPLETED"
            self.state.extra["skip_reason"] = "SKIP_DTE0"
            self._save_state()
            return {"action": "SKIPPED_DTE0", "status": "COMPLETED"}

        if watch_ce is not None or watch_pe is not None:
            self.state.watch_ce = watch_ce
            self.state.watch_pe = watch_pe
            self.state.status = "WATCHING"
            self._save_state()
            logger.info(
                "%s Watchlist locked: CE=%s (%.2f) | PE=%s (%.2f)",
                self._log_prefix(),
                watch_ce.symbol if watch_ce else "-",
                watch_ce.watch_price if watch_ce else 0.0,
                watch_pe.symbol if watch_pe else "-",
                watch_pe.watch_price if watch_pe else 0.0,
            )
            return {
                "action": "WATCHING",
                "watch_ce": watch_ce.symbol if watch_ce else None,
                "watch_pe": watch_pe.symbol if watch_pe else None,
                "status": "WATCHING",
            }

        self._log_skip_gate(today, "SCAN_NO_CANDIDATES", msg)
        return {"action": "SCAN_NO_CANDIDATES", "reason": msg, "status": self.state.status}

    def _evaluate_0930_entry(self, now_ist: datetime) -> Dict[str, Any]:
        today = now_ist.date()
        today_iso = today.isoformat()
        if self.state.triggered_date == today_iso:
            self.state.status = "COMPLETED"
            self._save_state()
            return {"action": "ALREADY_TRIGGERED", "status": "COMPLETED"}

        ev_res = self._check_event_day_block(today)
        if ev_res is not None:
            return ev_res

        if self.config.vix_min_level > 0.0 or self.config.vix_max_level > 0.0 or self.config.vix_ma_days > 0:
            vix_val = self._fetch_symbol_ltp(DEFAULT_180_SPECS.vix_symbol, "vix ltp")
            if vix_val <= 0.0:
                self._log_skip_gate(today, "VIX_UNAVAILABLE", "India VIX LTP unavailable; deferring entry")
                return {"action": "NO_TRIGGER", "reason": "VIX_UNAVAILABLE", "status": "WATCHING"}
            vix_reason = ""
            if self.config.vix_min_level > 0.0 and vix_val < self.config.vix_min_level:
                vix_reason = f"VIX_BLOCKED ({vix_val:.2f} < {self.config.vix_min_level:.2f})"
            elif self.config.vix_max_level > 0.0 and vix_val > self.config.vix_max_level:
                vix_reason = f"VIX_BLOCKED ({vix_val:.2f} > {self.config.vix_max_level:.2f})"
            elif self.config.vix_ma_days > 0:
                vix_ma = self._fetch_vix_prior_ma(today, self.config.vix_ma_days)
                if vix_ma is None or vix_ma <= 0.0:
                    self._log_skip_gate(
                        today,
                        "VIX_MA_UNAVAILABLE",
                        f"India VIX {self.config.vix_ma_days}d MA unavailable; deferring entry",
                    )
                    return {"action": "NO_TRIGGER", "reason": "VIX_MA_UNAVAILABLE", "status": "WATCHING"}
                if vix_val > vix_ma:
                    vix_reason = f"VIX_BLOCKED ({vix_val:.2f} > {self.config.vix_ma_days}d MA {vix_ma:.2f})"
            if vix_reason:
                self.state.status = "COMPLETED"
                self.state.extra["skip_reason"] = vix_reason
                self._save_state()
                self._log_skip_gate(today, "SKIPPED_VIX", vix_reason)
                return {"action": "SKIPPED_VIX", "vix": vix_val, "status": "COMPLETED"}

        captured_quotes: Dict[str, Any] = {}
        captured_ltps: Dict[str, Any] = {}

        spot_ref = self._resolve_spot_momentum_ref(now_ist)
        need_spot = (
            self.config.require_open_dir
            or self.config.max_open_ext_pct > 0.0
            or self.config.spot_momentum_minutes > 0
        )

        def _capture_quotes(syms: Sequence[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            query_syms = (
                list(dict.fromkeys([*syms, DEFAULT_180_SPECS.spot_symbol]))
                if need_spot
                else list(syms)
            )
            q_map, l_map = self._fetch_quotes_and_ltps(query_syms)
            captured_quotes.update(q_map)
            captured_ltps.update(l_map)
            return q_map, l_map

        initial_spot_open = self.state.open_spot
        spot_open = initial_spot_open
        winner, trig_px, trig_reason = evaluate_0930_trigger(
            self.state.watch_ce,
            self.state.watch_pe,
            _capture_quotes,
            self.config,
            spot_ltp=0.0,
            spot_open=spot_open,
            spot_ref=spot_ref,
        )
        spot_ltp = (
            _extract_last_price(captured_quotes, DEFAULT_180_SPECS.spot_symbol)
            or _extract_last_price(captured_ltps, DEFAULT_180_SPECS.spot_symbol)
        )
        if need_spot:
            spot_payload = _lookup_symbol_payload(captured_quotes, DEFAULT_180_SPECS.spot_symbol)
            resolved_open = 0.0
            if isinstance(spot_payload, dict):
                ohlc = spot_payload.get("ohlc")
                if isinstance(ohlc, dict):
                    resolved_open = _safe_float(ohlc.get("open"), 0.0)
            used_fallback = False
            if resolved_open <= 0.0 and initial_spot_open <= 0.0:
                spot_ltp_fb, resolved_open = self._fetch_spot_ltp_and_open(cached_open=spot_open)
                spot_ltp = spot_ltp or spot_ltp_fb
                used_fallback = True
            if resolved_open > 0.0:
                spot_open = resolved_open
            if used_fallback and spot_open > 0.0:
                winner, trig_px, trig_reason = evaluate_0930_trigger(
                    self.state.watch_ce,
                    self.state.watch_pe,
                    lambda _s: (captured_quotes, captured_ltps),
                    self.config,
                    spot_ltp=spot_ltp,
                    spot_open=spot_open,
                    spot_ref=spot_ref,
                )
            open_updated = spot_open > 0.0 and self.state.open_spot <= 0.0
            if open_updated:
                self.state.open_spot = spot_open
            sample_updated = self._record_spot_sample(now_ist, spot_ltp)
            if open_updated or sample_updated:
                self._save_state()
        if winner is None:
            self._log_skip_gate(today, "NO_TRIGGER", trig_reason)
            return {"action": "NO_TRIGGER", "reason": trig_reason, "status": "WATCHING"}

        t_bid, t_ask, t_ltp, _ = extract_leg_quote(
            _lookup_symbol_payload(captured_quotes, winner.symbol),
            _lookup_symbol_payload(captured_ltps, winner.symbol),
        )
        valid_ask = _sanitize_ask(t_ask, t_ltp)
        t_mid = 0.5 * (t_bid + valid_ask) if (t_bid > 0.0 and valid_ask >= t_bid) else 0.0
        t_spread = ((valid_ask - t_bid) / t_mid) if t_mid > 0.0 else 0.0

        opp_cand = self.state.watch_pe if winner.side == "CE" else self.state.watch_ce
        opp_trig_px = 0.0
        if opp_cand is not None:
            o_bid, o_ask, o_ltp, _ = extract_leg_quote(
                _lookup_symbol_payload(captured_quotes, opp_cand.symbol),
                _lookup_symbol_payload(captured_ltps, opp_cand.symbol),
            )
            opp_trig_px = select_buy_ref_price(o_bid, o_ask, o_ltp)

        pos = Long180Position(
            symbol=winner.symbol,
            opt_type=winner.side,
            strike=winner.strike,
            expiry=winner.expiry,
            lots=self.config.lots,
            lot_size=winner.lot_size,
            tick_size=winner.tick_size,
            target_qty=self.config.lots * winner.lot_size,
            filled_qty=0,
            entry_price=0.0,
            sl_price=round(trig_px - self.config.sl_points, 2),
            tp_price=round(trig_px + self.config.tp_points, 2),
            watch_price=winner.watch_price,
            trigger_price=trig_px,
            product=self.config.product,
            last_bid=t_bid,
            last_ltp=t_ltp or trig_px,
            extra={
                "entry_bid": t_bid,
                "entry_ask": valid_ask,
                "entry_ltp": t_ltp,
                "entry_spread_pct": round(t_spread, 6),
                "entry_spot": spot_ltp,
                "open_spot": spot_open,
                "spot_3m_ref": spot_ref,
                "opp_watch_price": opp_cand.watch_price if opp_cand is not None else 0.0,
                "opp_trigger_price": opp_trig_px,
            },
        )
        self.state.triggered_date = today_iso
        outcome = self._call_kite(
            "enter_long",
            lambda: self.executor.enter_long(pos, trig_px, reason="NIFTY180_ENTRY", state=self.state),
        )
        if outcome.unresolved:
            self._notify_unresolved_once("ENTRY", pos, outcome.message)
            return {
                "action": "ENTRY_UNRESOLVED",
                "symbol": pos.symbol,
                "detail": outcome.message,
                "status": self.state.status,
            }

        self._last_unresolved_alert = None
        if outcome.success and self.state.status == "OPEN":
            pos.observed_high = pos.entry_price
            pos.observed_low = pos.entry_price
            self._send_entry_alerts(pos)
            return {
                "action": "ENTERED",
                "symbol": pos.symbol,
                "opt_type": pos.opt_type,
                "qty": pos.filled_qty,
                "entry_price": pos.entry_price,
                "sl_price": pos.sl_price,
                "tp_price": pos.tp_price,
                "status": "OPEN",
            }

        self.state.status = "COMPLETED"
        self.state.extra["skip_reason"] = outcome.message
        self._save_state()
        msg_low = outcome.message.lower()
        if "rejected" in msg_low or "error" in msg_low:
            self._notify(format_nifty_180_error(f"Entry aborted ({pos.symbol}): {outcome.message}"))
        return {
            "action": "ENTRY_ABORTED",
            "symbol": pos.symbol,
            "reason": outcome.message,
            "status": "COMPLETED",
        }

    def _execute_exit(
        self,
        pos: Long180Position,
        exit_bid: float,
        exit_reason: str,
        now_ist: datetime,
    ) -> Dict[str, Any]:
        bid_for_exit = exit_bid if exit_bid > 0.0 else (pos.last_bid or pos.last_ltp or pos.entry_price)
        outcome = self._call_kite(
            "exit_long",
            lambda: self.executor.exit_long(
                pos,
                bid_for_exit,
                exit_reason,
                kite=self._live_kite(),
                state=self.state,
            ),
        )
        if outcome.status == "ALREADY_FLAT":
            self._last_unresolved_alert = None
            self._last_urgent_exit_alert = None
            return self._record_already_flat(pos, pos.exit_reason or exit_reason, now_ist)

        if outcome.success and self.state.status == "COMPLETED":
            self._last_unresolved_alert = None
            self._last_urgent_exit_alert = None
            final_reason = pos.exit_reason or exit_reason
            net_pnl = self._record_closed_trade(pos, final_reason, now_ist)
            return {
                "action": "EXITED",
                "symbol": pos.symbol,
                "reason": final_reason,
                "qty": pos.exit_filled_qty,
                "net_pnl": net_pnl,
                "status": "COMPLETED",
            }

        if outcome.unresolved:
            self._notify_unresolved_once("EXIT", pos, outcome.message)
            return {
                "action": "EXIT_UNRESOLVED",
                "symbol": pos.symbol,
                "reason": exit_reason,
                "detail": outcome.message,
                "status": self.state.status,
            }

        self._last_unresolved_alert = None
        if outcome.status == "PARTIAL":
            self._notify(
                format_nifty_180_partial(
                    self.config.mode,
                    "EXIT",
                    pos.symbol,
                    pos.exit_filled_qty,
                    pos.filled_qty,
                )
            )
            return {
                "action": "EXIT_PARTIAL",
                "symbol": pos.symbol,
                "reason": exit_reason,
                "filled_qty": pos.exit_filled_qty,
                "remaining_qty": pos.remaining_qty,
                "status": self.state.status,
            }

        if exit_reason in URGENT_EXIT_REASONS and outcome.status == "FAILED":
            retry_key = (pos.symbol, exit_reason, outcome.message)
            if self._last_urgent_exit_alert != retry_key:
                self._last_urgent_exit_alert = retry_key
                self._notify(format_nifty_180_error(f"Urgent {exit_reason} retry ({pos.symbol}): {outcome.message}"))

        return {
            "action": "EXIT_RETRY",
            "symbol": pos.symbol,
            "reason": exit_reason,
            "detail": outcome.message,
            "status": self.state.status,
        }

    def _monitor_open_position(self, pos: Long180Position, now_ist: datetime) -> Dict[str, Any]:
        today_iso = now_ist.date().isoformat()
        quotes_map: Dict[str, Any] = {}
        ltps_map: Dict[str, Any] = {}
        try:
            quotes_map, ltps_map = self._fetch_quotes_and_ltps([pos.symbol])
        except Exception as exc:
            if is_token_error(exc) or not (self.state.date and self.state.date < today_iso):
                raise
            logger.warning(
                "%s Quote fetch failed for prior-day %s (%s); continuing reconciliation with cached prices.",
                self._log_prefix(),
                pos.symbol,
                exc,
            )

        q_payload = _lookup_symbol_payload(quotes_map, pos.symbol)
        l_payload = _lookup_symbol_payload(ltps_map, pos.symbol)
        bid, ask, ltp, _ = extract_leg_quote(q_payload, l_payload)
        exit_bid = select_exit_bid_price(bid, ltp)

        valid_exit_ask = _sanitize_ask(ask, ltp)
        if bid > 0.0:
            pos.last_bid = bid
            pos.extra["exit_bid"] = bid
        pos.extra["exit_ask"] = valid_exit_ask
        if ltp > 0.0:
            pos.last_ltp = ltp
            pos.extra["exit_ltp"] = ltp
        if bid > 0.0 and valid_exit_ask >= bid:
            mid = 0.5 * (bid + valid_exit_ask)
            pos.extra["exit_spread_pct"] = round((valid_exit_ask - bid) / mid, 6) if mid > 0.0 else 0.0
        else:
            pos.extra["exit_spread_pct"] = 0.0
        if exit_bid > 0.0:
            obs_dict: Dict[str, Any] = {
                "entry_price": pos.entry_price,
                "observed_high": pos.observed_high if pos.observed_high > 0.0 else pos.entry_price,
                "observed_low": pos.observed_low if pos.observed_low > 0.0 else pos.entry_price,
            }
            observe_premium(obs_dict, exit_bid)
            pos.observed_high = float(obs_dict["observed_high"])
            pos.observed_low = float(obs_dict["observed_low"])

        still_open, rec_res = self._reconcile_live_positions(pos, now_ist)
        if not still_open and rec_res is not None:
            return rec_res

        if self._reconcile_empty_polls.get(pos.symbol, 0) > 0:
            self._save_state()
            return {
                "action": "HOLD",
                "symbol": pos.symbol,
                "reason": "RECONCILE_DEFER_EMPTY_NET",
                "status": "OPEN",
            }

        exit_reason = pos.pending_exit_reason
        if not exit_reason:
            if self.state.date and self.state.date < today_iso:
                exit_reason = "TIME_EXIT"
            else:
                exit_reason = evaluate_open_exit_reason(pos, exit_bid, now_ist, self.config)

        if not exit_reason:
            new_sl = evaluate_breakeven_sl(pos, exit_bid, self.config)
            if new_sl is not None:
                logger.info(
                    "%s Breakeven SL lock for %s: SL %.2f -> %.2f (bid=%.2f, entry=%.2f, +%.2f pts)",
                    self._log_prefix(),
                    pos.symbol,
                    pos.sl_price,
                    new_sl,
                    exit_bid,
                    pos.entry_price,
                    exit_bid - pos.entry_price,
                )
                pos.sl_price = new_sl
                pos.extra["be_locked"] = True
            self._save_state()
            return {
                "action": "HOLD",
                "symbol": pos.symbol,
                "bid": exit_bid,
                "sl_price": pos.sl_price,
                "tp_price": pos.tp_price,
                "status": "OPEN",
            }

        return self._execute_exit(pos, exit_bid, exit_reason, now_ist)

    def step(self) -> Dict[str, Any]:
        """Execute one synchronous lifecycle step (recovery, watch scan, trigger, or exit)."""
        now_ist = self._now_ist()
        now_naive = now_ist.replace(tzinfo=None)
        today = now_ist.date()
        today_iso = today.isoformat()

        is_open, mkt_reason = is_market_open(now_naive, ignore_holidays=self.config.ignore_holidays)
        if not is_open:
            logger.debug("%s Skipping tick: %s", self._log_prefix(), mkt_reason)
            return {"action": "MARKET_CLOSED", "reason": mkt_reason, "status": self.state.status}

        self._maybe_rollover_day(today_iso)

        rec_res = self._recover_active_or_unresolved(now_ist)
        if rec_res is not None:
            return rec_res

        if self.state.status == "OPEN" and self.state.position is not None:
            return self._monitor_open_position(self.state.position, now_ist)

        if self.state.status in ("COMPLETED", "ABORTED", "SKIPPED_EVENT"):
            return {"action": self.state.status, "status": self.state.status}

        entry_dt = datetime.combine(today, self.config.entry_time)
        exit_dt = datetime.combine(today, self.config.exit_time)
        entry_deadline = min(exit_dt, entry_dt + timedelta(seconds=self.config.entry_grace_seconds))

        if self.state.status == "IDLE":
            if now_naive.time() < self.config.watch_time:
                return {"action": "WAIT_WATCH_TIME", "status": "IDLE"}
            if now_naive.time() >= self.config.entry_time:
                self.state.status = "COMPLETED"
                self.state.extra["skip_reason"] = "MISSED_WATCH_WINDOW"
                self._save_state()
                return {"action": "ENTRY_WINDOW_MISSED", "status": "COMPLETED"}
            ev_res = self._check_event_day_block(today)
            if ev_res is not None:
                return ev_res
            return self._scan_0925_watchlist(now_ist)

        if self.state.status == "WATCHING":
            if now_naive < entry_dt:
                ev_res = self._check_event_day_block(today)
                if ev_res is not None:
                    return ev_res
                if (
                    self.config.spot_momentum_minutes > 0
                    and now_naive >= entry_dt - timedelta(minutes=self.config.spot_momentum_minutes + 1)
                    and not self._has_recent_spot_sample(now_ist)
                ):
                    try:
                        cur_spot = self._fetch_symbol_ltp(DEFAULT_180_SPECS.spot_symbol, "spot momentum sample")
                    except Exception as exc:
                        if is_token_error(exc):
                            raise
                        logger.debug("%s Pre-entry spot momentum sample failed (%s)", self._log_prefix(), exc)
                    else:
                        if self._record_spot_sample(now_ist, cur_spot):
                            self._save_state()
                return {"action": "WAIT_ENTRY_TIME", "status": "WATCHING"}
            if now_naive >= entry_deadline:
                self.state.status = "COMPLETED"
                self.state.extra["skip_reason"] = "ENTRY_WINDOW_MISSED"
                self._save_state()
                return {"action": "ENTRY_WINDOW_MISSED", "status": "COMPLETED"}
            return self._evaluate_0930_entry(now_ist)

        return {"action": self.state.status, "status": self.state.status}

    def run_once(self) -> Dict[str, Any]:
        """Execute a single desk step (alias of ``step()``)."""
        return self.step()

    def run_forever(self, max_cycles: Optional[int] = None) -> None:
        """Run continuous polling loop, refreshing tokens and alerting on unexpected errors."""
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            cycles += 1
            try:
                self.step()
            except Exception as exc:
                if is_token_error(exc):
                    logger.warning("%s Token error escaped cycle; refreshing session: %s", self._log_prefix(), exc)
                    try:
                        refreshed = self.session_refresher(self.kite)
                        self._apply_refreshed_kite(refreshed)
                    except Exception as ref_err:
                        logger.error("%s Session refresh failed: %s", self._log_prefix(), ref_err)
                        self._notify(format_nifty_180_error(f"Session refresh failed: {ref_err}"))
                else:
                    logger.exception("%s Cycle error: %s", self._log_prefix(), exc)
                    self._notify(format_nifty_180_error(str(exc)))
            if max_cycles is not None and cycles >= max_cycles:
                break
            self.sleep_fn(float(self.config.poll_seconds))
