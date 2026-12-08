"""Multi-stock intraday 09:20-09:30 ORB 4-ITM option buying execution and reconciliation engine."""

from __future__ import annotations

import logging
import time as py_time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import pandas as pd

from kite.client import ensure_kite_session, is_token_error
from stock_orb_buyer_desk.execution import (
    StepParams,
    adopt_broker_long,
    apply_pre_exit_reconciliation,
    cancel_unconfirmed_pending_order,
    compute_desk_status,
    enter_long_position,
    execute_exit_sell_legs,
    fetch_ltp_batch,
    latest_completed_bar_dt,
    reconcile_live_positions,
    record_premium_observation,
    recover_exit_slice_fills,
    reset_position_to_idle,
    resolve_pending_exit_order,
    verify_order_fill,
)
from stock_orb_buyer_desk.formatter import (
    format_stock_orb_entry_failed,
    format_stock_orb_entry_unresolved,
    format_stock_orb_skipped_event,
)
from stock_orb_buyer_desk.models import (
    StockOrbConfig,
    StockOrbDeskState,
    StockPositionState,
    StockUniverseEntry,
    UniverseSnapshot,
)
from stock_orb_buyer_desk.ports import StockOrderPort, UniverseRepository
from stock_orb_buyer_desk.screener import DEFAULT_UNIVERSE_FILE, HighBetaScreener
from stock_orb_buyer_desk.signals import (
    evaluate_stock_orb_signal,
    extract_opening_range,
    to_ist_naive,
)
from strategy.broker_utils import reconcile_pre_exit_long
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.holidays import is_market_open
from strategy.protocols import SessionRefresher, set_order_lot_size
from strategy.specs import DEFAULT_RECONCILE_INTERVAL_SEC
from strategy.state_store import JsonStateStore

logger = logging.getLogger("stock_orb_buyer_desk.engine")

_HISTORICAL_LOOKBACK_DAYS = 12


class NotifierPort(Protocol):
    """Minimal notification port matching TelegramNotifier."""

    def send_message(self, message: str) -> Any:
        """Deliver an alert message."""
        ...


def _now_ist_naive() -> datetime:
    """Return current time as naive IST without passing args to datetime.now (test-mock friendly)."""
    raw = datetime.now()
    return to_ist_naive(raw) if raw.tzinfo is not None else raw


class StockOrbBuyerDesk:
    """Multi-stock intraday 09:20-09:30 ORB 4-ITM long option desk orchestrator."""

    def __init__(
        self,
        order_manager: StockOrderPort,
        config: Optional[StockOrbConfig] = None,
        screener: Optional[UniverseRepository] = None,
        universe_file: Path | str = DEFAULT_UNIVERSE_FILE,
        state_file: Optional[Path | str] = None,
        notifier: Optional[NotifierPort] = None,
        event_file: Optional[Path | str] = None,
        session_refresher: Optional[SessionRefresher] = None,
        request_delay_sec: float = 0.35,
    ) -> None:
        self.order_manager = order_manager
        self.mode = order_manager.mode.upper()
        self.config = config or StockOrbConfig()
        self.notifier = notifier
        self.session_refresher = session_refresher
        self.request_delay_sec = max(0.0, float(request_delay_sec))
        self.universe_file = Path(universe_file)
        self.screener: UniverseRepository = screener or HighBetaScreener(
            config=self.config, universe_file=self.universe_file, request_delay_sec=self.request_delay_sec,
        )

        default_name = (
            "stock_orb_buyer_paper_state.json"
            if self.mode == "PAPER"
            else "stock_orb_buyer_state.json"
        )
        self.state_file = Path(state_file) if state_file is not None else (Path("data") / default_name)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._store = JsonStateStore(self.state_file, enable_fallback=True)
        self.event_file = Path(event_file) if event_file is not None else DEFAULT_EVENT_FILE
        self.state: StockOrbDeskState = self._load_or_init_state()

        self._last_checked_bar_start: Optional[datetime] = None
        self._last_reconcile_ts: float = 0.0
        self._last_state_save_ts: float = 0.0
        self._last_hist_call_ts: float = 0.0
        self._universe: Optional[UniverseSnapshot] = None
        self._warned_missing_range_keys: set[Tuple[str, date]] = set()

    def _load_or_init_state(self) -> StockOrbDeskState:
        today_str = _now_ist_naive().strftime("%Y-%m-%d")
        data = self._store.load()
        if (
            isinstance(data, dict)
            and data.get("date") == today_str
            and str(data.get("mode") or self.mode).upper() == self.mode
        ):
            try:
                return StockOrbDeskState.from_dict(data)
            except (TypeError, ValueError, KeyError) as exc:
                logger.warning("Ignoring corrupt desk state at %s: %s", self.state_file, exc)
        return StockOrbDeskState.empty(today_str, self.mode)

    def save_state(self) -> None:
        """Persist current multi-stock desk state atomically to disk."""
        store = getattr(self, "_store", None) or JsonStateStore(self.state_file, enable_fallback=True)
        store.save(self.state.to_dict())
        self._last_state_save_ts = py_time.time()

    def _notify(self, msg: str) -> None:
        if not self.notifier:
            return
        try:
            self.notifier.send_message(msg)
        except Exception as exc:
            logger.warning("Telegram notification failed: %s", exc)

    def _refresh_kite_session(self, kite: Any) -> Any:
        refresher = getattr(self, "session_refresher", None) or ensure_kite_session
        new_kite = refresher(kite)
        if hasattr(self.order_manager, "kite") and self.mode == "LIVE":
            self.order_manager.kite = new_kite
        return new_kite

    def _fetch_ltp_batch(self, kite: Any, symbols: Sequence[str]) -> Dict[str, float]:
        return fetch_ltp_batch(kite, symbols)

    def _fetch_ltp(self, kite: Any, symbol: str) -> float:
        return self._fetch_ltp_batch(kite, [symbol]).get(symbol, 0.0)

    def _verify_order_fill(
        self,
        order_id: str,
        fallback_price: float,
        expected_qty: int = 0,
        timeout_sec: int = 15,
    ) -> Tuple[bool, int, float, str]:
        return verify_order_fill(
            self.order_manager, self.mode, order_id, fallback_price,
            expected_qty=expected_qty, timeout_sec=timeout_sec,
            time_fn=py_time.time, sleep_fn=py_time.sleep,
        )

    def _adopt_broker_long(
        self,
        kite: Any,
        pos: StockPositionState,
        target_pct: float,
        sl_pct: float,
    ) -> int:
        return adopt_broker_long(kite, self.mode, pos, target_pct, sl_pct)

    def _recover_pending_entries(self, kite: Any, params: StepParams) -> None:
        for pos in self.state.positions.values():
            if pos.status != "ENTRY_PENDING":
                continue
            symbol = pos.symbol or pos.pending_symbol or pos.stock
            if self.mode == "LIVE" and pos.pending_order_id:
                if not cancel_unconfirmed_pending_order(self.order_manager, pos.pending_order_id):
                    self._notify(format_stock_orb_entry_unresolved(self.mode, symbol, "Pending order cancel failed"))
                    continue
            adopted = self._adopt_broker_long(kite, pos, params.target_pct, params.sl_pct)
            if adopted < 0:
                self._notify(format_stock_orb_entry_unresolved(self.mode, symbol, "Broker positions unreadable"))
                continue
            if adopted > 0:
                self.save_state()
                continue
            reset_position_to_idle(pos)
            self.save_state()
            self._notify(format_stock_orb_entry_failed(self.mode, symbol, "Recovered flat at broker"))

    def _recover_exit_slice_fills(
        self,
        kite: Any,
        symbol: str,
        initial_open_qty: int,
        order_ids: List[str],
        fallback_ltp: float,
    ) -> Tuple[int, float]:
        return recover_exit_slice_fills(
            kite, self.mode, symbol, initial_open_qty, order_ids, fallback_ltp,
            verify_fn=self._verify_order_fill,
        )

    def reconcile_positions(self, kite: Any, now_dt: Optional[datetime] = None) -> bool:
        """Query kite.positions() once every 60s and close any LIVE positions already flat at broker."""
        if self.mode != "LIVE" or not any(pos.status == "OPEN" for pos in self.state.positions.values()):
            return True
        now_ts = py_time.time()
        if (now_ts - self._last_reconcile_ts) < DEFAULT_RECONCILE_INTERVAL_SEC:
            return True
        self._last_reconcile_ts = now_ts
        ref_dt = to_ist_naive(now_dt) if now_dt else _now_ist_naive()
        return reconcile_live_positions(
            kite, self.state, self.state_file.parent, self.mode, ref_dt,
            save_fn=self.save_state, notify_fn=self._notify,
        )

    def enter_position(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        stock: StockUniverseEntry | str,
        signal: Dict[str, Any],
        lots: Optional[int] = None,
        target_pct: Optional[float] = None,
        sl_pct: Optional[float] = None,
        skip_0_1_dte: Optional[bool] = None,
        order_type: Optional[str] = None,
        limit_buffer_pct: Optional[float] = None,
        now_dt: Optional[datetime] = None,
    ) -> bool:
        """Resolve 4-ITM contract, persist ENTRY_PENDING, buy option, and confirm fill."""
        stock_sym = stock.symbol if isinstance(stock, StockUniverseEntry) else str(stock).strip().upper()
        return enter_long_position(
            kite, self.order_manager, self.state, self.mode, instruments, stock_sym, signal,
            eff_lots=max(1, int(lots if lots is not None else self.config.lots)),
            eff_target=float(target_pct if target_pct is not None else self.config.target_pct),
            eff_sl=float(sl_pct if sl_pct is not None else self.config.sl_pct),
            eff_skip_dte=bool(self.config.skip_0_1_dte if skip_0_1_dte is None else skip_0_1_dte),
            eff_ot=str(order_type if order_type is not None else self.config.order_type).upper(),
            eff_buf=float(limit_buffer_pct if limit_buffer_pct is not None else self.config.limit_buffer_pct),
            ref_dt=to_ist_naive(now_dt) if now_dt else _now_ist_naive(),
            verify_fn=self._verify_order_fill, adopt_fn=self._adopt_broker_long,
            save_fn=self.save_state, notify_fn=self._notify,
        )

    def exit_position(
        self,
        kite: Any,
        stock: StockPositionState | str,
        reason: str,
        order_type: str = "MARKET",
        limit_buffer_pct: Optional[float] = None,
        now_dt: Optional[datetime] = None,
        *,
        ltp_hint: Optional[float] = None,
    ) -> bool:
        """Exit an open long option position with pre-exit broker reconciliation and LIMIT->MARKET escalation."""
        pos = stock if isinstance(stock, StockPositionState) else self.state.positions.get(str(stock).strip().upper())
        if pos is None or pos.status != "OPEN":
            return False

        ref_dt = to_ist_naive(now_dt) if now_dt else _now_ist_naive()
        symbol, qty, entry_px = str(pos.symbol or ""), int(pos.quantity or 0), float(pos.entry_price or 0.0)
        if not symbol or qty <= 0:
            return False

        eff_buf = float(limit_buffer_pct if limit_buffer_pct is not None else self.config.limit_buffer_pct)
        if pos.lot_size > 0:
            set_order_lot_size(self.order_manager, pos.lot_size)

        fallback_px = float(ltp_hint if (ltp_hint is not None and ltp_hint > 0) else (pos.current_ltp or entry_px))
        if not resolve_pending_exit_order(
            self.order_manager, self.state, self.state_file.parent, self.mode, pos,
            symbol, entry_px, fallback_px, reason, ref_dt,
            save_fn=self.save_state, notify_fn=self._notify,
        ):
            return False
        if pos.status == "CLOSED" or int(pos.quantity or 0) <= 0:
            return True
        qty = int(pos.quantity)

        already_flat, effective_qty = reconcile_pre_exit_long(
            kite if self.mode == "LIVE" else None, symbol, qty, label=f"STOCK-ORB-{self.mode}",
        )
        if apply_pre_exit_reconciliation(
            self.state, self.state_file.parent, self.mode, pos, symbol, qty,
            already_flat, effective_qty, entry_px, ltp_hint, reason, ref_dt,
            save_fn=self.save_state, notify_fn=self._notify,
        ):
            return True

        fresh_ltp = ltp_hint if (ltp_hint is not None and ltp_hint > 0) else self._fetch_ltp(kite, symbol)
        exit_ref_px = fresh_ltp if fresh_ltp > 0 else (pos.current_ltp if pos.current_ltp > 0 else entry_px)
        return execute_exit_sell_legs(
            kite, self.order_manager, self.state, self.state_file.parent, self.mode, pos,
            symbol, effective_qty, entry_px, exit_ref_px, reason, order_type, eff_buf, ref_dt,
            verify_fn=self._verify_order_fill, recover_fn=self._recover_exit_slice_fills,
            save_fn=self.save_state, notify_fn=self._notify,
        )

    def _exit_all_open(
        self,
        kite: Any,
        open_positions: Sequence[StockPositionState],
        quotes: Dict[str, float],
        reason: str,
        limit_buffer_pct: float,
        now_dt: datetime,
    ) -> None:
        for pos in open_positions:
            if pos.status != "OPEN":
                continue
            if pos.exit_pending_reason != reason:
                pos.exit_pending_reason = reason
                self.save_state()
            self.exit_position(
                kite, pos, reason, order_type="MARKET", limit_buffer_pct=limit_buffer_pct,
                now_dt=now_dt, ltp_hint=quotes.get(pos.symbol or ""),
            )

    def _monitor_open_positions(self, kite: Any, now_dt: datetime, params: StepParams) -> None:
        self.reconcile_positions(kite, now_dt=now_dt)
        open_positions = [pos for pos in self.state.positions.values() if pos.status == "OPEN"]
        if not open_positions:
            return

        quotes = self._fetch_ltp_batch(kite, [pos.symbol or "" for pos in open_positions])
        unrealized_pnl, any_quote_ok = 0.0, False
        for pos in open_positions:
            quoted = quotes.get(pos.symbol or "")
            if quoted is not None and quoted > 0:
                any_quote_ok = True
                pos.current_ltp = quoted
                record_premium_observation(pos, quoted)
                unrealized_pnl += (quoted - pos.entry_price) * pos.quantity
            elif pos.current_ltp <= 0:
                pos.current_ltp = pos.entry_price

        if now_dt.time() >= params.exit_cutoff_time:
            self._exit_all_open(kite, open_positions, quotes, "EOD_CUTOFF", params.limit_buffer_pct, now_dt)
            return

        total_pnl = self.state.realized_pnl + unrealized_pnl
        if (
            params.max_loss_rs > 0
            and (any_quote_ok or self.state.realized_pnl <= -abs(params.max_loss_rs))
            and total_pnl <= -abs(params.max_loss_rs)
        ):
            self.state.halted_for_day = True
            self.state.halt_reason = "MAX_LOSS_CAP"
            self.save_state()
            self._exit_all_open(kite, open_positions, quotes, "MAX_LOSS_CAP", params.limit_buffer_pct, now_dt)
            return

        any_exited = False
        for pos in open_positions:
            quoted = quotes.get(pos.symbol or "")
            quote_ok = quoted is not None and quoted > 0
            cur_ltp = quoted if (quoted is not None and quoted > 0) else pos.current_ltp
            reason, exit_ot = "", params.order_type
            if pos.exit_pending_reason:
                reason = pos.exit_pending_reason
                exit_ot = "MARKET" if reason in ("SL_10_PCT", "EOD_CUTOFF", "MAX_LOSS_CAP") else params.order_type
            elif quote_ok and pos.target_price > 0 and cur_ltp >= pos.target_price:
                reason, exit_ot = "TARGET_50_PCT", params.order_type
            elif quote_ok and pos.sl_price > 0 and cur_ltp <= pos.sl_price:
                reason, exit_ot = "SL_10_PCT", "MARKET"

            if reason:
                if pos.exit_pending_reason != reason:
                    pos.exit_pending_reason = reason
                    self.save_state()
                self.exit_position(
                    kite, pos, reason, order_type=exit_ot, limit_buffer_pct=params.limit_buffer_pct,
                    now_dt=now_dt, ltp_hint=quoted,
                )
                any_exited = True

        if not any_exited and (py_time.time() - self._last_state_save_ts) >= 30.0:
            self.save_state()

    def _active_slot_count(self) -> int:
        return sum(1 for pos in self.state.positions.values() if pos.status in ("OPEN", "ENTRY_PENDING"))

    def _resolve_universe(
        self,
        kite: Any,
        instruments: Optional[List[Dict[str, Any]]],
        nse_instruments: Optional[List[Dict[str, Any]]],
        universe: Optional[UniverseSnapshot],
        now_dt: datetime,
    ) -> Optional[UniverseSnapshot]:
        if universe is not None:
            self._universe = universe
            return universe
        if self._universe is not None:
            return self._universe
        try:
            snap = self.screener.load_or_refresh(
                kite, nfo_instruments=instruments, nse_instruments=nse_instruments, now_dt=now_dt,
            )
            self._universe = snap
            return snap
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("Failed to resolve stock universe: %s", exc)
            return None

    def _pace_historical_request(self) -> None:
        if self.request_delay_sec <= 0:
            return
        if self._last_hist_call_ts > 0:
            remaining = self.request_delay_sec - (py_time.monotonic() - self._last_hist_call_ts)
            if remaining > 0:
                py_time.sleep(remaining)
        self._last_hist_call_ts = py_time.monotonic()

    def _fetch_stock_5m_bars(self, kite: Any, nse_token: int, now_dt: datetime) -> pd.DataFrame:
        self._pace_historical_request()
        rows = kite.historical_data(nse_token, now_dt - timedelta(days=_HISTORICAL_LOOKBACK_DAYS), now_dt, "5minute")
        return pd.DataFrame(rows)

    def _check_event_day_gate(self, now_dt: datetime, params: StepParams) -> bool:
        if not params.skip_event_days:
            return False
        if self.state.skipped_event:
            return True
        event_name = event_day_name(now_dt.date(), extra_file=self.event_file)
        if not event_name:
            return False
        self._notify(format_stock_orb_skipped_event(event_name))
        self.state.skipped_event = event_name
        self.save_state()
        return True

    def _evaluate_candidate_bar(
        self,
        kite: Any,
        entry: StockUniverseEntry,
        pos: Optional[StockPositionState],
        now_dt: datetime,
        cur_bar_start: datetime,
        expected_prev_bar: datetime,
        wait_for_bar_window: bool,
        params: StepParams,
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        if entry.nse_token is None:
            logger.warning("Skipping %s: missing nse_token in universe.", entry.symbol)
            return None, False
        try:
            bars_df = self._fetch_stock_5m_bars(kite, entry.nse_token, now_dt)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("Skipping %s bar fetch due to error: %s", entry.symbol, exc)
            return None, False
        if bars_df.empty:
            return None, False

        bounds = extract_opening_range(bars_df, now_dt.date(), now_dt)
        if bounds is not None and pos is not None:
            pos.range_high, pos.range_low = bounds
        elif bounds is None and now_dt.time() >= time(9, 35):
            warn_key = (entry.symbol, now_dt.date())
            if warn_key not in self._warned_missing_range_keys:
                self._warned_missing_range_keys.add(warn_key)
                logger.warning("[%s] Completed 09:20-09:30 range bars missing for %s on %s.", self.mode, entry.symbol, now_dt.date())

        if wait_for_bar_window:
            latest_dt = latest_completed_bar_dt(bars_df, cur_bar_start)
            if latest_dt is None or latest_dt < expected_prev_bar:
                return None, True

        signal = evaluate_stock_orb_signal(
            bars_df, target_date=now_dt.date(), entry_cutoff_time=params.entry_cutoff_time,
            use_trend_filters=params.use_trend_filters, min_adx=params.min_adx,
            use_rsi_filter=params.use_rsi_filter, now_dt=now_dt, candle_buffer_sec=params.candle_buffer_sec,
        )
        return signal, False

    def _scan_for_entries(
        self,
        kite: Any,
        instruments: Optional[List[Dict[str, Any]]],
        nse_instruments: Optional[List[Dict[str, Any]]],
        universe: Optional[UniverseSnapshot],
        now_dt: datetime,
        params: StepParams,
    ) -> None:
        if self._check_event_day_gate(now_dt, params):
            return
        now_t = now_dt.time()
        if now_t < time(9, 30) or now_t >= params.entry_cutoff_time or now_t >= params.exit_cutoff_time:
            return
        if params.max_loss_rs > 0 and self.state.realized_pnl <= -abs(params.max_loss_rs) and not self.state.halted_for_day:
            self.state.halted_for_day = True
            self.state.halt_reason = self.state.halt_reason or "MAX_LOSS_CAP"
            self.save_state()
            return
        if self.state.halted_for_day or self._active_slot_count() >= params.max_concurrent:
            return

        cur_bar_start = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0)
        elapsed_in_bar = (now_dt - cur_bar_start).total_seconds()
        if params.candle_buffer_sec > 0 and elapsed_in_bar < params.candle_buffer_sec:
            return
        if self._last_checked_bar_start == cur_bar_start:
            return

        snapshot = self._resolve_universe(kite, instruments, nse_instruments, universe, now_dt)
        if snapshot is None or not snapshot.stocks:
            return

        expected_prev_bar = cur_bar_start - timedelta(minutes=5)
        wait_for_bar_window = elapsed_in_bar < max(params.candle_buffer_sec, 20)
        any_delayed = False
        active_instruments = instruments

        for entry in snapshot.stocks:
            if self._active_slot_count() >= params.max_concurrent:
                break
            pos = self.state.positions.get(entry.symbol)
            if pos is not None and (pos.status != "IDLE" or pos.trades_today >= 1):
                continue
            signal, delayed = self._evaluate_candidate_bar(
                kite, entry, pos, now_dt, cur_bar_start, expected_prev_bar, wait_for_bar_window, params,
            )
            any_delayed = any_delayed or delayed
            if signal:
                if active_instruments is None:
                    active_instruments = kite.instruments("NFO")
                self.enter_position(
                    kite=kite, instruments=active_instruments, stock=entry, signal=signal,
                    lots=params.lots, target_pct=params.target_pct, sl_pct=params.sl_pct,
                    skip_0_1_dte=params.skip_0_1_dte, order_type=params.order_type,
                    limit_buffer_pct=params.limit_buffer_pct, now_dt=now_dt,
                )

        if not any_delayed or not wait_for_bar_window:
            self._last_checked_bar_start = cur_bar_start

    def step(
        self,
        kite: Any,
        instruments: Optional[List[Dict[str, Any]]] = None,
        universe: Optional[UniverseSnapshot] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        lots: Optional[int] = None,
        max_concurrent: Optional[int] = None,
        target_pct: Optional[float] = None,
        sl_pct: Optional[float] = None,
        skip_0_1_dte: Optional[bool] = None,
        max_loss_rs: Optional[float] = None,
        entry_cutoff_time: Optional[time] = None,
        exit_cutoff_time: Optional[time] = None,
        use_trend_filters: Optional[bool] = None,
        min_adx: Optional[float] = None,
        use_rsi_filter: Optional[bool] = None,
        order_type: Optional[str] = None,
        limit_buffer_pct: Optional[float] = None,
        candle_buffer_sec: Optional[int] = None,
        skip_event_days: Optional[bool] = None,
        now_dt: Optional[datetime] = None,
    ) -> str:
        """Execute one recovery, monitoring, and 5m entry-scanning cycle."""
        naive_now = to_ist_naive(now_dt) if now_dt else _now_ist_naive()
        if not self.state.date:
            self.state.date = naive_now.strftime("%Y-%m-%d")

        params = StepParams.from_config(
            self.config,
            lots=lots, max_concurrent=max_concurrent, target_pct=target_pct, sl_pct=sl_pct,
            skip_0_1_dte=skip_0_1_dte, max_loss_rs=max_loss_rs, entry_cutoff_time=entry_cutoff_time,
            exit_cutoff_time=exit_cutoff_time, use_trend_filters=use_trend_filters, min_adx=min_adx,
            use_rsi_filter=use_rsi_filter, order_type=order_type, limit_buffer_pct=limit_buffer_pct,
            candle_buffer_sec=candle_buffer_sec, skip_event_days=skip_event_days,
        )
        self._recover_pending_entries(kite, params)
        self._monitor_open_positions(kite, naive_now, params)
        self._scan_for_entries(kite, instruments, nse_instruments, universe, naive_now, params)
        return compute_desk_status(self.state, self._universe, naive_now.time(), params.exit_cutoff_time)

    def run_loop(
        self,
        kite: Any,
        instruments: Optional[List[Dict[str, Any]]] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        poll_seconds: int = 5,
        ignore_holidays: bool = False,
        **step_kwargs: Any,
    ) -> None:
        """Run continuous market-hours polling loop with daily rollover and token recovery."""
        logger.info("Starting StockOrbBuyerDesk [%s] loop (poll=%ds)", self.mode, poll_seconds)
        caller_instruments, caller_nse = instruments, nse_instruments
        active_instruments, active_nse = instruments, nse_instruments

        while True:
            try:
                now_dt = _now_ist_naive()
                market_open, _ = is_market_open(now_dt, ignore_holidays=ignore_holidays)
                if not market_open:
                    py_time.sleep(60)
                    continue

                today_str = now_dt.strftime("%Y-%m-%d")
                if self.state.date != today_str:
                    self.state = StockOrbDeskState.empty(today_str, self.mode)
                    self._last_checked_bar_start = None
                    self._last_reconcile_ts = 0.0
                    self._universe = None
                    self._warned_missing_range_keys.clear()
                    self.save_state()
                    if caller_instruments is None:
                        active_instruments = None
                    if caller_nse is None:
                        active_nse = None

                if active_instruments is None:
                    try:
                        active_instruments = kite.instruments("NFO")
                    except Exception as exc:
                        if is_token_error(exc):
                            kite = self._refresh_kite_session(kite)
                            active_instruments = kite.instruments("NFO")
                        else:
                            logger.error("Failed to fetch NFO instruments: %s", exc)
                            py_time.sleep(poll_seconds)
                            continue

                status = self.step(
                    kite, instruments=active_instruments, nse_instruments=active_nse, now_dt=now_dt, **step_kwargs,
                )
                if status in ("CLOSED", "SKIPPED_EVENT_DAY", "HALTED"):
                    py_time.sleep(60)
                    continue
                py_time.sleep(poll_seconds)
            except KeyboardInterrupt:
                logger.info("Interrupted by user.")
                break
            except Exception as exc:
                if is_token_error(exc):
                    try:
                        kite = self._refresh_kite_session(kite)
                        logger.info("Refreshed Kite session after token error; continuing.")
                    except Exception as refresh_err:
                        logger.error("Kite session refresh failed: %s", refresh_err)
                        raise
                else:
                    logger.exception("Error in Stock ORB Buyer step: %s", exc)
                py_time.sleep(poll_seconds)
