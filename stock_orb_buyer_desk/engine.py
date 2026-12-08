"""Multi-stock intraday 09:20-09:30 ORB 4-ITM option buying execution and reconciliation engine."""

from __future__ import annotations

import logging
import time as py_time
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from kite.client import ensure_kite_session, is_token_error
from stock_orb_buyer_desk.contracts import OptionContractSpec, resolve_4itm_option_contract
from stock_orb_buyer_desk.formatter import (
    format_stock_orb_already_flat,
    format_stock_orb_broker_reconciled,
    format_stock_orb_entry,
    format_stock_orb_entry_failed,
    format_stock_orb_entry_unresolved,
    format_stock_orb_exit,
    format_stock_orb_partial_exit,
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
from strategy.broker_utils import get_broker_net_long, reconcile_pre_exit_long, strip_exchange_prefix
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.holidays import is_market_open
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from strategy.protocols import SessionRefresher, set_order_lot_size
from strategy.specs import DEFAULT_RECONCILE_INTERVAL_SEC
from strategy.state_store import JsonStateStore

logger = logging.getLogger("stock_orb_buyer_desk.engine")

_IST = ZoneInfo("Asia/Kolkata")
_DESK_LEDGER_NAME = "STOCK_ORB_OPTION_BUYER"
_HISTORICAL_LOOKBACK_DAYS = 12
_TERMINAL_ORDER_STATUSES = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})


class NotifierPort(Protocol):
    """Minimal notification port matching TelegramNotifier."""

    def send_message(self, message: str) -> Any:
        """Deliver an alert message."""
        ...


@dataclass(frozen=True)
class _StepParams:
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
    def from_config(cls, cfg: StockOrbConfig, **overrides: Any) -> _StepParams:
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


def _now_ist_naive() -> datetime:
    """Return current time as naive IST without passing args to datetime.now (test-mock friendly)."""
    raw = datetime.now()
    return to_ist_naive(raw) if raw.tzinfo is not None else raw


def _record_premium_observation(pos: StockPositionState, price: float) -> None:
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


def _latest_completed_bar_dt(bars_df: pd.DataFrame, cur_bar_start: datetime) -> Optional[datetime]:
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
            config=self.config,
            universe_file=self.universe_file,
            request_delay_sec=self.request_delay_sec,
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

    def _fetch_ltp(self, kite: Any, symbol: str) -> float:
        return self._fetch_ltp_batch(kite, [symbol]).get(symbol, 0.0)

    def _verify_order_fill(
        self,
        order_id: str,
        fallback_price: float,
        expected_qty: int = 0,
        timeout_sec: int = 15,
    ) -> Tuple[bool, int, float, str]:
        if self.mode == "PAPER" or not order_id or str(order_id).startswith("PAPER_"):
            st = self.order_manager.get_order_status(order_id) if order_id else {}
            raw_fq = st.get("filled_quantity")
            fq = int(raw_fq) if raw_fq is not None else expected_qty
            raw_ap = st.get("average_price")
            ap = float(raw_ap) if raw_ap is not None and float(raw_ap) > 0 else fallback_price
            return (fq > 0), fq, ap, "PAPER_OK"
        try:
            deadline = py_time.time() + max(0, timeout_sec)
            while True:
                st = self.order_manager.get_order_status(order_id)
                if not st:
                    return False, 0, fallback_price, "EMPTY_HISTORY"
                status = str(st.get("status", "")).upper()
                filled_qty = int(st.get("filled_quantity") or 0)
                avg_px = float(st.get("average_price") or 0.0)
                px = avg_px if avg_px > 0 else fallback_price
                if status == "COMPLETE":
                    return (filled_qty > 0), filled_qty, px, "COMPLETE"
                if status in ("REJECTED", "CANCELLED", "ERROR"):
                    return (filled_qty > 0), filled_qty, px, f"{status}: {st.get('status_message', '')}"
                if py_time.time() >= deadline:
                    break
                py_time.sleep(1)

            cancel_ok = True
            try:
                cancel_ok = bool(self.order_manager.cancel_order(order_id))
            except Exception as cancel_err:
                if is_token_error(cancel_err):
                    raise
                cancel_ok = False
                logger.warning("Cancel order %s on timeout failed: %s", order_id, cancel_err)
            st = self.order_manager.get_order_status(order_id)
            filled_qty = int(st.get("filled_quantity") or 0)
            avg_px = float(st.get("average_price") or 0.0)
            px = avg_px if avg_px > 0 else fallback_price
            msg = "TIMEOUT_PARTIAL" if filled_qty > 0 else ("TIMEOUT_CANCELLED" if cancel_ok else "TIMEOUT_CANCEL_FAILED")
            return (filled_qty > 0), filled_qty, px, msg
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("Order history check failed for %s: %s", order_id, exc)
            return False, 0, fallback_price, f"VERIFY_ERROR: {exc}"

    @staticmethod
    def _clear_pending_fields(pos: StockPositionState) -> None:
        pos.pending_order_id = None
        pos.pending_symbol = None
        pos.pending_direction = None
        pos.pending_opt_type = None
        pos.pending_quantity = 0

    @staticmethod
    def _reset_position_to_idle(pos: StockPositionState) -> None:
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
        StockOrbBuyerDesk._clear_pending_fields(pos)

    @staticmethod
    def _apply_open_fill(
        pos: StockPositionState,
        filled_qty: int,
        fill_px: float,
        target_pct: float,
        sl_pct: float,
    ) -> None:
        pos.status = "OPEN"
        pos.lots = max(1, filled_qty // max(1, pos.lot_size)) if pos.lot_size > 0 else max(1, pos.lots)
        pos.quantity = filled_qty
        pos.entry_price = fill_px
        pos.target_price = round(fill_px * (1.0 + target_pct), 2)
        pos.sl_price = round(fill_px * (1.0 - sl_pct), 2)
        pos.current_ltp = fill_px
        pos.peak_premium = fill_px
        pos.trough_premium = fill_px
        StockOrbBuyerDesk._clear_pending_fields(pos)

    def _cancel_unconfirmed_pending_order(self, order_id: str) -> bool:
        try:
            st = self.order_manager.get_order_status(order_id)
            status = str((st or {}).get("status", "")).upper()
            if status in _TERMINAL_ORDER_STATUSES:
                return True
            return bool(self.order_manager.cancel_order(order_id))
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("[STOCK-ORB-LIVE] Failed to cancel pending entry order %s: %s", order_id, exc)
            return False

    def _adopt_broker_long(
        self,
        kite: Any,
        pos: StockPositionState,
        target_pct: float,
        sl_pct: float,
    ) -> int:
        symbol = pos.symbol or pos.pending_symbol
        if self.mode != "LIVE" or not symbol:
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
            self._apply_open_fill(pos, long_qty, fill_px, target_pct, sl_pct)
        return long_qty

    def _recover_pending_entries(self, kite: Any, params: _StepParams) -> None:
        for pos in self.state.positions.values():
            if pos.status != "ENTRY_PENDING":
                continue
            symbol = pos.symbol or pos.pending_symbol or pos.stock
            if self.mode == "LIVE" and pos.pending_order_id:
                if not self._cancel_unconfirmed_pending_order(pos.pending_order_id):
                    self._notify(format_stock_orb_entry_unresolved(self.mode, symbol, "Pending order cancel failed"))
                    continue
            adopted = self._adopt_broker_long(kite, pos, params.target_pct, params.sl_pct)
            if adopted < 0:
                self._notify(format_stock_orb_entry_unresolved(self.mode, symbol, "Broker positions unreadable"))
                continue
            if adopted > 0:
                self.save_state()
                continue
            self._reset_position_to_idle(pos)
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
        filled_qty = 0
        weighted_px = 0.0
        for oid in order_ids:
            if not oid:
                continue
            ok, q, px, _ = self._verify_order_fill(str(oid), fallback_price=fallback_ltp, expected_qty=0, timeout_sec=5)
            if ok and q > 0:
                weighted_px += px * q
                filled_qty += q
        if self.mode == "LIVE":
            try:
                remaining_long, _ = get_broker_net_long(kite, symbol)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                remaining_long = max(0, initial_open_qty - filled_qty)
            confirmed_closed = max(0, initial_open_qty - remaining_long)
            if confirmed_closed > filled_qty:
                filled_qty = confirmed_closed
        avg_px = (weighted_px / filled_qty) if (filled_qty > 0 and weighted_px > 0) else fallback_ltp
        return min(initial_open_qty, filled_qty), avg_px

    def reconcile_positions(self, kite: Any, now_dt: Optional[datetime] = None) -> bool:
        """Query kite.positions() once every 60s and close any LIVE positions already flat at broker."""
        open_positions = [pos for pos in self.state.positions.values() if pos.status == "OPEN"]
        if self.mode != "LIVE" or not open_positions:
            return True
        now_ts = py_time.time()
        if (now_ts - self._last_reconcile_ts) < DEFAULT_RECONCILE_INTERVAL_SEC:
            return True
        self._last_reconcile_ts = now_ts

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

        ref_dt = to_ist_naive(now_dt) if now_dt else _now_ist_naive()
        changed = False
        for pos in open_positions:
            symbol = str(pos.symbol or "")
            if qty_by_tsym.get(strip_exchange_prefix(symbol), 0) > 0:
                continue
            entry_px, open_qty = float(pos.entry_price or 0.0), int(pos.quantity or 0)
            exit_px = float(pos.current_ltp or 0.0) or entry_px
            pnl = round((exit_px - entry_px) * open_qty, 2) if (entry_px > 0 and open_qty > 0) else 0.0
            pos.status, pos.quantity, pos.exit_pending_reason = "CLOSED", 0, None
            pos.exit_price, pos.exit_time, pos.exit_reason = exit_px, ref_dt.strftime("%H:%M:%S"), "BROKER_RECONCILED"
            pos.realized_pnl = round(pos.realized_pnl + pnl, 2)
            self.state.realized_pnl = round(self.state.realized_pnl + pnl, 2)
            changed = True
            self._append_ledger(pos, symbol, open_qty, entry_px, exit_px, "BROKER_RECONCILED", pnl, ref_dt)
            self._notify(format_stock_orb_broker_reconciled(symbol, pnl))

        if changed:
            self.save_state()
        return any(pos.status == "OPEN" for pos in self.state.positions.values())

    @staticmethod
    def _prepare_pending_position(
        existing: Optional[StockPositionState],
        stock_sym: str,
        contract: OptionContractSpec,
        signal: Dict[str, Any],
        lots: int,
        qty: int,
        ltp: float,
        ref_dt: datetime,
    ) -> StockPositionState:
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

    def _execute_and_verify_entry(
        self,
        kite: Any,
        pos: StockPositionState,
        symbol: str,
        qty: int,
        ltp: float,
        order_type: str,
        buffer_pct: float,
        tick_size: float,
        target_pct: float,
        sl_pct: float,
    ) -> Tuple[bool, int, float]:
        try:
            order_res = self.order_manager.buy(
                symbol=symbol, quantity=qty, price=ltp, reason="ENTRY",
                order_type=order_type, buffer_pct=buffer_pct, tick_size=tick_size,
            )
            order_id = str(order_res.get("order_id") or "")
            if order_id:
                pos.pending_order_id = order_id
                self.save_state()
            ok, filled_qty, fill_px, fill_msg = self._verify_order_fill(
                order_id=order_id, fallback_price=ltp, expected_qty=qty, timeout_sec=15,
            )
        except Exception as exc:
            if is_token_error(exc):
                raise
            ok, filled_qty, fill_px, fill_msg = False, 0, ltp, f"ORDER_ERROR: {exc}"

        if not ok or filled_qty <= 0:
            adopted = self._adopt_broker_long(kite, pos, target_pct, sl_pct)
            if adopted > 0:
                return True, adopted, pos.entry_price
            if adopted < 0:
                self.save_state()
                self._notify(format_stock_orb_entry_unresolved(self.mode, symbol, fill_msg))
                return False, 0, ltp
            self._reset_position_to_idle(pos)
            self.save_state()
            self._notify(format_stock_orb_entry_failed(self.mode, symbol, fill_msg))
            return False, 0, ltp

        if fill_msg == "TIMEOUT_PARTIAL" and self.mode == "LIVE":
            try:
                long_qty, avg_px = get_broker_net_long(kite, symbol)
                if long_qty > filled_qty:
                    filled_qty, fill_px = long_qty, (avg_px if avg_px > 0 else fill_px)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[STOCK-ORB-LIVE] Could not cross-check partial entry %s: %s", symbol, exc)
        return True, filled_qty, fill_px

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
        existing = self.state.positions.get(stock_sym)
        if existing is not None and (existing.status != "IDLE" or existing.trades_today >= 1):
            return False

        eff_lots = max(1, int(lots if lots is not None else self.config.lots))
        eff_target = float(target_pct if target_pct is not None else self.config.target_pct)
        eff_sl = float(sl_pct if sl_pct is not None else self.config.sl_pct)
        eff_skip_dte = bool(self.config.skip_0_1_dte if skip_0_1_dte is None else skip_0_1_dte)
        eff_ot = str(order_type if order_type is not None else self.config.order_type).upper()
        eff_buf = float(limit_buffer_pct if limit_buffer_pct is not None else self.config.limit_buffer_pct)
        ref_dt = to_ist_naive(now_dt) if now_dt else _now_ist_naive()

        try:
            contract = resolve_4itm_option_contract(
                instruments=instruments, underlying=stock_sym, spot=float(signal["spot"]),
                opt_type=str(signal["opt_type"]), today_date=ref_dt.date(), skip_0_1_dte=eff_skip_dte,
            )
        except ValueError as exc:
            logger.warning("Skipping %s entry; 4-ITM contract unavailable: %s", stock_sym, exc)
            return False

        set_order_lot_size(self.order_manager, contract.lot_size)
        qty = eff_lots * contract.lot_size
        ltp = self._fetch_ltp(kite, contract.symbol)
        if ltp <= 0:
            logger.warning("[%s] Skipping %s entry: %s LTP is %.2f", self.mode, stock_sym, contract.symbol, ltp)
            return False

        pos = self._prepare_pending_position(existing, stock_sym, contract, signal, eff_lots, qty, ltp, ref_dt)
        self.state.positions[stock_sym] = pos
        self.save_state()

        filled_ok, filled_qty, fill_px = self._execute_and_verify_entry(
            kite, pos, contract.symbol, qty, ltp, eff_ot, eff_buf, contract.tick_size, eff_target, eff_sl,
        )
        if not filled_ok:
            return False

        self._apply_open_fill(pos, filled_qty, fill_px, eff_target, eff_sl)
        self.save_state()
        self._notify(
            format_stock_orb_entry(
                mode=self.mode, stock=stock_sym, direction=str(signal["direction"]),
                symbol=contract.symbol, filled_qty=filled_qty, fill_px=fill_px,
                target_px=pos.target_price, sl_px=pos.sl_price, spot=float(signal.get("spot") or 0.0),
                orb_low=float(signal.get("orb_low") or 0.0), orb_high=float(signal.get("orb_high") or 0.0),
                adx14=pos.last_adx14, rsi5=pos.last_rsi5, rsi15=pos.last_rsi15,
            )
        )
        return True

    def _attempt_sell_leg(
        self,
        kite: Any,
        pos: StockPositionState,
        symbol: str,
        leg_qty: int,
        exit_ref_px: float,
        leg_order_type: str,
        leg_reason: str,
        eff_buf: float,
    ) -> Tuple[int, float, str]:
        try:
            res = self.order_manager.sell(
                symbol=symbol, quantity=leg_qty, price=exit_ref_px,
                order_type=leg_order_type, buffer_pct=eff_buf, tick_size=pos.tick_size or 0.05,
            )
            primary_id = str(res.get("order_id") or "")
            ok, fq, fpx, verify_msg = self._verify_order_fill(
                order_id=primary_id, fallback_price=exit_ref_px, expected_qty=leg_qty, timeout_sec=15,
            )
            if ok and fq > 0:
                return min(leg_qty, fq), fpx, verify_msg
            if verify_msg == "TIMEOUT_CANCEL_FAILED":
                return 0, exit_ref_px, verify_msg
            ids = [primary_id] if primary_id else []
            rec_q, rec_px = self._recover_exit_slice_fills(kite, symbol, leg_qty, ids, exit_ref_px)
            return rec_q, rec_px, verify_msg
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.error("[%s] Exit order failure for %s (%s): %s", self.mode, symbol, leg_reason, exc)
            placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or [])]
            rec_q, rec_px = self._recover_exit_slice_fills(kite, symbol, leg_qty, placed_ids, exit_ref_px)
            return rec_q, rec_px, f"ERROR: {exc}"

    def _finalize_exit(
        self,
        pos: StockPositionState,
        symbol: str,
        total_filled: int,
        rem_qty: int,
        avg_fill_px: float,
        entry_px: float,
        reason: str,
        ref_dt: datetime,
    ) -> bool:
        slice_pnl = round((avg_fill_px - entry_px) * total_filled, 2)
        if rem_qty > 0:
            pos.quantity = rem_qty
            pos.realized_pnl = round(pos.realized_pnl + slice_pnl, 2)
            pos.exit_pending_reason = reason
            self.state.realized_pnl = round(self.state.realized_pnl + slice_pnl, 2)
            self.save_state()
            self._append_ledger(pos, symbol, total_filled, entry_px, avg_fill_px, f"{reason}_PARTIAL", slice_pnl, ref_dt)
            self._notify(format_stock_orb_partial_exit(self.mode, symbol, total_filled, rem_qty))
            return False

        total_trade_pnl = round(pos.realized_pnl + slice_pnl, 2)
        pos.status, pos.quantity, pos.exit_pending_reason = "CLOSED", 0, None
        pos.exit_price, pos.exit_time, pos.exit_reason = avg_fill_px, ref_dt.strftime("%H:%M:%S"), reason
        pos.realized_pnl = total_trade_pnl
        self.state.realized_pnl = round(self.state.realized_pnl + slice_pnl, 2)
        self.save_state()
        record_exit_diagnostic(
            self.state_file.parent,
            {
                "desk": _DESK_LEDGER_NAME, "mode": self.mode, "stock": pos.stock, "symbol": symbol,
                "entry_price": entry_px, "exit_price": avg_fill_px, "pnl": slice_pnl,
                "total_trade_pnl": total_trade_pnl, "peak_premium": pos.peak_premium,
                "trough_premium": pos.trough_premium, "reason": reason,
            },
        )
        self._append_ledger(pos, symbol, total_filled, entry_px, avg_fill_px, reason, slice_pnl, ref_dt)
        self._notify(format_stock_orb_exit(self.mode, reason, symbol, total_filled, avg_fill_px, entry_px, slice_pnl))
        return True

    def _reconcile_rem_before_escalation(
        self,
        kite: Any,
        symbol: str,
        rem_qty: int,
        ref_px: float,
    ) -> Tuple[int, int, float]:
        """Verify live broker remaining long before placing a MARKET escalation leg."""
        if self.mode != "LIVE" or rem_qty <= 0:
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

        already_flat, effective_qty = reconcile_pre_exit_long(
            kite if self.mode == "LIVE" else None, symbol, qty, label=f"STOCK-ORB-{self.mode}",
        )
        if already_flat:
            flat_px = float(ltp_hint or pos.current_ltp or entry_px)
            flat_pnl = round((flat_px - entry_px) * qty, 2)
            pos.status, pos.quantity, pos.exit_pending_reason = "CLOSED", 0, None
            pos.exit_price, pos.exit_time, pos.exit_reason = flat_px, ref_dt.strftime("%H:%M:%S"), f"{reason}_BROKER_ALREADY_FLAT"
            self.save_state()
            self._notify(format_stock_orb_already_flat(symbol, reason, flat_pnl))
            return True

        pos.quantity = effective_qty
        fresh_ltp = ltp_hint if (ltp_hint is not None and ltp_hint > 0) else self._fetch_ltp(kite, symbol)
        exit_ref_px = fresh_ltp if fresh_ltp > 0 else (pos.current_ltp if pos.current_ltp > 0 else entry_px)

        total_filled, total_val, rem_qty = 0, 0.0, effective_qty
        fq1, px1, msg1 = self._attempt_sell_leg(kite, pos, symbol, rem_qty, exit_ref_px, order_type, reason, eff_buf)
        if fq1 > 0:
            total_filled, total_val, rem_qty = fq1, fq1 * px1, max(0, rem_qty - fq1)

        if rem_qty > 0 and order_type.upper() != "MARKET" and msg1 != "TIMEOUT_CANCEL_FAILED":
            rem_qty, extra_fq, extra_val = self._reconcile_rem_before_escalation(
                kite, symbol, rem_qty, px1 if fq1 > 0 else exit_ref_px,
            )
            total_filled += extra_fq
            total_val += extra_val
            if rem_qty > 0:
                fq2, px2, _ = self._attempt_sell_leg(kite, pos, symbol, rem_qty, exit_ref_px, "MARKET", f"{reason}_MARKET_ESC", eff_buf)
                if fq2 > 0:
                    total_filled += fq2
                    total_val += fq2 * px2
                    rem_qty = max(0, rem_qty - fq2)

        if total_filled <= 0:
            return False
        return self._finalize_exit(pos, symbol, total_filled, rem_qty, round(total_val / total_filled, 2), entry_px, reason, ref_dt)

    def _append_ledger(
        self,
        pos: StockPositionState,
        symbol: str,
        qty: int,
        entry_px: float,
        exit_px: float,
        reason: str,
        pnl: float,
        now_dt: datetime,
    ) -> None:
        append_trade_ledger(
            {
                "date": self.state.date,
                "desk": _DESK_LEDGER_NAME,
                "mode": self.mode,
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
            ledger_path=self.state_file.parent / "trade_ledger.csv",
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

    def _monitor_open_positions(self, kite: Any, now_dt: datetime, params: _StepParams) -> None:
        self.reconcile_positions(kite, now_dt=now_dt)
        open_positions = [pos for pos in self.state.positions.values() if pos.status == "OPEN"]
        if not open_positions:
            return

        quotes = self._fetch_ltp_batch(kite, [pos.symbol or "" for pos in open_positions])
        unrealized_pnl = 0.0
        any_quote_ok = False
        for pos in open_positions:
            quoted = quotes.get(pos.symbol or "")
            if quoted is not None and quoted > 0:
                any_quote_ok = True
                pos.current_ltp = quoted
                _record_premium_observation(pos, quoted)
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
            if quote_ok and pos.target_price > 0 and cur_ltp >= pos.target_price:
                reason, exit_ot = "TARGET_50_PCT", params.order_type
            elif quote_ok and pos.sl_price > 0 and cur_ltp <= pos.sl_price:
                reason, exit_ot = "SL_10_PCT", "MARKET"
            elif pos.exit_pending_reason:
                reason = pos.exit_pending_reason
                exit_ot = "MARKET" if reason in ("SL_10_PCT", "EOD_CUTOFF", "MAX_LOSS_CAP") else params.order_type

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

    def _check_event_day_gate(self, now_dt: datetime, params: _StepParams) -> bool:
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
        params: _StepParams,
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
            latest_dt = _latest_completed_bar_dt(bars_df, cur_bar_start)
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
        params: _StepParams,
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

    def _compute_desk_status(self, now_t: time, exit_cutoff_time: time) -> str:
        positions = list(self.state.positions.values())
        if any(p.status == "OPEN" for p in positions):
            return "OPEN"
        if any(p.status == "ENTRY_PENDING" for p in positions):
            return "ENTRY_PENDING"
        if self.state.skipped_event:
            return "SKIPPED_EVENT_DAY"
        if self.state.halted_for_day:
            return "HALTED"
        if now_t >= exit_cutoff_time:
            return "CLOSED"
        if self._universe is not None and self._universe.stocks:
            all_closed = all(
                (p := self.state.positions.get(entry.symbol)) is not None and p.status == "CLOSED"
                for entry in self._universe.stocks
            )
            if all_closed:
                return "CLOSED"
        elif positions and all(p.status == "CLOSED" for p in positions):
            return "CLOSED"
        return "IDLE"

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

        params = _StepParams.from_config(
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
        return self._compute_desk_status(naive_now.time(), params.exit_cutoff_time)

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
