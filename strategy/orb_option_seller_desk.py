"""Live/Paper 09:20-09:30 NIFTY Range-Break + Single-Reversal Option Selling Desk."""
from __future__ import annotations

import logging
import math
import time as py_time
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from kite.client import ensure_kite_session, is_token_error
from notifications.formatters import (
    format_orb_already_flat,
    format_orb_broker_reconciled,
    format_orb_entry,
    format_orb_entry_failed,
    format_orb_entry_unresolved,
    format_orb_exit,
    format_orb_partial_exit,
    format_orb_skipped_event,
    format_state_fallback_warning,
)
from notifications.telegram import TelegramNotifier
from strategy.broker_utils import (
    cancel_unconfirmed_working_orders,
    get_broker_net_short,
    reconcile_pre_exit_short,
    strip_exchange_prefix,
)
from strategy.indicators import NIFTY_INDEX_TOKEN, compute_adx14, compute_mtf_rsi
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.holidays import is_market_open
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from strategy.option_chain import (
    get_active_nifty_180_buyer_symbols,
    get_active_orb_symbols,
    get_active_strangle_symbols,
)
from strategy.protocols import OrderExecutionPort, SessionRefresher, clear_order_slices, register_order_slices, set_order_lot_size
from strategy.specs import (
    DEFAULT_EXIT_MIN_BUFFER_RS,
    DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT,
    DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT,
    DEFAULT_ORB_MTM_STEP_LOCK_ENABLED,
    DEFAULT_ORB_MTM_STEP_LOCK_PER_LOT,
    DEFAULT_ORB_PROFIT_TARGET_RS,
    DEFAULT_RECONCILE_INTERVAL_SEC,
)
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.orb_option_seller")

DEFAULT_LOT_SIZE = 65
MAX_REVERSAL_LTP_RETRIES = 12
_IST = ZoneInfo("Asia/Kolkata")
_LAST_THURSDAY_EXPIRY = date(2025, 8, 28)


def _to_ist_naive(dt: datetime) -> datetime:
    """Convert aware datetimes to naive IST; leave already-naive datetimes unchanged."""
    if dt.tzinfo is not None:
        return dt.astimezone(_IST).replace(tzinfo=None)
    return dt


def _now_ist_naive() -> datetime:
    """Return current naive IST datetime, preserving zero-arg datetime.now() test seams."""
    try:
        return _to_ist_naive(datetime.now(_IST))
    except TypeError:
        return _to_ist_naive(datetime.now())
_KNOWN_STATE_KEYS = frozenset({
    "date",
    "mode",
    "status",
    "trades_today",
    "range_high",
    "range_low",
    "exit_pending_reason",
    "reversal_pending",
    "reversal_retries",
    "last_adx14",
    "last_rsi5",
    "last_rsi15",
    "symbol",
    "strike",
    "expiry",
    "direction",
    "opt_type",
    "lots",
    "quantity",
    "entry_price",
    "current_ltp",
    "spot_ltp",
    "entry_time",
    "exit_price",
    "exit_time",
    "exit_reason",
    "exit_filled_qty",
    "exit_unconfirmed",
    "realized_pnl",
    "peak_premium",
    "trough_premium",
    "trail_armed",
    "peak_mtm",
    "profit_lock_floor",
    "profit_step_armed",
    "sample_time",
    "sample_quote",
})


def is_zero_dte(expiry: Optional[Any], ref_date: date) -> bool:
    """Return True when expiry resolves to the exact same calendar date as ref_date."""
    if not expiry:
        return False
    if isinstance(expiry, datetime):
        return expiry.date() == ref_date
    if isinstance(expiry, date):
        return expiry == ref_date
    try:
        return date.fromisoformat(str(expiry)[:10]) == ref_date
    except ValueError:
        return False


def update_and_check_dte0_trail(
    *,
    entry_price: float,
    cur_ltp: float,
    trough_premium: Optional[float],
    trail_armed: bool,
    is_dte0: bool,
    arm_decay_pct: float,
    bounce_pct: float,
    trough_candidate: Optional[float] = None,
) -> Tuple[float, bool, bool]:
    """Update option trough premium and evaluate the 0-DTE trough-bounce trailing stop."""
    base_trough = float(trough_premium) if (trough_premium is not None and trough_premium > 0) else entry_price
    best_seen = cur_ltp if trough_candidate is None or trough_candidate <= 0 else min(cur_ltp, float(trough_candidate))
    updated_trough = min(base_trough, best_seen) if best_seen > 0 else base_trough

    if not is_dte0 or arm_decay_pct <= 0.0 or bounce_pct <= 0.0 or entry_price <= 0.0 or cur_ltp <= 0.0:
        return updated_trough, trail_armed, False

    armed = trail_armed or (updated_trough <= entry_price * (1.0 - arm_decay_pct))
    triggered = armed and (cur_ltp >= updated_trough * (1.0 + bounce_pct))
    return updated_trough, armed, triggered


def update_and_check_mtm_step_lock(
    *,
    total_pnl: float,
    peak_mtm: Optional[float],
    lock_floor: Optional[float],
    step_armed: bool,
    lots: int,
    steps_per_lot: Tuple[Tuple[float, float], ...] = DEFAULT_ORB_MTM_STEP_LOCK_PER_LOT,
    enabled: bool = True,
    peak_candidate: Optional[float] = None,
) -> Tuple[float, Optional[float], bool, bool]:
    """Update peak daily MTM and evaluate the per-lot scaled MTM Step-Lock floor."""
    base_peak = float(peak_mtm) if peak_mtm is not None else total_pnl
    best_seen = total_pnl if peak_candidate is None else max(total_pnl, float(peak_candidate))
    updated_peak = max(base_peak, best_seen)

    if not enabled or not steps_per_lot:
        return updated_peak, lock_floor, step_armed, False

    scale = float(max(1, lots))
    candidate_floor: Optional[float] = None
    for trig_per_lot, floor_per_lot in steps_per_lot:
        if updated_peak >= trig_per_lot * scale:
            step_floor = floor_per_lot * scale
            candidate_floor = step_floor if candidate_floor is None else max(candidate_floor, step_floor)

    armed = step_armed or (candidate_floor is not None)
    updated_floor = lock_floor
    if candidate_floor is not None:
        updated_floor = candidate_floor if lock_floor is None else max(float(lock_floor), candidate_floor)

    triggered = armed and (updated_floor is not None) and (total_pnl <= updated_floor)
    return updated_peak, updated_floor, armed, triggered


@dataclass
class OrbSellerState:
    """Lossless typed state for the 09:20-09:30 Range-Break + Reversal desk."""

    date: str
    mode: str
    status: str = "IDLE"
    trades_today: int = 0
    range_high: Optional[float] = None
    range_low: Optional[float] = None
    exit_pending_reason: Optional[str] = None
    reversal_pending: bool = False
    reversal_retries: int = 0
    last_adx14: float = 0.0
    last_rsi5: float = 50.0
    last_rsi15: float = 50.0
    symbol: Optional[str] = None
    strike: Optional[float] = None
    expiry: Optional[str] = None
    direction: Optional[str] = None
    opt_type: Optional[str] = None
    lots: int = 0
    quantity: int = 0
    entry_price: float = 0.0
    current_ltp: float = 0.0
    spot_ltp: float = 0.0
    entry_time: Optional[str] = None
    exit_price: float = 0.0
    exit_time: Optional[str] = None
    exit_reason: Optional[str] = None
    exit_filled_qty: int = 0
    exit_unconfirmed: bool = False
    realized_pnl: float = 0.0
    peak_premium: Optional[float] = None
    trough_premium: Optional[float] = None
    trail_armed: bool = False
    peak_mtm: Optional[float] = None
    profit_lock_floor: Optional[float] = None
    profit_step_armed: bool = False
    sample_time: Optional[str] = None
    sample_quote: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls, date_str: str, mode: str) -> "OrbSellerState":
        return cls(date=date_str, mode=mode)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OrbSellerState":
        raw_rh = data.get("range_high")
        raw_rl = data.get("range_low")
        raw_strike = data.get("strike")
        raw_peak = data.get("peak_premium")
        raw_trough = data.get("trough_premium")
        raw_peak_mtm = data.get("peak_mtm")
        raw_lock_floor = data.get("profit_lock_floor")
        raw_sample = data.get("sample_quote")
        return cls(
            date=str(data.get("date") or ""),
            mode=str(data.get("mode") or "PAPER"),
            status=str(data.get("status") or "IDLE"),
            trades_today=int(data.get("trades_today") or 0),
            range_high=float(raw_rh) if raw_rh is not None else None,
            range_low=float(raw_rl) if raw_rl is not None else None,
            exit_pending_reason=data.get("exit_pending_reason"),
            reversal_pending=bool(data.get("reversal_pending") or False),
            reversal_retries=int(data.get("reversal_retries") or 0),
            last_adx14=float(data.get("last_adx14") or 0.0),
            last_rsi5=float(data["last_rsi5"]) if data.get("last_rsi5") is not None else 50.0,
            last_rsi15=float(data["last_rsi15"]) if data.get("last_rsi15") is not None else 50.0,
            symbol=data.get("symbol"),
            strike=float(raw_strike) if raw_strike is not None else None,
            expiry=data.get("expiry"),
            direction=data.get("direction"),
            opt_type=data.get("opt_type"),
            lots=int(data.get("lots") or 0),
            quantity=int(data.get("quantity") or 0),
            entry_price=float(data.get("entry_price") or 0.0),
            current_ltp=float(data.get("current_ltp") or 0.0),
            spot_ltp=float(data.get("spot_ltp") or 0.0),
            entry_time=data.get("entry_time"),
            exit_price=float(data.get("exit_price") or 0.0),
            exit_time=data.get("exit_time"),
            exit_reason=data.get("exit_reason"),
            exit_filled_qty=int(data.get("exit_filled_qty") or 0),
            exit_unconfirmed=bool(data.get("exit_unconfirmed") or False),
            realized_pnl=float(data.get("realized_pnl") or 0.0),
            peak_premium=float(raw_peak) if raw_peak is not None else None,
            trough_premium=float(raw_trough) if raw_trough is not None else None,
            trail_armed=bool(data.get("trail_armed") or False),
            peak_mtm=float(raw_peak_mtm) if raw_peak_mtm is not None else None,
            profit_lock_floor=float(raw_lock_floor) if raw_lock_floor is not None else None,
            profit_step_armed=bool(data.get("profit_step_armed") or False),
            sample_time=data.get("sample_time"),
            sample_quote=float(raw_sample) if raw_sample is not None else None,
            extra={k: v for k, v in data.items() if k not in _KNOWN_STATE_KEYS},
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra)
        payload.update({
            "date": self.date,
            "mode": self.mode,
            "status": self.status,
            "trades_today": self.trades_today,
            "range_high": self.range_high,
            "range_low": self.range_low,
            "exit_pending_reason": self.exit_pending_reason,
            "reversal_pending": self.reversal_pending,
            "reversal_retries": self.reversal_retries,
            "last_adx14": self.last_adx14,
            "last_rsi5": self.last_rsi5,
            "last_rsi15": self.last_rsi15,
            "symbol": self.symbol,
            "strike": self.strike,
            "expiry": self.expiry,
            "direction": self.direction,
            "opt_type": self.opt_type,
            "lots": self.lots,
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "current_ltp": self.current_ltp,
            "spot_ltp": self.spot_ltp,
            "entry_time": self.entry_time,
            "exit_price": self.exit_price,
            "exit_time": self.exit_time,
            "exit_reason": self.exit_reason,
            "exit_filled_qty": self.exit_filled_qty,
            "exit_unconfirmed": self.exit_unconfirmed,
            "realized_pnl": self.realized_pnl,
            "peak_premium": self.peak_premium,
            "trough_premium": self.trough_premium,
            "trail_armed": self.trail_armed,
            "peak_mtm": self.peak_mtm,
            "profit_lock_floor": self.profit_lock_floor,
            "profit_step_armed": self.profit_step_armed,
            "sample_time": self.sample_time,
            "sample_quote": self.sample_quote,
        })
        return payload


class OrbOptionSellerDesk:
    """
    Intraday NIFTY 50 09:20-09:30 Range-Break + Single-Reversal ATM Option Selling Desk.
    Ignores 09:15-09:20; enters ATM PE/CE on completed 5m breakout aligned with
    TWAP, EMA(9/21), ADX(14), and MTF RSI(5m/15m); exits on spot boundary stop
    with at most one reversal (max 2 trades/day) and mandatory EOD square-off.
    """

    def __init__(
        self,
        order_manager: OrderExecutionPort,
        state_file: Optional[Path] = None,
        notifier: Optional[TelegramNotifier] = None,
        lot_size: int = DEFAULT_LOT_SIZE,
        event_file: Optional[Path | str] = None,
        session_refresher: Optional[SessionRefresher] = None,
    ) -> None:
        self.order_manager = order_manager
        self.mode = order_manager.mode
        self.notifier = notifier
        self.lot_size = lot_size
        self.session_refresher = session_refresher
        set_order_lot_size(self.order_manager, lot_size)
        self._last_checked_bar_start: Optional[datetime] = None
        self._last_reconcile_ts: float = 0.0
        self._last_state_save_ts: float = 0.0
        self._warned_missing_range_date: Optional[date] = None

        data_dir = Path("data")
        default_name = (
            "orb_option_seller_paper_state.json"
            if self.mode == "PAPER"
            else "orb_option_seller_state.json"
        )
        self.state_file = Path(state_file) if state_file else (data_dir / default_name)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._store = JsonStateStore(self.state_file, enable_fallback=True, on_fallback=self._handle_state_fallback)
        self.event_file = Path(event_file) if event_file is not None else DEFAULT_EVENT_FILE
        self.state: Dict[str, Any] = self._load_or_init_state()

    def _handle_state_fallback(self, primary: Path, err: Exception, fallback: Path) -> None:
        logger.warning("[%s] Primary state save failed at %s (%s); fell back to %s.", self.mode, primary, err, fallback)
        self._notify(format_state_fallback_warning(primary, err, fallback))

    def _get_store(self) -> JsonStateStore:
        store = getattr(self, "_store", None)
        resolved = Path(self.state_file).resolve()
        if store is None or store.state_file != resolved:
            store = JsonStateStore(resolved, enable_fallback=True, on_fallback=self._handle_state_fallback)
            self._store = store
        return store

    def _load_or_init_state(self) -> Dict[str, Any]:
        today_str = _now_ist_naive().strftime("%Y-%m-%d")
        data = self._get_store().load()
        if isinstance(data, dict) and data.get("date") == today_str and data.get("mode", self.mode) == self.mode:
            return OrbSellerState.from_dict(data).to_dict()
        return OrbSellerState.empty(today_str, self.mode).to_dict()

    def save_state(self) -> None:
        self._get_store().save(self.state)
        self._last_state_save_ts = py_time.time()

    def _prod_filter(self) -> str:
        raw_prod = self.state.get("product") or getattr(self.order_manager, "product", "")
        return raw_prod.upper().strip() if isinstance(raw_prod, str) else ""

    def _sync_active_kite(self, kite: Any) -> Any:
        om_kite = getattr(self.order_manager, "kite", None)
        if getattr(self, "session_refresher", None) is not None and self.mode == "LIVE" and om_kite is not None:
            return om_kite
        return kite

    def _refresh_kite_session(self, kite: Any) -> Any:
        refresher = getattr(self, "session_refresher", None) or ensure_kite_session
        refreshed = refresher(kite)
        if hasattr(self.order_manager, "kite") and self.mode == "LIVE":
            self.order_manager.kite = refreshed
        return refreshed

    def _call_with_token_refresh(self, kite: Any, fn: Callable[[Any], Any]) -> Tuple[Any, Any]:
        """Execute `fn(kite)`, refreshing and retrying once if `session_refresher` is configured."""
        try:
            return kite, fn(kite)
        except Exception as exc:
            if not is_token_error(exc) or getattr(self, "session_refresher", None) is None:
                raise
            refreshed = self._refresh_kite_session(kite)
            return refreshed, fn(refreshed)

    def _notify(self, msg: str) -> None:
        if self.notifier:
            try:
                self.notifier.send_message(msg)
            except Exception as exc:
                logger.warning("Telegram notification failed: %s", exc)

    @staticmethod
    def evaluate_signal(
        bars_df: pd.DataFrame,
        target_date: Optional[date] = None,
        range_start_time: time = time(9, 20),
        range_end_time: time = time(9, 30),
        entry_cutoff_time: time = time(15, 0),
        use_trend_filters: bool = True,
        min_adx: float = 20.0,
        use_rsi_filter: bool = True,
        now_dt: Optional[datetime] = None,
        candle_buffer_sec: int = 5,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluate completed 5m NIFTY bars for a 09:20-09:30 range breakout
        aligned with intraday TWAP, EMA(9/21), ADX(14), and MTF RSI(5m/15m).
        Drops the currently forming candle and waits `candle_buffer_sec` after bar close.
        """
        if bars_df is None or bars_df.empty:
            return None
        eval_dt = now_dt
        if now_dt is not None:
            naive_now = _to_ist_naive(now_dt)
            cur_bar_start = naive_now.replace(minute=(naive_now.minute // 5) * 5, second=0, microsecond=0)
            if candle_buffer_sec > 0 and (naive_now - cur_bar_start).total_seconds() < candle_buffer_sec:
                return None
            eval_dt = cur_bar_start
        df = compute_mtf_rsi(bars_df, now_dt=eval_dt)
        if df.empty:
            return None

        df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
        df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
        df["adx14"] = compute_adx14(df)

        t_date = target_date or df["dt"].dt.date.max()
        day_df = df[df["dt"].dt.date == t_date].sort_values("dt").copy()
        if day_df.empty:
            return None

        day_df["tp"] = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
        day_df["twap"] = day_df["tp"].expanding().mean()

        range_bars = day_df[
            (day_df["dt"].dt.time >= range_start_time)
            & (day_df["dt"].dt.time < range_end_time)
        ]
        if len(range_bars) != 2:
            return None
        range_high = float(range_bars["high"].max())
        range_low = float(range_bars["low"].min())

        post_range = day_df[
            (day_df["dt"].dt.time >= range_end_time)
            & (day_df["dt"].dt.time < entry_cutoff_time)
        ]
        if post_range.empty:
            return None

        latest = post_range.iloc[-1]
        close_px = float(latest["close"])
        twap = float(latest["twap"])
        ema9 = float(latest["ema9"])
        ema21 = float(latest["ema21"])
        adx14 = float(latest["adx14"])
        rsi5 = float(latest["rsi5"])
        rsi15 = float(latest["rsi15"])
        bar_time_str = latest["dt"].strftime("%H:%M")

        if min_adx > 0 and adx14 < min_adx:
            return None

        specs = (
            ("BULL", "PE", close_px > range_high, close_px > twap and ema9 > ema21, rsi5 > rsi15 and rsi5 > 50.0),
            ("BEAR", "CE", close_px < range_low, close_px < twap and ema9 < ema21, rsi5 < rsi15 and rsi5 < 50.0),
        )
        for direction, opt_type, orb_ok, trend_ok, rsi_ok in specs:
            if not orb_ok:
                continue
            if use_trend_filters and not trend_ok:
                continue
            if use_rsi_filter and not rsi_ok:
                continue
            return {
                "direction": direction,
                "opt_type": opt_type,
                "spot": close_px,
                "orb_high": range_high,
                "orb_low": range_low,
                "twap": twap,
                "adx14": round(adx14, 1),
                "rsi5": round(rsi5, 1),
                "rsi15": round(rsi15, 1),
                "bar_time": bar_time_str,
            }
        return None

    @staticmethod
    def resolve_expiry(
        instruments: List[Dict[str, Any]],
        today_date: date,
        skip_0_1_dte: bool = False,
    ) -> date:
        """Select nearest NIFTY weekly expiry >= today (skipping <=1 DTE when requested)."""
        expiries = sorted({
            datetime.strptime(str(inst["expiry"])[:10], "%Y-%m-%d").date()
            for inst in instruments
            if inst.get("name") == "NIFTY" and inst.get("instrument_type") in ("CE", "PE") and inst.get("expiry")
        })
        for exp in expiries:
            dte = (exp - today_date).days
            if dte < 0:
                continue
            if skip_0_1_dte and dte <= 1:
                continue
            return exp
        raise ValueError(f"No suitable NIFTY expiry found on or after {today_date}")

    @classmethod
    def resolve_option_contract(
        cls,
        instruments: List[Dict[str, Any]],
        spot: float,
        opt_type: str,
        today_date: Optional[date] = None,
        skip_0_1_dte: bool = False,
        exclude_symbols: Optional[Set[str]] = None,
    ) -> Tuple[str, float, date, int]:
        """Resolve ATM NIFTY option contract, shifting away from excluded peer symbols."""
        ref_date = today_date or _now_ist_naive().date()
        target_expiry = cls.resolve_expiry(instruments, ref_date, skip_0_1_dte=skip_0_1_dte)
        opt_upper = opt_type.upper()
        expiry_str = str(target_expiry)
        atm = float(math.floor(spot / 50.0 + 0.5) * 50.0)
        step_dir = -50.0 if opt_upper == "PE" else 50.0
        excluded = {str(s).split(":")[-1].strip() for s in (exclude_symbols or set())}

        by_strike: Dict[float, Dict[str, Any]] = {}
        for inst in instruments:
            if (
                inst.get("name") == "NIFTY"
                and inst.get("instrument_type") == opt_upper
                and str(inst.get("expiry"))[:10] == expiry_str
            ):
                strike_key = float(inst.get("strike", 0))
                if strike_key not in by_strike:
                    by_strike[strike_key] = inst

        fallback_match: Optional[Tuple[str, float, date, int]] = None
        for step in range(6):
            target_strike = atm + step * step_dir
            matched = by_strike.get(float(target_strike))
            if matched is None:
                continue
            tsym = str(matched["tradingsymbol"])
            symbol = f"NFO:{tsym}"
            lot_size = int(matched.get("lot_size") or DEFAULT_LOT_SIZE)
            if fallback_match is None:
                fallback_match = (symbol, float(target_strike), target_expiry, lot_size)
            if tsym not in excluded:
                return symbol, float(target_strike), target_expiry, lot_size

        if fallback_match is not None:
            return fallback_match
        raise ValueError(f"Could not find NIFTY {int(atm)} {opt_type} for expiry {target_expiry}")

    def _fetch_recent_5m_bars(self, kite: Any, now_dt: datetime) -> pd.DataFrame:
        from_dt = now_dt - timedelta(days=12)
        rows = kite.historical_data(NIFTY_INDEX_TOKEN, from_dt, now_dt, "5minute")
        return pd.DataFrame(rows)

    def _extract_range_bounds(
        self,
        bars_df: pd.DataFrame,
        target_date: date,
        now_dt: datetime,
    ) -> Optional[Tuple[float, float]]:
        """Extract and persist completed 09:20-09:30 range high/low when available."""
        if bars_df is None or bars_df.empty:
            return None
        ts_col = "date" if "date" in bars_df.columns else ("timestamps" if "timestamps" in bars_df.columns else bars_df.columns[0])
        dts = pd.to_datetime(bars_df[ts_col])
        if dts.dt.tz is not None:
            dts = dts.dt.tz_convert(_IST).dt.tz_localize(None)
        naive_now = _to_ist_naive(now_dt)
        cur_bar_start = naive_now.replace(minute=(naive_now.minute // 5) * 5, second=0, microsecond=0)
        dedup_mask = ~dts.duplicated(keep="last")
        day_mask = dedup_mask & (dts.dt.date == target_date) & (dts < cur_bar_start)
        day_bars = bars_df[day_mask]
        if day_bars.empty:
            return None
        day_times = dts[day_mask].dt.time
        range_bars = day_bars[(day_times >= time(9, 20)) & (day_times < time(9, 30))]
        if len(range_bars) == 2:
            return float(range_bars["high"].max()), float(range_bars["low"].min())
        return None

    def _fetch_ltp(self, kite: Any, symbol: str) -> float:
        try:
            data = kite.ltp([symbol])
            return float(data[symbol]["last_price"])
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("Failed to fetch LTP for %s: %s", symbol, exc)
            return 0.0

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
            ap = float(st.get("average_price") or fallback_price)
            return (fq > 0), fq, ap, ("PAPER_OK" if fq > 0 else "PAPER_ZERO_FILL")
        try:
            deadline = py_time.time() + max(0, timeout_sec)
            while True:
                st = self.order_manager.get_order_status(order_id)
                if not st:
                    if py_time.time() >= deadline:
                        break
                    py_time.sleep(1)
                    continue
                status = str(st.get("status", "")).upper()
                filled_qty = int(st.get("filled_quantity") or 0)
                avg_px = float(st.get("average_price") or 0.0)
                px = avg_px if avg_px > 0 else fallback_price
                if status == "COMPLETE":
                    return (filled_qty > 0), filled_qty, px, "COMPLETE"
                if status in ("REJECTED", "CANCELLED"):
                    return (filled_qty > 0), filled_qty, px, f"{status}: {st.get('status_message', '')}"
                if py_time.time() >= deadline:
                    break
                py_time.sleep(1)

            try:
                self.order_manager.cancel_order(order_id)
            except Exception as cancel_err:
                if is_token_error(cancel_err):
                    raise
                logger.warning("Cancel order %s on timeout failed: %s", order_id, cancel_err)
            cancel_deadline = py_time.time() + 5
            st = self.order_manager.get_order_status(order_id)
            while str(st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                if py_time.time() >= cancel_deadline:
                    break
                py_time.sleep(1)
                st = self.order_manager.get_order_status(order_id)
            post_status = str(st.get("status") or "").upper()
            filled_qty = int(st.get("filled_quantity") or 0)
            avg_px = float(st.get("average_price") or 0.0)
            px = avg_px if avg_px > 0 else fallback_price
            if post_status not in ("COMPLETE", "REJECTED", "CANCELLED"):
                return (filled_qty > 0), filled_qty, px, "NON_TERMINAL_CANCEL"
            return (filled_qty > 0), filled_qty, px, ("TIMEOUT_PARTIAL" if filled_qty > 0 else "TIMEOUT_CANCELLED")
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("Order history check failed for %s: %s", order_id, exc)
            return False, 0, fallback_price, f"VERIFY_ERROR: {exc}"

    def _adopt_broker_short(self, kite: Any, symbol: Optional[str]) -> int:
        if self.mode != "LIVE" or not symbol:
            return 0
        try:
            short_qty, avg_px = get_broker_net_short(kite, symbol, product=self._prod_filter() or None)
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.error("[RBR-LIVE] Could not read broker positions for %s: %s", symbol, exc)
            return -1
        if short_qty > 0:
            self.state["quantity"] = short_qty
            if avg_px > 0:
                self.state["entry_price"] = avg_px
        return short_qty

    def reconcile_positions(self, kite: Any, now_dt: Optional[datetime] = None) -> bool:
        if self.mode != "LIVE" or self.state.get("status") != "OPEN":
            return True
        now_ts = py_time.time()
        if (now_ts - self._last_reconcile_ts) < DEFAULT_RECONCILE_INTERVAL_SEC:
            return True
        self._last_reconcile_ts = now_ts

        symbol = str(self.state.get("symbol") or "")
        tsym = strip_exchange_prefix(symbol).upper()
        if not tsym:
            return True
        expected_exch = symbol.split(":", 1)[0].strip().upper() if ":" in symbol else "NFO"
        prod_filter = self._prod_filter()
        try:
            kite, raw_positions = self._call_with_token_refresh(
                kite,
                lambda k: k.positions(),
            )
            net_positions = (raw_positions.get("net") if isinstance(raw_positions, dict) else None) or []
            if not net_positions:
                logger.warning("[%s] Reconciliation: Kite returned an empty net-position list. Skipping closed-leg inference this cycle.", self.mode)
                return True
            matching_rows: List[Dict[str, Any]] = []
            for p in net_positions:
                if not isinstance(p, dict):
                    continue
                if strip_exchange_prefix(str(p.get("tradingsymbol") or "")).upper() != tsym:
                    continue
                row_exch = str(p.get("exchange") or "").upper().strip()
                if row_exch and row_exch != expected_exch:
                    continue
                row_prod = str(p.get("product") or "").upper().strip()
                if prod_filter and row_prod and row_prod != prod_filter:
                    continue
                matching_rows.append(p)
            broker_qty = sum(int(p.get("quantity") or 0) for p in matching_rows)
            if broker_qty >= 0:
                ref_dt = _to_ist_naive(now_dt) if now_dt else _now_ist_naive()
                entry_px = float(self.state.get("entry_price") or 0.0)
                open_qty = int(self.state.get("quantity") or 0)
                broker_buy_px = next(
                    (
                        float(p.get("buy_price") or p.get("average_price") or 0.0)
                        for p in matching_rows
                        if float(p.get("buy_price") or p.get("average_price") or 0.0) > 0
                    ),
                    0.0,
                )
                exit_px = broker_buy_px or float(self.state.get("current_ltp") or 0.0) or entry_px
                reconciled_pnl = round((entry_px - exit_px) * open_qty, 2) if (entry_px > 0 and open_qty > 0) else 0.0
                clear_order_slices(self.order_manager, self.state.get("entry_order_id"), self.state.get("exit_order_id"))
                self.state.update({
                    "status": "CLOSED",
                    "quantity": 0,
                    "exit_pending_reason": None,
                    "exit_unconfirmed": False,
                    "entry_order_id": None,
                    "entry_order_ids": None,
                    "exit_order_id": None,
                    "exit_order_ids": None,
                    "exit_filled_qty": 0,
                    "exit_price": exit_px,
                    "exit_time": ref_dt.strftime("%H:%M:%S"),
                    "exit_reason": "BROKER_RECONCILED",
                    "realized_pnl": round(float(self.state.get("realized_pnl", 0.0)) + reconciled_pnl, 2),
                })
                self.save_state()
                self._append_ledger(symbol, open_qty, entry_px, exit_px, "BROKER_RECONCILED", reconciled_pnl, ref_dt)
                self._notify(format_orb_broker_reconciled(symbol, reconciled_pnl))
                return False
        except Exception as exc:
            if is_token_error(exc):
                raise
            logger.warning("Broker position reconciliation skipped: %s", exc)
        return True

    def enter_position(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        signal: Dict[str, Any],
        lots: int = 10,
        skip_0_1_dte: bool = False,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        now_dt: Optional[datetime] = None,
        is_reversal: bool = False,
    ) -> bool:
        ref_dt = _to_ist_naive(now_dt) if now_dt else _now_ist_naive()
        today_str = ref_dt.strftime("%Y-%m-%d")
        peer_syms = (
            get_active_strangle_symbols(self.state_file.parent, today_str=today_str)
            | get_active_orb_symbols(self.state_file.parent, today_str=today_str)
            | get_active_nifty_180_buyer_symbols(self.state_file.parent, today_str=today_str)
        )
        symbol, strike, expiry, inst_lot_size = self.resolve_option_contract(
            instruments,
            spot=float(signal["spot"]),
            opt_type=str(signal["opt_type"]),
            today_date=ref_dt.date(),
            skip_0_1_dte=skip_0_1_dte,
            exclude_symbols=peer_syms or None,
        )
        set_order_lot_size(self.order_manager, inst_lot_size)
        qty = lots * inst_lot_size
        kite, ltp = self._call_with_token_refresh(kite, lambda k: self._fetch_ltp(k, symbol))
        if ltp <= 0:
            logger.warning("[RBR-LIVE] Skipping entry: %s LTP is %.2f", symbol, ltp)
            if is_reversal:
                retries = int(self.state.get("reversal_retries") or 0) + 1
                keep_pending = retries < MAX_REVERSAL_LTP_RETRIES
                if not keep_pending:
                    logger.error(
                        "[RBR-%s] Giving up on reversal after %d zero-LTP attempts for %s.",
                        self.mode,
                        retries,
                        symbol,
                    )
                self.state.update({
                    "status": "CLOSED",
                    "reversal_pending": keep_pending,
                    "reversal_retries": retries,
                })
                self.save_state()
            return False

        next_trade_no = int(self.state.get("trades_today") or 0) + 1
        failure_status = "CLOSED" if is_reversal else "IDLE"
        failure_trades = max(1, next_trade_no - 1) if is_reversal else max(0, next_trade_no - 1)
        self.state.update({
            "status": "ENTRY_PENDING",
            "trades_today": next_trade_no,
            "range_high": float(signal["orb_high"]),
            "range_low": float(signal["orb_low"]),
            "exit_pending_reason": None,
            "exit_unconfirmed": False,
            "exit_filled_qty": 0,
            "exit_price": 0.0,
            "exit_time": None,
            "exit_reason": None,
            "reversal_pending": False,
            "reversal_retries": 0,
            "trail_armed": False,
            "peak_mtm": None,
            "profit_lock_floor": None,
            "profit_step_armed": False,
            "last_adx14": float(signal.get("adx14") or self.state.get("last_adx14") or 0.0),
            "last_rsi5": float(signal["rsi5"]) if signal.get("rsi5") is not None else float(self.state.get("last_rsi5") or 50.0),
            "last_rsi15": float(signal["rsi15"]) if signal.get("rsi15") is not None else float(self.state.get("last_rsi15") or 50.0),
            "symbol": symbol,
            "strike": strike,
            "expiry": str(expiry),
            "direction": signal["direction"],
            "opt_type": signal["opt_type"],
            "lots": lots,
            "lot_size": inst_lot_size,
            "quantity": qty,
            "entry_price": ltp,
            "current_ltp": ltp,
            "spot_ltp": float(signal["spot"]),
            "entry_time": ref_dt.strftime("%H:%M:%S"),
        })
        self.save_state()

        try:
            order_res = self.order_manager.sell(
                symbol=symbol,
                quantity=qty,
                price=ltp,
                order_type=order_type,
                buffer_pct=limit_buffer_pct,
            )
            entry_oid = str(order_res.get("order_id") or "")
            entry_oids = list(order_res.get("order_ids") or []) if isinstance(order_res, dict) else []
            if entry_oid:
                self.state["entry_order_id"] = entry_oid
                if len(entry_oids) > 1:
                    self.state["entry_order_ids"] = entry_oids
                self.save_state()
            ok, filled_qty, fill_px, fill_msg = self._verify_order_fill(
                order_id=entry_oid,
                fallback_price=ltp,
                expected_qty=qty,
                timeout_sec=15,
            )
        except Exception as exc:
            if is_token_error(exc):
                raise
            ok, filled_qty, fill_px, fill_msg = False, 0, ltp, f"ORDER_ERROR: {exc}"

        if not ok or filled_qty <= 0:
            clean_ok = True
            if self.mode == "LIVE":
                kite, (clean_ok, clean_err) = self._call_with_token_refresh(
                    kite,
                    lambda k: cancel_unconfirmed_working_orders(
                        self.order_manager,
                        symbol,
                        "SELL",
                        self._prod_filter() or "MIS",
                        k,
                        f"RBR-{self.mode} entry",
                        log_prefix=f"[RBR-{self.mode}]",
                    ),
                )
                if not clean_ok and clean_err and not fill_msg:
                    fill_msg = clean_err
            kite, adopted = self._call_with_token_refresh(
                kite,
                lambda k: self._adopt_broker_short(k, symbol),
            )
            if adopted > 0:
                filled_qty = adopted
                fill_px = float(self.state.get("entry_price") or ltp)
            else:
                if adopted < 0 or not clean_ok or fill_msg == "NON_TERMINAL_CANCEL":
                    self._notify(format_orb_entry_unresolved(self.mode, symbol, fill_msg))
                    return False
                clear_order_slices(self.order_manager, self.state.get("entry_order_id"))
                self.state.update({
                    "status": failure_status,
                    "trades_today": failure_trades,
                    "symbol": None,
                    "entry_order_id": None,
                    "entry_order_ids": None,
                    "quantity": 0,
                    "reversal_pending": False,
                    "trail_armed": False,
                    "peak_mtm": None,
                    "profit_lock_floor": None,
                    "profit_step_armed": False,
                })
                self.save_state()
                self._notify(format_orb_entry_failed(self.mode, symbol, fill_msg))
                return False
        elif fill_msg == "TIMEOUT_PARTIAL" and self.mode == "LIVE":
            try:
                kite, (short_qty, avg_px) = self._call_with_token_refresh(
                    kite,
                    lambda k: get_broker_net_short(k, symbol, product=self._prod_filter() or None),
                )
                if short_qty > filled_qty:
                    filled_qty = short_qty
                    if avg_px > 0:
                        fill_px = avg_px
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.warning("[RBR-LIVE] Could not cross-check partial entry %s with broker: %s", symbol, exc)

        self.state.update({
            "status": "OPEN",
            "entry_order_id": None,
            "entry_order_ids": None,
            "exit_filled_qty": 0,
            "exit_unconfirmed": False,
            "lots": max(1, filled_qty // max(1, inst_lot_size)),
            "quantity": filled_qty,
            "entry_price": fill_px,
            "current_ltp": fill_px,
            "peak_premium": fill_px,
            "trough_premium": fill_px,
            "trail_armed": False,
            "peak_mtm": round(float(self.state.get("realized_pnl") or 0.0), 2),
            "profit_lock_floor": None,
            "profit_step_armed": False,
        })
        self.save_state()
        self._notify(
            format_orb_entry(
                mode=self.mode,
                direction=str(signal["direction"]),
                symbol=symbol,
                filled_qty=filled_qty,
                fill_px=fill_px,
                distance=0.0,
                spot=float(signal.get("spot") or 0.0),
                orb_low=float(signal.get("orb_low") or 0.0),
                orb_high=float(signal.get("orb_high") or 0.0),
                adx14=float(self.state.get("last_adx14") or 0.0),
                rsi5=float(self.state.get("last_rsi5") or 50.0),
                rsi15=float(self.state.get("last_rsi15") or 50.0),
            )
        )
        return True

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
            ok, q, px, _ = self._verify_order_fill(
                str(oid),
                fallback_price=fallback_ltp,
                expected_qty=0,
                timeout_sec=5,
            )
            if ok and q > 0:
                weighted_px += px * q
                filled_qty += q
        if self.mode == "LIVE":
            try:
                kite, (remaining_short, _) = self._call_with_token_refresh(
                    kite,
                    lambda k: get_broker_net_short(k, symbol, product=self._prod_filter() or None),
                )
            except Exception as exc:
                if is_token_error(exc):
                    raise
                remaining_short = max(0, initial_open_qty - filled_qty)
            confirmed_closed = max(0, initial_open_qty - remaining_short)
            if confirmed_closed > filled_qty:
                extra_closed = confirmed_closed - filled_qty
                weighted_px += extra_closed * fallback_ltp
                filled_qty = confirmed_closed
        avg_px = (weighted_px / filled_qty) if (filled_qty > 0 and weighted_px > 0) else fallback_ltp
        return min(initial_open_qty, filled_qty), avg_px

    def _finalize_already_flat(
        self,
        symbol: str,
        qty: int,
        entry_px: float,
        reason: str,
        ref_dt: datetime,
    ) -> bool:
        clear_order_slices(self.order_manager, self.state.get("entry_order_id"), self.state.get("exit_order_id"))
        flat_px = float(self.state.get("current_ltp") or entry_px)
        flat_pnl = round((entry_px - flat_px) * qty, 2)
        self.state.update({
            "status": "CLOSED",
            "quantity": 0,
            "exit_pending_reason": None,
            "exit_unconfirmed": False,
            "exit_order_id": None,
            "exit_order_ids": None,
            "exit_filled_qty": 0,
            "exit_price": flat_px,
            "exit_time": ref_dt.strftime("%H:%M:%S"),
            "exit_reason": f"{reason}_BROKER_ALREADY_FLAT",
            "realized_pnl": round(float(self.state.get("realized_pnl", 0.0)) + flat_pnl, 2),
        })
        self.save_state()
        self._append_ledger(symbol, qty, entry_px, flat_px, f"{reason}_BROKER_ALREADY_FLAT", flat_pnl, ref_dt)
        self._notify(format_orb_already_flat(symbol, reason, flat_pnl))
        return True

    def exit_position(
        self,
        kite: Any,
        reason: str,
        order_type: str = "MARKET",
        limit_buffer_pct: float = 0.05,
        now_dt: Optional[datetime] = None,
    ) -> bool:
        if self.state.get("status") != "OPEN":
            return False
        ref_dt = _to_ist_naive(now_dt) if now_dt else _now_ist_naive()
        symbol = str(self.state.get("symbol") or "")
        qty = int(self.state.get("quantity") or 0)
        entry_px = float(self.state.get("entry_price") or 0.0)
        set_order_lot_size(self.order_manager, int(self.state.get("lot_size") or self.lot_size))

        if self.mode == "LIVE":
            prev_exit_oid = str(self.state.get("exit_order_id") or "")
            if prev_exit_oid:
                register_order_slices(self.order_manager, prev_exit_oid, self.state.get("exit_order_ids") or [])

                def _check_and_cancel_prev_exit(_k: Any) -> Dict[str, Any]:
                    st = self.order_manager.get_order_status(prev_exit_oid)
                    if str(st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                        self.order_manager.cancel_order(prev_exit_oid)
                        cancel_deadline = py_time.time() + 3
                        while str(st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                            if py_time.time() >= cancel_deadline:
                                break
                            py_time.sleep(1)
                            st = self.order_manager.get_order_status(prev_exit_oid)
                    return st

                kite, prev_st = self._call_with_token_refresh(kite, _check_and_cancel_prev_exit)
                if str(prev_st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                    logger.warning("[RBR-LIVE] Prior exit order %s still non-terminal (%s); deferring retry.", prev_exit_oid, prev_st.get("status"))
                    return False
                self.state["exit_order_id"] = None
                self.state["exit_order_ids"] = None
                self.save_state()

            if self.state.get("exit_unconfirmed"):
                kite, (clean_ok, clean_err) = self._call_with_token_refresh(
                    kite,
                    lambda k: cancel_unconfirmed_working_orders(
                        self.order_manager,
                        symbol,
                        "BUY",
                        self._prod_filter() or "MIS",
                        k,
                        f"RBR-{self.mode} pre-exit",
                        log_prefix=f"[RBR-{self.mode}]",
                    ),
                )
                if not clean_ok:
                    logger.warning("[RBR-LIVE] %s; deferring exit retry.", clean_err or "unconfirmed BUY cleanup failed")
                    return False
                self.state["exit_unconfirmed"] = False
                self.save_state()

        if self.mode == "LIVE":
            kite, (already_flat, effective_qty) = self._call_with_token_refresh(
                kite,
                lambda k: reconcile_pre_exit_short(
                    k, symbol, qty, label=f"RBR-{self.mode}", product=self._prod_filter() or None
                ),
            )
        else:
            already_flat, effective_qty = False, qty
        if already_flat:
            return self._finalize_already_flat(symbol, qty, entry_px, reason, ref_dt)

        qty = effective_qty
        self.state["quantity"] = qty
        kite, ltp = self._call_with_token_refresh(kite, lambda k: self._fetch_ltp(k, symbol))
        exit_ref_px = ltp if ltp > 0 else float(self.state.get("current_ltp") or entry_px)

        total_filled = 0
        total_val = 0.0
        rem_qty = qty

        non_terminal_exit = {"flag": False}
        unconfirmed_exit = {"flag": False}
        placed_exit_oids: List[str] = []

        def _attempt_exit_leg(leg_qty: int, leg_order_type: str, leg_reason: str) -> Tuple[int, float]:
            res: Dict[str, Any] = {}
            try:
                res = self.order_manager.buy_to_cover(
                    symbol=symbol,
                    quantity=leg_qty,
                    price=exit_ref_px,
                    reason=leg_reason,
                    order_type=leg_order_type,
                    buffer_pct=limit_buffer_pct,
                    min_buffer_rs=DEFAULT_EXIT_MIN_BUFFER_RS if leg_order_type.upper() == "LIMIT" else 0.0,
                )
                primary_id = str(res.get("order_id") or "")
                if primary_id:
                    placed_exit_oids.append(primary_id)
                ok, fq, fpx, vmsg = self._verify_order_fill(
                    order_id=primary_id,
                    fallback_price=exit_ref_px,
                    expected_qty=leg_qty,
                    timeout_sec=15,
                )
                if vmsg == "NON_TERMINAL_CANCEL" and primary_id:
                    non_terminal_exit["flag"] = True
                    self.state["exit_order_id"] = primary_id
                    if isinstance(res, dict) and res.get("order_ids"):
                        self.state["exit_order_ids"] = list(res["order_ids"])
                    self.save_state()
                    return min(leg_qty, fq) if ok and fq > 0 else 0, fpx
                if ok and fq > 0:
                    return min(leg_qty, fq), fpx
                # Note: OrderManager.get_order_status(primary_id) already aggregates all slices
                # when buy_to_cover returned normally; only pass primary_id to avoid double-counting.
                ids = [primary_id] if primary_id else []
                return self._recover_exit_slice_fills(kite, symbol, leg_qty, ids, exit_ref_px)
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.error("[%s] Exit order failure for %s (%s): %s", self.mode, symbol, leg_reason, exc)
                placed_ids = [str(x) for x in (getattr(exc, "placed_order_ids", None) or [])]
                if getattr(exc, "unconfirmed_submit", False) or not placed_ids:
                    unconfirmed_exit["flag"] = True
                    self.state["exit_unconfirmed"] = True
                    self.save_state()
                return self._recover_exit_slice_fills(kite, symbol, leg_qty, placed_ids, exit_ref_px)

        fq1, px1 = _attempt_exit_leg(rem_qty, order_type, reason)
        if fq1 > 0:
            total_filled += fq1
            total_val += fq1 * px1
            rem_qty = max(0, rem_qty - fq1)

        if rem_qty > 0 and not non_terminal_exit["flag"]:
            need_esc = (order_type.upper() != "MARKET") or (total_filled == 0 and order_type.upper() == "MARKET")
            if need_esc and unconfirmed_exit["flag"] and self.mode == "LIVE":
                kite, (clean_ok, clean_err) = self._call_with_token_refresh(
                    kite,
                    lambda k: cancel_unconfirmed_working_orders(
                        self.order_manager,
                        symbol,
                        "BUY",
                        self._prod_filter() or "MIS",
                        k,
                        f"RBR-{self.mode} exit-esc",
                        log_prefix=f"[RBR-{self.mode}]",
                    ),
                )
                if not clean_ok:
                    logger.warning("[RBR-LIVE] %s; deferring fallback exit order.", clean_err or "unconfirmed BUY active")
                    need_esc = False
                else:
                    self.state["exit_unconfirmed"] = False
                    self.save_state()
                    kite, (flat_after, eff_rem) = self._call_with_token_refresh(
                        kite,
                        lambda k: reconcile_pre_exit_short(
                            k, symbol, rem_qty, label=f"RBR-{self.mode}", product=self._prod_filter() or None
                        ),
                    )
                    if flat_after:
                        if total_filled <= 0:
                            return self._finalize_already_flat(symbol, qty, entry_px, reason, ref_dt)
                        rem_qty = 0
                        need_esc = False
                    else:
                        rem_qty = min(rem_qty, eff_rem)
                        if rem_qty <= 0:
                            need_esc = False
            if need_esc and order_type.upper() != "MARKET":
                fq2, px2 = _attempt_exit_leg(rem_qty, "MARKET", f"{reason}_MARKET_ESC")
                if fq2 > 0:
                    total_filled += fq2
                    total_val += fq2 * px2
                    rem_qty = max(0, rem_qty - fq2)
            elif need_esc and total_filled == 0 and order_type.upper() == "MARKET":
                fq2, px2 = _attempt_exit_leg(rem_qty, "LIMIT", f"{reason}_LIMIT_FALLBACK")
                if fq2 > 0:
                    total_filled += fq2
                    total_val += fq2 * px2
                    rem_qty = max(0, rem_qty - fq2)

        if total_filled <= 0:
            return False

        avg_fill_px = round(total_val / total_filled, 2)
        prev_exit_qty = int(self.state.get("exit_filled_qty") or 0)
        prev_exit_px = float(self.state.get("exit_price") or 0.0) if prev_exit_qty > 0 else 0.0
        cum_exit_qty = prev_exit_qty + total_filled
        cum_exit_px = round(((prev_exit_qty * prev_exit_px) + (total_filled * avg_fill_px)) / cum_exit_qty, 2) if cum_exit_qty > 0 else avg_fill_px

        if rem_qty > 0:
            partial_pnl = round((entry_px - avg_fill_px) * total_filled, 2)
            self.state["quantity"] = rem_qty
            self.state["exit_filled_qty"] = cum_exit_qty
            self.state["exit_price"] = cum_exit_px
            self.state["realized_pnl"] = round(float(self.state.get("realized_pnl", 0.0)) + partial_pnl, 2)
            self.state["exit_pending_reason"] = reason
            self.save_state()
            self._append_ledger(symbol, total_filled, entry_px, avg_fill_px, f"{reason}_PARTIAL", partial_pnl, ref_dt)
            self._notify(format_orb_partial_exit(self.mode, symbol, total_filled, rem_qty))
            return False

        clear_order_slices(
            self.order_manager,
            self.state.get("entry_order_id"),
            self.state.get("exit_order_id"),
            *placed_exit_oids,
        )
        pnl = round((entry_px - avg_fill_px) * qty, 2)
        total_trade_pnl = round((entry_px - cum_exit_px) * cum_exit_qty, 2) if prev_exit_qty > 0 else pnl
        self.state.update({
            "status": "CLOSED",
            "quantity": 0,
            "exit_pending_reason": None,
            "exit_unconfirmed": False,
            "exit_order_id": None,
            "exit_order_ids": None,
            "exit_filled_qty": cum_exit_qty,
            "exit_price": cum_exit_px,
            "exit_time": ref_dt.strftime("%H:%M:%S"),
            "exit_reason": reason,
            "realized_pnl": round(float(self.state.get("realized_pnl", 0.0)) + pnl, 2),
        })
        self.save_state()
        record_exit_diagnostic(
            self.state_file.parent,
            {
                "desk": "ORB_OPTION_SELLER",
                "mode": self.mode,
                "symbol": symbol,
                "entry_price": entry_px,
                "exit_price": cum_exit_px,
                "pnl": total_trade_pnl,
                "reason": reason,
            },
        )
        self._append_ledger(symbol, qty, entry_px, avg_fill_px, reason, pnl, ref_dt)
        self._notify(format_orb_exit(self.mode, reason, symbol, cum_exit_qty, cum_exit_px, entry_px, total_trade_pnl))
        return True

    def _attempt_reversal_entry(
        self,
        *,
        kite: Any,
        instruments: List[Dict[str, Any]],
        prev_opt_type: str,
        range_high: float,
        range_low: float,
        fallback_spot: float,
        lots: int,
        skip_0_1_dte: bool,
        order_type: str,
        limit_buffer_pct: float,
        naive_now: datetime,
    ) -> bool:
        """Evaluate spot SL validity and submit a single intraday reversal entry."""
        rev_opt = "CE" if prev_opt_type == "PE" else "PE"
        rev_dir = "BEAR" if rev_opt == "CE" else "BULL"
        kite, fresh_spot = self._call_with_token_refresh(kite, lambda k: self._fetch_ltp(k, "NSE:NIFTY 50"))
        rev_spot = fresh_spot if fresh_spot > 0 else fallback_spot
        sl_already_breached = (
            (rev_opt == "CE" and rev_spot >= range_high)
            or (rev_opt == "PE" and rev_spot <= range_low)
        )
        if rev_spot <= 0 or sl_already_breached:
            if sl_already_breached:
                logger.info(
                    "[%s] Skipping reversal %s: spot %.2f already breached opposite SL (range %.2f-%.2f).",
                    self.mode,
                    rev_opt,
                    rev_spot,
                    range_low,
                    range_high,
                )
            self.state["reversal_pending"] = False
            self.state["reversal_retries"] = 0
            self.save_state()
            return False

        self.state["reversal_pending"] = True
        self.save_state()
        return self.enter_position(
            kite=kite,
            instruments=instruments,
            signal={
                "direction": rev_dir,
                "opt_type": rev_opt,
                "spot": rev_spot,
                "orb_high": range_high,
                "orb_low": range_low,
                "adx14": float(self.state.get("last_adx14") or 0.0),
                "rsi5": float(self.state.get("last_rsi5") or 50.0),
                "rsi15": float(self.state.get("last_rsi15") or 50.0),
                "bar_time": naive_now.strftime("%H:%M"),
            },
            lots=lots,
            skip_0_1_dte=skip_0_1_dte,
            order_type=order_type,
            limit_buffer_pct=limit_buffer_pct,
            now_dt=naive_now,
            is_reversal=True,
        )

    def _append_ledger(
        self,
        symbol: str,
        qty: int,
        entry_px: float,
        exit_px: float,
        reason: str,
        pnl: float,
        now_dt: Optional[datetime] = None,
    ) -> None:
        append_trade_ledger(
            {
                "date": self.state.get("date"),
                "desk": "ORB_OPTION_SELLER",
                "mode": self.mode,
                "direction": self.state.get("direction"),
                "instrument": symbol,
                "lots": self.state.get("lots"),
                "quantity": qty,
                "entry_price": entry_px,
                "exit_price": exit_px,
                "realized_pnl": pnl,
                "exit_reason": reason,
                "entry_time": self.state.get("entry_time"),
                "exit_time": (now_dt or _now_ist_naive()).strftime("%H:%M:%S"),
            },
            ledger_path=self.state_file.parent / "trade_ledger.csv",
        )

    def step(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        lots: int = 10,
        skip_0_1_dte: bool = False,
        max_loss_rs: float = 0.0,
        profit_target_rs: float = DEFAULT_ORB_PROFIT_TARGET_RS,
        entry_cutoff_time: time = time(15, 0),
        exit_cutoff_time: time = time(15, 10),
        use_trend_filters: bool = True,
        min_adx: float = 20.0,
        use_rsi_filter: bool = True,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        candle_buffer_sec: int = 5,
        skip_event_days: bool = True,
        dte0_trail_arm_decay_pct: float = DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT,
        dte0_trail_bounce_pct: float = DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT,
        mtm_step_lock_enabled: bool = DEFAULT_ORB_MTM_STEP_LOCK_ENABLED,
        mtm_step_lock_per_lot: Tuple[Tuple[float, float], ...] = DEFAULT_ORB_MTM_STEP_LOCK_PER_LOT,
        now_dt: Optional[datetime] = None,
    ) -> str:
        """Run one monitoring/execution cycle. Returns current state status."""
        now_dt = now_dt or _now_ist_naive()
        naive_now = _to_ist_naive(now_dt)
        now_t = naive_now.time()
        status = str(self.state.get("status") or "IDLE")

        if status == "ENTRY_PENDING":
            entry_oid = str(self.state.get("entry_order_id") or "")
            if self.mode == "LIVE" and entry_oid:
                register_order_slices(self.order_manager, entry_oid, self.state.get("entry_order_ids") or [])

                def _check_and_cancel_entry(_k: Any) -> Dict[str, Any]:
                    st = self.order_manager.get_order_status(entry_oid)
                    if str(st.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                        self.order_manager.cancel_order(entry_oid)
                        st = self.order_manager.get_order_status(entry_oid)
                    return st

                kite, est = self._call_with_token_refresh(kite, _check_and_cancel_entry)
                if str(est.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                    return "ENTRY_PENDING"
            elif self.mode == "LIVE" and self.state.get("symbol"):
                kite, (clean_ok, _) = self._call_with_token_refresh(
                    kite,
                    lambda k: cancel_unconfirmed_working_orders(
                        self.order_manager,
                        str(self.state["symbol"]),
                        "SELL",
                        self._prod_filter() or "MIS",
                        k,
                        f"RBR-{self.mode} entry-pending recovery",
                        log_prefix=f"[RBR-{self.mode}]",
                    ),
                )
                if not clean_ok:
                    return "ENTRY_PENDING"
            kite, adopted = self._call_with_token_refresh(
                kite,
                lambda k: self._adopt_broker_short(k, self.state.get("symbol")),
            )
            if adopted < 0:
                return "ENTRY_PENDING"
            clear_order_slices(self.order_manager, entry_oid)
            if adopted > 0:
                eff_lot_size = int(self.state.get("lot_size") or self.lot_size)
                self.state["status"] = "OPEN"
                self.state["entry_order_id"] = None
                self.state["entry_order_ids"] = None
                self.state["exit_filled_qty"] = 0
                self.state["exit_unconfirmed"] = False
                self.state["lots"] = max(1, adopted // max(1, eff_lot_size))
                self.state["quantity"] = adopted
                if self.state.get("peak_premium") is None:
                    self.state["peak_premium"] = float(self.state.get("entry_price") or 0.0)
                if self.state.get("trough_premium") is None:
                    self.state["trough_premium"] = float(self.state.get("entry_price") or 0.0)
                self.save_state()
                status = "OPEN"
            else:
                was_reversal = int(self.state.get("trades_today") or 0) > 1
                self.state.update({
                    "status": "CLOSED" if was_reversal else "IDLE",
                    "trades_today": 1 if was_reversal else 0,
                    "symbol": None,
                    "entry_order_id": None,
                    "entry_order_ids": None,
                    "quantity": 0,
                    "reversal_pending": False,
                    "trail_armed": False,
                    "peak_mtm": None,
                    "profit_lock_floor": None,
                    "profit_step_armed": False,
                })
                self.save_state()
                return str(self.state["status"])

        if status in ("CLOSED", "SKIPPED_EVENT_DAY"):
            if status == "CLOSED" and self.state.get("reversal_pending"):
                raw_rh = self.state.get("range_high")
                raw_rl = self.state.get("range_low")
                trades_today = int(self.state.get("trades_today") or 0)
                realized_pnl = float(self.state.get("realized_pnl") or 0.0)
                if (
                    trades_today == 1
                    and now_t < entry_cutoff_time
                    and now_t < exit_cutoff_time
                    and (max_loss_rs <= 0.0 or realized_pnl > -abs(max_loss_rs))
                    and (profit_target_rs <= 0.0 or realized_pnl < profit_target_rs)
                    and not bool(self.state.get("profit_step_armed"))
                    and raw_rh is not None
                    and raw_rl is not None
                ):
                    self._attempt_reversal_entry(
                        kite=kite,
                        instruments=instruments,
                        prev_opt_type=str(self.state.get("opt_type") or ""),
                        range_high=float(raw_rh),
                        range_low=float(raw_rl),
                        fallback_spot=float(self.state.get("spot_ltp") or 0.0),
                        lots=lots,
                        skip_0_1_dte=skip_0_1_dte,
                        order_type=order_type,
                        limit_buffer_pct=limit_buffer_pct,
                        naive_now=naive_now,
                    )
                    return str(self.state["status"])
                self.state["reversal_pending"] = False
                self.state["reversal_retries"] = 0
                self.save_state()
            return status

        if status == "IDLE":
            if skip_event_days:
                event_name = event_day_name(naive_now.date(), extra_file=self.event_file)
                if event_name:
                    self._notify(format_orb_skipped_event(event_name))
                    self.state.update({"status": "SKIPPED_EVENT_DAY", "exit_reason": f"EVENT_DAY: {event_name}"})
                    self.save_state()
                    return "SKIPPED_EVENT_DAY"

            if now_t < time(9, 30) or now_t >= entry_cutoff_time or now_t >= exit_cutoff_time:
                return "IDLE"

            cur_bar_start = naive_now.replace(minute=(naive_now.minute // 5) * 5, second=0, microsecond=0)
            elapsed_in_bar = (naive_now - cur_bar_start).total_seconds()
            if candle_buffer_sec > 0 and elapsed_in_bar < candle_buffer_sec:
                return "IDLE"
            if self._last_checked_bar_start == cur_bar_start:
                return "IDLE"

            kite, bars_df = self._call_with_token_refresh(kite, lambda k: self._fetch_recent_5m_bars(k, naive_now))
            if bars_df is None or bars_df.empty:
                return "IDLE"
            bounds = self._extract_range_bounds(bars_df, naive_now.date(), naive_now)
            if bounds is not None:
                rh_val, rl_val = bounds
                if self.state.get("range_high") != rh_val or self.state.get("range_low") != rl_val:
                    self.state["range_high"] = rh_val
                    self.state["range_low"] = rl_val
                    self.save_state()
            elif now_t >= time(9, 35) and self._warned_missing_range_date != naive_now.date():
                self._warned_missing_range_date = naive_now.date()
                logger.warning("[%s] Completed 09:20-09:30 range bars missing on %s; waiting for range data.", self.mode, naive_now.date())

            expected_prev_bar = cur_bar_start - timedelta(minutes=5)
            prev_bar_arrived = True
            if not bars_df.empty:
                ts_col = "date" if "date" in bars_df.columns else ("timestamps" if "timestamps" in bars_df.columns else bars_df.columns[0])
                bar_dts = pd.to_datetime(bars_df[ts_col])
                if bar_dts.dt.tz is not None:
                    bar_dts = bar_dts.dt.tz_convert(_IST).dt.tz_localize(None)
                completed_dts = bar_dts[bar_dts < cur_bar_start]
                prev_bar_arrived = not completed_dts.empty and completed_dts.max() >= expected_prev_bar
                if not prev_bar_arrived and elapsed_in_bar < max(candle_buffer_sec, 60):
                    return "IDLE"

            signal = self.evaluate_signal(
                bars_df,
                target_date=naive_now.date(),
                entry_cutoff_time=entry_cutoff_time,
                use_trend_filters=use_trend_filters,
                min_adx=min_adx,
                use_rsi_filter=use_rsi_filter,
                now_dt=naive_now,
                candle_buffer_sec=candle_buffer_sec,
            )
            if prev_bar_arrived:
                self._last_checked_bar_start = cur_bar_start
            if signal:
                self.enter_position(
                    kite=kite,
                    instruments=instruments,
                    signal=signal,
                    lots=lots,
                    skip_0_1_dte=skip_0_1_dte,
                    order_type=order_type,
                    limit_buffer_pct=limit_buffer_pct,
                    now_dt=naive_now,
                )
            return str(self.state["status"])

        if not self.reconcile_positions(kite, now_dt=naive_now):
            return "CLOSED"
        kite = self._sync_active_kite(kite)

        symbol = str(self.state["symbol"])
        entry_px = float(self.state["entry_price"])
        qty = int(self.state["quantity"])
        kite, cur_ltp = self._call_with_token_refresh(kite, lambda k: self._fetch_ltp(k, symbol))
        quote_ok = cur_ltp > 0
        if not quote_ok:
            cur_ltp = float(self.state.get("current_ltp") or entry_px)
        self.state["current_ltp"] = cur_ltp
        trail_triggered = False
        if quote_ok:
            observe_premium(self.state, cur_ltp)
            raw_peak = self.state.get("peak_premium")
            prev_peak = float(raw_peak) if (raw_peak is not None and float(raw_peak) > 0) else entry_px
            self.state["peak_premium"] = max(prev_peak, cur_ltp)
            prev_armed = bool(self.state.get("trail_armed") or False)
            updated_trough, updated_armed, trail_triggered = update_and_check_dte0_trail(
                entry_price=entry_px,
                cur_ltp=cur_ltp,
                trough_premium=self.state.get("trough_premium"),
                trail_armed=prev_armed,
                is_dte0=is_zero_dte(self.state.get("expiry"), naive_now.date()),
                arm_decay_pct=dte0_trail_arm_decay_pct,
                bounce_pct=dte0_trail_bounce_pct,
            )
            self.state["trough_premium"] = updated_trough
            self.state["trail_armed"] = updated_armed
            if not prev_armed and updated_armed:
                self.save_state()

        kite, spot_ltp = self._call_with_token_refresh(kite, lambda k: self._fetch_ltp(k, "NSE:NIFTY 50"))
        if spot_ltp > 0:
            self.state["spot_ltp"] = spot_ltp
        else:
            logger.warning("[%s] No valid spot quote for NSE:NIFTY 50; spot SL skipped this cycle.", self.mode)

        total_pnl = float(self.state.get("realized_pnl", 0.0)) + ((entry_px - cur_ltp) * qty if quote_ok else 0.0)
        step_lock_triggered = False
        if quote_ok:
            prev_step_armed = bool(self.state.get("profit_step_armed") or False)
            raw_prev_floor = self.state.get("profit_lock_floor")
            prev_floor = float(raw_prev_floor) if raw_prev_floor is not None else None
            raw_prev_peak_mtm = self.state.get("peak_mtm")
            prev_peak_mtm = float(raw_prev_peak_mtm) if raw_prev_peak_mtm is not None else None
            updated_peak_mtm, updated_lock_floor, updated_step_armed, step_lock_triggered = update_and_check_mtm_step_lock(
                total_pnl=total_pnl,
                peak_mtm=prev_peak_mtm,
                lock_floor=prev_floor,
                step_armed=prev_step_armed,
                lots=lots,
                steps_per_lot=mtm_step_lock_per_lot,
                enabled=mtm_step_lock_enabled,
            )
            self.state["peak_mtm"] = round(updated_peak_mtm, 2)
            self.state["profit_lock_floor"] = round(updated_lock_floor, 2) if updated_lock_floor is not None else None
            self.state["profit_step_armed"] = updated_step_armed
            floor_raised = updated_lock_floor is not None and (
                prev_floor is None or round(updated_lock_floor, 2) > round(prev_floor, 2)
            )
            if (not prev_step_armed and updated_step_armed) or floor_raised:
                logger.info(
                    "[%s] MTM Step-Lock %s: peak=Rs %.2f floor=Rs %.2f",
                    self.mode,
                    "ARMED" if not prev_step_armed else "RAISED",
                    updated_peak_mtm,
                    updated_lock_floor if updated_lock_floor is not None else 0.0,
                )
                self.save_state()

        immediate_reason: Optional[str] = None
        if now_t >= exit_cutoff_time:
            immediate_reason = "EOD_CUTOFF"
        elif quote_ok and max_loss_rs > 0 and total_pnl <= -abs(max_loss_rs):
            immediate_reason = "MAX_LOSS_CAP"
        elif quote_ok and profit_target_rs > 0 and total_pnl >= profit_target_rs:
            immediate_reason = "PROFIT_TARGET"
        elif quote_ok and step_lock_triggered:
            immediate_reason = "PROFIT_STEP_LOCK"

        if immediate_reason is not None:
            if self.state.get("exit_pending_reason") != immediate_reason:
                self.state["exit_pending_reason"] = immediate_reason
                self.save_state()
            self.exit_position(
                kite,
                immediate_reason,
                order_type=order_type,
                limit_buffer_pct=limit_buffer_pct,
                now_dt=naive_now,
            )
            return str(self.state["status"])

        raw_rh = self.state.get("range_high")
        raw_rl = self.state.get("range_low")
        opt_type = str(self.state.get("opt_type") or "")
        pending_exit = self.state.get("exit_pending_reason")
        stop_hit = False
        stop_reason = ""
        if spot_ltp > 0 and raw_rh is not None and raw_rl is not None:
            rh_val = float(raw_rh)
            rl_val = float(raw_rl)
            if opt_type == "PE" and spot_ltp <= rl_val:
                stop_hit, stop_reason = True, "SPOT_STOP_RL"
            elif opt_type == "CE" and spot_ltp >= rh_val:
                stop_hit, stop_reason = True, "SPOT_STOP_RH"

        target_exit_reason = str(pending_exit or stop_reason) if (pending_exit or stop_hit) else ""
        if not target_exit_reason and trail_triggered:
            target_exit_reason = "TRAIL_TROUGH_PCT"
        if target_exit_reason:
            if self.state.get("exit_pending_reason") != target_exit_reason:
                self.state["exit_pending_reason"] = target_exit_reason
                self.save_state()
            closed = self.exit_position(
                kite, target_exit_reason, order_type=order_type, limit_buffer_pct=limit_buffer_pct, now_dt=naive_now
            )
            trades_today = int(self.state.get("trades_today") or 0)
            realized_pnl = float(self.state.get("realized_pnl") or 0.0)
            can_reverse = (
                closed
                and target_exit_reason in ("SPOT_STOP_RL", "SPOT_STOP_RH")
                and trades_today == 1
                and now_t < entry_cutoff_time
                and now_t < exit_cutoff_time
                and (max_loss_rs <= 0.0 or realized_pnl > -abs(max_loss_rs))
                and (profit_target_rs <= 0.0 or realized_pnl < profit_target_rs)
                and not bool(self.state.get("profit_step_armed"))
            )
            if can_reverse and raw_rh is not None and raw_rl is not None:
                self._attempt_reversal_entry(
                    kite=kite,
                    instruments=instruments,
                    prev_opt_type=opt_type,
                    range_high=float(raw_rh),
                    range_low=float(raw_rl),
                    fallback_spot=spot_ltp if spot_ltp > 0 else float(self.state.get("spot_ltp") or 0.0),
                    lots=lots,
                    skip_0_1_dte=skip_0_1_dte,
                    order_type=order_type,
                    limit_buffer_pct=limit_buffer_pct,
                    naive_now=naive_now,
                )
        elif (py_time.time() - self._last_state_save_ts) >= 30.0:
            self.save_state()

        return str(self.state["status"])

    def run_loop(
        self,
        kite: Any,
        instruments: Optional[List[Dict[str, Any]]] = None,
        poll_seconds: int = 5,
        ignore_holidays: bool = False,
        **step_kwargs: Any,
    ) -> None:
        logger.info("Starting OrbOptionSellerDesk [%s] loop (poll=%ds)", self.mode, poll_seconds)
        caller_instruments = instruments
        active_instruments = instruments
        while True:
            try:
                now_dt = _now_ist_naive()
                market_open, _ = is_market_open(now_dt, ignore_holidays=ignore_holidays)
                if not market_open:
                    py_time.sleep(60)
                    continue

                today_str = now_dt.strftime("%Y-%m-%d")
                if self.state.get("date") != today_str:
                    self.state = OrbSellerState.empty(today_str, self.mode).to_dict()
                    self._last_checked_bar_start = None
                    self._last_reconcile_ts = 0.0
                    self._warned_missing_range_date = None
                    self.save_state()
                    if caller_instruments is None:
                        active_instruments = None

                if not active_instruments:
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

                status = self.step(kite, active_instruments, now_dt=now_dt, **step_kwargs)
                if status in ("CLOSED", "SKIPPED_EVENT_DAY"):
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
                else:
                    logger.exception("Error in ORB option seller step: %s", exc)
                py_time.sleep(poll_seconds)
