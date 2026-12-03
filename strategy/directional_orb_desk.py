"""30m ORB Directional NIFTY Option Selling Desk (100 OTM Naked, 50% SL)."""
import json
import logging
import os
import time as py_time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from kite.client import ensure_kite_session, is_token_error
from notifications.telegram import TelegramNotifier
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.holidays import is_market_open
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from strategy.option_chain import NIFTY_INDEX_TOKEN, resolve_target_expiry, get_active_strangle_symbols
from strategy.order_manager import OrderManager

logger = logging.getLogger("strategy.directional_orb")

NIFTY_INDEX_TOKEN = 256265
DEFAULT_LOT_SIZE = 65


def compute_rsi14(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder 14-period RSI on a price series."""
    s = series.astype(float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_mtf_rsi(df_5m: pd.DataFrame, now_dt: Optional[datetime] = None) -> pd.DataFrame:
    """
    Compute completed-candle 5m RSI(14) and 15m RSI(14) on 5m bars using prior days' history.
    Drops any still-forming 5m/15m bar when now_dt is provided.
    """
    df = df_5m.copy()
    ts_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else df.columns[0])
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_localize(None)

    if now_dt is not None:
        cur_5m_start = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
        df = df[df["dt"] < cur_5m_start]
    if df.empty:
        return df

    df = df.sort_values("dt").reset_index(drop=True)
    df["rsi5"] = compute_rsi14(df["close"], 14)

    # Resample to 15m completed bars (NSE 15m candles align to :15/:30/:45/:00 -> offset='15min' or origin='start_day')
    df_idx = df.set_index("dt")
    df_15m = df_idx.resample("15min").agg({"close": "last"}).dropna().reset_index()
    if now_dt is not None:
        cur_15m_start = now_dt.replace(minute=(now_dt.minute // 15) * 15, second=0, microsecond=0, tzinfo=None)
        df_15m = df_15m[df_15m["dt"] < cur_15m_start]

    if df_15m.empty:
        df["rsi15"] = 50.0
        return df

    df_15m["rsi15"] = compute_rsi14(df_15m["close"], 14)
    # A 15m bar starting at T closes at T + 15min; merge_asof on bar close time avoids lookahead
    df_15m["close_dt"] = df_15m["dt"] + pd.Timedelta(minutes=15)
    df["bar_close_dt"] = df["dt"] + pd.Timedelta(minutes=5)
    df = pd.merge_asof(
        df.sort_values("bar_close_dt"),
        df_15m[["close_dt", "rsi15"]].sort_values("close_dt"),
        left_on="bar_close_dt",
        right_on="close_dt",
        direction="backward",
    )
    df["rsi15"] = df["rsi15"].ffill().fillna(50.0)
    return df


def compute_adx14(df: pd.DataFrame) -> pd.Series:
    """Compute 14-period Wilder ADX on OHLC bars."""
    high, low, close_s = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    prev_close = close_s.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0)


class DirectionalOrbDesk:
    """
    Intraday NIFTY 50 Directional ORB Option Selling Desk.
    Default strategy: 30m ORB (09:15-09:45) + TWAP + EMA(9/21),
    100 OTM Naked Short Option, 50% SL with 30% decay cost-trailing,
    75% target decay, and 15:15 IST EOD square-off.
    """

    def __init__(
        self,
        order_manager: OrderManager,
        state_file: Optional[Path] = None,
        notifier: Optional[TelegramNotifier] = None,
        lot_size: int = DEFAULT_LOT_SIZE,
        regime_classifier: Optional[Any] = None,
        regime_file: Optional[Path | str] = None,
        event_file: Optional[Path | str] = None,
    ):
        self.order_manager = order_manager
        self.mode = order_manager.mode
        self.notifier = notifier
        self.lot_size = lot_size
        if isinstance(self.order_manager, OrderManager):
            self.order_manager.lot_size = max(1, int(lot_size))
        self._last_checked_bar_start: Optional[datetime] = None
        self._last_reconcile_ts: float = 0.0
        self._last_state_save_ts: float = 0.0

        data_dir = Path("data")
        default_name = (
            "directional_orb_paper_state.json"
            if self.mode == "PAPER"
            else "directional_orb_state.json"
        )
        self.state_file = Path(state_file) if state_file else (data_dir / default_name)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.regime_file = Path(regime_file) if regime_file is not None else (self.state_file.parent / "nifty_regime.json")
        self.regime_classifier = regime_classifier
        self.event_file = Path(event_file) if event_file is not None else DEFAULT_EVENT_FILE
        self.state: Dict[str, Any] = self._load_or_init_state()

    def _empty_state(self, today_str: str) -> Dict[str, Any]:
        return {
            "date": today_str,
            "mode": self.mode,
            "status": "IDLE",  # IDLE -> OPEN -> CLOSED
            "direction": None,
            "opt_type": None,
            "symbol": None,
            "strike": None,
            "expiry": None,
            "quantity": 0,
            "entry_price": 0.0,
            "current_ltp": 0.0,
            "trailed_to_cost": False,
            "entry_time": None,
            "exit_time": None,
            "exit_price": 0.0,
            "exit_reason": None,
            "realized_pnl": 0.0,
        }

    def _load_or_init_state(self) -> Dict[str, Any]:
        today_str = datetime.now().strftime("%Y-%m-%d")
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("date") == today_str and data.get("mode", self.mode) == self.mode:
                    return data
            except Exception as e:
                logger.warning("Failed to load state file %s: %s. Starting fresh.", self.state_file, e)
        return self._empty_state(today_str)

    def save_state(self) -> None:
        tmp_path = self.state_file.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp_path, self.state_file)
        self._last_state_save_ts = py_time.time()

    def _notify(self, msg: str) -> None:
        if self.notifier:
            try:
                self.notifier.send_message(msg)
            except Exception as e:
                logger.warning("Telegram notification failed: %s", e)

    def get_regime_decision(self, kite: Any, now_dt: Optional[datetime] = None) -> Tuple[Optional[str], Optional[str]]:
        """
        Check or evaluate the NIFTY regime for today.
        Returns (regime, direction) e.g. ('DIRECTIONAL', 'BULL') or (None, None).
        Reads the persisted regime file (09:45 morning run, no LLM) when present,
        otherwise falls back to the deterministic regime classifier.
        """
        ref_dt = now_dt or datetime.now()
        today = ref_dt.date()

        # 1. Check if state file already has today's decision
        if self.regime_file and self.regime_file.exists():
            try:
                data = json.loads(self.regime_file.read_text(encoding="utf-8"))
                ts = data.get("timestamp", "")
                if data.get("source") == "OPENING_RANGE_V1" and ts and datetime.fromisoformat(ts).date() == today:
                    regime = str(data.get("regime", "")).upper() or None
                    direction = str(data.get("direction", "")).upper() or None
                    return regime, direction
            except Exception as e:
                logger.warning("Error reading regime file %s: %s", self.regime_file, e)

        # 2. If classifier is provided, evaluate (deterministic regime via evaluate_0945).
        if self.regime_classifier is not None and kite is not None:
            try:
                dec = self.regime_classifier.evaluate_0945(kite=kite, now_dt=ref_dt)
                return dec.regime, dec.direction
            except Exception as e:
                logger.warning("Error evaluating regime via classifier: %s", e)

        return None, None

    def get_regime(self, kite: Any, now_dt: Optional[datetime] = None) -> Optional[str]:
        """
        Check or evaluate the NIFTY regime for today.
        Returns 'DIRECTIONAL', 'NON_DIRECTIONAL', 'CASH_SKIP', or None if disabled/unresolved.
        """
        regime, _ = self.get_regime_decision(kite, now_dt)
        return regime

    @staticmethod
    def evaluate_signal(
        bars_df: pd.DataFrame,
        target_date: Optional[date] = None,
        orb_end_time: time = time(9, 45),
        entry_cutoff_time: time = time(13, 30),
        min_adx: float = 20.0,
        max_orb_width_pct: float = 0.65,
        use_rsi_filter: bool = True,
        now_dt: Optional[datetime] = None,
        expected_direction: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluate completed 5m NIFTY bars for an ORB + TWAP + EMA(9/21) + ADX(14) + MTF RSI breakout signal.
        Drops any currently forming 5m/15m bar when now_dt is provided.
        Filters for expected_direction ('BULL' or 'BEAR') if specified by regime classifier.
        """
        if bars_df is None or bars_df.empty:
            return None

        df = compute_mtf_rsi(bars_df, now_dt=now_dt)
        if df.empty:
            return None

        df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
        df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
        df["adx14"] = compute_adx14(df)

        t_date = target_date or df["dt"].dt.date.max()
        day_df = df[df["dt"].dt.date == t_date].copy()
        if day_df.empty:
            return None

        day_df["tp"] = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
        day_df["twap"] = day_df["tp"].expanding().mean()

        orb_bars = day_df[day_df["dt"].dt.time < orb_end_time]
        if orb_bars.empty:
            return None
        orb_high = float(orb_bars["high"].max())
        orb_low = float(orb_bars["low"].min())
        orb_open = float(orb_bars.iloc[0]["open"])
        if max_orb_width_pct > 0 and orb_open > 0:
            orb_width_pct = ((orb_high - orb_low) / orb_open) * 100.0
            if orb_width_pct > max_orb_width_pct:
                return None

        post_orb = day_df[
            (day_df["dt"].dt.time >= orb_end_time)
            & (day_df["dt"].dt.time <= entry_cutoff_time)
        ]
        if post_orb.empty:
            return None

        latest = post_orb.iloc[-1]
        close = float(latest["close"])
        twap = float(latest["twap"])
        ema9 = float(latest["ema9"])
        ema21 = float(latest["ema21"])
        adx14 = float(latest["adx14"])
        rsi5 = float(latest["rsi5"])
        rsi15 = float(latest["rsi15"])

        if min_adx > 0 and adx14 < min_adx:
            return None

        if close > orb_high and close > twap and ema9 > ema21:
            if expected_direction and expected_direction.upper() == "BEAR":
                logger.info(
                    "[ORB] BULL breakout @ %s blocked by regime direction filter (expected %s)",
                    latest["dt"].strftime("%H:%M"), expected_direction,
                )
                return None
            if use_rsi_filter and not (rsi5 > rsi15 and rsi5 > 50.0):
                logger.info(
                    "[ORB] BULL breakout @ %s blocked by RSI | Spot=%.2f RSI5=%.2f RSI15=%.2f (need RSI5>RSI15 & >50)",
                    latest["dt"].strftime("%H:%M"), close, rsi5, rsi15,
                )
                return None
            logger.info(
                "[ORB] Signal SATISFIED (BULL) @ %s | Spot=%.2f ORB=[%.2f, %.2f] TWAP=%.2f ADX14=%.1f | RSI5=%.2f RSI15=%.2f (5m>15m & >50 OK)",
                latest["dt"].strftime("%H:%M"), close, orb_low, orb_high, twap, adx14, rsi5, rsi15,
            )
            return {
                "direction": "BULL",
                "opt_type": "PE",
                "spot": close,
                "orb_high": orb_high,
                "orb_low": orb_low,
                "twap": twap,
                "adx14": round(adx14, 1),
                "rsi5": round(rsi5, 1),
                "rsi15": round(rsi15, 1),
                "bar_time": latest["dt"].strftime("%H:%M"),
            }
        if close < orb_low and close < twap and ema9 < ema21:
            if expected_direction and expected_direction.upper() == "BULL":
                logger.info(
                    "[ORB] BEAR breakout @ %s blocked by regime direction filter (expected %s)",
                    latest["dt"].strftime("%H:%M"), expected_direction,
                )
                return None
            if use_rsi_filter and not (rsi5 < rsi15 and rsi5 < 50.0):
                logger.info(
                    "[ORB] BEAR breakout @ %s blocked by RSI | Spot=%.2f RSI5=%.2f RSI15=%.2f (need RSI5<RSI15 & <50)",
                    latest["dt"].strftime("%H:%M"), close, rsi5, rsi15,
                )
                return None
            logger.info(
                "[ORB] Signal SATISFIED (BEAR) @ %s | Spot=%.2f ORB=[%.2f, %.2f] TWAP=%.2f ADX14=%.1f | RSI5=%.2f RSI15=%.2f (5m<15m & <50 OK)",
                latest["dt"].strftime("%H:%M"), close, orb_low, orb_high, twap, adx14, rsi5, rsi15,
            )
            return {
                "direction": "BEAR",
                "opt_type": "CE",
                "spot": close,
                "orb_high": orb_high,
                "orb_low": orb_low,
                "twap": twap,
                "adx14": round(adx14, 1),
                "rsi5": round(rsi5, 1),
                "rsi15": round(rsi15, 1),
                "bar_time": latest["dt"].strftime("%H:%M"),
            }
        return None

    @staticmethod
    def should_exit_on_rsi(
        bars_df: pd.DataFrame,
        direction: str,
        now_dt: Optional[datetime] = None,
    ) -> bool:
        """Exit BULL when completed 5m RSI < 15m RSI; exit BEAR when completed 5m RSI > 15m RSI."""
        if bars_df is None or bars_df.empty:
            return False
        df = compute_mtf_rsi(bars_df, now_dt=now_dt)
        if df.empty:
            return False
        latest = df.iloc[-1]
        rsi5 = float(latest["rsi5"])
        rsi15 = float(latest["rsi15"])
        if direction == "BULL":
            return rsi5 < rsi15
        if direction == "BEAR":
            return rsi5 > rsi15
        return False

    @staticmethod
    def resolve_option_contract(
        instruments: List[Dict[str, Any]],
        spot: float,
        opt_type: str,
        otm_offset: int = 100,
        today_date: Optional[date] = None,
        exclude_symbols: Optional[Set[str]] = None,
    ) -> Tuple[str, float, date, int]:
        """Resolve exact NFO NIFTY option tradingsymbol, strike, expiry, and lot_size."""
        target_expiry = resolve_target_expiry(instruments, today_date=today_date, underlying="NIFTY")
        atm = round(spot / 50.0) * 50.0
        base_strike = atm - otm_offset if opt_type.upper() == "PE" else atm + otm_offset
        step_dir = -50.0 if opt_type.upper() == "PE" else 50.0
        excluded = {str(s).split(":")[-1].strip() for s in (exclude_symbols or set())}

        fallback_match = None
        for step in range(6):
            target_strike = base_strike + step * step_dir
            for inst in instruments:
                if (
                    inst.get("name") == "NIFTY"
                    and inst.get("instrument_type") == opt_type.upper()
                    and float(inst.get("strike", 0)) == float(target_strike)
                    and str(inst.get("expiry"))[:10] == str(target_expiry)
                ):
                    tsym = str(inst["tradingsymbol"])
                    symbol = f"NFO:{tsym}"
                    lot_size = int(inst.get("lot_size") or DEFAULT_LOT_SIZE)
                    if fallback_match is None:
                        fallback_match = (symbol, float(target_strike), target_expiry, lot_size)
                    if tsym not in excluded:
                        if step > 0:
                            logger.info(
                                "[ORB] Strike collision avoided with Strangle desk: shifted %s from %.0f to %.0f (%s)",
                                opt_type.upper(), base_strike, target_strike, symbol,
                            )
                        return symbol, float(target_strike), target_expiry, lot_size

        if fallback_match is not None:
            return fallback_match

        raise ValueError(
            f"Could not find NIFTY {int(base_strike)} {opt_type} for expiry {target_expiry}"
        )

    def _fetch_recent_5m_bars(self, kite: Any, now_dt: datetime) -> pd.DataFrame:
        start_dt = now_dt - timedelta(days=10)
        records = kite.historical_data(NIFTY_INDEX_TOKEN, start_dt, now_dt, "5minute")
        return pd.DataFrame(records)

    @staticmethod
    def _normalise_direction(value: Any) -> Optional[str]:
        """
        Map NiftyRegimeClassifier's vocabulary (BULLISH/BEARISH/NEUTRAL) onto the signal
        evaluator's (BULL/BEAR). The classifier can never emit BULL/BEAR, so comparing its
        raw output to those values meant the regime direction filter never fired.
        """
        if value is None:
            return None
        token = str(value).strip().upper()
        return {
            "BULLISH": "BULL",
            "BEARISH": "BEAR",
            "BULL": "BULL",
            "BEAR": "BEAR",
        }.get(token)

    def _fetch_ltp(self, kite: Any, symbol: str) -> float:
        """Return the last price, or 0.0 when the quote is missing/unusable.

        Never raises for a missing key: callers must treat 0.0 as "no quote" rather than
        as a tradable price.
        """
        data = kite.ltp([symbol])
        payload = data.get(symbol) or {} if isinstance(data, dict) else {}
        try:
            return float(payload.get("last_price") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _verify_order_fill(
        self,
        order_id: str,
        fallback_price: float,
        expected_qty: int,
        timeout_sec: int = 15,
    ) -> Tuple[bool, int, float, str]:
        """Poll OrderManager.get_order_status until filled, rejected, or timeout-cancelled."""
        if self.mode == "PAPER" or not order_id:
            st = self.order_manager.get_order_status(order_id) if order_id else {}
            fq = int(st.get("filled_quantity") or expected_qty)
            ap = float(st.get("average_price") or fallback_price)
            return True, fq, ap, "COMPLETE"

        deadline = py_time.time() + max(1, timeout_sec)
        while py_time.time() < deadline:
            st = self.order_manager.get_order_status(order_id)
            status = st.get("status", "UNKNOWN")
            fq = int(st.get("filled_quantity") or 0)
            ap = float(st.get("average_price") or fallback_price)
            if status == "COMPLETE":
                return (fq > 0), fq, ap, "COMPLETE"
            if status in ("REJECTED", "CANCELLED", "ERROR"):
                return (fq > 0), fq, ap, (st.get("status_message") or status)
            py_time.sleep(1)

        try:
            self.order_manager.cancel_order(order_id)
        except Exception as e:
            logger.warning("Cancel order %s on timeout failed: %s", order_id, e)
        st = self.order_manager.get_order_status(order_id)
        fq = int(st.get("filled_quantity") or 0)
        ap = float(st.get("average_price") or fallback_price)
        return (fq > 0), fq, ap, ("TIMEOUT_PARTIAL" if fq > 0 else "TIMEOUT_CANCELLED")

    def _adopt_broker_short(self, kite: Any, symbol: Optional[str]) -> int:
        """
        Absolute short quantity held at the broker for `symbol` (0 = confirmed flat,
        -1 = broker unreadable / unknown), adopting its average price into state.
        """
        if self.mode != "LIVE" or not symbol:
            return 0
        tsym = str(symbol).split(":")[-1]
        try:
            net = kite.positions().get("net", [])
        except Exception as e:
            if is_token_error(e):
                raise
            logger.error("[ORB] Could not read broker positions while resolving %s: %s", tsym, e)
            return -1
        short_qty = 0
        avg_px = 0.0
        for p in net:
            if p.get("tradingsymbol") == tsym:
                qty = int(p.get("quantity") or 0)
                if qty < 0:
                    short_qty = abs(qty)
                    avg_px = float(p.get("average_price") or 0.0)
        if short_qty > 0:
            self.state["quantity"] = short_qty
            if avg_px > 0:
                self.state["entry_price"] = avg_px
        return short_qty

    def reconcile_positions(self, kite: Any, now_dt: Optional[datetime] = None) -> bool:
        """
        In LIVE mode, verify OPEN position still exists in kite.positions().
        If manually closed in Zerodha, mark CLOSED (BROKER_RECONCILED) and persist JSON.
        Returns True if still open (or PAPER mode), False if closed externally.
        """
        if self.mode != "LIVE" or self.state.get("status") != "OPEN":
            return True
        now_ts = py_time.time()
        if (now_ts - self._last_reconcile_ts) < 60.0:
            return True
        self._last_reconcile_ts = now_ts

        symbol = self.state.get("symbol") or ""
        tsym = symbol.split(":")[-1]
        try:
            net_positions = kite.positions().get("net", [])
            broker_qty = sum(
                int(p.get("quantity") or 0)
                for p in net_positions
                if p.get("tradingsymbol") == tsym
            )
            if broker_qty == 0:
                now_dt = now_dt or datetime.now()
                entry_px = float(self.state.get("entry_price") or 0.0)
                open_qty = int(self.state.get("quantity") or 0)
                exit_px = float(self.state.get("current_ltp") or 0.0)
                if exit_px <= 0:
                    exit_px = entry_px
                reconciled_pnl = (
                    round((entry_px - exit_px) * open_qty, 2)
                    if (entry_px > 0 and open_qty > 0)
                    else 0.0
                )
                self.state.update({
                    "status": "CLOSED",
                    "quantity": 0,
                    "exit_price": exit_px,
                    "exit_time": now_dt.strftime("%H:%M:%S"),
                    "exit_reason": "BROKER_RECONCILED",
                    "realized_pnl": round(
                        float(self.state.get("realized_pnl", 0.0)) + reconciled_pnl, 2
                    ),
                })
                self.save_state()
                append_trade_ledger(
                    {
                        "date": self.state.get("date", ""),
                        "desk": "DESK4_ORB",
                        "mode": self.mode,
                        "direction": self.state.get("direction", ""),
                        "instrument": symbol,
                        "lots": self.state.get("lots", ""),
                        "quantity": open_qty,
                        "entry_time": self.state.get("entry_time", ""),
                        "exit_time": self.state.get("exit_time", ""),
                        "entry_price": entry_px,
                        "exit_price": exit_px,
                        "why_taken": self.state.get("why_taken", ""),
                        "exit_reason": "BROKER_RECONCILED",
                        "realized_pnl": reconciled_pnl,
                    },
                    ledger_path=self.state_file.parent / "trade_ledger.csv",
                )
                self._notify(
                    f"<b>[ORB-LIVE] BROKER RECONCILED</b>\n<code>{symbol}</code> has 0 qty in Kite. "
                    f"Marked CLOSED (estimated P&amp;L ₹{reconciled_pnl:+,.2f})."
                )
                return False
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("Broker position reconciliation skipped: %s", e)
        return True

    def enter_position(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        signal: Dict[str, Any],
        lots: int = 10,
        otm_offset: int = 100,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        leg_sl_pct: float = 0.50,
        max_loss_rs: float = 0.0,
    ) -> bool:
        """Sell the directional 100 OTM option leg and persist state."""
        resolve_kwargs: Dict[str, Any] = {
            "spot": signal["spot"],
            "opt_type": signal["opt_type"],
            "otm_offset": otm_offset,
            "today_date": datetime.now().date(),
        }
        peer_str_syms = get_active_strangle_symbols(self.state_file.parent, today_str=datetime.now().strftime("%Y-%m-%d"))
        if peer_str_syms:
            resolve_kwargs["exclude_symbols"] = peer_str_syms
        symbol, strike, expiry, inst_lot_size = self.resolve_option_contract(
            instruments,
            **resolve_kwargs,
        )
        if isinstance(self.order_manager, OrderManager):
            self.order_manager.lot_size = max(1, int(inst_lot_size))
        qty = lots * inst_lot_size
        ltp = self._fetch_ltp(kite, symbol)
        if ltp <= 0:
            logger.warning("Skipping entry: %s LTP is %.2f", symbol, ltp)
            return False

        # Persist the intent BEFORE sending the order. A crash (or an order_history error)
        # between the fill and the state write used to leave state IDLE while a short existed
        # at the broker, so the next bar sold the same breakout again.
        self.state.update({
            "status": "ENTRY_PENDING",
            "symbol": symbol,
            "strike": strike,
            "expiry": str(expiry),
            "direction": signal["direction"],
            "opt_type": signal["opt_type"],
            "lots": lots,
            "quantity": qty,
            "entry_price": ltp,
            "current_ltp": ltp,
            "entry_time": datetime.now().strftime("%H:%M:%S"),
        })
        self.save_state()

        order_res = self.order_manager.sell(
            symbol=symbol,
            quantity=qty,
            price=ltp,
            order_type=order_type,
            buffer_pct=limit_buffer_pct,
        )
        ok, filled_qty, fill_px, fill_msg = self._verify_order_fill(
            order_id=str(order_res.get("order_id") or ""),
            fallback_price=ltp,
            expected_qty=qty,
            timeout_sec=15,
        )
        if not ok or filled_qty <= 0:
            # The order status was unknown/unfilled. Ask the broker before assuming flat.
            adopted = self._adopt_broker_short(kite, symbol)
            if adopted > 0:
                logger.critical(
                    "[%s] Entry for %s reported '%s' but the broker holds a %d short. Adopting it as OPEN.",
                    self.mode, symbol, fill_msg, adopted,
                )
                filled_qty = adopted
                fill_px = float(self.state.get("entry_price") or ltp)
            elif adopted < 0:
                logger.critical(
                    "[%s] Entry status for %s is UNKNOWN (%s) and the broker book is unreadable; "
                    "keeping ENTRY_PENDING rather than risking a duplicate short.",
                    self.mode, symbol, fill_msg,
                )
                self._notify(f"<b>[ORB-{self.mode}] ENTRY UNRESOLVED</b>\n<code>{symbol}</code>: {fill_msg}\nBroker book unreadable - not trading until resolved.")
                return False
            else:
                logger.warning("[%s] Entry order %s not filled (%s). Broker confirms flat; staying IDLE.", self.mode, symbol, fill_msg)
                self.state.update({"status": "IDLE", "symbol": None, "quantity": 0})
                self.save_state()
                self._notify(f"<b>[ORB-{self.mode}] ENTRY FAILED</b>\n<code>{symbol}</code>: {fill_msg}")
                return False

        why_taken = (
            f"ORB {signal['direction']} @ {signal.get('bar_time', '')} | "
            f"Spot={signal['spot']:.1f} ORB=[{signal['orb_low']:.1f},{signal['orb_high']:.1f}] "
            f"TWAP={signal['twap']:.1f} ADX14={signal.get('adx14', 0):.1f} "
            f"RSI5={signal.get('rsi5', 0):.1f} RSI15={signal.get('rsi15', 0):.1f}"
        )
        self.state.update({
            "status": "OPEN",
            "direction": signal["direction"],
            "opt_type": signal["opt_type"],
            "symbol": symbol,
            "strike": strike,
            "expiry": str(expiry),
            "lots": lots,
            "quantity": filled_qty,
            "entry_price": fill_px,
            "current_ltp": fill_px,
            "trailed_to_cost": False,
            "entry_time": datetime.now().strftime("%H:%M:%S"),
            "why_taken": why_taken,
        })
        self.save_state()

        distance = fill_px * leg_sl_pct
        if max_loss_rs > 0:
            distance = min(distance, max_loss_rs / filled_qty)
        logger.info("[%s] %s effective initial stop: %.2f (+%.2f points), filled qty %d",
                    self.mode, symbol, fill_px + distance, distance, filled_qty)
        self._notify(
            f"<b>[ORB-{self.mode}] ENTRY {signal['direction']}</b>\n"
            f"Sold <code>{symbol}</code> x {filled_qty} @ ₹{fill_px:.2f}\n"
            f"Effective initial stop: {fill_px + distance:.2f} (+{distance:.2f} points)\n"
            f"Spot: {signal['spot']:.1f} | ORB: [{signal['orb_low']:.1f}, {signal['orb_high']:.1f}]\n"
            f"ADX14: {signal.get('adx14', 0):.1f} | RSI5: {signal.get('rsi5', 0):.1f} | RSI15: {signal.get('rsi15', 0):.1f}"
        )
        return True

    def _recover_exit_slice_fills(
        self,
        exc: Exception,
        symbol: str,
        entry_px: float,
        fallback_px: float,
        reason: str,
        call_pnl: float,
        total_filled: int,
        total_val: float,
    ) -> Tuple[bool, float, int, float, int]:
        """
        Inspect partial freeze-slice fills on buy_to_cover failure.
        Returns (completed, call_pnl, total_filled, total_val, rem_qty), persisting
        partial realized P&L and remaining quantity before callers re-raise when incomplete.
        """
        cur_open = int(self.state.get("quantity") or 0)
        placed = list(getattr(exc, "placed_order_ids", None) or [])
        newly_filled = 0
        slice_val = 0.0
        for failed_oid in placed:
            try:
                st = self.order_manager.get_order_status(str(failed_oid))
            except Exception as st_err:
                logger.warning("[ORB] Could not inspect slice %s status during exit recovery: %s", failed_oid, st_err)
                continue
            fq = int(st.get("filled_quantity") or 0)
            if fq <= 0:
                continue
            px = float(st.get("average_price") or 0.0) or fallback_px
            newly_filled += fq
            slice_val += fq * px

        if newly_filled <= 0:
            return False, call_pnl, total_filled, total_val, cur_open

        avg_slice_px = round(slice_val / newly_filled, 2)
        recorded_qty = min(newly_filled, cur_open) if cur_open > 0 else newly_filled
        slice_pnl = round((entry_px - avg_slice_px) * recorded_qty, 2)
        rem_qty = max(0, cur_open - recorded_qty)
        total_filled += recorded_qty
        total_val += recorded_qty * avg_slice_px
        call_pnl = round(call_pnl + slice_pnl, 2)

        self.state["realized_pnl"] = round(float(self.state.get("realized_pnl", 0.0)) + slice_pnl, 2)
        self.state["quantity"] = rem_qty
        if rem_qty == 0:
            return True, call_pnl, total_filled, total_val, 0

        record_exit_diagnostic(self.state_file.parent, {
            "desk": "ORB", "mode": self.mode, "date": self.state.get("date"),
            "symbol": symbol, "quantity": recorded_qty, "entry_price": entry_px,
            "entry_time": self.state.get("entry_time"), "exit_price": avg_slice_px,
            "reason": reason, "active_stop": self.state.get("active_stop"),
            "observed_high": self.state.get("observed_high"), "observed_low": self.state.get("observed_low"),
            "trigger_time": self.state.get("sample_time"), "trigger_quote": self.state.get("sample_quote"),
        })
        self.save_state()
        logger.critical(
            "[%s] Exit for %s partially filled %d qty across slices (%d remaining) before failing. Saved remainder.",
            self.mode, symbol, total_filled, rem_qty,
        )
        self._notify(
            f"🚨 <b>[ORB-{self.mode}] PARTIAL EXIT RECORDED</b>\n"
            f"<code>{symbol}</code> closed {recorded_qty} qty before slice failure ({rem_qty} remaining). Retrying remainder."
        )
        return False, call_pnl, total_filled, total_val, rem_qty

    def exit_position(
        self,
        kite: Any,
        reason: str,
        order_type: str = "MARKET",
        limit_buffer_pct: float = 0.05,
    ) -> float:
        """Square off the open option leg and mark CLOSED."""
        symbol = self.state["symbol"]
        qty = int(self.state["quantity"])
        entry_px = float(self.state["entry_price"])
        try:
            cur_ltp = self._fetch_ltp(kite, symbol)
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("[%s] Exit quote fetch failed for %s (%s); using last known price.", self.mode, symbol, e)
            cur_ltp = float(self.state.get("current_ltp") or entry_px)
        if cur_ltp <= 0:
            # A zero/missing quote must not block the exit; it is only a fallback reference
            # for the order price and fill verification.
            cur_ltp = float(self.state.get("current_ltp") or entry_px)

        if self.mode == "LIVE" and kite is not None and hasattr(kite, "positions"):
            tsym = str(symbol).split(":")[-1]
            try:
                net_positions = kite.positions().get("net", [])
                if isinstance(net_positions, list):
                    broker_qty = sum(
                        int(p.get("quantity") or 0)
                        for p in net_positions
                        if p.get("tradingsymbol") == tsym
                    )
                    if broker_qty >= 0:
                        now_dt = datetime.now()
                        reconciled_pnl = round((entry_px - cur_ltp) * qty, 2)
                        logger.warning(
                            "[LIVE] Pre-exit check: %s is already flat at broker (qty=%d); skipping %s exit order.",
                            symbol, broker_qty, reason,
                        )
                        self.state.update({
                            "status": "CLOSED",
                            "quantity": 0,
                            "exit_price": cur_ltp,
                            "exit_time": now_dt.strftime("%H:%M:%S"),
                            "exit_reason": "BROKER_RECONCILED",
                            "realized_pnl": round(float(self.state.get("realized_pnl", 0.0)) + reconciled_pnl, 2),
                        })
                        self.save_state()
                        append_trade_ledger(
                            {
                                "date": self.state.get("date", ""),
                                "desk": "DESK4_ORB",
                                "mode": self.mode,
                                "direction": self.state.get("direction", ""),
                                "instrument": symbol,
                                "lots": self.state.get("lots", ""),
                                "quantity": qty,
                                "entry_time": self.state.get("entry_time", ""),
                                "exit_time": self.state.get("exit_time", ""),
                                "entry_price": entry_px,
                                "exit_price": cur_ltp,
                                "why_taken": self.state.get("why_taken", ""),
                                "exit_reason": "BROKER_RECONCILED",
                                "realized_pnl": reconciled_pnl,
                            },
                            ledger_path=self.state_file.parent / "trade_ledger.csv",
                        )
                        self._notify(
                            f"<b>[ORB-LIVE] ALREADY FLAT AT BROKER</b>\n<code>{symbol}</code> has {broker_qty} qty in Kite. "
                            f"Skipped {reason} exit order; marked CLOSED (estimated P&amp;L ₹{reconciled_pnl:+,.2f})."
                        )
                        return reconciled_pnl
                    if abs(broker_qty) < qty:
                        logger.warning(
                            "[LIVE] Pre-exit check: %s broker short qty (%d) < state qty (%d); capping exit.",
                            symbol, abs(broker_qty), qty,
                        )
                        qty = abs(broker_qty)
            except Exception as e:
                if is_token_error(e):
                    raise
                logger.warning("[LIVE] Pre-exit broker check failed for %s (%s); proceeding with exit.", symbol, e)

        call_pnl = 0.0
        total_filled = 0
        total_val = 0.0
        rem_qty = qty

        try:
            buy_res = self.order_manager.buy_to_cover(
                symbol=symbol,
                quantity=qty,
                price=cur_ltp,
                reason=reason,
                order_type=order_type,
                buffer_pct=limit_buffer_pct,
            )
            _, filled_qty, first_px, _ = self._verify_order_fill(
                order_id=str(buy_res.get("order_id") or ""),
                fallback_price=cur_ltp,
                expected_qty=qty,
                timeout_sec=15,
            )
        except Exception as e:
            done, call_pnl, total_filled, total_val, rem_qty = self._recover_exit_slice_fills(
                e, symbol, entry_px, cur_ltp, reason, call_pnl, total_filled, total_val
            )
            if not done:
                raise
            filled_qty = 0
            first_px = cur_ltp

        if filled_qty > 0:
            first_pnl = round((entry_px - first_px) * filled_qty, 2)
            call_pnl = round(call_pnl + first_pnl, 2)
            total_filled += filled_qty
            total_val += filled_qty * first_px
            rem_qty = max(0, qty - filled_qty)
            self.state["realized_pnl"] = round(float(self.state.get("realized_pnl", 0.0)) + first_pnl, 2)
            self.state["quantity"] = rem_qty
            if rem_qty > 0:
                self.save_state()

        if rem_qty > 0:
            try:
                esc_res = self.order_manager.buy_to_cover(
                    symbol=symbol,
                    quantity=rem_qty,
                    price=cur_ltp,
                    reason=f"{reason}_MARKET_ESC",
                    order_type="MARKET",
                )
                _, esc_fq, esc_px, _ = self._verify_order_fill(
                    order_id=str(esc_res.get("order_id") or ""),
                    fallback_price=cur_ltp,
                    expected_qty=rem_qty,
                    timeout_sec=10,
                )
            except Exception as e:
                done, call_pnl, total_filled, total_val, rem_qty = self._recover_exit_slice_fills(
                    e, symbol, entry_px, cur_ltp, reason, call_pnl, total_filled, total_val
                )
                if not done:
                    raise
                esc_fq = 0
                esc_px = cur_ltp
            if esc_fq > 0:
                esc_pnl = round((entry_px - esc_px) * esc_fq, 2)
                call_pnl = round(call_pnl + esc_pnl, 2)
                total_filled += esc_fq
                total_val += esc_fq * esc_px
                rem_qty = max(0, rem_qty - esc_fq)
                self.state["realized_pnl"] = round(float(self.state.get("realized_pnl", 0.0)) + esc_pnl, 2)
                self.state["quantity"] = rem_qty

        exit_px = round(total_val / total_filled, 2) if total_filled > 0 else cur_ltp
        if total_filled > 0:
            record_exit_diagnostic(self.state_file.parent, {
                "desk": "ORB", "mode": self.mode, "date": self.state.get("date"),
                "symbol": symbol, "quantity": total_filled, "entry_price": entry_px,
                "entry_time": self.state.get("entry_time"), "exit_price": exit_px,
                "reason": reason, "active_stop": self.state.get("active_stop"),
                "observed_high": self.state.get("observed_high"), "observed_low": self.state.get("observed_low"),
                "trigger_time": self.state.get("sample_time"), "trigger_quote": self.state.get("sample_quote"),
            })
        if rem_qty > 0:
            self.state["quantity"] = rem_qty
            self.save_state()
            return call_pnl

        self.state.update({
            "status": "CLOSED",
            "quantity": 0,
            "current_ltp": exit_px,
            "exit_price": exit_px,
            "exit_time": datetime.now().strftime("%H:%M:%S"),
            "exit_reason": reason,
        })
        self.save_state()
        append_trade_ledger(
            {
                "date": self.state.get("date", ""),
                "desk": "DESK4_ORB",
                "mode": self.mode,
                "direction": self.state.get("direction", ""),
                "instrument": symbol,
                "lots": self.state.get("lots", ""),
                "quantity": total_filled,
                "entry_time": self.state.get("entry_time", ""),
                "exit_time": self.state.get("exit_time", ""),
                "entry_price": entry_px,
                "exit_price": exit_px,
                "why_taken": self.state.get("why_taken", ""),
                "exit_reason": reason,
                "realized_pnl": call_pnl,
            },
            ledger_path=self.state_file.parent / "trade_ledger.csv",
        )

        self._notify(
            f"<b>[ORB-{self.mode}] EXIT ({reason})</b>\n"
            f"Bought <code>{symbol}</code> x {total_filled} @ ₹{exit_px:.2f} (Entry: ₹{entry_px:.2f})\n"
            f"Realized P&amp;L: <b>₹{call_pnl:+,.2f}</b>"
        )
        return call_pnl

    def step(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        lots: int = 10,
        otm_offset: int = 100,
        leg_sl_pct: float = 0.50,
        trail_decay_pct: float = 0.30,
        target_decay_pct: float = 0.75,
        max_loss_rs: float = 0.0,
        orb_end_time: time = time(9, 45),
        entry_cutoff_time: time = time(13, 30),
        exit_cutoff_time: time = time(15, 15),
        min_adx: float = 20.0,
        max_orb_width_pct: float = 0.65,
        use_rsi_filter: bool = True,
        use_rsi_exit: bool = False,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        now_dt: Optional[datetime] = None,
        enforce_regime: bool = True,
        orb_buffer_sec: int = 0,
        candle_buffer_sec: int = 0,
        skip_event_days: bool = True,
    ) -> str:
        """Run one monitoring/execution cycle. Returns current state status."""
        now_dt = now_dt or datetime.now()
        now_t = now_dt.time()
        status = self.state.get("status", "IDLE")

        if status == "ENTRY_PENDING":
            # An entry was sent but never confirmed (crash, timeout, order_history error).
            # Resolve it against the broker before anything else so we cannot sell twice.
            adopted = self._adopt_broker_short(kite, self.state.get("symbol"))
            if adopted < 0:
                logger.critical("[ORB] Entry for %s is unresolved and the broker is unreadable; not trading.", self.state.get("symbol"))
                return "ENTRY_PENDING"
            if adopted > 0:
                self.state["status"] = "OPEN"
                self.state["quantity"] = adopted
                status = "OPEN"
                self.save_state()
                logger.critical("[ORB] Adopted an unconfirmed entry: %s short %d at the broker.", self.state.get("symbol"), adopted)
            else:
                logger.warning("[ORB] Pending entry for %s never filled; broker confirms flat.", self.state.get("symbol"))
                self.state.update({"status": "IDLE", "symbol": None, "quantity": 0})
                self.save_state()
                return "IDLE"

        if status in ("CLOSED", "SKIPPED_EVENT_DAY"):
            return status

        if status == "IDLE":
            if skip_event_days:
                event_name = event_day_name(now_dt.date(), extra_file=self.event_file)
                if event_name:
                    import html
                    logger.warning("[ORB] NIFTY event day (%s). Skipping new entries today.", event_name)
                    self._notify(
                        f"🛡️ <b>[ORB Skipped - Event Day]</b>\n"
                        f"Event: <b>{html.escape(event_name)}</b>\n"
                        f"Standing aside from new NIFTY ORB entries today."
                    )
                    self.state.update({
                        "status": "SKIPPED_EVENT_DAY",
                        "exit_reason": f"EVENT_DAY: {event_name}",
                    })
                    self.save_state()
                    return "SKIPPED_EVENT_DAY"

            if orb_buffer_sec > 0:
                orb_effective_dt = datetime.combine(now_dt.date(), orb_end_time) + timedelta(seconds=orb_buffer_sec)
                if now_dt < orb_effective_dt:
                    return "IDLE"
            elif now_t < orb_end_time:
                return "IDLE"

            if now_t > entry_cutoff_time or now_t >= exit_cutoff_time:
                return "IDLE"

            if candle_buffer_sec > 0:
                if (now_dt.minute % 5 == 0) and (now_dt.second < candle_buffer_sec):
                    return "IDLE"

            cur_bar_start = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
            if self._last_checked_bar_start == cur_bar_start:
                return "IDLE"
            # NOTE: the bar is marked as checked only AFTER the bars are fetched and the
            # signal evaluated (below). Marking it here meant one transient historical-data
            # failure consumed the whole 5-minute bar and the breakout was never actionable.

            expected_direction = None
            if enforce_regime:
                regime, pred_direction = self.get_regime_decision(kite, now_dt)
                if regime != "DIRECTIONAL":
                    logger.info(
                        "[ORB] Breakout scan skipped: Market regime is '%s' (only DIRECTIONAL permitted)",
                        regime,
                    )
                    return "IDLE"
                if regime == "DIRECTIONAL" and pred_direction:
                    # Deterministic regime direction (BULLISH/BEARISH -> BULL/BEAR) from the
                    # 09:45 opening-range + ADX rules. No LLM call at entry time.
                    expected_direction = self._normalise_direction(pred_direction)

            bars_df = self._fetch_recent_5m_bars(kite, now_dt)
            signal = self.evaluate_signal(
                bars_df,
                target_date=now_dt.date(),
                orb_end_time=orb_end_time,
                entry_cutoff_time=entry_cutoff_time,
                min_adx=min_adx,
                max_orb_width_pct=max_orb_width_pct,
                use_rsi_filter=use_rsi_filter,
                now_dt=now_dt,
                expected_direction=expected_direction,
            )
            # Evaluation completed successfully: this bar is now consumed.
            self._last_checked_bar_start = cur_bar_start
            if signal:
                self.enter_position(
                    kite=kite,
                    instruments=instruments,
                    signal=signal,
                    lots=lots,
                    leg_sl_pct=leg_sl_pct,
                    max_loss_rs=max_loss_rs,
                    otm_offset=otm_offset,
                    order_type=order_type,
                    limit_buffer_pct=limit_buffer_pct,
                )
            return self.state["status"]

        if not self.reconcile_positions(kite, now_dt=now_dt):
            return "CLOSED"

        # Manage OPEN position
        symbol = self.state["symbol"]
        entry_px = float(self.state["entry_price"])
        qty = int(self.state["quantity"])
        quote_ok = False
        cur_ltp = 0.0
        try:
            cur_ltp = self._fetch_ltp(kite, symbol)
            quote_ok = cur_ltp > 0
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("[%s] Could not fetch LTP for %s: %s", self.mode, symbol, e)
        if not quote_ok:
            # Fall back to the last known price for record-keeping only. SL/target checks are
            # skipped below (a stale/zero price must never fabricate a target or stop trigger),
            # but the EOD cutoff must still fire: an exit cannot depend on a working quote.
            cur_ltp = float(self.state.get("current_ltp") or entry_px)
            logger.warning(
                "[%s] No valid quote for %s; skipping SL/target this cycle, EOD exit still armed.",
                self.mode, symbol,
            )
        self.state["current_ltp"] = cur_ltp

        if not self.state.get("trailed_to_cost") and quote_ok and cur_ltp <= entry_px * (1.0 - trail_decay_pct):
            self.state["trailed_to_cost"] = True
            self.save_state()
            logger.info("[%s] %s decayed >= %.0f%%; SL trailed to cost ₹%.2f", self.mode, symbol, trail_decay_pct * 100, entry_px)

        sl_px = entry_px if self.state.get("trailed_to_cost") else entry_px * (1.0 + leg_sl_pct)
        self.state["active_stop"] = min(sl_px, entry_px + max_loss_rs / qty) if max_loss_rs > 0 and qty > 0 else sl_px
        self.state["sample_time"] = now_dt.isoformat()
        self.state["sample_quote"] = cur_ltp if quote_ok else None
        if quote_ok:
            observe_premium(self.state, cur_ltp)
        target_px = entry_px * (1.0 - target_decay_pct)
        unrealized_pnl = (entry_px - cur_ltp) * qty

        if now_t >= exit_cutoff_time:
            self.exit_position(kite, "EOD_CUTOFF", order_type="MARKET", limit_buffer_pct=limit_buffer_pct)
        elif quote_ok and max_loss_rs > 0 and unrealized_pnl <= -abs(max_loss_rs):
            self.exit_position(kite, "MAX_LOSS_CAP", order_type="MARKET", limit_buffer_pct=limit_buffer_pct)
        elif quote_ok and cur_ltp >= sl_px:
            reason = "COST_TRAIL_SL" if self.state.get("trailed_to_cost") else "LEG_SL"
            self.exit_position(kite, reason, order_type="MARKET", limit_buffer_pct=limit_buffer_pct)
        elif quote_ok and cur_ltp <= target_px:
            self.exit_position(kite, "TARGET_DECAY", order_type=order_type, limit_buffer_pct=limit_buffer_pct)
        else:
            if use_rsi_exit:
                cur_bar_start = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
                if self._last_checked_bar_start != cur_bar_start:
                    self._last_checked_bar_start = cur_bar_start
                    bars_df = self._fetch_recent_5m_bars(kite, now_dt)
                    if self.should_exit_on_rsi(bars_df, self.state.get("direction", ""), now_dt=now_dt):
                        self.exit_position(kite, "RSI_REVERSAL", order_type=order_type, limit_buffer_pct=limit_buffer_pct)
                        return self.state["status"]
            if (py_time.time() - self._last_state_save_ts) >= 30.0:
                self.save_state()

        return self.state["status"]

    def run_loop(
        self,
        kite: Any,
        poll_seconds: int = 5,
        ignore_holidays: bool = False,
        **step_kwargs: Any,
    ) -> None:
        """Continuous intraday daemon loop with market-hours and holiday guards."""
        instruments = None
        while True:
            now_dt = datetime.now()
            market_open, market_reason = is_market_open(now_dt, ignore_holidays=ignore_holidays)
            if not market_open:
                # is_market_open() returns (bool, reason); treating the tuple as a bool made
                # this guard always-false, so the daemon polled Kite around the clock.
                py_time.sleep(60)
                continue

            today_str = now_dt.strftime("%Y-%m-%d")
            if self.state.get("date") != today_str:
                self.state = self._empty_state(today_str)
                self._last_checked_bar_start = None
                self._last_reconcile_ts = 0.0
                self.save_state()
                instruments = None

            if instruments is None:
                try:
                    instruments = kite.instruments("NFO")
                except Exception as e:
                    if is_token_error(e):
                        kite = ensure_kite_session(kite, force_login=False)
                        self.order_manager.kite = kite if self.mode == "LIVE" else None
                        instruments = kite.instruments("NFO")
                    else:
                        logger.error("Failed to fetch NFO instruments: %s", e)
                        py_time.sleep(poll_seconds)
                        continue

            try:
                status = self.step(kite=kite, instruments=instruments, now_dt=now_dt, **step_kwargs)
                if status in ("CLOSED", "SKIPPED_EVENT_DAY"):
                    py_time.sleep(60)
                    continue
            except Exception as e:
                if is_token_error(e):
                    kite = ensure_kite_session(kite, force_login=False)
                    self.order_manager.kite = kite if self.mode == "LIVE" else None
                else:
                    logger.exception("Error in DirectionalOrbDesk step: %s", e)

            py_time.sleep(poll_seconds)
