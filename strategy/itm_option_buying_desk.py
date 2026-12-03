"""NIFTY 5m Deep-ITM Option-Buying Desk (4-Strike ITM, 3-Bar Swing Trailing SL, Max 2 Trades/Day).

Takes live 5m index candles & option quotes from Zerodha Kite Connect and executes
BUY (entry) / SELL (exit) option orders via OrderManager with full crash recovery,
partial-fill verification, freeze-limit slicing support, and broker reconciliation.
"""
from __future__ import annotations

import json
import logging
import os
import time as py_time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from kite.client import ensure_kite_session, is_token_error
from notifications.telegram import TelegramNotifier
from strategy.event_calendar import DEFAULT_EVENT_FILE, event_day_name
from strategy.holidays import is_market_open
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from strategy.option_chain import (
    NIFTY_INDEX_TOKEN,
    _normalize_date,
    get_active_orb_symbols,
    get_active_strangle_symbols,
    resolve_target_expiry,
)
from strategy.order_manager import OrderManager

logger = logging.getLogger("strategy.itm_buying")

DEFAULT_LOT_SIZE = 65
DEFAULT_ITM_OFFSET = 200  # 4 strikes ITM (~0.80 delta)
DEFAULT_STATE_FILE = Path(__file__).resolve().parent.parent / "data" / "itm_buying_state.json"
TERMINAL_ORDER_STATES = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})


def select_itm_strike(
    spot: float,
    side: str,
    itm_offset: int = DEFAULT_ITM_OFFSET,
    step: int = 50,
) -> int:
    """Select deep ITM strike (~0.80 delta): spot - offset for CE, spot + offset for PE."""
    atm = int(round(spot / step) * step)
    if side.upper() == "LONG":
        return atm - itm_offset
    return atm + itm_offset


class ITMOptionBuyingDesk:
    """Live/Paper NIFTY 5m Deep-ITM Option-Buying Desk."""

    def __init__(
        self,
        order_manager: OrderManager,
        state_file: Optional[Path] = None,
        notifier: Optional[TelegramNotifier] = None,
        event_file: Optional[Path] = None,
    ) -> None:
        self.order_manager = order_manager
        self.mode = order_manager.mode  # "PAPER" or "LIVE"
        self.state_file = Path(state_file) if state_file is not None else DEFAULT_STATE_FILE
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.notifier = notifier
        self.event_file = Path(event_file) if event_file is not None else DEFAULT_EVENT_FILE
        self._last_checked_bar_start: Optional[datetime] = None
        self._last_trail_bar_start: Optional[datetime] = None
        self._last_reconcile_ts: float = 0.0
        self._warned_missing_orb: set = set()
        self._last_state_save_ts: float = 0.0
        self.state: Dict[str, Any] = self._load_or_init_state()

    @staticmethod
    def _empty_state(today_str: str, mode: str) -> Dict[str, Any]:
        return {
            "date": today_str,
            "mode": mode,
            "status": "IDLE",  # IDLE | ENTRY_PENDING | OPEN | CLOSED | SKIPPED_EVENT_DAY | SKIPPED_EXPIRY
            "trades_today": 0,
            "orb_high": None,
            "orb_low": None,
            "direction": None,  # LONG | SHORT
            "opt_type": None,   # CE | PE
            "symbol": None,
            "strike": None,
            "expiry": None,
            "lots": 0,
            "lot_size": DEFAULT_LOT_SIZE,
            "quantity": 0,
            "entry_order_id": None,
            "exit_order_id": None,
            "entry_counted": False,
            "exiting_reason": None,
            "entry_price": 0.0,
            "current_ltp": 0.0,
            "entry_spot": 0.0,
            "sl_spot": 0.0,
            "entry_time": None,
            "why_taken": "",
            "observed_high": 0.0,
            "observed_low": 0.0,
            "exit_time": None,
            "exit_price": 0.0,
            "exit_reason": None,
            "realized_pnl": 0.0,
        }

    def _load_or_init_state(self) -> Dict[str, Any]:
        today_str = datetime.now().strftime("%Y-%m-%d")
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if data.get("date") == today_str and data.get("mode", self.mode) == self.mode:
                    return data
            except Exception as e:
                logger.warning("Failed to load state file %s (%s). Starting fresh.", self.state_file, e)
        return self._empty_state(today_str, self.mode)

    def save_state(self) -> None:
        tmp_path = self.state_file.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_file)
        self._last_state_save_ts = py_time.time()

    def _notify(self, msg: str) -> None:
        if self.notifier:
            try:
                self.notifier.send_message(msg)
            except Exception as e:
                logger.warning("Telegram notification failed: %s", e)

    @staticmethod
    def _prepare_completed_today_bars(
        bars_df: pd.DataFrame,
        target_date: Optional[date] = None,
        now_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Normalize Kite 5m bars, drop any still-forming 5m bar when now_dt is supplied,
        and filter to target_date sorted chronologically.
        """
        if bars_df is None or bars_df.empty:
            return pd.DataFrame()
        df = bars_df.copy()
        ts_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else df.columns[0])
        df["dt"] = pd.to_datetime(df[ts_col])
        if df["dt"].dt.tz is not None:
            try:
                df["dt"] = df["dt"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            except TypeError:
                df["dt"] = df["dt"].dt.tz_localize(None)

        if now_dt is not None:
            ref_naive = now_dt.replace(tzinfo=None)
            cur_5m_start = ref_naive.replace(minute=(ref_naive.minute // 5) * 5, second=0, microsecond=0)
            df = df[df["dt"] < cur_5m_start]
        if df.empty:
            return pd.DataFrame()

        t_date = target_date or df["dt"].dt.date.max()
        day_df = df[df["dt"].dt.date == t_date].sort_values("dt").reset_index(drop=True)
        return day_df

    @staticmethod
    def evaluate_signal(
        bars_df: Optional[pd.DataFrame] = None,
        target_date: Optional[date] = None,
        now_dt: Optional[datetime] = None,
        entry_cutoff_time: time = time(15, 0),
        day_df: Optional[pd.DataFrame] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluate completed 5m NIFTY bars for the opening 5m candle (09:15) breakout:
          - Requires today's 09:15 bar to exist and at least 1 post-09:15 completed bar.
          - LONG:  latest completed high > orb_high and close > open -> Buy ITM CE
          - SHORT: latest completed low < orb_low and close < open   -> Buy ITM PE
          - Initial SL: 3-bar swing low (LONG) or 3-bar swing high (SHORT).
        """
        if day_df is None:
            day_df = ITMOptionBuyingDesk._prepare_completed_today_bars(bars_df, target_date=target_date, now_dt=now_dt)
        if day_df.empty or len(day_df) < 2:
            return None

        first_bar = day_df.iloc[0]
        if first_bar["dt"].time() != time(9, 15):
            return None

        orb_high = float(first_bar["high"])
        orb_low = float(first_bar["low"])
        latest = day_df.iloc[-1]
        if latest["dt"].time() > entry_cutoff_time:
            return None

        lookback = day_df.iloc[max(0, len(day_df) - 3) :]
        open_px = float(latest["open"])
        high_px = float(latest["high"])
        low_px = float(latest["low"])
        close_px = float(latest["close"])
        bar_time = latest["dt"].strftime("%H:%M")

        if high_px > orb_high and close_px > open_px:
            sl_spot = float(lookback["low"].min())
            return {
                "side": "LONG",
                "opt_type": "CE",
                "spot": close_px,
                "orb_high": orb_high,
                "orb_low": orb_low,
                "sl_spot": sl_spot,
                "bar_time": bar_time,
                "bar_dt": latest["dt"],
            }
        if low_px < orb_low and close_px < open_px:
            sl_spot = float(lookback["high"].max())
            return {
                "side": "SHORT",
                "opt_type": "PE",
                "spot": close_px,
                "orb_high": orb_high,
                "orb_low": orb_low,
                "sl_spot": sl_spot,
                "bar_time": bar_time,
                "bar_dt": latest["dt"],
            }
        return None

    @staticmethod
    def compute_trailing_sl(
        bars_df: Optional[pd.DataFrame] = None,
        side: str = "LONG",
        current_sl: float = 0.0,
        target_date: Optional[date] = None,
        now_dt: Optional[datetime] = None,
        day_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[float, Optional[datetime]]:
        """
        Compute updated 3-bar swing trailing SL from completed 5m bars.
        Returns (new_sl, latest_completed_bar_dt).
        """
        if day_df is None:
            day_df = ITMOptionBuyingDesk._prepare_completed_today_bars(bars_df, target_date=target_date, now_dt=now_dt)
        if day_df.empty or len(day_df) < 3:
            latest_dt = day_df.iloc[-1]["dt"] if not day_df.empty else None
            return current_sl, latest_dt
        lookback = day_df.iloc[-3:]
        latest_dt = day_df.iloc[-1]["dt"]
        if side.upper() == "LONG":
            return max(current_sl, float(lookback["low"].min())), latest_dt
        return min(current_sl, float(lookback["high"].max())), latest_dt

    @staticmethod
    def resolve_option_contract(
        instruments: List[Dict[str, Any]],
        spot: float,
        side: str,
        itm_offset: int = DEFAULT_ITM_OFFSET,
        today_date: Optional[date] = None,
        exclude_symbols: Optional[Set[str]] = None,
    ) -> Tuple[str, float, date, int]:
        """
        Resolve exact NFO NIFTY deep-ITM option tradingsymbol, strike, expiry, and lot_size.
        Falls back up to 5 strikes closer to ATM if exact strike is missing or held by peer desks.
        """
        target_expiry = resolve_target_expiry(instruments, today_date=today_date, underlying="NIFTY")
        opt_type = "CE" if side.upper() == "LONG" else "PE"
        base_strike = float(select_itm_strike(spot, side, itm_offset=itm_offset, step=50))
        # On collision, step DEEPER ITM (-50 for CE, +50 for PE) so delta stays >= 0.80
        step_dir = -50.0 if opt_type == "CE" else 50.0
        excluded = {str(s).split(":")[-1].strip() for s in (exclude_symbols or set())}

        fallback_match = None
        for step in range(6):
            target_strike = base_strike + step * step_dir
            for inst in instruments:
                if (
                    inst.get("name") == "NIFTY"
                    and inst.get("instrument_type") == opt_type
                    and float(inst.get("strike", 0)) == float(target_strike)
                    and _normalize_date(inst.get("expiry")) == target_expiry
                ):
                    tsym = str(inst["tradingsymbol"])
                    symbol = f"NFO:{tsym}"
                    lot_size = int(inst.get("lot_size") or DEFAULT_LOT_SIZE)
                    if fallback_match is None:
                        fallback_match = (symbol, float(target_strike), target_expiry, lot_size)
                    if tsym not in excluded:
                        if step > 0:
                            logger.info(
                                "[ITM] Strike collision avoided: shifted %s from %.0f to %.0f (%s)",
                                opt_type, base_strike, target_strike, symbol,
                            )
                        return symbol, float(target_strike), target_expiry, lot_size

        if fallback_match is not None:
            return fallback_match

        raise ValueError(f"Could not find NIFTY {int(base_strike)} {opt_type} for expiry {target_expiry}")

    def _fetch_today_5m_bars(self, kite: Any, now_dt: datetime) -> pd.DataFrame:
        from_dt = datetime.combine(now_dt.date(), time(9, 15)) - timedelta(minutes=5)
        records = kite.historical_data(NIFTY_INDEX_TOKEN, from_dt, now_dt, "5minute")
        return pd.DataFrame(records) if records else pd.DataFrame()

    def _fetch_ltp(self, kite: Any, symbol: str) -> float:
        data = kite.ltp([symbol])
        payload = data.get(symbol) or {} if isinstance(data, dict) else {}
        try:
            return float(payload.get("last_price") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _fetch_ltp_and_spread(self, kite: Any, symbol: str) -> Tuple[float, Optional[float]]:
        """Fetch LTP and top-of-book bid-ask spread (None if order depth is unavailable)."""
        if hasattr(kite, "quote"):
            try:
                q_data = kite.quote([symbol])
                if isinstance(q_data, dict) and symbol in q_data and isinstance(q_data[symbol], dict):
                    payload = q_data[symbol]
                    ltp = float(payload.get("last_price") or 0.0)
                    depth = payload.get("depth") or {}
                    buys = depth.get("buy") or []
                    sells = depth.get("sell") or []
                    if buys and sells:
                        bid = float(buys[0].get("price") or 0.0)
                        ask = float(sells[0].get("price") or 0.0)
                        if bid > 0 and ask >= bid:
                            return ltp, round(ask - bid, 2)
                    if ltp > 0:
                        return ltp, None
            except Exception as e:
                if is_token_error(e):
                    raise
                logger.debug("[ITM] quote() fallback to ltp() for %s: %s", symbol, e)
        return self._fetch_ltp(kite, symbol), None

    def _read_broker_long_qty(self, kite: Any, symbol: str) -> Optional[int]:
        """Return net broker quantity for symbol, or None if unavailable."""
        if self.mode != "LIVE" or kite is None or not hasattr(kite, "positions"):
            return None
        tsym = str(symbol).split(":")[-1]
        try:
            net_positions = kite.positions().get("net", [])
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("[ITM] Could not read broker positions for %s: %s", tsym, e)
            return None
        if not isinstance(net_positions, list):
            return None
        return sum(int(p.get("quantity") or 0) for p in net_positions if p.get("tradingsymbol") == tsym)

    def _verify_order_fill(
        self,
        order_id: str,
        fallback_price: float,
        expected_qty: int,
        timeout_sec: int = 15,
    ) -> Tuple[bool, int, float, str]:
        """Poll OrderManager.get_order_status until terminal, or cancel and wait briefly for final state."""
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
            logger.warning("[ITM] Cancel order %s on timeout failed: %s", order_id, e)

        # Wait briefly until cancelled order reaches a terminal state so cumulative fill is exact
        st = self.order_manager.get_order_status(order_id)
        for _ in range(3):
            if st.get("status") in TERMINAL_ORDER_STATES:
                break
            py_time.sleep(0.5)
            st = self.order_manager.get_order_status(order_id)

        fq = int(st.get("filled_quantity") or 0)
        ap = float(st.get("average_price") or fallback_price)
        final_status = str(st.get("status") or "UNKNOWN")
        if final_status == "COMPLETE":
            return (fq > 0), fq, ap, "COMPLETE"
        prefix = "TIMEOUT_PARTIAL_" if fq > 0 else "TIMEOUT_"
        tag = final_status if final_status in TERMINAL_ORDER_STATES else f"NONTERMINAL_{final_status}"
        return (fq > 0), fq, ap, f"{prefix}{tag}"

    def _adopt_broker_long(self, kite: Any, symbol: Optional[str]) -> int:
        """
        Return positive long quantity held at the broker for `symbol` (0 = confirmed flat,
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
            logger.error("[ITM] Could not read broker positions while resolving %s: %s", tsym, e)
            return -1
        long_qty = 0
        avg_px = 0.0
        for p in net:
            if p.get("tradingsymbol") == tsym:
                qty = int(p.get("quantity") or 0)
                if qty > 0:
                    long_qty += qty
                    if float(p.get("average_price") or 0.0) > 0:
                        avg_px = float(p.get("average_price"))
        if long_qty > 0:
            self.state["quantity"] = long_qty
            if avg_px > 0:
                self.state["entry_price"] = avg_px
        return long_qty

    def _write_ledger_and_diag(
        self,
        exit_px: float,
        qty: int,
        reason: str,
        now_dt: Optional[datetime] = None,
    ) -> float:
        now_dt = now_dt or datetime.now()
        entry_px = float(self.state.get("entry_price") or 0.0)
        symbol = self.state.get("symbol") or ""
        pnl = round((exit_px - entry_px) * qty, 2) if (entry_px > 0 and qty > 0) else 0.0
        self.state["realized_pnl"] = round(float(self.state.get("realized_pnl", 0.0)) + pnl, 2)
        exit_time_str = now_dt.strftime("%H:%M:%S")
        append_trade_ledger(
            {
                "date": self.state.get("date", ""),
                "desk": "DESK5_ITM_BUY",
                "mode": self.mode,
                "direction": self.state.get("direction", ""),
                "instrument": symbol,
                "lots": self.state.get("lots", ""),
                "quantity": qty,
                "entry_time": self.state.get("entry_time", ""),
                "exit_time": exit_time_str,
                "entry_price": entry_px,
                "exit_price": exit_px,
                "why_taken": self.state.get("why_taken", ""),
                "exit_reason": reason,
                "realized_pnl": pnl,
            },
            ledger_path=self.state_file.parent / "trade_ledger.csv",
        )
        record_exit_diagnostic(
            self.state_file.parent,
            {
                "desk": "ITM_BUY",
                "mode": self.mode,
                "date": self.state.get("date"),
                "symbol": symbol,
                "quantity": qty,
                "entry_price": entry_px,
                "entry_time": self.state.get("entry_time"),
                "exit_price": exit_px,
                "reason": reason,
                "sl_spot": self.state.get("sl_spot"),
                "observed_high": self.state.get("observed_high"),
                "observed_low": self.state.get("observed_low"),
            },
        )
        return pnl

    def _record_closed_trade(
        self,
        exit_px: float,
        qty: int,
        reason: str,
        now_dt: Optional[datetime] = None,
        max_trades_per_day: int = 2,
    ) -> float:
        now_dt = now_dt or datetime.now()
        symbol = self.state.get("symbol") or ""
        pnl = self._write_ledger_and_diag(exit_px=exit_px, qty=qty, reason=reason, now_dt=now_dt)

        trades_done = int(self.state.get("trades_today", 0))
        next_status = "CLOSED" if trades_done >= max_trades_per_day else "IDLE"
        exit_time_str = now_dt.strftime("%H:%M:%S")
        self.state.update({
            "status": next_status,
            "quantity": 0,
            "current_ltp": exit_px,
            "exit_price": exit_px,
            "exit_time": exit_time_str,
            "exit_reason": reason,
            "symbol": None if next_status == "IDLE" else symbol,
            "entry_order_id": None,
            "exit_order_id": None,
            "entry_counted": False,
            "exiting_reason": None,
        })
        self.save_state()

        # Prevent immediate re-entry on the same 5m bar that triggered the exit
        ref_naive = now_dt.replace(tzinfo=None)
        self._last_checked_bar_start = ref_naive.replace(minute=(ref_naive.minute // 5) * 5, second=0, microsecond=0)
        self._last_trail_bar_start = None
        return pnl

    def reconcile_positions(
        self,
        kite: Any,
        now_dt: Optional[datetime] = None,
        max_trades_per_day: int = 2,
    ) -> bool:
        """
        In LIVE mode, verify OPEN long position still exists in kite.positions().
        If manually squared off in Zerodha, mark IDLE/CLOSED (BROKER_RECONCILED).
        Returns True if still open (or PAPER mode), False if closed externally.
        """
        if self.mode != "LIVE" or self.state.get("status") != "OPEN":
            return True
        now_ts = py_time.time()
        if (now_ts - self._last_reconcile_ts) < 60.0:
            return True
        self._last_reconcile_ts = now_ts

        symbol = self.state.get("symbol") or ""
        broker_qty = self._read_broker_long_qty(kite, symbol)
        if broker_qty is None:
            return True
        if broker_qty <= 0:
            now_dt = now_dt or datetime.now()
            open_qty = int(self.state.get("quantity") or 0)
            exit_px = float(self.state.get("current_ltp") or self.state.get("entry_price") or 0.0)
            pnl = self._record_closed_trade(
                exit_px=exit_px,
                qty=open_qty,
                reason="BROKER_RECONCILED",
                now_dt=now_dt,
                max_trades_per_day=max_trades_per_day,
            )
            self._notify(
                f"<b>[ITM-LIVE] BROKER RECONCILED</b>\n<code>{symbol}</code> has {broker_qty} qty in Kite. "
                f"Marked closed (estimated P&amp;L ₹{pnl:+,.2f})."
            )
            return False
        return True

    def enter_position(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        signal: Dict[str, Any],
        lots: int = 10,
        itm_offset: int = DEFAULT_ITM_OFFSET,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.015,
        max_spread_pts: float = 5.0,
        max_spread_pct: float = 0.02,
        now_dt: Optional[datetime] = None,
    ) -> bool:
        """Buy the directional deep-ITM option leg and persist state."""
        now_dt = now_dt or datetime.now()
        today_str = now_dt.strftime("%Y-%m-%d")
        peer_syms = (
            get_active_strangle_symbols(self.state_file.parent, today_str=today_str)
            | get_active_orb_symbols(self.state_file.parent, today_str=today_str)
        )
        symbol, strike, expiry, inst_lot_size = self.resolve_option_contract(
            instruments=instruments,
            spot=signal["spot"],
            side=signal["side"],
            itm_offset=itm_offset,
            today_date=now_dt.date(),
            exclude_symbols=peer_syms or None,
        )
        qty = lots * inst_lot_size
        ltp, spread = self._fetch_ltp_and_spread(kite, symbol)
        if ltp <= 0:
            logger.warning("[ITM] Skipping entry: %s LTP is %.2f", symbol, ltp)
            return False
        if spread is not None:
            allowed_spread = max(max_spread_pts, ltp * max_spread_pct)
            if spread > allowed_spread:
                logger.warning(
                    "[ITM] Skipping entry: %s bid-ask spread Rs %.2f exceeds max Rs %.2f (LTP=%.2f).",
                    symbol, spread, allowed_spread, ltp,
                )
                return False

        # Persist ENTRY_PENDING BEFORE sending order to prevent duplicate buys on crash/timeout
        self.state.update({
            "status": "ENTRY_PENDING",
            "symbol": symbol,
            "strike": strike,
            "expiry": str(expiry),
            "direction": signal["side"],
            "opt_type": signal["opt_type"],
            "lots": lots,
            "lot_size": inst_lot_size,
            "quantity": qty,
            "orb_high": signal["orb_high"],
            "orb_low": signal["orb_low"],
            "entry_spot": signal["spot"],
            "sl_spot": signal["sl_spot"],
            "entry_price": ltp,
            "current_ltp": ltp,
            "observed_high": ltp,
            "observed_low": ltp,
            "entry_time": now_dt.strftime("%H:%M:%S"),
            "entry_counted": False,
            "exiting_reason": None,
        })
        self.save_state()

        try:
            order_res = self.order_manager.buy(
                symbol=symbol,
                quantity=qty,
                price=ltp,
                reason="ITM_ENTRY",
                order_type=order_type,
                buffer_pct=limit_buffer_pct,
            )
        except Exception as e:
            placed_ids = getattr(e, "placed_order_ids", None)
            logger.error("[ITM-%s] BUY order raised error for %s: %s (placed=%s)", self.mode, symbol, e, placed_ids)
            adopted = self._adopt_broker_long(kite, symbol)
            if adopted > 0:
                self.state["status"] = "OPEN"
                if not self.state.get("entry_counted"):
                    self.state["trades_today"] = int(self.state.get("trades_today", 0)) + 1
                    self.state["entry_counted"] = True
                self.save_state()
                return True
            if adopted == 0 and not placed_ids:
                self.state.update({"status": "IDLE", "symbol": None, "quantity": 0})
                self.save_state()
            return False

        order_id = str(order_res.get("order_id") or "")
        self.state["entry_order_id"] = order_id
        self.save_state()

        ok, filled_qty, fill_px, fill_msg = self._verify_order_fill(
            order_id=order_id,
            fallback_price=ltp,
            expected_qty=qty,
            timeout_sec=15,
        )
        if not ok or filled_qty <= 0:
            adopted = self._adopt_broker_long(kite, symbol)
            if adopted > 0:
                logger.critical(
                    "[%s] Entry for %s reported '%s' but broker holds %d long. Adopting as OPEN.",
                    self.mode, symbol, fill_msg, adopted,
                )
                filled_qty = adopted
                fill_px = float(self.state.get("entry_price") or ltp)
            elif adopted < 0 or "NONTERMINAL_" in fill_msg:
                logger.critical(
                    "[%s] Entry status for %s unresolved (%s); keeping ENTRY_PENDING.",
                    self.mode, symbol, fill_msg,
                )
                self._notify(
                    f"<b>[ITM-{self.mode}] ENTRY UNRESOLVED</b>\n<code>{symbol}</code>: {fill_msg}\n"
                    f"Holding ENTRY_PENDING until confirmed terminal or adopted."
                )
                return False
            else:
                logger.warning("[%s] Entry order %s not filled (%s). Broker confirms flat; returning IDLE.", self.mode, symbol, fill_msg)
                self.state.update({"status": "IDLE", "symbol": None, "quantity": 0, "entry_order_id": None})
                self.save_state()
                self._notify(f"<b>[ITM-{self.mode}] ENTRY FAILED</b>\n<code>{symbol}</code>: {fill_msg}")
                return False

        why_taken = (
            f"ITM {signal['side']} @ {signal['bar_time']} | "
            f"Spot={signal['spot']:.1f} ORB=[{signal['orb_low']:.1f},{signal['orb_high']:.1f}] "
            f"SL_Spot={signal['sl_spot']:.1f}"
        )
        self.state.update({
            "status": "OPEN",
            "trades_today": int(self.state.get("trades_today", 0)) + (0 if self.state.get("entry_counted") else 1),
            "entry_counted": True,
            "quantity": filled_qty,
            "entry_price": fill_px,
            "current_ltp": fill_px,
            "observed_high": fill_px,
            "observed_low": fill_px,
            "entry_time": now_dt.strftime("%H:%M:%S"),
            "why_taken": why_taken,
        })
        self._last_trail_bar_start = None
        self.save_state()
        self._notify(
            f"<b>[ITM-{self.mode}] ENTRY {signal['side']}</b>\n"
            f"Bought <code>{symbol}</code> x {filled_qty} @ ₹{fill_px:.2f}\n"
            f"Spot: {signal['spot']:.1f} | Trail Spot SL: {signal['sl_spot']:.1f}\n"
            f"ORB: [{signal['orb_low']:.1f}, {signal['orb_high']:.1f}]"
        )
        return True

    def exit_position(
        self,
        kite: Any,
        reason: str,
        order_type: str = "MARKET",
        limit_buffer_pct: float = 0.05,
        now_dt: Optional[datetime] = None,
        max_trades_per_day: int = 2,
    ) -> float:
        """Square off the open long option leg with pre-exit broker check & partial-fill escalation."""
        now_dt = now_dt or datetime.now()
        symbol = self.state["symbol"]
        qty = int(self.state["quantity"])
        entry_px = float(self.state["entry_price"])

        try:
            cur_ltp = self._fetch_ltp(kite, symbol)
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("[%s] Exit quote fetch failed for %s (%s); using last known LTP.", self.mode, symbol, e)
            cur_ltp = 0.0
        if cur_ltp <= 0:
            cur_ltp = float(self.state.get("current_ltp") or entry_px)

        # 1. Resolve/cancel any still-working prior exit order BEFORE reading broker net qty
        prev_exit_px = 0.0
        prev_exit_oid = self.state.get("exit_order_id")
        if self.mode == "LIVE" and prev_exit_oid:
            st = self.order_manager.get_order_status(str(prev_exit_oid))
            if st.get("status") not in TERMINAL_ORDER_STATES:
                try:
                    self.order_manager.cancel_order(str(prev_exit_oid))
                except Exception as e:
                    logger.warning("[ITM] Cancel working exit %s failed: %s", prev_exit_oid, e)
                st = self.order_manager.get_order_status(str(prev_exit_oid))
                if st.get("status") not in TERMINAL_ORDER_STATES:
                    self.state["exiting_reason"] = reason
                    self.save_state()
                    return 0.0
            if st.get("status") == "COMPLETE" and float(st.get("average_price") or 0.0) > 0:
                prev_exit_px = float(st["average_price"])
            self.state["exit_order_id"] = None
            self.save_state()

        # 2. Check broker position AFTER prior exit order is terminal so a late fill never double-sells
        broker_qty = self._read_broker_long_qty(kite, symbol)
        if broker_qty is not None:
            if broker_qty <= 0:
                final_px = prev_exit_px if prev_exit_px > 0 else cur_ltp
                close_reason = reason if prev_exit_px > 0 else "BROKER_RECONCILED"
                logger.warning(
                    "[LIVE] Pre-exit check: %s already flat/non-long at broker (qty=%d); closing (%s).",
                    symbol, broker_qty, close_reason,
                )
                pnl = self._record_closed_trade(
                    exit_px=final_px,
                    qty=qty,
                    reason=close_reason,
                    now_dt=now_dt,
                    max_trades_per_day=max_trades_per_day,
                )
                self._notify(
                    f"<b>[ITM-LIVE] ALREADY FLAT AT BROKER</b>\n<code>{symbol}</code> has {broker_qty} qty in Kite. "
                    f"Closed ({close_reason}); P&amp;L ₹{pnl:+,.2f}."
                )
                return pnl
            if broker_qty < qty:
                logger.warning(
                    "[LIVE] Pre-exit check: %s broker long qty (%d) < state qty (%d); capping exit.",
                    symbol, broker_qty, qty,
                )
                qty = broker_qty

        def _place_exit(q_exit: int, otype: str) -> Tuple[int, float, str, str]:
            try:
                res = self.order_manager.sell(
                    symbol=symbol,
                    quantity=q_exit,
                    price=cur_ltp,
                    order_type=otype,
                    buffer_pct=limit_buffer_pct,
                )
                oid = str(res.get("order_id") or "")
                _, fq, ap, fmsg = self._verify_order_fill(
                    order_id=oid,
                    fallback_price=cur_ltp,
                    expected_qty=q_exit,
                    timeout_sec=15 if otype != "MARKET" else 10,
                )
                return fq, ap, fmsg, oid
            except Exception as e:
                if is_token_error(e):
                    raise
                logger.error("[ITM-%s] Exit SELL raised error for %s (%s); checking broker book.", self.mode, symbol, e)
                return 0, cur_ltp, "EXCEPTION", ""

        filled_qty, exit_px, fill_msg, exit_oid = _place_exit(qty, order_type)
        rem_qty = max(0, qty - filled_qty)

        if rem_qty > 0 and "NONTERMINAL_" in fill_msg:
            logger.critical(
                "[ITM-%s] Exit order %s stayed non-terminal (%s); withholding escalation to prevent short.",
                self.mode, exit_oid, fill_msg,
            )
            part_pnl = self._write_ledger_and_diag(exit_px, filled_qty, f"{reason}_PARTIAL", now_dt) if filled_qty > 0 else 0.0
            self.state["quantity"] = rem_qty
            self.state["exiting_reason"] = reason
            self.state["exit_order_id"] = exit_oid
            self.save_state()
            return part_pnl

        if rem_qty > 0:
            post_broker_qty = self._read_broker_long_qty(kite, symbol)
            if post_broker_qty is not None:
                if post_broker_qty <= 0:
                    logger.info("[ITM-LIVE] Broker confirms %s is flat after cancel/timeout; skipping escalation.", symbol)
                    filled_qty = qty
                    rem_qty = 0
                else:
                    rem_qty = min(rem_qty, post_broker_qty)

        if rem_qty > 0:
            logger.warning("[ITM-%s] Exit partial/unfilled for %s: filled=%d, escalating %d via MARKET.",
                           self.mode, symbol, filled_qty, rem_qty)
            esc_fq, esc_px, esc_msg, esc_oid = _place_exit(rem_qty, "MARKET")
            if esc_fq > 0:
                total_f = filled_qty + esc_fq
                exit_px = round((filled_qty * exit_px + esc_fq * esc_px) / total_f, 2)
                filled_qty = total_f
                rem_qty = max(0, qty - filled_qty)
            elif self.mode == "LIVE" and "NONTERMINAL_" not in esc_msg:
                after_esc_qty = self._read_broker_long_qty(kite, symbol)
                if after_esc_qty is not None and after_esc_qty <= 0:
                    filled_qty = qty
                    rem_qty = 0
            if rem_qty > 0 and "NONTERMINAL_" in esc_msg:
                self.state["exit_order_id"] = esc_oid

        if rem_qty > 0:
            part_pnl = self._write_ledger_and_diag(exit_px, filled_qty, f"{reason}_PARTIAL", now_dt) if filled_qty > 0 else 0.0
            self.state["quantity"] = rem_qty
            self.state["exiting_reason"] = reason
            self.save_state()
            logger.error("[ITM-%s] %d qty of %s still open after MARKET escalation; keeping exiting_reason=%s.",
                         self.mode, rem_qty, symbol, reason)
            return part_pnl

        pnl = self._record_closed_trade(
            exit_px=exit_px,
            qty=filled_qty,
            reason=reason,
            now_dt=now_dt,
            max_trades_per_day=max_trades_per_day,
        )
        self._notify(
            f"<b>[ITM-{self.mode}] EXIT ({reason})</b>\n"
            f"Sold <code>{symbol}</code> x {filled_qty} @ ₹{exit_px:.2f} (Entry: ₹{entry_px:.2f})\n"
            f"Trade P&amp;L: <b>₹{pnl:+,.2f}</b>"
        )
        return pnl

    def step(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        lots: int = 10,
        itm_offset: int = DEFAULT_ITM_OFFSET,
        max_trades_per_day: int = 2,
        skip_expiry_tuesday: bool = False,
        skip_event_days: bool = True,
        entry_cutoff_time: time = time(15, 0),
        exit_cutoff_time: time = time(15, 10),
        candle_buffer_sec: int = 5,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.015,
        max_spread_pts: float = 5.0,
        max_spread_pct: float = 0.02,
        now_dt: Optional[datetime] = None,
    ) -> str:
        """Run one monitoring/execution cycle. Returns current state status."""
        now_dt = now_dt or datetime.now()
        now_t = now_dt.time()
        status = self.state.get("status", "IDLE")

        if status == "ENTRY_PENDING":
            adopted = self._adopt_broker_long(kite, self.state.get("symbol"))
            if adopted < 0:
                logger.critical("[ITM] Entry for %s unresolved and broker unreadable; holding.", self.state.get("symbol"))
                return "ENTRY_PENDING"
            if adopted > 0:
                self.state["status"] = "OPEN"
                if not self.state.get("entry_counted"):
                    self.state["trades_today"] = int(self.state.get("trades_today", 0)) + 1
                    self.state["entry_counted"] = True
                self.state["quantity"] = adopted
                status = "OPEN"
                self.save_state()
                logger.critical("[ITM] Adopted unconfirmed entry: %s long %d at broker.", self.state.get("symbol"), adopted)
            else:
                pending_oid = self.state.get("entry_order_id")
                if self.mode == "LIVE" and pending_oid:
                    st = self.order_manager.get_order_status(str(pending_oid))
                    if st.get("status") not in TERMINAL_ORDER_STATES:
                        try:
                            self.order_manager.cancel_order(str(pending_oid))
                        except Exception as e:
                            logger.warning("[ITM] Cancel pending entry %s failed: %s", pending_oid, e)
                        return "ENTRY_PENDING"
                logger.warning("[ITM] Pending entry for %s never filled; broker confirms flat.", self.state.get("symbol"))
                self.state.update({"status": "IDLE", "symbol": None, "quantity": 0, "entry_order_id": None})
                self.save_state()
                return "IDLE"

        if status in ("CLOSED", "SKIPPED_EVENT_DAY", "SKIPPED_EXPIRY"):
            return status

        if status == "IDLE":
            if int(self.state.get("trades_today", 0)) >= max_trades_per_day:
                self.state["status"] = "CLOSED"
                self.save_state()
                return "CLOSED"

            if skip_expiry_tuesday and now_dt.weekday() == 1:
                self.state.update({"status": "SKIPPED_EXPIRY", "exit_reason": "TUESDAY_EXPIRY"})
                self.save_state()
                return "SKIPPED_EXPIRY"

            if skip_event_days and int(self.state.get("trades_today", 0)) == 0:
                event_name = event_day_name(now_dt.date(), extra_file=self.event_file)
                if event_name:
                    import html
                    logger.warning("[ITM] NIFTY event day (%s). Skipping today.", event_name)
                    self._notify(
                        f"🛡️ <b>[ITM Skipped - Event Day]</b>\nEvent: <b>{html.escape(event_name)}</b>"
                    )
                    self.state.update({"status": "SKIPPED_EVENT_DAY", "exit_reason": f"EVENT_DAY: {event_name}"})
                    self.save_state()
                    return "SKIPPED_EVENT_DAY"

            if now_t < time(9, 20) or now_t > entry_cutoff_time or now_t >= exit_cutoff_time:
                return "IDLE"

            if candle_buffer_sec > 0 and (now_dt.minute % 5 == 0) and (now_dt.second < candle_buffer_sec):
                return "IDLE"

            cur_bar_start = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
            if self._last_checked_bar_start == cur_bar_start:
                return "IDLE"

            bars_df = self._fetch_today_5m_bars(kite, now_dt)
            day_df = self._prepare_completed_today_bars(bars_df, target_date=now_dt.date(), now_dt=now_dt)
            expected_last_completed = cur_bar_start - timedelta(minutes=5)
            # Wait until Kite actually publishes the just-completed 5m bar before consuming cur_bar_start
            if day_df.empty or day_df.iloc[-1]["dt"] < expected_last_completed:
                return "IDLE"
            if day_df.iloc[0]["dt"].time() != time(9, 15):
                warn_day = now_dt.date()
                if warn_day not in self._warned_missing_orb:
                    self._warned_missing_orb.add(warn_day)
                    logger.warning(
                        "[ITM] First bar of day is %s, expected 09:15; skipping 5m ORB entries today.",
                        day_df.iloc[0]["dt"].strftime("%H:%M"),
                    )

            signal = self.evaluate_signal(
                day_df=day_df,
                entry_cutoff_time=entry_cutoff_time,
            )
            self._last_checked_bar_start = cur_bar_start
            if signal:
                self.enter_position(
                    kite=kite,
                    instruments=instruments,
                    signal=signal,
                    lots=lots,
                    itm_offset=itm_offset,
                    order_type=order_type,
                    limit_buffer_pct=limit_buffer_pct,
                    max_spread_pts=max_spread_pts,
                    max_spread_pct=max_spread_pct,
                    now_dt=now_dt,
                )
            return self.state["status"]

        # Status == OPEN
        if not self.reconcile_positions(kite, now_dt=now_dt, max_trades_per_day=max_trades_per_day):
            return self.state["status"]

        # Resume any previously incomplete exit immediately
        if self.state.get("exiting_reason"):
            self.exit_position(
                kite, str(self.state["exiting_reason"]), order_type="MARKET",
                limit_buffer_pct=limit_buffer_pct, now_dt=now_dt,
                max_trades_per_day=max_trades_per_day,
            )
            return self.state["status"]

        symbol = self.state["symbol"]
        side = str(self.state.get("direction", "LONG")).upper()
        sl_spot = float(self.state.get("sl_spot") or 0.0)

        try:
            quotes = kite.ltp([symbol, "NSE:NIFTY 50"])
            opt_ltp = float((quotes.get(symbol) or {}).get("last_price") or 0.0)
            spot_ltp = float((quotes.get("NSE:NIFTY 50") or {}).get("last_price") or 0.0)
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("[ITM-%s] Quote poll failed (%s)", self.mode, e)
            opt_ltp = 0.0
            spot_ltp = 0.0

        if opt_ltp > 0:
            self.state["current_ltp"] = opt_ltp
            observe_premium(self.state, opt_ltp)

        # 1. Mandatory EOD square-off
        if now_t >= exit_cutoff_time:
            self.exit_position(
                kite, "EOD_CUTOFF", order_type="MARKET",
                limit_buffer_pct=limit_buffer_pct, now_dt=now_dt,
                max_trades_per_day=max_trades_per_day,
            )
            return self.state["status"]

        # 2. Intra-bar spot SL trigger (real-time protection)
        if spot_ltp > 0 and sl_spot > 0:
            if (side == "LONG" and spot_ltp <= sl_spot) or (side == "SHORT" and spot_ltp >= sl_spot):
                self.exit_position(
                    kite, "TRAILING_SL_LTP", order_type="MARKET",
                    limit_buffer_pct=limit_buffer_pct, now_dt=now_dt,
                    max_trades_per_day=max_trades_per_day,
                )
                return self.state["status"]

        # 3. Completed 5m bar check: verify bar high/low SL breach AND update 3-bar trailing SL
        cur_bar_start = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
        if self._last_trail_bar_start != cur_bar_start and not (
            candle_buffer_sec > 0 and (now_dt.minute % 5 == 0) and (now_dt.second < candle_buffer_sec)
        ):
            bars_df = self._fetch_today_5m_bars(kite, now_dt)
            day_df = self._prepare_completed_today_bars(bars_df, target_date=now_dt.date(), now_dt=now_dt)
            expected_last_completed = cur_bar_start - timedelta(minutes=5)
            if not day_df.empty and day_df.iloc[-1]["dt"] >= expected_last_completed:
                self._last_trail_bar_start = cur_bar_start
                latest_bar = day_df.iloc[-1]
                bar_breached = (
                    (side == "LONG" and float(latest_bar["low"]) <= sl_spot)
                    or (side == "SHORT" and float(latest_bar["high"]) >= sl_spot)
                )
                if sl_spot > 0 and bar_breached:
                    self.exit_position(
                        kite, "TRAILING_SL_BAR", order_type="MARKET",
                        limit_buffer_pct=limit_buffer_pct, now_dt=now_dt,
                        max_trades_per_day=max_trades_per_day,
                    )
                    return self.state["status"]

                new_sl, _ = self.compute_trailing_sl(
                    side=side, current_sl=sl_spot, day_df=day_df,
                )
                if new_sl != sl_spot:
                    logger.info("[ITM-%s] Trailed %s spot SL: %.2f -> %.2f", self.mode, side, sl_spot, new_sl)
                    self.state["sl_spot"] = new_sl
                    self.save_state()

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
        """Continuous intraday daemon loop with market-hours, holiday, and token-refresh guards."""
        instruments = None
        while True:
            now_dt = datetime.now()
            market_open, _ = is_market_open(now_dt, ignore_holidays=ignore_holidays)
            if not market_open:
                py_time.sleep(60)
                continue

            today_str = now_dt.strftime("%Y-%m-%d")
            if self.state.get("date") != today_str:
                self.state = self._empty_state(today_str, self.mode)
                self._last_checked_bar_start = None
                self._last_trail_bar_start = None
                self._last_reconcile_ts = 0.0
                self.save_state()
                instruments = None

            if instruments is None:
                try:
                    instruments = kite.instruments("NFO")
                except Exception as e:
                    if is_token_error(e):
                        kite = ensure_kite_session(kite, force_login=False)
                        if self.mode == "LIVE":
                            self.order_manager.kite = kite
                        instruments = kite.instruments("NFO")
                    else:
                        logger.error("[ITM] Failed to fetch NFO instruments: %s", e)
                        py_time.sleep(poll_seconds)
                        continue

            try:
                status = self.step(kite=kite, instruments=instruments, now_dt=now_dt, **step_kwargs)
                if status in ("CLOSED", "SKIPPED_EVENT_DAY", "SKIPPED_EXPIRY"):
                    py_time.sleep(60)
                    continue
            except Exception as e:
                if is_token_error(e):
                    kite = ensure_kite_session(kite, force_login=False)
                    if self.mode == "LIVE":
                        self.order_manager.kite = kite
                else:
                    logger.exception("[ITM] Error in ITMOptionBuyingDesk step: %s", e)

            py_time.sleep(poll_seconds)
