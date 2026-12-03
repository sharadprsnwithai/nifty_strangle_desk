"""MCX 5m US-Open ORB Futures Desk (GOLDM & SILVERM, 3-Bar Swing Trailing SL, Max 2 Trades/Day).

Fetches live 5m MCX futures candles & quotes from Zerodha Kite Connect and executes
BUY/SELL futures orders via OrderManager with crash recovery, partial-fill escalation,
and broker position reconciliation.
"""
from __future__ import annotations

import json
import logging
import os
import time as py_time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from kite.client import ensure_kite_session, is_token_error
from notifications.telegram import TelegramNotifier
from strategy.holidays import is_mcx_market_open
from strategy.ledger import append_trade_ledger, observe_premium, record_exit_diagnostic
from strategy.option_chain import _normalize_date
from strategy.order_manager import OrderManager

logger = logging.getLogger("strategy.mcx_orb")

DEFAULT_STATE_FILE = Path(__file__).resolve().parent.parent / "data" / "mcx_orb_state.json"
TERMINAL_ORDER_STATES = frozenset({"COMPLETE", "CANCELLED", "REJECTED"})
MCX_MULTIPLIERS: Dict[str, int] = {
    "GOLDM": 10,
    "SILVERM": 5,
    "CRUDEOILM": 10,
    "NATGASMINI": 250,
    "COPPER": 2500,
}


def get_us_open_orb_time(check_date: Optional[date] = None) -> time:
    """
    Return the 5m ORB start time in IST for US market open:
      - 18:30 IST during US Daylight Saving Time (EDT, Mar–Nov)
      - 19:00 IST during US Standard Time (EST, Nov–Mar)
    """
    d = check_date or datetime.now().date()
    try:
        ny_dt = datetime(d.year, d.month, d.day, 12, 0, tzinfo=ZoneInfo("America/New_York"))
        is_dst = bool(ny_dt.dst() and ny_dt.dst() != timedelta(0))
    except ZoneInfoNotFoundError:
        # Fallback: US DST runs 2nd Sunday in March to 1st Sunday in November
        mar1 = date(d.year, 3, 1)
        dst_start = mar1 + timedelta(days=(6 - mar1.weekday()) % 7 + 7)
        nov1 = date(d.year, 11, 1)
        dst_end = nov1 + timedelta(days=(6 - nov1.weekday()) % 7)
        is_dst = dst_start <= d < dst_end
    return time(18, 30) if is_dst else time(19, 0)


class MCXOrbDesk:
    """Live/Paper MCX 5m US-Open ORB Futures Desk (supports GOLDM, SILVERM, etc.)."""

    def __init__(
        self,
        order_manager: OrderManager,
        commodities: Optional[List[str]] = None,
        state_file: Optional[Path] = None,
        notifier: Optional[TelegramNotifier] = None,
    ) -> None:
        self.order_manager = order_manager
        self.mode = order_manager.mode
        self.commodities = [c.strip().upper() for c in (commodities or ["GOLDM", "SILVERM"]) if c.strip()]
        self.state_file = Path(state_file) if state_file is not None else DEFAULT_STATE_FILE
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.notifier = notifier
        self._last_checked_bar: Dict[str, Optional[datetime]] = {c: None for c in self.commodities}
        self._last_trail_bar: Dict[str, Optional[datetime]] = {c: None for c in self.commodities}
        self._last_reconcile_ts: Dict[str, float] = {c: 0.0 for c in self.commodities}
        self._warned_missing_orb: set = set()
        self._last_state_save_ts: float = 0.0
        self.state: Dict[str, Any] = self._load_or_init_state()

    @staticmethod
    def _empty_leg_state() -> Dict[str, Any]:
        return {
            "status": "IDLE",  # IDLE | ENTRY_PENDING | OPEN | CLOSED
            "trades_today": 0,
            "symbol": None,
            "token": None,
            "tick_size": 1.0,
            "multiplier": 1,
            "direction": None,  # LONG | SHORT
            "lots": 0,
            "quantity": 0,
            "entry_order_id": None,
            "exit_order_id": None,
            "entry_counted": False,
            "exiting_reason": None,
            "entry_price": 0.0,
            "current_ltp": 0.0,
            "sl_price": 0.0,
            "orb_high": None,
            "orb_low": None,
            "entry_time": None,
            "why_taken": "",
            "observed_high": 0.0,
            "observed_low": 0.0,
            "exit_time": None,
            "exit_price": 0.0,
            "exit_reason": None,
            "realized_pnl": 0.0,
        }

    def _empty_state(self, today_str: str) -> Dict[str, Any]:
        return {
            "date": today_str,
            "mode": self.mode,
            "commodities": {c: self._empty_leg_state() for c in self.commodities},
        }

    def _load_or_init_state(self) -> Dict[str, Any]:
        today_str = datetime.now().strftime("%Y-%m-%d")
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if data.get("date") == today_str and data.get("mode", self.mode) == self.mode:
                    comms = data.setdefault("commodities", {})
                    for c in self.commodities:
                        comms.setdefault(c, self._empty_leg_state())
                    return data
            except Exception as e:
                logger.warning("Failed to load MCX ORB state %s (%s). Starting fresh.", self.state_file, e)
        return self._empty_state(today_str)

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
    def resolve_futures_contract(
        instruments: List[Dict[str, Any]],
        commodity: str,
        today_date: Optional[date] = None,
        min_dte_days: int = 3,
    ) -> Tuple[str, int, float, int, int]:
        """
        Resolve active MCX futures contract:
        (MCX:TRADINGSYMBOL, instrument_token, tick_size, lot_size, pnl_multiplier).
        Skips contracts within `min_dte_days` of expiry to avoid MCX tender/delivery periods.
        """
        ref_date = today_date or datetime.now().date()
        name = commodity.upper()
        candidates = []
        for inst in instruments:
            if inst.get("name") == name and inst.get("instrument_type") == "FUT":
                exp = _normalize_date(inst.get("expiry"))
                if exp is not None and exp >= ref_date:
                    candidates.append((exp, inst))
        if not candidates:
            raise ValueError(f"No upcoming MCX FUT contract found for {name}")
        candidates.sort(key=lambda x: x[0])

        chosen = candidates[0][1]
        for exp, inst in candidates:
            if (exp - ref_date).days > min_dte_days:
                chosen = inst
                break

        symbol = f"MCX:{chosen['tradingsymbol']}"
        token = int(chosen["instrument_token"])
        tick_size = float(chosen.get("tick_size") or 1.0)
        lot_size = int(chosen.get("lot_size") or 1)
        pnl_mult = max(1, MCX_MULTIPLIERS.get(name, lot_size) // max(1, lot_size))
        return symbol, token, tick_size, lot_size, pnl_mult

    @staticmethod
    def _prepare_session_bars(
        bars_df: pd.DataFrame,
        target_date: date,
        orb_start_time: time,
        now_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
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

        sub = df[(df["dt"].dt.date == target_date) & (df["dt"].dt.time >= orb_start_time)]
        return sub.sort_values("dt").reset_index(drop=True)

    @staticmethod
    def evaluate_signal(
        bars_df: pd.DataFrame,
        target_date: date,
        orb_start_time: time = time(19, 0),
        entry_cutoff_time: time = time(23, 0),
        now_dt: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        sub = MCXOrbDesk._prepare_session_bars(bars_df, target_date, orb_start_time, now_dt=now_dt)
        if sub.empty or len(sub) < 2:
            return None
        if sub.loc[0, "dt"].time() != orb_start_time:
            return None

        orb_high = float(sub.loc[0, "high"])
        orb_low = float(sub.loc[0, "low"])
        latest = sub.iloc[-1]
        if latest["dt"].time() > entry_cutoff_time:
            return None

        lookback = sub.iloc[max(0, len(sub) - 3) :]
        open_px = float(latest["open"])
        high_px = float(latest["high"])
        low_px = float(latest["low"])
        close_px = float(latest["close"])
        bar_time = latest["dt"].strftime("%H:%M")

        if high_px > orb_high and close_px > open_px:
            return {
                "direction": "LONG",
                "price": close_px,
                "orb_high": orb_high,
                "orb_low": orb_low,
                "sl_price": float(lookback["low"].min()),
                "bar_time": bar_time,
            }
        if low_px < orb_low and close_px < open_px:
            return {
                "direction": "SHORT",
                "price": close_px,
                "orb_high": orb_high,
                "orb_low": orb_low,
                "sl_price": float(lookback["high"].max()),
                "bar_time": bar_time,
            }
        return None

    @staticmethod
    def compute_trailing_sl(
        bars_df: pd.DataFrame,
        direction: str,
        current_sl: float,
        target_date: date,
        orb_start_time: time = time(19, 0),
        now_dt: Optional[datetime] = None,
    ) -> float:
        sub = MCXOrbDesk._prepare_session_bars(bars_df, target_date, orb_start_time, now_dt=now_dt)
        if sub.empty or len(sub) < 3:
            return current_sl
        lookback = sub.iloc[-3:]
        if direction.upper() == "LONG":
            return max(current_sl, float(lookback["low"].min()))
        return min(current_sl, float(lookback["high"].max()))

    def _fetch_5m_bars(self, kite: Any, token: int, now_dt: datetime, orb_start_time: time) -> pd.DataFrame:
        from_dt = datetime.combine(now_dt.date(), orb_start_time) - timedelta(minutes=5)
        records = kite.historical_data(token, from_dt, now_dt, "5minute")
        return pd.DataFrame(records) if records else pd.DataFrame()

    def _fetch_ltp(self, kite: Any, symbol: str) -> float:
        data = kite.ltp([symbol])
        payload = data.get(symbol) or {} if isinstance(data, dict) else {}
        try:
            return float(payload.get("last_price") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _read_broker_net_qty(self, kite: Any, symbol: str) -> Optional[Tuple[int, float]]:
        """Return (signed_net_qty, avg_price) for symbol at broker, or None if unavailable."""
        if self.mode != "LIVE" or kite is None or not hasattr(kite, "positions"):
            return None
        tsym = str(symbol).split(":")[-1]
        try:
            net_positions = kite.positions().get("net", [])
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("[MCX] Could not read broker positions for %s: %s", tsym, e)
            return None
        if not isinstance(net_positions, list):
            return None
        total_qty = 0
        avg_px = 0.0
        for p in net_positions:
            if p.get("tradingsymbol") == tsym:
                q = int(p.get("quantity") or 0)
                total_qty += q
                if q != 0 and float(p.get("average_price") or 0.0) > 0:
                    avg_px = float(p.get("average_price"))
        return total_qty, avg_px

    def _verify_order_fill(
        self,
        order_id: str,
        fallback_price: float,
        expected_qty: int,
        timeout_sec: int = 15,
    ) -> Tuple[bool, int, float, str]:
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
            logger.warning("[MCX] Cancel order %s on timeout failed: %s", order_id, e)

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

    def _adopt_broker_position(self, kite: Any, leg: Dict[str, Any]) -> int:
        """
        Check broker net qty matching leg's direction.
        Returns >0 if matching position exists (adopted into leg), 0 if flat, -1 if unreadable.
        """
        if self.mode != "LIVE" or not leg.get("symbol"):
            return 0
        res = self._read_broker_net_qty(kite, leg["symbol"])
        if res is None:
            return -1
        net_qty, avg_px = res
        direction = str(leg.get("direction", "LONG")).upper()
        matched_qty = net_qty if direction == "LONG" else (-net_qty if net_qty < 0 else 0)
        if matched_qty > 0:
            leg["quantity"] = matched_qty
            if avg_px > 0:
                leg["entry_price"] = avg_px
            return matched_qty
        return 0

    def _write_ledger_and_diag(
        self,
        commodity: str,
        exit_px: float,
        qty: int,
        reason: str,
        now_dt: datetime,
    ) -> float:
        leg = self.state["commodities"][commodity]
        entry_px = float(leg.get("entry_price") or 0.0)
        mult = int(leg.get("multiplier") or 1)
        direction = str(leg.get("direction", "LONG")).upper()
        pts = (exit_px - entry_px) if direction == "LONG" else (entry_px - exit_px)
        pnl = round(pts * qty * mult, 2) if (entry_px > 0 and qty > 0) else 0.0
        leg["realized_pnl"] = round(float(leg.get("realized_pnl", 0.0)) + pnl, 2)
        exit_time_str = now_dt.strftime("%H:%M:%S")
        symbol = leg.get("symbol") or ""

        append_trade_ledger(
            {
                "date": self.state.get("date", ""),
                "desk": f"DESK_MCX_{commodity}",
                "mode": self.mode,
                "direction": direction,
                "instrument": symbol,
                "lots": leg.get("lots", ""),
                "quantity": qty,
                "entry_time": leg.get("entry_time", ""),
                "exit_time": exit_time_str,
                "entry_price": entry_px,
                "exit_price": exit_px,
                "why_taken": leg.get("why_taken", ""),
                "exit_reason": reason,
                "realized_pnl": pnl,
            },
            ledger_path=self.state_file.parent / "trade_ledger.csv",
        )
        record_exit_diagnostic(
            self.state_file.parent,
            {
                "desk": f"MCX_{commodity}",
                "mode": self.mode,
                "date": self.state.get("date"),
                "symbol": symbol,
                "quantity": qty,
                "entry_price": entry_px,
                "exit_price": exit_px,
                "reason": reason,
                "sl_price": leg.get("sl_price"),
            },
        )
        return pnl

    def _record_closed_trade(
        self,
        commodity: str,
        exit_px: float,
        qty: int,
        reason: str,
        now_dt: datetime,
        max_trades_per_day: int,
    ) -> float:
        leg = self.state["commodities"][commodity]
        pnl = self._write_ledger_and_diag(commodity, exit_px, qty, reason, now_dt)

        trades_done = int(leg.get("trades_today", 0))
        next_status = "CLOSED" if trades_done >= max_trades_per_day else "IDLE"
        exit_time_str = now_dt.strftime("%H:%M:%S")
        leg.update({
            "status": next_status,
            "quantity": 0,
            "current_ltp": exit_px,
            "exit_price": exit_px,
            "exit_time": exit_time_str,
            "exit_reason": reason,
            "entry_order_id": None,
            "exit_order_id": None,
            "entry_counted": False,
            "exiting_reason": None,
        })
        self.save_state()

        ref_naive = now_dt.replace(tzinfo=None)
        self._last_checked_bar[commodity] = ref_naive.replace(minute=(ref_naive.minute // 5) * 5, second=0, microsecond=0)
        self._last_trail_bar[commodity] = None
        return pnl

    def reconcile_leg(self, kite: Any, commodity: str, now_dt: datetime, max_trades_per_day: int) -> bool:
        leg = self.state["commodities"][commodity]
        if self.mode != "LIVE" or leg.get("status") != "OPEN":
            return True
        now_ts = py_time.time()
        if (now_ts - self._last_reconcile_ts.get(commodity, 0.0)) < 60.0:
            return True
        self._last_reconcile_ts[commodity] = now_ts

        res = self._read_broker_net_qty(kite, leg.get("symbol") or "")
        if res is None:
            return True
        net_qty, _ = res
        direction = str(leg.get("direction", "LONG")).upper()
        still_open = (net_qty > 0) if direction == "LONG" else (net_qty < 0)
        if not still_open:
            open_qty = int(leg.get("quantity") or 0)
            exit_px = float(leg.get("current_ltp") or leg.get("entry_price") or 0.0)
            pnl = self._record_closed_trade(commodity, exit_px, open_qty, "BROKER_RECONCILED", now_dt, max_trades_per_day)
            self._notify(
                f"<b>[MCX-{commodity}] BROKER RECONCILED</b>\n<code>{leg.get('symbol')}</code> flat in Kite. "
                f"Est P&amp;L ₹{pnl:+,.2f}."
            )
            return False
        return True

    def enter_leg(
        self,
        kite: Any,
        commodity: str,
        contract_info: Tuple[str, int, float, int, int],
        signal: Dict[str, Any],
        lots: int,
        order_type: str,
        limit_buffer_pct: float,
        now_dt: datetime,
    ) -> bool:
        leg = self.state["commodities"][commodity]
        symbol, token, tick_size, lot_size, pnl_mult = contract_info
        qty = lots * lot_size
        ltp = self._fetch_ltp(kite, symbol)
        if ltp <= 0:
            logger.warning("[MCX-%s] Skipping entry: %s LTP is %.2f", commodity, symbol, ltp)
            return False

        direction = signal["direction"]
        leg.update({
            "status": "ENTRY_PENDING",
            "symbol": symbol,
            "token": token,
            "tick_size": tick_size,
            "multiplier": pnl_mult,
            "direction": direction,
            "lots": lots,
            "quantity": qty,
            "orb_high": signal["orb_high"],
            "orb_low": signal["orb_low"],
            "sl_price": signal["sl_price"],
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
            if direction == "LONG":
                order_res = self.order_manager.buy(
                    symbol=symbol, quantity=qty, price=ltp, reason=f"MCX_{commodity}_ORB",
                    order_type=order_type, buffer_pct=limit_buffer_pct, tick_size=tick_size,
                )
            else:
                order_res = self.order_manager.sell(
                    symbol=symbol, quantity=qty, price=ltp,
                    order_type=order_type, buffer_pct=limit_buffer_pct, tick_size=tick_size,
                )
        except Exception as e:
            logger.error("[MCX-%s] Entry order error for %s: %s", commodity, symbol, e)
            adopted = self._adopt_broker_position(kite, leg)
            if adopted > 0:
                leg["status"] = "OPEN"
                leg["trades_today"] = int(leg.get("trades_today", 0)) + 1
                leg["entry_counted"] = True
                self.save_state()
                return True
            if adopted == 0 and not getattr(e, "placed_order_ids", None):
                leg.update({"status": "IDLE", "quantity": 0})
                self.save_state()
            return False

        order_id = str(order_res.get("order_id") or "")
        leg["entry_order_id"] = order_id
        self.save_state()

        ok, filled_qty, fill_px, fill_msg = self._verify_order_fill(order_id, ltp, qty, timeout_sec=15)
        if not ok or filled_qty <= 0:
            adopted = self._adopt_broker_position(kite, leg)
            if adopted > 0:
                filled_qty = adopted
                fill_px = float(leg.get("entry_price") or ltp)
            elif adopted < 0 or "NONTERMINAL_" in fill_msg:
                logger.critical("[MCX-%s] Entry unresolved for %s (%s); keeping ENTRY_PENDING.", commodity, symbol, fill_msg)
                self._notify(f"<b>[MCX-{commodity}] ENTRY UNRESOLVED</b>\n<code>{symbol}</code>: {fill_msg}")
                return False
            else:
                leg.update({"status": "IDLE", "quantity": 0, "entry_order_id": None})
                self.save_state()
                return False

        leg.update({
            "status": "OPEN",
            "trades_today": int(leg.get("trades_today", 0)) + (0 if leg.get("entry_counted") else 1),
            "entry_counted": True,
            "quantity": filled_qty,
            "entry_price": fill_px,
            "current_ltp": fill_px,
            "observed_high": fill_px,
            "observed_low": fill_px,
            "entry_time": now_dt.strftime("%H:%M:%S"),
            "why_taken": f"MCX {direction} @ {signal['bar_time']} | ORB=[{signal['orb_low']:.1f},{signal['orb_high']:.1f}] SL={signal['sl_price']:.1f}",
        })
        self._last_trail_bar[commodity] = None
        self.save_state()
        self._notify(
            f"<b>[MCX-{self.mode}] {commodity} {direction}</b>\n"
            f"<code>{symbol}</code> x {filled_qty} @ ₹{fill_px:,.2f} | Trail SL: ₹{signal['sl_price']:,.2f}"
        )
        return True

    def exit_leg(
        self,
        kite: Any,
        commodity: str,
        reason: str,
        order_type: str = "MARKET",
        limit_buffer_pct: float = 0.005,
        now_dt: Optional[datetime] = None,
        max_trades_per_day: int = 2,
    ) -> float:
        now_dt = now_dt or datetime.now()
        leg = self.state["commodities"][commodity]
        symbol = leg["symbol"]
        qty = int(leg["quantity"])
        direction = str(leg.get("direction", "LONG")).upper()
        tick_size = float(leg.get("tick_size") or 1.0)
        entry_px = float(leg.get("entry_price") or 0.0)

        try:
            cur_ltp = self._fetch_ltp(kite, symbol)
        except Exception as e:
            if is_token_error(e):
                raise
            cur_ltp = 0.0
        if cur_ltp <= 0:
            cur_ltp = float(leg.get("current_ltp") or entry_px)

        # 1. Resolve/cancel any still-working prior exit order BEFORE reading broker net qty
        prev_exit_px = 0.0
        prev_exit_oid = leg.get("exit_order_id")
        if self.mode == "LIVE" and prev_exit_oid:
            st = self.order_manager.get_order_status(str(prev_exit_oid))
            if st.get("status") not in TERMINAL_ORDER_STATES:
                try:
                    self.order_manager.cancel_order(str(prev_exit_oid))
                except Exception as exc:
                    logger.warning("[MCX-%s] Cancel working exit %s failed: %s", commodity, prev_exit_oid, exc)
                st = self.order_manager.get_order_status(str(prev_exit_oid))
                if st.get("status") not in TERMINAL_ORDER_STATES:
                    leg["exiting_reason"] = reason
                    self.save_state()
                    return 0.0
            if st.get("status") == "COMPLETE" and float(st.get("average_price") or 0.0) > 0:
                prev_exit_px = float(st["average_price"])
            leg["exit_order_id"] = None
            self.save_state()

        # 2. Check broker position AFTER prior exit order is terminal so a late fill never double-exits
        broker_info = self._read_broker_net_qty(kite, symbol)
        if broker_info is not None:
            net_qty, _ = broker_info
            matched = net_qty if direction == "LONG" else (-net_qty if net_qty < 0 else 0)
            if matched <= 0:
                final_px = prev_exit_px if prev_exit_px > 0 else cur_ltp
                close_reason = reason if prev_exit_px > 0 else "BROKER_RECONCILED"
                return self._record_closed_trade(commodity, final_px, qty, close_reason, now_dt, max_trades_per_day)
            if matched < qty:
                qty = matched

        def _place_exit(q_exit: int, otype: str) -> Tuple[int, float, str, str]:
            try:
                if direction == "LONG":
                    res = self.order_manager.sell(symbol=symbol, quantity=q_exit, price=cur_ltp,
                                                  order_type=otype, buffer_pct=limit_buffer_pct, tick_size=tick_size)
                else:
                    res = self.order_manager.buy_to_cover(symbol=symbol, quantity=q_exit, price=cur_ltp, reason=reason,
                                                          order_type=otype, buffer_pct=limit_buffer_pct, tick_size=tick_size)
                oid = str(res.get("order_id") or "")
                _, fq, ap, fmsg = self._verify_order_fill(oid, cur_ltp, q_exit, timeout_sec=15)
                return fq, ap, fmsg, oid
            except Exception as exc:
                if is_token_error(exc):
                    raise
                logger.error("[MCX-%s] Exit order error for %s: %s", commodity, symbol, exc)
                return 0, cur_ltp, "EXCEPTION", ""

        filled_qty, exit_px, fill_msg, exit_oid = _place_exit(qty, order_type)
        rem_qty = max(0, qty - filled_qty)

        if rem_qty > 0 and "NONTERMINAL_" in fill_msg:
            # Do NOT send a second MARKET order while exit_oid may still be live at Zerodha
            logger.critical("[MCX-%s] Exit order %s remained non-terminal (%s); withholding escalation to avoid double-sell.",
                            commodity, exit_oid, fill_msg)
            part_pnl = self._write_ledger_and_diag(commodity, exit_px, filled_qty, f"{reason}_PARTIAL", now_dt) if filled_qty > 0 else 0.0
            leg["quantity"] = rem_qty
            leg["exiting_reason"] = reason
            leg["exit_order_id"] = exit_oid
            self.save_state()
            return part_pnl

        if rem_qty > 0:
            post_info = self._read_broker_net_qty(kite, symbol)
            if post_info is not None:
                net_q, _ = post_info
                matched_rem = net_q if direction == "LONG" else (-net_q if net_q < 0 else 0)
                if matched_rem <= 0:
                    filled_qty = qty
                    rem_qty = 0
                else:
                    rem_qty = min(rem_qty, matched_rem)

        if rem_qty > 0:
            esc_fq, esc_px, esc_msg, esc_oid = _place_exit(rem_qty, "MARKET")
            if esc_fq > 0:
                tot_f = filled_qty + esc_fq
                exit_px = round((filled_qty * exit_px + esc_fq * esc_px) / tot_f, 2)
                filled_qty = tot_f
                rem_qty = max(0, qty - filled_qty)
            if rem_qty > 0 and "NONTERMINAL_" in esc_msg:
                leg["exit_order_id"] = esc_oid

        if rem_qty > 0:
            part_pnl = self._write_ledger_and_diag(commodity, exit_px, filled_qty, f"{reason}_PARTIAL", now_dt) if filled_qty > 0 else 0.0
            leg["quantity"] = rem_qty
            leg["exiting_reason"] = reason
            self.save_state()
            return part_pnl

        pnl = self._record_closed_trade(commodity, exit_px, filled_qty, reason, now_dt, max_trades_per_day)
        self._notify(
            f"<b>[MCX-{self.mode}] {commodity} EXIT ({reason})</b>\n"
            f"<code>{symbol}</code> x {filled_qty} @ ₹{exit_px:,.2f} | P&amp;L: <b>₹{pnl:+,.2f}</b>"
        )
        return pnl

    def step_commodity(
        self,
        kite: Any,
        commodity: str,
        contract_info: Tuple[str, int, float, int, int],
        lots: int = 2,
        orb_start_time: Optional[time] = None,
        entry_cutoff_time: time = time(23, 0),
        exit_cutoff_time: time = time(23, 15),
        max_trades_per_day: int = 2,
        candle_buffer_sec: int = 5,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.005,
        now_dt: Optional[datetime] = None,
    ) -> str:
        now_dt = now_dt or datetime.now()
        now_t = now_dt.time()
        eff_orb_start = orb_start_time or get_us_open_orb_time(now_dt.date())
        leg = self.state["commodities"][commodity]
        status = leg.get("status", "IDLE")

        if status == "ENTRY_PENDING":
            adopted = self._adopt_broker_position(kite, leg)
            if adopted < 0:
                return "ENTRY_PENDING"
            if adopted > 0:
                leg["status"] = "OPEN"
                if not leg.get("entry_counted"):
                    leg["trades_today"] = int(leg.get("trades_today", 0)) + 1
                    leg["entry_counted"] = True
                leg["quantity"] = adopted
                self.save_state()
                status = "OPEN"
            else:
                pending_oid = leg.get("entry_order_id")
                if self.mode == "LIVE" and pending_oid:
                    st = self.order_manager.get_order_status(str(pending_oid))
                    if st.get("status") not in TERMINAL_ORDER_STATES:
                        try:
                            self.order_manager.cancel_order(str(pending_oid))
                        except Exception as e:
                            logger.warning("[MCX-%s] Cancel pending entry %s failed: %s", commodity, pending_oid, e)
                        return "ENTRY_PENDING"
                leg.update({"status": "IDLE", "quantity": 0, "entry_order_id": None})
                self.save_state()
                return "IDLE"

        if status == "CLOSED":
            return "CLOSED"

        symbol, token, _, _, _ = contract_info
        orb_ready_dt = datetime.combine(now_dt.date(), eff_orb_start) + timedelta(minutes=5)

        if status == "IDLE":
            if int(leg.get("trades_today", 0)) >= max_trades_per_day:
                leg["status"] = "CLOSED"
                self.save_state()
                return "CLOSED"

            if now_dt < orb_ready_dt or now_t > entry_cutoff_time or now_t >= exit_cutoff_time:
                return "IDLE"
            if candle_buffer_sec > 0 and (now_dt.minute % 5 == 0) and (now_dt.second < candle_buffer_sec):
                return "IDLE"

            cur_bar = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
            if self._last_checked_bar.get(commodity) == cur_bar:
                return "IDLE"

            bars_df = self._fetch_5m_bars(kite, token, now_dt, eff_orb_start)
            sub = self._prepare_session_bars(bars_df, now_dt.date(), eff_orb_start, now_dt=now_dt)
            if sub.empty or sub.iloc[-1]["dt"] < (cur_bar - timedelta(minutes=5)):
                return "IDLE"
            if sub.loc[0, "dt"].time() != eff_orb_start:
                warn_key = (now_dt.date(), commodity)
                if warn_key not in self._warned_missing_orb:
                    self._warned_missing_orb.add(warn_key)
                    logger.warning("[MCX-%s] Expected ORB bar at %s, first bar was %s; skipping entry today.",
                                   commodity, eff_orb_start.strftime("%H:%M"), sub.loc[0, "dt"].strftime("%H:%M"))

            sig = self.evaluate_signal(bars_df, now_dt.date(), eff_orb_start, entry_cutoff_time, now_dt=now_dt)
            self._last_checked_bar[commodity] = cur_bar
            if sig:
                self.enter_leg(kite, commodity, contract_info, sig, lots, order_type, limit_buffer_pct, now_dt)
            return leg["status"]

        # Status == OPEN
        if not self.reconcile_leg(kite, commodity, now_dt, max_trades_per_day):
            return leg["status"]

        if leg.get("exiting_reason"):
            self.exit_leg(kite, commodity, str(leg["exiting_reason"]), "MARKET", limit_buffer_pct, now_dt, max_trades_per_day)
            return leg["status"]

        active_sym = leg["symbol"]
        direction = str(leg.get("direction", "LONG")).upper()
        sl_price = float(leg.get("sl_price") or 0.0)

        try:
            ltp = self._fetch_ltp(kite, active_sym)
        except Exception as e:
            if is_token_error(e):
                raise
            ltp = 0.0

        if ltp > 0:
            leg["current_ltp"] = ltp
            observe_premium(leg, ltp)

        if now_t >= exit_cutoff_time:
            self.exit_leg(kite, commodity, "EOD_CUTOFF", "MARKET", limit_buffer_pct, now_dt, max_trades_per_day)
            return leg["status"]

        if ltp > 0 and sl_price > 0:
            if (direction == "LONG" and ltp <= sl_price) or (direction == "SHORT" and ltp >= sl_price):
                self.exit_leg(kite, commodity, "TRAILING_SL_LTP", "MARKET", limit_buffer_pct, now_dt, max_trades_per_day)
                return leg["status"]

        cur_bar = now_dt.replace(minute=(now_dt.minute // 5) * 5, second=0, microsecond=0, tzinfo=None)
        if self._last_trail_bar.get(commodity) != cur_bar and not (
            candle_buffer_sec > 0 and (now_dt.minute % 5 == 0) and (now_dt.second < candle_buffer_sec)
        ):
            active_tok = int(leg.get("token") or token)
            bars_df = self._fetch_5m_bars(kite, active_tok, now_dt, eff_orb_start)
            sub = self._prepare_session_bars(bars_df, now_dt.date(), eff_orb_start, now_dt=now_dt)
            if not sub.empty and sub.iloc[-1]["dt"] >= (cur_bar - timedelta(minutes=5)):
                self._last_trail_bar[commodity] = cur_bar
                latest_bar = sub.iloc[-1]
                bar_breached = (
                    (direction == "LONG" and float(latest_bar["low"]) <= sl_price)
                    or (direction == "SHORT" and float(latest_bar["high"]) >= sl_price)
                )
                if sl_price > 0 and bar_breached:
                    self.exit_leg(kite, commodity, "TRAILING_SL_BAR", "MARKET", limit_buffer_pct, now_dt, max_trades_per_day)
                    return leg["status"]
                new_sl = self.compute_trailing_sl(bars_df, direction, sl_price, now_dt.date(), eff_orb_start, now_dt=now_dt)
                if new_sl != sl_price:
                    leg["sl_price"] = new_sl
                    self.save_state()

        if (py_time.time() - self._last_state_save_ts) >= 30.0:
            self.save_state()
        return leg["status"]

    def step(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        now_dt: Optional[datetime] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        now_dt = now_dt or datetime.now()
        statuses: Dict[str, str] = {}
        for commodity in self.commodities:
            try:
                c_info = self.resolve_futures_contract(instruments, commodity, today_date=now_dt.date())
                statuses[commodity] = self.step_commodity(kite, commodity, c_info, now_dt=now_dt, **kwargs)
            except Exception as e:
                if is_token_error(e):
                    raise
                logger.exception("[MCX-%s] Isolated step error (sibling commodities unaffected): %s", commodity, e)
                statuses[commodity] = self.state["commodities"][commodity].get("status", "IDLE")
        return statuses

    def run_loop(
        self,
        kite: Any,
        poll_seconds: int = 5,
        mcx_close_str: str = "23:30",
        ignore_holidays: bool = False,
        **step_kwargs: Any,
    ) -> None:
        instruments = None
        while True:
            now_dt = datetime.now()
            mcx_open, _ = is_mcx_market_open(now_dt, market_close_time=mcx_close_str, ignore_holidays=ignore_holidays)
            if not mcx_open:
                py_time.sleep(60)
                continue

            today_str = now_dt.strftime("%Y-%m-%d")
            if self.state.get("date") != today_str:
                self.state = self._empty_state(today_str)
                self._last_checked_bar = {c: None for c in self.commodities}
                self._last_trail_bar = {c: None for c in self.commodities}
                self._last_reconcile_ts = {c: 0.0 for c in self.commodities}
                self.save_state()
                instruments = None

            if instruments is None:
                try:
                    instruments = kite.instruments("MCX")
                except Exception as e:
                    if is_token_error(e):
                        kite = ensure_kite_session(kite, force_login=False)
                        if self.mode == "LIVE":
                            self.order_manager.kite = kite
                        instruments = kite.instruments("MCX")
                    else:
                        logger.error("[MCX] Failed to fetch MCX instruments: %s", e)
                        py_time.sleep(poll_seconds)
                        continue

            try:
                statuses = self.step(kite=kite, instruments=instruments, now_dt=now_dt, **step_kwargs)
                if all(st == "CLOSED" for st in statuses.values()):
                    py_time.sleep(60)
                    continue
            except Exception as e:
                if is_token_error(e):
                    kite = ensure_kite_session(kite, force_login=False)
                    if self.mode == "LIVE":
                        self.order_manager.kite = kite
                else:
                    logger.exception("[MCX] Error in MCXOrbDesk step: %s", e)

            py_time.sleep(poll_seconds)
