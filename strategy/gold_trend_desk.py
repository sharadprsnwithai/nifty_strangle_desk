"""MCX Gold Mini (GOLDM) Trend-Following OTM Credit Spread Swing Desk."""
from __future__ import annotations

import json
import logging
import os
import time as py_time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from kite.client import ensure_kite_session, is_token_error
from strategy.holidays import is_mcx_market_open
from strategy.ledger import append_trade_ledger, record_exit_diagnostic
from strategy.order_manager import OrderManager

logger = logging.getLogger("strategy.gold_trend")

DEFAULT_STATE_FILE = Path(__file__).resolve().parent.parent / "data" / "gold_trend_state.json"
DEFAULT_STRIKE_STEP = 500.0
DEFAULT_GOLDM_MULTIPLIER = 10  # GOLDM is quoted per 10g; 1 lot = 100g -> Rs 1/unit = Rs 10/lot


def _normalize_date(val: Any) -> Optional[date]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    try:
        return datetime.strptime(str(val)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def compute_daily_indicators(bars_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily EMA20, EMA50, and ATR14 on GOLDM daily OHLC bars."""
    if bars_df is None or bars_df.empty:
        return pd.DataFrame()
    df = bars_df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    prev_close = df["close"].shift(1)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()),
    )
    df["atr14"] = tr.rolling(14, min_periods=14).mean()
    return df


def evaluate_trend_signal(bars_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Evaluate daily trend regime on GOLDM futures:
      - BULL: Close > EMA20 > EMA50 -> Bull Put Spread (sell OTM PE, buy lower PE)
      - BEAR: Close < EMA20 < EMA50 -> Bear Call Spread (sell OTM CE, buy higher CE)
    """
    df = compute_daily_indicators(bars_df)
    if df.empty or len(df) < 50:
        return None
    latest = df.iloc[-1]
    atr14 = float(latest["atr14"]) if pd.notna(latest["atr14"]) else 0.0
    if atr14 <= 0:
        return None

    close = float(latest["close"])
    ema20 = float(latest["ema20"])
    ema50 = float(latest["ema50"])

    if close > ema20 and ema20 > ema50:
        return {
            "direction": "BULL",
            "opt_type": "PE",
            "spot": close,
            "ema20": ema20,
            "ema50": ema50,
            "atr14": atr14,
            "bar_date": str(latest["date"])[:10] if "date" in df.columns else "",
        }
    if close < ema20 and ema20 < ema50:
        return {
            "direction": "BEAR",
            "opt_type": "CE",
            "spot": close,
            "ema20": ema20,
            "ema50": ema50,
            "atr14": atr14,
            "bar_date": str(latest["date"])[:10] if "date" in df.columns else "",
        }
    return None


class GoldTrendDesk:
    """Manages MCX GOLDM Trend-Following Credit Spread entries, spread monitoring, pre-expiry exit, and reconciliation."""

    def __init__(
        self,
        order_manager: OrderManager,
        state_file: Optional[Path | str] = None,
        notifier: Optional[Any] = None,
    ):
        self.order_manager = order_manager
        self.mode = getattr(order_manager, "mode", "PAPER").upper()
        self.state_file = Path(state_file) if state_file is not None else DEFAULT_STATE_FILE
        self.notifier = notifier
        self._last_state_save_ts: float = 0.0
        self._last_reconcile_ts: float = 0.0
        self._last_trend_check_bar: Optional[datetime] = None
        self.state = self.load_state()

    @staticmethod
    def _empty_state(last_closed_date: Optional[str] = None, realized_pnl: float = 0.0) -> Dict[str, Any]:
        return {
            "desk": "DESK5_GOLDM",
            "status": "IDLE",
            "direction": None,
            "opt_type": None,
            "expiry": None,
            "lots": 0,
            "lot_size": 1,
            "pnl_multiplier": DEFAULT_GOLDM_MULTIPLIER,
            "product": "NRML",
            "short_symbol": None,
            "short_strike": 0.0,
            "short_tick": 0.5,
            "short_qty": 0,
            "short_entry": 0.0,
            "short_ltp": 0.0,
            "long_symbol": None,
            "long_strike": 0.0,
            "long_tick": 0.5,
            "long_qty": 0,
            "long_entry": 0.0,
            "long_ltp": 0.0,
            "entry_credit": 0.0,
            "current_spread": 0.0,
            "tp_fraction": 0.50,
            "sl_multiple": 1.00,
            "tp_credit": 0.0,
            "sl_credit": 0.0,
            "entry_date": None,
            "entry_time": None,
            "last_seen_trading_date": None,
            "last_ema_check_date": None,
            "trading_days_held": 0,
            "last_closed_date": last_closed_date,
            "last_exit_reason": None,
            "why_taken": "",
            "realized_pnl": realized_pnl,
            "short_exit_filled_qty": 0,
            "short_exit_weighted_val": 0.0,
            "long_exit_filled_qty": 0,
            "long_exit_weighted_val": 0.0,
        }

    def load_state(self) -> Dict[str, Any]:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("status"):
                    merged = self._empty_state()
                    merged.update(data)
                    return merged
            except Exception as e:
                logger.warning("Failed to load GOLDM state from %s: %s", self.state_file, e)
        return self._empty_state()

    def save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_name(f".{self.state_file.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)
        self._last_state_save_ts = py_time.time()

    def _notify(self, msg: str) -> None:
        if self.notifier is None:
            return
        try:
            self.notifier.send_message(msg)
        except Exception as e:
            logger.warning("Telegram notification failed: %s", e)

    @staticmethod
    def resolve_front_month_future(
        instruments: List[Dict[str, Any]],
        today_date: Optional[date] = None,
    ) -> Tuple[str, int, date, float]:
        """Resolve nearest active MCX GOLDM futures contract."""
        today = today_date or datetime.now().date()
        futs = []
        for inst in instruments:
            if inst.get("name") == "GOLDM" and inst.get("instrument_type") == "FUT":
                exp = _normalize_date(inst.get("expiry"))
                if exp is not None and exp >= today:
                    futs.append((exp, inst))
        if not futs:
            raise ValueError("No active MCX GOLDM futures found in instruments list.")
        futs.sort(key=lambda x: x[0])
        exp, chosen = futs[0]
        return (
            f"MCX:{chosen['tradingsymbol']}",
            int(chosen["instrument_token"]),
            exp,
            float(chosen.get("tick_size") or 1.0),
        )

    @staticmethod
    def resolve_spread_contracts(
        instruments: List[Dict[str, Any]],
        spot: float,
        atr14: float,
        opt_type: str,
        otm_atr_mult: float = 1.0,
        wing_width: int = 1500,
        min_dte: int = 10,
        max_dte: int = 25,
        strike_step: float = DEFAULT_STRIKE_STEP,
        today_date: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Select GOLDM option expiry in [min_dte, max_dte] and exact short + long OTM spread legs."""
        today = today_date or datetime.now().date()
        opt_upper = opt_type.upper()

        opt_insts = [
            inst
            for inst in instruments
            if inst.get("name") == "GOLDM" and inst.get("instrument_type") == opt_upper
        ]
        expiries = sorted(
            {
                exp
                for inst in opt_insts
                if (exp := _normalize_date(inst.get("expiry"))) is not None
                and min_dte <= (exp - today).days <= max_dte
            }
        )
        if not expiries:
            raise ValueError(
                f"No GOLDM {opt_upper} option expiry found within {min_dte}-{max_dte} DTE from {today}."
            )
        target_expiry = expiries[0]

        atm = round(spot / strike_step) * strike_step
        raw_dist = round((otm_atr_mult * atr14) / strike_step) * strike_step
        dist = max(raw_dist, strike_step)
        if opt_upper == "PE":
            short_strike = atm - dist
            long_strike = short_strike - wing_width
        else:
            short_strike = atm + dist
            long_strike = short_strike + wing_width

        short_inst = None
        long_inst = None
        for inst in opt_insts:
            if _normalize_date(inst.get("expiry")) != target_expiry:
                continue
            strike_val = float(inst.get("strike") or 0.0)
            if strike_val == float(short_strike):
                short_inst = inst
            elif strike_val == float(long_strike):
                long_inst = inst

        if short_inst is None or long_inst is None:
            raise ValueError(
                f"Could not find GOLDM {opt_upper} strikes {short_strike}/{long_strike} for expiry {target_expiry}"
            )

        lot_size = int(short_inst.get("lot_size") or 1)
        pnl_mult = max(1, DEFAULT_GOLDM_MULTIPLIER // max(1, lot_size))
        return {
            "expiry": target_expiry,
            "lot_size": lot_size,
            "pnl_multiplier": pnl_mult,
            "short_symbol": f"MCX:{short_inst['tradingsymbol']}",
            "short_strike": float(short_strike),
            "short_tick": float(short_inst.get("tick_size") or 0.5),
            "long_symbol": f"MCX:{long_inst['tradingsymbol']}",
            "long_strike": float(long_strike),
            "long_tick": float(long_inst.get("tick_size") or 0.5),
        }

    def _fetch_daily_goldm_bars(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        now_dt: datetime,
    ) -> Tuple[pd.DataFrame, float]:
        """Fetch ~110 days of daily GOLDM futures candles (stitching adjacent contracts if needed) plus live LTP."""
        fut_sym, fut_token, _, _ = self.resolve_front_month_future(instruments, today_date=now_dt.date())
        start_dt = now_dt - timedelta(days=120)
        records = kite.historical_data(fut_token, start_dt, now_dt, "day") or []
        df = pd.DataFrame(records)

        if len(df) < 55:
            # Stitch prior/next GOLDM contracts by date if front-month has <55 daily bars
            futs = sorted(
                [
                    (_normalize_date(i.get("expiry")), int(i["instrument_token"]))
                    for i in instruments
                    if i.get("name") == "GOLDM" and i.get("instrument_type") == "FUT" and i.get("expiry")
                ],
                key=lambda x: x[0] or date.max,
            )
            frames = [df] if not df.empty else []
            for _, tok in futs:
                if tok == fut_token:
                    continue
                try:
                    extra = kite.historical_data(tok, start_dt, now_dt, "day") or []
                    if extra:
                        frames.append(pd.DataFrame(extra))
                except Exception:
                    continue
            if frames:
                df = pd.concat(frames, ignore_index=True)
                df["date"] = pd.to_datetime(df["date"])
                df["_d"] = df["date"].dt.date
                df = df.drop_duplicates(subset=["_d"], keep="first").drop(columns=["_d"]).sort_values("date").reset_index(drop=True)

        fut_ltp = self._fetch_ltp(kite, fut_sym)
        if not df.empty and fut_ltp > 0:
            df["date"] = pd.to_datetime(df["date"])
            today_d = now_dt.date()
            if df["date"].dt.date.iloc[-1] == today_d:
                df.loc[df.index[-1], "close"] = fut_ltp
                df.loc[df.index[-1], "high"] = max(float(df.loc[df.index[-1], "high"]), fut_ltp)
                df.loc[df.index[-1], "low"] = min(float(df.loc[df.index[-1], "low"]), fut_ltp)
            else:
                new_row = pd.DataFrame([{
                    "date": pd.Timestamp(now_dt),
                    "open": fut_ltp,
                    "high": fut_ltp,
                    "low": fut_ltp,
                    "close": fut_ltp,
                    "volume": 0,
                }])
                df = pd.concat([df, new_row], ignore_index=True)
        return df, fut_ltp

    @staticmethod
    def _fetch_ltp(kite: Any, symbol: str) -> float:
        data = kite.ltp([symbol])
        payload = data.get(symbol) or {} if isinstance(data, dict) else {}
        try:
            return float(payload.get("last_price") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _fetch_spread_quotes(kite: Any, short_sym: str, long_sym: str) -> Tuple[float, float, float, float]:
        """Return (short_ltp, long_ltp, short_bid_ask_spread, long_bid_ask_spread)."""
        short_ltp, long_ltp = 0.0, 0.0
        short_ba, long_ba = 0.0, 0.0
        if hasattr(kite, "quote"):
            try:
                q = kite.quote([short_sym, long_sym])
                if isinstance(q, dict):
                    for sym, is_short in ((short_sym, True), (long_sym, False)):
                        p = q.get(sym) or {}
                        px = float(p.get("last_price") or 0.0)
                        depth = p.get("depth") or {}
                        buys = depth.get("buy") or []
                        sells = depth.get("sell") or []
                        ba = 0.0
                        if buys and sells:
                            bid = float(buys[0].get("price") or 0.0)
                            ask = float(sells[0].get("price") or 0.0)
                            if bid > 0 and ask > bid:
                                ba = ask - bid
                        if is_short:
                            short_ltp, short_ba = px, ba
                        else:
                            long_ltp, long_ba = px, ba
                    if short_ltp > 0 and long_ltp > 0:
                        return short_ltp, long_ltp, short_ba, long_ba
            except Exception as e:
                if is_token_error(e):
                    raise
        # Fallback to kite.ltp
        data = kite.ltp([short_sym, long_sym])
        if isinstance(data, dict):
            short_ltp = float((data.get(short_sym) or {}).get("last_price") or 0.0)
            long_ltp = float((data.get(long_sym) or {}).get("last_price") or 0.0)
        return short_ltp, long_ltp, short_ba, long_ba

    def _verify_order_fill(
        self,
        order_id: str,
        fallback_price: float,
        expected_qty: int,
        timeout_sec: int = 15,
    ) -> Tuple[bool, int, float, str]:
        """Poll OrderManager.get_order_status until complete, rejected, or timeout-cancelled."""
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
            logger.warning("[GOLDM] Cancel order %s on timeout failed: %s", order_id, e)
        st = self.order_manager.get_order_status(order_id)
        fq = int(st.get("filled_quantity") or 0)
        ap = float(st.get("average_price") or fallback_price)
        return (fq > 0), fq, ap, ("TIMEOUT_PARTIAL" if fq > 0 else "TIMEOUT_CANCELLED")

    def _get_broker_net_positions(self, kite: Any, short_sym: Optional[str], long_sym: Optional[str]) -> Optional[Dict[str, Tuple[int, float]]]:
        """Read broker net positions for short_sym and long_sym; returns None if unreadable."""
        if self.mode != "LIVE":
            return None
        try:
            net = kite.positions().get("net", [])
        except Exception as e:
            if is_token_error(e):
                raise
            logger.error("[GOLDM] Could not read broker positions: %s", e)
            return None

        short_tsym = str(short_sym or "").split(":")[-1]
        long_tsym = str(long_sym or "").split(":")[-1]
        res: Dict[str, Tuple[int, float]] = {}
        for p in net:
            tsym = p.get("tradingsymbol")
            if tsym in (short_tsym, long_tsym):
                qty = int(p.get("quantity") or 0)
                avg = float(p.get("average_price") or 0.0)
                prev_q, prev_a = res.get(tsym, (0, 0.0))
                res[tsym] = (prev_q + qty, avg if avg > 0 else prev_a)
        return res

    def _finalize_close(self, reason: str, now_dt: datetime, exit_short_px: float, exit_long_px: float) -> float:
        """Record realized P&L to trade_ledger.csv, emit Telegram summary, and return to IDLE."""
        short_qty = int(self.state.get("short_qty") or 0)
        long_qty = int(self.state.get("long_qty") or 0)
        short_entry = float(self.state.get("short_entry") or 0.0)
        long_entry = float(self.state.get("long_entry") or 0.0)
        mult = int(self.state.get("pnl_multiplier") or DEFAULT_GOLDM_MULTIPLIER)

        # Account for any partial exit quantities tracked during EXIT_SHORT_PENDING / EXIT_LONG_PENDING
        s_prev_q = int(self.state.get("short_exit_filled_qty") or 0)
        s_prev_v = float(self.state.get("short_exit_weighted_val") or 0.0)
        total_short_q = s_prev_q + short_qty
        eff_short_exit = ((s_prev_v + exit_short_px * short_qty) / total_short_q) if total_short_q > 0 else exit_short_px

        l_prev_q = int(self.state.get("long_exit_filled_qty") or 0)
        l_prev_v = float(self.state.get("long_exit_weighted_val") or 0.0)
        total_long_q = l_prev_q + long_qty
        eff_long_exit = ((l_prev_v + exit_long_px * long_qty) / total_long_q) if total_long_q > 0 else exit_long_px

        short_pnl = (short_entry - eff_short_exit) * total_short_q * mult
        long_pnl = (eff_long_exit - long_entry) * total_long_q * mult
        realized = round(short_pnl + long_pnl, 2)
        cum_realized = round(float(self.state.get("realized_pnl") or 0.0) + realized, 2)

        today_str = now_dt.strftime("%Y-%m-%d")
        inst_label = f"{self.state.get('short_symbol')} / {self.state.get('long_symbol')}"
        append_trade_ledger(
            {
                "date": today_str,
                "desk": "DESK5_GOLDM",
                "mode": self.mode,
                "direction": self.state.get("direction", ""),
                "instrument": inst_label,
                "lots": self.state.get("lots", 1),
                "quantity": total_short_q or total_long_q,
                "entry_time": f"{self.state.get('entry_date', '')} {self.state.get('entry_time', '')}".strip(),
                "exit_time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "entry_price": round(short_entry - long_entry, 2),
                "exit_price": round(eff_short_exit - eff_long_exit, 2),
                "why_taken": self.state.get("why_taken", ""),
                "exit_reason": reason,
                "realized_pnl": realized,
            },
            ledger_path=self.state_file.parent / "trade_ledger.csv",
        )
        record_exit_diagnostic(
            self.state_file.parent,
            {
                "desk": "DESK5_GOLDM",
                "mode": self.mode,
                "reason": reason,
                "short_symbol": self.state.get("short_symbol"),
                "long_symbol": self.state.get("long_symbol"),
                "short_entry": short_entry,
                "short_exit": eff_short_exit,
                "long_entry": long_entry,
                "long_exit": eff_long_exit,
                "realized_pnl": realized,
                "days_held": self.state.get("trading_days_held", 0),
            },
        )
        self._notify(
            f"<b>[GOLDM-{self.mode}] SPREAD CLOSED ({reason})</b>\n"
            f"Short: <code>{self.state.get('short_symbol')}</code> ({short_entry:.1f} → {eff_short_exit:.1f})\n"
            f"Long : <code>{self.state.get('long_symbol')}</code> ({long_entry:.1f} → {eff_long_exit:.1f})\n"
            f"Realized P&amp;L: <b>₹{realized:+,.2f}</b> (Days held: {self.state.get('trading_days_held', 0)})"
        )
        self.state = self._empty_state(last_closed_date=today_str, realized_pnl=cum_realized)
        self.state["last_exit_reason"] = reason
        self.save_state()
        return realized

    def _unwind_long_wing(self, kite: Any, qty: int, fallback_px: float, order_type: str, limit_buffer_pct: float, min_buffer_rs: float, product: str) -> bool:
        long_sym = self.state.get("long_symbol")
        long_tick = float(self.state.get("long_tick") or 0.5)
        if not long_sym or qty <= 0:
            return True
        try:
            ltp = self._fetch_ltp(kite, long_sym) or fallback_px
        except Exception:
            ltp = fallback_px
        if ltp <= 0:
            ltp = max(long_tick, fallback_px)
        res = self.order_manager.sell(
            symbol=long_sym,
            quantity=qty,
            price=ltp,
            order_type=order_type,
            buffer_pct=limit_buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=long_tick,
        )
        ok, filled, fill_px, msg = self._verify_order_fill(str(res.get("order_id") or ""), ltp, qty, timeout_sec=15)
        if ok and filled >= qty:
            return True
        rem = max(0, qty - filled)
        if rem > 0 and self.mode == "LIVE":
            logger.warning("[GOLDM] Long wing unwind incomplete (%d/%d, %s). Escalating %d to MARKET.", filled, qty, msg, rem)
            mkt_res = self.order_manager.sell(symbol=long_sym, quantity=rem, price=ltp, order_type="MARKET", product=product, tick_size=long_tick)
            m_ok, m_filled, _, _ = self._verify_order_fill(str(mkt_res.get("order_id") or ""), ltp, rem, timeout_sec=15)
            return m_ok and (filled + m_filled) >= qty
        return ok and filled > 0

    def enter_spread(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        signal: Dict[str, Any],
        lots: int = 1,
        otm_atr_mult: float = 1.25,
        wing_width: int = 1500,
        min_dte: int = 10,
        max_dte: int = 25,
        tp_fraction: float = 0.50,
        sl_multiple: float = 1.00,
        min_credit_pts: float = 20.0,
        max_bid_ask_spread: float = 150.0,
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        min_buffer_rs: float = 5.0,
        product: str = "NRML",
        now_dt: Optional[datetime] = None,
    ) -> bool:
        """Buy protective wing first, verify fill, then sell closer OTM leg."""
        now_dt = now_dt or datetime.now()
        spread = self.resolve_spread_contracts(
            instruments=instruments,
            spot=signal["spot"],
            atr14=signal["atr14"],
            opt_type=signal["opt_type"],
            otm_atr_mult=otm_atr_mult,
            wing_width=wing_width,
            min_dte=min_dte,
            max_dte=max_dte,
            today_date=now_dt.date(),
        )
        short_sym = spread["short_symbol"]
        long_sym = spread["long_symbol"]
        qty = lots * spread["lot_size"]

        short_ltp, long_ltp, short_ba, long_ba = self._fetch_spread_quotes(kite, short_sym, long_sym)
        if short_ltp <= 0 or long_ltp <= 0:
            logger.warning("[GOLDM] Skipping entry: invalid quotes %s=%.2f, %s=%.2f", short_sym, short_ltp, long_sym, long_ltp)
            return False
        if max_bid_ask_spread > 0 and (short_ba > max_bid_ask_spread or long_ba > max_bid_ask_spread):
            logger.warning(
                "[GOLDM] Skipping entry: wide bid-ask spread (%s=%.2f, %s=%.2f > %.2f)",
                short_sym, short_ba, long_sym, long_ba, max_bid_ask_spread,
            )
            return False

        est_credit = short_ltp - long_ltp
        if est_credit < min_credit_pts:
            logger.info("[GOLDM] Skipping entry: credit %.2f < min_credit_pts %.2f", est_credit, min_credit_pts)
            return False

        why_taken = (
            f"GOLDM {signal['direction']} ({signal['opt_type']} Spread) | Spot={signal['spot']:.0f} "
            f"EMA20={signal['ema20']:.0f} EMA50={signal['ema50']:.0f} ATR14={signal['atr14']:.0f}"
        )
        self.state.update({
            "status": "ENTRY_LONG_PENDING",
            "direction": signal["direction"],
            "opt_type": signal["opt_type"],
            "expiry": str(spread["expiry"]),
            "lots": lots,
            "lot_size": spread["lot_size"],
            "pnl_multiplier": spread["pnl_multiplier"],
            "product": product,
            "short_symbol": short_sym,
            "short_strike": spread["short_strike"],
            "short_tick": spread["short_tick"],
            "short_qty": 0,
            "short_entry": short_ltp,
            "short_ltp": short_ltp,
            "long_symbol": long_sym,
            "long_strike": spread["long_strike"],
            "long_tick": spread["long_tick"],
            "long_qty": qty,
            "long_entry": long_ltp,
            "long_ltp": long_ltp,
            "entry_date": now_dt.strftime("%Y-%m-%d"),
            "entry_time": now_dt.strftime("%H:%M:%S"),
            "last_seen_trading_date": now_dt.strftime("%Y-%m-%d"),
            "trading_days_held": 0,
            "tp_fraction": tp_fraction,
            "sl_multiple": sl_multiple,
            "why_taken": why_taken,
        })
        self.save_state()

        # 1. BUY protective wing FIRST for spread margin benefit & zero naked exposure
        buy_res = self.order_manager.buy(
            symbol=long_sym,
            quantity=qty,
            price=long_ltp,
            reason="SPREAD_HEDGE_ENTRY",
            order_type=order_type,
            buffer_pct=limit_buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=spread["long_tick"],
        )
        ok_long, long_filled, long_fill_px, long_msg = self._verify_order_fill(
            str(buy_res.get("order_id") or ""), long_ltp, qty, timeout_sec=15
        )
        if not ok_long or long_filled <= 0:
            book = self._get_broker_net_positions(kite, short_sym, long_sym)
            if book is None and self.mode == "LIVE":
                logger.critical("[GOLDM] Long wing status unknown (%s) and broker unreadable; holding ENTRY_LONG_PENDING.", long_msg)
                return False
            held_long = book.get(long_sym.split(":")[-1], (0, 0.0))[0] if book else 0
            if held_long <= 0:
                self.state = self._empty_state(
                    last_closed_date=self.state.get("last_closed_date"),
                    realized_pnl=float(self.state.get("realized_pnl") or 0.0),
                )
                self.save_state()
                logger.warning("[GOLDM] Long wing entry unfilled (%s). Confirmed flat.", long_msg)
                return False
            long_filled = held_long
            long_fill_px = book[long_sym.split(":")[-1]][1] or long_ltp

        # 2. Persist ENTRY_SHORT_PENDING, then SELL short leg matched to long_filled qty
        self.state.update({
            "status": "ENTRY_SHORT_PENDING",
            "long_qty": long_filled,
            "long_entry": long_fill_px,
            "long_ltp": long_fill_px,
        })
        self.save_state()

        sell_res = self.order_manager.sell(
            symbol=short_sym,
            quantity=long_filled,
            price=short_ltp,
            order_type=order_type,
            buffer_pct=limit_buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=spread["short_tick"],
        )
        ok_short, short_filled, short_fill_px, short_msg = self._verify_order_fill(
            str(sell_res.get("order_id") or ""), short_ltp, long_filled, timeout_sec=15
        )
        if not ok_short or short_filled <= 0:
            book = self._get_broker_net_positions(kite, short_sym, long_sym)
            if book is None and self.mode == "LIVE":
                logger.critical("[GOLDM] Short leg status unknown (%s) and broker unreadable; keeping ENTRY_SHORT_PENDING.", short_msg)
                return False
            held_short = abs(min(0, book.get(short_sym.split(":")[-1], (0, 0.0))[0])) if book else 0
            if held_short > 0:
                short_filled = held_short
                short_fill_px = book[short_sym.split(":")[-1]][1] or short_ltp
            else:
                logger.warning("[GOLDM] Short leg unfilled (%s). Unwinding protective long wing %s x %d.", short_msg, long_sym, long_filled)
                unwound = self._unwind_long_wing(kite, long_filled, long_fill_px, "MARKET", limit_buffer_pct, min_buffer_rs, product)
                if unwound:
                    self.state = self._empty_state(
                        last_closed_date=self.state.get("last_closed_date"),
                        realized_pnl=float(self.state.get("realized_pnl") or 0.0),
                    )
                    self.save_state()
                else:
                    logger.critical("[GOLDM] Failed to unwind long wing %s; keeping ENTRY_SHORT_PENDING for recovery.", long_sym)
                return False

        # If short partially filled less than long_filled, record exact filled quantities
        # (extra long coverage is risk-reducing; attempt to trim excess long cleanly)
        if short_filled < long_filled:
            excess = long_filled - short_filled
            if self._unwind_long_wing(kite, excess, long_fill_px, "MARKET", limit_buffer_pct, min_buffer_rs, product):
                long_filled = short_filled

        entry_credit = round(short_fill_px - long_fill_px, 2)
        self.state.update({
            "status": "OPEN",
            "short_qty": short_filled,
            "short_entry": short_fill_px,
            "short_ltp": short_fill_px,
            "long_qty": long_filled,
            "long_entry": long_fill_px,
            "long_ltp": long_fill_px,
            "entry_credit": entry_credit,
            "current_spread": entry_credit,
            "tp_credit": round(entry_credit * tp_fraction, 2),
            "sl_credit": round(entry_credit * sl_multiple, 2),
        })
        self.save_state()
        self._notify(
            f"<b>[GOLDM-{self.mode}] {signal['direction']} CREDIT SPREAD OPENED</b>\n"
            f"Short: <code>{short_sym}</code> x {short_filled} @ ₹{short_fill_px:.1f}\n"
            f"Long : <code>{long_sym}</code> x {long_filled} @ ₹{long_fill_px:.1f}\n"
            f"Net Credit: ₹{entry_credit:.1f} | TP: +{self.state['tp_credit']:.1f} | SL: -{self.state['sl_credit']:.1f}\n"
            f"Expiry: {spread['expiry']} | {why_taken}"
        )
        return True

    def exit_spread(
        self,
        kite: Any,
        reason: str,
        order_type: str = "MARKET",
        limit_buffer_pct: float = 0.05,
        min_buffer_rs: float = 5.0,
        now_dt: Optional[datetime] = None,
    ) -> Optional[float]:
        """Close short leg first (with MARKET escalation), then sell protective long wing."""
        now_dt = now_dt or datetime.now()
        short_sym = self.state.get("short_symbol")
        long_sym = self.state.get("long_symbol")
        short_qty = int(self.state.get("short_qty") or 0)
        long_qty = int(self.state.get("long_qty") or 0)
        short_tick = float(self.state.get("short_tick") or 0.5)
        long_tick = float(self.state.get("long_tick") or 0.5)
        product = self.state.get("product") or getattr(self.order_manager, "product", "NRML")

        short_ltp = float(self.state.get("short_ltp") or self.state.get("short_entry") or 0.0)
        long_ltp = float(self.state.get("long_ltp") or self.state.get("long_entry") or 0.0)
        try:
            s_q, l_q, _, _ = self._fetch_spread_quotes(kite, short_sym, long_sym)
            if s_q > 0:
                short_ltp = s_q
            if l_q > 0:
                long_ltp = l_q
        except Exception as e:
            if is_token_error(e):
                raise
            logger.warning("[GOLDM] Could not refresh quotes on %s exit; using last known prices.", reason)

        # Step 1: Close short leg FIRST
        if self.state.get("status") != "EXIT_LONG_PENDING" and short_qty > 0:
            self.state["status"] = "EXIT_SHORT_PENDING"
            self.state["last_exit_reason"] = reason
            self.save_state()

            btc_res = self.order_manager.buy_to_cover(
                symbol=short_sym,
                quantity=short_qty,
                price=short_ltp,
                reason=reason,
                order_type=order_type,
                buffer_pct=limit_buffer_pct,
                min_buffer_rs=min_buffer_rs,
                product=product,
                tick_size=short_tick,
            )
            ok_s, s_filled, s_fill_px, s_msg = self._verify_order_fill(
                str(btc_res.get("order_id") or ""), short_ltp, short_qty, timeout_sec=15
            )
            if s_filled > 0:
                self.state["short_exit_filled_qty"] = int(self.state.get("short_exit_filled_qty") or 0) + s_filled
                self.state["short_exit_weighted_val"] = float(self.state.get("short_exit_weighted_val") or 0.0) + (s_fill_px * s_filled)
                short_qty = max(0, short_qty - s_filled)
                self.state["short_qty"] = short_qty
                self.save_state()

            if short_qty > 0 and self.mode == "LIVE":
                logger.warning("[GOLDM] Short exit incomplete (%s, rem=%d). Escalating to MARKET.", s_msg, short_qty)
                mkt_res = self.order_manager.buy_to_cover(
                    symbol=short_sym,
                    quantity=short_qty,
                    price=short_ltp,
                    reason=f"{reason}_MKT",
                    order_type="MARKET",
                    product=product,
                    tick_size=short_tick,
                )
                _, m_filled, m_px, _ = self._verify_order_fill(
                    str(mkt_res.get("order_id") or ""), short_ltp, short_qty, timeout_sec=15
                )
                if m_filled > 0:
                    self.state["short_exit_filled_qty"] = int(self.state.get("short_exit_filled_qty") or 0) + m_filled
                    self.state["short_exit_weighted_val"] = float(self.state.get("short_exit_weighted_val") or 0.0) + (m_px * m_filled)
                    short_qty = max(0, short_qty - m_filled)
                    self.state["short_qty"] = short_qty
                    self.save_state()

            if short_qty > 0:
                logger.critical("[GOLDM] Short leg %s still has %d qty pending exit; holding long wing until short closes.", short_sym, short_qty)
                self._notify(f"🚨 <b>[GOLDM-{self.mode}] SHORT EXIT INCOMPLETE</b>\n<code>{short_sym}</code> rem={short_qty}. Retrying next tick.")
                return None

            short_ltp = s_fill_px if ok_s and s_filled > 0 else short_ltp

        # Step 2: Short leg confirmed 0 -> Exit protective long wing
        self.state["status"] = "EXIT_LONG_PENDING"
        self.state["last_exit_reason"] = reason
        self.save_state()
        if long_qty > 0:
            sell_res = self.order_manager.sell(
                symbol=long_sym,
                quantity=long_qty,
                price=long_ltp,
                order_type=order_type,
                buffer_pct=limit_buffer_pct,
                min_buffer_rs=min_buffer_rs,
                product=product,
                tick_size=long_tick,
            )
            ok_l, l_filled, l_fill_px, l_msg = self._verify_order_fill(
                str(sell_res.get("order_id") or ""), long_ltp, long_qty, timeout_sec=15
            )
            if l_filled > 0:
                self.state["long_exit_filled_qty"] = int(self.state.get("long_exit_filled_qty") or 0) + l_filled
                self.state["long_exit_weighted_val"] = float(self.state.get("long_exit_weighted_val") or 0.0) + (l_fill_px * l_filled)
                long_qty = max(0, long_qty - l_filled)
                self.state["long_qty"] = long_qty
                self.save_state()

            if long_qty > 0 and self.mode == "LIVE":
                logger.warning("[GOLDM] Long wing exit incomplete (%s, rem=%d). Escalating to MARKET.", l_msg, long_qty)
                mkt_l = self.order_manager.sell(
                    symbol=long_sym,
                    quantity=long_qty,
                    price=long_ltp,
                    order_type="MARKET",
                    product=product,
                    tick_size=long_tick,
                )
                _, ml_filled, ml_px, _ = self._verify_order_fill(
                    str(mkt_l.get("order_id") or ""), long_ltp, long_qty, timeout_sec=15
                )
                if ml_filled > 0:
                    self.state["long_exit_filled_qty"] = int(self.state.get("long_exit_filled_qty") or 0) + ml_filled
                    self.state["long_exit_weighted_val"] = float(self.state.get("long_exit_weighted_val") or 0.0) + (ml_px * ml_filled)
                    long_qty = max(0, long_qty - ml_filled)
                    self.state["long_qty"] = long_qty
                    self.save_state()

            if long_qty > 0:
                logger.critical("[GOLDM] Long wing %s still has %d qty pending exit; retrying next tick.", long_sym, long_qty)
                return None

            long_ltp = l_fill_px if ok_l and l_filled > 0 else long_ltp

        return self._finalize_close(reason, now_dt, exit_short_px=short_ltp, exit_long_px=long_ltp)

    def reconcile_positions(self, kite: Any, now_dt: Optional[datetime] = None) -> bool:
        """Verify live spread legs against Kite positions(); handle manual exits and pending crash states."""
        status = self.state.get("status", "IDLE")
        if self.mode != "LIVE" or status == "IDLE":
            return True

        now_dt = now_dt or datetime.now()
        if status == "OPEN":
            now_ts = py_time.time()
            if (now_ts - self._last_reconcile_ts) < 60.0:
                return True
            self._last_reconcile_ts = now_ts

        short_sym = self.state.get("short_symbol")
        long_sym = self.state.get("long_symbol")
        book = self._get_broker_net_positions(kite, short_sym, long_sym)
        if book is None:
            return True

        s_tsym = str(short_sym or "").split(":")[-1]
        l_tsym = str(long_sym or "").split(":")[-1]
        b_short = abs(min(0, book.get(s_tsym, (0, 0.0))[0]))
        b_long = max(0, book.get(l_tsym, (0, 0.0))[0])

        if b_short == 0 and b_long == 0:
            s_px = float(self.state.get("short_ltp") or self.state.get("short_entry") or 0.0)
            l_px = float(self.state.get("long_ltp") or self.state.get("long_entry") or 0.0)
            self._finalize_close("BROKER_RECONCILED", now_dt, exit_short_px=s_px, exit_long_px=l_px)
            return False

        if status in ("ENTRY_LONG_PENDING", "ENTRY_SHORT_PENDING"):
            if b_short > 0 and b_long > 0:
                s_avg = book[s_tsym][1] or float(self.state.get("short_entry") or 0.0)
                l_avg = book[l_tsym][1] or float(self.state.get("long_entry") or 0.0)
                cred = round(s_avg - l_avg, 2)
                tp_frac = float(self.state.get("tp_fraction") or 0.50)
                sl_mult = float(self.state.get("sl_multiple") or 1.00)
                self.state.update({
                    "status": "OPEN",
                    "short_qty": b_short,
                    "short_entry": s_avg,
                    "long_qty": b_long,
                    "long_entry": l_avg,
                    "entry_credit": cred,
                    "tp_credit": round(cred * tp_frac, 2),
                    "sl_credit": round(cred * sl_mult, 2),
                })
                self.save_state()
                logger.info("[GOLDM] Recovered pending entry as OPEN (%s short=%d, %s long=%d).", s_tsym, b_short, l_tsym, b_long)
                return True
            if b_short == 0 and b_long > 0:
                logger.warning("[GOLDM] Pending entry has orphan long wing %s x %d; unwinding.", l_tsym, b_long)
                if self._unwind_long_wing(kite, b_long, float(self.state.get("long_entry") or 0.0), "MARKET", 0.05, 5.0, self.state.get("product", "NRML")):
                    self.state = self._empty_state(
                        last_closed_date=self.state.get("last_closed_date"),
                        realized_pnl=float(self.state.get("realized_pnl") or 0.0),
                    )
                    self.save_state()
                return False
            if b_short > 0 and b_long == 0:
                logger.critical("[GOLDM] Pending entry left NAKED short %s x %d! Closing immediately.", s_tsym, b_short)
                self.state.update({"status": "OPEN", "short_qty": b_short, "long_qty": 0})
                self.exit_spread(kite, "NAKED_SHORT_PROTECTION", order_type="MARKET", now_dt=now_dt)
                return False

        if status == "OPEN" and b_short > 0 and b_long == 0:
            logger.critical("[GOLDM] Protective long wing %s was closed at broker leaving NAKED short %s x %d! Closing short immediately.", l_tsym, s_tsym, b_short)
            self.state["long_qty"] = 0
            self.state["short_qty"] = b_short
            self.exit_spread(kite, "NAKED_SHORT_PROTECTION", order_type="MARKET", now_dt=now_dt)
            return False

        if status == "OPEN" and b_short == 0 and b_long > 0:
            logger.warning("[GOLDM] Short leg %s closed externally; closing remaining long wing %s x %d.", s_tsym, l_tsym, b_long)
            self.state["short_qty"] = 0
            self.state["long_qty"] = b_long
            self.exit_spread(kite, "SHORT_CLOSED_EXTERNALLY", order_type="MARKET", now_dt=now_dt)
            return False

        if status in ("EXIT_SHORT_PENDING", "EXIT_LONG_PENDING"):
            prev_short = int(self.state.get("short_qty") or 0)
            if b_short < prev_short:
                covered = prev_short - b_short
                est_s_px = float(self.state.get("short_ltp") or self.state.get("short_entry") or 0.0)
                self.state["short_exit_filled_qty"] = int(self.state.get("short_exit_filled_qty") or 0) + covered
                self.state["short_exit_weighted_val"] = float(self.state.get("short_exit_weighted_val") or 0.0) + (est_s_px * covered)
            prev_long = int(self.state.get("long_qty") or 0)
            if b_long < prev_long:
                sold = prev_long - b_long
                est_l_px = float(self.state.get("long_ltp") or self.state.get("long_entry") or 0.0)
                self.state["long_exit_filled_qty"] = int(self.state.get("long_exit_filled_qty") or 0) + sold
                self.state["long_exit_weighted_val"] = float(self.state.get("long_exit_weighted_val") or 0.0) + (est_l_px * sold)
            self.state["short_qty"] = b_short
            self.state["long_qty"] = b_long
            self.exit_spread(kite, self.state.get("last_exit_reason") or "RECOVERY_EXIT", order_type="MARKET", now_dt=now_dt)
            return False

        return True

    def step(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        lots: int = 1,
        otm_atr_mult: float = 1.25,
        wing_width: int = 1500,
        min_dte: int = 10,
        max_dte: int = 25,
        force_exit_dte: int = 3,
        max_hold_days: int = 10,
        tp_fraction: float = 0.50,
        sl_multiple: float = 1.00,
        use_ema_exit: bool = True,
        ema_exit_time: time = time(22, 15),
        min_credit_pts: float = 20.0,
        max_bid_ask_spread: float = 150.0,
        entry_start_time: time = time(18, 30),
        entry_end_time: time = time(22, 30),
        order_type: str = "LIMIT",
        limit_buffer_pct: float = 0.05,
        min_buffer_rs: float = 5.0,
        product: str = "NRML",
        cooldown_days: int = 1,
        now_dt: Optional[datetime] = None,
    ) -> str:
        """Execute one polling cycle: reconcile/recover, monitor open spread, or enter on daily trend."""
        now_dt = now_dt or datetime.now()
        today_d = now_dt.date()
        today_str = today_d.strftime("%Y-%m-%d")
        now_t = now_dt.time()

        if self.state.get("status") != "IDLE":
            if not self.reconcile_positions(kite, now_dt=now_dt):
                return self.state["status"]

        status = self.state.get("status", "IDLE")
        if status == "OPEN":
            if self.state.get("last_seen_trading_date") != today_str:
                self.state["last_seen_trading_date"] = today_str
                self.state["trading_days_held"] = int(self.state.get("trading_days_held") or 0) + 1
                self.save_state()

            exp_d = _normalize_date(self.state.get("expiry"))
            dte_rem = (exp_d - today_d).days if exp_d is not None else 999
            days_held = int(self.state.get("trading_days_held") or 0)

            short_sym = self.state["short_symbol"]
            long_sym = self.state["long_symbol"]
            quotes_ok = False
            try:
                s_ltp, l_ltp, _, _ = self._fetch_spread_quotes(kite, short_sym, long_sym)
                if s_ltp > 0 and l_ltp > 0:
                    quotes_ok = True
                    self.state["short_ltp"] = s_ltp
                    self.state["long_ltp"] = l_ltp
                    self.state["current_spread"] = round(s_ltp - l_ltp, 2)
            except Exception as e:
                if is_token_error(e):
                    raise
                logger.warning("[GOLDM] Quote fetch failed while monitoring %s: %s", short_sym, e)

            entry_credit = float(self.state.get("entry_credit") or 0.0)
            short_qty = max(1, int(self.state.get("short_qty") or 1))
            long_qty = int(self.state.get("long_qty") or 0)
            if quotes_ok:
                s_ent = float(self.state.get("short_entry") or 0.0)
                l_ent = float(self.state.get("long_entry") or 0.0)
                unrealized_pts = ((s_ent - float(self.state["short_ltp"])) * short_qty + (float(self.state["long_ltp"]) - l_ent) * long_qty) / short_qty
            else:
                cur_spread = float(self.state.get("current_spread") or entry_credit)
                unrealized_pts = entry_credit - cur_spread
            tp_credit = float(self.state.get("tp_credit") or entry_credit * tp_fraction)
            sl_credit = float(self.state.get("sl_credit") or entry_credit * sl_multiple)

            if dte_rem <= force_exit_dte:
                self.exit_spread(kite, "PRE_EXPIRY_GUARD", order_type="MARKET", limit_buffer_pct=limit_buffer_pct, min_buffer_rs=min_buffer_rs, now_dt=now_dt)
            elif days_held >= max_hold_days:
                self.exit_spread(kite, "MAX_HOLD_DAYS", order_type="MARKET", limit_buffer_pct=limit_buffer_pct, min_buffer_rs=min_buffer_rs, now_dt=now_dt)
            elif quotes_ok and unrealized_pts <= -sl_credit:
                self.exit_spread(kite, "SPREAD_SL", order_type="MARKET", limit_buffer_pct=limit_buffer_pct, min_buffer_rs=min_buffer_rs, now_dt=now_dt)
            elif quotes_ok and unrealized_pts >= tp_credit:
                self.exit_spread(kite, "SPREAD_TP", order_type=order_type, limit_buffer_pct=limit_buffer_pct, min_buffer_rs=min_buffer_rs, now_dt=now_dt)
            elif use_ema_exit and now_t >= ema_exit_time and self.state.get("last_ema_check_date") != today_str:
                self.state["last_ema_check_date"] = today_str
                try:
                    bars_df, _ = self._fetch_daily_goldm_bars(kite, instruments, now_dt)
                    ind_df = compute_daily_indicators(bars_df)
                    if not ind_df.empty and pd.notna(ind_df.iloc[-1]["ema20"]):
                        cur_c = float(ind_df.iloc[-1]["close"])
                        cur_ema20 = float(ind_df.iloc[-1]["ema20"])
                        cur_dir = self.state.get("direction")
                        if (cur_dir == "BULL" and cur_c < cur_ema20) or (cur_dir == "BEAR" and cur_c > cur_ema20):
                            logger.info("[GOLDM] Daily EMA20 trend break (%s: Close=%.0f vs EMA20=%.0f); closing spread.", cur_dir, cur_c, cur_ema20)
                            self.exit_spread(kite, "EMA20_TREND_BREAK", order_type=order_type, limit_buffer_pct=limit_buffer_pct, min_buffer_rs=min_buffer_rs, now_dt=now_dt)
                            return self.state["status"]
                except Exception as e:
                    if is_token_error(e):
                        raise
                    logger.warning("[GOLDM] EMA20 trend-break check failed: %s", e)
                self.save_state()
            elif (py_time.time() - self._last_state_save_ts) >= 60.0:
                self.save_state()

            return self.state["status"]

        if status != "IDLE":
            return status

        # Entry gate: check cooldown and liquid US/MCX evening window
        last_closed = _normalize_date(self.state.get("last_closed_date"))
        if last_closed is not None and (today_d - last_closed).days < cooldown_days:
            return "IDLE"
        if not (entry_start_time <= now_t <= entry_end_time):
            return "IDLE"

        # Evaluate daily trend at most once per 15-minute bar
        cur_bar = now_dt.replace(minute=(now_dt.minute // 15) * 15, second=0, microsecond=0, tzinfo=None)
        if self._last_trend_check_bar == cur_bar:
            return "IDLE"
        self._last_trend_check_bar = cur_bar

        bars_df, fut_ltp = self._fetch_daily_goldm_bars(kite, instruments, now_dt)
        signal = evaluate_trend_signal(bars_df)
        if signal is None:
            logger.info("[GOLDM] No trend alignment (Spot=%.0f); staying IDLE.", fut_ltp)
            return "IDLE"

        logger.info(
            "[GOLDM] Signal %s (%s Spread) | Spot=%.0f EMA20=%.0f EMA50=%.0f ATR14=%.0f",
            signal["direction"], signal["opt_type"], signal["spot"], signal["ema20"], signal["ema50"], signal["atr14"],
        )
        self.enter_spread(
            kite=kite,
            instruments=instruments,
            signal=signal,
            lots=lots,
            otm_atr_mult=otm_atr_mult,
            wing_width=wing_width,
            min_dte=min_dte,
            max_dte=max_dte,
            tp_fraction=tp_fraction,
            sl_multiple=sl_multiple,
            min_credit_pts=min_credit_pts,
            max_bid_ask_spread=max_bid_ask_spread,
            order_type=order_type,
            limit_buffer_pct=limit_buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            now_dt=now_dt,
        )
        return self.state["status"]

    def run_loop(
        self,
        kite: Any,
        poll_seconds: int = 15,
        ignore_holidays: bool = False,
        mcx_close_time: str = "23:30",
        **step_kwargs: Any,
    ) -> None:
        """Continuous MCX swing desk loop (09:00-23:30 IST)."""
        instruments = None
        last_inst_date: Optional[date] = None
        while True:
            now_dt = datetime.now()
            market_open, _ = is_mcx_market_open(now_dt, market_close_time=mcx_close_time, ignore_holidays=ignore_holidays)
            if not market_open:
                py_time.sleep(60)
                continue

            if instruments is None or last_inst_date != now_dt.date():
                try:
                    instruments = kite.instruments("MCX")
                    last_inst_date = now_dt.date()
                except Exception as e:
                    if is_token_error(e):
                        kite = ensure_kite_session(kite, force_login=False)
                        self.order_manager.kite = kite if self.mode == "LIVE" else None
                        instruments = kite.instruments("MCX")
                        last_inst_date = now_dt.date()
                    else:
                        logger.error("[GOLDM] Failed to fetch MCX instruments: %s", e)
                        py_time.sleep(poll_seconds)
                        continue

            try:
                self.step(kite=kite, instruments=instruments, now_dt=now_dt, **step_kwargs)
            except Exception as e:
                if is_token_error(e):
                    kite = ensure_kite_session(kite, force_login=False)
                    self.order_manager.kite = kite if self.mode == "LIVE" else None
                else:
                    logger.exception("[GOLDM] Error in GoldTrendDesk step: %s", e)

            py_time.sleep(poll_seconds)
