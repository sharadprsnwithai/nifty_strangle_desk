"""Alert-only 09:30 Range Break + Reversal (RBR) options desk.

The desk tracks a manual/paper position and sends Telegram instructions. It
never submits, modifies, or cancels broker orders.
"""
from __future__ import annotations

import logging
import math
import time as time_module
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from notifications.telegram import TelegramNotifier
from strategy.holidays import is_market_open
from strategy.specs import UnderlyingSpec, get_underlying_spec
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.rbr")
IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = time(9, 15)
RANGE_END = time(9, 30)
FIRST_SIGNAL_TIME = time(9, 30)
DEFAULT_EXIT_TIME = time(15, 15)


def _as_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class RbrConfig:
    underlying: str = "NIFTY"
    lots: int = 1
    exit_time: time = DEFAULT_EXIT_TIME
    skip_0_1_dte: bool = False
    use_hedge: bool = False
    candle_buffer_seconds: int = 5


class RbrDesk:
    """Evaluate RBR spot rules and emit manual option-entry/exit alerts."""

    def __init__(
        self,
        notifier: Optional[TelegramNotifier] = None,
        state_file: Optional[Path | str] = None,
        config: Optional[RbrConfig] = None,
    ) -> None:
        self.config = config or RbrConfig()
        spec = get_underlying_spec(self.config.underlying)
        if spec is None or spec.index_token is None:
            raise ValueError(f"Unsupported index underlying: {self.config.underlying}")
        self.spec: UnderlyingSpec = spec
        if self.config.lots < 1:
            raise ValueError("lots must be at least 1")
        if self.config.exit_time not in (time(15, 15), time(15, 25)):
            raise ValueError("exit_time must be 15:15 or 15:25")
        if self.config.candle_buffer_seconds < 0:
            raise ValueError("candle_buffer_seconds cannot be negative")
        self.notifier = notifier
        self.state_file = Path(state_file) if state_file else Path("data/rbr_state.json")
        self._store = JsonStateStore(self.state_file, enable_fallback=True)
        self.state = self._load_or_init_state(datetime.now(IST).date())

    def _empty_state(self, session_date: date) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "desk": "RBR",
            "mode": "ALERT_ONLY",
            "underlying": self.config.underlying,
            "config": {
                "lots": self.config.lots,
                "exit_time": self.config.exit_time.strftime("%H:%M"),
                "skip_0_1_dte": self.config.skip_0_1_dte,
                "use_hedge": self.config.use_hedge,
            },
            "date": session_date.isoformat(),
            "status": "WAITING_RANGE",
            "range_high": None,
            "range_low": None,
            "initial_entry_used": False,
            "trade_count": 0,
            "last_processed_signal_bar": None,
            "active_position": None,
            "trades": [],
            "realized_pnl_estimate": 0.0,
        }

    def _load_or_init_state(self, session_date: date) -> Dict[str, Any]:
        saved = self._store.load()
        if (
            isinstance(saved, dict)
            and saved.get("date") == session_date.isoformat()
            and saved.get("underlying") == self.config.underlying
        ):
            saved_config = saved.get("config")
            current_config = self._empty_state(session_date)["config"]
            if saved_config and saved_config != current_config and (
                saved.get("active_position") or saved.get("initial_entry_used")
            ):
                raise ValueError(
                    "RBR configuration differs from today's persisted session state. "
                    "Keep the original settings or review/reset the state file before restarting."
                )
            if saved_config is None:
                saved["config"] = current_config
            return saved
        if isinstance(saved, dict) and saved.get("active_position"):
            logger.warning(
                "Prior RBR alert-only position from %s was still marked active; reset for %s. Review the prior alert history.",
                saved.get("date"), session_date,
            )
            self._notify(
                f"RBR WARNING: prior {self.config.underlying} alert-only position dated {saved.get('date')} "
                "was still marked open at reset. Review manually; no broker order was sent."
            )
        return self._empty_state(session_date)

    def _save(self) -> None:
        if not self._store.save(self.state):
            logger.error("Could not persist RBR state at %s", self.state_file)

    def _notify(self, message: str) -> bool:
        if self.notifier is None:
            logger.info("RBR alert: %s", message)
            return False
        try:
            return bool(self.notifier.send_message(message))
        except Exception:
            logger.exception("RBR Telegram notification failed")
            return False

    @staticmethod
    def _local_timestamp(value: Any) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize(IST)
        return ts.tz_convert(IST)

    def _completed_bars(self, kite: Any, now_dt: datetime) -> pd.DataFrame:
        start = now_dt.replace(hour=MARKET_OPEN.hour, minute=MARKET_OPEN.minute, second=0, microsecond=0)
        records = kite.historical_data(
            self.spec.index_token,
            start,
            now_dt,
            "5minute",
        )
        if not records:
            return pd.DataFrame()
        bars = pd.DataFrame(records)
        if "date" not in bars.columns:
            logger.warning("RBR historical bars have no date column")
            return pd.DataFrame()
        bars["dt"] = bars["date"].map(self._local_timestamp)
        threshold = pd.Timestamp(now_dt) - pd.Timedelta(seconds=self.config.candle_buffer_seconds)
        bars = bars[(bars["dt"].dt.date == now_dt.date()) & (bars["dt"] + pd.Timedelta(minutes=5) <= threshold)]
        return bars.sort_values("dt").reset_index(drop=True)

    @staticmethod
    def _round_strike(spot: float, step: float) -> float:
        return math.floor(spot / step + 0.5) * step

    @staticmethod
    def _spot_ltp(kite: Any, symbol: str) -> float:
        payload = kite.ltp([symbol])
        row = payload.get(symbol, {}) if isinstance(payload, dict) else {}
        price = float(row.get("last_price") or 0.0)
        if price <= 0:
            raise ValueError(f"No usable spot quote for {symbol}")
        return price

    @staticmethod
    def _option_quotes(kite: Any, contracts: List[Dict[str, Any]]) -> Dict[str, float]:
        symbols = [f"NFO:{c['tradingsymbol']}" for c in contracts if c.get("tradingsymbol")]
        quotes: Dict[str, float] = {}
        for start in range(0, len(symbols), 100):
            chunk = symbols[start:start + 100]
            payload = kite.ltp(chunk)
            if not isinstance(payload, dict):
                continue
            for symbol in chunk:
                row = payload.get(symbol) or {}
                try:
                    quotes[symbol] = float(row.get("last_price") or 0.0)
                except (TypeError, ValueError):
                    quotes[symbol] = 0.0
        return quotes

    def _expiry_contracts(
        self,
        instruments: List[Dict[str, Any]],
        session_date: date,
    ) -> Tuple[date, List[Dict[str, Any]]]:
        options = [
            item for item in instruments
            if item.get("name") == self.config.underlying
            and item.get("instrument_type") in ("CE", "PE")
            and item.get("expiry")
        ]
        expiries = sorted({
            expiry for expiry in (_as_date(item.get("expiry")) for item in options)
            if expiry is not None and expiry >= session_date
        })
        if not expiries:
            raise ValueError(f"No upcoming {self.config.underlying} option expiry in NFO instruments")
        selected = 1 if self.config.skip_0_1_dte and (expiries[0] - session_date).days <= 1 else 0
        if selected >= len(expiries):
            raise ValueError("Next-week expiry requested but not present in the NFO instrument list")
        expiry = expiries[selected]
        same_expiry = [
            item for item in options
            if _as_date(item.get("expiry")) == expiry
        ]
        return expiry, same_expiry

    def _choose_short_contract(
        self,
        kite: Any,
        contracts: List[Dict[str, Any]],
        side: str,
        spot: float,
    ) -> Tuple[Dict[str, Any], float]:
        step = float(self.spec.strike_step)
        target = self._round_strike(spot, step)
        pool = [c for c in contracts if c.get("instrument_type") == side]
        pool.sort(key=lambda c: (abs(float(c.get("strike") or 0) - target), float(c.get("strike") or 0)))
        if not pool:
            raise ValueError(f"No {side} contracts available for selected expiry")
        quotes = self._option_quotes(kite, pool)
        for contract in pool:
            symbol = f"NFO:{contract['tradingsymbol']}"
            premium = quotes.get(symbol, 0.0)
            if premium > 0:
                return contract, premium
        raise ValueError(f"No quoted {side} strike near rounded ATM {target:.0f}")

    def _choose_hedge_contract(
        self,
        kite: Any,
        contracts: List[Dict[str, Any]],
        side: str,
        short_strike: float,
    ) -> Tuple[Dict[str, Any], float]:
        pool = [
            c for c in contracts
            if c.get("instrument_type") == side
            and ((float(c.get("strike") or 0) > short_strike) if side == "CE" else (float(c.get("strike") or 0) < short_strike))
        ]
        if not pool:
            raise ValueError(f"No farther OTM {side} hedge strikes available")
        quotes = self._option_quotes(kite, pool)
        quoted = [
            (abs(quotes.get(f"NFO:{c['tradingsymbol']}", 0.0) - 20.0), c, quotes.get(f"NFO:{c['tradingsymbol']}", 0.0))
            for c in pool
            if quotes.get(f"NFO:{c['tradingsymbol']}", 0.0) > 0
        ]
        if not quoted:
            raise ValueError(f"No quoted far OTM {side} option is available for the hedge")
        _, contract, premium = min(quoted, key=lambda row: row[0])
        return contract, premium

    def _make_position(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        side: str,
        spot: float,
        now_dt: datetime,
    ) -> Dict[str, Any]:
        expiry, contracts = self._expiry_contracts(instruments, now_dt.date())
        short, premium = self._choose_short_contract(kite, contracts, side, spot)
        lot_size = int(short.get("lot_size") or self.spec.default_lot_size)
        quantity = self.config.lots * lot_size
        hedge = None
        if self.config.use_hedge:
            hedge_contract, hedge_premium = self._choose_hedge_contract(
                kite, contracts, side, float(short["strike"]),
            )
            hedge = {
                "symbol": f"NFO:{hedge_contract['tradingsymbol']}",
                "strike": float(hedge_contract["strike"]),
                "entry_premium": hedge_premium,
                "quantity": quantity,
            }
        return {
            "side": side,
            "direction": "BULLISH" if side == "PE" else "BEARISH",
            "symbol": f"NFO:{short['tradingsymbol']}",
            "strike": float(short["strike"]),
            "expiry": expiry.isoformat(),
            "entry_spot": float(spot),
            "entry_premium": premium,
            "entry_time": now_dt.isoformat(),
            "quantity": quantity,
            "lot_size": lot_size,
            "hedge": hedge,
        }

    def _alert_entry(self, position: Dict[str, Any], trade_number: int, reason: str) -> None:
        hedge_text = ""
        hedge = position.get("hedge")
        if hedge:
            hedge_text = (
                f"\nHedge alert: BUY {hedge['symbol']} x {hedge['quantity']} "
                f"(strike {hedge['strike']:.0f}), indicative LTP {hedge['entry_premium']:.2f}; target premium near Rs 20."
            )
        self._notify(
            f"RBR ALERT ONLY - {self.config.underlying} trade {trade_number}/2\n"
            f"{reason}\nSELL {position['symbol']} x {position['quantity']} "
            f"(strike {position['strike']:.0f}, {position['side']}); indicative LTP {position['entry_premium']:.2f}.\n"
            f"Spot {position['entry_spot']:.2f} | expiry {position['expiry']} | "
            f"range {self.state['range_low']:.2f}-{self.state['range_high']:.2f}."
            f"{hedge_text}\nNo broker order was sent."
        )

    def _enter(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        side: str,
        spot: float,
        now_dt: datetime,
        reason: str,
    ) -> bool:
        try:
            position = self._make_position(kite, instruments, side, spot, now_dt)
        except Exception as exc:
            logger.warning("RBR entry alert could not be constructed: %s", exc)
            self._notify(f"RBR entry skipped for {self.config.underlying}: {exc}. No order was sent; stopping RBR entries for today.")
            self.state["status"] = "ENTRY_SKIPPED"
            self._save()
            return False
        self.state["trade_count"] += 1
        self.state["active_position"] = position
        self.state["status"] = "OPEN_ALERT_POSITION"
        self._save()
        self._alert_entry(position, self.state["trade_count"], reason)
        return True

    def _exit_position(
        self,
        kite: Any,
        now_dt: datetime,
        spot: float,
        reason: str,
    ) -> Optional[Dict[str, Any]]:
        position = self.state.get("active_position")
        if not position:
            return None
        option_price = 0.0
        try:
            option_price = self._spot_ltp(kite, position["symbol"])
        except Exception as exc:
            logger.warning("RBR exit option quote unavailable for %s: %s", position["symbol"], exc)
        hedge = position.get("hedge")
        hedge_exit = 0.0
        if hedge:
            try:
                hedge_exit = self._spot_ltp(kite, hedge["symbol"])
            except Exception as exc:
                logger.warning("RBR hedge exit quote unavailable for %s: %s", hedge["symbol"], exc)
        pnl = None
        if option_price > 0:
            pnl = (float(position["entry_premium"]) - option_price) * int(position["quantity"])
            if hedge and hedge_exit > 0:
                pnl += (hedge_exit - float(hedge["entry_premium"])) * int(hedge["quantity"])
            self.state["realized_pnl_estimate"] = round(float(self.state.get("realized_pnl_estimate", 0.0)) + pnl, 2)
        trade = {
            **position,
            "exit_time": now_dt.isoformat(),
            "exit_spot": float(spot),
            "exit_premium": option_price or None,
            "hedge_exit_premium": hedge_exit or None,
            "exit_reason": reason,
            "pnl_estimate": round(pnl, 2) if pnl is not None else None,
        }
        self.state.setdefault("trades", []).append(trade)
        self.state["active_position"] = None
        hedge_text = ""
        if hedge:
            hedge_text = (
                f"\nSELL hedge to close: {hedge['symbol']} x {hedge['quantity']}; "
                f"indicative LTP {hedge_exit:.2f}." if hedge_exit > 0 else
                f"\nClose hedge manually: {hedge['symbol']} x {hedge['quantity']}; quote unavailable."
            )
        pnl_text = f"\nIndicative paper P&L: Rs {pnl:+,.2f}." if pnl is not None else "\nOption quote unavailable; P&L not estimated."
        self._notify(
            f"RBR EXIT ALERT ONLY - {self.config.underlying}\nBUY TO CLOSE {position['symbol']} x {position['quantity']}; "
            f"indicative LTP {option_price:.2f}.\nSpot {spot:.2f}; reason: {reason}."
            f"{hedge_text}{pnl_text}\nNo broker order was sent."
        )
        return trade

    def _monitor_position(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        now_dt: datetime,
        spot: float,
    ) -> None:
        position = self.state.get("active_position")
        if not position:
            return
        stop_level = float(self.state["range_low"] if position["side"] == "PE" else self.state["range_high"])
        breached = spot <= stop_level if position["side"] == "PE" else spot >= stop_level
        if now_dt.time() >= self.config.exit_time:
            self._exit_position(kite, now_dt, spot, f"EOD square-off {self.config.exit_time.strftime('%H:%M')}")
            self.state["status"] = "COMPLETED"
            self._save()
            return
        if not breached:
            return

        reason = f"Spot stop breached at {stop_level:.2f}"
        exited_trade_number = int(self.state.get("trade_count", 0))
        self._exit_position(kite, now_dt, spot, reason)
        if exited_trade_number == 1:
            reverse_side = "CE" if position["side"] == "PE" else "PE"
            entered = self._enter(
                kite, instruments, reverse_side, spot, now_dt,
                f"Immediate reversal after trade 1 stop at {stop_level:.2f}.",
            )
            if entered:
                self._notify(
                    f"RBR REVERSAL ALERT ONLY - {self.config.underlying}: prior short {position['side']} closed; "
                    f"reversal short {reverse_side} opened in the alert ledger. No broker order was sent."
                )
            else:
                self.state["status"] = "STOPPED_NO_REVERSAL"
                self._save()
        else:
            self.state["status"] = "STOPPED"
            self._save()

    @staticmethod
    def _current_bucket(now_dt: datetime) -> datetime:
        minute = (now_dt.minute // 5) * 5
        return now_dt.replace(minute=minute, second=0, microsecond=0)

    def step(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        now_dt: Optional[datetime] = None,
    ) -> None:
        """Run one quote/candle poll. This method is alert-only and makes no orders."""
        now = now_dt or datetime.now(IST)
        if now.tzinfo is None:
            now = now.replace(tzinfo=IST)
        else:
            now = now.astimezone(IST)
        if self.state.get("date") != now.date().isoformat():
            self.state = self._load_or_init_state(now.date())

        try:
            spot = self._spot_ltp(kite, self.spec.spot_symbol)
        except Exception as exc:
            logger.warning("RBR spot quote unavailable: %s", exc)
            return
        bars = self._completed_bars(kite, now)
        if bars.empty and not self.state.get("active_position"):
            return

        if now.time() >= RANGE_END and self.state.get("range_high") is None:
            range_bars = bars[bars["dt"].dt.time.isin((time(9, 20), time(9, 25)))]
            if len(range_bars) == 2:
                range_high = float(range_bars["high"].max())
                range_low = float(range_bars["low"].min())
                self.state["range_high"] = range_high
                self.state["range_low"] = range_low
                self.state["status"] = "WAITING_BREAKOUT"
                self._save()
                logger.info("RBR range finalized for %s: high=%.2f low=%.2f", now.date(), range_high, range_low)
                self._notify(
                    f"RBR range ready - {self.config.underlying} {now.date()}: "
                    f"high {range_high:.2f}, low {range_low:.2f}. Candle 09:15 was ignored."
                )
            else:
                logger.warning("RBR needs exactly the 09:20 and 09:25 candles; found %d", len(range_bars))
                return

        if self.state.get("active_position"):
            self._monitor_position(kite, instruments, now, spot)
            return
        if self.state.get("initial_entry_used") or self.state.get("range_high") is None:
            return
        if now.time() >= self.config.exit_time:
            self.state["status"] = "COMPLETED_NO_ENTRY"
            self._save()
            return

        signal_bars = bars[bars["dt"].dt.time >= FIRST_SIGNAL_TIME]
        high, low = float(self.state["range_high"]), float(self.state["range_low"])
        breakout = None
        for row in signal_bars.itertuples(index=False):
            close = float(row.close)
            if close > high:
                breakout = (row.dt, "PE", close)
                break
            if close < low:
                breakout = (row.dt, "CE", close)
                break
        if breakout is None:
            return

        signal_bar, side, signal_close = breakout
        signal_key = pd.Timestamp(signal_bar).isoformat()
        self.state["last_processed_signal_bar"] = signal_key
        self.state["initial_entry_used"] = True
        entry_bucket = signal_bar.to_pydatetime() + timedelta(minutes=5)
        current_bucket = self._current_bucket(now)
        if entry_bucket.time() >= self.config.exit_time:
            self.state["status"] = "COMPLETED_NO_ENTRY"
            self._save()
            return
        if current_bucket > entry_bucket:
            self.state["status"] = "ENTRY_MISSED"
            self._save()
            self._notify(
                f"RBR initial {side} entry missed for {self.config.underlying}: breakout candle {signal_bar.strftime('%H:%M')} "
                f"was detected after its next-candle open. No late entry or broker order was sent."
            )
            return
        if current_bucket < entry_bucket:
            self.state["initial_entry_used"] = False
            self.state["last_processed_signal_bar"] = None
            self._save()
            return

        self._enter(
            kite, instruments, side, spot, now,
            f"5-minute close {signal_close:.2f} broke the range; next-candle entry alert.",
        )
        if self.state.get("active_position"):
            self._monitor_position(kite, instruments, now, spot)

    def run_loop(
        self,
        kite: Any,
        instruments: List[Dict[str, Any]],
        poll_seconds: int = 5,
        ignore_holidays: bool = False,
    ) -> None:
        """Poll the desk during the regular session; sleep without API calls outside it."""
        interval = max(1, int(poll_seconds))
        while True:
            now = datetime.now(IST)
            is_open, _ = is_market_open(now, ignore_holidays=ignore_holidays)
            if is_open:
                try:
                    self.step(kite=kite, instruments=instruments, now_dt=now)
                except Exception:
                    logger.exception("RBR polling cycle failed")
                time_module.sleep(interval)
            else:
                time_module.sleep(15)
