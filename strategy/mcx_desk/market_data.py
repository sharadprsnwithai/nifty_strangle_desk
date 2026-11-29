"""MCX instrument cache, chain snapshotter, tick candle builder, and bar recorder."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from strategy.mcx_desk.ratelimit import LIMITERS, TokenBucket

logger = logging.getLogger("strategy.mcx_desk.market_data")
IST = ZoneInfo("Asia/Kolkata")
_INTERVAL_MINUTES = {"5m": 5, "15m": 15, "1h": 60}


def back_adjust_daily_continuous(df: pd.DataFrame) -> pd.DataFrame:
    """Apply backward difference adjustment across roll gaps so ADX/Supertrend/RV stay clean."""
    if df.empty or "roll_gap" not in df.columns:
        return df.copy()
    out = df.copy()
    # Cumulative adjustment from future rolls back into older bars
    cum_adj = out["roll_gap"].iloc[::-1].cumsum().iloc[::-1] - out["roll_gap"]
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            out[col] = out[col] + cum_adj
    return out


class InstrumentCache:
    def __init__(self, kite: Any = None) -> None:
        self._kite = kite
        self._instruments: List[dict] = []
        self._loaded_date: Optional[date] = None

    def refresh(self, today: date, instruments: Optional[List[dict]] = None) -> List[dict]:
        if instruments is not None:
            self._instruments = instruments
            self._loaded_date = today
        elif self._loaded_date != today and self._kite is not None:
            try:
                logger.info("Fetching MCX instrument dump from Kite Connect...")
                self._instruments = self._kite.instruments("MCX")
                self._loaded_date = today
                logger.info("Successfully fetched %d MCX instruments.", len(self._instruments))
            except Exception as e:
                logger.error("Failed to fetch MCX instruments: %s", e, exc_info=True)
                raise
        return self._instruments

    def tradable_expiries(self, symbol: str, today: date) -> List[date]:
        sym = symbol.upper()
        exps = sorted({
            r["expiry"]
            for r in self._instruments
            if r.get("name") == sym
            and r.get("instrument_type") in ("CE", "PE")
            and r.get("expiry")
            and r["expiry"] >= today
        })
        return exps

    def resolve_underlying(self, symbol: str, option_expiry: date) -> Optional[dict]:
        sym = symbol.upper()
        futs = sorted(
            [
                r for r in self._instruments
                if r.get("name") == sym
                and r.get("instrument_type") == "FUT"
                and r.get("expiry")
                and r["expiry"] >= option_expiry
            ],
            key=lambda x: x["expiry"],
        )
        return futs[0] if futs else None

    def options_for_expiry(self, symbol: str, option_expiry: date) -> List[dict]:
        sym = symbol.upper()
        return [
            r for r in self._instruments
            if r.get("name") == sym
            and r.get("instrument_type") in ("CE", "PE")
            and r.get("expiry") == option_expiry
        ]


class ChainSnapshotter:
    def __init__(self, kite: Any, quote_limiter: Optional[TokenBucket] = None) -> None:
        self._kite = kite
        self._limiter = quote_limiter or LIMITERS["quote"]

    def snapshot(self, option_rows: List[dict], batch_size: int = 50) -> List[dict]:
        keys = [f"MCX:{r['tradingsymbol']}" for r in option_rows]
        quotes: Dict[str, dict] = {}
        for i in range(0, len(keys), batch_size):
            self._limiter.acquire()
            batch = keys[i : i + batch_size]
            try:
                quotes.update(self._kite.quote(batch))
            except Exception as e:
                logger.error("Failed to quote batch of %d symbols: %s", len(batch), e, exc_info=True)

        out: List[dict] = []
        for r in option_rows:
            q = quotes.get(f"MCX:{r['tradingsymbol']}")
            if not q:
                continue
            depth = q.get("depth") or {}
            buys = depth.get("buy") or []
            sells = depth.get("sell") or []
            bid = float(buys[0]["price"]) if buys and buys[0].get("price", 0) > 0 else 0.0
            ask = float(sells[0]["price"]) if sells and sells[0].get("price", 0) > 0 else 0.0
            if bid <= 0 or ask <= 0 or ask < bid:
                continue
            out.append({
                "tradingsymbol": r["tradingsymbol"],
                "instrument_token": r.get("instrument_token"),
                "option_type": r["instrument_type"],
                "strike": float(r["strike"]),
                "tick_size": float(r.get("tick_size") or 0.05),
                "lot_size": int(r.get("lot_size") or 1),
                "bid": bid,
                "ask": ask,
                "mid": 0.5 * (bid + ask),
                "oi": int(q.get("oi") or 0),
                "volume": int(q.get("volume") or 0),
            })
        return out


class CandleBuilder:
    """Builds non-repainting OHLCV bars from WebSocket ticks."""

    def __init__(self, intervals: Tuple[str, ...] = ("5m", "15m", "1h")) -> None:
        self.intervals = intervals
        self._bars: Dict[Tuple[int, str], Dict[datetime, dict]] = {}

    @staticmethod
    def _bucket_start(ts: datetime, minutes: int) -> datetime:
        ts_ist = ts.astimezone(IST)
        total_min = ts_ist.hour * 60 + ts_ist.minute
        floored = (total_min // minutes) * minutes
        return ts_ist.replace(hour=floored // 60, minute=floored % 60, second=0, microsecond=0)

    def on_tick(self, token: int, ts: datetime, price: float, volume: int = 0) -> None:
        for iv in self.intervals:
            mins = _INTERVAL_MINUTES[iv]
            b_start = self._bucket_start(ts, mins)
            b_end = b_start + timedelta(minutes=mins)
            store = self._bars.setdefault((token, iv), {})
            bar = store.get(b_start)
            if bar is None:
                store[b_start] = {
                    "date": b_start,
                    "bar_end": b_end,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": volume,
                }
            else:
                bar["high"] = max(bar["high"], price)
                bar["low"] = min(bar["low"], price)
                bar["close"] = price
                bar["volume"] += volume

    def bars(self, token: int, interval: str, now_ist: datetime) -> pd.DataFrame:
        store = self._bars.get((token, interval), {})
        completed = [b for b in store.values() if b["bar_end"] <= now_ist]
        if not completed:
            return pd.DataFrame(columns=["date", "bar_end", "open", "high", "low", "close", "volume"])
        return pd.DataFrame(sorted(completed, key=lambda x: x["date"]))


class BarRecorder:
    """Appends completed 5m bars to CSV under data/mcx_bars/ for future backtesting."""

    def __init__(self, base_dir: str | Path = "data/mcx_bars") -> None:
        self.base_dir = Path(base_dir)

    def append_bars(self, symbol: str, df: pd.DataFrame) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        path = self.base_dir / f"{symbol.upper()}_5m.csv"
        write_header = not path.exists() or path.stat().st_size == 0
        df.to_csv(path, mode="a", header=write_header, index=False)
        return path
