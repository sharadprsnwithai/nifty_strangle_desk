"""Kite Connect historical data adapter, NSE ban fetcher, and Momentum 30 config loader."""
from __future__ import annotations

import logging
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Protocol, Set, Tuple

from ml.kronos_intraday.persistence import read_json_safe
from ml.kronos_intraday.universe_loader import parse_nse_ban_csv

logger = logging.getLogger("ml.kronos_intraday.kite_adapter")

NSE_BAN_CSV_URL = "https://nsearchives.nseindia.com/content/fo/fo_secban.csv"

DEFAULT_MOMENTUM_30_SYMBOLS: Tuple[str, ...] = (
    "ADANIPOWER", "NTPC", "SHRIRAMFIN", "HINDALCO", "TATASTEEL", "VEDL",
    "BHEL", "ABB", "CUMMINSIND", "CGPOWER", "GETD", "POLYCAB",
    "HITACHI", "SOLARINDS", "MCX", "BSE", "ADANIGREEN", "ADANIENSOL",
    "TORNTPHARM", "GLENMARK", "LAURUSLABS", "MOTHERSON", "BHARATFORG",
    "ABCAPITAL", "FEDERALBNK", "SAIL", "NATIONALUM", "LTF", "KEI", "IDEA",
)

DEFAULT_SECTOR_MAP: Dict[str, str] = {
    "ADANIPOWER": "POWER", "NTPC": "POWER", "ADANIGREEN": "POWER", "ADANIENSOL": "POWER",
    "SHRIRAMFIN": "FINANCIALS", "ABCAPITAL": "FINANCIALS", "FEDERALBNK": "FINANCIALS",
    "LTF": "FINANCIALS", "MCX": "FINANCIALS", "BSE": "FINANCIALS",
    "HINDALCO": "METALS", "TATASTEEL": "METALS", "VEDL": "METALS",
    "SAIL": "METALS", "NATIONALUM": "METALS",
    "BHEL": "CAPITAL_GOODS", "ABB": "CAPITAL_GOODS", "CUMMINSIND": "CAPITAL_GOODS",
    "CGPOWER": "CAPITAL_GOODS", "GETD": "CAPITAL_GOODS", "POLYCAB": "CAPITAL_GOODS",
    "HITACHI": "CAPITAL_GOODS", "KEI": "CAPITAL_GOODS", "SOLARINDS": "CHEMICALS",
    "TORNTPHARM": "PHARMA", "GLENMARK": "PHARMA", "LAURUSLABS": "PHARMA",
    "MOTHERSON": "AUTO", "BHARATFORG": "AUTO", "IDEA": "TELECOM",
}


class KiteClientPort(Protocol):
    def instruments(self, exchange: str) -> List[Dict[str, Any]]: ...

    def historical_data(
        self,
        instrument_token: int,
        from_date: Any,
        to_date: Any,
        interval: str,
    ) -> List[Dict[str, Any]]: ...


class KiteHistoricalFeed:
    """Rate-limited HistoricalDataPort adapter wrapping Kite Connect historical_data."""

    def __init__(self, kite: KiteClientPort, min_interval_seconds: float = 0.38) -> None:
        self.kite = kite
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._last_call_ts = 0.0

    def fetch_candles(
        self,
        instrument_token: int,
        from_dt: datetime,
        to_dt: datetime,
        interval: str,
    ) -> List[Dict[str, Any]]:
        if self.min_interval_seconds > 0.0:
            elapsed = time.monotonic() - self._last_call_ts
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
        self._last_call_ts = time.monotonic()
        rows = self.kite.historical_data(
            instrument_token,
            from_dt.strftime("%Y-%m-%d %H:%M:%S"),
            to_dt.strftime("%Y-%m-%d %H:%M:%S"),
            interval,
        )
        return list(rows or [])


def fetch_nse_ban_symbols(timeout: float = 5.0) -> Set[str]:
    """Fetches daily NSE F&O ban list CSV; returns empty set on transient HTTP/network error."""
    req = urllib.request.Request(
        NSE_BAN_CSV_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; KronosDesk/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if 200 <= resp.getcode() < 300:
                text = resp.read().decode("utf-8", errors="replace")
                return parse_nse_ban_csv(text)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Failed to fetch NSE F&O ban CSV (%s); continuing with empty ban set.", exc)
    return set()


def load_momentum_30_config(
    path: Path = Path("data/momentum_30_universe.json"),
) -> Tuple[List[str], Dict[str, str]]:
    """Loads Momentum 30 symbols and sector map from JSON if present, else built-in defaults."""
    data = read_json_safe(path)
    if data and isinstance(data.get("symbols"), list) and data["symbols"]:
        symbols = [str(s).strip().upper() for s in data["symbols"] if str(s).strip()]
        raw_sectors = data.get("sectors")
        sectors = (
            {str(k).strip().upper(): str(v).strip().upper() for k, v in raw_sectors.items()}
            if isinstance(raw_sectors, dict)
            else dict(DEFAULT_SECTOR_MAP)
        )
        return symbols, sectors
    return list(DEFAULT_MOMENTUM_30_SYMBOLS), dict(DEFAULT_SECTOR_MAP)
