"""Market data feed adapter for Yahoo Finance NSE prices."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_IST = timezone(timedelta(hours=5, minutes=30))


def aggregate_daily_to_weekly_closes(timestamps: list[int], closes: list[float | None]) -> list[float]:
    """Collapse daily bars into one closing price per ISO week (chronological)."""
    weekly: list[float] = []
    current_week: tuple[int, int] | None = None
    for ts, close in zip(timestamps, closes):
        if close is None:
            continue
        dt = datetime.fromtimestamp(ts, tz=_IST).date()
        iso_week = dt.isocalendar()[:2]
        if iso_week != current_week:
            current_week = iso_week
            weekly.append(float(close))
        else:
            weekly[-1] = float(close)
    return weekly


class YahooWeeklyPriceFeed:
    """Fetches daily closes via Yahoo Finance and aggregates cleanly into ISO weekly closes."""

    def __init__(self, timeout: int = 10) -> None:
        self._timeout = timeout

    def get_weekly_closes(self, symbol: str, range_str: str = "6mo") -> list[float]:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}.NS?interval=1d&range={range_str}"
        req = urllib.request.Request(url, headers=_HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(f"Failed to fetch prices for {symbol}: {exc}") from exc

        result = payload.get("chart", {}).get("result")
        if not result:
            return []
        timestamps = result[0].get("timestamp", [])
        quote = result[0].get("indicators", {}).get("quote", [{}])[0]
        raw_closes = quote.get("close", [])
        return aggregate_daily_to_weekly_closes(timestamps, raw_closes)
