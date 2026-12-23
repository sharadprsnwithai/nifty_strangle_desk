"""Automatic corporate financial-results calendar for avoiding or exiting pre-earnings trades."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import logging
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.earnings_calendar")

NSE_BOARD_MEETINGS_URL = "https://www.nseindia.com/api/corporate-board-meetings"
NSE_EVENT_CALENDAR_URL = "https://www.nseindia.com/api/event-calendar"
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-board-meetings",
}
_RESULTS_KEYWORDS = ("financial result", "financials", "quarterly result", "half yearly result", "annual result")
_DATE_RE = re.compile(r"^\d{2}-[A-Za-z]{3}-\d{4}$")


@dataclass(frozen=True)
class EarningsEvent:
    """Upcoming corporate financial-results date for one NSE symbol."""

    symbol: str
    result_date: date
    source: str
    purpose: str = "Financial Results"


def _is_results_announcement(purpose: str, desc: str) -> bool:
    text = f"{purpose} {desc}".lower()
    if any(kw in text for kw in _RESULTS_KEYWORDS):
        return True
    # Match phrases like "approve audited results for the quarter"
    return "result" in text and ("quarter" in text or "ended" in text or "audit" in text or "indas" in text)


def _parse_nse_date(raw: Any) -> Optional[date]:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if not raw:
        return None
    txt = str(raw).strip()[:11]
    if _DATE_RE.match(txt):
        try:
            return datetime.strptime(txt, "%d-%b-%Y").date()
        except ValueError:
            return None
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except ValueError:
        return None


def _default_nse_fetch(today_date: date, lookahead_days: int) -> Dict[str, List[Dict[str, str]]]:
    """Fetch upcoming financial-result board meetings from NSE public APIs."""
    session = requests.Session()
    from_s = today_date.strftime("%d-%m-%Y")
    to_s = (today_date + timedelta(days=lookahead_days)).strftime("%d-%m-%Y")
    out: Dict[str, List[Dict[str, str]]] = {}

    urls = [
        f"{NSE_BOARD_MEETINGS_URL}?index=equities&from_date={from_s}&to_date={to_s}",
        NSE_EVENT_CALENDAR_URL,
    ]
    for url in urls:
        try:
            resp = session.get(url, headers=_DEFAULT_HEADERS, timeout=10)
            if not resp.ok:
                logger.debug("NSE results endpoint %s returned %s", url, resp.status_code)
                continue
            payload = resp.json()
            if not isinstance(payload, list):
                continue
            for item in payload:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("bm_symbol") or item.get("symbol") or "").strip().upper()
                purpose = str(item.get("bm_purpose") or item.get("purpose") or "").strip()
                desc = str(item.get("bm_desc") or "").strip()
                res_d = _parse_nse_date(item.get("bm_date") or item.get("date"))
                if not sym or res_d is None or not _is_results_announcement(purpose, desc):
                    continue
                bucket = out.setdefault(sym, [])
                d_iso = res_d.isoformat()
                if not any(e["date"] == d_iso for e in bucket):
                    bucket.append({"date": d_iso, "source": "NSE_BM", "purpose": purpose or "Financial Results"})
        except Exception as exc:
            logger.debug("NSE results fetch error (%s): %s", url, exc)
    return out


def _default_yf_fetch(symbol: str) -> List[date]:
    """Fetch projected/confirmed upcoming earnings dates from Yahoo Finance (.NS)."""
    try:
        import yfinance as yf

        cal = yf.Ticker(f"{symbol}.NS").calendar
        if not isinstance(cal, dict):
            return []
        raw = cal.get("Earnings Date")
        if raw is None:
            return []
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        dates: List[date] = []
        for item in items:
            parsed = _parse_nse_date(item)
            if parsed is not None:
                dates.append(parsed)
        return dates
    except Exception as exc:
        logger.debug("yfinance earnings lookup failed for %s: %s", symbol, exc)
        return []


class EarningsCalendarManager:
    """Caches and queries upcoming stock financial-result dates to guard entries and open puts."""

    def __init__(
        self,
        cache_file: Path | str = Path("data/hb_earnings_calendar.json"),
        nse_fetcher: Optional[Callable[[date, int], Dict[str, List[Dict[str, str]]]]] = None,
        yf_fetcher: Optional[Callable[[str], List[date]]] = None,
        refresh_hours: int = 12,
        now_fn: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.store = JsonStateStore(Path(cache_file))
        self.nse_fetcher = nse_fetcher or _default_nse_fetch
        self.yf_fetcher = yf_fetcher or _default_yf_fetch
        self.refresh_hours = refresh_hours
        self.now_fn = now_fn
        self._cache: Optional[Dict[str, Any]] = None

    def _load(self) -> Dict[str, Any]:
        if self._cache is not None:
            return self._cache
        raw_loaded = self.store.load()
        data: Dict[str, Any] = raw_loaded if isinstance(raw_loaded, dict) else {}
        data.setdefault("events_by_symbol", {})
        data.setdefault("manual_overrides", {})
        self._cache = data
        return self._cache

    def _is_stale(self, data: Dict[str, Any], symbols: Iterable[str], today_date: date) -> bool:
        raw_ts = str(data.get("updated_at", "")).strip()
        if not raw_ts:
            return True
        try:
            updated = datetime.fromisoformat(raw_ts)
            if (self.now_fn() - updated).total_seconds() >= self.refresh_hours * 3600:
                return True
        except ValueError:
            return True
        tracked = set(str(s).upper() for s in data.get("tracked_symbols", []))
        req = set(str(s).upper() for s in symbols)
        return not req.issubset(tracked)

    def refresh_for_symbols(
        self,
        symbols: Sequence[str],
        today_date: date,
        lookahead_days: int = 45,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Refresh NSE + yfinance earnings dates cleanly once per refresh interval."""
        data = self._load()
        norm_syms = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
        if not force and not self._is_stale(data, norm_syms, today_date):
            return data

        try:
            nse_events = self.nse_fetcher(today_date, lookahead_days) or {}
        except Exception as exc:
            logger.warning("NSE earnings fetch failed (continuing with cache/fallback): %s", exc)
            nse_events = {}
        cutoff_past = (today_date - timedelta(days=2)).isoformat()
        events_by_sym: Dict[str, List[Dict[str, str]]] = {}

        # Preserve recent/future non-stale cached entries and merge new NSE events
        raw_existing = data.get("events_by_symbol")
        existing: Dict[str, Any] = raw_existing if isinstance(raw_existing, dict) else {}
        for sym, lst in existing.items():
            if not isinstance(lst, list):
                continue
            kept = [e for e in lst if isinstance(e, dict) and str(e.get("date", "")) >= cutoff_past]
            if kept:
                events_by_sym[str(sym).upper()] = kept

        for sym, lst in nse_events.items():
            su = str(sym).upper()
            bucket = events_by_sym.setdefault(su, [])
            for item in lst:
                d_iso = str(item.get("date", ""))
                if d_iso >= cutoff_past and not any(e.get("date") == d_iso and e.get("source") == "NSE_BM" for e in bucket):
                    bucket = [e for e in bucket if e.get("date") != d_iso]
                    bucket.append({"date": d_iso, "source": str(item.get("source", "NSE_BM")), "purpose": str(item.get("purpose", "Financial Results"))})
                    events_by_sym[su] = bucket

        # Supplement target symbols using Yahoo Finance when NSE hasn't posted yet
        yf_checked_at = data.get("yf_checked", {}) if isinstance(data.get("yf_checked"), dict) else {}
        today_iso = today_date.isoformat()
        horizon_max = today_date + timedelta(days=lookahead_days)
        for sym in norm_syms:
            has_nse = any(e.get("source") == "NSE_BM" and e.get("date", "") >= today_iso for e in events_by_sym.get(sym, []))
            if has_nse or yf_checked_at.get(sym) == today_iso:
                continue
            for res_d in self.yf_fetcher(sym):
                if today_date <= res_d <= horizon_max:
                    bucket = events_by_sym.setdefault(sym, [])
                    d_iso = res_d.isoformat()
                    if not any(e.get("date") == d_iso for e in bucket):
                        bucket.append({"date": d_iso, "source": "YFINANCE", "purpose": "Projected Earnings"})
            yf_checked_at[sym] = today_iso

        data["updated_at"] = self.now_fn().isoformat(timespec="seconds")
        data["tracked_symbols"] = sorted(set(data.get("tracked_symbols", [])) | set(norm_syms))
        data["events_by_symbol"] = events_by_sym
        data["yf_checked"] = yf_checked_at
        self.store.save(data)
        self._cache = data
        return data

    def next_result_event(
        self,
        symbol: str,
        today_date: date,
        horizon_days: int = 45,
    ) -> Optional[EarningsEvent]:
        """Return nearest upcoming results event for symbol on/after today_date."""
        data = self._load()
        sym = str(symbol).strip().upper()
        candidates: List[EarningsEvent] = []
        max_d = today_date + timedelta(days=horizon_days)

        raw_list = data.get("events_by_symbol", {}).get(sym, [])
        if isinstance(raw_list, list):
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                d_val = _parse_nse_date(item.get("date"))
                if d_val is not None and today_date <= d_val <= max_d:
                    candidates.append(
                        EarningsEvent(
                            symbol=sym,
                            result_date=d_val,
                            source=str(item.get("source", "CACHE")),
                            purpose=str(item.get("purpose", "Financial Results")),
                        )
                    )

        overrides = data.get("manual_overrides", {}).get(sym, [])
        if isinstance(overrides, list):
            for raw_d in overrides:
                d_val = _parse_nse_date(raw_d)
                if d_val is not None and today_date <= d_val <= max_d:
                    candidates.append(
                        EarningsEvent(symbol=sym, result_date=d_val, source="MANUAL", purpose="Manual Results Guard")
                    )

        if not candidates:
            return None
        # Prefer authoritative NSE_BM/MANUAL if same date
        candidates.sort(key=lambda e: (e.result_date, 0 if e.source in ("NSE_BM", "MANUAL") else 1))
        return candidates[0]

    def should_avoid_entry(
        self,
        symbol: str,
        today_date: date,
        avoid_days: int = 5,
    ) -> Tuple[bool, Optional[EarningsEvent]]:
        """Block new short puts when results fall within ``[today, today + avoid_days]``."""
        if avoid_days < 0:
            return False, None
        ev = self.next_result_event(symbol, today_date, horizon_days=max(avoid_days, 1))
        if ev is not None and 0 <= (ev.result_date - today_date).days <= avoid_days:
            return True, ev
        return False, None

    def should_exit_position(
        self,
        symbol: str,
        today_date: date,
        exit_days: int = 2,
    ) -> Tuple[bool, Optional[EarningsEvent]]:
        """Force pre-earnings buy-to-cover when results fall within ``[today, today + exit_days]``."""
        if exit_days < 0:
            return False, None
        ev = self.next_result_event(symbol, today_date, horizon_days=max(exit_days, 1))
        if ev is not None and 0 <= (ev.result_date - today_date).days <= exit_days:
            return True, ev
        return False, None
