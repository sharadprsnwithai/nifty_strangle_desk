import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

logger = logging.getLogger("strategy.holidays")
_IST = ZoneInfo("Asia/Kolkata")
_US_EASTERN = ZoneInfo("America/New_York")
DEFAULT_HOLIDAY_FILE = Path("data/exchange_holidays.json")


def _now_ist_naive() -> datetime:
    return datetime.now(_IST).replace(tzinfo=None)


def _mcx_default_close_time(check_date: date) -> str:
    """MCX closes at 23:30 IST during US Daylight Saving Time and 23:55 IST in US Standard Time."""
    noon_ny = datetime(check_date.year, check_date.month, check_date.day, 12, 0, tzinfo=_US_EASTERN)
    dst_offset = noon_ny.dst()
    return "23:30" if (dst_offset is not None and dst_offset.total_seconds() > 0) else "23:55"

# NSE Trading Holidays for 2026 (Equity and Equity Derivatives Segment)
NSE_HOLIDAYS_2026: Dict[date, str] = {
    date(2026, 1, 26): "Republic Day",
    date(2026, 2, 17): "Mahashivratri",
    date(2026, 3, 3): "Holi",
    date(2026, 3, 20): "Id-Ul-Fitr (Ramzan Id)",
    date(2026, 3, 27): "Shri Ram Navami",
    date(2026, 3, 31): "Shri Mahavir Jayanti",
    date(2026, 4, 3): "Good Friday",
    date(2026, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2026, 5, 1): "Maharashtra Day",
    date(2026, 5, 27): "Bakri Id (Id-Ul-Zuha)",
    date(2026, 6, 26): "Muharram",
    date(2026, 8, 15): "Independence Day",
    date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 10, 20): "Dussehra",
    date(2026, 11, 8): "Diwali Laxmi Pujan",
    date(2026, 11, 10): "Diwali Balipratipada",
    date(2026, 11, 24): "Guru Nanak Jayanti",
    date(2026, 12, 25): "Christmas",
}

# Fixed-date NSE national closures valid across years
NSE_FIXED_HOLIDAYS: Dict[Tuple[int, int], str] = {
    (1, 26): "Republic Day",
    (5, 1): "Maharashtra Day",
    (8, 15): "Independence Day",
    (10, 2): "Mahatma Gandhi Jayanti",
    (12, 25): "Christmas",
}

_NSE_WARNED_YEARS: set = set()
_MCX_WARNED_YEARS: set = set()


def _parse_holiday_map(raw_map: Any) -> Dict[date, str]:
    parsed: Dict[date, str] = {}
    if not isinstance(raw_map, dict):
        return parsed
    for k, v in raw_map.items():
        try:
            parsed[date.fromisoformat(str(k))] = str(v)
        except ValueError:
            continue
    return parsed


def load_exchange_holidays(
    extra_file: Optional[Path] = None,
) -> Tuple[Dict[date, str], Dict[date, str], Dict[date, str]]:
    """Return (nse_holidays, mcx_full_holidays, mcx_evening_only_holidays) merged with optional JSON overrides."""
    nse = dict(NSE_HOLIDAYS_2026)
    mcx_full = dict(MCX_FULL_HOLIDAYS_2026)
    mcx_evening = dict(MCX_EVENING_ONLY_HOLIDAYS_2026)
    target = Path(extra_file) if extra_file is not None else DEFAULT_HOLIDAY_FILE
    if not target.exists():
        return nse, mcx_full, mcx_evening
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        nse.update(_parse_holiday_map(data.get("nse_holidays")))
        mcx_full.update(_parse_holiday_map(data.get("mcx_full_holidays")))
        mcx_evening.update(_parse_holiday_map(data.get("mcx_evening_only_holidays")))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Ignoring unreadable exchange holiday file %s: %s", target, exc)
    return nse, mcx_full, mcx_evening


def is_trading_holiday(check_date: Optional[date] = None) -> Tuple[bool, Optional[str]]:
    """
    Checks if a given date is a non-trading day on NSE (weekend or official exchange holiday).

    Returns:
        (is_holiday: bool, reason: Optional[str])
    """
    if check_date is None:
        check_date = _now_ist_naive().date()
    elif isinstance(check_date, datetime):
        check_date = check_date.date()

    # Weekend check
    weekday = check_date.weekday()
    if weekday == 5:
        return True, "Weekend (Saturday)"
    if weekday == 6:
        return True, "Weekend (Sunday)"

    # Official NSE holiday check
    nse_holidays, _, _ = load_exchange_holidays()
    if check_date in nse_holidays:
        return True, f"NSE Holiday: {nse_holidays[check_date]}"
    fixed_nse = NSE_FIXED_HOLIDAYS.get((check_date.month, check_date.day))
    if fixed_nse:
        return True, f"NSE Holiday: {fixed_nse}"
    if check_date.year > 2026 and check_date.year not in _NSE_WARNED_YEARS:
        _NSE_WARNED_YEARS.add(check_date.year)
        logger.warning(
            "NSE variable holiday calendar is not populated for %d; update strategy/holidays.py or %s.",
            check_date.year,
            DEFAULT_HOLIDAY_FILE,
        )

    return False, None


def is_nse_holiday(check_date: Optional[date] = None) -> bool:
    """
    Returns True if check_date is a non-trading day on NSE (weekend or holiday).
    """
    is_holiday, _ = is_trading_holiday(check_date)
    return is_holiday


def is_market_open(
    now: Optional[datetime] = None,
    market_open_time: str = "09:15",
    market_close_time: str = "15:30",
    ignore_holidays: bool = False,
) -> Tuple[bool, str]:
    """
    Checks if NSE Equity / F&O market is currently open for trading.
    Returns: (is_open: bool, reason: str)
    """
    if ignore_holidays:
        return True, "Market OPEN (Bypassed)"

    if now is None:
        now = _now_ist_naive()

    is_holiday, reason = is_trading_holiday(now.date())
    if is_holiday:
        return False, f"Market closed today ({reason})"

    time_str = now.strftime("%H:%M")
    if time_str < market_open_time:
        return False, f"Pre-market (Current: {time_str} IST, opens at {market_open_time} IST)"
    if time_str >= market_close_time:
        return False, f"Post-market (Current: {time_str} IST, closed at {market_close_time} IST)"

    return True, "Market OPEN"


def is_premarket_window(
    now: Optional[datetime] = None,
    premarket_start: str = "08:00",
    market_open_time: str = "09:15",
    ignore_holidays: bool = False,
) -> bool:
    """
    Returns True if today is a trading day and time is in pre-market preparation window (08:00 to 09:15 IST).
    """
    if ignore_holidays:
        return True
    if now is None:
        now = _now_ist_naive()
    is_holiday, _ = is_trading_holiday(now.date())
    if is_holiday:
        return False
    time_str = now.strftime("%H:%M")
    return premarket_start <= time_str < market_open_time


# MCX Trading Holidays for 2026:
# - Full-day closures (both morning & evening closed)
# - Evening-only sessions (morning 09:00-17:00 closed, evening 17:00-23:30/23:55 open)
MCX_FULL_HOLIDAYS_2026: Dict[date, str] = {
    date(2026, 1, 26): "Republic Day",
    date(2026, 4, 3): "Good Friday",
    date(2026, 10, 2): "Mahatma Gandhi Jayanti",
    date(2026, 12, 25): "Christmas",
}

MCX_EVENING_ONLY_HOLIDAYS_2026: Dict[date, str] = {
    date(2026, 3, 3): "Holi",
    date(2026, 3, 26): "Shri Ram Navami",
    date(2026, 3, 31): "Shri Mahavir Jayanti",
    date(2026, 4, 14): "Dr. Baba Saheb Ambedkar Jayanti",
    date(2026, 5, 1): "Maharashtra Day",
    date(2026, 5, 28): "Bakri Id",
    date(2026, 6, 26): "Muharram",
    date(2026, 9, 14): "Ganesh Chaturthi",
    date(2026, 10, 20): "Dussehra",
    date(2026, 11, 10): "Diwali Balipratipada",
    date(2026, 11, 24): "Guru Nanak Jayanti",
}


def is_mcx_trading_holiday(check_date: Optional[date] = None) -> Tuple[bool, Optional[str]]:
    """Checks if check_date is a full-day MCX non-trading day (weekend or full MCX closure)."""
    if check_date is None:
        check_date = _now_ist_naive().date()
    elif isinstance(check_date, datetime):
        check_date = check_date.date()

    weekday = check_date.weekday()
    if weekday == 5:
        return True, "Weekend (Saturday)"
    if weekday == 6:
        return True, "Weekend (Sunday)"

    _, mcx_full, _ = load_exchange_holidays()
    if check_date in mcx_full:
        return True, f"MCX Holiday: {mcx_full[check_date]}"
    fixed_mcx = NSE_FIXED_HOLIDAYS.get((check_date.month, check_date.day))
    if fixed_mcx and check_date.month != 5:  # Maharashtra Day (May 1) has MCX evening session
        return True, f"MCX Holiday: {fixed_mcx}"
    if check_date.year > 2026 and check_date.year not in _MCX_WARNED_YEARS:
        _MCX_WARNED_YEARS.add(check_date.year)
        logger.warning(
            "MCX variable holiday calendar is not populated for %d; update strategy/holidays.py or %s.",
            check_date.year,
            DEFAULT_HOLIDAY_FILE,
        )
    return False, None


def is_mcx_market_open(
    now: Optional[datetime] = None,
    market_open_time: str = "09:00",
    market_close_time: Optional[str] = None,
    ignore_holidays: bool = False,
) -> Tuple[bool, str]:
    """
    Checks if MCX commodity derivatives segment is currently open.
    Handles full-day closures, morning-closed/evening-open (17:00+) MCX holidays,
    and US DST close shifts (23:30 IST in US DST, 23:55 IST in US Standard Time).
    """
    if ignore_holidays:
        return True, "MCX Market OPEN (Bypassed)"

    if now is None:
        now = _now_ist_naive()

    is_holiday, reason = is_mcx_trading_holiday(now.date())
    if is_holiday:
        return False, f"MCX closed today ({reason})"

    _, _, mcx_evening = load_exchange_holidays()
    time_str = now.strftime("%H:%M")
    effective_open = "17:00" if now.date() in mcx_evening else market_open_time
    effective_close = market_close_time or _mcx_default_close_time(now.date())
    if time_str < effective_open:
        return False, f"MCX Pre-market (Current: {time_str} IST, opens at {effective_open} IST)"
    if time_str >= effective_close:
        return False, f"MCX Post-market (Current: {time_str} IST, closed at {effective_close} IST)"

    return True, "MCX Market OPEN"
