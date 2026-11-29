"""US DST-aware MCX session & MIS square-off calendar."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from strategy.holidays import is_mcx_trading_holiday

NY = ZoneInfo("America/New_York")
IST = ZoneInfo("Asia/Kolkata")

# Exchange circulars override the default DST schedule (special/Muhurat sessions).
EXCHANGE_OVERRIDES: dict[date, "SessionInfo"] = {}


@dataclass(frozen=True)
class SessionInfo:
    open: time
    close: time
    squareoff: time
    us_dst: bool

    def flatten_time(self, buffer_min: int = 20) -> time:
        dt = datetime.combine(date(2000, 1, 1), self.squareoff) - timedelta(minutes=buffer_min)
        return dt.time()


def session_for(d: date) -> SessionInfo:
    if d in EXCHANGE_OVERRIDES:
        return EXCHANGE_OVERRIDES[d]
    us_dst = datetime(d.year, d.month, d.day, 12, tzinfo=NY).dst() != timedelta(0)
    close, squareoff = (time(23, 30), time(23, 0)) if us_dst else (time(23, 55), time(23, 25))
    return SessionInfo(time(9, 0), close, squareoff, us_dst)


def next_mcx_open(now_ist: datetime) -> datetime:
    """Finds the next upcoming MCX session open datetime (accounting for weekends & holidays)."""
    curr = now_ist.astimezone(IST)
    sess = session_for(curr.date())
    open_dt = datetime.combine(curr.date(), sess.open, tzinfo=IST)

    if curr.time() < sess.open:
        is_hol, _ = is_mcx_trading_holiday(curr.date(), session="MORNING")
        if not is_hol:
            return open_dt

    if curr.time() < time(17, 0):
        is_eve_hol, _ = is_mcx_trading_holiday(curr.date(), session="EVENING")
        if not is_eve_hol:
            eve_open = datetime.combine(curr.date(), time(17, 0), tzinfo=IST)
            if curr < eve_open:
                return eve_open

    check_day = curr.date() + timedelta(days=1)
    for _ in range(14):
        is_hol, _ = is_mcx_trading_holiday(check_day, session="MORNING")
        if not is_hol:
            s = session_for(check_day)
            return datetime.combine(check_day, s.open, tzinfo=IST)
        is_eve_hol, _ = is_mcx_trading_holiday(check_day, session="EVENING")
        if not is_eve_hol:
            return datetime.combine(check_day, time(17, 0), tzinfo=IST)
        check_day += timedelta(days=1)

    return datetime.combine(curr.date() + timedelta(days=1), time(9, 0), tzinfo=IST)
