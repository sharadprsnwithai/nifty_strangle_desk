"""US DST-aware MCX session & MIS square-off calendar."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")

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
