"""US DST-aware IST session schedules, 15m grids, and macro/EIA blackout checks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from ml.kronos_intraday.contracts import SESSION_SPECS
from strategy.event_calendar import event_day_name

IST = ZoneInfo("Asia/Kolkata")
US_EASTERN = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class SessionWindow:
    """Resolved IST schedule and expected 15-minute future bar timestamps for a session."""

    session: str
    trade_date: date
    trigger_ist: time
    square_off_ist: time
    pred_len: int
    expected_y_timestamps: pd.Series


@dataclass(frozen=True)
class _SessionSchedule:
    trigger_ist: time
    square_off_ist: time
    bar_start_ist: time


_FIXED_SCHEDULES: Dict[str, _SessionSchedule] = {
    "NSE": _SessionSchedule(time(10, 0, 5), time(15, 15, 0), time(10, 0)),
    "MCX_DAY": _SessionSchedule(time(10, 0, 5), time(17, 0, 0), time(10, 0)),
}

# MCX evening hours shift with US Daylight Saving Time (Eastern Time).
_MCX_EVE_SCHEDULES: Dict[bool, _SessionSchedule] = {
    True: _SessionSchedule(time(18, 30, 5), time(22, 30, 0), time(18, 30)),
    False: _SessionSchedule(time(19, 15, 5), time(23, 15, 0), time(19, 15)),
}

_EIA_BLACKOUT_RULES: Tuple[Tuple[int, FrozenSet[str], str], ...] = (
    (2, frozenset({"CRUDEOIL", "CRUDEOILM"}), "EIA_CRUDE_WINDOW"),
    (3, frozenset({"NATURALGAS", "NATGASMINI"}), "EIA_NATGAS_WINDOW"),
)


def _validate_session(session: str) -> str:
    key = session.upper()
    if key not in SESSION_SPECS:
        raise ValueError(f"Unknown session: {session}")
    return key


def is_us_dst(d: date) -> bool:
    """Returns True when America/New_York observes Daylight Saving Time on date d."""
    noon_et = datetime(d.year, d.month, d.day, 12, 0, tzinfo=US_EASTERN)
    dst_offset = noon_et.dst()
    return bool(dst_offset and dst_offset > timedelta(0))


def _build_bar_series(trade_date: date, start_t: time, count: int) -> pd.Series:
    start_dt = datetime.combine(trade_date, start_t)
    return pd.Series([start_dt + timedelta(minutes=15 * i) for i in range(count)])


def resolve_session_window(session: str, trade_date: date) -> SessionWindow:
    """Resolves exact trigger time, square-off time, and future y_timestamps for a session."""
    key = _validate_session(session)
    spec = SESSION_SPECS[key]
    schedule = (
        _MCX_EVE_SCHEDULES[is_us_dst(trade_date)]
        if key == "MCX_EVE"
        else _FIXED_SCHEDULES[key]
    )
    return SessionWindow(
        session=key,
        trade_date=trade_date,
        trigger_ist=schedule.trigger_ist,
        square_off_ist=schedule.square_off_ist,
        pred_len=spec.pred_len,
        expected_y_timestamps=_build_bar_series(
            trade_date, schedule.bar_start_ist, spec.pred_len
        ),
    )


def evaluate_session_blackout(
    session: str,
    symbol: str,
    trade_date: date,
    now_ist: datetime,
    extra_macro_events: Sequence[Mapping[str, Any]] = (),
) -> List[str]:
    """Returns non-empty list of blackout reason codes when entries should be blocked."""
    sess = _validate_session(session)
    reasons: List[str] = []
    sym = symbol.upper()

    if sess == "NSE":
        ev = event_day_name(trade_date)
        if ev:
            reasons.append(f"MACRO_EVENT:{ev}")

    if sess == "MCX_EVE":
        weekday = trade_date.weekday()
        for rule_weekday, rule_symbols, code in _EIA_BLACKOUT_RULES:
            if weekday == rule_weekday and sym in rule_symbols:
                reasons.append(code)

    iso_day = trade_date.isoformat()
    segment = SESSION_SPECS[sess].segment
    for item in extra_macro_events:
        if str(item.get("date")) != iso_day:
            continue
        scope = str(item.get("segment", "ALL")).upper()
        if scope in ("ALL", sess, segment):
            reasons.append(f"CALENDAR_BLACKOUT:{item.get('name', 'EVENT')}")

    _ = now_ist  # reserved for intraday minute-level release windows
    return reasons
