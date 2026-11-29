"""DST-safe deterministic macro event blackout engine."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from strategy.mcx_desk.session import SessionInfo, session_for

IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class MacroEvent:
    name: str
    event_time: datetime
    symbols: List[str]
    impact: str = "HIGH"

    def __post_init__(self) -> None:
        if self.event_time.tzinfo is None or self.event_time.utcoffset() is None:
            raise ValueError("MacroEvent.event_time must be timezone-aware")


def load_events(path: str | Path) -> List[MacroEvent]:
    p = Path(path)
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    events: List[MacroEvent] = []
    for item in raw.get("events", []):
        tz = ZoneInfo(item["timezone"])
        dt = datetime.fromisoformat(item["local_time"]).replace(tzinfo=tz)
        events.append(
            MacroEvent(
                name=item["name"],
                event_time=dt,
                symbols=[s.upper() for s in item["symbols"]],
                impact=item.get("impact", "HIGH"),
            )
        )
    return events


class EventBlackoutEngine:
    def __init__(
        self,
        events: List[MacroEvent],
        session_fn: Callable = session_for,
        pre_minutes: int = 60,
        post_minutes: int = 30,
        flatten_lead_minutes: int = 15,
        flatten_buffer_min: int = 20,
    ) -> None:
        self.events = events
        self.session_fn = session_fn
        self.pre_minutes = pre_minutes
        self.post_minutes = post_minutes
        self.flatten_lead_minutes = flatten_lead_minutes
        self.flatten_buffer_min = flatten_buffer_min
        self._shock_until: Dict[str, datetime] = {}

    def trigger_shock_blackout(self, symbol: str, now_ist: datetime, minutes: int = 30) -> None:
        self._shock_until[symbol.upper()] = now_ist + timedelta(minutes=minutes)

    def _relevant_events(self, symbol: str) -> List[MacroEvent]:
        sym = symbol.upper()
        return [e for e in self.events if sym in e.symbols or "ALL" in e.symbols]

    def is_entry_blocked(self, symbol: str, now_ist: datetime) -> Tuple[bool, Optional[str]]:
        sym = symbol.upper()
        shock_end = self._shock_until.get(sym)
        if shock_end is not None and now_ist < shock_end:
            return True, "SHOCK_BLACKOUT"

        for ev in self._relevant_events(sym):
            ev_ist = ev.event_time.astimezone(IST)
            if (ev_ist - timedelta(minutes=self.pre_minutes)) <= now_ist <= (ev_ist + timedelta(minutes=self.post_minutes)):
                return True, f"EVENT_BLACKOUT:{ev.name}"
        return False, None

    def flatten_deadline(self, symbol: str, now_ist: datetime) -> Optional[datetime]:
        """Earliest of (T - 15m) or today's session flatten_time for upcoming events."""
        sess: SessionInfo = self.session_fn(now_ist.date())
        session_flatten_dt = datetime.combine(
            now_ist.date(), sess.flatten_time(self.flatten_buffer_min), tzinfo=IST
        )
        session_close_dt = datetime.combine(now_ist.date(), sess.close, tzinfo=IST)

        deadlines: List[datetime] = []
        for ev in self._relevant_events(symbol):
            ev_ist = ev.event_time.astimezone(IST)
            # Event occurs during this session or overnight before next morning open
            if now_ist - timedelta(minutes=30) <= ev_ist <= session_close_dt + timedelta(hours=4):
                ev_dl = ev_ist - timedelta(minutes=self.flatten_lead_minutes)
                deadlines.append(min(ev_dl, session_flatten_dt))

        return min(deadlines) if deadlines else None

    def should_flatten_before_event(self, symbol: str, now_ist: datetime) -> Tuple[bool, Optional[str]]:
        dl = self.flatten_deadline(symbol, now_ist)
        if dl is not None and now_ist >= dl:
            return True, "BLACKOUT_FLATTEN"
        return False, None

    def calendar_gap(self, symbol: str, now_ist: datetime, horizon_days: int = 7) -> bool:
        end = now_ist + timedelta(days=horizon_days)
        for ev in self._relevant_events(symbol):
            ev_ist = ev.event_time.astimezone(IST)
            if now_ist <= ev_ist <= end:
                return False
        return True
