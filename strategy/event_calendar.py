"""NIFTY market-moving event days on which the intraday option-selling desks stand aside.

Built-in calendar: Union Budget days, Lok Sabha election results and RBI MPC policy
announcement days. Extra days can be added without a code change in
data/nifty_event_days.json:

    {"events": [{"date": "2027-02-01", "name": "Union Budget 2027-28"}]}

Only NEW entries are blocked on an event day; positions that are already open keep
being managed and exited normally.
"""
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("strategy.event_calendar")

DEFAULT_EVENT_FILE = Path("data/nifty_event_days.json")

NIFTY_EVENT_DAYS: Dict[date, str] = {
    # Union Budget
    date(2024, 2, 1): "Interim Union Budget 2024",
    date(2024, 7, 23): "Union Budget 2024-25",
    date(2025, 2, 1): "Union Budget 2025-26",
    date(2026, 2, 1): "Union Budget 2026-27",
    date(2027, 2, 1): "Union Budget 2027-28 (expected)",
    # General election results
    date(2024, 6, 4): "Lok Sabha election results",
    # RBI MPC policy announcements
    date(2023, 12, 8): "RBI MPC policy",
    date(2024, 2, 8): "RBI MPC policy",
    date(2024, 4, 5): "RBI MPC policy",
    date(2024, 6, 7): "RBI MPC policy",
    date(2024, 8, 8): "RBI MPC policy",
    date(2024, 10, 9): "RBI MPC policy",
    date(2024, 12, 6): "RBI MPC policy",
    date(2025, 2, 7): "RBI MPC policy",
    date(2025, 4, 9): "RBI MPC policy",
    date(2025, 6, 6): "RBI MPC policy",
    date(2025, 8, 6): "RBI MPC policy",
    date(2025, 10, 1): "RBI MPC policy",
    date(2025, 12, 5): "RBI MPC policy",
    date(2026, 2, 6): "RBI MPC policy",
    date(2026, 4, 8): "RBI MPC policy",
    date(2026, 6, 5): "RBI MPC policy",
    date(2026, 8, 5): "RBI MPC policy",
    date(2026, 10, 7): "RBI MPC policy",
    date(2026, 12, 4): "RBI MPC policy",
    date(2027, 2, 5): "RBI MPC policy (scheduled)",
}


def load_event_days(extra_file: Optional[Path] = DEFAULT_EVENT_FILE) -> Dict[date, str]:
    """Built-in event days merged with optional user additions from extra_file."""
    events = dict(NIFTY_EVENT_DAYS)
    if extra_file is None or not Path(extra_file).exists():
        return events
    try:
        data = json.loads(Path(extra_file).read_text(encoding="utf-8"))
        for item in data.get("events", []):
            events[date.fromisoformat(str(item["date"]))] = str(item.get("name") or "Custom event")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:  # fallback to built-ins
        logger.warning("Ignoring unreadable event file %s: %s", extra_file, e)
    return events


def event_day_name(
    check_date: Optional[date] = None,
    extra_file: Optional[Path] = DEFAULT_EVENT_FILE,
) -> Optional[str]:
    """Name of the NIFTY event on check_date, or None when it is a normal day."""
    if check_date is None:
        check_date = datetime.now().date()
    elif isinstance(check_date, datetime):
        check_date = check_date.date()
    return load_event_days(extra_file).get(check_date)
