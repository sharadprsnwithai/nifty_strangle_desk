"""Monthly scheduler (1st of every month at 08:00 IST) to refresh exchange holidays & event days."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time as py_time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config  # noqa: E402
from notifications.telegram import TelegramNotifier  # noqa: E402
from strategy.event_calendar import DEFAULT_EVENT_FILE, load_event_days  # noqa: E402
from strategy.holidays import DEFAULT_HOLIDAY_FILE, load_exchange_holidays  # noqa: E402
from strategy.logger import setup_logging  # noqa: E402
from strategy.state_store import JsonStateStore  # noqa: E402

logger = logging.getLogger("scripts.update_calendars")
IST = ZoneInfo("Asia/Kolkata")
NSE_HOME_URL = "https://www.nseindia.com"
NSE_HOLIDAY_API = "https://www.nseindia.com/api/holiday-master?type=trading"


def _now_ist_naive() -> datetime:
    return datetime.now(IST).replace(tzinfo=None)


def next_monthly_run(now_ist: Optional[datetime] = None, run_hour: int = 8, run_minute: int = 0) -> datetime:
    """Return the next 1st-of-month 08:00 IST timestamp strictly after `now_ist`."""
    cur = now_ist or _now_ist_naive()
    this_month = cur.replace(day=1, hour=run_hour, minute=run_minute, second=0, microsecond=0)
    if cur < this_month:
        return this_month
    next_month_day = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    return next_month_day.replace(hour=run_hour, minute=run_minute, second=0, microsecond=0)


def fetch_nse_holidays(timeout_sec: float = 15.0) -> Dict[str, str]:
    """Fetch NSE equity/F&O trading holidays from NSE's public holiday-master API."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Referer": NSE_HOME_URL,
    }
    with requests.Session() as sess:
        sess.get(NSE_HOME_URL, headers=headers, timeout=timeout_sec)
        resp = sess.get(NSE_HOLIDAY_API, headers=headers, timeout=timeout_sec)
        resp.raise_for_status()
        payload = resp.json()

    rows = payload.get("FO") or payload.get("CM") or []
    out: Dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_date = str(row.get("tradingDate") or "").strip()
        desc = str(row.get("description") or "").strip()
        if not raw_date or not desc:
            continue
        for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(raw_date, fmt).date()
                out[parsed.isoformat()] = desc
                break
            except ValueError:
                continue
    return out


def refresh_calendars(
    holiday_file: Path = DEFAULT_HOLIDAY_FILE,
    event_file: Path = DEFAULT_EVENT_FILE,
    notifier: Optional[TelegramNotifier] = None,
    today_d: Optional[date] = None,
) -> Dict[str, Any]:
    """Check and merge NSE holidays into `holiday_file`, and warn on upcoming unpopulated calendars."""
    ref_day = today_d or _now_ist_naive().date()
    added_nse: List[str] = []
    errors: List[str] = []

    hol_store = JsonStateStore(holiday_file, enable_fallback=False)
    existing_hol = hol_store.load() or {}
    nse_map: Dict[str, str] = dict(existing_hol.get("nse_holidays") or {})
    mcx_full: Dict[str, str] = dict(existing_hol.get("mcx_full_holidays") or {})
    mcx_evening: Dict[str, str] = dict(existing_hol.get("mcx_evening_only_holidays") or {})

    try:
        fetched_nse = fetch_nse_holidays()
        for d_str, desc in sorted(fetched_nse.items()):
            if d_str not in nse_map:
                nse_map[d_str] = desc
                added_nse.append(f"{d_str} ({desc})")
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        errors.append(f"NSE holiday fetch failed: {exc}")
        logger.warning("NSE holiday fetch failed: %s", exc)

    if added_nse or not holiday_file.exists():
        hol_store.save(
            {
                "nse_holidays": dict(sorted(nse_map.items())),
                "mcx_full_holidays": dict(sorted(mcx_full.items())),
                "mcx_evening_only_holidays": dict(sorted(mcx_evening.items())),
            }
        )

    # Check whether next year's holidays or upcoming events are still missing
    nse_all, mcx_full_all, _ = load_exchange_holidays(holiday_file)
    events_all = load_event_days(event_file)
    check_year = ref_day.year + (1 if ref_day.month == 12 else 0)
    warnings: List[str] = []
    if not any(d.year == check_year for d in nse_all):
        warnings.append(f"No NSE holidays populated for {check_year}")
    if not any(d.year == check_year for d in mcx_full_all):
        warnings.append(f"No MCX holidays populated for {check_year} (update {holiday_file})")
    if not any(d > ref_day for d in events_all):
        warnings.append(f"No future NIFTY events after {ref_day.isoformat()} (update {event_file})")

    summary = {
        "date": ref_day.isoformat(),
        "added_nse": added_nse,
        "warnings": warnings,
        "errors": errors,
    }
    logger.info("Calendar refresh complete: %s", summary)

    if notifier is not None and (added_nse or warnings or errors):
        lines = [f"📅 <b>Monthly Calendar Check ({ref_day.isoformat()})</b>"]
        if added_nse:
            lines.append(f"• Added {len(added_nse)} NSE holiday(s): " + ", ".join(added_nse[:5]))
        if warnings:
            lines.append("• Warnings: " + "; ".join(warnings))
        if errors:
            lines.append("• Errors: " + "; ".join(errors))
        try:
            notifier.send_message("\n".join(lines))
        except Exception as exc:
            logger.warning("Failed to send calendar Telegram alert: %s", exc)

    return summary


def run_scheduler(
    holiday_file: Path = DEFAULT_HOLIDAY_FILE,
    event_file: Path = DEFAULT_EVENT_FILE,
    notifier: Optional[TelegramNotifier] = None,
    max_runs: Optional[int] = None,
) -> None:
    """Sleep until the 1st of each month at 08:00 IST and run `refresh_calendars()`."""
    runs = 0
    while max_runs is None or runs < max_runs:
        now = _now_ist_naive()
        target = next_monthly_run(now)
        wait_sec = max(1.0, (target - now).total_seconds())
        logger.info("Next calendar check scheduled for %s IST (in %.0fs).", target.isoformat(), wait_sec)
        py_time.sleep(wait_sec)
        refresh_calendars(holiday_file=holiday_file, event_file=event_file, notifier=notifier)
        runs += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monthly calendar updater (1st of month at 08:00 IST)")
    parser.add_argument("--once", action="store_true", help="Run once immediately and exit")
    parser.add_argument("--holiday-file", type=Path, default=DEFAULT_HOLIDAY_FILE)
    parser.add_argument("--event-file", type=Path, default=DEFAULT_EVENT_FILE)
    parser.add_argument("--log-dir", type=str, default=os.getenv("LOG_DIR", "logs"))
    return parser


def main(args: Optional[List[str]] = None) -> int:
    parsed = build_parser().parse_args(args)
    setup_logging(log_dir=parsed.log_dir, log_filename="update_calendars.log")
    cfg = load_config()
    notifier = TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
    if parsed.once:
        refresh_calendars(holiday_file=parsed.holiday_file, event_file=parsed.event_file, notifier=notifier)
        return 0
    run_scheduler(holiday_file=parsed.holiday_file, event_file=parsed.event_file, notifier=notifier)
    return 0


if __name__ == "__main__":
    sys.exit(main())
