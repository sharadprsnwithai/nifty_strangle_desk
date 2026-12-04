"""CLI and Sunday daemon entrypoint for the Sector ETF Momentum Rotation Desk."""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timedelta

from etf_rotation_desk import (
    JsonStateStore,
    RotationConfig,
    YahooWeeklyPriceFeed,
    build_alert_actions,
    format_rotation_report,
    format_telegram_alert,
    run_rotation_check,
)
from notifications.telegram import TelegramNotifier


def _run_once(apply_rebalance: bool, notify: bool) -> None:
    config = RotationConfig()
    feed = YahooWeeklyPriceFeed()
    store = JsonStateStore(config.state_path)
    prev_picks = store.load().active_picks
    scores, picks, due = run_rotation_check(config, feed, store, apply_rebalance=apply_rebalance)
    print(format_rotation_report(scores, picks, due, config))

    if notify:
        to_buy, to_exit, to_hold = build_alert_actions(prev_picks, picks, due)
        notifier = TelegramNotifier(os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"))
        msg = format_telegram_alert(scores, to_buy, to_exit, to_hold, due, config)
        notifier.send_message(msg)


def _seconds_until_next_sunday(hour: int) -> float:
    now = datetime.now()
    days_ahead = (6 - now.weekday()) % 7
    target = now.replace(hour=hour, minute=0, second=0, microsecond=0) + timedelta(days=days_ahead)
    if target <= now:
        target += timedelta(days=7)
    return (target - now).total_seconds()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sector ETF Momentum Rotation Desk.")
    parser.add_argument("--apply", action="store_true", help="Persist rebalance if due.")
    parser.add_argument("--notify", action="store_true", help="Send Telegram alert.")
    parser.add_argument("--daemon", action="store_true", help="Run every Sunday at --hour IST and send Telegram.")
    parser.add_argument("--hour", type=int, default=20, help="Sunday run hour (0-23, default 20).")
    args = parser.parse_args()

    if not args.daemon:
        _run_once(apply_rebalance=args.apply, notify=args.notify)
        return

    while True:
        wait_secs = _seconds_until_next_sunday(args.hour)
        print(f"Sleeping {wait_secs / 3600:.1f}h until next Sunday {args.hour:02d}:00...")
        time.sleep(wait_secs)
        _run_once(apply_rebalance=True, notify=True)


if __name__ == "__main__":
    main()
