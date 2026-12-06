"""CLI and Sunday daemon entrypoint for the Sector ETF Momentum Rotation Desk."""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from etf_rotation_desk import (
    JsonStateStore,
    RotationConfig,
    StateStore,
    WeeklyPriceFeed,
    YahooWeeklyPriceFeed,
    build_alert_actions,
    format_rotation_report,
    format_telegram_alert,
    run_rotation_check,
)
from notifications.telegram import TelegramNotifier
from strategy.logger import setup_logging

IST = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("etf_rotation_desk.cli")


def _run_once(
    apply_rebalance: bool,
    notify: bool,
    *,
    config: RotationConfig | None = None,
    feed: WeeklyPriceFeed | None = None,
    store: StateStore | None = None,
    notifier: TelegramNotifier | None = None,
) -> bool:
    """Execute one ETF rotation check and optionally dispatch a Telegram alert."""
    cfg = config or RotationConfig()
    price_feed = feed or YahooWeeklyPriceFeed()
    state_store = store or JsonStateStore(cfg.state_path)

    logger.info("Running Sector ETF Momentum Rotation check (apply=%s, notify=%s)...", apply_rebalance, notify)
    prev_picks = state_store.load().active_picks
    scores, picks, due = run_rotation_check(cfg, price_feed, state_store, apply_rebalance=apply_rebalance)
    print(format_rotation_report(scores, picks, due, cfg))

    top_summary = ", ".join(f"{s.symbol}:{s.return_pct:+.2f}%" for s in scores[:4])
    logger.info("Rotation check complete | due=%s | picks=%s | top=[%s]", due, picks, top_summary)

    if not notify:
        return True

    to_buy, to_exit, to_hold = build_alert_actions(prev_picks, picks, due)
    tg = notifier or TelegramNotifier(os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"))
    if not tg.enabled:
        logger.error("Telegram notification requested, but TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing.")
        return False

    msg = format_telegram_alert(scores, to_buy, to_exit, to_hold, due, cfg)
    delivered = tg.send_message(msg)
    if delivered:
        logger.info(
            "Telegram ETF recommendation sent successfully (due=%s, buy=%s, exit=%s, hold=%s).",
            due,
            to_buy,
            to_exit,
            to_hold,
        )
    else:
        logger.error("Failed to deliver Telegram ETF recommendation; check notifications.telegram logs or network.")
    return delivered


def _run_daemon_cycle(
    *,
    apply_rebalance: bool = True,
    notify: bool = True,
    max_attempts: int = 3,
    retry_delay_seconds: float = 300.0,
    runner: Callable[..., bool] = _run_once,
) -> bool:
    """Run one scheduled daemon cycle with bounded retries on failure or failed delivery."""
    for attempt in range(1, max_attempts + 1):
        try:
            if runner(apply_rebalance=apply_rebalance, notify=notify):
                return True
            logger.warning("ETF rotation attempt %d/%d did not confirm delivery.", attempt, max_attempts)
        except Exception:
            logger.exception("ETF rotation attempt %d/%d failed with an unexpected error.", attempt, max_attempts)

        if attempt < max_attempts and retry_delay_seconds > 0:
            logger.info("Retrying ETF rotation in %.0f seconds...", retry_delay_seconds)
            time.sleep(retry_delay_seconds)

    logger.error("All %d ETF rotation attempts failed for this scheduled cycle.", max_attempts)
    return False


def _seconds_until_next_sunday(hour: int, now: datetime | None = None) -> float:
    """Compute seconds remaining until the next Sunday at `hour:00` IST."""
    current = now or datetime.now(IST)
    days_ahead = (6 - current.weekday()) % 7
    target = current.replace(hour=hour, minute=0, second=0, microsecond=0) + timedelta(days=days_ahead)
    if target <= current:
        target += timedelta(days=7)
    return (target - current).total_seconds()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for one-shot evaluation or the Sunday IST daemon."""
    load_dotenv(override=False)

    parser = argparse.ArgumentParser(description="Run Sector ETF Momentum Rotation Desk.")
    parser.add_argument("--apply", action="store_true", help="Persist rebalance if due.")
    parser.add_argument("--notify", action="store_true", help="Send Telegram alert.")
    parser.add_argument("--daemon", action="store_true", help="Run every Sunday at --hour IST and send Telegram.")
    parser.add_argument("--hour", type=int, default=20, help="Sunday run hour IST (0-23, default 20).")
    parser.add_argument("--log-dir", type=str, default=None, help="Directory for rotating log files (default: logs).")
    parser.add_argument(
        "--log-level",
        type=str,
        default=os.getenv("LOG_LEVEL", "INFO"),
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    args = parser.parse_args(argv)

    setup_logging(log_dir=args.log_dir, log_level=args.log_level, log_filename="etf_rotation_desk.log")

    if not args.daemon:
        try:
            ok = _run_once(apply_rebalance=args.apply, notify=args.notify)
            return 0 if ok else 1
        except Exception:
            logger.exception("One-shot ETF rotation check failed.")
            return 1

    logger.info("Starting Sector ETF Momentum Rotation daemon (Sunday %02d:00 IST)...", args.hour)
    while True:
        wait_secs = _seconds_until_next_sunday(args.hour)
        logger.info("Sleeping %.1fh until next Sunday %02d:00 IST...", wait_secs / 3600.0, args.hour)
        time.sleep(wait_secs)
        _run_daemon_cycle(apply_rebalance=True, notify=True)


if __name__ == "__main__":
    raise SystemExit(main())
