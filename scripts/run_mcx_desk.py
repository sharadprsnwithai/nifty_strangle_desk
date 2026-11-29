"""CLI runner for the MCX Directional Option-Selling Desk."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# Add repo root to sys.path so scripts can import strategy modules
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.desk import McxDirectionalDesk
from strategy.mcx_desk.session import session_for
from strategy.mcx_desk.watchdog import run_watchdog_once

from logging.handlers import RotatingFileHandler

IST = ZoneInfo("Asia/Kolkata")


def setup_logging(log_file: str = "logs/mcx_desk.log") -> None:
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s:%(lineno)d: %(message)s")

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Avoid duplicate handlers if re-called
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        rfh = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        rfh.setFormatter(fmt)
        rfh.setLevel(logging.INFO)
        root.addHandler(rfh)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        sh.setLevel(logging.INFO)
        root.addHandler(sh)


logger = logging.getLogger("scripts.run_mcx_desk")


def main() -> int:
    load_dotenv()
    setup_logging()
    parser = argparse.ArgumentParser(description="MCX Commodities Directional Option-Selling Desk")
    parser.add_argument("--live", action="store_true", help="Run in LIVE broker mode (default: paper)")
    parser.add_argument("--loop", action="store_true", help="Run in a continuous monitoring loop")
    parser.add_argument("--watchdog", action="store_true", help="Run watchdog heartbeat monitor daemon")
    parser.add_argument("--poll-interval", type=int, default=10, help="Loop sleep interval in seconds")
    args = parser.parse_args()

    cfg = load_config()

    if args.watchdog:
        logger.info("Starting MCX Watchdog process...")
        state_file = cfg.live_state_file if args.live else cfg.paper_state_file
        while True:
            now = datetime.now(IST)
            sess = session_for(now.date())
            res = run_watchdog_once(
                heartbeat_path=cfg.heartbeat_file,
                state_path=state_file,
                latch_path=cfg.watchdog_latch_file,
                killswitch_path=cfg.killswitch_file,
                stale_seconds=cfg.watchdog_stale_seconds,
                flatten_fn=lambda positions: logger.warning("Watchdog flattening positions: %s", positions),
                alert_fn=lambda msg: logger.critical("Watchdog alert: %s", msg),
                now_ist=now,
                session=sess,
            )
            logger.debug("Watchdog status: %s", res)
            time.sleep(args.poll_interval)

    kite = None
    if args.live:
        if not cfg.live_enabled:
            logger.error("LIVE trading blocked: MCX_LIVE_ENABLED is not set to true.")
            return 1
        from kite.client import get_kite_client
        kite = get_kite_client()

    desk = McxDirectionalDesk(cfg=cfg, paper_mode=not args.live, kite=kite)

    if not args.loop:
        res = desk.run_once()
        logger.info("Single run result: %s", res)
        return 0

    logger.info("Starting desk loop (mode=%s, interval=%ds)...", "LIVE" if args.live else "PAPER", args.poll_interval)
    last_fatal_alert_ts: float = 0.0
    fatal_error_count: int = 0
    was_market_open: Optional[bool] = None
    off_market_sleep_sec: int = 60  # sleep 60s when market is closed to save CPU & silence logs

    while True:
        sleep_duration = args.poll_interval
        try:
            res = desk.run_once()
            status = res.get("status")

            if status == "OFF_MARKET":
                next_open_str = res.get("next_open", "next trading session")
                if was_market_open is not False:
                    logger.info(
                        "MCX Market is CLOSED. All checks paused. Next session opens at %s. Sleeping efficiently (%ds loop)...",
                        next_open_str,
                        off_market_sleep_sec,
                    )
                    was_market_open = False
                else:
                    logger.debug("Desk tick (off-market): %s", res)
                sleep_duration = off_market_sleep_sec
            else:
                if was_market_open is False:
                    logger.info("MCX Market is now OPEN! Active trading & position monitoring engaged.")
                was_market_open = True
                logger.info("Desk tick: %s", res)
                sleep_duration = args.poll_interval

            fatal_error_count = 0  # reset consecutive error count on clean tick
        except Exception as e:
            fatal_error_count += 1
            logger.exception("Error in desk run loop (consecutive=%d): %s", fatal_error_count, e)
            now_ts = time.time()
            if (now_ts - last_fatal_alert_ts) >= 300.0:
                last_fatal_alert_ts = now_ts
                try:
                    count_suffix = f" (occurrence #{fatal_error_count})" if fatal_error_count > 1 else ""
                    desk.notifier.send_message(
                        f"🔥 <b>[MCX Desk FATAL ERROR]</b>{count_suffix}:\n"
                        f"<code>{type(e).__name__}: {str(e)[:300]}</code>\n"
                        "Please inspect container logs: <code>docker logs mcx_directional_desk</code>"
                    )
                except Exception as ne:
                    logger.warning("Failed to dispatch Telegram error alert: %s", ne)
        time.sleep(sleep_duration)


if __name__ == "__main__":
    sys.exit(main())
