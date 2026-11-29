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

IST = ZoneInfo("Asia/Kolkata")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("scripts.run_mcx_desk")


def main() -> int:
    load_dotenv()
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
    while True:
        try:
            res = desk.run_once()
            logger.info("Desk tick: %s", res)
        except Exception as e:
            logger.exception("Error in desk run loop: %s", e)
            try:
                desk.notifier.send_message(
                    f"🔥 <b>[MCX Desk FATAL ERROR]</b>:\n<code>{type(e).__name__}: {str(e)[:300]}</code>\n"
                    "Please inspect container logs: <code>docker logs mcx_directional_desk</code>"
                )
            except Exception:
                pass
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    sys.exit(main())
