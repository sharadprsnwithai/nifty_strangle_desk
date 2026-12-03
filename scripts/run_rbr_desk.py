"""Run the alert-only NIFTY RBR (09:30 Range Break + Reversal) desk."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from kite import get_kite_client
from notifications.telegram import TelegramNotifier
from strategy.logger import setup_logging
from strategy.rbr_desk import DEFAULT_EXIT_TIME, RbrConfig, RbrDesk
from strategy.specs import UNDERLYING_SPECS

IST = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("strategy.rbr.cli")


def _parse_time(value: str) -> time:
    try:
        return time.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("time must use HH:MM format") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="09:30 Range Break + Reversal desk (Telegram alerts only; no broker orders)"
    )
    parser.add_argument("--underlying", choices=sorted(UNDERLYING_SPECS), default="NIFTY")
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--exit-time", type=_parse_time, choices=(time(15, 15), time(15, 25)), default=DEFAULT_EXIT_TIME)
    parser.add_argument("--skip-0-1-dte", action="store_true", help="Use next available expiry when the nearest expiry is today or tomorrow")
    parser.add_argument("--use-hedge", action="store_true", help="Alert to buy one matching far-OTM option near Rs 20 premium")
    parser.add_argument("--poll", type=int, default=5, help="Spot quote polling interval in seconds (default: 5)")
    parser.add_argument("--once", action="store_true", help="Run one alert evaluation and exit")
    parser.add_argument("--ignore-holidays", action="store_true", help="Ignore NSE holiday/weekend checks")
    parser.add_argument("--state-file", type=Path, default=Path(os.getenv("RBR_STATE_FILE", "data/rbr_state.json")))
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", type=Path, default=Path(os.getenv("LOG_DIR", "logs")))
    return parser


def main(args: list[str] | None = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args)
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1 second")

    setup_logging(log_dir=str(parsed.log_dir), log_level=parsed.log_level, log_filename="rbr_desk.log")
    config = load_config()
    kite = get_kite_client(check_market_hours=False)
    notifier = TelegramNotifier(
        bot_token=config.telegram_bot_token,
        chat_id=config.telegram_chat_id,
    )
    try:
        desk = RbrDesk(
            notifier=notifier,
            state_file=parsed.state_file,
            config=RbrConfig(
                underlying=parsed.underlying,
                lots=parsed.lots,
                exit_time=parsed.exit_time,
                skip_0_1_dte=parsed.skip_0_1_dte,
                use_hedge=parsed.use_hedge,
            ),
        )
    except ValueError as exc:
        logger.error("Could not initialize RBR desk: %s", exc)
        return 2
    logger.info(
        "RBR initialized | alert-only | underlying=%s lots=%d expiry_skip=%s hedge=%s exit=%s state=%s",
        parsed.underlying, parsed.lots, parsed.skip_0_1_dte, parsed.use_hedge,
        parsed.exit_time.strftime("%H:%M"), desk.state_file,
    )

    try:
        instruments = kite.instruments("NFO")
    except Exception:
        logger.exception("Could not load NFO instruments; RBR cannot select option strikes")
        return 1

    if parsed.once:
        desk.step(kite=kite, instruments=instruments, now_dt=datetime.now(IST))
        return 0
    desk.run_loop(
        kite=kite,
        instruments=instruments,
        poll_seconds=parsed.poll,
        ignore_holidays=parsed.ignore_holidays,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
