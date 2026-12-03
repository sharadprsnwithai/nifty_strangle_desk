"""CLI runner for NIFTY 5m Deep-ITM Option-Buying Desk."""
import argparse
import logging
import os
import sys
from datetime import datetime, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from kite import get_kite_client
from notifications.telegram import TelegramNotifier
from strategy.itm_option_buying_desk import ITMOptionBuyingDesk
from strategy.logger import setup_logging
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("strategy.itm_buying.cli")


def _parse_hhmm(val: str) -> time:
    h, m = map(int, val.split(":"))
    return time(h, m)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NIFTY 5m Deep-ITM Option-Buying Desk")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument("--lots", type=int, default=10, help="Number of lots (default: 10)")
    parser.add_argument("--itm-offset", type=int, default=200, help="ITM distance in points (default: 200 / 4 strikes)")
    parser.add_argument("--max-trades", type=int, default=2, help="Max trades per day (default: 2)")
    parser.add_argument("--skip-expiry", dest="skip_expiry_tuesday", action="store_true", default=False,
                        help="Skip Tuesday NIFTY expiry days (default: False)")
    parser.add_argument("--no-skip-expiry", dest="skip_expiry_tuesday", action="store_false")
    parser.add_argument("--skip-event-days", dest="skip_event_days", action="store_true", default=True,
                        help="Skip new entries on NIFTY event days (default: True)")
    parser.add_argument("--no-skip-event-days", dest="skip_event_days", action="store_false")
    parser.add_argument("--entry-cutoff", type=str, default="15:00", help="Latest entry time IST HH:MM (default: 15:00)")
    parser.add_argument("--exit-time", type=str, default="15:10", help="Mandatory EOD exit IST HH:MM (default: 15:10)")
    parser.add_argument("--candle-buffer", type=int, default=5, help="Seconds buffer after 5m candle close (default: 5)")
    parser.add_argument("--order-type", choices=["LIMIT", "MARKET"], default="LIMIT")
    parser.add_argument("--limit-buffer-pct", type=float, default=0.015, help="Marketable limit buffer fraction (default: 0.015 / 1.5%%)")
    parser.add_argument("--max-spread-pts", type=float, default=5.0, help="Max allowed option bid-ask spread in Rs (default: 5.0)")
    parser.add_argument("--max-spread-pct", type=float, default=0.02, help="Max allowed bid-ask spread as fraction of LTP (default: 0.02)")
    parser.add_argument("--product", choices=["MIS", "NRML"], default="MIS")
    parser.add_argument("--poll", type=int, default=5, help="Poll interval seconds (default: 5)")
    parser.add_argument("--ignore-holidays", action="store_true")
    parser.add_argument("--once", action="store_true", help="Run a single step and exit")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", type=str, default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", type=str, default=None)
    return parser


def main(args=None) -> int:
    parsed = build_parser().parse_args(args)
    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="itm_buying_desk.log")

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: position would be left unmanaged. Use --paper or run without --once.")
        return 2

    config = load_config()
    kite = get_kite_client(
        config=None,
        check_market_hours=True,
        ignore_holidays=parsed.ignore_holidays,
    )
    notifier = TelegramNotifier(bot_token=config.telegram_bot_token, chat_id=config.telegram_chat_id)
    om = OrderManager(mode=mode, kite=kite if mode == "LIVE" else None, product=parsed.product)
    desk = ITMOptionBuyingDesk(
        order_manager=om,
        state_file=Path(parsed.state_file) if parsed.state_file else None,
        notifier=notifier,
    )

    step_kwargs = dict(
        lots=parsed.lots,
        itm_offset=parsed.itm_offset,
        max_trades_per_day=parsed.max_trades,
        skip_expiry_tuesday=parsed.skip_expiry_tuesday,
        skip_event_days=parsed.skip_event_days,
        entry_cutoff_time=_parse_hhmm(parsed.entry_cutoff),
        exit_cutoff_time=_parse_hhmm(parsed.exit_time),
        candle_buffer_sec=parsed.candle_buffer,
        order_type=parsed.order_type,
        limit_buffer_pct=parsed.limit_buffer_pct,
        max_spread_pts=parsed.max_spread_pts,
        max_spread_pct=parsed.max_spread_pct,
    )

    logger.info(
        "Initialized ITM Option-Buying Desk [%s] | lots=%d itm_offset=%d max_trades=%d exit=%s state=%s",
        mode, parsed.lots, parsed.itm_offset, parsed.max_trades, parsed.exit_time, desk.state_file,
    )

    if parsed.once:
        instruments = kite.instruments("NFO")
        desk.step(kite=kite, instruments=instruments, now_dt=datetime.now(), **step_kwargs)
        return 0

    desk.run_loop(kite=kite, poll_seconds=parsed.poll, ignore_holidays=parsed.ignore_holidays, **step_kwargs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
