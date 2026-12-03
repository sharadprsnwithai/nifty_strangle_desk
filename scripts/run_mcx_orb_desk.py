"""CLI runner for MCX 5m US-Open ORB Futures Desk (GOLDM & SILVERM)."""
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
from strategy.logger import setup_logging
from strategy.mcx_orb_desk import MCXOrbDesk
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("strategy.mcx_orb.cli")


def _parse_hhmm(val: str) -> time:
    h, m = map(int, val.split(":"))
    return time(h, m)


def _parse_orb_start(val: str):
    if str(val).strip().lower() == "auto":
        return None
    return _parse_hhmm(val)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MCX 5m US-Open ORB Futures Desk (GOLDM & SILVERM)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument("--commodities", type=str, default="GOLDM,SILVERM", help="Comma-separated MCX futures names (default: GOLDM,SILVERM)")
    parser.add_argument("--lots", type=int, default=2, help="Number of lots per commodity (default: 2)")
    parser.add_argument("--max-trades", type=int, default=2, help="Max trades per day per commodity (default: 2)")
    parser.add_argument("--orb-start", type=str, default="auto", help="5m ORB start time IST HH:MM or 'auto' for US DST/EST (default: auto)")
    parser.add_argument("--entry-cutoff", type=str, default="23:00", help="Latest entry time IST HH:MM (default: 23:00)")
    parser.add_argument("--exit-time", type=str, default="23:15", help="Mandatory EOD exit IST HH:MM (default: 23:15)")
    parser.add_argument("--mcx-close", type=str, default="23:30", help="MCX close time IST HH:MM (default: 23:30)")
    parser.add_argument("--candle-buffer", type=int, default=5, help="Seconds buffer after 5m candle close (default: 5)")
    parser.add_argument("--order-type", choices=["LIMIT", "MARKET"], default="LIMIT")
    parser.add_argument("--limit-buffer-pct", type=float, default=0.005, help="Limit buffer fraction for MCX DPR safety (default: 0.005 / 0.5%%)")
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
    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="mcx_orb_desk.log")

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: positions would be left unmanaged. Use --paper or run without --once.")
        return 2

    config = load_config()
    kite = get_kite_client(
        config=None,
        check_market_hours=False,
        ignore_holidays=parsed.ignore_holidays,
    )
    notifier = TelegramNotifier(bot_token=config.telegram_bot_token, chat_id=config.telegram_chat_id)
    om = OrderManager(mode=mode, kite=kite if mode == "LIVE" else None, product=parsed.product)

    commodities = [c.strip().upper() for c in parsed.commodities.split(",") if c.strip()]
    desk = MCXOrbDesk(
        order_manager=om,
        commodities=commodities,
        state_file=Path(parsed.state_file) if parsed.state_file else None,
        notifier=notifier,
    )

    step_kwargs = dict(
        lots=parsed.lots,
        orb_start_time=_parse_orb_start(parsed.orb_start),
        entry_cutoff_time=_parse_hhmm(parsed.entry_cutoff),
        exit_cutoff_time=_parse_hhmm(parsed.exit_time),
        max_trades_per_day=parsed.max_trades,
        candle_buffer_sec=parsed.candle_buffer,
        order_type=parsed.order_type,
        limit_buffer_pct=parsed.limit_buffer_pct,
    )

    logger.info(
        "Initialized MCX 5m ORB Desk [%s] | commodities=%s lots=%d orb_start=%s exit=%s state=%s",
        mode, ",".join(commodities), parsed.lots, parsed.orb_start, parsed.exit_time, desk.state_file,
    )

    if parsed.once:
        instruments = kite.instruments("MCX")
        desk.step(kite=kite, instruments=instruments, now_dt=datetime.now(), **step_kwargs)
        return 0

    desk.run_loop(
        kite=kite,
        poll_seconds=parsed.poll,
        mcx_close_str=parsed.mcx_close,
        ignore_holidays=parsed.ignore_holidays,
        **step_kwargs,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
