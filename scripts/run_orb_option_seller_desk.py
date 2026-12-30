"""CLI runner for the 09:20-09:30 NIFTY Range-Break + Single-Reversal Option Selling Desk."""
from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from datetime import time
from pathlib import Path
from typing import Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from kite import get_kite_client
from kite.client import ensure_kite_session
from notifications.telegram import TelegramNotifier
from strategy.logger import setup_logging
from strategy.orb_option_seller_desk import OrbOptionSellerDesk, _now_ist_naive
from strategy.order_manager import OrderManager
from strategy.specs import (
    DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT,
    DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT,
    DEFAULT_ORB_EXIT_TIME_STR,
    DEFAULT_ORB_MTM_STEP_LOCK_ENABLED,
    DEFAULT_ORB_PROFIT_TARGET_RS,
)

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("strategy.orb_option_seller.cli")


def _parse_hhmm(val: str) -> time:
    try:
        return time.fromisoformat(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("time must use HH:MM format") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NIFTY 09:20-09:30 Range-Break + Single-Reversal Option Selling Desk"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument("--lots", type=int, default=10, help="Number of lots (default: 10)")
    parser.add_argument("--skip-0-1-dte", action="store_true", help="Skip 0/1-DTE expiries and roll to next week")
    parser.add_argument("--max-loss", type=float, default=0.0, help="Daily max loss cap in Rs (0 = disabled)")
    parser.add_argument(
        "--profit-target",
        type=float,
        default=DEFAULT_ORB_PROFIT_TARGET_RS,
        help=f"Optional hard daily profit target in Rs (0 = disabled, default: {int(DEFAULT_ORB_PROFIT_TARGET_RS)})",
    )
    parser.add_argument(
        "--mtm-step-lock",
        dest="mtm_step_lock",
        action="store_true",
        default=DEFAULT_ORB_MTM_STEP_LOCK_ENABLED,
        help="Enable per-lot scaled MTM Step-Lock profit trailing (default: enabled)",
    )
    parser.add_argument(
        "--no-mtm-step-lock",
        dest="mtm_step_lock",
        action="store_false",
        help="Disable MTM Step-Lock profit trailing",
    )
    parser.add_argument("--entry-cutoff", type=str, default="15:00", help="Latest entry/reversal time IST HH:MM (default: 15:00)")
    parser.add_argument(
        "--exit-time",
        type=str,
        default=DEFAULT_ORB_EXIT_TIME_STR,
        help=f"Mandatory EOD square-off IST HH:MM (default: {DEFAULT_ORB_EXIT_TIME_STR})",
    )
    parser.add_argument("--no-trend-filters", action="store_true", help="Disable TWAP and EMA(9/21) alignment")
    parser.add_argument("--min-adx", type=float, default=20.0, help="Minimum 5m ADX(14) required (0 = disabled, default: 20.0)")
    parser.add_argument("--no-rsi-filter", action="store_true", help="Disable MTF RSI alignment")
    parser.add_argument("--candle-buffer", type=int, default=5, help="Seconds buffer after 5m candle close (default: 5)")
    parser.add_argument("--order-type", choices=["LIMIT", "MARKET"], default="LIMIT")
    parser.add_argument("--limit-buffer-pct", type=float, default=0.05)
    parser.add_argument("--product", choices=["MIS", "NRML"], default="MIS")
    parser.add_argument("--poll", type=int, default=5, help="Poll interval seconds (default: 5)")
    parser.add_argument(
        "--dte0-trail-arm-decay",
        type=float,
        default=DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT,
        help=f"0-DTE trailing SL arm decay fraction (0 = disabled, default: {DEFAULT_ORB_DTE0_TRAIL_ARM_DECAY_PCT:.2f})",
    )
    parser.add_argument(
        "--dte0-trail-bounce",
        type=float,
        default=DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT,
        help=f"0-DTE trailing SL bounce fraction above trough (0 = disabled, default: {DEFAULT_ORB_DTE0_TRAIL_BOUNCE_PCT:.2f})",
    )
    parser.add_argument("--no-dte0-trail", action="store_true", help="Disable the 0-DTE trough-bounce trailing stop")
    parser.add_argument("--skip-event-days", dest="skip_event_days", action="store_true", default=True)
    parser.add_argument("--no-skip-event-days", dest="skip_event_days", action="store_false")
    parser.add_argument("--ignore-holidays", action="store_true")
    parser.add_argument("--once", action="store_true", help="Run a single step and exit (PAPER only)")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", type=str, default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", type=str, default=None)
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args)
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1 second")
    if parsed.max_loss < 0:
        parser.error("--max-loss must be >= 0")
    if parsed.profit_target < 0:
        parser.error("--profit-target must be >= 0")
    if parsed.no_dte0_trail:
        parsed.dte0_trail_arm_decay = 0.0
        parsed.dte0_trail_bounce = 0.0
    if parsed.dte0_trail_arm_decay < 0 or parsed.dte0_trail_arm_decay >= 1:
        parser.error("--dte0-trail-arm-decay must be in [0, 1)")
    if parsed.dte0_trail_bounce < 0:
        parser.error("--dte0-trail-bounce must be >= 0")
    try:
        entry_cutoff_time = _parse_hhmm(parsed.entry_cutoff)
        exit_cutoff_time = _parse_hhmm(parsed.exit_time)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="orb_option_seller_desk.log")

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: position would be left unmanaged.")
        return 2

    config = load_config()
    kite = get_kite_client(
        config=None,
        check_market_hours=True,
        ignore_holidays=parsed.ignore_holidays,
    )
    notifier = TelegramNotifier(bot_token=config.telegram_bot_token, chat_id=config.telegram_chat_id)
    orb_state_path = Path(parsed.state_file) if parsed.state_file else None
    slice_dir = orb_state_path.parent if orb_state_path is not None else Path("data")
    om = OrderManager(
        mode=mode,
        kite=kite if mode == "LIVE" else None,
        product=parsed.product,
        slice_state_file=slice_dir / "orb_seller_sliced_orders.json",
    )
    desk = OrbOptionSellerDesk(
        order_manager=om,
        state_file=orb_state_path,
        notifier=notifier,
        session_refresher=ensure_kite_session if mode == "LIVE" else None,
    )

    step_kwargs = dict(
        lots=parsed.lots,
        skip_0_1_dte=parsed.skip_0_1_dte,
        max_loss_rs=parsed.max_loss,
        profit_target_rs=parsed.profit_target,
        entry_cutoff_time=entry_cutoff_time,
        exit_cutoff_time=exit_cutoff_time,
        use_trend_filters=not parsed.no_trend_filters,
        min_adx=parsed.min_adx,
        use_rsi_filter=not parsed.no_rsi_filter,
        order_type=parsed.order_type,
        limit_buffer_pct=parsed.limit_buffer_pct,
        candle_buffer_sec=parsed.candle_buffer,
        skip_event_days=parsed.skip_event_days,
        dte0_trail_arm_decay_pct=parsed.dte0_trail_arm_decay,
        dte0_trail_bounce_pct=parsed.dte0_trail_bounce,
        mtm_step_lock_enabled=parsed.mtm_step_lock,
    )

    logger.info(
        "ORB desk config: mode=%s lots=%d entry_cutoff=%s exit_time=%s max_loss=Rs %.0f profit_target=Rs %.0f step_lock=%s dte0_trail=%.0f%%/%.0f%%",
        mode,
        parsed.lots,
        parsed.entry_cutoff,
        parsed.exit_time,
        parsed.max_loss,
        parsed.profit_target,
        parsed.mtm_step_lock,
        parsed.dte0_trail_arm_decay * 100.0,
        parsed.dte0_trail_bounce * 100.0,
    )

    if parsed.once:
        instruments = kite.instruments("NFO")
        status = desk.step(kite, instruments, now_dt=_now_ist_naive(), **step_kwargs)
        logger.info("Single step complete. Status: %s", status)
        return 0

    desk.run_loop(
        kite,
        poll_seconds=parsed.poll,
        ignore_holidays=parsed.ignore_holidays,
        **step_kwargs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
