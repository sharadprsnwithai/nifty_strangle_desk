"""CLI runner for the MCX GOLDM 4-10 DTE NRML Positional Credit Spread Desk."""
from __future__ import annotations

import argparse
import contextlib
import logging
import os
from pathlib import Path
import sys
import time as time_mod
from typing import Any, Callable, Dict, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from kite import get_kite_client
from kite.client import ensure_kite_session
from notifications.telegram import TelegramNotifier
from strategy.logger import setup_logging
from strategy.mcx_spreads.desk import McxGoldmSpreadDesk
from strategy.mcx_spreads.models import McxSpreadConfig
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logger = logging.getLogger("strategy.mcx_spreads.cli")
_ROUTINE_POLL_ACTIONS = frozenset({"SESSION_CLOSED", "HOLD", "IDLE"})
_WARN_POLL_ACTIONS = frozenset({"ERROR", "ENTRY_FAILED", "EXIT_PENDING"})


def _log_poll_step(mode: str, res: Dict[str, Any]) -> None:
    """Log CLI poll results at DEBUG for routine idle/hold ticks and INFO/WARNING for transitions."""
    action = str((res or {}).get("action", "")).upper()
    if action in _ROUTINE_POLL_ACTIONS:
        logger.debug("Step [%s]: %s", mode, res)
    elif action in _WARN_POLL_ACTIONS:
        logger.warning("Step [%s]: %s", mode, res)
    else:
        logger.info("Step [%s]: %s", mode, res)


def run_loop(
    desk: McxGoldmSpreadDesk,
    mode: str,
    poll_seconds: int,
    sleep_fn: Callable[[float], Any] = time_mod.sleep,
    max_steps: Optional[int] = None,
) -> None:
    """Run the polling loop with transient-exception isolation so network hiccups never crash the daemon."""
    steps = 0
    while max_steps is None or steps < max_steps:
        steps += 1
        try:
            res = desk.step()
            _log_poll_step(mode, res)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            logger.exception("Unhandled error in MCX spread desk loop [%s]: %s", mode, exc)
        if max_steps is None or steps < max_steps:
            sleep_fn(poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MCX GOLDM Final-10-DTE NRML Positional Credit Spread Desk"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument("--symbol", default="GOLDM", choices=["GOLDM", "SILVERM"], help="MCX instrument (default: GOLDM)")
    parser.add_argument("--lots", type=int, default=2, help="Number of lots (default: 2)")
    parser.add_argument("--entry-time", default="18:00", help="Daily entry evaluation IST HH:MM (default: 18:00)")
    parser.add_argument("--dte-min", type=int, default=4, help="Minimum calendar DTE for entry (default: 4)")
    parser.add_argument("--dte-max", type=int, default=10, help="Maximum calendar DTE for entry (default: 10)")
    parser.add_argument("--tp-pct", type=float, default=0.50, help="Take-profit decay fraction (default: 0.50)")
    parser.add_argument("--block-reentry-on-sl", action="store_true", help="Block re-entry in same expiry after SL_100 (default: False, matches backtest)")
    parser.add_argument("--one-trade-per-expiry", action="store_true", help="Block re-entry in same expiry even after TP")
    parser.add_argument("--poll", type=int, default=60, help="Poll interval seconds (default: 60)")
    parser.add_argument("--ignore-holidays", action="store_true", help="Bypass MCX session/holiday clock checks")
    parser.add_argument("--once", action="store_true", help="Run a single step and exit (PAPER only)")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", default="data/mcx_goldm_spread_state.json", help="JSON persistence file path")
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args)
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1 second")

    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="mcx_goldm_spread_desk.log")

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: open NRML spread would remain unmonitored.")
        return 2

    cfg = load_config()
    kite = get_kite_client(config=None, check_market_hours=False, ignore_holidays=True)
    notifier = TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
    mcx_slice_dir = Path(parsed.state_file).parent if parsed.state_file else Path("data")
    om = OrderManager(
        mode=mode,
        kite=kite if mode == "LIVE" else None,
        product="NRML",
        slice_state_file=mcx_slice_dir / f"mcx_{parsed.symbol.lower()}_sliced_orders.json",
    )
    desk_cfg = McxSpreadConfig(
        symbol=parsed.symbol,
        lots=parsed.lots,
        mode=mode,
        product="NRML",
        dte_min=parsed.dte_min,
        dte_max=parsed.dte_max,
        tp_pct=parsed.tp_pct,
        block_reentry_on_sl=parsed.block_reentry_on_sl,
        one_trade_per_expiry=parsed.one_trade_per_expiry,
        entry_time_ist=parsed.entry_time,
        poll_interval_sec=parsed.poll,
        ignore_holidays=parsed.ignore_holidays,
        state_file=parsed.state_file,
    )
    desk = McxGoldmSpreadDesk(
        kite=kite,
        order_manager=om,
        config=desk_cfg,
        notifier=notifier,
        session_refresher=ensure_kite_session,
    )
    if not Path(desk_cfg.state_file).exists():
        desk.save_state()

    if parsed.once:
        res = desk.step()
        logger.info("Single step complete [%s | %s lots | %s]: %s", mode, parsed.lots, parsed.symbol, res)
        return 0

    logger.info("Starting MCX %s Credit Spread Desk (%s, %d lots, poll=%ds)...", parsed.symbol, mode, parsed.lots, parsed.poll)
    try:
        run_loop(desk=desk, mode=mode, poll_seconds=parsed.poll)
    except KeyboardInterrupt:
        logger.info("Shutdown requested; state saved at %s", desk_cfg.state_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
