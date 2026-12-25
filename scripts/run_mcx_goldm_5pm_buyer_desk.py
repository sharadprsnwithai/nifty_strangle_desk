"""CLI runner for the MCX GOLDM 5 PM Option Buying Desk."""
from __future__ import annotations

import argparse
from datetime import datetime, time as dt_time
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
from strategy.mcx_goldm_5pm_buyer.desk import McxGoldm5pmBuyerDesk
from strategy.mcx_goldm_5pm_buyer.models import Mcx5pmBuyerConfig
from strategy.mcx_goldm_5pm_buyer.signals import IST, normalize_ist_dt
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

logger = logging.getLogger("strategy.mcx_goldm_5pm_buyer.cli")
_ROUTINE_ACTIONS = frozenset({"SESSION_CLOSED", "IDLE", "HOLD"})
_WARN_ACTIONS = frozenset(
    {"ENTRY_FAILED", "EXIT_FAILED", "UNRESOLVED", "SKIPPED_LIQUIDITY", "SKIPPED_PEER_COLLISION"}
)


def _log_step(mode: str, res: Dict[str, Any]) -> None:
    """Log poll outcomes at DEBUG for routine ticks, WARNING for recoverable skips/failures, and INFO otherwise."""
    action = str((res or {}).get("action", "")).upper()
    if action in _ROUTINE_ACTIONS:
        logger.debug("Step [%s]: %s", mode, res)
    elif action in _WARN_ACTIONS:
        logger.warning("Step [%s]: %s", mode, res)
    else:
        logger.info("Step [%s]: %s", mode, res)


def _is_outside_entry_window(desk: Any, res: Optional[Dict[str, Any]]) -> bool:
    action = str((res or {}).get("action", "")).upper()
    if action not in ("SESSION_CLOSED", "IDLE"):
        return False
    cfg = getattr(desk, "config", None)
    start_raw = getattr(cfg, "entry_start_ist", None)
    end_raw = getattr(cfg, "entry_end_ist", None)
    if isinstance(start_raw, str) and isinstance(end_raw, str):
        try:
            start_t = dt_time.fromisoformat(start_raw)
            end_t = dt_time.fromisoformat(end_raw)
            now_fn = getattr(desk, "now_fn", None)
            raw_now = now_fn() if callable(now_fn) else datetime.now(IST)
            now_ist = normalize_ist_dt(raw_now) or datetime.now(IST)
            return not (start_t <= now_ist.time() <= end_t)
        except ValueError:
            pass
    reason = str((res or {}).get("reason", "")).lower()
    return action == "SESSION_CLOSED" or "outside entry window" in reason


def run_loop(
    desk: Any,
    mode: str,
    poll_seconds: int,
    sleep_fn: Callable[[float], Any] = time_mod.sleep,
    max_steps: Optional[int] = None,
    idle_poll_seconds: Optional[int] = None,
) -> None:
    """Run the two-speed polling loop isolating transient step exceptions."""
    steps = 0
    while max_steps is None or steps < max_steps:
        steps += 1
        res: Optional[Dict[str, Any]] = None
        try:
            res = desk.step()
            _log_step(mode, res)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            logger.exception("Unhandled error in MCX 5 PM Buyer desk loop [%s]: %s", mode, exc)
        if max_steps is None or steps < max_steps:
            use_idle = (
                idle_poll_seconds is not None
                and idle_poll_seconds > 0
                and _is_outside_entry_window(desk, res)
            )
            sleep_fn(idle_poll_seconds if (use_idle and idle_poll_seconds is not None) else poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the MCX GOLDM 5 PM option buying desk."""
    parser = argparse.ArgumentParser(description="MCX GOLDM 5 PM Option Buying Desk (15m Dual-EMA Cloud + HA)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE MCX NRML orders via Kite")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument("--lots", type=int, default=2, help="GOLDM option lots per entry (default: 2)")
    parser.add_argument("--tp-pct", type=float, default=0.10, help="Take-profit fraction (default: 0.10)")
    parser.add_argument(
        "--option-sl-pct", type=float, default=0.0, help="Optional option stop-loss fraction (0 = off; default: 0.0)"
    )
    parser.add_argument("--max-trades", type=int, default=2, help="Max entries per day (default: 2)")
    parser.add_argument("--dte-min", type=int, default=3, help="Min option DTE (default: 3)")
    parser.add_argument("--dte-max", type=int, default=45, help="Max option DTE (default: 45)")
    parser.add_argument("--entry-start", default="16:30", help="Entry window start IST HH:MM (default: 16:30)")
    parser.add_argument("--entry-end", default="21:30", help="Entry window end IST HH:MM (default: 21:30)")
    parser.add_argument("--exit-time", default="23:00", help="Mandatory EOD exit time IST HH:MM (default: 23:00)")
    parser.add_argument("--max-spread-pct", type=float, default=0.04, help="Max bid-ask spread pct (default: 0.04)")
    parser.add_argument("--min-oi", type=int, default=0, help="Minimum option open interest (default: 0)")
    parser.add_argument("--poll", type=int, default=5, help="Poll interval seconds (default: 5)")
    parser.add_argument(
        "--idle-poll",
        type=int,
        default=60,
        help="Idle poll interval seconds outside entry window when closed/IDLE (default: 60)",
    )
    parser.add_argument(
        "--reconcile-sec", type=int, default=60, help="LIVE broker reconcile interval seconds (default: 60)"
    )
    parser.add_argument("--once", action="store_true", help="Run one desk step and exit (PAPER only)")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate signal without placing orders and exit")
    parser.add_argument("--ignore-holidays", action="store_true", help="Bypass MCX holiday/session clock checks")
    parser.add_argument("--no-telegram", dest="telegram", action="store_false", default=True, help="Disable Telegram alerts")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", default="data/mcx_goldm_5pm_buyer_state.json", help="JSON persistence file path")
    return parser


def _validate_args(parser: argparse.ArgumentParser, parsed: argparse.Namespace) -> None:
    """Validate CLI flag bounds and HH:MM timestamps before starting desk services."""
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1")
    if parsed.idle_poll < 1:
        parser.error("--idle-poll must be at least 1")
    if parsed.max_trades < 1:
        parser.error("--max-trades must be at least 1")
    if parsed.tp_pct < 0.0:
        parser.error("--tp-pct must be >= 0.0")
    if not (0.0 <= parsed.option_sl_pct < 1.0):
        parser.error("--option-sl-pct must be in [0.0, 1.0)")
    if parsed.dte_min < 0:
        parser.error("--dte-min must be >= 0")
    if parsed.dte_max < parsed.dte_min:
        parser.error("--dte-max must be >= --dte-min")
    if parsed.max_spread_pct < 0.0:
        parser.error("--max-spread-pct must be >= 0.0")
    if parsed.min_oi < 0:
        parser.error("--min-oi must be >= 0")
    if parsed.reconcile_sec < 1:
        parser.error("--reconcile-sec must be at least 1")
    for flag, val in (
        ("--entry-start", parsed.entry_start),
        ("--entry-end", parsed.entry_end),
        ("--exit-time", parsed.exit_time),
    ):
        try:
            dt_time.fromisoformat(val)
        except ValueError:
            parser.error(f"{flag} must be a valid IST HH:MM time (got {val!r})")


def main(args: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for the MCX GOLDM 5 PM option buying desk."""
    parser = build_parser()
    parsed = parser.parse_args(args)
    _validate_args(parser, parsed)

    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="mcx_goldm_5pm_buyer_desk.log")
    mode = "LIVE" if parsed.live else "PAPER"
    if (parsed.once or parsed.dry_run) and mode == "LIVE":
        logger.error("Refusing --once/--dry-run with --live: open MCX options require live monitoring or --paper.")
        return 2

    cfg = load_config()
    kite = get_kite_client(config=None, check_market_hours=False, ignore_holidays=True)
    notifier = (
        TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
        if parsed.telegram
        else None
    )
    state_dir = Path(parsed.state_file).parent if parsed.state_file else Path("data")
    om_mode = "PAPER" if parsed.dry_run else mode
    om = OrderManager(
        mode=om_mode,
        kite=kite if om_mode == "LIVE" else None,
        product="NRML",
        slice_state_file=state_dir / "mcx_goldm_5pm_buyer_sliced_orders.json",
    )
    desk_cfg = Mcx5pmBuyerConfig(
        mode=mode,
        symbol="GOLDM",
        product="NRML",
        lots=parsed.lots,
        tp_pct=parsed.tp_pct,
        option_sl_pct=parsed.option_sl_pct,
        max_trades_per_day=parsed.max_trades,
        dte_min=parsed.dte_min,
        dte_max=parsed.dte_max,
        entry_start_ist=parsed.entry_start,
        entry_end_ist=parsed.entry_end,
        exit_time_ist=parsed.exit_time,
        max_spread_pct=parsed.max_spread_pct,
        min_oi=parsed.min_oi,
        poll_interval_sec=parsed.poll,
        idle_poll_interval_sec=parsed.idle_poll,
        reconcile_interval_sec=parsed.reconcile_sec,
        ignore_holidays=parsed.ignore_holidays,
        state_file=parsed.state_file,
    )
    desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om,
        config=desk_cfg,
        notifier=notifier,
        session_refresher=ensure_kite_session,
    )

    if not parsed.dry_run and not Path(desk_cfg.state_file).exists():
        desk.save_state()

    if parsed.dry_run or parsed.once:
        res = desk.step(dry_run=parsed.dry_run)
        logger.info("Single step complete [%s]: %s", mode, res)
        return 0

    logger.info(
        "Starting MCX GOLDM 5 PM Option Buyer Desk (%s, lots=%d, tp=%.0f%%, max_trades=%d, window=%s-%s, exit=%s, poll=%ds)...",
        mode,
        parsed.lots,
        parsed.tp_pct * 100.0,
        parsed.max_trades,
        parsed.entry_start,
        parsed.entry_end,
        parsed.exit_time,
        parsed.poll,
    )
    try:
        run_loop(desk=desk, mode=mode, poll_seconds=parsed.poll, idle_poll_seconds=parsed.idle_poll)
    except KeyboardInterrupt:
        logger.info("Shutdown requested; state saved at %s", desk_cfg.state_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
