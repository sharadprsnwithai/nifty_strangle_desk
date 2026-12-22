"""CLI runner for the MCX Bullion Regime-Aligned Donchian Option-Buying Desk."""
from __future__ import annotations

import argparse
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
from strategy.mcx_option_buyer.desk import McxOptionBuyerDesk
from strategy.mcx_option_buyer.models import McxOptionBuyerConfig
from strategy.mcx_option_buyer.specs import MCX_OPTION_BUYER_SPECS
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logger = logging.getLogger("strategy.mcx_option_buyer.cli")
_ROUTINE_POLL_ACTIONS = frozenset({"SESSION_CLOSED", "HOLD", "IDLE", "OK"})
_WARN_POLL_ACTIONS = frozenset({"ERROR", "ENTRY_FAILED", "EXIT_PENDING"})


def _log_poll_step(mode: str, res: Dict[str, Any]) -> None:
    action = str((res or {}).get("action", "")).upper()
    if action in _WARN_POLL_ACTIONS:
        logger.warning("Step [%s]: %s", mode, res)
    elif action == "OK":
        nested = (res or {}).get("results") or {}
        has_transition = any(
            str((item or {}).get("action", "")).upper() not in {"IDLE", "HOLD"}
            for item in nested.values()
            if isinstance(item, dict)
        )
        if has_transition:
            logger.info("Step [%s]: %s", mode, res)
        else:
            logger.debug("Step [%s]: %s", mode, res)
    elif action in _ROUTINE_POLL_ACTIONS:
        logger.debug("Step [%s]: %s", mode, res)
    else:
        logger.info("Step [%s]: %s", mode, res)


def run_loop(
    desk: McxOptionBuyerDesk,
    mode: str,
    poll_seconds: int,
    sleep_fn: Callable[[float], Any] = time_mod.sleep,
    max_steps: Optional[int] = None,
) -> None:
    """Run the polling loop with transient-exception isolation."""
    steps = 0
    while max_steps is None or steps < max_steps:
        steps += 1
        try:
            res = desk.step()
            _log_poll_step(mode, res)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            logger.exception("Unhandled error in MCX option buyer loop [%s]: %s", mode, exc)
        if max_steps is None or steps < max_steps:
            sleep_fn(poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MCX Bullion Regime-Aligned Donchian Option-Buying Desk"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["GOLDM", "SILVERM"],
        choices=sorted(MCX_OPTION_BUYER_SPECS),
        help="MCX Bullion symbols to trade (default: GOLDM SILVERM)",
    )
    parser.add_argument("--strategy-mode", default="SWING", choices=["SWING", "INTRADAY"], help="SWING (15m 4-day) or INTRADAY (60m US-window)")
    parser.add_argument("--lots", type=int, default=1, help="Lots per symbol (default: 1)")
    parser.add_argument("--min-dte", type=int, default=8, help="Minimum calendar DTE on entry (default: 8)")
    parser.add_argument("--hard-sl-pct", type=float, default=0.28, help="Hard option premium stop fraction (default: 0.28)")
    parser.add_argument("--iv-pct-cap", type=float, default=0.80, help="Trailing 60d IV percentile cap (default: 0.80)")
    parser.add_argument("--poll", type=int, default=60, help="Poll interval seconds (default: 60)")
    parser.add_argument("--ignore-holidays", action="store_true", help="Bypass MCX session/holiday clock checks")
    parser.add_argument("--once", action="store_true", help="Run a single step and exit (PAPER only)")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", default="data/mcx_option_buyer_state.json", help="JSON persistence file path")
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args)
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1 second")

    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="mcx_option_buyer_desk.log")

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: open MCX option position would remain unmonitored.")
        return 2

    cfg = load_config()
    kite = get_kite_client(config=None, check_market_hours=False, ignore_holidays=True)
    notifier = TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
    slice_dir = Path(parsed.state_file).parent if parsed.state_file else Path("data")
    om = OrderManager(
        mode=mode,
        kite=kite if mode == "LIVE" else None,
        product="NRML",
        slice_state_file=slice_dir / "mcx_option_buyer_sliced_orders.json",
    )
    is_intraday = parsed.strategy_mode == "INTRADAY"
    desk_cfg = McxOptionBuyerConfig(
        symbols=tuple(s.upper() for s in parsed.symbols),
        lots=parsed.lots,
        mode=mode,
        strategy_mode=parsed.strategy_mode,
        product="NRML",
        min_dte=parsed.min_dte,
        hard_opt_sl_pct=parsed.hard_sl_pct,
        chandelier_atr_mult=2.2 if is_intraday else 5.5,
        max_bars_hold=12 if is_intraday else 224,
        iv_percentile_cap=parsed.iv_pct_cap,
        poll_interval_sec=parsed.poll,
        ignore_holidays=parsed.ignore_holidays,
        state_file=parsed.state_file,
    )
    desk = McxOptionBuyerDesk(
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
        logger.info("Single step complete [%s | %s | %s]: %s", mode, parsed.strategy_mode, parsed.symbols, res)
        return 0

    logger.info(
        "Starting MCX Option Buyer Desk (%s | %s | %s | %d lot(s), poll=%ds)...",
        mode,
        parsed.strategy_mode,
        ",".join(desk_cfg.symbols),
        parsed.lots,
        parsed.poll,
    )
    try:
        run_loop(desk=desk, mode=mode, poll_seconds=parsed.poll)
    except KeyboardInterrupt:
        logger.info("Shutdown requested; state saved at %s", desk_cfg.state_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
