"""CLI runner for the 0-DTE NIFTY (NFO) & SENSEX (BFO) Gamma-Blast Scanner/Buyer Desk."""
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
from strategy.index_gamma_buyer.desk import IndexGammaBuyerDesk
from strategy.index_gamma_buyer.models import IndexGammaBuyerConfig
from strategy.index_gamma_buyer.specs import INDEX_GAMMA_BUYER_SPECS
from strategy.logger import setup_logging
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logger = logging.getLogger("strategy.index_gamma_buyer.cli")
_ROUTINE_POLL_ACTIONS = frozenset({"SESSION_CLOSED", "HOLD", "IDLE", "OK"})
_WARN_POLL_ACTIONS = frozenset({"ERROR", "ENTRY_FAILED", "EXIT_PENDING", "SCALE_OUT_PENDING"})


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
    desk: IndexGammaBuyerDesk,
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
            logger.exception("Unhandled error in index gamma buyer loop [%s]: %s", mode, exc)
        if max_steps is None or steps < max_steps:
            sleep_fn(poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="0-DTE Gamma-Blast Scanner & Option-Buying Desk for NIFTY (NFO) & SENSEX (BFO)"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["NIFTY", "SENSEX"],
        choices=sorted(INDEX_GAMMA_BUYER_SPECS),
        help="Index underlyings to scan (default: NIFTY SENSEX)",
    )
    parser.add_argument("--lots", type=int, default=1, help="Lots per signal (default: 1)")
    parser.add_argument("--max-dte", type=int, default=0, help="Maximum calendar DTE to scan (default: 0 = 0-DTE only)")
    parser.add_argument(
        "--signal-mode",
        choices=["DAY_HL_5M", "COIL_1M"],
        default="DAY_HL_5M",
        help="Entry/exit signal architecture (default: DAY_HL_5M 2-ITM 5m Day-HL + EMA9)",
    )
    parser.add_argument("--scan-start", default="12:30", help="Scan start time IST HH:MM (default: 12:30)")
    parser.add_argument("--entry-cutoff", default="14:40", help="Latest new entry time IST HH:MM (default: 14:40)")
    parser.add_argument("--squareoff", default="15:15", help="Mandatory intraday EOD square-off IST HH:MM (default: 15:15)")
    parser.add_argument("--min-adx", type=float, default=20.0, help="Minimum 5m ADX(14) for DAY_HL_5M (default: 20.0)")
    parser.add_argument("--spot-exit-ema", type=int, default=9, help="5m Spot EMA trailing exit span, 0 disables (default: 9)")
    parser.add_argument("--strike-offsets", type=int, nargs="+", default=[-2, -1], help="Strike step offsets (<0 ITM, default: -2 -1)")
    parser.add_argument("--vol-surge-mult", type=float, default=0.0, help="1m option volume surge multiple, 0 disables (default: 0.0)")
    oi_group = parser.add_mutually_exclusive_group()
    oi_group.add_argument("--oi-unwind", action="store_true", dest="require_oi_unwind", default=False, help="Enable OI unwinding/non-expansion check")
    oi_group.add_argument("--no-oi-unwind", action="store_false", dest="require_oi_unwind", help="Disable OI unwinding/non-expansion check")
    parser.add_argument("--hard-sl-pct", type=float, default=0.30, help="Hard option premium stop fraction (default: 0.30)")
    parser.add_argument("--time-stop-min", type=int, default=0, help="Time stop minutes if gain < min threshold, 0 disables (default: 0)")
    parser.add_argument("--max-trades-per-day", type=int, default=1, help="Maximum trades per symbol per expiry day (default: 1)")
    parser.add_argument("--poll", type=int, default=5, help="Poll interval seconds (default: 5)")
    parser.add_argument("--no-record-snapshots", action="store_true", help="Disable recording 0-DTE quote/OI snapshots CSV")
    parser.add_argument("--ignore-holidays", action="store_true", help="Bypass NSE/BSE market hours and holiday checks")
    parser.add_argument("--once", action="store_true", help="Run a single step and exit (PAPER only)")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", default="data/index_gamma_buyer_state.json", help="JSON persistence file path")
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args)
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1 second")
    if parsed.max_dte < 0:
        parser.error("--max-dte must be >= 0")

    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="index_gamma_buyer_desk.log")

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: open 0-DTE option position would remain unmonitored.")
        return 2

    cfg = load_config()
    kite = get_kite_client(config=None, check_market_hours=False, ignore_holidays=True)
    notifier = TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
    slice_dir = Path(parsed.state_file).parent if parsed.state_file else Path("data")
    om = OrderManager(
        mode=mode,
        kite=kite if mode == "LIVE" else None,
        product="MIS",
        slice_state_file=slice_dir / "index_gamma_buyer_sliced_orders.json",
    )
    is_coil = parsed.signal_mode == "COIL_1M"
    desk_cfg = IndexGammaBuyerConfig(
        symbols=tuple(s.upper() for s in parsed.symbols),
        lots=parsed.lots,
        mode=mode,
        product="MIS",
        max_dte=parsed.max_dte,
        signal_mode=parsed.signal_mode,
        scan_start_ist=parsed.scan_start,
        entry_cutoff_ist=parsed.entry_cutoff,
        squareoff_ist=parsed.squareoff,
        min_adx=parsed.min_adx,
        spot_exit_ema_span=parsed.spot_exit_ema,
        strike_offsets=tuple(parsed.strike_offsets),
        vol_surge_mult=parsed.vol_surge_mult,
        require_oi_unwind=parsed.require_oi_unwind,
        hard_sl_pct=parsed.hard_sl_pct,
        time_stop_minutes=parsed.time_stop_min,
        scale_out_trigger_pct=0.80 if is_coil else 0.0,
        trail_arm_gain_pct=0.35 if is_coil else 0.0,
        trail_drawdown_pct=0.22 if is_coil else 0.0,
        max_trades_per_symbol_per_day=parsed.max_trades_per_day,
        poll_interval_sec=parsed.poll,
        record_snapshots=not parsed.no_record_snapshots,
        ignore_holidays=parsed.ignore_holidays,
        state_file=parsed.state_file,
    )
    desk = IndexGammaBuyerDesk(
        kite=kite,
        order_manager=om,
        config=desk_cfg,
        notifier=notifier,
        session_refresher=ensure_kite_session,
        snapshot_dir=slice_dir,
    )
    if not Path(desk_cfg.state_file).exists():
        desk.save_state()

    logger.info(
        "Index Gamma Buyer Desk started | mode=%s sig=%s symbols=%s lots=%d offsets=%s max_dte=%d window=%s..%s sqoff=%s adx>=%.1f ema_exit=%d hard_sl=%.0f%%",
        mode,
        desk_cfg.signal_mode,
        ",".join(desk_cfg.symbols),
        desk_cfg.lots,
        desk_cfg.strike_offsets,
        desk_cfg.max_dte,
        desk_cfg.scan_start_ist,
        desk_cfg.entry_cutoff_ist,
        desk_cfg.squareoff_ist,
        desk_cfg.min_adx,
        desk_cfg.spot_exit_ema_span,
        desk_cfg.hard_sl_pct * 100.0,
    )

    if parsed.once:
        res = desk.step()
        _log_poll_step(mode, res)
        return 0

    try:
        run_loop(desk, mode=mode, poll_seconds=parsed.poll)
    except KeyboardInterrupt:
        logger.info("Index Gamma Buyer Desk interrupted by user. Exiting gracefully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
