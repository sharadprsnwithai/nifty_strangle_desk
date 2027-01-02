"""CLI runner for the NIFTY 09:25-09:50 180 breakout option-buying desk."""
from __future__ import annotations

import argparse
import contextlib
from datetime import date, datetime, time
import logging
import os
from pathlib import Path
import sys
import time as time_mod
from typing import Any, Callable, Dict, Optional, Sequence
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from kite import get_kite_client
from kite.client import ensure_kite_session, is_token_error
from notifications.formatters import format_nifty_180_error
from notifications.telegram import TelegramNotifier
from strategy.holidays import is_trading_holiday
from strategy.logger import setup_logging
from strategy.nifty_180_buyer.desk import Nifty180BuyerDesk
from strategy.nifty_180_buyer.models import Nifty180BuyerConfig
from strategy.nifty_180_buyer.specs import DEFAULT_180_SPECS
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logger = logging.getLogger("strategy.nifty_180_buyer.cli")
_IST = ZoneInfo("Asia/Kolkata")
_WARMUP_START = time(8, 0)
_WARMUP_END = time(9, 15)
_ROUTINE_POLL_ACTIONS = frozenset(
    {
        "MARKET_CLOSED",
        "WAIT_WATCH_TIME",
        "WAIT_ENTRY_TIME",
        "HOLD",
        "COMPLETED",
        "ABORTED",
        "SKIPPED_EVENT",
        "SKIPPED_DTE0",
        "SKIPPED_VIX",
        "ALREADY_TRIGGERED",
        "ENTRY_WINDOW_MISSED",
        "SCAN_NO_CANDIDATES",
        "NO_TRIGGER",
    }
)
_WARN_POLL_ACTIONS = frozenset(
    {
        "ENTRY_UNRESOLVED",
        "EXIT_UNRESOLVED",
        "WAITING_UNRESOLVED",
        "EXIT_PARTIAL",
        "EXIT_RETRY",
        "ENTRY_ABORTED",
        "ENTRY_ABORTED_RECOVERED",
    }
)


def _parse_hhmm(raw: str) -> time:
    """Parse an HH:MM IST clock string into a ``datetime.time`` object."""
    text = str(raw or "").strip()
    parts = text.split(":")
    if len(parts) != 2 or any(len(p) != 2 or not p.isdigit() for p in parts):
        raise ValueError(f"time must use HH:MM format, got {raw!r}")
    return time(int(parts[0]), int(parts[1]))


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for the NIFTY 180 Buyer Desk."""
    parser = argparse.ArgumentParser(
        description="NIFTY 09:25-09:50 180 Breakout Option-Buying Desk"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")

    parser.add_argument("--product", choices=["MIS", "NRML"], default="MIS", help="Order product (default: MIS)")
    parser.add_argument("--lots", type=int, default=DEFAULT_180_SPECS.lots, help="Number of NIFTY lots (default: 10)")
    parser.add_argument(
        "--entry-threshold",
        type=float,
        default=DEFAULT_180_SPECS.entry_threshold,
        help="09:25 <= threshold / 09:30 > threshold price level (default: 180.0)",
    )
    parser.add_argument(
        "--max-entry-price",
        type=float,
        default=DEFAULT_180_SPECS.max_entry_price,
        help="Maximum 09:30 gap-overextension entry price (default: 205.0)",
    )
    parser.add_argument(
        "--min-watch-price",
        type=float,
        default=DEFAULT_180_SPECS.min_watch_price,
        help=f"Minimum 09:25 watch candidate price (default: {DEFAULT_180_SPECS.min_watch_price})",
    )
    parser.add_argument("--sl-points", type=float, default=DEFAULT_180_SPECS.sl_points, help="Fixed stop-loss points (default: 20.0)")
    parser.add_argument("--tp-points", type=float, default=DEFAULT_180_SPECS.tp_points, help="Fixed take-profit points (default: 40.0)")
    parser.add_argument("--watch-time", type=str, default=DEFAULT_180_SPECS.watch_hhmm, help="09:25 watchlist scan time IST HH:MM")
    parser.add_argument("--entry-time", type=str, default=DEFAULT_180_SPECS.entry_hhmm, help="09:30 breakout trigger time IST HH:MM")
    parser.add_argument(
        "--entry-grace-seconds",
        type=int,
        default=DEFAULT_180_SPECS.entry_grace_seconds,
        help=f"Entry grace window seconds from entry-time (default: {DEFAULT_180_SPECS.entry_grace_seconds})",
    )
    parser.add_argument(
        "--exit-time",
        type=str,
        default=DEFAULT_180_SPECS.exit_hhmm,
        help=f"Hard session time-exit ceiling IST HH:MM (default: {DEFAULT_180_SPECS.exit_hhmm})",
    )
    parser.add_argument(
        "--hold-minutes",
        type=int,
        default=DEFAULT_180_SPECS.hold_minutes,
        help=f"Rolling max hold minutes from fill (0 = fixed exit-time only, default: {DEFAULT_180_SPECS.hold_minutes})",
    )
    parser.add_argument(
        "--require-open-dir",
        dest="require_open_dir",
        action="store_true",
        default=DEFAULT_180_SPECS.require_open_dir,
        help="Require trigger spot to match 09:15 open direction (CE>open, PE<open) (default: True)",
    )
    parser.add_argument(
        "--no-require-open-dir",
        dest="require_open_dir",
        action="store_false",
        help="Disable 09:15 open direction confirmation filter",
    )
    parser.add_argument(
        "--max-open-ext-pct",
        type=float,
        default=DEFAULT_180_SPECS.max_open_ext_pct,
        help=f"Maximum aligned spot extension %% from 09:15 open (0 = disabled, default: {DEFAULT_180_SPECS.max_open_ext_pct})",
    )
    parser.add_argument(
        "--spot-momentum-minutes",
        type=int,
        default=DEFAULT_180_SPECS.spot_momentum_minutes,
        help=f"Minutes lookback for spot directional momentum confirmation (0 = disabled, default: {DEFAULT_180_SPECS.spot_momentum_minutes})",
    )
    parser.add_argument(
        "--opp-decay-max-ratio",
        type=float,
        default=DEFAULT_180_SPECS.opp_decay_max_ratio,
        help=f"Maximum opposite watched leg ratio vs 09:25 watch price (0 = disabled, default: {DEFAULT_180_SPECS.opp_decay_max_ratio})",
    )
    parser.add_argument(
        "--be-trigger-points",
        type=float,
        default=DEFAULT_180_SPECS.be_trigger_points,
        help=f"Points in profit required to lock breakeven SL (0 = disabled, default: {DEFAULT_180_SPECS.be_trigger_points})",
    )
    parser.add_argument(
        "--be-offset-points",
        type=float,
        default=DEFAULT_180_SPECS.be_offset_points,
        help=f"Breakeven SL offset above entry_price once triggered (default: {DEFAULT_180_SPECS.be_offset_points})",
    )
    parser.add_argument(
        "--stall-exit-minutes",
        type=int,
        default=DEFAULT_180_SPECS.stall_exit_minutes,
        help=f"Minutes after fill to cut stalling positions below entry + stall-min-gain (0 = disabled, default: {DEFAULT_180_SPECS.stall_exit_minutes})",
    )
    parser.add_argument(
        "--stall-min-gain",
        type=float,
        default=DEFAULT_180_SPECS.stall_min_gain,
        help=f"Minimum option gain required at stall-exit-minutes to hold (default: {DEFAULT_180_SPECS.stall_min_gain})",
    )
    parser.add_argument("--poll", type=int, default=5, help="Monitoring poll interval seconds (default: 5)")
    parser.add_argument("--order-type", choices=["LIMIT", "MARKET"], default="LIMIT", help="Entry/exit order type (default: LIMIT)")
    parser.add_argument("--limit-buffer-pct", type=float, default=0.05, help="Marketable limit buffer fraction (default: 0.05)")
    parser.add_argument("--order-timeout", type=int, default=20, help="Order fill timeout seconds (default: 20)")
    parser.add_argument("--min-oi", type=int, default=0, help="Minimum option open interest filter (default: 0)")
    parser.add_argument("--max-spread-pct", type=float, default=0.05, help="Maximum bid-ask spread fraction (default: 0.05)")
    parser.add_argument("--scan-strikes", type=int, default=12, help="Strike steps scanned each side of spot (default: 12)")
    parser.add_argument("--skip-dte0", action="store_true", default=False, help="Skip 0-DTE expiry days (default: False)")
    parser.add_argument("--vix-min", type=float, default=0.0, help="Block 09:30 entry if India VIX < level (0 = disabled)")
    parser.add_argument("--vix-max", type=float, default=0.0, help="Block 09:30 entry if India VIX > level (0 = disabled)")
    parser.add_argument(
        "--vix-ma-days",
        type=int,
        default=0,
        help="Block 09:30 entry if India VIX > prior N-day closing MA (0 = disabled)",
    )
    parser.add_argument(
        "--skip-event-days",
        dest="skip_event_days",
        action="store_true",
        default=False,
        help="Skip entry on NIFTY macro event days (default: False)",
    )
    parser.add_argument(
        "--no-skip-event-days",
        dest="skip_event_days",
        action="store_false",
        help="Allow entries on NIFTY macro event days",
    )
    parser.add_argument("--ignore-holidays", action="store_true", default=False, help="Bypass NSE clock and holiday checks")
    parser.add_argument(
        "--telegram",
        dest="telegram_enabled",
        action="store_true",
        default=True,
        help="Enable Telegram alerts (default: True)",
    )
    parser.add_argument(
        "--no-telegram",
        dest="telegram_enabled",
        action="store_false",
        help="Disable Telegram alerts",
    )
    parser.add_argument("--once", action="store_true", default=False, help="Run a single step and exit (PAPER only)")
    parser.add_argument("--state-file", type=str, default="", help="Override JSON state file path")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", type=str, default=os.getenv("LOG_DIR", "logs"))
    return parser


def config_from_args(parsed: argparse.Namespace) -> Nifty180BuyerConfig:
    """Build and validate a ``Nifty180BuyerConfig`` from parsed CLI arguments."""
    mode = "LIVE" if parsed.live else "PAPER"
    watch_t = _parse_hhmm(parsed.watch_time)
    entry_t = _parse_hhmm(parsed.entry_time)
    exit_t = _parse_hhmm(parsed.exit_time)
    return Nifty180BuyerConfig(
        mode=mode,
        product=str(parsed.product).upper(),
        lots=parsed.lots,
        entry_threshold=parsed.entry_threshold,
        max_entry_price=parsed.max_entry_price,
        min_watch_price=parsed.min_watch_price,
        sl_points=parsed.sl_points,
        tp_points=parsed.tp_points,
        watch_time=watch_t,
        entry_time=entry_t,
        entry_grace_seconds=parsed.entry_grace_seconds,
        exit_time=exit_t,
        hold_minutes=parsed.hold_minutes,
        require_open_dir=bool(parsed.require_open_dir),
        max_open_ext_pct=parsed.max_open_ext_pct,
        spot_momentum_minutes=parsed.spot_momentum_minutes,
        opp_decay_max_ratio=parsed.opp_decay_max_ratio,
        be_trigger_points=parsed.be_trigger_points,
        be_offset_points=parsed.be_offset_points,
        stall_exit_minutes=parsed.stall_exit_minutes,
        stall_min_gain=parsed.stall_min_gain,
        poll_seconds=parsed.poll,
        order_type=str(parsed.order_type).upper(),
        limit_buffer_pct=parsed.limit_buffer_pct,
        order_timeout_seconds=parsed.order_timeout,
        min_oi=parsed.min_oi,
        max_spread_pct=parsed.max_spread_pct,
        scan_strikes_each_side=parsed.scan_strikes,
        skip_dte0=bool(parsed.skip_dte0),
        vix_min_level=parsed.vix_min,
        vix_max_level=parsed.vix_max,
        vix_ma_days=parsed.vix_ma_days,
        skip_event_days=bool(parsed.skip_event_days),
        ignore_holidays=bool(parsed.ignore_holidays),
        telegram_enabled=bool(parsed.telegram_enabled),
        state_file=str(parsed.state_file or ""),
    )


def _log_poll_step(mode: str, res: Dict[str, Any]) -> None:
    action = str((res or {}).get("action", "")).upper()
    if action in _ROUTINE_POLL_ACTIONS:
        logger.debug("[N180-%s] Step: %s", mode, res)
    elif action in _WARN_POLL_ACTIONS:
        logger.warning("[N180-%s] Step: %s", mode, res)
    else:
        logger.info("[N180-%s] Step: %s", mode, res)


def _maybe_warmup_session(
    desk: Nifty180BuyerDesk,
    now_ist: datetime,
    last_warmup_date: Optional[date],
    ignore_holidays: bool,
    session_refresher: Callable[[Any], Any],
) -> Optional[date]:
    today_d = now_ist.date()
    if last_warmup_date == today_d:
        return last_warmup_date
    now_naive = now_ist.replace(tzinfo=None)
    if not (_WARMUP_START <= now_naive.time() < _WARMUP_END):
        return last_warmup_date
    if not ignore_holidays:
        is_holiday, _ = is_trading_holiday(today_d)
        if is_holiday:
            return last_warmup_date
    try:
        refreshed = session_refresher(desk.kite)
        if refreshed is not None:
            desk.kite = refreshed
            if hasattr(desk.order_manager, "kite") and desk.config.mode == "LIVE":
                desk.order_manager.kite = refreshed
        logger.info("[N180-%s] 08:00 IST TOTP session warmup complete for %s.", desk.config.mode, today_d)
        return today_d
    except Exception as exc:
        logger.warning("[N180-%s] 08:00 IST TOTP session warmup failed: %s", desk.config.mode, exc)
        return last_warmup_date


def _send_error_alert(desk: Nifty180BuyerDesk, detail: str) -> None:
    if not desk.config.telegram_enabled or desk.notifier is None:
        return
    try:
        desk.notifier.send_message(format_nifty_180_error(detail))
    except Exception as notify_err:
        logger.warning("[N180-%s] Telegram error alert failed: %s", desk.config.mode, notify_err)


def run_loop(
    desk: Nifty180BuyerDesk,
    poll_seconds: int,
    ignore_holidays: bool = False,
    session_refresher: Optional[Callable[[Any], Any]] = None,
    now_fn: Optional[Callable[[], datetime]] = None,
    sleep_fn: Callable[[float], Any] = time_mod.sleep,
    max_steps: Optional[int] = None,
) -> None:
    """Run daemon polling loop with once-daily 08:00 IST TOTP warmup and error isolation."""
    refresher = session_refresher or (
        lambda client: ensure_kite_session(
            client,
            force_login=False,
            check_market_hours=False,
            ignore_holidays=ignore_holidays,
        )
    )
    clock = now_fn or (lambda: datetime.now(_IST))
    last_warmup_date: Optional[date] = None
    steps = 0

    while max_steps is None or steps < max_steps:
        steps += 1
        try:
            now_raw = clock()
            now_ist = now_raw.replace(tzinfo=_IST) if now_raw.tzinfo is None else now_raw.astimezone(_IST)
            last_warmup_date = _maybe_warmup_session(
                desk=desk,
                now_ist=now_ist,
                last_warmup_date=last_warmup_date,
                ignore_holidays=ignore_holidays,
                session_refresher=refresher,
            )
            res = desk.step()
            _log_poll_step(desk.config.mode, res)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            if is_token_error(exc):
                logger.warning("[N180-%s] Token error in loop; refreshing session: %s", desk.config.mode, exc)
                try:
                    refreshed = refresher(desk.kite)
                    if refreshed is not None:
                        desk.kite = refreshed
                        if hasattr(desk.order_manager, "kite") and desk.config.mode == "LIVE":
                            desk.order_manager.kite = refreshed
                except Exception as ref_err:
                    logger.error("[N180-%s] Session refresh failed: %s", desk.config.mode, ref_err)
                    _send_error_alert(desk, f"Session refresh failed: {ref_err}")
            else:
                logger.exception("[N180-%s] Unhandled loop error: %s", desk.config.mode, exc)
                _send_error_alert(desk, str(exc))
        if max_steps is not None and steps >= max_steps:
            break
        sleep_fn(float(poll_seconds))


def main(args: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for the NIFTY 180 Breakout Option-Buying Desk."""
    parser = build_parser()
    parsed = parser.parse_args(args)
    try:
        desk_cfg = config_from_args(parsed)
    except ValueError as exc:
        parser.error(str(exc))

    setup_logging(
        log_dir=parsed.log_dir,
        log_level=parsed.log_level,
        log_filename="nifty_180_buyer_desk.log",
    )

    if parsed.once and desk_cfg.mode == "LIVE":
        logger.error("Refusing --once with --live: open MIS long option position would remain unmanaged.")
        return 2

    cfg = load_config()
    kite = get_kite_client(
        config=None,
        check_market_hours=True,
        ignore_holidays=desk_cfg.ignore_holidays,
    )
    notifier = (
        TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
        if desk_cfg.telegram_enabled
        else None
    )
    slice_dir = Path(desk_cfg.state_file).parent if desk_cfg.state_file else Path("data")
    om = OrderManager(
        mode=desk_cfg.mode,
        kite=kite if desk_cfg.mode == "LIVE" else None,
        product=desk_cfg.product,
        slice_state_file=slice_dir / "nifty_180_buyer_sliced_orders.json",
    )
    desk = Nifty180BuyerDesk(
        config=desk_cfg,
        kite=kite,
        order_manager=om,
        notifier=notifier,
        session_refresher=lambda client: ensure_kite_session(client, force_login=False),
    )

    if parsed.once:
        res = desk.run_once()
        logger.info("Single step complete [%s | %d lots]: %s", desk_cfg.mode, desk_cfg.lots, res)
        return 0

    logger.info(
        "Starting NIFTY 180 Buyer Desk (%s | product=%s | lots=%d | watch=%s entry=%s(%ds) exit=%s | watch>=%.1f threshold=%.1f max=%.1f ext<=%.2f%% SL=%.1f TP=%.1f stall=%dm | vix=[%.1f,%.1f] ma=%dd | poll=%ds)...",
        desk_cfg.mode,
        desk_cfg.product,
        desk_cfg.lots,
        desk_cfg.watch_time.strftime("%H:%M"),
        desk_cfg.entry_time.strftime("%H:%M"),
        desk_cfg.entry_grace_seconds,
        desk_cfg.exit_time.strftime("%H:%M"),
        desk_cfg.min_watch_price,
        desk_cfg.entry_threshold,
        desk_cfg.max_entry_price,
        desk_cfg.max_open_ext_pct,
        desk_cfg.sl_points,
        desk_cfg.tp_points,
        desk_cfg.stall_exit_minutes,
        desk_cfg.vix_min_level,
        desk_cfg.vix_max_level,
        desk_cfg.vix_ma_days,
        desk_cfg.poll_seconds,
    )
    try:
        run_loop(
            desk=desk,
            poll_seconds=desk_cfg.poll_seconds,
            ignore_holidays=desk_cfg.ignore_holidays,
        )
    except KeyboardInterrupt:
        logger.info("Shutdown requested; state saved at %s", desk.state_store.state_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
