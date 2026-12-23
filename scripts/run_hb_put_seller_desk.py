"""CLI runner for the High-Beta Top 50 4%-OTM Monthly Put Selling Desk."""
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
from strategy.hb_put_seller.desk import HbPutSellerDesk
from strategy.hb_put_seller.models import HbPutSellerConfig
from strategy.logger import setup_logging
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logger = logging.getLogger("strategy.hb_put_seller.cli")
_ROUTINE_ACTIONS = frozenset({"SESSION_CLOSED", "HOLD", "IDLE"})
_WARN_ACTIONS = frozenset({"ERROR", "ENTRY_FAILED", "EXIT_FAILED", "ENTRY_UNRESOLVED", "EXIT_UNRESOLVED"})


def _log_step(mode: str, res: Dict[str, Any]) -> None:
    action = str((res or {}).get("action", "")).upper()
    if action in _ROUTINE_ACTIONS:
        logger.debug("Step [%s]: %s", mode, res)
    elif action in _WARN_ACTIONS:
        logger.warning("Step [%s]: %s", mode, res)
    else:
        logger.info("Step [%s]: %s", mode, res)


def run_loop(
    desk: HbPutSellerDesk,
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
            _log_step(mode, res)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            logger.exception("Unhandled error in HB Put Seller loop [%s]: %s", mode, exc)
        if max_steps is None or steps < max_steps:
            sleep_fn(poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="High-Beta Top 50 F&O 4%-OTM Monthly Put Selling Desk (Weekly RSI>50 + 20 EMA H/L + 200 EMA)"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE NRML orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument("--max-positions", type=int, default=12, help="Max concurrent 1-lot short puts for Rs 20L capital (default: 12)")
    parser.add_argument("--lots", type=int, default=1, help="Lots per stock signal (default: 1)")
    parser.add_argument("--top-beta", type=int, default=50, help="Top N high-beta F&O stocks (default: 50)")
    parser.add_argument("--min-beta", type=float, default=1.10, help="Minimum 60-day beta vs NIFTY 50 (default: 1.10)")
    parser.add_argument("--otm-pct", type=float, default=0.05, help="OTM put distance fraction (default: 0.05 = 5%%)")
    parser.add_argument("--tp-pct", type=float, default=0.55, help="Take-profit credit capture fraction (default: 0.55)")
    parser.add_argument("--max-margin-l", type=float, default=17.0, help="Max total NRML margin cap in Rs Lakhs leaving Rs 3L buffer on Rs 20L (0 = uncapped; default: 17.0)")
    parser.add_argument("--max-per-sector", type=int, default=3, help="Max concurrent short puts in the same broad sector (0 = uncapped; default: 3)")
    parser.add_argument("--trail-lock-trigger", type=float, default=0.40, help="Trailing profit lock arm threshold fraction (0 = disabled; default: 0.40)")
    parser.add_argument("--trail-lock-floor", type=float, default=0.15, help="Trailing profit lock exit floor fraction once armed (default: 0.15)")
    parser.add_argument("--min-dte", type=int, default=7, help="Min trading DTE for entry (default: 7)")
    parser.add_argument("--exit-dte", type=int, default=2, help="Mandatory close trading DTE before expiry (default: 2)")
    parser.add_argument("--min-credit", type=float, default=1500.0, help="Minimum entry credit per lot in Rs (default: 1500)")
    parser.add_argument("--max-spread-pct", type=float, default=0.03, help="Max option bid-ask spread pct (default: 0.03)")
    parser.add_argument("--entry-time", default="15:20", help="Daily scan start IST HH:MM (default: 15:20)")
    parser.add_argument("--entry-cutoff", default="15:28", help="Daily scan cutoff IST HH:MM (default: 15:28)")
    parser.add_argument("--poll", type=int, default=60, help="Poll interval seconds (default: 60)")
    parser.add_argument("--exclude", default="", help="Comma-separated symbols to exclude (e.g. ahead of earnings)")
    parser.add_argument("--refresh-universe", action="store_true", help="Force refresh Top-50 High-Beta universe and exit")
    parser.add_argument("--show-universe", action="store_true", help="Print cached Top-50 High-Beta universe and exit")
    parser.add_argument("--show-earnings", action="store_true", help="Fetch and print upcoming financial results dates for the cached universe and exit")
    parser.add_argument("--dry-run", action="store_true", help="Run signal scan without placing orders and exit")
    parser.add_argument("--once", action="store_true", help="Run single monitoring + scan iteration and exit (PAPER only)")
    parser.add_argument("--ignore-holidays", action="store_true", help="Bypass NSE holiday/session clock checks")
    parser.add_argument("--no-skip-event-days", dest="skip_event_days", action="store_false", default=True, help="Allow entry on NSE event days")
    parser.add_argument("--nifty-ema50-gate", dest="nifty_ema50_gate", action="store_true", default=True, help="Block new puts when NIFTY 50 <= 50-Day EMA (default: enabled)")
    parser.add_argument("--no-nifty-ema50-gate", dest="nifty_ema50_gate", action="store_false", help="Disable NIFTY 50 > EMA50 entry gate")
    parser.add_argument("--vix-spike-block", dest="vix_spike_block", action="store_true", default=True, help="Block new puts when India VIX > max or > ratio*5d-MA (default: enabled)")
    parser.add_argument("--no-vix-spike-block", dest="vix_spike_block", action="store_false", help="Disable India VIX spike entry block")
    parser.add_argument("--vix-max", type=float, default=20.0, help="Max India VIX level allowed for new entries (default: 20.0)")
    parser.add_argument("--vix-spike-ratio", type=float, default=1.15, help="Block entries if VIX > ratio * 5d MA (default: 1.15)")
    parser.add_argument("--check-earnings", dest="check_earnings", action="store_true", default=True, help="Automatically fetch results calendar and avoid/exit before results (default: enabled)")
    parser.add_argument("--no-check-earnings", dest="check_earnings", action="store_false", help="Disable automatic financial results guard")
    parser.add_argument("--earnings-avoid-days", type=int, default=5, help="Skip new entries when results are within N days (default: 5)")
    parser.add_argument("--earnings-exit-days", type=int, default=2, help="Force exit open short puts when results are within N days (default: 2)")
    parser.add_argument("--earnings-file", default="data/hb_earnings_calendar.json", help="Cached earnings calendar JSON path")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", default="data/hb_put_seller_state.json", help="Desk JSON state path")
    parser.add_argument("--universe-file", default="data/hb_top50_fno_universe.json", help="Universe JSON cache path")
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(args)
    if parsed.max_positions < 1:
        parser.error("--max-positions must be at least 1")
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1 second")
    if parsed.max_margin_l < 0:
        parser.error("--max-margin-l cannot be negative")
    if parsed.max_per_sector < 0:
        parser.error("--max-per-sector cannot be negative")
    if parsed.trail_lock_trigger > 0 and parsed.trail_lock_floor >= parsed.trail_lock_trigger:
        parser.error("--trail-lock-floor must be less than --trail-lock-trigger")

    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="hb_put_seller_desk.log")
    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: open NRML positions would remain unmonitored.")
        return 2

    cfg = load_config()
    kite = get_kite_client(config=None, check_market_hours=False, ignore_holidays=True)
    notifier = TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
    state_dir = Path(parsed.state_file).parent if parsed.state_file else Path("data")
    om = OrderManager(
        mode=mode,
        kite=kite if mode == "LIVE" else None,
        product="NRML",
        slice_state_file=state_dir / "hb_put_seller_sliced_orders.json",
    )
    excluded = tuple(s.strip().upper() for s in parsed.exclude.split(",") if s.strip())
    desk_cfg = HbPutSellerConfig(
        mode=mode,
        product="NRML",
        max_positions=parsed.max_positions,
        lots_per_stock=parsed.lots,
        top_beta_n=parsed.top_beta,
        min_beta=parsed.min_beta,
        otm_pct=parsed.otm_pct,
        tp_credit_pct=parsed.tp_pct,
        min_entry_dte=parsed.min_dte,
        exit_dte=parsed.exit_dte,
        min_credit_rs=parsed.min_credit,
        max_spread_pct=parsed.max_spread_pct,
        entry_time_ist=parsed.entry_time,
        entry_cutoff_ist=parsed.entry_cutoff,
        poll_interval_sec=parsed.poll,
        excluded_symbols=excluded,
        skip_event_days=parsed.skip_event_days,
        nifty_ema50_gate=parsed.nifty_ema50_gate,
        vix_spike_block=parsed.vix_spike_block,
        vix_max_level=parsed.vix_max,
        vix_spike_ratio=parsed.vix_spike_ratio,
        max_total_margin_rs=round(parsed.max_margin_l * 100_000.0, 2),
        max_per_sector=parsed.max_per_sector,
        trail_lock_trigger_pct=parsed.trail_lock_trigger,
        trail_lock_floor_pct=parsed.trail_lock_floor,
        check_earnings=parsed.check_earnings,
        earnings_avoid_days=parsed.earnings_avoid_days,
        earnings_exit_days=parsed.earnings_exit_days,
        earnings_file=parsed.earnings_file,
        ignore_holidays=parsed.ignore_holidays,
        state_file=parsed.state_file,
        universe_file=parsed.universe_file,
    )
    desk = HbPutSellerDesk(
        kite=kite,
        order_manager=om,
        config=desk_cfg,
        notifier=notifier,
        session_refresher=ensure_kite_session,
    )

    if parsed.show_universe:
        snap = desk.universe_manager.load_cached()
        if snap is None or not snap.stocks:
            print("No cached universe found. Run with --refresh-universe first.")
            return 1
        print(f"Updated: {snap.updated_at} | Count: {len(snap.stocks)}")
        for idx, s in enumerate(snap.stocks, 1):
            sec_tag = f" sector={s.sector}" if s.sector else ""
            print(f"{idx:02d}. {s.symbol:12s} beta={s.beta60:.2f} turn={s.avg_turnover_cr:.0f}Cr close={s.last_close:.1f} lot={s.lot_size}{sec_tag}")
        return 0

    if parsed.show_earnings:
        snap = desk.universe_manager.load_cached()
        syms = [s.symbol for s in snap.stocks] if snap and snap.stocks else []
        today_d = desk.now_fn().date()
        desk.earnings_manager.refresh_for_symbols(syms, today_d, force=True)
        print(f"Upcoming results within 45d from {today_d.isoformat()} (Universe: {len(syms)} stocks):")
        found = 0
        for sym in syms:
            ev = desk.earnings_manager.next_result_event(sym, today_d, horizon_days=45)
            if ev is not None:
                found += 1
                print(f"  {sym:12s} -> {ev.result_date.isoformat()} ({(ev.result_date - today_d).days:2d}d) [{ev.source}] {ev.purpose}")
        if found == 0:
            print("  No upcoming results dates found in the next 45 days.")
        return 0

    if parsed.refresh_universe:
        snap = desk.refresh_universe(force=True)
        logger.info("Universe refreshed: %d stocks.", len(snap.stocks))
        return 0

    if not Path(desk_cfg.state_file).exists():
        desk.save_state()

    if parsed.dry_run or parsed.once:
        res = desk.step(dry_run=parsed.dry_run, force_scan=True)
        logger.info("Single step complete [%s]: %s", mode, res)
        return 0

    logger.info(
        "Starting High-Beta Top %d %.0f%%-OTM Put Seller Desk (%s, max_pos=%d, max_sec=%d, max_margin=%.1fL, tp=%.0f%%, trail=%.0f%%->%.0f%%, nifty_ema50=%s, vix<=%.1f, poll=%ds)...",
        parsed.top_beta,
        parsed.otm_pct * 100.0,
        mode,
        parsed.max_positions,
        parsed.max_per_sector,
        parsed.max_margin_l,
        parsed.tp_pct * 100.0,
        parsed.trail_lock_trigger * 100.0,
        parsed.trail_lock_floor * 100.0,
        parsed.nifty_ema50_gate,
        parsed.vix_max,
        parsed.poll,
    )
    try:
        run_loop(desk=desk, mode=mode, poll_seconds=parsed.poll)
    except KeyboardInterrupt:
        logger.info("Shutdown requested; state saved at %s", desk_cfg.state_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
