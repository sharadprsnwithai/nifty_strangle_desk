"""CLI runner for the Unified High-Beta Stock Seller Desk (Bull Short Puts + Bear NIFTY Call Spreads)."""
from __future__ import annotations

import argparse
from datetime import datetime
import logging
import os
from pathlib import Path
import sys
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from kite import get_kite_client
from kite.client import ensure_kite_session
from notifications.telegram import TelegramNotifier
from strategy.hb_stock_seller.desk import HbStockSellerDesk
from strategy.hb_stock_seller.models import HbStockSellerConfig
from strategy.logger import setup_logging
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logger = logging.getLogger("strategy.hb_stock_seller.cli")
_IST = ZoneInfo("Asia/Kolkata")


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for HB Stock Seller Desk."""
    parser = argparse.ArgumentParser(
        description="High-Beta Stock Seller Desk (Bull Short OTM Puts + Bear NIFTY Call Credit Spreads)"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")

    parser.add_argument("--product", default="NRML", choices=["NRML", "MIS"], help="Order product (default: NRML)")
    parser.add_argument("--max-positions", type=int, default=12, help="Max concurrent Bull Put stock positions (default: 12)")
    parser.add_argument("--lots", type=int, default=1, help="Lots per stock position (default: 1)")
    parser.add_argument("--top-beta", type=int, default=50, help="Top-N high-beta F&O stocks (default: 50)")
    parser.add_argument("--min-beta", type=float, default=1.10, help="Minimum OLS beta vs NIFTY (default: 1.10)")
    parser.add_argument("--otm-pct", type=float, default=0.05, help="Target OTM%% for short puts (default: 0.05)")
    parser.add_argument("--min-dte", type=int, default=7, help="Min trading DTE on short put entry (default: 7)")
    parser.add_argument("--exit-dte", type=int, default=2, help="Pre-expiry exit threshold DTE (default: 2)")
    parser.add_argument("--tp-pct", type=float, default=0.55, help="Put take-profit fraction of credit (default: 0.55)")
    parser.add_argument("--min-credit", type=float, default=1500.0, help="Min gross credit Rs per position (default: 1500)")
    parser.add_argument("--max-spread-pct", type=float, default=0.03, help="Max bid-ask spread pct (default: 0.03)")
    parser.add_argument("--min-oi", type=int, default=100, help="Min option Open Interest (default: 100)")
    parser.add_argument("--entry-time", default="15:20", help="Daily EOD entry scan IST HH:MM (default: 15:20)")
    parser.add_argument("--entry-cutoff", default="15:28", help="Daily entry window cutoff IST HH:MM (default: 15:28)")
    parser.add_argument("--poll", type=int, default=60, help="Poll interval seconds (default: 60)")
    parser.add_argument("--refresh-days", type=int, default=7, help="Universe refresh interval days (default: 7)")
    parser.add_argument("--exclude", default="", help="Comma-separated underlying symbols to exclude")
    parser.add_argument("--no-event-skip", action="store_true", help="Do not skip macro event days")

    parser.add_argument(
        "--nifty-ema50-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Block Bull Puts when NIFTY <= EMA50 (default: True)",
    )
    parser.add_argument(
        "--vix-spike-block",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Block Bull Puts on VIX > threshold or > ratio*MA5 (default: True)",
    )
    parser.add_argument("--vix-max", type=float, default=20.0, help="Bull VIX hard ceiling (default: 20.0)")
    parser.add_argument("--vix-spike-ratio", type=float, default=1.15, help="Bull VIX vs 5D MA spike ratio (default: 1.15)")

    parser.add_argument("--max-margin-l", type=float, default=17.0, help="Shared total NRML margin cap in Lakhs (default: 17.0)")
    parser.add_argument("--max-per-sector", type=int, default=3, help="Max concurrent puts per sector (default: 3)")
    parser.add_argument("--max-pos-notional-l", type=float, default=10.0, help="Max per-put notional in Lakhs (default: 10.0)")
    parser.add_argument("--prem-sl-mult", type=float, default=0.0, help="Intraday Put SL multiple of credit (0=off, else >1)")
    parser.add_argument("--trail-lock-trigger", type=float, default=0.40, help="Trail-lock peak profit trigger pct (0=off, default: 0.40)")
    parser.add_argument("--trail-lock-floor", type=float, default=0.15, help="Trail-lock floor profit pct (default: 0.15)")

    parser.add_argument(
        "--check-earnings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Avoid/pre-exit ahead of corporate results (default: True)",
    )
    parser.add_argument("--earnings-avoid-days", type=int, default=5, help="Days before earnings to block entry (default: 5)")
    parser.add_argument("--earnings-exit-days", type=int, default=2, help="Days before earnings to force exit (default: 2)")
    parser.add_argument("--earnings-file", default="data/hb_earnings_calendar.json", help="Earnings cache JSON path")

    # Bear-regime NIFTY Call Credit Spread counter-leg (default OFF for backwards safety)
    parser.add_argument("--enable-bear-spread", action="store_true", help="Enable Bear NIFTY Call Credit Spread leg when NIFTY < EMA50 & < EMA20")
    parser.add_argument("--bear-underlying", default="NIFTY", help="Bear spread index underlying (default: NIFTY)")
    parser.add_argument("--bear-short-otm-pct", type=float, default=0.03, help="Bear short CE OTM%% (default: 0.03)")
    parser.add_argument("--bear-long-otm-pct", type=float, default=0.07, help="Bear long hedge CE OTM%% (default: 0.07)")
    parser.add_argument("--bear-lots", type=int, default=12, help="Target lots for Bear Call Spread, auto-scaled inside shared margin (default: 12)")
    parser.add_argument("--bear-tp-pct", type=float, default=0.50, help="Bear spread take-profit fraction (default: 0.50)")
    parser.add_argument("--bear-sl-mult", type=float, default=2.2, help="Bear spread SL multiple of credit (default: 2.2)")
    parser.add_argument("--bear-min-dte", type=int, default=5, help="Min trading DTE for monthly Bear expiry (default: 5)")
    parser.add_argument("--bear-exit-dte", type=int, default=1, help="Pre-expiry exit DTE for Bear spread (default: 1)")
    parser.add_argument("--bear-vix-max", type=float, default=24.0, help="Max VIX for Bear Call Spread entry (default: 24.0)")
    parser.add_argument("--bear-vix-spike-ratio", type=float, default=1.15, help="Bear VIX vs 5D MA spike ratio (default: 1.15)")

    parser.add_argument("--ignore-holidays", action="store_true", help="Bypass NSE clock and holiday checks")
    parser.add_argument("--once", action="store_true", help="Execute a single cycle and exit (PAPER only)")
    parser.add_argument("--refresh-universe", action="store_true", help="Force refresh Top-50 High-Beta universe and exit")
    parser.add_argument("--state-file", default="data/hb_stock_seller_state.json", help="Desk JSON state path")
    parser.add_argument("--universe-file", default="data/hb_top50_fno_universe.json", help="Universe JSON path")
    parser.add_argument("--ledger-file", default="data/hb_stock_seller_ledger.csv", help="CSV trade ledger path")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", default=os.getenv("LOG_DIR", "logs"))
    return parser


def _validate_args(parser: argparse.ArgumentParser, parsed: argparse.Namespace) -> None:
    if parsed.max_positions < 1:
        parser.error("--max-positions must be >= 1")
    if parsed.lots < 1:
        parser.error("--lots must be >= 1")
    if parsed.poll < 1:
        parser.error("--poll must be >= 1")
    if parsed.max_per_sector < 0:
        parser.error("--max-per-sector cannot be negative")
    if parsed.max_pos_notional_l < 0:
        parser.error("--max-pos-notional-l cannot be negative")
    if parsed.prem_sl_mult < 0 or (0 < parsed.prem_sl_mult <= 1.0):
        parser.error("--prem-sl-mult must be 0 or > 1.0")
    if parsed.bear_lots < 1:
        parser.error("--bear-lots must be >= 1")
    if parsed.bear_short_otm_pct < 0 or parsed.bear_long_otm_pct <= parsed.bear_short_otm_pct:
        parser.error("--bear-long-otm-pct must exceed --bear-short-otm-pct")
    if parsed.bear_tp_pct <= 0 or parsed.bear_tp_pct >= 1.0:
        parser.error("--bear-tp-pct must be strictly between 0 and 1")
    if parsed.bear_sl_mult < 0 or (0 < parsed.bear_sl_mult <= 1.0):
        parser.error("--bear-sl-mult must be 0 or > 1.0")
    if parsed.bear_exit_dte < 0 or parsed.bear_min_dte < parsed.bear_exit_dte:
        parser.error("--bear-min-dte must be >= --bear-exit-dte >= 0")


def config_from_args(parsed: argparse.Namespace) -> HbStockSellerConfig:
    """Build an `HbStockSellerConfig` from parsed CLI arguments."""
    mode = "LIVE" if parsed.live else "PAPER"
    excl = tuple(s.strip().upper() for s in str(parsed.exclude or "").split(",") if s.strip())
    return HbStockSellerConfig(
        mode=mode,
        product=str(parsed.product).upper(),
        max_positions=parsed.max_positions,
        lots_per_stock=parsed.lots,
        top_beta_n=parsed.top_beta,
        min_beta=parsed.min_beta,
        otm_pct=parsed.otm_pct,
        min_entry_dte=parsed.min_dte,
        exit_dte=parsed.exit_dte,
        tp_credit_pct=parsed.tp_pct,
        min_credit_rs=parsed.min_credit,
        max_spread_pct=parsed.max_spread_pct,
        min_oi=parsed.min_oi,
        entry_time_ist=parsed.entry_time,
        entry_cutoff_ist=parsed.entry_cutoff,
        poll_interval_sec=parsed.poll,
        universe_refresh_days=parsed.refresh_days,
        excluded_symbols=excl,
        skip_event_days=not parsed.no_event_skip,
        nifty_ema50_gate=parsed.nifty_ema50_gate,
        vix_spike_block=parsed.vix_spike_block,
        vix_max_level=parsed.vix_max,
        vix_spike_ratio=parsed.vix_spike_ratio,
        max_total_margin_rs=round(parsed.max_margin_l * 100000.0, 2),
        max_per_sector=parsed.max_per_sector,
        max_pos_notional_rs=round(parsed.max_pos_notional_l * 100000.0, 2),
        prem_sl_mult=parsed.prem_sl_mult,
        trail_lock_trigger_pct=parsed.trail_lock_trigger,
        trail_lock_floor_pct=parsed.trail_lock_floor,
        check_earnings=parsed.check_earnings,
        earnings_avoid_days=parsed.earnings_avoid_days,
        earnings_exit_days=parsed.earnings_exit_days,
        earnings_file=parsed.earnings_file,
        bear_spread_enabled=parsed.enable_bear_spread,
        bear_underlying=str(parsed.bear_underlying).upper(),
        bear_short_otm_pct=parsed.bear_short_otm_pct,
        bear_long_otm_pct=parsed.bear_long_otm_pct,
        bear_lots=parsed.bear_lots,
        bear_tp_pct=parsed.bear_tp_pct,
        bear_sl_mult=parsed.bear_sl_mult,
        bear_min_entry_dte=parsed.bear_min_dte,
        bear_exit_dte=parsed.bear_exit_dte,
        bear_vix_max_level=parsed.bear_vix_max,
        bear_vix_spike_ratio=parsed.bear_vix_spike_ratio,
        ignore_holidays=parsed.ignore_holidays,
        state_file=parsed.state_file,
        universe_file=parsed.universe_file,
        ledger_file=parsed.ledger_file,
    )


def main(args: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for HB Stock Seller Desk."""
    parser = build_parser()
    parsed = parser.parse_args(args)
    _validate_args(parser, parsed)

    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="hb_stock_seller_desk.log")
    desk_cfg = config_from_args(parsed)
    if parsed.once and desk_cfg.mode == "LIVE":
        logger.error("Refusing --once with --live: open NRML positions would remain unmonitored.")
        return 2

    cfg = load_config()
    kite = get_kite_client(
        config=None,
        check_market_hours=not bool(parsed.refresh_universe or desk_cfg.ignore_holidays),
        ignore_holidays=desk_cfg.ignore_holidays,
    )
    notifier = TelegramNotifier(bot_token=cfg.telegram_bot_token, chat_id=cfg.telegram_chat_id)
    slice_dir = Path(desk_cfg.state_file).parent if desk_cfg.state_file else Path("data")
    om = OrderManager(
        mode=desk_cfg.mode,
        kite=kite if desk_cfg.mode == "LIVE" else None,
        product=desk_cfg.product,
        slice_state_file=slice_dir / "hb_stock_seller_sliced_orders.json",
    )
    desk = HbStockSellerDesk(
        config=desk_cfg,
        kite=kite,
        order_manager=om,
        notifier=notifier,
        session_refresher=lambda client: ensure_kite_session(client, force_login=False),
    )

    if parsed.refresh_universe:
        today_d = datetime.now(_IST).date()
        snap = desk.universe_manager.refresh(today_d)
        logger.info("Universe refreshed (%d stocks) -> %s", len(snap.stocks), desk_cfg.universe_file)
        return 0

    if parsed.once:
        desk.run_once()
        return 0

    logger.info(
        "Starting HB Stock Seller Desk (%s | Bull max=%d | BearSpread=%s | MaxMargin=%.1fL | poll=%ds)...",
        desk_cfg.mode,
        desk_cfg.max_positions,
        desk_cfg.bear_spread_enabled,
        desk_cfg.max_total_margin_rs / 100000.0,
        desk_cfg.poll_interval_sec,
    )
    try:
        desk.run_forever()
    except KeyboardInterrupt:
        logger.info("Shutdown requested; state saved at %s", desk_cfg.state_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
