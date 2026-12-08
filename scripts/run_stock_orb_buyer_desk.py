"""CLI runner for the High-Beta F&O Stock 09:20-09:30 ORB 4-ITM Option Buying Desk."""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from kite import get_kite_client
from notifications.telegram import TelegramNotifier
from stock_orb_buyer_desk import HighBetaScreener, StockOrbBuyerDesk, StockOrbConfig, UniverseSnapshot
from strategy.logger import setup_logging
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore

if isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except OSError:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("stock_orb_buyer_desk.cli")

DEFAULT_UNIVERSE_PATH = "data/high_beta_fno_stocks.json"


def _parse_hhmm(val: str) -> time:
    try:
        return time.fromisoformat(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("time must use HH:MM format") from exc


def format_universe_table(snapshot: UniverseSnapshot) -> str:
    """Format a persisted or freshly screened UniverseSnapshot as a plain-text CLI table."""
    header = (
        f"High-Beta F&O Stock Universe | Updated: {snapshot.updated_at or 'N/A'} | "
        f"Benchmark: {snapshot.benchmark} | Lookback: {snapshot.lookback_days}d | "
        f"Min Turnover: Rs {snapshot.min_turnover_cr:,.1f} Cr | Count: {len(snapshot.stocks)}/{snapshot.top_n}"
    )
    rows = [
        [
            idx,
            entry.symbol,
            f"{entry.beta:.2f}",
            f"{entry.avg_turnover_cr:,.2f}",
            f"{entry.last_close:,.2f}",
            entry.lot_size,
            entry.nse_token if entry.nse_token is not None else "-",
        ]
        for idx, entry in enumerate(snapshot.stocks, start=1)
    ]
    table = tabulate(
        rows,
        headers=["#", "Symbol", "Beta", "Avg Turnover (Cr)", "Last Close", "Lot Size", "NSE Token"],
        tablefmt="github",
    )
    return f"{header}\n\n{table}"


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI ArgumentParser for the Stock ORB 4-ITM Option Buyer Desk."""
    parser = argparse.ArgumentParser(
        description="High-Beta F&O Stock 09:20-09:30 ORB 4-ITM Option Buying Desk"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")

    parser.add_argument("--lots", type=int, default=1, help="Number of lots per stock (default: 1)")
    parser.add_argument("--max-concurrent", type=int, default=5, help="Max concurrent open stock positions (default: 5)")
    parser.add_argument("--target-pct", type=float, default=0.50, help="Option premium profit target fraction (default: 0.50)")
    parser.add_argument("--sl-pct", type=float, default=0.10, help="Option premium stop-loss fraction (default: 0.10)")

    parser.add_argument("--top-n", type=int, default=20, help="Top-N high-beta F&O stocks in universe (default: 20)")
    parser.add_argument("--min-turnover-cr", type=float, default=100.0, help="Minimum 20d avg cash turnover in Cr (default: 100.0)")
    parser.add_argument("--beta-lookback", type=int, default=60, help="Trailing daily sessions for OLS beta vs NIFTY 50 (default: 60)")
    parser.add_argument("--universe-file", type=str, default=DEFAULT_UNIVERSE_PATH, help="Path to persisted universe JSON")
    parser.add_argument("--universe-max-age-days", type=int, default=7, help="Auto-refresh universe older than N days (default: 7)")

    universe_cmd_group = parser.add_mutually_exclusive_group()
    universe_cmd_group.add_argument("--refresh-universe", action="store_true", help="Force-refresh F&O high-beta universe and exit")
    universe_cmd_group.add_argument("--show-universe", action="store_true", help="Display persisted F&O universe table and exit")

    parser.add_argument("--skip-0-1-dte", action="store_true", help="Skip 0/1-DTE monthly expiries and roll to next month")
    parser.add_argument("--max-loss", type=float, default=0.0, help="Portfolio daily max loss cap in Rs (0 = disabled)")
    parser.add_argument("--entry-cutoff", type=str, default="15:00", help="Latest new entry time IST HH:MM (default: 15:00)")
    parser.add_argument("--exit-time", type=str, default="15:10", help="Mandatory EOD square-off IST HH:MM (default: 15:10)")
    parser.add_argument("--no-trend-filters", action="store_true", help="Disable intraday TWAP and EMA(9/21) alignment")
    parser.add_argument("--min-adx", type=float, default=20.0, help="Minimum 5m ADX(14) required (0 = disabled, default: 20.0)")
    parser.add_argument("--no-rsi-filter", action="store_true", help="Disable MTF RSI(5m/15m) alignment")
    parser.add_argument("--candle-buffer", type=int, default=5, help="Seconds buffer after 5m candle close (default: 5)")

    parser.add_argument("--order-type", choices=["LIMIT", "MARKET"], default="LIMIT")
    parser.add_argument("--limit-buffer-pct", type=float, default=0.05)
    parser.add_argument("--product", choices=["MIS", "NRML"], default="MIS")
    parser.add_argument("--poll", type=int, default=5, help="Poll interval seconds (default: 5)")
    parser.add_argument("--skip-event-days", dest="skip_event_days", action="store_true", default=True)
    parser.add_argument("--no-skip-event-days", dest="skip_event_days", action="store_false")
    parser.add_argument("--ignore-holidays", action="store_true")
    parser.add_argument("--once", action="store_true", help="Run a single step and exit (PAPER only)")
    parser.add_argument("--state-file", type=str, default=None)
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", type=str, default=os.getenv("LOG_DIR", "logs"))
    return parser


def _validate_args(parser: argparse.ArgumentParser, parsed: argparse.Namespace) -> Tuple[time, time]:
    if parsed.lots < 1:
        parser.error("--lots must be at least 1")
    if parsed.max_concurrent < 1:
        parser.error("--max-concurrent must be at least 1")
    if parsed.target_pct <= 0.0:
        parser.error("--target-pct must be greater than 0")
    if not (0.0 < parsed.sl_pct < 1.0):
        parser.error("--sl-pct must satisfy 0 < sl_pct < 1")
    if parsed.top_n < 1:
        parser.error("--top-n must be at least 1")
    if parsed.min_turnover_cr < 0.0:
        parser.error("--min-turnover-cr must be >= 0")
    if parsed.beta_lookback < 10:
        parser.error("--beta-lookback must be at least 10")
    if parsed.universe_max_age_days < 0:
        parser.error("--universe-max-age-days must be >= 0")
    if parsed.poll < 1:
        parser.error("--poll must be at least 1 second")
    if parsed.candle_buffer < 0:
        parser.error("--candle-buffer must be >= 0")
    if parsed.limit_buffer_pct < 0.0:
        parser.error("--limit-buffer-pct must be >= 0")
    try:
        entry_cutoff_time = _parse_hhmm(parsed.entry_cutoff)
        exit_cutoff_time = _parse_hhmm(parsed.exit_time)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    return entry_cutoff_time, exit_cutoff_time


def _build_orb_config(
    parsed: argparse.Namespace,
    entry_cutoff_time: time,
    exit_cutoff_time: time,
) -> StockOrbConfig:
    return StockOrbConfig(
        lots=parsed.lots,
        max_concurrent=parsed.max_concurrent,
        target_pct=parsed.target_pct,
        sl_pct=parsed.sl_pct,
        skip_0_1_dte=parsed.skip_0_1_dte,
        max_loss_rs=parsed.max_loss,
        entry_cutoff_time=entry_cutoff_time,
        exit_cutoff_time=exit_cutoff_time,
        use_trend_filters=not parsed.no_trend_filters,
        min_adx=parsed.min_adx,
        use_rsi_filter=not parsed.no_rsi_filter,
        order_type=parsed.order_type,
        limit_buffer_pct=parsed.limit_buffer_pct,
        candle_buffer_sec=parsed.candle_buffer,
        skip_event_days=parsed.skip_event_days,
        top_n=parsed.top_n,
        min_turnover_cr=parsed.min_turnover_cr,
        beta_lookback_days=parsed.beta_lookback,
        universe_max_age_days=parsed.universe_max_age_days,
    )


def _handle_show_universe(universe_path: Path) -> int:
    if not universe_path.exists():
        msg = f"Universe file not found at {universe_path}. Run with --refresh-universe to generate it."
        logger.error(msg)
        print(msg)
        return 1

    raw = JsonStateStore(universe_path).load()
    if not isinstance(raw, dict):
        msg = f"Failed to load valid universe JSON from {universe_path}."
        logger.error(msg)
        print(msg)
        return 1

    try:
        snapshot = UniverseSnapshot.from_dict(raw)
    except (TypeError, ValueError, KeyError) as exc:
        msg = f"Invalid universe schema in {universe_path}: {exc}"
        logger.error(msg)
        print(msg)
        return 1

    if not snapshot.stocks:
        msg = f"Universe at {universe_path} contains no stocks. Run with --refresh-universe first."
        logger.error(msg)
        print(msg)
        return 1

    print(format_universe_table(snapshot))
    return 0


def _handle_refresh_universe(orb_config: StockOrbConfig, universe_path: Path) -> int:
    kite = get_kite_client(
        config=None,
        check_market_hours=False,
        ignore_holidays=True,
    )
    screener = HighBetaScreener(config=orb_config, universe_file=universe_path)
    snapshot = screener.refresh(kite)
    print(format_universe_table(snapshot))
    return 0


def main(args: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for the Stock ORB 4-ITM Option Buyer Desk."""
    parser = build_parser()
    parsed = parser.parse_args(args)
    entry_cutoff_time, exit_cutoff_time = _validate_args(parser, parsed)

    setup_logging(
        log_dir=parsed.log_dir,
        log_level=parsed.log_level,
        log_filename="stock_orb_buyer_desk.log",
    )

    universe_path = Path(parsed.universe_file)
    if parsed.show_universe:
        return _handle_show_universe(universe_path)

    orb_config = _build_orb_config(parsed, entry_cutoff_time, exit_cutoff_time)
    if parsed.refresh_universe:
        return _handle_refresh_universe(orb_config, universe_path)

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: open positions would be left unmanaged.")
        return 2

    app_config = load_config()
    kite = get_kite_client(
        config=None,
        check_market_hours=True,
        ignore_holidays=parsed.ignore_holidays,
    )
    notifier = TelegramNotifier(
        bot_token=app_config.telegram_bot_token,
        chat_id=app_config.telegram_chat_id,
    )
    om = OrderManager(
        mode=mode,
        kite=kite if mode == "LIVE" else None,
        product=parsed.product,
    )
    screener = HighBetaScreener(config=orb_config, universe_file=universe_path)
    desk = StockOrbBuyerDesk(
        order_manager=om,
        config=orb_config,
        screener=screener,
        universe_file=universe_path,
        state_file=Path(parsed.state_file) if parsed.state_file else None,
        notifier=notifier,
    )

    step_kwargs: Dict[str, Any] = {
        "lots": orb_config.lots,
        "max_concurrent": orb_config.max_concurrent,
        "target_pct": orb_config.target_pct,
        "sl_pct": orb_config.sl_pct,
        "skip_0_1_dte": orb_config.skip_0_1_dte,
        "max_loss_rs": orb_config.max_loss_rs,
        "entry_cutoff_time": orb_config.entry_cutoff_time,
        "exit_cutoff_time": orb_config.exit_cutoff_time,
        "use_trend_filters": orb_config.use_trend_filters,
        "min_adx": orb_config.min_adx,
        "use_rsi_filter": orb_config.use_rsi_filter,
        "order_type": orb_config.order_type,
        "limit_buffer_pct": orb_config.limit_buffer_pct,
        "candle_buffer_sec": orb_config.candle_buffer_sec,
        "skip_event_days": orb_config.skip_event_days,
    }

    if parsed.once:
        instruments = kite.instruments("NFO")
        status = desk.step(kite, instruments=instruments, now_dt=datetime.now(), **step_kwargs)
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
