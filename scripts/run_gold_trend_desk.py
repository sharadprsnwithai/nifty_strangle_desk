"""CLI runner for MCX Gold Mini (GOLDM) Trend-Following Credit Spread Desk."""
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
from strategy.gold_trend_desk import GoldTrendDesk
from strategy.logger import setup_logging
from strategy.order_manager import OrderManager

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("strategy.gold_trend.cli")


def _parse_hhmm(val: str) -> time:
    h, m = map(int, val.split(":"))
    return time(h, m)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MCX Gold Mini (GOLDM) Trend-Following OTM Credit Spread Swing Desk"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Execute real LIVE orders via Kite Connect")
    mode_group.add_argument("--paper", action="store_true", help="Run simulated PAPER trading (default)")
    parser.add_argument("--lots", type=int, default=1, help="Number of GOLDM lots (1 lot = 100g, default: 1)")
    parser.add_argument("--product", choices=["NRML", "MIS"], default="NRML", help="Order product (default: NRML for multi-day swing)")
    parser.add_argument("--otm-atr-mult", type=float, default=1.25, help="Short strike OTM distance in daily ATR(14) (default: 1.25)")
    parser.add_argument("--wing-width", type=int, default=1500, help="Protective wing width in Rs/10g (default: 1500)")
    parser.add_argument("--min-dte", type=int, default=10, help="Minimum DTE to enter a new spread (default: 10)")
    parser.add_argument("--max-dte", type=int, default=25, help="Maximum DTE to enter a new spread (default: 25)")
    parser.add_argument("--force-exit-dte", type=int, default=3, help="Mandatory exit DTE to prevent MCX devolvement (default: 3)")
    parser.add_argument("--max-hold-days", type=int, default=10, help="Maximum trading days to hold a spread (default: 10)")
    parser.add_argument("--tp-fraction", type=float, default=0.50, help="Take-profit fraction of initial credit (default: 0.50)")
    parser.add_argument("--sl-multiple", type=float, default=1.00, help="Stop-loss multiple of initial credit (default: 1.00)")
    parser.add_argument("--ema-exit", dest="ema_exit", action="store_true", default=True, help="Exit if daily Close breaks EMA20 against spread direction (default: True)")
    parser.add_argument("--no-ema-exit", dest="ema_exit", action="store_false", help="Disable daily EMA20 trend-break exit")
    parser.add_argument("--ema-exit-time", type=str, default="22:15", help="Daily IST time to evaluate EMA20 trend-break exit (default: 22:15)")
    parser.add_argument("--min-credit-pts", type=float, default=20.0, help="Minimum net credit in Rs/10g required to enter (default: 20.0)")
    parser.add_argument("--max-bid-ask-spread", type=float, default=150.0, help="Max allowed bid-ask spread in Rs/10g (0 = disabled, default: 150.0)")
    parser.add_argument("--entry-start", type=str, default="18:30", help="Liquid entry window start IST HH:MM (default: 18:30)")
    parser.add_argument("--entry-end", type=str, default="22:30", help="Liquid entry window end IST HH:MM (default: 22:30)")
    parser.add_argument("--mcx-close", type=str, default="23:30", help="MCX close time IST HH:MM (23:30 summer / 23:55 winter)")
    parser.add_argument("--cooldown-days", type=int, default=1, help="Minimum calendar days after close before re-entry (default: 1)")
    parser.add_argument("--order-type", choices=["LIMIT", "MARKET"], default="LIMIT")
    parser.add_argument("--limit-buffer-pct", type=float, default=0.05)
    parser.add_argument("--min-buffer-rs", type=float, default=5.0)
    parser.add_argument("--poll", type=int, default=15, help="Poll interval seconds (default: 15)")
    parser.add_argument("--ignore-holidays", action="store_true")
    parser.add_argument("--once", action="store_true", help="Run a single step and exit")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=os.getenv("LOG_LEVEL", "INFO"))
    parser.add_argument("--log-dir", type=str, default=os.getenv("LOG_DIR", "logs"))
    parser.add_argument("--state-file", type=str, default=None)
    return parser


def main(args=None) -> int:
    parsed = build_parser().parse_args(args)
    setup_logging(log_dir=parsed.log_dir, log_level=parsed.log_level, log_filename="gold_trend_desk.log")

    mode = "LIVE" if parsed.live else "PAPER"
    if parsed.once and mode == "LIVE":
        logger.error("Refusing --once with --live: a multi-day spread cannot be left unmanaged. Use --paper or run without --once.")
        return 2

    config = load_config()
    # MCX trades until 23:30/23:55 IST; disable NSE-only check_market_hours inside get_kite_client.
    kite = get_kite_client(
        config=None,
        check_market_hours=False,
        ignore_holidays=parsed.ignore_holidays,
    )
    notifier = TelegramNotifier(bot_token=config.telegram_bot_token, chat_id=config.telegram_chat_id)
    om = OrderManager(mode=mode, kite=kite if mode == "LIVE" else None, product=parsed.product)

    desk = GoldTrendDesk(
        order_manager=om,
        state_file=Path(parsed.state_file) if parsed.state_file else None,
        notifier=notifier,
    )

    step_kwargs = dict(
        lots=parsed.lots,
        otm_atr_mult=parsed.otm_atr_mult,
        wing_width=parsed.wing_width,
        min_dte=parsed.min_dte,
        max_dte=parsed.max_dte,
        force_exit_dte=parsed.force_exit_dte,
        max_hold_days=parsed.max_hold_days,
        tp_fraction=parsed.tp_fraction,
        sl_multiple=parsed.sl_multiple,
        use_ema_exit=parsed.ema_exit,
        ema_exit_time=_parse_hhmm(parsed.ema_exit_time),
        min_credit_pts=parsed.min_credit_pts,
        max_bid_ask_spread=parsed.max_bid_ask_spread,
        entry_start_time=_parse_hhmm(parsed.entry_start),
        entry_end_time=_parse_hhmm(parsed.entry_end),
        order_type=parsed.order_type,
        limit_buffer_pct=parsed.limit_buffer_pct,
        min_buffer_rs=parsed.min_buffer_rs,
        product=parsed.product,
        cooldown_days=parsed.cooldown_days,
    )

    logger.info(
        "Initialized GOLDM Trend Credit Spread Desk [%s] | lots=%d product=%s ATRx=%.2f wing=%d TP=%.0f%% SL=%.2fx DTE=[%d,%d] exitDTE<=%d maxHold=%dd state=%s",
        mode, parsed.lots, parsed.product, parsed.otm_atr_mult, parsed.wing_width,
        parsed.tp_fraction * 100, parsed.sl_multiple, parsed.min_dte, parsed.max_dte,
        parsed.force_exit_dte, parsed.max_hold_days, desk.state_file,
    )

    if parsed.once:
        instruments = kite.instruments("MCX")
        desk.step(kite=kite, instruments=instruments, now_dt=datetime.now(), **step_kwargs)
        return 0

    desk.run_loop(
        kite=kite,
        poll_seconds=parsed.poll,
        ignore_holidays=parsed.ignore_holidays,
        mcx_close_time=parsed.mcx_close,
        **step_kwargs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
