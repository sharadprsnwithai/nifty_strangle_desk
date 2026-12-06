"""CLI & production daemon entrypoint for Stage A PREDICT_ONLY Kronos forecasts (NSE + MCX)."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import load_config  # noqa: E402
from kite.client import ensure_kite_session  # noqa: E402
from ml.kronos_intraday.contracts import SESSION_SPECS  # noqa: E402
from ml.kronos_intraday.live_runner import (  # noqa: E402
    LiveRunConfig,
    next_daemon_runs,
    run_live_forecast_session,
)
from ml.kronos_intraday.session_clock import resolve_session_window  # noqa: E402
from notifications.telegram import TelegramNotifier  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("scripts.run_kronos_forecast")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parses CLI options for one-shot or daemon Stage A PREDICT_ONLY forecast runs."""
    parser = argparse.ArgumentParser(description="Run Stage A Kronos intraday forecast (PREDICT_ONLY).")
    parser.add_argument("--session", choices=sorted(SESSION_SPECS.keys()), help="Single session to run.")
    parser.add_argument(
        "--sessions",
        nargs="+",
        choices=sorted(SESSION_SPECS.keys()),
        default=["NSE", "MCX_DAY", "MCX_EVE"],
        help="Sessions managed in --daemon mode.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-id", default="NeoQuasar/Kronos-small")
    parser.add_argument("--tokenizer-id", default="NeoQuasar/Kronos-Tokenizer-base")
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--engine", choices=["auto", "kronos", "har"], default="auto")
    parser.add_argument("--notify", action="store_true", help="Send Telegram forecast digest.")
    parser.add_argument("--daemon", action="store_true", help="Run continuously across NSE/MCX IST windows.")
    parser.add_argument(
        "--check-window",
        "--dry-run",
        action="store_true",
        help="Print resolved IST/DST session window and exit.",
    )
    args = parser.parse_args(argv)
    if not args.daemon and not args.session:
        parser.error("--session is required unless --daemon is set.")
    return args


def _run_session(args: argparse.Namespace, sess: str, kite: object, notifier: Optional[TelegramNotifier]) -> None:
    cfg = LiveRunConfig(
        session=sess,
        output_dir=args.output_dir,
        model_id=args.model_id,
        tokenizer_id=args.tokenizer_id,
        sample_count=args.sample_count,
        engine=args.engine,
        notify=args.notify,
    )
    snap = run_live_forecast_session(config=cfg, kite=kite, notifier=notifier)  # type: ignore[arg-type]
    logger.info("Completed %s forecast (%s): %d symbols -> %s", sess, snap.active_model, len(snap.forecasts), args.output_dir)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Runs one-shot or continuous daemon Stage A forecasting."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    now_ist = datetime.now(IST)

    if args.check_window:
        target_sessions = [args.session] if args.session else args.sessions
        for sess in target_sessions:
            window = resolve_session_window(sess, now_ist.date())
            out_file = args.output_dir / f"kronos_forecast_{sess.lower()}.json"
            logger.info(
                "Resolved %s window for %s: trigger=%s square_off=%s pred_len=%d -> %s",
                window.session,
                window.trade_date.isoformat(),
                window.trigger_ist.isoformat(),
                window.square_off_ist.isoformat(),
                window.pred_len,
                out_file,
            )
        return 0

    cfg = load_config()
    notifier = TelegramNotifier(cfg.telegram_bot_token, cfg.telegram_chat_id) if args.notify else None
    kite = ensure_kite_session()

    if not args.daemon:
        _run_session(args, args.session, kite, notifier)
        return 0

    logger.info("Starting Kronos Stage A Forecast Daemon for sessions=%s (engine=%s)", args.sessions, args.engine)
    while True:
        now_ist = datetime.now(IST)
        trigger_dt, due_sessions = next_daemon_runs(now_ist, args.sessions)
        wait_secs = max(0.0, (trigger_dt - now_ist).total_seconds())
        logger.info("Next trigger at %s IST for %s (sleeping %.1f min)...", trigger_dt.isoformat(), due_sessions, wait_secs / 60.0)
        time.sleep(wait_secs)
        kite = ensure_kite_session(kite)
        for sess in due_sessions:
            try:
                _run_session(args, sess, kite, notifier)
            except Exception as exc:
                logger.exception("Forecast run failed for %s: %s", sess, exc)


if __name__ == "__main__":
    raise SystemExit(main())
