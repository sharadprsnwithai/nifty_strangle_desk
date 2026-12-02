"""CLI Runner for NIFTY 09:45 AM opening-range/ADX regime Classifier (Option 1).

Evaluates morning NIFTY price action (09:15-09:45 IST), indicators, India VIX,
and macro news using Gemini 3.5 Flash-Lite (with deterministic fallback).
Persists decision to data/nifty_regime.json and logs to data/nifty_regime_log.csv.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import load_config
from notifications.telegram import TelegramNotifier
from strategy.logger import setup_logging
from strategy.nifty_regime import (
    DEFAULT_LOG_FILE,
    DEFAULT_STATE_FILE,
    NiftyRegimeClassifier,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("strategy.nifty_regime.cli")
IST = ZoneInfo("Asia/Kolkata")


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="NIFTY 09:45 AM opening-range/ADX regime Classifier (Option 1 Router)"
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default=str(DEFAULT_STATE_FILE),
        help=f"Path to JSON state file (default: {DEFAULT_STATE_FILE})",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=str(DEFAULT_LOG_FILE),
        help=f"Path to audit CSV log file (default: {DEFAULT_LOG_FILE})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-evaluation even if decision already exists for today",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform evaluation without persisting state or sending notifications",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Suppress Telegram alerts",
    )
    parser.add_argument(
        "--headlines",
        nargs="*",
        default=[],
        help="Macro / financial headlines to include in LLM context",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=os.getenv("LOG_LEVEL", "INFO"),
    )
    return parser.parse_args(args)


def main(args=None) -> int:
    parsed = parse_args(args)
    setup_logging(log_level=parsed.log_level, log_filename="nifty_regime.log")

    state_path = Path(parsed.state_file)
    log_path = Path(parsed.log_file)
    now_dt = datetime.now(IST)

    # If --force is set and state file exists for today, delete or backup
    if parsed.force and state_path.exists():
        try:
            state_data = json.loads(state_path.read_text(encoding="utf-8"))
            ts = state_data.get("timestamp", "")
            if ts and datetime.fromisoformat(ts).date() == now_dt.date():
                logger.info("Force flag set: clearing existing regime state for today: %s", state_path)
                state_path.unlink()
        except Exception as e:
            logger.warning("Error inspecting state file for force flag: %s", e)

    config = load_config()
    notifier = None
    if not parsed.no_telegram and not parsed.dry_run:
        notifier = TelegramNotifier(
            bot_token=config.telegram_bot_token,
            chat_id=config.telegram_chat_id,
        )

    # Initialize Kite client
    kite = None
    try:
        from kite import get_kite_client
        kite = get_kite_client(config=None, check_market_hours=False, ignore_holidays=True)
    except Exception as e:
        logger.warning("Could not initialize Kite client (%s); classifier will attempt offline/fallback if no bars provided", e)

    classifier = NiftyRegimeClassifier(
        state_file=state_path,
        log_file=log_path,
        notifier=notifier,
        # Without this the classifier silently ignored GEMINI_MODEL and always used its
        # hardcoded default, so changing .env had no effect on the regime gate.
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    )

    logger.info("Executing NIFTY 09:45 AM Regime Classification (now: %s IST)...", now_dt.strftime("%Y-%m-%d %H:%M:%S"))

    try:
        decision = classifier.evaluate_0945(
            kite=kite,
            now_dt=now_dt,
            headlines=parsed.headlines,
        )

        emoji = "🚀" if decision.regime == "DIRECTIONAL" else ("📊" if decision.regime == "NON_DIRECTIONAL" else "🛡️")
        print("\n" + "=" * 60)
        print(f" {emoji} NIFTY 09:45 REGIME VERDICT: {decision.regime} ({decision.direction})")
        print("=" * 60)
        print(f" Source:      {decision.source}")
        print(f" Conviction:  {decision.conviction} (Confidence: {decision.confidence:.2f})")
        print(f" Primary:     {decision.primary_driver}")
        print(f" Rationale:   {decision.rationale}")
        print(f" Features:    Range={decision.features.get('range_pct', 0.0):.2f}% | India VIX={decision.features.get('india_vix', 0.0)} | ADX14={decision.features.get('adx14', 0.0)}")
        print(f" State File:  {state_path.resolve()}")
        print(f" Audit Log:   {log_path.resolve()}")
        print("=" * 60 + "\n")

        return 0
    except Exception as e:
        logger.exception("Failed to run NIFTY regime classifier: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
