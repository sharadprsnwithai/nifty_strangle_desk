"""CLI entrypoint for Stage A PREDICT_ONLY Kronos intraday forecasts (NSE + MCX)."""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.kronos_intraday.contracts import SESSION_SPECS  # noqa: E402
from ml.kronos_intraday.session_clock import resolve_session_window  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("scripts.run_kronos_forecast")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses CLI options for the Stage A PREDICT_ONLY forecast runner."""
    parser = argparse.ArgumentParser(
        description="Run Stage A Kronos intraday forecast (PREDICT_ONLY)."
    )
    parser.add_argument(
        "--session", choices=sorted(SESSION_SPECS.keys()), required=True
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-id", default="NeoQuasar/Kronos-small")
    parser.add_argument("--tokenizer-id", default="NeoQuasar/Kronos-Tokenizer-base")
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument(
        "--check-window",
        "--dry-run",
        action="store_true",
        help="Print resolved IST/DST session window and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Resolves the session schedule and exits cleanly in --check-window mode."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    now_ist = datetime.now(IST)
    window = resolve_session_window(args.session, now_ist.date())
    out_file = args.output_dir / f"kronos_forecast_{args.session.lower()}.json"
    logger.info(
        "Resolved %s window for %s: trigger=%s square_off=%s pred_len=%d -> %s",
        window.session,
        window.trade_date.isoformat(),
        window.trigger_ist.isoformat(),
        window.square_off_ist.isoformat(),
        window.pred_len,
        out_file,
    )
    if args.check_window:
        return 0
    raise SystemExit(
        "Live Kite + GPU Kronos wiring ready once [ml] extras "
        "(`torch`, `shiyu-coder/Kronos`) and pre-market historical cache are "
        "provisioned. Pass --check-window to verify schedule."
    )


if __name__ == "__main__":
    raise SystemExit(main())
