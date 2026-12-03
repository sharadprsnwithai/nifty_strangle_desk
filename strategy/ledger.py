"""Persistent CSV trade ledger shared across trading desks."""
import csv
import json
from datetime import datetime
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from kite.client import interprocess_file_lock

logger = logging.getLogger("strategy.ledger")

DEFAULT_LEDGER_FILE = Path(__file__).resolve().parent.parent / "data" / "trade_ledger.csv"

LEDGER_COLUMNS = [
    "date",
    "desk",
    "mode",
    "direction",
    "instrument",
    "lots",
    "quantity",
    "entry_time",
    "exit_time",
    "entry_price",
    "exit_price",
    "why_taken",
    "exit_reason",
    "realized_pnl",
]


def append_trade_ledger(
    row: Dict[str, Any],
    ledger_path: Optional[Path] = None,
) -> Path:
    """Append one completed trade row to the persistent CSV ledger."""
    path = Path(ledger_path) if ledger_path is not None else DEFAULT_LEDGER_FILE
    lock_path = path.with_name(f".{path.name}.lock")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized = {col: row.get(col, "") for col in LEDGER_COLUMNS}
        with interprocess_file_lock(
            lock_path,
            timeout_seconds=15.0,
            poll_seconds=0.05,
            stale_seconds=10.0,
        ):
            write_header = not path.exists() or path.stat().st_size == 0
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
                if write_header:
                    writer.writeheader()
                writer.writerow(normalized)
        logger.info(
            "Ledger recorded [%s | %s]: %s | P&L: Rs %s",
            normalized["desk"],
            normalized["date"],
            normalized["exit_reason"],
            normalized["realized_pnl"],
        )
    except (OSError, TimeoutError, csv.Error, TypeError, ValueError) as e:
        logger.warning("Failed to write trade ledger entry to %s: %s", path, e)
    return path


def observe_premium(leg: dict, price: float) -> None:
    """Track sampled premiums, anchored at the entry fill."""
    if price > 0:
        entry = float(leg.get("entry_price") or price)
        leg["observed_high"] = max(float(leg.get("observed_high", entry)), price)
        leg["observed_low"] = min(float(leg.get("observed_low", entry)), price)


def record_exit_diagnostic(directory: Path, row: dict) -> None:
    """Append exit evidence independently of the existing trade-ledger schema."""
    diag_path = directory / "stop_diagnostics.jsonl"
    lock_path = directory / ".stop_diagnostics.jsonl.lock"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"recorded_at": datetime.now().astimezone().isoformat(), **row}) + "\n"
        with interprocess_file_lock(
            lock_path,
            timeout_seconds=15.0,
            poll_seconds=0.05,
            stale_seconds=10.0,
        ):
            with diag_path.open("a", encoding="utf-8") as stream:
                stream.write(payload)
    except (OSError, TimeoutError, TypeError, ValueError):
        logger.exception("Failed to record exit diagnostics in %s", directory)
