"""Attribution, SkipReason, and MAE/MFE reporting from mcx_verdict_log.csv."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strategy.mcx_desk.config import load_config


def generate_report(verdict_csv: str | Path, details_csv: str | Path) -> dict:
    v_path = Path(verdict_csv)
    d_path = Path(details_csv)

    verdicts = []
    if v_path.exists():
        with open(v_path, encoding="utf-8") as f:
            verdicts = list(csv.DictReader(f))

    trades = []
    if d_path.exists():
        with open(d_path, encoding="utf-8") as f:
            trades = list(csv.DictReader(f))

    rejections: dict[str, int] = {}
    for v in verdicts:
        r = v.get("reason", "UNKNOWN")
        rejections[r] = rejections.get(r, 0) + 1

    total_pnl = sum(float(t.get("realized_pnl_inr") or 0) for t in trades)
    win_count = sum(1 for t in trades if float(t.get("realized_pnl_inr") or 0) > 0)
    win_rate = (win_count / len(trades) * 100.0) if trades else 0.0

    return {
        "verdict_evaluations": len(verdicts),
        "rejection_summary": rejections,
        "total_trades": len(trades),
        "win_rate_pct": round(win_rate, 2),
        "total_realized_pnl_inr": round(total_pnl, 2),
    }


def main() -> int:
    cfg = load_config()
    rep = generate_report(cfg.verdict_log_file, cfg.trade_details_file)
    print("=== MCX Desk Attribution Report ===")
    for k, v in rep.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
