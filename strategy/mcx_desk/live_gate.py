"""Go-live safety gates: verifies preflight, IV warm-up, paper trade count, and positive expectancy."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Optional, Tuple

from strategy.mcx_desk.config import McxDeskConfig
from strategy.mcx_desk.iv_store import IvStore


def check_live_gates(
    cfg: McxDeskConfig,
    preflight_path: Optional[str | Path] = None,
    details_csv: Optional[str | Path] = None,
    iv_store: Optional[IvStore] = None,
) -> Tuple[bool, List[str]]:
    failures: List[str] = []

    if not cfg.live_enabled:
        failures.append("LIVE_ENABLED: MCX_LIVE_ENABLED must be true in config/env")

    pf = Path(preflight_path or cfg.preflight_file)
    if not pf.exists():
        failures.append("PREFLIGHT_MISSING: data/mcx_preflight.json not found")
    else:
        try:
            data = json.loads(pf.read_text(encoding="utf-8"))
            if not data.get("static_ip_verified"):
                failures.append("PREFLIGHT_STATIC_IP: Static IP check not verified")
            if not data.get("test_order_verified"):
                failures.append("PREFLIGHT_TEST_ORDER: Far-from-market test order not verified")
        except Exception as e:
            failures.append(f"PREFLIGHT_INVALID: {e}")

    if iv_store is not None:
        for sym in cfg.watchlist:
            if not iv_store.is_warmed_up(sym):
                failures.append(f"IV_WARMUP_INCOMPLETE: {sym} has {iv_store.session_count(sym)}/{cfg.min_iv_history_sessions} sessions")

    d_csv = Path(details_csv or cfg.trade_details_file)
    if not d_csv.exists():
        failures.append("PAPER_TRADES_MISSING: No trade details CSV found")
    else:
        try:
            with open(d_csv, mode="r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if len(rows) < 50:
                failures.append(f"INSUFFICIENT_PAPER_TRADES: Found {len(rows)}/50 required closed paper trades")
            else:
                total_pnl = sum(float(r.get("realized_pnl_inr") or 0) for r in rows)
                if total_pnl <= 0:
                    failures.append(f"NEGATIVE_EXPECTANCY: Net PnL is {total_pnl:.2f} INR across paper trades")
        except Exception as e:
            failures.append(f"PAPER_TRADES_READ_ERROR: {e}")

    return len(failures) == 0, failures
