"""Independent heartbeat monitor, latch, and kill-switch for the MCX desk."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, List, Optional

from strategy.mcx_desk.session import SessionInfo

logger = logging.getLogger("strategy.mcx_desk.watchdog")


def write_heartbeat(path: str | Path, now_ist: datetime, loop_name: str, open_positions: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    payload = {
        "timestamp": now_ist.isoformat(),
        "loop": loop_name,
        "open_positions": int(open_positions),
    }
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, p)


def is_killswitch_active(killswitch_path: str | Path) -> bool:
    return Path(killswitch_path).exists()


def _load_open_positions(state_path: str | Path) -> Optional[List[dict]]:
    """
    Positions the watchdog must protect.

    Returns [] when the state file is absent (nothing to protect) and None when the file
    exists but cannot be parsed. None is deliberately distinct from []: reading a corrupt
    file as "no positions" would silently leave live shorts unsupervised.
    """
    p = Path(state_path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        logger.critical("Watchdog could not parse state file %s: %s", p, e)
        return None
    if not isinstance(raw, dict):
        logger.critical("Watchdog state file %s is not a JSON object.", p)
        return None
    positions = raw.get("positions", [])
    if not isinstance(positions, list):
        logger.critical("Watchdog state file %s has a non-list 'positions' field.", p)
        return None
    return [pos for pos in positions if pos.get("status") in ("OPEN", "EXIT_FAILED")]


def run_watchdog_once(
    heartbeat_path: str | Path,
    state_path: str | Path,
    latch_path: str | Path,
    killswitch_path: str | Path,
    stale_seconds: int,
    flatten_fn: Callable[[List[dict]], Any],
    alert_fn: Callable[[str], Any],
    now_ist: datetime,
    session: SessionInfo,
) -> str:
    # Off-market: do not touch anything
    if not (session.open <= now_ist.time() <= session.close):
        return "OFF_MARKET"

    open_pos = _load_open_positions(state_path)
    if open_pos is None:
        alert_fn(
            f"CRITICAL: WATCHDOG CANNOT READ STATE FILE {state_path}. "
            "Open positions are UNSUPERVISED - operator action required."
        )
        return "STATE_UNREADABLE"
    if not open_pos:
        return "NO_OPEN_POSITIONS"

    lp = Path(latch_path)
    if lp.exists():
        return "LATCHED"

    hb = Path(heartbeat_path)
    stale = True
    if hb.exists():
        try:
            data = json.loads(hb.read_text(encoding="utf-8"))
            ts = datetime.fromisoformat(data["timestamp"])
            stale = (now_ist - ts).total_seconds() > stale_seconds
        except Exception:
            stale = True

    if not stale:
        return "HEALTHY"

    # Activate the killswitch BEFORE flattening so a waking desk cannot fight us.
    kp = Path(killswitch_path)
    kp.parent.mkdir(parents=True, exist_ok=True)
    kp.write_text(now_ist.isoformat(), encoding="utf-8")

    try:
        flatten_fn(open_pos)
    except Exception as e:
        # Do NOT write the latch here. The latch is checked before this block, so latching on
        # a failed flatten permanently disabled BOTH the watchdog and the desk, leaving the
        # position open with nothing able to close it. Keep the killswitch and retry next poll.
        alert_fn(f"CRITICAL: WATCHDOG FLATTEN FAILED: {e}. Retrying on the next poll.")
        return "FLATTEN_FAILED"

    # Latch only after the flatten is confirmed to have been executed without error.
    lp = Path(latch_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(now_ist.isoformat(), encoding="utf-8")
    alert_fn(f"WATCHDOG FLATTENED {len(open_pos)} MCX position(s) due to stale heartbeat.")
    return "FLATTENED"
