"""Atomic JSON persistence helpers for Stage A forecast snapshots and calibration state."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("ml.kronos_intraday.persistence")


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Writes JSON atomically via sibling temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=False)
    tmp_path.write_text(encoded, encoding="utf-8")
    os.replace(tmp_path, path)


def read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    """Reads a JSON object safely; returns None on missing or corrupt files."""
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return raw
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Failed to read JSON file %s: %s", path, exc)
        return None
