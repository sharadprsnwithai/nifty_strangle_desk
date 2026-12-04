"""Atomic JSON persistence for Sector ETF Rotation state."""

from __future__ import annotations

import json
import os
from pathlib import Path

from etf_rotation_desk.models import RotationState


class JsonStateStore:
    """Persists RotationState to a JSON file using atomic temp-file replacement."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def load(self) -> RotationState:
        if not self._path.exists():
            return RotationState()
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return RotationState()
        if not isinstance(raw, dict):
            return RotationState()
        return RotationState.from_dict(raw)

    def save(self, state: RotationState) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(f"{self._path.suffix}.tmp")
        tmp_path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp_path, self._path)
