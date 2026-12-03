"""Atomic JSON state persistence with temporary fallback directory support."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("strategy.state_store")


class JsonStateStore:
    """Atomically reads, writes, and clears JSON strategy state on disk."""

    def __init__(
        self,
        state_file: Path | str,
        enable_fallback: bool = True,
        on_fallback: Optional[Callable[[Path, Exception, Path], None]] = None,
    ) -> None:
        self.state_file = Path(state_file).resolve()
        self.enable_fallback = enable_fallback
        self.on_fallback = on_fallback

    @property
    def fallback_file(self) -> Path:
        """Secondary path in system temp directory used if primary mount fails."""
        return Path(tempfile.gettempdir()) / "trading_state" / self.state_file.name

    @staticmethod
    def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_file = target.with_suffix(".tmp")
        temp_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temp_file, target)

    def save(self, state: Dict[str, Any]) -> bool:
        """Persist state atomically to primary file, falling back to temp dir on I/O errors."""
        try:
            self._atomic_write_json(self.state_file, state)
            return True
        except (OSError, TypeError, ValueError) as primary_err:
            logger.error("Primary state save failed at %s (%s). Attempting fallback...", self.state_file, primary_err)
            if not self.enable_fallback:
                return False
            fb = self.fallback_file
            try:
                self._atomic_write_json(fb, state)
                logger.warning("State saved to fallback path: %s", fb)
                if self.on_fallback is not None:
                    self.on_fallback(self.state_file, primary_err, fb)
                return True
            except (OSError, TypeError, ValueError) as fb_err:
                logger.critical(
                    "All state save attempts failed for %s: %s (Fallback error: %s). Preserving state in memory.",
                    self.state_file,
                    primary_err,
                    fb_err,
                )
                return False

    def load(self) -> Optional[Dict[str, Any]]:
        """Load JSON state from primary path or fallback path when primary is absent."""
        target = self.state_file
        if not target.exists():
            if self.enable_fallback and self.fallback_file.exists():
                logger.info("Primary state file not found; loading from fallback: %s", self.fallback_file)
                target = self.fallback_file
            else:
                return None
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.error("Failed to load state from %s: %s", target, exc)
            return None

    def clear(self) -> None:
        """Delete both primary and fallback state files if present."""
        targets = (self.state_file, self.fallback_file) if self.enable_fallback else (self.state_file,)
        for f in targets:
            if f.exists():
                try:
                    f.unlink()
                except OSError as exc:
                    logger.warning("Could not delete state file %s: %s", f, exc)
