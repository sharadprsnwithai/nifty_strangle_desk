"""IV history persistence, DTE-matched percentile, and day-1 IV/RV filter."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

SCHEMA_VERSION = 1


class IvStore:
    def __init__(self, path: str | Path, min_history_sessions: int = 60) -> None:
        self.path = Path(path)
        self.min_history_sessions = min_history_sessions
        self._data: Dict[str, Dict[str, dict]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._data = raw.get("symbols", {})
        except Exception:
            self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        payload = {"schema_version": SCHEMA_VERSION, "symbols": self._data}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def record_iv(self, symbol: str, session_date: str, atm_iv: float, dte: int) -> None:
        sym = symbol.upper()
        sym_map = self._data.setdefault(sym, {})
        sym_map[session_date] = {"iv": float(atm_iv), "dte": int(dte)}
        if len(sym_map) > 120:
            oldest = sorted(sym_map.keys())[:-120]
            for k in oldest:
                del sym_map[k]
        self._save()

    def session_count(self, symbol: str) -> int:
        return len(self._data.get(symbol.upper(), {}))

    def is_warmed_up(self, symbol: str) -> bool:
        return self.session_count(symbol) >= self.min_history_sessions

    def iv_percentile(self, symbol: str, current_iv: float, dte: Optional[int] = None) -> Optional[float]:
        sym_map = self._data.get(symbol.upper(), {})
        if not sym_map:
            return None
        vals = [
            float(v["iv"])
            for v in sym_map.values()
            if dte is None or abs(int(v.get("dte", dte)) - dte) <= 10
        ]
        if not vals:
            vals = [float(v["iv"]) for v in sym_map.values()]
        below_or_eq = sum(1 for v in vals if v <= current_iv)
        return (below_or_eq / len(vals)) * 100.0

    def passes_filter(
        self,
        symbol: str,
        current_iv: float,
        realized_vol: float,
        min_pct: float = 40.0,
        min_iv_rv: float = 1.0,
        dte: Optional[int] = None,
    ) -> Tuple[bool, str, str]:
        warmed = self.is_warmed_up(symbol)
        mode = "ENFORCED" if warmed else "WARMUP"

        # IV/RV edge check is enforced from day 1 (requires no IV history)
        if realized_vol > 0 and (current_iv / realized_vol) < min_iv_rv:
            return False, "IV_BELOW_RV", mode

        if not warmed:
            return True, "WARMUP_IV_RV_OK", mode

        pct = self.iv_percentile(symbol, current_iv, dte=dte)
        if pct is not None and pct < min_pct:
            return False, "IV_PERCENTILE_LOW", mode

        return True, "OK", mode
