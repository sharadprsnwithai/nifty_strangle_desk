"""Typed models and configuration for the Sector ETF Rotation Desk."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_SECTOR_ETFS: tuple[str, ...] = (
    "BANKBEES",
    "ITBEES",
    "PHARMABEES",
    "AUTOBEES",
    "PSUBNKBEES",
    "CONSUMBEES",
    "CPSEETF",
)


@dataclass(frozen=True)
class RotationConfig:
    """Configuration for the Sector ETF Momentum Rotation strategy."""

    universe: tuple[str, ...] = DEFAULT_SECTOR_ETFS
    hedge_symbol: str = "GOLDBEES"
    lookback_weeks: int = 12
    rebalance_weeks: int = 4
    top_n: int = 2
    state_path: str = "data/etf_rotation_state.json"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RotationConfig:
        raw_uni = data.get("universe")
        universe = tuple(str(s) for s in raw_uni) if isinstance(raw_uni, (list, tuple)) else DEFAULT_SECTOR_ETFS
        raw_hedge = data.get("hedge_symbol")
        raw_lb = data.get("lookback_weeks")
        raw_rb = data.get("rebalance_weeks")
        raw_top = data.get("top_n")
        raw_path = data.get("state_path")
        return cls(
            universe=universe,
            hedge_symbol=str(raw_hedge) if raw_hedge is not None else "GOLDBEES",
            lookback_weeks=int(raw_lb) if raw_lb is not None else 12,
            rebalance_weeks=int(raw_rb) if raw_rb is not None else 4,
            top_n=int(raw_top) if raw_top is not None else 2,
            state_path=str(raw_path) if raw_path is not None else "data/etf_rotation_state.json",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "universe": list(self.universe),
            "hedge_symbol": self.hedge_symbol,
            "lookback_weeks": self.lookback_weeks,
            "rebalance_weeks": self.rebalance_weeks,
            "top_n": self.top_n,
            "state_path": self.state_path,
        }


@dataclass(frozen=True)
class EtfMomentumScore:
    """Trailing momentum score for a single ETF."""

    symbol: str
    current_price: float
    lookback_price: float
    return_pct: float


@dataclass
class RotationState:
    """Persistent state for tracking bi-weekly ETF rebalances."""

    last_rebalance_date: str | None = None
    active_picks: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RotationState:
        known_keys = {"last_rebalance_date", "active_picks"}
        extra = {k: v for k, v in data.items() if k not in known_keys}
        raw_date = data.get("last_rebalance_date")
        raw_picks = data.get("active_picks")
        picks = [str(x) for x in raw_picks] if isinstance(raw_picks, list) else []
        return cls(
            last_rebalance_date=str(raw_date) if raw_date is not None else None,
            active_picks=picks,
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.extra)
        out["last_rebalance_date"] = self.last_rebalance_date
        out["active_picks"] = list(self.active_picks)
        return out
