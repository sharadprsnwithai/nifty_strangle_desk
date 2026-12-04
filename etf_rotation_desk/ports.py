"""Protocol ports for the Sector ETF Rotation Desk."""

from __future__ import annotations

from typing import Protocol

from etf_rotation_desk.models import RotationState


class WeeklyPriceFeed(Protocol):
    """Port for fetching weekly closing prices."""

    def get_weekly_closes(self, symbol: str, range_str: str = "6mo") -> list[float]:
        """Return chronological weekly closing prices for an NSE symbol."""
        ...


class StateStore(Protocol):
    """Port for loading and saving rotation state."""

    def load(self) -> RotationState:
        """Load persisted rotation state, or return empty state if missing."""
        ...

    def save(self, state: RotationState) -> None:
        """Persist rotation state atomically."""
        ...
