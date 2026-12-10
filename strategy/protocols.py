"""Structural Protocol ports for broker quotes, positions, orders, and session refresh."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class PositionBook(Protocol):
    """Minimal broker port required to inspect live net/day positions."""

    def positions(self) -> Dict[str, Any]: ...


@runtime_checkable
class QuoteFeed(Protocol):
    """Minimal broker port required to query quotes, bars, and instruments."""

    def ltp(self, *instruments: Any) -> Dict[str, Any]: ...

    def historical_data(self, *args: Any, **kwargs: Any) -> Any: ...

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]: ...


@runtime_checkable
class OrderExecutionPort(Protocol):
    """Execution port decoupling trading desks from concrete OrderManager implementations."""

    mode: str
    kite: Any
    lot_size: int

    def set_lot_size(self, lot_size: int) -> None: ...

    def sell(
        self,
        symbol: str,
        quantity: int,
        price: float,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]: ...

    def buy(
        self,
        symbol: str,
        quantity: int,
        price: float,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]: ...

    def buy_to_cover(
        self,
        symbol: str,
        quantity: int,
        price: float,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]: ...

    def get_order_status(self, order_id: str) -> Dict[str, Any]: ...

    def cancel_order(self, order_id: str) -> bool: ...


SessionRefresher = Callable[..., Any]


def set_order_lot_size(order_manager: Any, lot_size: int) -> None:
    """Update lot size via OrderExecutionPort contract cleanly without concrete type checks."""
    clamped = max(1, int(lot_size))
    setter = getattr(order_manager, "set_lot_size", None)
    if callable(setter):
        setter(clamped)
    elif hasattr(order_manager, "lot_size"):
        order_manager.lot_size = clamped
