"""Structural Protocol ports for broker quotes, positions, orders, and session refresh."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, runtime_checkable


@runtime_checkable
class PositionBook(Protocol):
    """Minimal broker port required to inspect live net/day positions."""

    def positions(self) -> Dict[str, Any]: ...


@runtime_checkable
class MarginEstimator(Protocol):
    """Optional broker port for querying live SPAN+ELM order margins."""

    def order_margins(self, params: List[Dict[str, Any]]) -> List[Dict[str, Any]]: ...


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


def register_order_slices(order_manager: Any, primary_id: str, order_ids: Sequence[str]) -> None:
    """Restore multi-slice order ID mapping on an execution port after restart."""
    if not primary_id or len(order_ids) <= 1:
        return
    registrar = getattr(order_manager, "register_sliced_orders", None)
    if callable(registrar):
        registrar(primary_id, list(order_ids))


def clear_order_slices(order_manager: Any, *order_ids: Optional[str]) -> None:
    """Clear settled/exited multi-slice order mappings from the execution port."""
    cleaner = getattr(order_manager, "clear_sliced_order", None)
    if not callable(cleaner):
        return
    for oid in order_ids:
        if oid:
            cleaner(str(oid))
