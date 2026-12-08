"""Structural Protocol ports for the Stock ORB 4-ITM Option Buyer Desk."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from stock_orb_buyer_desk.models import UniverseSnapshot


@runtime_checkable
class BrokerFeed(Protocol):
    """Broker market-data and position-book port."""

    def ltp(self, *instruments: Any) -> Dict[str, Any]:
        """Return latest traded prices keyed by instrument string."""
        ...

    def historical_data(self, *args: Any, **kwargs: Any) -> Any:
        """Return historical OHLCV bars for an instrument token."""
        ...

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return exchange instrument definitions."""
        ...

    def positions(self) -> Dict[str, Any]:
        """Return broker day and net positions."""
        ...


@runtime_checkable
class UniverseRepository(Protocol):
    """Port for loading and refreshing the screened high-beta F&O universe."""

    def load_or_refresh(
        self,
        kite: Any,
        nfo_instruments: Optional[List[Dict[str, Any]]] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        force_refresh: bool = False,
        now_dt: Optional[datetime] = None,
    ) -> UniverseSnapshot:
        """Load cached universe if fresh, otherwise refresh and persist it."""
        ...

    def refresh(
        self,
        kite: Any,
        nfo_instruments: Optional[List[Dict[str, Any]]] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        now_dt: Optional[datetime] = None,
    ) -> UniverseSnapshot:
        """Force-refresh and persist the screened F&O universe."""
        ...


@runtime_checkable
class StockOrderPort(Protocol):
    """Execution port matching OrderManager for long option buying and exits."""

    mode: str
    kite: Any

    def buy(
        self,
        symbol: str,
        quantity: int,
        price: float,
        reason: str = "ENTRY",
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
    ) -> Dict[str, Any]:
        """Place a long option entry order."""
        ...

    def sell(
        self,
        symbol: str,
        quantity: int,
        price: float,
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
        rollback_on_slice_error: bool = True,
    ) -> Dict[str, Any]:
        """Place a long option exit order."""
        ...

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        """Fetch real-time execution status for an order id."""
        ...

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order."""
        ...
