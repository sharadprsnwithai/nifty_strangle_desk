"""MCX Order Manager for LIVE bounded-limit execution via KiteConnect."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("strategy.mcx_desk.order")


class McxOrderManager:
    """Manages MCX exchange order execution and bounded limit price-ladders."""

    def __init__(self, kite: Any):
        if kite is None:
            raise ValueError("KiteConnect instance required for McxOrderManager")
        self.kite = kite

    def place_order(
        self,
        tradingsymbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        order_type: str,
        price: float,
        product: str = "NRML",
        tag: str = "MCX_DESK",
    ) -> Optional[str]:
        """Places a single order via KiteConnect API."""
        try:
            order_id = self.kite.place_order(
                variety=getattr(self.kite, "VARIETY_REGULAR", "regular"),
                exchange=exchange,
                tradingsymbol=tradingsymbol,
                transaction_type=transaction_type,
                quantity=quantity,
                product=product,
                order_type=order_type,
                price=round(float(price), 2),
                tag=tag,
            )
            return str(order_id) if order_id else None
        except Exception as e:
            logger.error(
                "Kite order placement failed for %s %s qty=%d @ %.2f: %s",
                transaction_type,
                tradingsymbol,
                quantity,
                price,
                e,
            )
            return None

    def cancel_order(self, order_id: str) -> bool:
        """Cancels an open order."""
        try:
            self.kite.cancel_order(
                variety=getattr(self.kite, "VARIETY_REGULAR", "regular"),
                order_id=order_id,
            )
            return True
        except Exception as e:
            logger.warning("Failed to cancel order %s: %s", order_id, e)
            return False

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        """Queries order history for filled_quantity, status, and average_price."""
        try:
            history = self.kite.order_history(order_id)
            if not history:
                return {"status": "UNKNOWN", "filled_quantity": 0, "average_price": 0.0}
            last = history[-1]
            return {
                "order_id": order_id,
                "status": last.get("status", "UNKNOWN"),
                "filled_quantity": int(last.get("filled_quantity") or 0),
                "average_price": float(last.get("average_price") or 0.0),
                "status_message": last.get("status_message") or "",
            }
        except Exception as e:
            logger.warning("Error fetching order status for %s: %s", order_id, e)
            return {"status": "ERROR", "filled_quantity": 0, "average_price": 0.0, "status_message": str(e)}

    def place_limit_with_retries(
        self,
        tradingsymbol: str,
        exchange: str,
        side: str,
        quantity: int,
        product: str,
        price_ladder: List[float],
        tick_size: float = 0.05,
        max_wait_s: float = 5.0,
        poll_interval_s: float = 0.5,
        tag: str = "MCX_DESK",
    ) -> Dict[str, Any]:
        """
        Place bounded LIMIT orders along price_ladder without ever escalating to MARKET.
        For each price in the ladder, places order, polls status until timeout or terminal state.
        If not filled, cancels and advances to next price level.
        """
        for attempt_px in price_ladder:
            oid = self.place_order(
                tradingsymbol=tradingsymbol,
                exchange=exchange,
                transaction_type=side,
                quantity=quantity,
                order_type="LIMIT",
                price=float(attempt_px),
                product=product,
                tag=tag,
            )
            if not oid:
                continue

            deadline = time.monotonic() + max_wait_s
            timed_out = True
            while time.monotonic() < deadline:
                st = self.get_order_status(oid)
                status = st.get("status", "")
                if status == "COMPLETE":
                    return {
                        "order_id": oid,
                        "status": "COMPLETE",
                        "fill_price": float(st.get("average_price") or attempt_px),
                    }
                if status == "REJECTED":
                    return {
                        "order_id": oid,
                        "status": "REJECTED",
                        "status_message": st.get("status_message", ""),
                        "fill_price": 0.0,
                    }
                if status == "CANCELLED":
                    timed_out = False
                    break
                time.sleep(poll_interval_s)

            # If timed out on this ladder step: cancel order before moving to next rung
            if timed_out:
                self.cancel_order(oid)
                st = self.get_order_status(oid)
                if st.get("status") == "COMPLETE":
                    return {
                        "order_id": oid,
                        "status": "COMPLETE",
                        "fill_price": float(st.get("average_price") or attempt_px),
                    }

        return {"order_id": None, "status": "UNFILLED", "fill_price": 0.0}
