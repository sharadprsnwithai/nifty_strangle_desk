"""CNC Order Manager for FP-ALL Stock Swing Desk (Paper & Live Kite execution)."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from strategy.stock_swing.config import StockSwingConfig

logger = logging.getLogger("stock_swing.order_manager")


class StockOrderManager:
    """Executes delivery (CNC) BUY and SELL orders via Kite Connect or Paper simulation."""

    def __init__(self, config: StockSwingConfig, kite_client: Any = None):
        self.config = config
        self.kite = kite_client

    @staticmethod
    def _round_tick(price: float, tick: float = 0.05) -> float:
        """Round price to NSE equity tick size (Rs 0.05)."""
        return round(round(price / tick) * tick, 2)

    def _poll_order_fill(self, order_id: str, max_wait_sec: int = 5) -> Dict[str, Any]:
        start = time.time()
        last_filled_qty = 0
        last_avg_price = 0.0
        while time.time() - start < max_wait_sec:
            try:
                orders = self.kite.orders()
                for o in orders:
                    if str(o.get("order_id")) == str(order_id):
                        status = o.get("status")
                        last_filled_qty = int(o.get("filled_quantity", 0) or 0)
                        last_avg_price = float(o.get("average_price", 0.0) or 0.0)
                        if status == "COMPLETE":
                            return {
                                "status": "COMPLETE",
                                "order_id": order_id,
                                "filled_qty": last_filled_qty,
                                "avg_price": last_avg_price,
                            }
                        if status in ("REJECTED", "CANCELLED"):
                            if last_filled_qty > 0:
                                return {
                                    "status": "PARTIAL",
                                    "order_id": order_id,
                                    "filled_qty": last_filled_qty,
                                    "avg_price": last_avg_price,
                                    "reason": o.get("status_message", f"Order {status} with partial fill"),
                                }
                            return {
                                "status": "FAILED",
                                "reason": o.get("status_message", f"Order {status}"),
                            }
            except Exception as e:
                logger.warning("Order poll error for %s: %s", order_id, e)
            time.sleep(0.5)

        try:
            self.kite.cancel_order(variety=self.kite.VARIETY_REGULAR, order_id=order_id)
            time.sleep(0.2)
            for o in self.kite.orders():
                if str(o.get("order_id")) == str(order_id):
                    last_filled_qty = int(o.get("filled_quantity", 0) or 0)
                    last_avg_price = float(o.get("average_price", 0.0) or 0.0)
                    if o.get("status") == "COMPLETE":
                        return {
                            "status": "COMPLETE",
                            "order_id": order_id,
                            "filled_qty": last_filled_qty,
                            "avg_price": last_avg_price,
                        }
        except Exception as e:
            logger.warning("Cancel/recheck error for %s: %s", order_id, e)

        if last_filled_qty > 0:
            return {
                "status": "PARTIAL",
                "order_id": order_id,
                "filled_qty": last_filled_qty,
                "avg_price": last_avg_price,
                "reason": f"Order {order_id} timed out with partial fill ({last_filled_qty} shares).",
            }
        return {"status": "FAILED", "reason": f"Order {order_id} timed out and was cancelled."}

    def execute_buy(self, symbol: str, quantity: int, current_price: float) -> Dict[str, Any]:
        """Place a CNC BUY order for `quantity` shares."""
        if quantity < 1 or current_price <= 0:
            return {"status": "FAILED", "reason": "Invalid quantity or price"}

        if self.config.mode == "PAPER" or not self.kite:
            logger.info("[PAPER BUY] %s x %d @ Rs %.2f", symbol, quantity, current_price)
            return {
                "status": "COMPLETE",
                "mode": "PAPER",
                "order_id": f"PAPER_BUY_{symbol}_{int(time.time())}",
                "symbol": symbol,
                "quantity": quantity,
                "price": current_price,
            }

        try:
            if self.config.order_type == "LIMIT":
                limit_px = self._round_tick(current_price * (1.0 + self.config.limit_buffer_pct))
                order_id = self.kite.place_order(
                    variety=self.kite.VARIETY_REGULAR,
                    exchange=self.kite.EXCHANGE_NSE,
                    tradingsymbol=symbol,
                    transaction_type=self.kite.TRANSACTION_TYPE_BUY,
                    quantity=quantity,
                    product=self.kite.PRODUCT_CNC,
                    order_type=self.kite.ORDER_TYPE_LIMIT,
                    price=limit_px,
                )
            else:
                order_id = self.kite.place_order(
                    variety=self.kite.VARIETY_REGULAR,
                    exchange=self.kite.EXCHANGE_NSE,
                    tradingsymbol=symbol,
                    transaction_type=self.kite.TRANSACTION_TYPE_BUY,
                    quantity=quantity,
                    product=self.kite.PRODUCT_CNC,
                    order_type=self.kite.ORDER_TYPE_MARKET,
                )
            fill = self._poll_order_fill(order_id)
            if fill["status"] in ("COMPLETE", "PARTIAL"):
                filled = int(fill.get("filled_qty") or 0)
                if filled <= 0:
                    # Never substitute the requested quantity: that books a phantom position.
                    logger.error("[LIVE BUY] %s reported %s with 0 filled qty; treating as FAILED.", symbol, fill["status"])
                    return {"status": "FAILED", "reason": "Order terminal with zero filled quantity", "symbol": symbol}
                avg_px = float(fill.get("avg_price") or 0.0)
                if avg_px <= 0:
                    logger.warning("[LIVE BUY] %s fill price unavailable; using reference price %.2f", symbol, current_price)
                    avg_px = float(current_price)
                return {
                    "status": fill["status"],
                    "mode": "LIVE",
                    "order_id": order_id,
                    "symbol": symbol,
                    "quantity": filled,
                    "price": avg_px,
                    "reason": fill.get("reason", ""),
                }
            return fill
        except Exception as e:
            logger.error("[LIVE BUY FAILED] %s: %s", symbol, e)
            return {"status": "FAILED", "reason": str(e), "symbol": symbol}

    def execute_sell(self, symbol: str, quantity: int, current_price: float) -> Dict[str, Any]:
        """Place a CNC SELL order for `quantity` shares, verifying Demat/T1 holdings."""
        if quantity < 1 or current_price <= 0:
            return {"status": "FAILED", "reason": "Invalid quantity or price"}

        if self.config.mode == "PAPER" or not self.kite:
            logger.info("[PAPER SELL] %s x %d @ Rs %.2f", symbol, quantity, current_price)
            return {
                "status": "COMPLETE",
                "mode": "PAPER",
                "order_id": f"PAPER_SELL_{symbol}_{int(time.time())}",
                "symbol": symbol,
                "quantity": quantity,
                "price": current_price,
            }

        sell_qty = quantity
        try:
            holdings = self.kite.holdings()
            h_item = next((h for h in holdings if h.get("tradingsymbol") == symbol), None)
            # Absence from holdings means ZERO held, not "unverified, send anyway".
            demat_qty = int(h_item.get("quantity", 0) + h_item.get("t1_quantity", 0)) if h_item else 0
            if not h_item:
                logger.warning("Symbol %s absent from Kite holdings; clamping sellable quantity to 0.", symbol)
            if demat_qty < sell_qty:
                logger.warning("Adjusting %s sell qty from %d to Demat qty %d", symbol, sell_qty, demat_qty)
                sell_qty = demat_qty
        except Exception as e:
            logger.warning("Could not verify Kite holdings for %s: %s", symbol, e)

        if sell_qty <= 0:
            return {"status": "FAILED", "reason": f"No Demat holdings available for {symbol}"}

        try:
            if self.config.order_type == "LIMIT":
                limit_px = self._round_tick(current_price * (1.0 - self.config.limit_buffer_pct))
                order_id = self.kite.place_order(
                    variety=self.kite.VARIETY_REGULAR,
                    exchange=self.kite.EXCHANGE_NSE,
                    tradingsymbol=symbol,
                    transaction_type=self.kite.TRANSACTION_TYPE_SELL,
                    quantity=sell_qty,
                    product=self.kite.PRODUCT_CNC,
                    order_type=self.kite.ORDER_TYPE_LIMIT,
                    price=limit_px,
                )
            else:
                order_id = self.kite.place_order(
                    variety=self.kite.VARIETY_REGULAR,
                    exchange=self.kite.EXCHANGE_NSE,
                    tradingsymbol=symbol,
                    transaction_type=self.kite.TRANSACTION_TYPE_SELL,
                    quantity=sell_qty,
                    product=self.kite.PRODUCT_CNC,
                    order_type=self.kite.ORDER_TYPE_MARKET,
                )
            fill = self._poll_order_fill(order_id)
            if fill["status"] in ("COMPLETE", "PARTIAL"):
                filled = int(fill.get("filled_qty") or 0)
                if filled <= 0:
                    logger.error("[LIVE SELL] %s reported %s with 0 filled qty; treating as FAILED.", symbol, fill["status"])
                    return {"status": "FAILED", "reason": "Order terminal with zero filled quantity", "symbol": symbol}
                avg_px = float(fill.get("avg_price") or 0.0)
                if avg_px <= 0:
                    logger.warning("[LIVE SELL] %s fill price unavailable; using reference price %.2f", symbol, current_price)
                    avg_px = float(current_price)
                return {
                    "status": fill["status"],
                    "mode": "LIVE",
                    "order_id": order_id,
                    "symbol": symbol,
                    "quantity": filled,
                    "price": avg_px,
                    "reason": fill.get("reason", ""),
                }
            return fill
        except Exception as e:
            logger.error("[LIVE SELL FAILED] %s: %s", symbol, e)
            return {"status": "FAILED", "reason": str(e), "symbol": symbol}

    def place_gtt_sl(self, symbol: str, quantity: int, sl_price: float, last_price: float) -> Optional[str]:
        """Place a single-leg CNC GTT stop-loss order in LIVE mode for intraday protection."""
        if self.config.mode == "PAPER" or not self.kite or not self.config.use_gtt_sl:
            return None
        if quantity < 1 or sl_price <= 0 or not hasattr(self.kite, "place_gtt"):
            return None
        try:
            gtt_buf = float(getattr(self.config, "gtt_limit_buffer_pct", 0.025))
            limit_px = self._round_tick(sl_price * (1.0 - gtt_buf))
            trigger_px = self._round_tick(sl_price)
            res = self.kite.place_gtt(
                trigger_type=getattr(self.kite, "GTT_TYPE_SINGLE", "single"),
                tradingsymbol=symbol,
                exchange=getattr(self.kite, "EXCHANGE_NSE", "NSE"),
                trigger_values=[trigger_px],
                last_price=float(last_price),
                orders=[
                    {
                        "transaction_type": getattr(self.kite, "TRANSACTION_TYPE_SELL", "SELL"),
                        "quantity": int(quantity),
                        "order_type": getattr(self.kite, "ORDER_TYPE_LIMIT", "LIMIT"),
                        "product": getattr(self.kite, "PRODUCT_CNC", "CNC"),
                        "price": limit_px,
                    }
                ],
            )
            if isinstance(res, dict) and "trigger_id" in res:
                return str(res["trigger_id"])
            if isinstance(res, (int, str)) and str(res).strip():
                return str(res)
        except Exception as e:
            logger.warning("Failed to place GTT SL for %s: %s", symbol, e)
        return None

    def delete_gtt_sl(self, gtt_id: Optional[str]) -> None:
        """Cancel an existing GTT stop-loss order in LIVE mode."""
        if self.config.mode == "PAPER" or not self.kite or not gtt_id or not hasattr(self.kite, "delete_gtt"):
            return
        try:
            self.kite.delete_gtt(int(gtt_id) if str(gtt_id).isdigit() else gtt_id)
        except Exception as e:
            logger.warning("Failed to delete GTT %s: %s", gtt_id, e)
