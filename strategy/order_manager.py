import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union
from zoneinfo import ZoneInfo

from kite.client import is_token_error
from strategy.broker_utils import strip_exchange_prefix
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.order")
_IST = ZoneInfo("Asia/Kolkata")

NSE_NIFTY_FREEZE_QTY = 1755
_TERMINAL_ORDER_STATES = {"COMPLETE", "CANCELLED", "REJECTED"}
_FREEZE_QTY_BY_PREFIX = (
    ("BANKNIFTY", 900, True),
    ("NIFTY", NSE_NIFTY_FREEZE_QTY, True),
    ("SENSEX", 1000, True),
    ("GOLDM", 100, False),
    ("SILVERM", 100, False),
)


def _round_to_nse_tick(price: float, tick: float = 0.05) -> float:
    """Rounds a price to the nearest valid NSE option tick size (0.05)."""
    return round(round(price / tick) * tick, 2)


def _tag_exception(exc: BaseException, **attrs: Any) -> None:
    """Attach recovery metadata attributes to a raised broker exception."""
    for key, val in attrs.items():
        setattr(exc, key, val)


class OrderManager:
    """Manages order execution for both PAPER simulation and LIVE trading."""

    def __init__(
        self,
        mode: str = "PAPER",
        kite: Optional[Any] = None,
        product: str = "MIS",
        slice_state_file: Optional[Union[str, Path]] = None,
    ):
        self.mode = mode.upper()
        if self.mode not in ("PAPER", "LIVE"):
            raise ValueError(f"Invalid mode: {self.mode}")
        self.kite: Optional[Any] = kite
        if self.mode == "LIVE" and not self.kite:
            raise ValueError("KiteConnect instance required for LIVE mode.")
        self.product = product.upper()
        if self.product not in ("MIS", "NRML", "CNC"):
            raise ValueError(f"Invalid product type: {self.product}. Must be MIS, NRML, or CNC.")
        self.lot_size: int = 65
        self._paper_orders: Dict[str, Dict[str, Any]] = {}
        self._sliced_orders: Dict[str, list] = {}
        self._kite_lock = threading.RLock()
        self._slice_store: Optional[JsonStateStore] = (
            JsonStateStore(slice_state_file) if slice_state_file is not None else None
        )
        if self._slice_store is not None:
            loaded = self._slice_store.load()
            if isinstance(loaded, dict):
                for primary_id, child_ids in loaded.items():
                    if isinstance(child_ids, list) and len(child_ids) > 1:
                        self._sliced_orders[str(primary_id)] = [str(cid) for cid in child_ids if cid]

    def _persist_sliced_orders(self) -> None:
        if self._slice_store is None:
            return
        payload = {k: list(v) for k, v in self._sliced_orders.items() if len(v) > 1}
        if not payload:
            self._slice_store.clear()
        else:
            self._slice_store.save(payload)

    def register_sliced_orders(self, primary_id: str, order_ids: Sequence[str]) -> None:
        """Record and optionally persist multi-slice order IDs for restart-safe status/cancel."""
        clean_ids = [str(oid) for oid in order_ids if oid]
        if not primary_id or len(clean_ids) <= 1:
            return
        with self._kite_lock:
            self._sliced_orders[str(primary_id)] = clean_ids
            # Keep bounded to recent orders to prevent unbounded state growth.
            if len(self._sliced_orders) > 200:
                oldest = next(iter(self._sliced_orders))
                self._sliced_orders.pop(oldest, None)
            self._persist_sliced_orders()

    def clear_sliced_order(self, primary_id: str) -> None:
        """Remove a settled/exited multi-slice order mapping and update persisted state."""
        if not primary_id:
            return
        with self._kite_lock:
            if str(primary_id) in self._sliced_orders:
                self._sliced_orders.pop(str(primary_id), None)
                self._persist_sliced_orders()

    def set_lot_size(self, lot_size: int) -> None:
        """Update contract lot size used for freeze-quantity slicing."""
        self.lot_size = max(1, int(lot_size))

    @staticmethod
    def _strip_exchange_prefix(symbol: str) -> str:
        """Strips an optional 'EXCH:' prefix (e.g. 'NFO:NIFTY...') and returns bare tradingsymbol."""
        return strip_exchange_prefix(symbol)

    def _require_kite(self) -> Any:
        if self.kite is None:
            raise RuntimeError("KiteConnect instance is required for LIVE operations.")
        return self.kite

    def _split_exchange_and_tradingsymbol(self, symbol: str) -> tuple:
        """Resolves Kite exchange constant and bare tradingsymbol from 'EXCH:SYMBOL' or 'SYMBOL'."""
        kite = self._require_kite()
        raw = str(symbol).strip()
        if ":" in raw:
            exch_name, tsym = raw.split(":", 1)
            exch_upper = exch_name.strip().upper()
            exchange_val = getattr(kite, f"EXCHANGE_{exch_upper}", exch_upper)
            return exchange_val, tsym.strip()
        return kite.EXCHANGE_NFO, raw

    def _build_live_order_params(
        self,
        symbol: str,
        transaction_type: Any,
        quantity: int,
        order_type_norm: str,
        limit_price: Optional[float],
        product: Optional[str],
    ) -> Dict[str, Any]:
        """Builds Kite place_order parameters with exchange separated from tradingsymbol."""
        kite = self._require_kite()
        prod = (product or self.product).upper()
        prod_val = getattr(kite, f"PRODUCT_{prod}", prod)
        validity_val = getattr(kite, "VALIDITY_DAY", "DAY")
        exchange_val, tradingsymbol = self._split_exchange_and_tradingsymbol(symbol)
        params: Dict[str, Any] = {
            "variety": kite.VARIETY_REGULAR,
            "exchange": exchange_val,
            "tradingsymbol": tradingsymbol,
            "transaction_type": transaction_type,
            "quantity": quantity,
            "product": prod_val,
            "validity": validity_val,
        }
        if order_type_norm == "LIMIT":
            params["order_type"] = kite.ORDER_TYPE_LIMIT
            params["price"] = limit_price
        else:
            params["order_type"] = kite.ORDER_TYPE_MARKET
            params["market_protection"] = -1
        return params

    @staticmethod
    def _split_freeze_quantities(quantity: int, symbol: str, lot_size: int = 65) -> list:
        """Splits orders exceeding exchange freeze limits into valid slices."""
        tsym = OrderManager._strip_exchange_prefix(symbol).upper()
        freeze_limit: Optional[int] = None
        align_to_lot = True
        for prefix, limit, unit_aligned in _FREEZE_QTY_BY_PREFIX:
            if tsym.startswith(prefix):
                freeze_limit = limit
                align_to_lot = unit_aligned
                break
        if freeze_limit is None or quantity <= freeze_limit:
            return [quantity]
        step = max(1, lot_size) if align_to_lot else 1
        max_slice = (freeze_limit // step) * step
        if max_slice <= 0:
            max_slice = freeze_limit
        chunks = []
        rem = quantity
        while rem > 0:
            part = min(rem, max_slice)
            chunks.append(part)
            rem -= part
        return chunks

    def _call_kite_with_token_retry(self, op_desc: str, fn):
        """Executes a Kite API call and thread-safely refreshes token once on TokenException."""
        try:
            return fn()
        except Exception as e:
            from kite.client import is_token_error, ensure_kite_session
            if not is_token_error(e):
                raise
            with self._kite_lock:
                logger.warning("[LIVE] Token error on %s (%s). Refreshing session from .env and retrying...", op_desc, e)
                self.kite = ensure_kite_session(self.kite, force_login=False)
                return fn()

    def _await_terminal_status(
        self,
        order_id: str,
        timeout_seconds: float = 5.0,
        poll_seconds: float = 0.5,
    ) -> Dict[str, Any]:
        """Poll get_order_status until terminal or timeout; never raises on non-token errors."""
        deadline = time.monotonic() + timeout_seconds
        st = self.get_order_status(order_id)
        while str(st.get("status") or "").upper() not in _TERMINAL_ORDER_STATES:
            if time.monotonic() >= deadline:
                break
            time.sleep(min(poll_seconds, max(0.05, deadline - time.monotonic())))
            st = self.get_order_status(order_id)
        return st

    def _recover_unacked_order_id(
        self,
        slice_params: Dict[str, Any],
        known_ids: list,
        submit_started_at: datetime,
    ) -> Optional[str]:
        """Check kite.orders() for an order that landed on the broker before a timeout/disconnect."""
        kite = self.kite
        if kite is None or not hasattr(kite, "orders"):
            return None
        try:
            orders = kite.orders()
        except Exception as exc:
            if is_token_error(exc):
                raise
            return None
        if not isinstance(orders, list):
            return None

        tsym = str(slice_params.get("tradingsymbol") or "")
        tx_type = str(slice_params.get("transaction_type") or "")
        qty = int(slice_params.get("quantity") or 0)
        prod = str(slice_params.get("product") or "")
        seen = {str(x) for x in known_ids}
        matches = []
        for row in orders:
            if not isinstance(row, dict):
                continue
            oid = str(row.get("order_id") or "")
            if not oid or oid in seen:
                continue
            if (
                str(row.get("tradingsymbol") or "") != tsym
                or str(row.get("transaction_type") or "") != tx_type
                or int(row.get("quantity") or 0) != qty
                or str(row.get("product") or "") != prod
            ):
                continue
            raw_ts = row.get("order_timestamp")
            if isinstance(raw_ts, datetime):
                ts_naive = raw_ts.replace(tzinfo=None)
                if (submit_started_at - ts_naive).total_seconds() > 5.0:
                    continue
            elif isinstance(raw_ts, str) and raw_ts.strip():
                try:
                    ts_naive = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00")).replace(tzinfo=None)
                    if (submit_started_at - ts_naive).total_seconds() > 5.0:
                        continue
                except ValueError:
                    pass
            matches.append(oid)
        return matches[0] if len(matches) == 1 else None

    def _submit_live_slice(
        self,
        op_desc: str,
        slice_params: Dict[str, Any],
        known_ids: list,
    ) -> str:
        """Submit one live slice via Kite, recovering a uniquely matched unacked order if needed."""
        submit_started_at = datetime.now(_IST).replace(tzinfo=None)
        try:
            return str(
                self._call_kite_with_token_retry(
                    op_desc,
                    lambda p=slice_params: self._require_kite().place_order(**p),
                )
            )
        except Exception as exc:
            if not is_token_error(exc):
                recovered_oid = self._recover_unacked_order_id(slice_params, known_ids, submit_started_at)
                if recovered_oid:
                    logger.warning(
                        "[LIVE] Recovered unacknowledged %s order %s from kite.orders() after %s.",
                        op_desc,
                        recovered_oid,
                        exc,
                    )
                    return recovered_oid
                _tag_exception(exc, unconfirmed_submit=True)
            raise

    def _handle_slice_error(
        self,
        exc: Exception,
        side: str,
        symbol: str,
        price: float,
        product: Optional[str],
        order_ids: list[str],
        total_slices: int,
        rollback_on_slice_error: bool,
    ) -> None:
        if not order_ids:
            return
        if side == "SELL" and rollback_on_slice_error:
            logger.error(
                "[LIVE] Partial freeze-slice failure on SELL %s (%d/%d slices placed). Rolling back %s...",
                symbol, len(order_ids), total_slices, order_ids,
            )
            unrolled_ids: list[str] = []
            for idx, placed_oid in enumerate(order_ids):
                rolled_back = False
                try:
                    self.cancel_order(placed_oid)
                    st = self._await_terminal_status(placed_oid)
                    filled = int(st.get("filled_quantity") or 0)
                    if filled > 0:
                        logger.warning("[LIVE] Slice %s filled %d qty before slice failure. Squaring off via MARKET...", placed_oid, filled)
                        rb_res = self.buy_to_cover(symbol, filled, price, reason="ABORT_SLICE_ROLLBACK", order_type="MARKET", product=product or self.product)
                        rb_id = str(rb_res.get("order_id") or "") if isinstance(rb_res, dict) else ""
                        if rb_id:
                            rb_st = self._await_terminal_status(rb_id)
                            rb_filled = int(rb_st.get("filled_quantity") or 0)
                            rolled_back = (str(rb_st.get("status") or "").upper() == "COMPLETE") or (rb_filled >= filled)
                    elif str(st.get("status") or "").upper() in _TERMINAL_ORDER_STATES:
                        rolled_back = True
                except Exception as rb_err:
                    if is_token_error(rb_err):
                        _tag_exception(rb_err, placed_order_ids=unrolled_ids + list(order_ids[idx:]))
                        raise
                    logger.error("[LIVE] Rollback failed for slice %s: %s", placed_oid, rb_err)
                if not rolled_back:
                    unrolled_ids.append(placed_oid)
            _tag_exception(exc, placed_order_ids=unrolled_ids)
            return

        label = "exit SELL" if side == "SELL" else "BUY-TO-COVER"
        logger.error(
            "[LIVE] Partial freeze-slice failure on %s %s (%d/%d slices placed). Cancelling working slices %s...",
            label, symbol, len(order_ids), total_slices, order_ids,
        )
        total_filled = 0
        weighted_val = 0.0
        for placed_oid in order_ids:
            try:
                self.cancel_order(placed_oid)
                if side == "BUY":
                    st = self._await_terminal_status(placed_oid, timeout_seconds=3.0, poll_seconds=0.5)
                    fq = int(st.get("filled_quantity") or 0)
                    if fq > 0:
                        total_filled += fq
                        weighted_val += fq * (float(st.get("average_price") or 0.0) or price)
            except Exception as c_err:
                if is_token_error(c_err):
                    _tag_exception(c_err, placed_order_ids=list(order_ids))
                    if side == "BUY":
                        _tag_exception(
                            c_err,
                            filled_quantity=total_filled,
                            average_price=round(weighted_val / total_filled, 2) if total_filled > 0 else 0.0,
                        )
                    raise
                logger.warning("[LIVE] Failed to cancel slice order %s during %s rollback: %s", placed_oid, label, c_err)
        _tag_exception(exc, placed_order_ids=list(order_ids))
        if side == "BUY":
            _tag_exception(
                exc,
                filled_quantity=total_filled,
                average_price=round(weighted_val / total_filled, 2) if total_filled > 0 else 0.0,
            )

    def _execute_sliced_order(
        self,
        side: str,
        symbol: str,
        quantity: int,
        price: float,
        reason: Optional[str] = None,
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
        rollback_on_slice_error: bool = True,
    ) -> Dict[str, Any]:
        eff_tick = tick_size if tick_size and tick_size > 0 else 0.05
        order_type_norm = order_type.upper()
        buffer = max(price * buffer_pct, min_buffer_rs)
        raw_limit = (price - buffer) if side == "SELL" else (price + buffer)
        limit_price = max(eff_tick, _round_to_nse_tick(raw_limit, tick=eff_tick)) if order_type_norm == "LIMIT" else None

        if side == "SELL":
            logger.info(
                "[%s] Executing SELL (%s): %s x %d @ Rs %.2f%s",
                self.mode, order_type_norm, symbol, quantity, price,
                f" (Limit: Rs {limit_price:.2f})" if limit_price else "",
            )
        else:
            logger.info(
                "[%s] Executing BUY TO COVER (%s / %s): %s x %d @ Rs %.2f%s",
                self.mode, reason, order_type_norm, symbol, quantity, price,
                f" (Limit: Rs {limit_price:.2f})" if limit_price else "",
            )

        if self.mode == "PAPER":
            paper_oid = f"PAPER_{side}_{symbol}"
            order: Dict[str, Any] = {
                "order_id": paper_oid,
                "mode": "PAPER",
                "symbol": symbol,
                "transaction_type": side,
                "quantity": quantity,
                "order_type": order_type_norm,
                "limit_price": limit_price,
                "fill_price": price,
                "filled_quantity": quantity,
                "pending_quantity": 0,
                "product": product or self.product,
                "status": "COMPLETE",
            }
            if reason is not None:
                order["reason"] = reason
            self._paper_orders[paper_oid] = order.copy()
            return order

        kite = self._require_kite()
        tx_type = kite.TRANSACTION_TYPE_SELL if side == "SELL" else kite.TRANSACTION_TYPE_BUY
        op_label = "SELL" if side == "SELL" else "BUY-TO-COVER"
        op_key = "SELL" if side == "SELL" else "BUY_TO_COVER"
        params = self._build_live_order_params(
            symbol=symbol,
            transaction_type=tx_type,
            quantity=quantity,
            order_type_norm=order_type_norm,
            limit_price=limit_price,
            product=product,
        )

        slices = self._split_freeze_quantities(quantity, symbol, lot_size=self.lot_size)
        order_ids: list[str] = []
        try:
            for idx, slice_qty in enumerate(slices):
                slice_params = dict(params, quantity=slice_qty)
                logger.info(
                    "[LIVE] Submitting %s order%s: %s x %d (OrderType: %s, LimitPrice: %s%s)",
                    op_label,
                    f" slice {idx + 1}/{len(slices)}" if len(slices) > 1 else "",
                    symbol, slice_qty, order_type_norm, limit_price,
                    f", Reason: {reason}" if reason is not None else "",
                )
                oid = self._submit_live_slice(f"{op_key} ({symbol})", slice_params, order_ids)
                order_ids.append(oid)
                logger.info(
                    "[LIVE] %s order placed successfully: %s x %d (Order ID: %s%s)",
                    op_label, symbol, slice_qty, oid,
                    f", Reason: {reason}" if reason is not None else "",
                )
            primary_id = order_ids[0]
            if len(order_ids) > 1:
                self.register_sliced_orders(primary_id, order_ids)
            res: Dict[str, Any] = {
                "order_id": primary_id,
                "mode": "LIVE",
                "symbol": symbol,
                "transaction_type": side,
                "quantity": quantity,
                "order_type": order_type_norm,
                "limit_price": limit_price,
                "fill_price": price,
                "status": "SUBMITTED",
            }
            if reason is not None:
                res["reason"] = reason
            if len(order_ids) > 1:
                res["order_ids"] = order_ids
            return res
        except Exception as e:
            self._handle_slice_error(
                exc=e,
                side=side,
                symbol=symbol,
                price=price,
                product=product,
                order_ids=order_ids,
                total_slices=len(slices),
                rollback_on_slice_error=rollback_on_slice_error,
            )
            logger.exception(
                "[LIVE] Failed to place %s order for %s (qty: %d%s): %s",
                op_label, symbol, quantity,
                f", reason: {reason}" if reason is not None else f", type: {order_type_norm}",
                e,
            )
            raise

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
        """
        Sells an option leg (entry).
        If order_type is LIMIT, places a marketable limit order below LTP (by buffer_pct / min_buffer_rs)
        to prevent freak-trade execution while guaranteeing immediate fill against the bid.
        """
        return self._execute_sliced_order(
            side="SELL",
            symbol=symbol,
            quantity=quantity,
            price=price,
            reason=None,
            order_type=order_type,
            buffer_pct=buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=tick_size,
            rollback_on_slice_error=rollback_on_slice_error,
        )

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
        """Buys an option leg (e.g. protective spread wing)."""
        return self.buy_to_cover(
            symbol=symbol,
            quantity=quantity,
            price=price,
            reason=reason,
            order_type=order_type,
            buffer_pct=buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=tick_size,
        )

    def buy_to_cover(
        self,
        symbol: str,
        quantity: int,
        price: float,
        reason: str = "EXIT",
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Buys back an open short option leg (exit on SL, target, or cutoff).
        If order_type is LIMIT, places a marketable limit order above LTP (by buffer_pct / min_buffer_rs)
        to guarantee execution against the ask while preventing execution at extreme freak prices.
        """
        return self._execute_sliced_order(
            side="BUY",
            symbol=symbol,
            quantity=quantity,
            price=price,
            reason=reason,
            order_type=order_type,
            buffer_pct=buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            tick_size=tick_size,
            rollback_on_slice_error=False,
        )

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        """
        Retrieves real-time status of an order.
        Returns:
            {
                "order_id": str,
                "status": "COMPLETE" | "OPEN" | "CANCELLED" | "REJECTED" | "UNKNOWN",
                "filled_quantity": int,
                "pending_quantity": int,
                "average_price": float,
                "status_message": Optional[str]
            }
        """
        if self.mode == "PAPER":
            order_info = self._paper_orders.get(order_id)
            if order_info:
                return {
                    "order_id": order_id,
                    "status": order_info.get("status", "COMPLETE"),
                    "filled_quantity": order_info.get("filled_quantity", order_info.get("quantity", 0)),
                    "pending_quantity": order_info.get("pending_quantity", 0),
                    "average_price": float(order_info.get("fill_price", 0.0)),
                    "status_message": order_info.get("status_message")
                }
            # Unknown paper order: report UNKNOWN, not COMPLETE/0. Callers treat a terminal
            # COMPLETE with filled_quantity 0 as "nothing happened" and may re-send the order.
            return {
                "order_id": order_id,
                "status": "UNKNOWN",
                "filled_quantity": 0,
                "pending_quantity": 0,
                "average_price": 0.0,
                "status_message": "Unknown paper order id",
            }

        with self._kite_lock:
            child_ids = list(self._sliced_orders.get(order_id, []))
        if len(child_ids) > 1:
            child_statuses = [self._get_single_order_status(cid) for cid in child_ids]
            total_filled = sum(s["filled_quantity"] for s in child_statuses)
            total_pending = sum(s["pending_quantity"] for s in child_statuses)
            weighted_val = sum(s["filled_quantity"] * s["average_price"] for s in child_statuses)
            avg_px = round(weighted_val / total_filled, 2) if total_filled > 0 else 0.0
            raw_states = [str(s["status"]).upper() for s in child_statuses]
            terminal_states = {"COMPLETE", "CANCELLED", "REJECTED"}
            if all(st == "COMPLETE" for st in raw_states):
                agg_status = "COMPLETE"
            elif any(st not in terminal_states and st not in ("ERROR", "UNKNOWN") for st in raw_states):
                agg_status = "OPEN"
            elif "ERROR" in raw_states:
                agg_status = "ERROR"
            elif "UNKNOWN" in raw_states:
                agg_status = "UNKNOWN"
            elif any(st == "REJECTED" for st in raw_states):
                agg_status = "REJECTED"
            else:
                agg_status = "CANCELLED"
            msgs = [s["status_message"] for s in child_statuses if s.get("status_message")]
            return {
                "order_id": order_id,
                "status": agg_status,
                "filled_quantity": total_filled,
                "pending_quantity": total_pending,
                "average_price": avg_px,
                "status_message": "; ".join(msgs) if msgs else None,
            }
        return self._get_single_order_status(order_id)

    def _get_single_order_status(self, order_id: str) -> Dict[str, Any]:
        try:
            history = self._call_kite_with_token_retry(
                f"order_history({order_id})",
                lambda: self._require_kite().order_history(order_id),
            )
            if not isinstance(history, list) or not history or not isinstance(history[-1], dict):
                return {
                    "order_id": order_id,
                    "status": "UNKNOWN",
                    "filled_quantity": 0,
                    "pending_quantity": 0,
                    "average_price": 0.0,
                    "status_message": None
                }
            latest = history[-1]
            return {
                "order_id": order_id,
                "status": latest.get("status", "UNKNOWN"),
                "filled_quantity": int(latest.get("filled_quantity") or 0),
                "pending_quantity": int(latest.get("pending_quantity") or 0),
                "average_price": float(latest.get("average_price") or 0.0),
                "status_message": latest.get("status_message")
            }
        except Exception as e:
            from kite.client import is_token_error
            if is_token_error(e):
                raise
            logger.exception("[LIVE] Error fetching order status for %s: %s", order_id, e)
            return {
                "order_id": order_id,
                "status": "ERROR",
                "filled_quantity": 0,
                "pending_quantity": 0,
                "average_price": 0.0,
                "status_message": str(e)
            }

    def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
        """
        Cancels an open or pending order (and any freeze-limit slices) on the exchange.
        """
        logger.info("[%s] Cancelling order: %s", self.mode, order_id)
        if self.mode == "PAPER":
            if order_id in self._paper_orders:
                self._paper_orders[order_id]["status"] = "CANCELLED"
                self._paper_orders[order_id]["pending_quantity"] = 0
            return True

        with self._kite_lock:
            targets = list(self._sliced_orders.get(order_id, [order_id]))
        all_ok = True
        for oid in targets:
            try:
                self._call_kite_with_token_retry(
                    f"cancel_order({oid})",
                    lambda target_oid=oid: self._require_kite().cancel_order(variety=variety, order_id=target_oid),
                )
                logger.info("[LIVE] Cancel request sent successfully for order: %s", oid)
            except Exception as e:
                from kite.client import is_token_error
                if is_token_error(e):
                    raise
                logger.exception("[LIVE] Failed to cancel order %s: %s", oid, e)
                all_ok = False
        return all_ok
