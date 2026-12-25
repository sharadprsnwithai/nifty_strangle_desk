"""End-to-end integration tests with real OrderManager(mode='LIVE') + FakeBrokerKite."""
from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from kiteconnect.exceptions import InputException, TokenException

from strategy.mcx_goldm_5pm_buyer import (
    Mcx5pmBuyerConfig,
    McxGoldm5pmBuyerDesk,
)
from strategy.mcx_goldm_5pm_buyer.signals import IST
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore


def _make_instruments(fut_expiry: date, opt_expiry: date) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = [
        {
            "exchange": "MCX",
            "segment": "MCX-FUT",
            "name": "GOLDM",
            "instrument_type": "FUT",
            "tradingsymbol": "GOLDM27FEBFUT",
            "instrument_token": 99001,
            "expiry": fut_expiry,
            "strike": 0.0,
            "lot_size": 1,
        }
    ]
    for opt_t in ("CE", "PE"):
        for k in (129500.0, 130000.0, 130500.0):
            rows.append(
                {
                    "exchange": "MCX",
                    "segment": "MCX-OPT",
                    "name": "GOLDM",
                    "instrument_type": opt_t,
                    "tradingsymbol": f"GOLDM27JAN{int(k)}{opt_t}",
                    "instrument_token": int(k) + (1 if opt_t == "CE" else 2),
                    "expiry": opt_expiry,
                    "strike": k,
                    "lot_size": 1,
                }
            )
    return rows


def _make_uptrend_bars(up_to_close_dt: datetime, n: int = 110) -> List[Dict[str, Any]]:
    start = up_to_close_dt - timedelta(minutes=15 * n)
    bars: List[Dict[str, Any]] = []
    for i in range(n):
        c = 128000.0 + i * 20.0
        o = c - 10.0
        bars.append(
            {
                "date": start + timedelta(minutes=15 * i),
                "open": o,
                "high": c + 5.0,
                "low": o - 5.0,
                "close": c,
                "volume": 100,
            }
        )
    return bars


class FakeBrokerKite:
    """In-memory simulated KiteConnect broker compatible with real OrderManager(mode='LIVE')."""

    EXCHANGE_NFO = "NFO"
    EXCHANGE_MCX = "MCX"
    PRODUCT_MIS = "MIS"
    PRODUCT_NRML = "NRML"
    PRODUCT_CNC = "CNC"
    VARIETY_REGULAR = "regular"
    VALIDITY_DAY = "DAY"
    TRANSACTION_TYPE_BUY = "BUY"
    TRANSACTION_TYPE_SELL = "SELL"
    ORDER_TYPE_LIMIT = "LIMIT"
    ORDER_TYPE_MARKET = "MARKET"

    def __init__(self, instruments: List[Dict[str, Any]], bars: List[Dict[str, Any]]) -> None:
        self._instruments = instruments
        self.bars = bars
        self.fut_ltp = 130100.0
        self.opt_quotes: Dict[str, Dict[str, Any]] = {
            "MCX:GOLDM27JAN130000CE": {
                "last_price": 2000.0,
                "oi": 500,
                "depth": {"buy": [{"price": 1995.0}], "sell": [{"price": 2000.0}]},
            }
        }
        self.placed_orders: List[Dict[str, Any]] = []
        self.orders_book: Dict[str, Dict[str, Any]] = {}
        self.net_positions: Dict[str, Dict[str, Any]] = {}
        self.cancelled_ids: List[str] = []
        self.hist_calls = 0
        self.place_order_hook: Optional[Callable[[Dict[str, Any], int], Optional[str]]] = None
        self.orders_hook: Optional[Callable[[], Optional[List[Dict[str, Any]]]]] = None
        self.order_history_hook: Optional[Callable[[str], Optional[List[Dict[str, Any]]]]] = None
        self.instruments_error: Optional[Exception] = None

    def instruments(self, exchange: str) -> List[Dict[str, Any]]:
        if self.instruments_error is not None:
            raise self.instruments_error
        return list(self._instruments)

    def ltp(self, symbols: Any) -> Dict[str, Any]:
        return {"MCX:GOLDM27FEBFUT": {"last_price": self.fut_ltp}}

    def quote(self, symbols: Any) -> Dict[str, Any]:
        if isinstance(symbols, str):
            symbols = [symbols]
        return {s: self.opt_quotes.get(s, {}) for s in symbols}

    def historical_data(self, token: int, start: Any, end: Any, interval: str) -> List[Dict[str, Any]]:
        self.hist_calls += 1
        return list(self.bars)

    def positions(self) -> Dict[str, Any]:
        return {"net": [dict(v) for v in self.net_positions.values()], "day": []}

    def orders(self) -> List[Dict[str, Any]]:
        if self.orders_hook is not None:
            override = self.orders_hook()
            if override is not None:
                return override
        return [dict(v) for v in self.orders_book.values()]

    def order_history(self, order_id: str) -> List[Dict[str, Any]]:
        if self.order_history_hook is not None:
            override = self.order_history_hook(order_id)
            if override is not None:
                return override
        row = self.orders_book.get(order_id)
        return [dict(row)] if row is not None else []

    def cancel_order(self, variety: str = "regular", order_id: str = "") -> str:
        self.cancelled_ids.append(order_id)
        row = self.orders_book.get(order_id)
        if row is not None and row["status"] not in ("COMPLETE", "REJECTED", "CANCELLED"):
            row["status"] = "CANCELLED"
            row["pending_quantity"] = 0
        return order_id

    def add_fill(
        self,
        order_id: str,
        tradingsymbol: str,
        tx_type: str,
        qty: int,
        fill_price: float,
        product: str = "NRML",
        order_type: str = "LIMIT",
        ts: Optional[datetime] = None,
    ) -> None:
        self.orders_book[order_id] = {
            "order_id": order_id,
            "exchange": "MCX",
            "tradingsymbol": tradingsymbol,
            "transaction_type": tx_type,
            "quantity": qty,
            "product": product,
            "order_type": order_type,
            "price": fill_price,
            "status": "COMPLETE",
            "filled_quantity": qty,
            "pending_quantity": 0,
            "average_price": fill_price,
            "order_timestamp": ts or datetime(2026, 12, 24, 16, 30, 5),
        }
        cur = self.net_positions.get(
            tradingsymbol,
            {"exchange": "MCX", "tradingsymbol": tradingsymbol, "product": product, "quantity": 0, "average_price": 0.0},
        )
        delta = qty if tx_type == "BUY" else -qty
        new_qty = cur["quantity"] + delta
        if delta > 0 and cur["quantity"] >= 0 and new_qty > 0:
            cur["average_price"] = round((cur["average_price"] * cur["quantity"] + fill_price * qty) / new_qty, 2)
        cur["quantity"] = new_qty
        self.net_positions[tradingsymbol] = cur

    def add_open_order(
        self,
        order_id: str,
        tradingsymbol: str,
        tx_type: str,
        qty: int,
        price: float,
        product: str = "NRML",
        order_type: str = "LIMIT",
        ts: Optional[datetime] = None,
    ) -> None:
        self.orders_book[order_id] = {
            "order_id": order_id,
            "exchange": "MCX",
            "tradingsymbol": tradingsymbol,
            "transaction_type": tx_type,
            "quantity": qty,
            "product": product,
            "order_type": order_type,
            "price": price,
            "status": "OPEN",
            "filled_quantity": 0,
            "pending_quantity": qty,
            "average_price": 0.0,
            "order_timestamp": ts or datetime(2026, 12, 24, 16, 30, 5),
        }

    def place_order(self, **params: Any) -> str:
        idx = len(self.placed_orders) + 1
        self.placed_orders.append(dict(params))
        if self.place_order_hook is not None:
            hook_oid = self.place_order_hook(dict(params), idx)
            if hook_oid is not None:
                return hook_oid
        oid = f"OID_{idx}"
        tx = params["transaction_type"]
        tsym = params["tradingsymbol"]
        qty = int(params["quantity"])
        px = float(params.get("price") or 2000.0)
        if tx == "SELL" and params.get("order_type") == "LIMIT" and px >= 2190.0:
            self.add_open_order(oid, tsym, tx, qty, px, product=params["product"], order_type="LIMIT")
        else:
            fill_px = 2000.0 if tx == "BUY" else (px if params.get("order_type") == "LIMIT" else 2050.0)
            self.add_fill(oid, tsym, tx, qty, fill_px, product=params["product"], order_type=params["order_type"])
        return oid


def test_live_e2e_submitted_to_tp_fill_ledger_and_slice_cleanup(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    kite = FakeBrokerKite(_make_instruments(date(2027, 2, 5), date(2027, 1, 25)), _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST)))

    buy_polls = [0]

    def _delayed_buy_history(oid: str) -> Optional[List[Dict[str, Any]]]:
        if oid == "OID_1":
            buy_polls[0] += 1
            if buy_polls[0] == 1:
                return [{"order_id": oid, "status": "OPEN", "filled_quantity": 0, "pending_quantity": 2, "average_price": 0.0}]
            kite.orders_book[oid]["status"] = "COMPLETE"
            kite.orders_book[oid]["filled_quantity"] = 2
            kite.orders_book[oid]["pending_quantity"] = 0
            kite.orders_book[oid]["average_price"] = 2000.0
            kite.net_positions["GOLDM27JAN130000CE"] = {
                "exchange": "MCX",
                "tradingsymbol": "GOLDM27JAN130000CE",
                "product": "NRML",
                "quantity": 2,
                "average_price": 2000.0,
            }
        return None

    def _submit_then_complete(params: Dict[str, Any], idx: int) -> Optional[str]:
        if params["transaction_type"] == "BUY":
            oid = f"OID_{idx}"
            kite.add_open_order(oid, params["tradingsymbol"], "BUY", int(params["quantity"]), float(params["price"]))
            return oid
        return None

    kite.order_history_hook = _delayed_buy_history
    kite.place_order_hook = _submit_then_complete
    slices_file = tmp_path / "slices.json"
    ledger_file = tmp_path / "ledger.csv"
    om = OrderManager(mode="LIVE", kite=kite, product="NRML", slice_state_file=slices_file)
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, tp_pct=0.10, state_file=str(tmp_path / "state.json"))
    desk = McxGoldm5pmBuyerDesk(kite=kite, order_manager=om, config=cfg, now_fn=lambda: clock[0], ledger_path=ledger_file)
    desk.executor.terminal_timeout_sec = 0.05
    desk.executor.poll_sleep_sec = 0.002

    res_ent = desk.step()
    assert res_ent["action"] == "ENTERED"
    assert desk.state.status == "OPEN"
    assert desk.state.tp_order_id == "OID_2"
    assert kite.placed_orders[1]["price"] == 2200.0  # resting TP buffer_pct=0.0

    # Simulate TP fill on exchange
    kite.add_fill("OID_2", "GOLDM27JAN130000CE", "SELL", 2, 2200.0)
    clock[0] = datetime(2026, 12, 24, 16, 40, 0, tzinfo=IST)
    res_tp = desk.step()
    assert res_tp["action"] == "EXITED"
    assert res_tp["reason"] == "TP_TARGET"
    assert desk.state.status == "IDLE"
    assert len(desk.state.closed_trades) == 1
    assert not slices_file.exists()
    with ledger_file.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["exit_reason"] == "TP_TARGET"


def test_live_e2e_timeout_cancel_and_market_escalation(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeBrokerKite(_make_instruments(date(2027, 2, 5), date(2027, 1, 25)), bars)

    def _entry_timeout_first(params: Dict[str, Any], idx: int) -> Optional[str]:
        if params["transaction_type"] == "BUY" and idx == 1:
            oid = "BUY_TO"
            kite.add_open_order(oid, params["tradingsymbol"], "BUY", int(params["quantity"]), float(params["price"]))
            return oid
        if params["transaction_type"] == "SELL" and params.get("order_type") == "LIMIT" and float(params["price"]) < 2190.0:
            oid = f"EX_TO_{idx}"
            kite.add_open_order(oid, params["tradingsymbol"], "SELL", int(params["quantity"]), float(params["price"]))
            return oid
        return None

    kite.place_order_hook = _entry_timeout_first
    om = OrderManager(mode="LIVE", kite=kite, product="NRML", slice_state_file=tmp_path / "slices.json")
    desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om,
        config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, tp_pct=0.10, state_file=str(tmp_path / "state.json")),
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "ledger.csv",
    )
    desk.executor.terminal_timeout_sec = 0.01
    desk.executor.poll_sleep_sec = 0.002

    # 1. Timed-out ENTRY cancels automatically and resets IDLE
    res_to = desk.step()
    assert res_to["action"] == "ENTRY_FAILED"
    assert "BUY_TO" in kite.cancelled_ids
    assert desk.state.status == "IDLE"

    # 2. Next entry (idx=2) fills cleanly; clear failure cooldown & signal marker
    desk._last_entry_fail_at = None
    desk.state.last_signal_bar_dt = ""
    assert desk.step()["action"] == "ENTERED"

    # 3. EMA_EXIT LIMIT times out -> cancelled -> retries immediately next poll with ORDER_TYPE_MARKET
    clock[0] = datetime(2026, 12, 24, 16, 45, 6, tzinfo=IST)
    kite.bars.append(
        {
            "date": datetime(2026, 12, 24, 16, 30, tzinfo=IST),
            "open": 130100.0,
            "high": 130100.0,
            "low": 124000.0,
            "close": 124000.0,
            "volume": 200,
        }
    )
    r_fail = desk.step()
    assert r_fail["action"] == "EXIT_FAILED"
    assert desk.state.status == "OPEN"

    clock[0] = datetime(2026, 12, 24, 16, 45, 11, tzinfo=IST)
    r_mkt = desk.step()
    assert r_mkt["action"] == "EXITED"
    assert r_mkt["reason"] == "EMA_EXIT"
    assert kite.placed_orders[-1]["order_type"] == "MARKET"


def test_live_e2e_input_exception_unconfirmed_tp_and_unconfirmed_exit_recovery(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    kite = FakeBrokerKite(_make_instruments(date(2027, 2, 5), date(2027, 1, 25)), _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST)))

    unconfirmed_exit_oid = "EX_UNACK_99"

    def _inject_input_exc(params: Dict[str, Any], idx: int) -> Optional[str]:
        if params["transaction_type"] == "SELL" and float(params.get("price") or 0.0) >= 2190.0:
            raise InputException("TP read timeout")
        if params["transaction_type"] == "SELL" and params.get("order_type") == "MARKET":
            # Broker actually filled it, but response timed out and orders() temporarily failed during _recover_unacked_order_id
            kite.add_fill(unconfirmed_exit_oid, params["tradingsymbol"], "SELL", int(params["quantity"]), 2060.0, order_type="MARKET")
            raise InputException("Exit read timeout")
        return None

    kite.place_order_hook = _inject_input_exc
    # During initial place_order recovery inside OrderManager, orders() returns [] once then normal afterward
    orders_calls = [0]

    def _delayed_orders() -> Optional[List[Dict[str, Any]]]:
        orders_calls[0] += 1
        if unconfirmed_exit_oid in kite.orders_book and orders_calls[0] == 1:
            return []
        return None

    kite.orders_hook = _delayed_orders

    om = OrderManager(mode="LIVE", kite=kite, product="NRML", slice_state_file=tmp_path / "slices.json")
    desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om,
        config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, tp_pct=0.10, state_file=str(tmp_path / "state.json")),
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "ledger.csv",
    )

    # Entry succeeds; place_tp_order hits InputException -> UNCONFIRMED_TP
    assert desk.step()["action"] == "ENTERED"
    assert desk.state.unresolved_order_side == "UNCONFIRMED_TP"

    # At 23:00 EOD, UNCONFIRMED_TP must NOT block exit_long; exit_long inspects orders(), clears UNCONFIRMED_TP,
    # submits MARKET exit -> hits InputException -> sets UNCONFIRMED_EXIT
    orders_calls[0] = 0
    clock[0] = datetime(2026, 12, 24, 23, 0, 5, tzinfo=IST)
    res_eod = desk.step()
    assert res_eod["action"] == "EXIT_FAILED"
    assert desk.state.unresolved_order_side == "UNCONFIRMED_EXIT"

    # Next poll resolves UNCONFIRMED_EXIT cleanly via kite.orders() + kite.positions() -> books RECOVERED_EXIT!
    clock[0] = datetime(2026, 12, 24, 23, 0, 10, tzinfo=IST)
    res_rec = desk.step()
    assert res_rec["action"] == "EXITED"
    assert res_rec["reason"] == "RECOVERED_EXIT"
    assert desk.state.status == "IDLE"
    assert desk.state.closed_trades[0]["exit_price"] == 2060.0


def test_live_e2e_multislice_150_failure_and_cross_restart_reload(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    kite = FakeBrokerKite(_make_instruments(date(2027, 2, 5), date(2027, 1, 25)), _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST)))

    # GOLDM freeze=100 -> lots=150 splits into slices [100, 50].
    # Slice 1 (100) fills immediately; slice 2 (50) hits InputException after landing on broker (delayed visibility).
    slice2_delayed = [True]

    def _slice_hook(params: Dict[str, Any], idx: int) -> Optional[str]:
        if params["transaction_type"] == "BUY" and int(params["quantity"]) == 50 and idx == 2:
            kite.add_fill("BUY_S2", params["tradingsymbol"], "BUY", 50, 2004.0)
            raise InputException("Slice 2 disconnect")
        return None

    def _orders_hook() -> Optional[List[Dict[str, Any]]]:
        if slice2_delayed[0]:
            return [dict(v) for k, v in kite.orders_book.items() if k != "BUY_S2"]
        return None

    kite.place_order_hook = _slice_hook
    kite.orders_hook = _orders_hook

    state_file = tmp_path / "state.json"
    slices_file = tmp_path / "slices.json"
    ledger_file = tmp_path / "ledger.csv"
    om1 = OrderManager(mode="LIVE", kite=kite, product="NRML", slice_state_file=slices_file)
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=150, tp_pct=0.10, state_file=str(state_file))
    desk1 = McxGoldm5pmBuyerDesk(kite=kite, order_manager=om1, config=cfg, now_fn=lambda: clock[0], ledger_path=ledger_file)
    desk1.executor.terminal_timeout_sec = 0.01
    desk1.executor.poll_sleep_sec = 0.002

    res1 = desk1.step()
    assert res1["action"] == "ENTRY_FAILED"
    assert desk1.state.unresolved_order_id == "OID_1"
    assert desk1.state.extra.get("_unconfirmed_extra_slice") == "UNCONFIRMED_ENTRY"

    # Restart process: brand-new OrderManager + McxGoldm5pmBuyerDesk loading state.json & slices.json,
    # and now kite.orders() shows BUY_S2 too!
    slice2_delayed[0] = False
    kite.place_order_hook = None
    clock[0] = datetime(2026, 12, 24, 16, 30, 15, tzinfo=IST)
    om2 = OrderManager(mode="LIVE", kite=kite, product="NRML", slice_state_file=slices_file)
    desk2 = McxGoldm5pmBuyerDesk(kite=kite, order_manager=om2, config=cfg, now_fn=lambda: clock[0], ledger_path=ledger_file)
    res2 = desk2.step()
    assert res2["action"] == "HOLD"
    assert desk2.state.status == "OPEN"
    assert desk2.state.filled_qty == 150
    assert desk2.state.trades_today == 1
    assert desk2.state.tp_order_id != ""
    # Resting TP for 150 lots also sliced [100, 50] and persisted to slices.json!
    saved_slices = JsonStateStore(slices_file).load()
    assert saved_slices is not None and len(saved_slices[desk2.state.tp_order_id]) == 2

    # Another restart while resting multi-slice TP is open -> TP fills -> cleans up state + slices.json!
    om3 = OrderManager(mode="LIVE", kite=kite, product="NRML", slice_state_file=slices_file)
    desk3 = McxGoldm5pmBuyerDesk(kite=kite, order_manager=om3, config=cfg, now_fn=lambda: clock[0], ledger_path=ledger_file)
    tp_children = list(om3._sliced_orders[desk3.state.tp_order_id])
    for child_oid, q in zip(tp_children, (100, 50)):
        kite.add_fill(child_oid, "GOLDM27JAN130000CE", "SELL", q, 2200.0)
    clock[0] = datetime(2026, 12, 24, 16, 40, 0, tzinfo=IST)
    res3 = desk3.step()
    assert res3["action"] == "EXITED"
    assert res3["reason"] == "TP_TARGET"
    assert desk3.state.status == "IDLE"
    assert desk3.state.closed_trades[0]["lots"] == 150
    assert not slices_file.exists()


def test_live_e2e_token_refresh_proactive_1600_and_morning_idle_skip(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 10, 0, 0, tzinfo=IST)]
    kite1 = FakeBrokerKite(_make_instruments(date(2027, 2, 5), date(2027, 1, 25)), _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST)))
    kite2 = FakeBrokerKite(_make_instruments(date(2027, 2, 5), date(2027, 1, 25)), _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST)))
    kite3 = FakeBrokerKite(_make_instruments(date(2027, 2, 5), date(2027, 1, 25)), _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST)))

    refresh_log: List[Any] = []
    next_kites = [kite2, kite3]

    def _refresher(cur_kite: Any, force_login: bool = False) -> Any:
        refresh_log.append((cur_kite, force_login))
        return next_kites.pop(0)

    om = OrderManager(mode="LIVE", kite=kite1, product="NRML", slice_state_file=tmp_path / "slices.json")
    desk = McxGoldm5pmBuyerDesk(
        kite=kite1,
        order_manager=om,
        config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(tmp_path / "state.json")),
        now_fn=lambda: clock[0],
        session_refresher=_refresher,
        ledger_path=tmp_path / "ledger.csv",
    )

    # Morning IDLE skips historical_data and does NOT trigger 16:00 refresh
    assert desk.step()["action"] == "IDLE"
    assert kite1.hist_calls == 0
    assert refresh_log == []

    # At 16:00 IST proactive refresh runs once and updates desk.kite + om.kite -> kite2
    clock[0] = datetime(2026, 12, 24, 16, 0, 5, tzinfo=IST)
    desk.step()
    assert len(refresh_log) == 1
    assert desk.kite is kite2
    assert om.kite is kite2

    # Later TokenException on kite2 triggers _call_kite refresh -> kite3 and recovers cleanly
    clock[0] = datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)
    desk._instruments_cache_date = None
    kite2.instruments_error = TokenException("token expired")
    res_rec = desk.step()
    assert len(refresh_log) == 2
    assert desk.kite is kite3
    assert om.kite is kite3
    assert res_rec["action"] == "ENTERED"
