import logging
from pathlib import Path
from typing import Any, Dict

from strategy.mcx_spreads.executor import McxSpreadExecutor
from strategy.mcx_spreads.models import SpreadPositionState
from strategy.mcx_spreads.signals import SpreadCandidate
from strategy.mcx_spreads.specs import get_mcx_spread_spec
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore


def _sample_candidate() -> SpreadCandidate:
    return SpreadCandidate(
        direction="BULL",
        opt_type="PE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        short_strike=128000.0,
        long_strike=124000.0,
        short_bid=2988.5,
        short_ask=2996.0,
        long_bid=1648.5,
        long_ask=1654.0,
        expected_credit=1334.5,
        spot=129056.0,
        ema20=127500.0,
        prev_ema20=127200.0,
        dte_cal=8,
    )


def test_executor_paper_entry_and_exit_sequencing(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager(mode="PAPER", product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store)
    state = SpreadPositionState()

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is True
    assert ent.long_fill == 1654.0
    assert ent.short_fill == 2988.5
    assert state.status == "OPEN"
    assert state.long_filled_qty == 2
    assert state.short_filled_qty == 2
    assert state.entry_credit == 1334.5

    ext = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext.ok is True
    assert ext.short_fill == 1400.0
    assert ext.long_fill == 750.0
    assert state.status == "IDLE"


def test_executor_rolls_back_long_wing_if_short_sell_fails(tmp_path: Path) -> None:
    class FailingShortOM(OrderManager):
        def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            if "128000PE" in symbol:
                raise RuntimeError("Margin shortfall")
            return super().sell(symbol, quantity, price, *args, **kwargs)

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = FailingShortOM(mode="PAPER", product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store)
    state = SpreadPositionState()

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is False
    assert "Margin shortfall" in (ent.error or "")
    assert state.status == "IDLE"
    assert state.long_filled_qty == 0


def test_executor_preserves_surviving_leg_on_partial_exit(tmp_path: Path) -> None:
    class PartialExitOM(OrderManager):
        def __init__(self) -> None:
            super().__init__(mode="PAPER", product="NRML")
            self.short_exit_calls = 0
            self.cancelled_oids: set[str] = set()

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            res = super().buy_to_cover(symbol, quantity, price, *args, **kwargs)
            self.short_exit_calls += 1
            oid = f"{res['order_id']}_{self.short_exit_calls}"
            res["order_id"] = oid
            self._paper_orders[oid] = dict(res)
            return res

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id.endswith("_1") and "128000PE" in order_id:
                status = "CANCELLED" if order_id in self.cancelled_oids else "OPEN"
                return {
                    "order_id": order_id,
                    "status": status,
                    "filled_quantity": 1,
                    "pending_quantity": 1 if status == "OPEN" else 0,
                    "average_price": 1400.0,
                    "status_message": "partial",
                }
            return super().get_order_status(order_id)

        def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
            self.cancelled_oids.add(order_id)
            return True

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = PartialExitOM()
    ex = McxSpreadExecutor(
        om,
        get_mcx_spread_spec("GOLDM"),
        store,
        fill_timeout_sec=0.05,
        poll_sleep_sec=0.01,
    )
    state = SpreadPositionState(
        status="OPEN",
        symbol="GOLDM",
        direction="BULL",
        opt_type="PE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        short_strike=128000.0,
        long_strike=124000.0,
        lots=2,
        long_filled_qty=2,
        short_filled_qty=2,
        short_entry_price=2988.5,
        long_entry_price=1654.0,
        entry_credit=1334.5,
    )

    ext1 = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext1.ok is False
    assert state.status == "EXITING_SHORT"
    assert state.short_filled_qty == 1
    assert state.long_filled_qty == 2
    persisted = store.load()
    assert persisted is not None
    assert persisted["short_filled_qty"] == 1
    assert persisted["long_filled_qty"] == 2

    # Next recovery poll completes remaining 1 short + 2 long cleanly
    ext2 = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext2.ok is True
    assert state.status == "IDLE"
    assert state.short_filled_qty == 0
    assert state.long_filled_qty == 0


def test_executor_defers_retry_while_prior_order_non_terminal(tmp_path: Path) -> None:
    class UnresolvedOrderOM(OrderManager):
        def __init__(self) -> None:
            super().__init__(mode="PAPER", product="NRML")
            self.buy_calls = 0
            self.resolve_now = False

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.buy_calls += 1
            res = super().buy_to_cover(symbol, quantity, price, *args, **kwargs)
            oid = f"{res['order_id']}_{self.buy_calls}"
            res["order_id"] = oid
            self._paper_orders[oid] = dict(res)
            return res

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id.endswith("_1"):
                if not self.resolve_now:
                    return {"order_id": order_id, "status": "OPEN", "filled_quantity": 0, "pending_quantity": 2, "average_price": 0.0}
                return {"order_id": order_id, "status": "CANCELLED", "filled_quantity": 1, "pending_quantity": 0, "average_price": 1400.0}
            return super().get_order_status(order_id)

        def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
            return False  # Simulate cancel failure / network delay

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = UnresolvedOrderOM()
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, fill_timeout_sec=0.05, poll_sleep_sec=0.01)
    state = SpreadPositionState(
        status="OPEN",
        symbol="GOLDM",
        direction="BULL",
        opt_type="PE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        lots=2,
        long_filled_qty=2,
        short_filled_qty=2,
    )

    # Poll 1: order 1 stays OPEN -> marked unresolved, zero double-submit
    ext1 = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="SL_100")
    assert ext1.ok is False
    assert state.unresolved_order_id.endswith("_1")
    assert om.buy_calls == 1

    # Poll 2 while still non-terminal: refuses to submit a duplicate order
    ext2 = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="SL_100")
    assert ext2.ok is False
    assert om.buy_calls == 1

    # Poll 3 after order 1 reaches terminal CANCELLED (1 filled @ 1400): reconciles and exits remaining 1 @ 1500 + 2 long
    om.resolve_now = True
    ext3 = ex.exit_spread(state, short_ask=1500.0, long_bid=750.0, reason="SL_100")
    assert ext3.ok is True
    assert om.buy_calls == 2
    assert ext3.short_fill == 1450.0
    assert ext3.long_fill == 750.0
    assert state.status == "IDLE"


def test_executor_emits_structured_info_and_warning_logs(tmp_path: Path, caplog: Any) -> None:
    class TimeoutThenCompleteOM(OrderManager):
        def __init__(self) -> None:
            super().__init__(mode="PAPER", product="NRML")
            self.calls = 0
            self.resolve_now = False

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            res = super().buy_to_cover(symbol, quantity, price, *args, **kwargs)
            if "128000PE" not in symbol:
                return res
            self.calls += 1
            oid = f"{res['order_id']}_T{self.calls}"
            res["order_id"] = oid
            self._paper_orders[oid] = dict(res)
            return res

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id.endswith("_T1"):
                if not self.resolve_now:
                    return {"order_id": order_id, "status": "OPEN", "filled_quantity": 0, "pending_quantity": 2, "average_price": 0.0}
                return {"order_id": order_id, "status": "COMPLETE", "filled_quantity": 2, "pending_quantity": 0, "average_price": 1400.0}
            return super().get_order_status(order_id)

        def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
            return False

    caplog.set_level(logging.INFO, logger="strategy.mcx_spreads.executor")
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = TimeoutThenCompleteOM()
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    state = SpreadPositionState()

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is True
    assert any("Starting BULL GOLDM entry" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("Long wing COMPLETE" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("Spread OPEN (GOLDM)" in r.message and r.levelno == logging.INFO for r in caplog.records)

    caplog.clear()
    ext = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_65")
    assert ext.ok is False
    assert any("timed out after" in r.message and r.levelno == logging.WARNING for r in caplog.records)
    assert any("Short exit unresolved" in r.message and r.levelno == logging.WARNING for r in caplog.records)

    caplog.clear()
    ext_retry = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_65")
    assert ext_retry.ok is False
    assert any("deferring retry" in r.message and r.levelno == logging.WARNING for r in caplog.records)

    caplog.clear()
    om.resolve_now = True
    ext_done = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_65")
    assert ext_done.ok is True
    assert any("Reconciled prior order" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("Short leg covered" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("Spread EXITED (TP_65)" in r.message and r.levelno == logging.INFO for r in caplog.records)


def test_unconfirmed_submit_short_adopts_live_position_without_stripping_hedge(tmp_path: Path) -> None:
    class UnconfirmedShortError(RuntimeError):
        unconfirmed_submit = True

    class FakeLiveKite:
        def positions(self) -> Dict[str, Any]:
            return {
                "net": [
                    {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "quantity": -2},
                    {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC124000PE", "quantity": 2},
                ]
            }

    class UnconfirmedShortOM(OrderManager):
        def __init__(self) -> None:
            super().__init__("PAPER", product="NRML")
            self.kite = FakeLiveKite()

        def sell(
            self,
            symbol: str,
            quantity: int,
            price: float,
            order_type: str = "LIMIT",
            buffer_pct: float = 0.05,
            min_buffer_rs: float = 0.25,
            product: str | None = None,
            tick_size: float = 0.05,
            rollback_on_slice_error: bool = True,
        ) -> Dict[str, Any]:
            if symbol == "MCX:GOLDM26DEC128000PE":
                raise UnconfirmedShortError("read timed out")
            return super().sell(
                symbol,
                quantity,
                price,
                order_type=order_type,
                buffer_pct=buffer_pct,
                min_buffer_rs=min_buffer_rs,
                product=product,
                tick_size=tick_size,
                rollback_on_slice_error=rollback_on_slice_error,
            )

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    ex = McxSpreadExecutor(UnconfirmedShortOM(), get_mcx_spread_spec("GOLDM"), store)
    state = SpreadPositionState()
    res = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert res.ok is True
    assert state.status == "OPEN"
    assert state.short_filled_qty == 2
    assert state.long_filled_qty == 2


def test_non_positive_entry_credit_triggers_immediate_exit(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    ex = McxSpreadExecutor(OrderManager("PAPER", product="NRML"), get_mcx_spread_spec("GOLDM"), store)
    state = SpreadPositionState()
    bad_cand = SpreadCandidate(
        direction="BULL",
        opt_type="PE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        short_strike=128000.0,
        long_strike=124000.0,
        short_bid=1500.0,
        short_ask=1510.0,
        long_bid=1648.5,
        long_ask=1654.0,
        expected_credit=-154.0,
        spot=129056.0,
        ema20=128000.0,
        prev_ema20=127900.0,
        dte_cal=8,
    )
    res = ex.enter_spread(state, bad_cand, lots=2)
    assert res.ok is False
    assert "Non-positive" in (res.error or "")
    assert state.status == "IDLE"


class _SimLiveKite:
    """Simulated Kite broker tracking net positions and order histories for LIVE executor tests."""

    EXCHANGE_MCX = "MCX"
    EXCHANGE_NFO = "NFO"
    PRODUCT_NRML = "NRML"
    PRODUCT_MIS = "MIS"
    VALIDITY_DAY = "DAY"
    VARIETY_REGULAR = "regular"
    ORDER_TYPE_LIMIT = "LIMIT"
    ORDER_TYPE_MARKET = "MARKET"
    TRANSACTION_TYPE_BUY = "BUY"
    TRANSACTION_TYPE_SELL = "SELL"

    def __init__(self, initial_positions: list[Dict[str, Any]] | None = None) -> None:
        self._seq = 0
        self.placed_orders: list[Dict[str, Any]] = []
        self._orders: Dict[str, Dict[str, Any]] = {}
        self.net_positions: list[Dict[str, Any]] = [dict(r) for r in (initial_positions or [])]
        self.always_empty_net = False
        self.fail_unconfirmed_buy_tsym: str | None = None

    def positions(self) -> Dict[str, Any]:
        if self.always_empty_net:
            return {"net": [], "day": []}
        return {"net": [dict(r) for r in self.net_positions], "day": []}

    def orders(self) -> list[Dict[str, Any]]:
        return list(self._orders.values())

    def place_order(self, **params: Any) -> str:
        tsym = str(params["tradingsymbol"])
        tx = str(params["transaction_type"])
        qty = int(params["quantity"])
        prod = str(params.get("product") or "NRML")
        if tx == "BUY" and self.fail_unconfirmed_buy_tsym == tsym:
            self.fail_unconfirmed_buy_tsym = None
            self._adjust_net_position(tsym, prod, qty)
            raise RuntimeError("socket read timeout after exchange accept")
        self._seq += 1
        oid = f"LIVE_{self._seq}"
        px = float(params.get("price") or 0.0)
        # Simulate realistic fill price at touch (undo buffer inside test assertions via avg map)
        fill_px = round(px / 1.02, 2) if tx == "BUY" and px > 0 else round(px / 0.98, 2)
        if tsym == "GOLDM26DEC128000PE" and tx == "BUY":
            fill_px = 1400.0
        elif tsym == "GOLDM26DEC124000PE" and tx == "SELL":
            fill_px = 750.0
        rec = {
            "order_id": oid,
            "tradingsymbol": tsym,
            "transaction_type": tx,
            "quantity": qty,
            "filled_quantity": qty,
            "pending_quantity": 0,
            "average_price": fill_px,
            "product": prod,
            "status": "COMPLETE",
        }
        self._orders[oid] = rec
        self.placed_orders.append(dict(rec))
        delta = qty if tx == "BUY" else -qty
        self._adjust_net_position(tsym, prod, delta)
        return oid

    def _adjust_net_position(self, tsym: str, prod: str, delta: int) -> None:
        for row in self.net_positions:
            if row["tradingsymbol"] == tsym and row.get("product", prod) == prod:
                row["quantity"] = int(row["quantity"]) + delta
                return
        self.net_positions.append({"exchange": "MCX", "tradingsymbol": tsym, "product": prod, "quantity": delta})

    def order_history(self, order_id: str) -> list[Dict[str, Any]]:
        rec = self._orders.get(order_id)
        return [dict(rec)] if rec else []

    def cancel_order(self, variety: str = "regular", order_id: str = "") -> str:
        return order_id


def test_live_exit_spread_closes_both_legs_when_broker_positions_open(tmp_path: Path) -> None:
    kite = _SimLiveKite(
        initial_positions=[
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "product": "NRML", "quantity": -2},
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC124000PE", "product": "NRML", "quantity": 2},
        ]
    )
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.1, poll_sleep_sec=0.01)
    state = SpreadPositionState(
        status="OPEN",
        mode="LIVE",
        symbol="GOLDM",
        direction="BULL",
        opt_type="PE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        short_strike=128000.0,
        long_strike=124000.0,
        lots=2,
        long_filled_qty=2,
        short_filled_qty=2,
        short_entry_price=2988.5,
        long_entry_price=1654.0,
        entry_credit=1334.5,
    )

    ext = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext.ok is True
    assert ext.short_fill == 1400.0
    assert ext.long_fill == 750.0
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite.placed_orders] == [
        ("GOLDM26DEC128000PE", "BUY", 2),
        ("GOLDM26DEC124000PE", "SELL", 2),
    ]
    assert {r["tradingsymbol"]: r["quantity"] for r in kite.net_positions} == {
        "GOLDM26DEC128000PE": 0,
        "GOLDM26DEC124000PE": 0,
    }
    assert state.status == "IDLE"
    assert state.short_filled_qty == 0
    assert state.long_filled_qty == 0


def test_live_exit_spread_handles_partial_external_close_mis_isolation_and_empty_net(tmp_path: Path) -> None:
    # 1. Partial reduction on short (-1 NRML, ignore -5 MIS noise) + full +2 NRML long
    kite1 = _SimLiveKite(
        initial_positions=[
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "product": "MIS", "quantity": -5},
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "product": "NRML", "quantity": -1},
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC124000PE", "product": "NRML", "quantity": 2},
        ]
    )
    store1 = JsonStateStore(tmp_path / "state1.json", enable_fallback=False)
    ex1 = McxSpreadExecutor(
        OrderManager("LIVE", kite=kite1, product="NRML"),
        get_mcx_spread_spec("GOLDM"),
        store1,
        product="NRML",
        fill_timeout_sec=0.1,
        poll_sleep_sec=0.01,
    )
    st1 = SpreadPositionState(
        status="OPEN",
        mode="LIVE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        lots=2,
        short_filled_qty=2,
        long_filled_qty=2,
    )
    ext1 = ex1.exit_spread(st1, short_ask=1400.0, long_bid=750.0, reason="SL_100")
    assert ext1.ok is True
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite1.placed_orders] == [
        ("GOLDM26DEC128000PE", "BUY", 1),
        ("GOLDM26DEC124000PE", "SELL", 2),
    ]
    assert st1.status == "IDLE"

    # 2. Short already flat at broker -> skip short buyback, still sell surviving 2 long lots
    kite2 = _SimLiveKite(
        initial_positions=[
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "product": "NRML", "quantity": 0},
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC124000PE", "product": "NRML", "quantity": 2},
        ]
    )
    ex2 = McxSpreadExecutor(
        OrderManager("LIVE", kite=kite2, product="NRML"),
        get_mcx_spread_spec("GOLDM"),
        JsonStateStore(tmp_path / "state2.json", enable_fallback=False),
        product="NRML",
        fill_timeout_sec=0.1,
        poll_sleep_sec=0.01,
    )
    st2 = SpreadPositionState(
        status="OPEN",
        mode="LIVE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        lots=2,
        short_filled_qty=2,
        long_filled_qty=2,
    )
    ext2 = ex2.exit_spread(st2, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext2.ok is True
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite2.placed_orders] == [
        ("GOLDM26DEC124000PE", "SELL", 2),
    ]
    assert st2.status == "IDLE"

    # 3. Empty net list fail-safe -> do NOT wipe quantities, proceed with full exit
    kite3 = _SimLiveKite()
    kite3.always_empty_net = True
    ex3 = McxSpreadExecutor(
        OrderManager("LIVE", kite=kite3, product="NRML"),
        get_mcx_spread_spec("GOLDM"),
        JsonStateStore(tmp_path / "state3.json", enable_fallback=False),
        product="NRML",
        fill_timeout_sec=0.1,
        poll_sleep_sec=0.01,
    )
    st3 = SpreadPositionState(
        status="OPEN",
        mode="LIVE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        lots=2,
        short_filled_qty=2,
        long_filled_qty=2,
    )
    ext3 = ex3.exit_spread(st3, short_ask=1400.0, long_bid=750.0, reason="EXPIRY_T_MINUS_1")
    assert ext3.ok is True
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite3.placed_orders] == [
        ("GOLDM26DEC128000PE", "BUY", 2),
        ("GOLDM26DEC124000PE", "SELL", 2),
    ]
    assert st3.status == "IDLE"


def test_live_enter_spread_rolls_back_unconfirmed_long_wing_fill(tmp_path: Path) -> None:
    kite = _SimLiveKite()
    kite.fail_unconfirmed_buy_tsym = "GOLDM26DEC124000PE"
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.1, poll_sleep_sec=0.01)
    state = SpreadPositionState(mode="LIVE")

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is False
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite.placed_orders] == [
        ("GOLDM26DEC124000PE", "SELL", 2),
    ]
    assert {r["tradingsymbol"]: r["quantity"] for r in kite.net_positions} == {"GOLDM26DEC124000PE": 0}
    assert state.status == "IDLE"
    assert state.long_filled_qty == 0


def test_live_unconfirmed_short_entry_resting_order_preserves_hedge_and_prevents_naked_short(tmp_path: Path) -> None:
    kite = _SimLiveKite()
    # Build two resting BUY/SELL scenarios cleanly by intercepting short SELL on entry
    orig_place = kite.place_order
    short_unconfirmed = {"armed": True}
    resting_open = {"active": True}

    def place_order_with_resting_short(**params: Any) -> str:
        tsym = str(params["tradingsymbol"])
        tx = str(params["transaction_type"])
        if tsym == "GOLDM26DEC128000PE" and tx == "SELL" and short_unconfirmed["armed"]:
            short_unconfirmed["armed"] = False
            kite._orders["RESTING_SHORT"] = {
                "order_id": "RESTING_SHORT",
                "tradingsymbol": tsym,
                "transaction_type": "SELL",
                "quantity": 2,
                "filled_quantity": 0,
                "pending_quantity": 2,
                "average_price": 0.0,
                "product": "NRML",
                "status": "OPEN",
                "order_timestamp": "2020-01-01 09:00:00",  # Bypass _recover_unacked_order_id 5s window
            }
            raise RuntimeError("read timeout while short SELL resting open")
        return orig_place(**params)

    def cancel_short(variety: str = "regular", order_id: str = "") -> str:
        if order_id == "RESTING_SHORT" and not resting_open["active"]:
            kite._orders["RESTING_SHORT"]["status"] = "CANCELLED"
            kite._orders["RESTING_SHORT"]["pending_quantity"] = 0
        return order_id

    kite.place_order = place_order_with_resting_short  # type: ignore[method-assign]
    kite.cancel_order = cancel_short  # type: ignore[method-assign]

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.05, poll_sleep_sec=0.01)
    state = SpreadPositionState(mode="LIVE")

    # Poll 1: short SELL resting OPEN and cancel did not confirm -> MUST NOT roll back long wing or reset state
    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is False
    assert state.unresolved_order_id == "UNCONFIRMED_ENTRY_SHORT"
    assert state.long_filled_qty == 2
    assert [(o["tradingsymbol"], o["transaction_type"]) for o in kite.placed_orders] == [
        ("GOLDM26DEC124000PE", "BUY"),
    ]

    # Poll 2: once resting short SELL cancels cleanly with 0 broker short -> reconciles and keeps surviving wing for exit
    resting_open["active"] = False
    resolved, _ = ex._reconcile_unresolved_order(state)
    assert resolved is True
    assert state.unresolved_order_id == ""
    assert state.short_filled_qty == 0
    assert state.long_filled_qty == 2


def test_live_unconfirmed_exit_short_resting_order_blocks_duplicate_buyback(tmp_path: Path) -> None:
    kite = _SimLiveKite(
        initial_positions=[
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "product": "NRML", "quantity": -2},
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC124000PE", "product": "NRML", "quantity": 2},
        ]
    )
    orig_place = kite.place_order
    armed = {"flag": True}
    cancel_allows_close = {"ok": False}

    def place_unconfirmed_buyback(**params: Any) -> str:
        tsym = str(params["tradingsymbol"])
        tx = str(params["transaction_type"])
        if tsym == "GOLDM26DEC128000PE" and tx == "BUY" and armed["flag"]:
            armed["flag"] = False
            kite._orders["RESTING_EXIT_S"] = {
                "order_id": "RESTING_EXIT_S",
                "tradingsymbol": tsym,
                "transaction_type": "BUY",
                "quantity": 2,
                "filled_quantity": 0,
                "pending_quantity": 2,
                "average_price": 0.0,
                "product": "NRML",
                "status": "OPEN",
                "order_timestamp": "2020-01-01 09:00:00",
            }
            raise RuntimeError("socket timeout during buy_to_cover")
        return orig_place(**params)

    def cancel_exit_s(variety: str = "regular", order_id: str = "") -> str:
        if order_id == "RESTING_EXIT_S" and cancel_allows_close["ok"]:
            kite._orders["RESTING_EXIT_S"]["status"] = "CANCELLED"
            kite._orders["RESTING_EXIT_S"]["pending_quantity"] = 0
        return order_id

    kite.place_order = place_unconfirmed_buyback  # type: ignore[method-assign]
    kite.cancel_order = cancel_exit_s  # type: ignore[method-assign]

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.05, poll_sleep_sec=0.01)
    state = SpreadPositionState(
        status="OPEN",
        mode="LIVE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        lots=2,
        long_filled_qty=2,
        short_filled_qty=2,
    )

    # Poll 1: buy_to_cover timed out while resting OPEN -> deferred UNCONFIRMED_EXIT_SHORT
    ext1 = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext1.ok is False
    assert state.unresolved_order_id == "UNCONFIRMED_EXIT_SHORT"
    assert kite.placed_orders == []

    # Poll 2 while resting exit is STILL OPEN: refuses duplicate buyback
    ext2 = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext2.ok is False
    assert kite.placed_orders == []

    # Poll 3 after resting exit cancelled cleanly -> retries short buyback + sells surviving long wing
    cancel_allows_close["ok"] = True
    ext3 = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext3.ok is True
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite.placed_orders] == [
        ("GOLDM26DEC128000PE", "BUY", 2),
        ("GOLDM26DEC124000PE", "SELL", 2),
    ]
    assert state.status == "IDLE"


def test_live_cancel_order_token_error_propagates_in_executor(tmp_path: Path) -> None:
    import pytest
    from kiteconnect.exceptions import TokenException

    class TokenCancelOM(OrderManager):
        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            return {"order_id": order_id, "status": "OPEN", "filled_quantity": 0, "pending_quantity": 2, "average_price": 0.0}

        def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
            raise TokenException("session expired")

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    ex = McxSpreadExecutor(TokenCancelOM("PAPER", product="NRML"), get_mcx_spread_spec("GOLDM"), store)
    state = SpreadPositionState(unresolved_order_id="ORD_1", unresolved_order_side="EXIT_SHORT")
    with pytest.raises(TokenException):
        ex._reconcile_unresolved_order(state)


def test_live_unconfirmed_exit_short_filled_records_fill_price(tmp_path: Path) -> None:
    kite = _SimLiveKite(
        initial_positions=[
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC128000PE", "product": "NRML", "quantity": -2},
            {"exchange": "MCX", "tradingsymbol": "GOLDM26DEC124000PE", "product": "NRML", "quantity": 2},
        ]
    )
    orig_place = kite.place_order
    armed = {"flag": True}

    def place_unconfirmed_filled_buyback(**params: Any) -> str:
        tsym = str(params["tradingsymbol"])
        tx = str(params["transaction_type"])
        if tsym == "GOLDM26DEC128000PE" and tx == "BUY" and armed["flag"]:
            armed["flag"] = False
            kite._adjust_net_position(tsym, "NRML", 2)  # Exchange filled buyback to 0 before timeout!
            raise RuntimeError("socket timeout after exchange fill")
        return orig_place(**params)

    kite.place_order = place_unconfirmed_filled_buyback  # type: ignore[method-assign]
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.05, poll_sleep_sec=0.01)
    state = SpreadPositionState(
        status="OPEN",
        mode="LIVE",
        short_tsym="MCX:GOLDM26DEC128000PE",
        long_tsym="MCX:GOLDM26DEC124000PE",
        lots=2,
        long_filled_qty=2,
        short_filled_qty=2,
        short_entry_price=2988.5,
        long_entry_price=1654.0,
        entry_credit=1334.5,
    )
    ext = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext.ok is True
    assert ext.short_fill == 1400.0
    assert ext.long_fill == 750.0
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite.placed_orders] == [
        ("GOLDM26DEC124000PE", "SELL", 2),
    ]
    assert state.status == "IDLE"


def test_live_unconfirmed_partial_short_entry_trims_excess_long_wing(tmp_path: Path) -> None:
    kite = _SimLiveKite()
    orig_place = kite.place_order
    armed = {"flag": True}

    def place_unconfirmed_partial_short(**params: Any) -> str:
        tsym = str(params["tradingsymbol"])
        tx = str(params["transaction_type"])
        if tsym == "GOLDM26DEC128000PE" and tx == "SELL" and armed["flag"]:
            armed["flag"] = False
            kite._adjust_net_position(tsym, "NRML", -1)  # 1 of 2 lots filled!
            raise RuntimeError("socket timeout after partial short fill")
        return orig_place(**params)

    kite.place_order = place_unconfirmed_partial_short  # type: ignore[method-assign]
    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.05, poll_sleep_sec=0.01)
    state = SpreadPositionState(mode="LIVE")

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is True
    assert state.status == "OPEN"
    assert state.lots == 1
    assert state.short_filled_qty == 1
    assert state.long_filled_qty == 1
    assert {r["tradingsymbol"]: r["quantity"] for r in kite.net_positions} == {
        "GOLDM26DEC124000PE": 1,
        "GOLDM26DEC128000PE": -1,
    }
    assert [(o["tradingsymbol"], o["transaction_type"], o["quantity"]) for o in kite.placed_orders] == [
        ("GOLDM26DEC124000PE", "BUY", 2),
        ("GOLDM26DEC124000PE", "SELL", 1),
    ]


def test_live_token_error_in_await_persists_unresolved_order_id(tmp_path: Path) -> None:
    from unittest.mock import patch
    import pytest
    from kiteconnect.exceptions import TokenException

    kite = _SimLiveKite()

    def token_on_history(_oid: str) -> list[Dict[str, Any]]:
        raise TokenException("expired during await")

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.05, poll_sleep_sec=0.01)
    state = SpreadPositionState(mode="LIVE")

    with patch.object(kite, "order_history", token_on_history), pytest.raises(TokenException):
        ex.enter_spread(state, _sample_candidate(), lots=2)
    persisted = store.load()
    assert persisted is not None
    assert persisted["unresolved_order_id"] == "LIVE_1"
    assert persisted["unresolved_order_side"] == "ENTRY_LONG"


def test_non_terminal_partial_rollback_does_not_double_subtract_cumulative_fill(tmp_path: Path) -> None:
    class PartialRollbackOM(OrderManager):
        def __init__(self) -> None:
            super().__init__("PAPER", product="NRML")
            self.rb_terminal = False

        def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            if "128000PE" in symbol:
                raise RuntimeError("short margin reject")
            res = super().sell(symbol, quantity, price, *args, **kwargs)
            res["order_id"] = "OID_RB_1"
            self._paper_orders["OID_RB_1"] = dict(res)
            return res

        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id == "OID_RB_1":
                return {
                    "order_id": "OID_RB_1",
                    "status": "CANCELLED" if self.rb_terminal else "OPEN",
                    "filled_quantity": 1,
                    "pending_quantity": 0 if self.rb_terminal else 1,
                    "average_price": 1648.5,
                }
            return super().get_order_status(order_id)

        def cancel_order(self, order_id: str, variety: str = "regular") -> bool:
            return False

    store = JsonStateStore(tmp_path / "state.json", enable_fallback=False)
    om = PartialRollbackOM()
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    state = SpreadPositionState()

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is False
    assert state.unresolved_order_id == "OID_RB_1"
    assert state.unresolved_order_side == "TRIM_LONG"
    assert state.long_filled_qty == 2  # Not subtracted while non-terminal

    om.rb_terminal = True
    resolved, _ = ex._reconcile_unresolved_order(state)
    assert resolved is True
    assert state.long_filled_qty == 1  # Subtracted exactly once, leaving surviving 1 lot tracked
    assert state.long_exit_filled_qty == 0
    assert state.long_exit_price == 0.0


def test_unconfirmed_and_deferred_trim_long_do_not_pollute_exit_price_and_promote_cleanly(tmp_path: Path) -> None:
    # Path A: Synchronous unconfirmed trim during partial short entry must keep long_exit_price == 0.0
    kite = _SimLiveKite()
    orig_place = kite.place_order
    orig_history = kite.order_history
    trim_unconfirmed = {"armed": True}

    def place_partial_short_and_unconfirmed_trim(**params: Any) -> str:
        tsym = str(params["tradingsymbol"])
        tx = str(params["transaction_type"])
        if tsym == "GOLDM26DEC128000PE" and tx == "SELL":
            oid = orig_place(**dict(params, quantity=1))
            kite._orders[oid]["status"] = "CANCELLED"
            kite._orders[oid]["pending_quantity"] = 0
            return oid
        if tsym == "GOLDM26DEC124000PE" and tx == "SELL" and trim_unconfirmed["armed"]:
            trim_unconfirmed["armed"] = False
            kite._adjust_net_position(tsym, "NRML", -1)
            raise RuntimeError("socket timeout during excess long trim")
        return orig_place(**params)

    kite.place_order = place_partial_short_and_unconfirmed_trim  # type: ignore[method-assign]
    kite.order_history = orig_history  # type: ignore[method-assign]

    store = JsonStateStore(tmp_path / "state_a.json", enable_fallback=False)
    om = OrderManager("LIVE", kite=kite, product="NRML")
    ex = McxSpreadExecutor(om, get_mcx_spread_spec("GOLDM"), store, product="NRML", fill_timeout_sec=0.05, poll_sleep_sec=0.01)
    state = SpreadPositionState(mode="LIVE")

    ent = ex.enter_spread(state, _sample_candidate(), lots=2)
    assert ent.ok is True
    assert state.status == "OPEN"
    assert state.lots == 1
    assert state.long_exit_filled_qty == 0
    assert state.long_exit_price == 0.0

    ext = ex.exit_spread(state, short_ask=1400.0, long_bid=750.0, reason="TP_50")
    assert ext.ok is True
    assert ext.short_fill == 1400.0
    assert ext.long_fill == 750.0

    # Path B: Deferred TRIM_LONG settling on Poll 2 promotes ENTERING_SHORT -> OPEN cleanly
    class DeferredTrimOM(OrderManager):
        def get_order_status(self, order_id: str) -> Dict[str, Any]:
            if order_id == "TRIM_1":
                return {"order_id": "TRIM_1", "status": "COMPLETE", "filled_quantity": 1, "pending_quantity": 0, "average_price": 1648.5}
            return super().get_order_status(order_id)

    store_b = JsonStateStore(tmp_path / "state_b.json", enable_fallback=False)
    ex_b = McxSpreadExecutor(DeferredTrimOM("PAPER", product="NRML"), get_mcx_spread_spec("GOLDM"), store_b)
    st_b = SpreadPositionState(
        status="ENTERING_SHORT",
        lots=2,
        long_filled_qty=2,
        short_filled_qty=1,
        long_entry_price=1654.0,
        short_entry_price=2988.5,
        unresolved_order_id="TRIM_1",
        unresolved_order_side="TRIM_LONG",
    )
    ok_b, _ = ex_b._reconcile_unresolved_order(st_b)
    assert ok_b is True
    assert st_b.status == "OPEN"
    assert st_b.lots == 1
    assert st_b.long_filled_qty == 1
    assert st_b.long_exit_filled_qty == 0
    assert st_b.long_exit_price == 0.0
    assert st_b.entry_credit == 1334.5
