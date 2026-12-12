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
