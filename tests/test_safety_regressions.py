"""Regression tests for safety-critical defects found during code review.

Each test pins a specific failure mode that previously lost money silently:
abandoned naked shorts, booked-but-failed exits, dead guards, and fabricated fills.
"""

from __future__ import annotations

import inspect
import json
from datetime import datetime, time, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from strategy.order_manager import OrderManager
from strategy.stock_swing.config import StockSwingConfig
from strategy.stock_swing.desk import StockSwingDesk
from strategy.stock_swing.order_manager import StockOrderManager
from strategy.strangle_desk import StrangleDesk

IST = ZoneInfo("Asia/Kolkata")


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- strangle desk


def test_strangle_reopens_residual_short_after_aborted_entry(tmp_path):
    """A leg still short at the broker after an abort must be re-adopted for management."""
    desk = StrangleDesk(order_manager=OrderManager(mode="PAPER"), state_file=tmp_path / "s.json", notifier=None)
    state = {
        "status": "ABORTED",
        "date": _today(),
        "mode": "PAPER",
        "ce": {"symbol": "NIFTY26DEC25000CE", "strike": 25000.0, "status": "CANCELLED", "order_id": "O1"},
        "pe": {},
        "quantity": 0,
    }
    net_map = {"NIFTY26DEC25000CE": {"quantity": -130, "average_price": 42.5, "product": "MIS"}}

    assert desk._reopen_residual_legs(state, net_map) is True
    assert state["status"] == "OPEN"
    assert state["ce"]["status"] == "OPEN"
    assert state["ce"]["entry_price"] == 42.5
    assert state["ce"]["sl_price"] > state["ce"]["entry_price"]
    assert state["quantity"] == 130


def test_strangle_empty_broker_positions_do_not_close_legs(tmp_path):
    """An empty positions() payload must not be read as 'both legs are flat'."""
    kite = MagicMock()
    kite.positions.return_value = {"net": []}
    desk = StrangleDesk(order_manager=OrderManager(mode="LIVE", kite=kite), state_file=tmp_path / "s.json", notifier=None)
    state = {
        "status": "OPEN",
        "date": _today(),
        "ce": {"symbol": "CE1", "status": "OPEN", "entry_price": 30.0},
        "pe": {"symbol": "PE1", "status": "OPEN", "entry_price": 30.0},
        "quantity": 65,
    }

    out = desk.reconcile_with_broker(kite=kite, state=state)

    assert out["status"] == "OPEN"
    assert out["ce"]["status"] == "OPEN"
    assert out["pe"]["status"] == "OPEN"


class _SliceFailureOrderManager:
    """buy_to_cover that partially fills one slice and then raises."""

    mode = "LIVE"
    product = "MIS"

    def __init__(self) -> None:
        self.kite = None
        self.status_calls = []

    def buy_to_cover(self, *args, **kwargs):
        err = RuntimeError("second freeze slice rejected")
        err.placed_order_ids = ["SLICE1"]
        raise err

    def get_order_status(self, order_id):
        self.status_calls.append(order_id)
        return {"status": "COMPLETE", "filled_quantity": 260, "average_price": 40.0}


def test_strangle_partial_exit_recorded_so_retry_cannot_over_buy(tmp_path):
    """If a sliced exit partly fills and then fails, the filled qty must be persisted."""
    om = _SliceFailureOrderManager()
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "s.json", notifier=None)
    state = {"ce": {"status": "OPEN", "symbol": "X", "entry_price": 30.0, "exit_filled_qty": 0}}

    ok = desk._safe_exit_leg("ce", "X", 650, 55.0, "STOP_LOSS", "LIMIT", 0.05, state)

    assert ok is False
    assert om.status_calls == ["SLICE1"]
    assert state["ce"]["exit_filled_qty"] == 260
    assert state["ce"]["exit_price"] == 40.0


def test_strangle_scheduler_accepts_cli_flags():
    """`--no-regime-filter` used to crash the daemon: run_scheduler lacked the parameter."""
    params = inspect.signature(StrangleDesk.run_scheduler).parameters
    assert "enforce_regime" in params
    assert "check_market_hours" in params
    assert "skip_event_days" in params
    assert "regime" not in inspect.signature(StrangleDesk.run_scheduler).parameters


# --------------------------------------------------------------------------- ORB desk


def test_orb_fetch_ltp_returns_zero_for_missing_quote():
    from strategy.directional_orb_desk import DirectionalOrbDesk

    desk = object.__new__(DirectionalOrbDesk)
    kite = MagicMock()
    kite.ltp.return_value = {}
    assert desk._fetch_ltp(kite, "NFO:SOMETHING") == 0.0


def test_orb_direction_normalisation_maps_classifier_vocabulary():
    from strategy.directional_orb_desk import DirectionalOrbDesk

    assert DirectionalOrbDesk._normalise_direction("BULLISH") == "BULL"
    assert DirectionalOrbDesk._normalise_direction("BEARISH") == "BEAR"
    assert DirectionalOrbDesk._normalise_direction("bullish") == "BULL"
    assert DirectionalOrbDesk._normalise_direction("NEUTRAL") is None
    assert DirectionalOrbDesk._normalise_direction(None) is None


def test_orb_eod_exit_fires_even_when_quote_fetch_fails():
    """The 15:15 square-off must never depend on a working quote."""
    from strategy.directional_orb_desk import DirectionalOrbDesk

    desk = object.__new__(DirectionalOrbDesk)
    desk.mode = "PAPER"
    desk.state = {
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC25000CE",
        "entry_price": 50.0,
        "quantity": 65,
        "current_ltp": 48.0,
        "trailed_to_cost": False,
        "direction": "BULL",
    }
    desk.save_state = MagicMock()
    desk.exit_position = MagicMock()
    desk.reconcile_positions = MagicMock(return_value=True)
    desk._fetch_ltp = MagicMock(side_effect=RuntimeError("quote endpoint down"))

    now = datetime(2026, 11, 30, 15, 20, tzinfo=IST)
    desk.step(kite=MagicMock(), instruments=[], now_dt=now, exit_cutoff_time=time(15, 15))

    desk.exit_position.assert_called_once()
    assert desk.exit_position.call_args.args[1] == "EOD_CUTOFF"


# --------------------------------------------------------------------------- order manager


def test_unknown_paper_order_is_unknown_not_complete():
    om = OrderManager(mode="PAPER")
    status = om.get_order_status("NOT_AN_ORDER")
    assert status["status"] == "UNKNOWN"
    assert status["filled_quantity"] == 0


# --------------------------------------------------------------------------- stock swing desk


def _swing_desk_with_exit(tmp_path) -> StockSwingDesk:
    cfg = StockSwingConfig(
        total_capital=1_000_000.0,
        risk_pct=0.02,
        max_positions=3,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "universe.json"),
    )
    (tmp_path / "universe.json").write_text(json.dumps(["AAA"]), encoding="utf-8")
    desk = StockSwingDesk(config=cfg)
    desk._reconcile_live_holdings = MagicMock(return_value=[])
    desk.scanner = MagicMock()
    desk.scanner.scan.return_value = {
        "regime_ok": True,
        "nifty_close": 24000.0,
        "nifty_ema50": 23500.0,
        "exits": [{"symbol": "AAA", "ltp": 100.0, "exit_reason": "STOP_LOSS", "days_held": 2}],
        "holds": [],
        "candidates": [],
    }
    desk.state["positions"] = {
        "AAA": {
            "symbol": "AAA",
            "quantity": 100,
            "entry_price": 110.0,
            "sl_price": 100.0,
            "risk_per_share": 10.0,
            "entry_date": "2026-11-20",
            "days_held": 2,
            "gtt_id": "111",
        }
    }
    desk.state["cash"] = 500_000.0
    return desk


def test_swing_failed_sell_keeps_gtt_stop(tmp_path):
    """The broker stop must survive a failed sell, otherwise the position is naked."""
    desk = _swing_desk_with_exit(tmp_path)
    om = MagicMock()
    om.execute_sell.return_value = {"status": "FAILED", "reason": "rejected by exchange"}
    desk.order_manager = om

    res = desk.execute_daily_rebalance()

    om.delete_gtt_sl.assert_not_called()
    assert any("SELL AAA" in e for e in res["errors"])


def test_swing_partial_sell_rearms_gtt_for_remainder(tmp_path):
    desk = _swing_desk_with_exit(tmp_path)
    om = MagicMock()
    om.execute_sell.return_value = {"status": "PARTIAL", "price": 100.0, "quantity": 40}
    om.place_gtt_sl.return_value = "222"
    desk.order_manager = om

    res = desk.execute_daily_rebalance()

    om.delete_gtt_sl.assert_called_once_with("111")
    om.place_gtt_sl.assert_called_once()
    assert desk.state["positions"]["AAA"]["quantity"] == 60
    assert desk.state["positions"]["AAA"]["gtt_id"] == "222"
    assert res["errors"]


def test_swing_sell_refuses_when_symbol_absent_from_holdings(tmp_path):
    """Absent from holdings means zero held - never send the unverified quantity."""
    cfg = StockSwingConfig(state_file=str(tmp_path / "s.json"), universe_file=str(tmp_path / "u.json"), mode="LIVE")
    kite = MagicMock()
    kite.holdings.return_value = []
    kite.place_order = MagicMock()
    om = StockOrderManager(cfg, kite_client=kite)

    res = om.execute_sell("AAA", 100, 50.0)

    assert res["status"] == "FAILED"


def test_orb_exit_skips_order_when_broker_already_flat(tmp_path):
    """ORB LIVE exit must check broker positions first and skip buy_to_cover if already flat."""
    from strategy.directional_orb_desk import DirectionalOrbDesk

    kite = MagicMock()
    kite.ltp.return_value = {"NFO:NIFTY26DEC0825750CE": {"last_price": 120.0}}
    kite.positions.return_value = {"net": []}

    om = OrderManager(mode="LIVE", kite=kite)
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "orb.json")
    desk.state.update({
        "date": "2026-12-02",
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC0825750CE",
        "direction": "BEAR",
        "opt_type": "CE",
        "lots": 2,
        "quantity": 130,
        "entry_price": 160.0,
        "current_ltp": 120.0,
    })

    pnl = desk.exit_position(kite=kite, reason="EOD_CUTOFF", order_type="MARKET")
    assert pnl == 5200.0
    assert desk.state["status"] == "CLOSED"
    assert desk.state["exit_reason"] == "BROKER_RECONCILED"
    kite.place_order.assert_not_called()


def test_strangle_exit_skips_order_when_broker_already_flat(tmp_path):
    """Strangle LIVE exit must check broker positions first and skip buy_to_cover if already flat."""
    kite = MagicMock()
    kite.positions.return_value = {"net": []}

    om = OrderManager(mode="LIVE", kite=kite)
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "strangle.json")
    state = {
        "date": "2026-12-02",
        "status": "OPEN",
        "ce": {"symbol": "NIFTY26DEC0826000CE", "status": "OPEN", "entry_price": 50.0},
        "pe": {"symbol": "NIFTY26DEC0825500PE", "status": "OPEN", "entry_price": 50.0},
    }

    ok = desk._safe_exit_leg(
        leg_name="ce",
        symbol="NIFTY26DEC0826000CE",
        qty=130,
        exit_price=40.0,
        reason="EOD_CUTOFF",
        order_type="MARKET",
        limit_buffer_pct=0.05,
        state=state,
    )
    assert ok is True
    assert state["ce"]["status"] == "CLOSED"
    assert state["ce"]["exit_reason"] == "BROKER_RECONCILED"
    kite.place_order.assert_not_called()
    kite.place_order.assert_not_called()


def test_orb_pending_entry_adopts_broker_short():
    """An unconfirmed entry that actually filled must be adopted, not left IDLE."""
    from strategy.directional_orb_desk import DirectionalOrbDesk

    desk = object.__new__(DirectionalOrbDesk)
    desk.mode = "LIVE"
    desk.state = {"symbol": "NFO:NIFTY26DEC25000CE", "quantity": 0, "entry_price": 0.0}
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [{"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -65, "average_price": 41.5}]
    }

    assert desk._adopt_broker_short(kite, "NFO:NIFTY26DEC25000CE") == 65
    assert desk.state["quantity"] == 65
    assert desk.state["entry_price"] == 41.5


def test_orb_pending_entry_reverts_to_idle_when_broker_confirms_flat():
    from strategy.directional_orb_desk import DirectionalOrbDesk

    desk = object.__new__(DirectionalOrbDesk)
    desk.mode = "LIVE"
    desk.state = {"status": "ENTRY_PENDING", "symbol": "NFO:X", "quantity": 65, "entry_price": 40.0}
    desk.save_state = MagicMock()
    kite = MagicMock()
    kite.positions.return_value = {"net": []}

    assert desk.step(kite=kite, instruments=[], now_dt=datetime(2026, 11, 30, 11, 0)) == "IDLE"
    assert desk.state["status"] == "IDLE"


def test_swing_zero_fill_complete_is_not_treated_as_filled(tmp_path):
    """A COMPLETE row with 0 filled qty must not be turned into a phantom position."""
    cfg = StockSwingConfig(state_file=str(tmp_path / "s.json"), universe_file=str(tmp_path / "u.json"), mode="LIVE")
    kite = MagicMock()
    kite.holdings.return_value = [{"tradingsymbol": "AAA", "quantity": 100, "t1_quantity": 0}]
    kite.orders.return_value = [{"order_id": "O1", "status": "COMPLETE", "filled_quantity": 0, "average_price": 0.0}]
    om = StockOrderManager(cfg, kite_client=kite)

    res = om.execute_sell("AAA", 100, 50.0)

    assert res["status"] == "FAILED"


def test_orb_exit_skips_order_when_broker_already_flat(tmp_path):
    """ORB LIVE exit must check broker positions first and skip buy_to_cover if already flat."""
    from strategy.directional_orb_desk import DirectionalOrbDesk

    kite = MagicMock()
    kite.ltp.return_value = {"NFO:NIFTY26DEC0825750CE": {"last_price": 120.0}}
    kite.positions.return_value = {"net": []}

    om = OrderManager(mode="LIVE", kite=kite)
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "orb.json")
    desk.state.update({
        "date": "2026-12-02",
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC0825750CE",
        "direction": "BEAR",
        "opt_type": "CE",
        "lots": 2,
        "quantity": 130,
        "entry_price": 160.0,
        "current_ltp": 120.0,
    })

    pnl = desk.exit_position(kite=kite, reason="EOD_CUTOFF", order_type="MARKET")
    assert pnl == 5200.0
    assert desk.state["status"] == "CLOSED"
    assert desk.state["exit_reason"] == "BROKER_RECONCILED"
    kite.place_order.assert_not_called()


def test_strangle_exit_skips_order_when_broker_already_flat(tmp_path):
    """Strangle LIVE exit must check broker positions first and skip buy_to_cover if already flat."""
    kite = MagicMock()
    kite.positions.return_value = {"net": []}

    om = OrderManager(mode="LIVE", kite=kite)
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "strangle.json")
    state = {
        "date": "2026-12-02",
        "status": "OPEN",
        "ce": {"symbol": "NIFTY26DEC0826000CE", "status": "OPEN", "entry_price": 50.0},
        "pe": {"symbol": "NIFTY26DEC0825500PE", "status": "OPEN", "entry_price": 50.0},
    }

    ok = desk._safe_exit_leg(
        leg_name="ce",
        symbol="NIFTY26DEC0826000CE",
        qty=130,
        exit_price=40.0,
        reason="EOD_CUTOFF",
        order_type="MARKET",
        limit_buffer_pct=0.05,
        state=state,
    )
    assert ok is True
    assert state["ce"]["status"] == "CLOSED"
    assert state["ce"]["exit_reason"] == "BROKER_RECONCILED"
    kite.place_order.assert_not_called()
