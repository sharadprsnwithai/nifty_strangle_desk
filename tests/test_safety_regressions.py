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


def test_strangle_roll_untested_matches_date_expiry_and_rolls_atm(tmp_path):
    """_roll_untested_leg must match date expiry objects from Kite against string state['expiry']."""
    from datetime import date

    kite = MagicMock()
    kite.ltp.side_effect = lambda syms: (
        {"NSE:NIFTY 50": {"last_price": 25610.0}}
        if syms == ["NSE:NIFTY 50"]
        else {"NFO:NIFTY26D0825600CE": {"last_price": 120.0}}
    )
    kite.instruments.return_value = [
        {"name": "NIFTY", "instrument_type": "CE", "strike": 25600.0, "expiry": date(2026, 12, 8), "tradingsymbol": "NIFTY26D0825600CE"}
    ]
    om = OrderManager(mode="PAPER")
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "s.json", notifier=None)
    state = {
        "status": "OPEN",
        "date": _today(),
        "expiry": "2026-12-08",
        "quantity": 650,
        "ce": {"symbol": "NIFTY26D0826000CE", "strike": 26000.0, "entry_price": 40.0, "exit_price": 8.0, "status": "CLOSED", "product": "MIS"},
        "pe": {"symbol": "NIFTY26D0825200PE", "strike": 25200.0, "entry_price": 45.0, "status": "OPEN", "product": "MIS"},
    }

    ok = desk._roll_untested_leg("ce", "CE", 650, kite, state, "LIMIT", 0.05, 5, leg_sl_pct=0.70)

    assert ok is True
    assert state["rolled"] is True
    assert state["ce"]["status"] == "OPEN"
    assert state["ce"]["symbol"] == "NIFTY26D0825600CE"
    assert state["ce"]["strike"] == 25600.0
    assert state["rolled_realized_pnl"] == (40.0 - 8.0) * 650


def test_strangle_roll_untested_live_timeout_cancels_and_does_not_double_book_pnl(tmp_path):
    """If a LIVE roll sell order stays incomplete/rejected, state must keep leg CLOSED and rolled_realized_pnl untouched."""
    from datetime import date

    kite = MagicMock()
    kite.ltp.side_effect = lambda syms: (
        {"NSE:NIFTY 50": {"last_price": 25610.0}}
        if syms == ["NSE:NIFTY 50"]
        else {"NFO:NIFTY26D0825600CE": {"last_price": 120.0}}
    )
    kite.instruments.return_value = [
        {"name": "NIFTY", "instrument_type": "CE", "strike": 25600.0, "expiry": date(2026, 12, 8), "tradingsymbol": "NIFTY26D0825600CE"}
    ]
    om = MagicMock()
    om.mode = "LIVE"
    om.product = "MIS"
    om.sell.return_value = {"order_id": "ROLL_OID_1"}
    om.get_order_status.side_effect = [
        {"status": "OPEN", "filled_quantity": 0, "pending_quantity": 650},
        {"status": "CANCELLED", "filled_quantity": 130, "average_price": 119.5},
    ]
    om.buy_to_cover.return_value = {"order_id": "RB_OID_1"}

    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "s.json", notifier=None)
    desk.wait_for_order_completion = MagicMock(
        side_effect=[
            {"status": "OPEN", "filled_quantity": 0, "pending_quantity": 650},
            {"status": "CANCELLED", "filled_quantity": 130, "average_price": 119.5},
        ]
    )
    state = {
        "status": "OPEN",
        "date": _today(),
        "expiry": "2026-12-08",
        "quantity": 650,
        "ce": {"symbol": "NIFTY26D0826000CE", "strike": 26000.0, "entry_price": 40.0, "exit_price": 8.0, "status": "CLOSED", "product": "MIS"},
        "pe": {"symbol": "NIFTY26D0825200PE", "strike": 25200.0, "entry_price": 45.0, "status": "OPEN", "product": "MIS"},
    }

    ok = desk._roll_untested_leg("ce", "CE", 650, kite, state, "LIMIT", 0.05, 5, leg_sl_pct=0.70)

    assert ok is False
    om.cancel_order.assert_called_once_with("ROLL_OID_1")
    om.buy_to_cover.assert_called_once_with(
        "NIFTY26D0825600CE", 130, 120.0, reason="ROLL_PARTIAL_ABORT", order_type="MARKET", product="MIS"
    )
    assert state["ce"]["status"] == "CLOSED"
    assert state.get("rolled") is not True
    assert float(state.get("rolled_realized_pnl") or 0.0) == 0.0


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


def test_strangle_5m_candle_skips_mid_candle_sl_and_exits_at_5m_close(tmp_path):
    """SL/target/max-loss must wait for the 5-minute candle close, not fire mid-candle."""
    kite = MagicMock()
    kite.instruments.return_value = [
        {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "NIFTY26N0324200CE", "expiry": "2099-12-31", "strike": 24200, "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "PE", "tradingsymbol": "NIFTY26N0323700PE", "expiry": "2099-12-31", "strike": 23700, "lot_size": 65},
    ]
    kite.ltp.side_effect = [
        {"NFO:NIFTY26N0324200CE": {"last_price": 30.0}, "NFO:NIFTY26N0323700PE": {"last_price": 30.0}},
        # Second LTP call only happens at 10:05:01 (after 10:04:55 mid-candle tick was skipped)
        {"NFO:NIFTY26N0324200CE": {"last_price": 55.0}, "NFO:NIFTY26N0323700PE": {"last_price": 5.0}},
    ]
    state_file = tmp_path / "trades.json"
    om = OrderManager(mode="PAPER", kite=kite)
    desk = StrangleDesk(order_manager=om, state_file=state_file)

    # 1. Enter at 10:00:02 and immediately run one mid-candle tick at 10:00:04 -> MUST NOT trigger SL/LTP poll
    clock = {"now": datetime(2026, 11, 3, 10, 0, 2)}
    with patch("strategy.strangle_desk.datetime") as mock_dt:
        mock_dt.now.side_effect = lambda: clock["now"]
        state = desk.run_session(
            enforce_regime=False,
            morning_filter=False,
            skip_event_days=False,
            ignore_holidays=True,
            lots=1,
            poll_seconds=0,
            execute_once=True,
            kite=kite,
            use_leg_sl=True,
            leg_sl_pct=0.50,
        )
    assert state["status"] == "OPEN"
    assert state["last_pnl_eval_bar"] == "2026-11-03T10:00:00"
    assert kite.ltp.call_count == 1  # strike discovery only; mid-candle monitoring skipped

    # 2. Resume at 10:04:55 (still inside 10:00-10:05 forming bar) -> MUST STILL skip
    clock["now"] = datetime(2026, 11, 3, 10, 4, 55)
    with patch("strategy.strangle_desk.datetime") as mock_dt:
        mock_dt.now.side_effect = lambda: clock["now"]
        state = desk.run_session(
            enforce_regime=False,
            morning_filter=False,
            skip_event_days=False,
            ignore_holidays=True,
            lots=1,
            poll_seconds=0,
            execute_once=True,
            kite=kite,
            use_leg_sl=True,
            leg_sl_pct=0.50,
        )
    assert state["ce"]["status"] == "OPEN"
    assert state["pe"]["status"] == "OPEN"
    assert kite.ltp.call_count == 1

    # 3. Poll at 10:05:01 (5m candle closed) -> MUST evaluate and trigger CE SL & PE target
    clock["now"] = datetime(2026, 11, 3, 10, 5, 1)
    with patch("strategy.strangle_desk.datetime") as mock_dt:
        mock_dt.now.side_effect = lambda: clock["now"]
        state = desk.run_session(
            enforce_regime=False,
            morning_filter=False,
            skip_event_days=False,
            ignore_holidays=True,
            lots=1,
            poll_seconds=0,
            execute_once=True,
            kite=kite,
            use_leg_sl=True,
            leg_sl_pct=0.50,
        )
    assert kite.ltp.call_count == 2
    assert state["ce"]["status"] == "CLOSED"
    assert state["ce"]["exit_reason"] == "STOP_LOSS"
    assert state["pe"]["status"] == "CLOSED"
    assert state["pe"]["exit_reason"] == "DECAY_TARGET"
    assert state["status"] == "COMPLETED"


def test_strangle_5m_candle_retries_immediately_when_exit_fails_or_partially_fills(tmp_path):
    """A failed or partial leg exit at 10:05 must retry on the very next poll, not wait 5 minutes."""
    state_file = tmp_path / "trades.json"
    om = MagicMock()
    om.mode = "LIVE"
    om.product = "MIS"
    desk = StrangleDesk(order_manager=om, state_file=state_file)
    desk.save_state({
        "date": "2026-11-03",
        "status": "OPEN",
        "mode": "LIVE",
        "quantity": 65,
        "last_pnl_eval_bar": "2026-11-03T10:00:00",
        "ce": {"symbol": "NIFTY26N0324200CE", "entry_price": 30.0, "sl_price": 45.0, "target_price": 6.0, "status": "OPEN"},
        "pe": {"symbol": "NIFTY26N0323700PE", "entry_price": 30.0, "sl_price": 45.0, "target_price": 6.0, "status": "OPEN"},
    })
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26N0324200CE", "exchange": "NFO", "quantity": -65},
            {"tradingsymbol": "NIFTY26N0323700PE", "exchange": "NFO", "quantity": -65},
        ]
    }
    kite.ltp.return_value = {
        "NFO:NIFTY26N0324200CE": {"last_price": 50.0},
        "NFO:NIFTY26N0323700PE": {"last_price": 25.0},
    }

    # 10:05:01 exit fails -> exit_pending_retry=True; 10:05:06 (same 5m slot!) must immediately retry
    with patch.object(desk, "_ensure_kite_session", return_value=kite), \
         patch("strategy.strangle_desk.datetime") as mock_dt, \
         patch.object(desk, "_safe_exit_leg", side_effect=[False, True]) as mock_exit:
        mock_dt.now.return_value = datetime(2026, 11, 3, 10, 5, 1)
        res1 = desk.run_session(
            enforce_regime=False, morning_filter=False, skip_event_days=False,
            ignore_holidays=True, lots=1, kite=kite, execute_once=True, use_leg_sl=True,
        )
        assert res1["exit_pending_retry"] is True
        assert mock_exit.call_count == 1

        mock_dt.now.return_value = datetime(2026, 11, 3, 10, 5, 6)
        res2 = desk.run_session(
            enforce_regime=False, morning_filter=False, skip_event_days=False,
            ignore_holidays=True, lots=1, kite=kite, execute_once=True, use_leg_sl=True,
        )
        assert mock_exit.call_count == 2
        assert res2["exit_pending_retry"] is False
        assert res2["last_pnl_eval_bar"] == "2026-11-03T10:05:00"


def test_strangle_5m_candle_cutoff_still_exits_mid_candle(tmp_path):
    """Mandatory exit cutoff must fire mid-candle without waiting for a 5m bar boundary."""
    state_file = tmp_path / "trades.json"
    om = OrderManager(mode="PAPER")
    desk = StrangleDesk(order_manager=om, state_file=state_file)
    desk.save_state({
        "date": "2026-11-03",
        "status": "OPEN",
        "mode": "PAPER",
        "quantity": 65,
        "last_pnl_eval_bar": "2026-11-03T15:10:00",
        "ce": {"symbol": "NIFTY26N0324200CE", "entry_price": 30.0, "sl_price": 45.0, "target_price": 6.0, "status": "OPEN"},
        "pe": {"symbol": "NIFTY26N0323700PE", "entry_price": 30.0, "sl_price": 45.0, "target_price": 6.0, "status": "OPEN"},
    })
    kite = MagicMock()
    kite.ltp.return_value = {
        "NFO:NIFTY26N0324200CE": {"last_price": 20.0},
        "NFO:NIFTY26N0323700PE": {"last_price": 20.0},
    }
    with patch("strategy.strangle_desk.datetime") as mock_dt:
        mock_dt.now.return_value = datetime(2026, 11, 3, 15, 11, 5)
        res = desk.run_session(
            enforce_regime=False, morning_filter=False, skip_event_days=False,
            ignore_holidays=True, lots=1, kite=kite, execute_once=True, exit_time_str="15:11",
        )
    assert res["status"] == "COMPLETED"
    assert res["ce"]["exit_reason"] == "TIME_EXIT"
    assert res["pe"]["exit_reason"] == "TIME_EXIT"


def test_run_strategy_cli_candle_interval_flag():
    from run_strategy import run_strategy_cli

    with patch("run_strategy.load_config"), \
         patch("run_strategy.get_kite_client"), \
         patch("run_strategy.StrangleDesk") as mock_desk_cls:
        mock_desk = MagicMock()
        mock_desk_cls.return_value = mock_desk
        exit_code = run_strategy_cli(["--paper", "--candle-interval", "0", "--once"])
        assert exit_code == 0
        assert mock_desk.run_session.call_args.kwargs["candle_interval_minutes"] == 0
