"""Regression tests for safety-critical defects found during code review.

Each test pins a specific failure mode that previously lost money silently:
abandoned naked shorts, booked-but-failed exits, dead guards, and fabricated fills.
"""

from __future__ import annotations

import inspect
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo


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
        self.status_calls: list[str] = []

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


# --------------------------------------------------------------------------- order manager


def test_unknown_paper_order_is_unknown_not_complete():
    om = OrderManager(mode="PAPER")
    status = om.get_order_status("NOT_AN_ORDER")
    assert status["status"] == "UNKNOWN"
    assert status["filled_quantity"] == 0


def test_strangle_exit_skips_order_when_broker_already_flat(tmp_path):
    """Strangle LIVE exit must check broker positions first and skip buy_to_cover if already flat."""
    kite = MagicMock()
    kite.positions.return_value = {"net": [{"tradingsymbol": "NIFTY26DEC0826000CE", "quantity": 0}]}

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


def test_strangle_co_target_exit_failure_retries_on_next_poll_under_no_sl(tmp_path):
    """If CE hits target and PE CO_TARGET_EXIT fails under --no-sl, PE must retry next poll."""
    kite = MagicMock()
    kite.ltp.return_value = {
        "NFO:NIFTY26N0324200CE": {"last_price": 5.0},
        "NFO:NIFTY26N0323700PE": {"last_price": 45.0},
    }
    om = MagicMock()
    om.mode = "PAPER"
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "trades.json")
    desk.save_state({
        "date": "2026-11-03",
        "status": "OPEN",
        "mode": "PAPER",
        "quantity": 65,
        "lot_size": 65,
        "ce": {"symbol": "NIFTY26N0324200CE", "entry_price": 30.0, "sl_price": 45.0, "target_price": 6.0, "status": "OPEN"},
        "pe": {"symbol": "NIFTY26N0323700PE", "entry_price": 30.0, "sl_price": 45.0, "target_price": 6.0, "status": "OPEN"},
    })
    with patch("strategy.strangle_desk.datetime") as mock_dt, \
         patch.object(desk, "_safe_exit_leg", side_effect=[True, False, True]) as mock_exit:
        mock_dt.now.return_value = datetime(2026, 11, 3, 11, 5, 1)
        res1 = desk.run_session(
            enforce_regime=False, morning_filter=False, skip_event_days=False,
            ignore_holidays=True, lots=1, kite=kite, execute_once=True,
            use_leg_sl=False, roll_untested=False,
        )
        assert res1["pe"]["exit_pending_reason"] == "CO_TARGET_EXIT"
        assert res1["exit_pending_retry"] is True

        # Simulate CE already CLOSED and PE retrying on next poll
        res1["ce"]["status"] = "CLOSED"
        desk.save_state(res1)
        mock_dt.now.return_value = datetime(2026, 11, 3, 11, 5, 6)
        desk.run_session(
            enforce_regime=False, morning_filter=False, skip_event_days=False,
            ignore_holidays=True, lots=1, kite=kite, execute_once=True,
            use_leg_sl=False, roll_untested=False,
        )
        assert mock_exit.call_count == 3
        assert mock_exit.call_args_list[2].args[4] == "CO_TARGET_EXIT"


def test_strangle_aborted_reopen_residual_leg_runs_without_keyerror(tmp_path):
    """Re-adopting 1 residual short from ABORTED must close 0-fill sibling with entry_price=0.0."""
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [
            {"exchange": "NFO", "tradingsymbol": "NIFTY26N0324200CE", "quantity": -65, "average_price": 32.0, "product": "MIS"},
        ]
    }
    kite.ltp.return_value = {
        "NFO:NIFTY26N0324200CE": {"last_price": 30.0},
        "NFO:NIFTY26N0323700PE": {"last_price": 0.0},
    }
    om = OrderManager(mode="LIVE", kite=kite)
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "trades.json")
    desk.save_state({
        "date": "2026-11-03",
        "status": "ABORTED",
        "mode": "LIVE",
        "quantity": 65,
        "ce": {"symbol": "NIFTY26N0324200CE", "status": "COMPLETE", "filled_quantity": 65},
        "pe": {"symbol": "NIFTY26N0323700PE", "status": "CANCELLED", "filled_quantity": 0},
    })
    with patch("strategy.strangle_desk.datetime") as mock_dt, \
         patch.object(desk, "_ensure_kite_session", return_value=kite):
        mock_dt.now.return_value = datetime(2026, 11, 3, 10, 15, 0)
        res = desk.run_session(
            enforce_regime=False, morning_filter=False, skip_event_days=False,
            ignore_holidays=True, lots=1, kite=kite, execute_once=True,
        )
    assert res["status"] == "OPEN"
    assert res["pe"]["status"] == "CLOSED"
    assert res["pe"]["entry_price"] == 0.0


def test_strangle_non_terminal_cancel_defers_market_escalation(tmp_path):
    """If post-cancel status stays CANCEL PENDING, _safe_exit_leg must defer instead of MARKET double-buy."""
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [{"exchange": "NFO", "tradingsymbol": "NIFTY26N0324200CE", "quantity": -65, "average_price": 32.0}]
    }
    kite.place_order.return_value = "EXIT_LIMIT_1"
    kite.order_history.return_value = [
        {"order_id": "EXIT_LIMIT_1", "status": "CANCEL PENDING", "filled_quantity": 0, "pending_quantity": 65, "average_price": 0.0}
    ]
    om = OrderManager(mode="LIVE", kite=kite)
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "trades.json")
    state = {
        "date": "2026-11-03",
        "status": "OPEN",
        "ce": {"symbol": "NIFTY26N0324200CE", "status": "OPEN", "entry_price": 32.0},
        "pe": {"symbol": "NIFTY26N0323700PE", "status": "CLOSED", "entry_price": 30.0},
    }
    with patch.object(desk, "wait_for_order_completion", return_value={"status": "CANCEL PENDING", "filled_quantity": 0, "average_price": 0.0}):
        ok = desk._safe_exit_leg(
            "ce", "NIFTY26N0324200CE", 65, 40.0, "TIME_EXIT", "LIMIT", 0.05, state, escalate_to_market=True
        )
    assert ok is False
    assert kite.place_order.call_count == 1
    assert state["ce"]["exit_order_id"] == "EXIT_LIMIT_1"


def test_strangle_reconcile_adopts_single_surviving_short_leg_and_sets_lot_size(tmp_path):
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [{"exchange": "NFO", "tradingsymbol": "NIFTY26N0324200CE", "quantity": -150, "average_price": 32.0, "product": "MIS"}]
    }
    kite.instruments.return_value = [
        {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "NIFTY26N0324200CE", "expiry": "2099-12-31", "strike": 24200, "lot_size": 75}
    ]
    om = OrderManager(mode="LIVE", kite=kite)
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "trades.json")
    adopted = desk.reconcile_with_broker(kite, state=None, target_expiry=datetime(2099, 12, 31).date(), use_leg_sl=False)
    assert adopted is not None
    assert adopted["status"] == "OPEN"
    assert adopted["ce"]["status"] == "OPEN"
    assert adopted["ce"]["sl_price"] is None
    assert adopted["pe"]["status"] == "CLOSED"
    assert om.lot_size == 75


def test_strangle_and_option_chain_propagate_token_errors(tmp_path):
    import pytest
    from kiteconnect.exceptions import TokenException
    from strategy.option_chain import find_strangle_strikes

    # 1. find_strangle_strikes must propagate TokenException from instruments() directly
    bad_kite = MagicMock()
    bad_kite.instruments.side_effect = TokenException("Token expired")
    with pytest.raises(TokenException):
        find_strangle_strikes(bad_kite)

    # 2. StrangleDesk._safe_exit_leg must propagate TokenException instead of returning False
    om = MagicMock()
    om.mode = "LIVE"
    om.product = "MIS"
    om.buy_to_cover.side_effect = TokenException("Token expired on buy_to_cover")
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "strangle.json", notifier=None)
    state = {"status": "OPEN", "mode": "LIVE", "ce": {"symbol": "NIFTY26DEC24000CE", "status": "OPEN"}}
    with pytest.raises(TokenException):
        desk._safe_exit_leg("ce", "NIFTY26DEC24000CE", 650, 30.0, "STOP_LOSS", "LIMIT", 0.05, state)

    # 3. Partial-fill tracking inside _safe_exit_leg must also propagate TokenException
    slice_err = RuntimeError("slice 2 failed")
    for k, v in (("placed_order_ids", ["OID_PART_1"]),):
        setattr(slice_err, k, v)
    om2 = MagicMock()
    om2.mode = "LIVE"
    om2.product = "MIS"
    om2.buy_to_cover.side_effect = slice_err
    om2.get_order_status.side_effect = TokenException("Token expired on status check")
    desk2 = StrangleDesk(order_manager=om2, state_file=tmp_path / "strangle2.json", notifier=None)
    with pytest.raises(TokenException):
        desk2._safe_exit_leg("ce", "NIFTY26DEC24000CE", 650, 30.0, "STOP_LOSS", "LIMIT", 0.05, state)

    # 4. _roll_untested_leg must propagate TokenException instead of swallowing
    om3 = MagicMock()
    om3.mode = "LIVE"
    desk3 = StrangleDesk(order_manager=om3, state_file=tmp_path / "strangle3.json", notifier=None)
    with pytest.raises(TokenException):
        desk3._roll_untested_leg("ce", "CE", 650, bad_kite, {"expiry": "2099-12-31"}, "LIMIT", 0.05, 10)


def test_strangle_single_leg_token_error_saves_aborted_and_escalation_persists_mkt_id(tmp_path):
    from kiteconnect.exceptions import TokenException
    import pytest

    # 1. Single-leg entry failure with TokenException must persist ABORTED (never brick in ENTERING)
    mock_kite = MagicMock()
    mock_kite.instruments.return_value = [
        {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "NIFTY26NOV24200CE", "expiry": "2099-12-31", "strike": 24200, "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "PE", "tradingsymbol": "NIFTY26NOV23700PE", "expiry": "2099-12-31", "strike": 23700, "lot_size": 65},
    ]
    mock_kite.ltp.return_value = {
        "NSE:NIFTY 50": {"last_price": 24000.0},
        "NFO:NIFTY26NOV24200CE": {"last_price": 32.0},
        "NFO:NIFTY26NOV23700PE": {"last_price": 31.0},
    }
    mock_kite.positions.return_value = {"net": []}

    om = MagicMock()
    om.mode = "LIVE"
    om.product = "MIS"
    om.kite = mock_kite

    def _sell_ce_tok_pe_ok(sym, qty, px, **kwargs):
        if "CE" in sym:
            raise TokenException("CE token expired")
        return {"order_id": "PE_ORD_1", "status": "COMPLETE"}

    om.sell.side_effect = _sell_ce_tok_pe_ok
    om.get_order_status.side_effect = [
        {"order_id": "PE_ORD_1", "status": "CANCELLED", "filled_quantity": 0},
    ]
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "strangle_tok.json", notifier=None)
    with patch.object(desk, "_ensure_kite_session", return_value=mock_kite), pytest.raises(TokenException):
        desk.run_session(
            lots=10,
            kite=mock_kite,
            dry_run=False,
            ignore_holidays=True,
            check_market_hours=False,
            morning_filter=False,
            max_adr14=0.0,
            enforce_regime=False,
            skip_event_days=False,
            strike_mode="PRICE",
            target_price=25.0,
            min_leg_premium=0.0,
        )
    persisted = desk.load_state()
    assert persisted is not None
    assert persisted["status"] == "ABORTED"

    # 2. _escalate_exit_to_market must cancel and persist non-terminal MARKET exit order id
    om_esc = MagicMock()
    om_esc.mode = "LIVE"
    om_esc.product = "MIS"
    om_esc.buy_to_cover.side_effect = [{"order_id": "LIM_1"}, {"order_id": "MKT_1"}]
    desk_esc = StrangleDesk(order_manager=om_esc, state_file=tmp_path / "strangle_esc.json", notifier=None)
    st_esc = {
        "status": "OPEN",
        "mode": "LIVE",
        "ce": {"symbol": "NIFTY26NOV24200CE", "status": "OPEN", "product": "MIS"},
    }
    wait_mock = MagicMock(side_effect=[
        {"order_id": "LIM_1", "status": "OPEN", "filled_quantity": 0},
        {"order_id": "LIM_1", "status": "CANCELLED", "filled_quantity": 0},
        {"order_id": "MKT_1", "status": "OPEN", "filled_quantity": 0},
        {"order_id": "MKT_1", "status": "OPEN", "filled_quantity": 325, "average_price": 42.0},
    ])
    with patch.object(desk_esc, "wait_for_order_completion", wait_mock):
        ok = desk_esc._safe_exit_leg(
            "ce", "NIFTY26NOV24200CE", 650, 40.0, "STOP_LOSS", "LIMIT", 0.05, st_esc, escalate_to_market=True
        )
    assert ok is False
    om_esc.cancel_order.assert_any_call("MKT_1")
    assert st_esc["ce"]["exit_order_id"] == "MKT_1"
    assert st_esc["ce"]["exit_filled_qty"] == 325

    # 3. StrangleDesk.reconcile_with_broker isolates MIS vs NRML and normalizes case/prefix
    om_rec = MagicMock()
    om_rec.mode = "LIVE"
    om_rec.product = "MIS"
    desk_rec = StrangleDesk(order_manager=om_rec, state_file=tmp_path / "strangle_rec.json", notifier=None)
    rec_state = {
        "status": "OPEN",
        "mode": "LIVE",
        "date": _today(),
        "product": "MIS",
        "ce": {"symbol": "nfo:nifty26nov24200ce", "status": "OPEN", "product": "MIS", "entry_price": 30.0},
        "pe": {"symbol": "NIFTY26NOV23700PE", "status": "OPEN", "product": "MIS", "entry_price": 30.0},
    }
    kite_rec = MagicMock()
    kite_rec.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26NOV24200CE", "exchange": "NFO", "product": "NRML", "quantity": 0},
            {"tradingsymbol": "NIFTY26NOV24200CE", "exchange": "NFO", "product": "MIS", "quantity": -650},
            {"tradingsymbol": "NIFTY26NOV23700PE", "exchange": "NFO", "product": "MIS", "quantity": -650},
        ]
    }
    out = desk_rec.reconcile_with_broker(kite_rec, state=rec_state)
    assert out is not None
    assert out["status"] == "OPEN"
    assert out["ce"]["status"] == "OPEN"


def test_strangle_roll_token_error_persists_pending_roll_and_reconciles(tmp_path):
    from datetime import date
    from kiteconnect.exceptions import TokenException
    import pytest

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
    om.sell.return_value = {"order_id": "ROLL_TOK_1"}

    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "strangle_roll_tok.json", notifier=None)
    state = {
        "status": "OPEN",
        "date": _today(),
        "expiry": "2026-12-08",
        "quantity": 650,
        "ce": {"symbol": "NIFTY26D0826000CE", "strike": 26000.0, "entry_price": 40.0, "exit_price": 8.0, "status": "CLOSED", "product": "MIS"},
        "pe": {"symbol": "NIFTY26D0825200PE", "strike": 25200.0, "entry_price": 45.0, "status": "OPEN", "product": "MIS"},
    }

    with patch.object(desk, "wait_for_order_completion", side_effect=TokenException("expired mid-roll")), pytest.raises(TokenException):
        desk._roll_untested_leg("ce", "CE", 650, kite, state, "LIMIT", 0.05, 5, leg_sl_pct=0.70)

    loaded = desk.load_state()
    assert loaded is not None
    assert loaded["ce"]["symbol"] == "NIFTY26D0825600CE"
    assert loaded["ce"]["pending_roll"] is True
    assert loaded["ce"]["status"] == "OPEN"

    # Reconcile when rolled contract never filled at broker -> ROLL_NOT_FILLED with zero phantom P&L
    kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26D0825600CE", "exchange": "NFO", "product": "MIS", "quantity": 0},
            {"tradingsymbol": "NIFTY26D0825200PE", "exchange": "NFO", "product": "MIS", "quantity": -650},
        ]
    }
    reconciled = desk.reconcile_with_broker(kite, state=loaded)
    assert reconciled is not None
    assert reconciled["ce"]["status"] == "CLOSED"
    assert reconciled["ce"]["exit_reason"] == "ROLL_NOT_FILLED"
    assert reconciled["ce"]["exit_price"] == reconciled["ce"]["entry_price"]
    assert reconciled["pe"]["status"] == "OPEN"
