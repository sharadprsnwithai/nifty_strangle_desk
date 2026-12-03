"""Regression tests for safety-critical defects found during code review.

Each test pins a specific failure mode that previously lost money silently:
abandoned naked shorts, booked-but-failed exits, dead guards, and fabricated fills.
"""

from __future__ import annotations

import inspect
from datetime import datetime, time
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


def test_ledger_concurrent_appends_write_single_header_and_all_rows(tmp_path):
    """Concurrent writes from both desks must serialize under lock cleanly."""
    import csv
    import threading
    from strategy.ledger import append_trade_ledger, record_exit_diagnostic

    ledger_path = tmp_path / "trade_ledger.csv"
    errors = []

    def _worker(idx: int) -> None:
        try:
            append_trade_ledger(
                {
                    "date": "2026-12-03",
                    "desk": f"DESK_{idx % 2}",
                    "mode": "LIVE",
                    "direction": "SHORT",
                    "instrument": f"NIFTY_LEG_{idx}",
                    "lots": 10,
                    "quantity": 650,
                    "entry_time": "10:00:00",
                    "exit_time": "15:10:00",
                    "entry_price": 40.0,
                    "exit_price": 20.0,
                    "why_taken": "test",
                    "exit_reason": "EOD_CUTOFF",
                    "realized_pnl": 13000.0,
                },
                ledger_path=ledger_path,
            )
            record_exit_diagnostic(tmp_path, {"desk": f"DESK_{idx % 2}", "idx": idx})
        except Exception as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    with open(ledger_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert {r["instrument"] for r in rows} == {f"NIFTY_LEG_{i}" for i in range(12)}
    diag_lines = (tmp_path / "stop_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(diag_lines) == 12


def test_strangle_total_pnl_includes_rolled_realized_pnl(tmp_path):
    """After rolling an untested leg, strategy_max_loss must include rolled_realized_pnl."""
    from unittest.mock import MagicMock, patch
    from strategy.strangle_desk import StrangleDesk

    kite = MagicMock()
    kite.ltp.return_value = {
        "NFO:NIFTY_NEW_PE": {"last_price": 80.0},
        "NFO:NIFTY_CE": {"last_price": 90.0},
    }
    om = OrderManager(mode="PAPER")
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "trades.json", notifier=None)
    # Closed old PE realized -8000 (rolled_realized_pnl=-8000), active legs currently -3000 -> total -11000 <= -10000
    state = {
        "status": "OPEN",
        "mode": "PAPER",
        "date": _today(),
        "underlying": "NIFTY",
        "expiry": "2026-12-10",
        "lots": 1,
        "lot_size": 65,
        "quantity": 65,
        "rolled": True,
        "rolled_realized_pnl": -8000.0,
        "ce": {"symbol": "NIFTY_CE", "strike": 25500, "entry_price": 70.0, "sl_price": 200.0, "target_price": 14.0, "status": "OPEN"},
        "pe": {"symbol": "NIFTY_NEW_PE", "strike": 25000, "entry_price": 60.0, "sl_price": 200.0, "target_price": 12.0, "status": "OPEN"},
    }
    desk.save_state(state)

    with patch("strategy.strangle_desk.datetime") as mock_dt:
        mock_dt.now.return_value = datetime(2026, 12, 3, 12, 0)
        res = desk.run_session(
            lots=1,
            kite=kite,
            strategy_max_loss=10000.0,
            use_leg_sl=False,
            roll_untested=False,
            execute_once=True,
            ignore_holidays=True,
        )

    assert res["status"] == "COMPLETED"
    assert res["ce"]["exit_reason"] == "STRATEGY_MAX_LOSS_10K"
    assert res["pe"]["exit_reason"] == "STRATEGY_MAX_LOSS_10K"


def test_strangle_decay_target_alert_uses_proroll_entry_price(tmp_path):
    """DECAY TARGET Telegram alert after a roll must use the closed leg's entry price, not the new ATM entry."""
    from unittest.mock import MagicMock, patch
    from strategy.strangle_desk import StrangleDesk

    kite = MagicMock()
    kite.ltp.return_value = {
        "NFO:NIFTY_OLD_CE": {"last_price": 5.0},
        "NFO:NIFTY_PE": {"last_price": 90.0},
    }
    notifier = MagicMock()
    om = OrderManager(mode="PAPER")
    desk = StrangleDesk(order_manager=om, state_file=tmp_path / "trades.json", notifier=notifier)
    state = {
        "status": "OPEN",
        "mode": "PAPER",
        "date": _today(),
        "underlying": "NIFTY",
        "expiry": "2026-12-10",
        "lots": 1,
        "lot_size": 65,
        "quantity": 65,
        "ce": {"symbol": "NIFTY_OLD_CE", "strike": 25500, "entry_price": 40.0, "sl_price": 68.0, "target_price": 8.0, "status": "OPEN"},
        "pe": {"symbol": "NIFTY_PE", "strike": 24500, "entry_price": 40.0, "sl_price": 200.0, "target_price": 8.0, "status": "OPEN"},
    }
    desk.save_state(state)

    def _fake_roll(leg_name, *args, **kwargs):
        state["rolled_realized_pnl"] = (40.0 - 5.0) * 65
        state[leg_name] = {
            "symbol": "NIFTY_NEW_ATM_CE",
            "strike": 25000.0,
            "entry_price": 120.0,
            "sl_price": 204.0,
            "target_price": 24.0,
            "status": "OPEN",
        }
        state["rolled"] = True
        return True

    with patch("strategy.strangle_desk.datetime") as mock_dt, \
         patch.object(desk, "_roll_untested_leg", side_effect=_fake_roll):
        mock_dt.now.return_value = datetime(2026, 12, 3, 12, 30)
        desk.run_session(
            lots=1,
            kite=kite,
            strategy_max_loss=0.0,
            use_leg_sl=True,
            leg_sl_pct=0.70,
            roll_untested=True,
            execute_once=True,
            ignore_holidays=True,
        )

    sent_msgs = [call.args[0] for call in notifier.send_message.call_args_list]
    decay_msgs = [m for m in sent_msgs if "DECAY TARGET REACHED" in m]
    assert len(decay_msgs) == 1
    expected_leg_pnl = (40.0 - 5.0) * 65
    assert f"₹{expected_leg_pnl:+,.2f}" in decay_msgs[0]


def test_strangle_reconcile_and_reopen_respect_configured_leg_sl_pct(tmp_path):
    """Adopted / reopened strangle legs must honor leg_sl_pct=0.70 instead of hardcoding 1.50x."""
    from datetime import date
    from unittest.mock import MagicMock

    kite = MagicMock()
    kite.instruments.return_value = [
        {"tradingsymbol": "NIFTY26DEC25000CE", "name": "NIFTY", "instrument_type": "CE", "expiry": date(2026, 12, 10), "strike": 25000.0, "lot_size": 65},
        {"tradingsymbol": "NIFTY26DEC24500PE", "name": "NIFTY", "instrument_type": "PE", "expiry": date(2026, 12, 10), "strike": 24500.0, "lot_size": 65},
    ]
    kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26DEC25000CE", "exchange": "NFO", "product": "MIS", "quantity": -65, "average_price": 40.0},
            {"tradingsymbol": "NIFTY26DEC24500PE", "exchange": "NFO", "product": "MIS", "quantity": -65, "average_price": 50.0},
        ]
    }
    desk = StrangleDesk(order_manager=OrderManager(mode="LIVE", kite=kite), state_file=tmp_path / "trades.json")
    adopted = desk.reconcile_with_broker(kite, target_expiry=date(2026, 12, 10), leg_sl_pct=0.70)
    assert adopted["ce"]["sl_price"] == 68.0
    assert adopted["pe"]["sl_price"] == 85.0
    assert adopted["leg_sl_pct"] == 0.70

    aborted = {
        "status": "ABORTED",
        "date": _today(),
        "leg_sl_pct": 0.70,
        "ce": {"symbol": "NIFTY26DEC25000CE", "strike": 25000.0, "status": "CANCELLED"},
        "pe": {},
    }
    assert desk._reopen_residual_legs(aborted, {"NIFTY26DEC25000CE": {"quantity": -65, "average_price": 40.0}}) is True
    assert aborted["ce"]["sl_price"] == 68.0


def test_reconcile_token_errors_propagate_for_refresh(tmp_path):
    """Both StrangleDesk.reconcile_with_broker and DirectionalOrbDesk._adopt_broker_short propagate TokenException."""
    import pytest
    from unittest.mock import MagicMock
    from kiteconnect.exceptions import TokenException
    from strategy.directional_orb_desk import DirectionalOrbDesk

    kite = MagicMock()
    kite.positions.side_effect = TokenException("Session expired")

    strangle_desk = StrangleDesk(order_manager=OrderManager(mode="LIVE", kite=kite), state_file=tmp_path / "s.json")
    with pytest.raises(TokenException):
        strangle_desk.reconcile_with_broker(kite, state=None)

    fresh_kite = MagicMock()
    fresh_kite.positions.return_value = {"net": []}
    with patch.object(strangle_desk, "_ensure_kite_session", return_value=fresh_kite) as mock_refresh:
        ret_kite, ret_state = strangle_desk._reconcile_broker_safely(kite, {"status": "OPEN"}, leg_sl_pct=0.70)
    mock_refresh.assert_called_once()
    assert mock_refresh.call_args.kwargs.get("force_login") is True
    assert ret_kite is fresh_kite
    assert ret_state == {"status": "OPEN"}

    orb_desk = object.__new__(DirectionalOrbDesk)
    orb_desk.mode = "LIVE"
    orb_desk.state = {"symbol": "NFO:NIFTY26DEC25000CE"}
    with pytest.raises(TokenException):
        orb_desk._adopt_broker_short(kite, "NFO:NIFTY26DEC25000CE")


def test_orb_exit_records_partial_freeze_slice_fills_on_failure(tmp_path):
    """If DirectionalOrbDesk.exit_position fails after Slice 1 fills, state persists remaining qty only."""
    import pytest
    from strategy.directional_orb_desk import DirectionalOrbDesk

    om = _SliceFailureOrderManager()
    desk = DirectionalOrbDesk(order_manager=om, state_file=tmp_path / "orb.json")
    desk.mode = "LIVE"
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC25000CE",
        "quantity": 1950,
        "entry_price": 100.0,
        "current_ltp": 40.0,
        "realized_pnl": 0.0,
    })
    desk.save_state()

    with pytest.raises(RuntimeError, match="second freeze slice rejected"):
        desk.exit_position(kite=None, reason="EOD_CUTOFF", order_type="MARKET")

    assert desk.state["status"] == "OPEN"
    assert desk.state["quantity"] == 1950 - 260
    assert desk.state["realized_pnl"] == (100.0 - 40.0) * 260


def test_orb_exit_slice_recovery_closes_trade_when_all_qty_filled(tmp_path):
    """If placed freeze slices already filled 100% before exception, exit_position closes & logs ledger cleanly."""
    from strategy.directional_orb_desk import DirectionalOrbDesk

    class _FullSliceBeforeErrorOM:
        mode = "LIVE"
        product = "MIS"
        kite = None

        def buy_to_cover(self, *args, **kwargs):
            err = RuntimeError("post-fill glitch")
            err.placed_order_ids = ["SLICE1", "SLICE2"]
            raise err

        def get_order_status(self, oid):
            return {"status": "COMPLETE", "filled_quantity": 325, "average_price": 50.0}

    desk = DirectionalOrbDesk(order_manager=_FullSliceBeforeErrorOM(), state_file=tmp_path / "orb_full.json")
    desk.mode = "LIVE"
    desk.state.update({
        "date": "2026-12-03",
        "status": "OPEN",
        "symbol": "NFO:NIFTY26DEC25000CE",
        "quantity": 650,
        "entry_price": 100.0,
        "current_ltp": 50.0,
        "realized_pnl": 0.0,
    })
    pnl = desk.exit_position(kite=None, reason="EOD_CUTOFF", order_type="MARKET")
    assert pnl == (100.0 - 50.0) * 650
    assert desk.state["status"] == "CLOSED"
    assert desk.state["quantity"] == 0
    assert (tmp_path / "trade_ledger.csv").exists()


def test_strangle_persists_entry_pending_before_sell_and_recovers_single_leg(tmp_path):
    """StrangleDesk must save ENTRY_PENDING before submitting sell orders and recover single-leg fills."""
    import json
    from unittest.mock import MagicMock, patch

    state_file = tmp_path / "trades.json"
    observed_pre_order_states = []

    om = MagicMock()
    om.mode = "LIVE"
    om.product = "MIS"

    def _sell_and_crash(sym, qty, price, **kwargs):
        observed_pre_order_states.append(json.loads(state_file.read_text(encoding="utf-8")))
        raise RuntimeError("Simulated SIGKILL / abrupt disconnect mid-entry")

    om.sell.side_effect = _sell_and_crash
    desk = StrangleDesk(order_manager=om, state_file=state_file, notifier=None)

    kite = MagicMock()
    with patch("strategy.strangle_desk.find_strangle_strikes") as mock_find:
        mock_find.return_value = {
            "expiry": "2026-12-10",
            "lot_size": 65,
            "total_lots": 2,
            "total_quantity": 130,
            "spot": 25000.0,
            "ce": {"symbol": "NIFTY26DEC25400CE", "strike": 25400.0, "ltp": 35.0, "sl_price": 59.5, "target_price": 7.0},
            "pe": {"symbol": "NIFTY26DEC24600PE", "strike": 24600.0, "ltp": 34.0, "sl_price": 57.8, "target_price": 6.8},
        }
        desk.run_session(enforce_regime=False, lots=2, leg_sl_pct=0.70, kite=kite, execute_once=True, ignore_holidays=True)

    assert len(observed_pre_order_states) == 2
    assert all(s["status"] == "ENTRY_PENDING" for s in observed_pre_order_states)

    # Simulate container restart recovery when ONLY CE filled on Kite
    crashed_pending = observed_pre_order_states[0]
    desk.save_state(crashed_pending)
    kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26DEC25400CE", "exchange": "NFO", "product": "MIS", "quantity": -130, "average_price": 35.5},
        ]
    }
    recovered = desk.reconcile_with_broker(kite, state=None, leg_sl_pct=0.70)
    assert recovered["status"] == "OPEN"
    assert recovered["ce"]["status"] == "OPEN"
    assert recovered["ce"]["sl_price"] == round(35.5 * 1.70, 2)
    assert recovered["pe"]["status"] == "CLOSED"
    assert recovered["pe"]["exit_reason"] == "NOT_FILLED"
    assert recovered["pe"]["entry_price"] == 0.0
    assert recovered["pe"]["exit_price"] == 0.0
    assert desk._get_current_day_pnl(recovered, recovered["quantity"]) == 0.0


def test_strangle_entry_pending_marks_aborted_when_broker_confirms_flat(tmp_path):
    """If ENTRY_PENDING state is flat on broker (non-empty net book), reconcile marks it ABORTED."""
    from unittest.mock import MagicMock

    desk = StrangleDesk(order_manager=OrderManager(mode="LIVE", kite=MagicMock()), state_file=tmp_path / "trades.json")
    pending = {
        "status": "ENTRY_PENDING",
        "date": _today(),
        "ce": {"symbol": "NIFTY_CE", "status": "ENTRY_PENDING"},
        "pe": {"symbol": "NIFTY_PE", "status": "ENTRY_PENDING"},
    }
    desk.save_state(pending)
    kite = MagicMock()
    kite.positions.return_value = {
        "net": [{"tradingsymbol": "NIFTY_ORB_LEG", "exchange": "NFO", "quantity": -65, "average_price": 50.0}]
    }
    res = desk.reconcile_with_broker(kite, state=pending, leg_sl_pct=0.70)
    assert res["status"] == "ABORTED"
    assert res["reason"] == "ENTRY_PENDING_FLAT_AT_BROKER"


def test_order_manager_buy_to_cover_failure_awaits_cancel_terminal_and_uses_lot_size():
    """buy_to_cover freeze-slice failure polls cancel settlement and honors dynamic lot_size."""
    from unittest.mock import MagicMock, patch
    import pytest

    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_BTC_1", RuntimeError("Slice 2 rejected")]
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_BTC_1", "status": "OPEN", "filled_quantity": 0, "pending_quantity": 1725, "average_price": 0.0}],
        [{"order_id": "ORD_BTC_1", "status": "CANCELLED", "filled_quantity": 75, "pending_quantity": 0, "average_price": 40.0}],
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite, lot_size=75)
    with patch("strategy.order_manager.time.sleep"):
        with pytest.raises(RuntimeError, match="Slice 2 rejected") as exc_info:
            om.buy_to_cover("NIFTY26DEC25000CE", 1800, 40.0, order_type="MARKET")

    assert mock_kite.place_order.call_args_list[0].kwargs["quantity"] == 1725  # floor(1755/75)*75
    assert mock_kite.order_history.call_count == 2
    assert getattr(exc_info.value, "placed_order_ids", None) == ["ORD_BTC_1"]



def test_order_manager_sell_rollback_waits_for_cancel_settlement():
    """OrderManager.sell() rollback polls non-terminal order status briefly until cancel settles."""
    from unittest.mock import MagicMock, patch
    import pytest

    mock_kite = MagicMock()
    mock_kite.place_order.side_effect = ["ORD_SLICE_1", RuntimeError("RMS failure"), "ORD_RB"]
    mock_kite.order_history.side_effect = [
        [{"order_id": "ORD_SLICE_1", "status": "OPEN", "filled_quantity": 0, "pending_quantity": 1755, "average_price": 0.0}],
        [{"order_id": "ORD_SLICE_1", "status": "CANCELLED", "filled_quantity": 130, "pending_quantity": 0, "average_price": 35.0}],
    ]

    om = OrderManager(mode="LIVE", kite=mock_kite)
    with patch("strategy.order_manager.time.sleep"):
        with pytest.raises(RuntimeError, match="RMS failure"):
            om.sell("NIFTY26DEC25000CE", 1950, 35.0, order_type="LIMIT")

    assert mock_kite.order_history.call_count == 2
    assert mock_kite.place_order.call_count == 3
    assert mock_kite.place_order.call_args_list[2].kwargs["quantity"] == 130

