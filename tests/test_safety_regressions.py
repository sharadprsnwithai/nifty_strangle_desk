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

from strategy.mcx_desk.session import session_for
from strategy.mcx_desk.watchdog import run_watchdog_once
from strategy.order_manager import OrderManager
from strategy.stock_swing.config import StockSwingConfig
from strategy.stock_swing.desk import StockSwingDesk
from strategy.stock_swing.order_manager import StockOrderManager
from strategy.strangle_desk import StrangleDesk

IST = ZoneInfo("Asia/Kolkata")
SESSION_NOW = datetime(2026, 11, 30, 19, 0, tzinfo=IST)  # Monday 19:00 IST, MCX session open


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- MCX watchdog


def test_watchdog_corrupt_state_is_unreadable_not_no_positions(tmp_path):
    """A corrupt state file must not be read as 'nothing to protect'."""
    hb = tmp_path / "hb.json"
    state = tmp_path / "state.json"
    state.write_text("{ this is not json", encoding="utf-8")
    flattened, alerts = [], []

    res = run_watchdog_once(
        hb, state, tmp_path / "latch", tmp_path / "ks", 60,
        lambda p: flattened.append(p), alerts.append, SESSION_NOW, session_for(SESSION_NOW.date()),
    )

    assert res == "STATE_UNREADABLE"
    assert flattened == []
    assert any("UNSUPERVISED" in a for a in alerts)


def test_watchdog_flatten_failure_retries_instead_of_latching(tmp_path):
    """A failed flatten must leave the watchdog able to retry, not latch itself out."""
    hb = tmp_path / "hb.json"
    state = tmp_path / "state.json"
    latch = tmp_path / "latch"
    state.write_text(json.dumps({"positions": [{"position_id": "P1", "status": "OPEN"}]}), encoding="utf-8")
    calls = []

    def failing_flatten(positions):
        calls.append(positions)
        raise RuntimeError("no bid/ask depth")

    res1 = run_watchdog_once(hb, state, latch, tmp_path / "ks", 60, failing_flatten, lambda m: None, SESSION_NOW, session_for(SESSION_NOW.date()))
    assert res1 == "FLATTEN_FAILED"
    assert not latch.exists(), "latch must not be written before a verified flatten"

    res2 = run_watchdog_once(hb, state, latch, tmp_path / "ks", 60, failing_flatten, lambda m: None, SESSION_NOW + timedelta(seconds=10), session_for(SESSION_NOW.date()))
    assert res2 == "FLATTEN_FAILED"
    assert len(calls) == 2, "the watchdog must retry the flatten"

    res3 = run_watchdog_once(hb, state, latch, tmp_path / "ks", 60, lambda p: None, lambda m: None, SESSION_NOW + timedelta(seconds=20), session_for(SESSION_NOW.date()))
    assert res3 == "FLATTENED"
    assert latch.exists(), "latch is written only after a successful flatten"


def test_watchdog_alert_uses_env_credentials(monkeypatch):
    """The watchdog must actually construct an enabled Telegram notifier."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "cid")
    from scripts.run_mcx_desk import _make_watchdog_alert_fn

    with patch("notifications.telegram.TelegramNotifier") as notifier_cls:
        notifier_cls.return_value.send_message.return_value = True
        _make_watchdog_alert_fn()("boom")
        notifier_cls.assert_called_once_with(bot_token="tok", chat_id="cid")
        notifier_cls.return_value.send_message.assert_called_once()


# --------------------------------------------------------------------------- MCX desk exits


def _mcx_position(status: str = "OPEN") -> SimpleNamespace:
    return SimpleNamespace(
        position_id="P1",
        symbol="CRUDEOILM",
        direction="BULLISH",
        horizon="INTRADAY",
        status=status,
        short_leg=SimpleNamespace(
            tradingsymbol="CRUDEOILM26DEC6000CE",
            entry_price_pts=60.0,
            instrument_token=123456,
            quantity=100,
        ),
        hedge_leg=None,
        expiry_date="2026-12-15",
        realized_pnl_inr=0.0,
        gross_pnl_inr=0.0,
        net_credit_pts=60.0,
        product="MIS",
    )


def _bare_mcx_desk(position: SimpleNamespace) -> "object":
    from strategy.mcx_desk.desk import McxDirectionalDesk

    desk = object.__new__(McxDirectionalDesk)
    desk.positions = [position]
    desk.paper_mode = True
    desk.kite = None
    desk.candle_builder = MagicMock()
    desk.candle_builder.bars.return_value = pd.DataFrame()
    desk.blackout = MagicMock()
    desk.blackout.should_flatten_before_event.return_value = (False, "")
    desk.risk = MagicMock()
    desk.risk.evaluate_exit.return_value = SimpleNamespace(reason="LEG_SL")
    desk.executor = MagicMock()
    desk.risk_state = MagicMock()
    desk._save_state = MagicMock()
    desk.notifier = MagicMock()
    desk._alert_missing_quote = MagicMock()
    return desk


def test_mcx_failed_exit_is_not_booked_as_closed():
    """An EXIT_FAILED position must stay live and must not be recorded as a closed trade."""
    pos = _mcx_position()

    def failing_exit(p, quotes, reason, now):
        p.status = "EXIT_FAILED"
        p.exit_reason = f"{reason}:SHORT_EXIT_FAILED"
        return p

    desk = _bare_mcx_desk(pos)
    desk.executor.exit_position.side_effect = failing_exit

    desk._monitor_open_positions(SESSION_NOW, session_for(SESSION_NOW.date()))

    desk.risk_state.record_trade_exit.assert_not_called()
    assert pos.status == "EXIT_FAILED", "the position must remain in a retryable state"
    desk._save_state.assert_called()


def test_mcx_successful_exit_is_booked():
    pos = _mcx_position()

    def ok_exit(p, quotes, reason, now):
        p.status = "CLOSED"
        p.realized_pnl_inr = 1234.0
        return p

    desk = _bare_mcx_desk(pos)
    desk.executor.exit_position.side_effect = ok_exit

    desk._monitor_open_positions(SESSION_NOW, session_for(SESSION_NOW.date()))

    desk.risk_state.record_trade_exit.assert_called_once_with(1234.0)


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


# --------------------------------------------------------------------------- MCX market data


def _mcx_desk_for_bars(rows):
    from strategy.mcx_desk.desk import McxDirectionalDesk

    desk = object.__new__(McxDirectionalDesk)
    desk.kite = MagicMock()
    desk.kite.historical_data.return_value = rows
    desk.candle_builder = MagicMock()
    desk.candle_builder.bars.return_value = pd.DataFrame()
    return desk


def test_mcx_historical_bars_excludes_forming_bar():
    from strategy.mcx_desk.desk import McxDirectionalDesk

    now = datetime(2026, 11, 30, 19, 0, tzinfo=IST)
    rows = [
        {"date": datetime(2026, 11, 30, 18, 30, tzinfo=IST), "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10},
        {"date": datetime(2026, 11, 30, 18, 45, tzinfo=IST), "open": 1.5, "high": 3, "low": 1, "close": 2.5, "volume": 12},
        {"date": datetime(2026, 11, 30, 19, 0, tzinfo=IST), "open": 2.5, "high": 3, "low": 2, "close": 2.8, "volume": 5},
    ]
    desk = _mcx_desk_for_bars(rows)

    df = desk._historical_bars(123, "15m", now, 5)

    assert len(df) == 2, "the 19:00 bar is still forming at 19:00 and must be dropped"
    assert df["bar_end"].iloc[-1] == now
    assert McxDirectionalDesk._realized_vol(pd.DataFrame({"close": [1.0, 2.0, 3.0]})) == 0.0


def test_mcx_completed_bars_falls_back_to_historical_when_builder_empty():
    now = datetime(2026, 11, 30, 19, 0, tzinfo=IST)
    rows = [
        {"date": datetime(2026, 11, 30, 18, 30, tzinfo=IST), "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10},
        {"date": datetime(2026, 11, 30, 18, 45, tzinfo=IST), "open": 1.5, "high": 3, "low": 1, "close": 2.5, "volume": 12},
    ]
    desk = _mcx_desk_for_bars(rows)

    out = desk._completed_bars(123, "15m", now)

    assert len(out) == 2
    desk.kite.historical_data.assert_called_once()


def test_mcx_atm_iv_returns_zero_without_chain():
    from datetime import date

    from strategy.mcx_desk.desk import McxDirectionalDesk

    desk = object.__new__(McxDirectionalDesk)
    desk.kite = MagicMock()
    desk.instruments = MagicMock()
    desk.instruments.options_for_expiry.return_value = []

    assert desk._atm_iv("X", date(2026, 12, 15), 6000.0, 15) == 0.0


def test_swing_zero_fill_complete_is_not_treated_as_filled(tmp_path):
    """A COMPLETE row with 0 filled qty must not be turned into a phantom position."""
    cfg = StockSwingConfig(state_file=str(tmp_path / "s.json"), universe_file=str(tmp_path / "u.json"), mode="LIVE")
    kite = MagicMock()
    kite.holdings.return_value = [{"tradingsymbol": "AAA", "quantity": 100, "t1_quantity": 0}]
    kite.orders.return_value = [{"order_id": "O1", "status": "COMPLETE", "filled_quantity": 0, "average_price": 0.0}]
    om = StockOrderManager(cfg, kite_client=kite)

    res = om.execute_sell("AAA", 100, 50.0)

    assert res["status"] == "FAILED"


# --------------------------------------------------------------------------- LLM model wiring


def _llm_response(text: str):
    resp = MagicMock()
    resp.text = text
    return resp


def _llm_client(mapping, error=ValueError):
    """Client stub that answers only for the models in `mapping`, else raises."""
    client = MagicMock()

    def _generate(model=None, contents=None, config=None, **kwargs):
        if model in mapping:
            return mapping[model]
        raise error(f"400 INVALID_ARGUMENT: unexpected model name format: {model}")

    client.models.generate_content.side_effect = _generate
    return client


def test_llm_health_check_fails_when_configured_model_is_invalid():
    """health_check must verify the configured model, not silently accept the fallback."""
    from strategy.mcx_desk.llm_gateway import LlmGateway

    gw = LlmGateway(api_key="k", model="Gemma-4-31B", client=_llm_client({}))

    assert gw.health_check() is False


def test_llm_health_check_passes_for_configured_model():
    from strategy.mcx_desk.llm_gateway import LlmGateway

    gw = LlmGateway(
        api_key="k",
        model="gemini-2.5-flash",
        client=_llm_client({"gemini-2.5-flash": _llm_response("OK")}),
    )

    assert gw.health_check() is True
    assert gw.last_served_model == "gemini-2.5-flash"


def test_llm_fallback_is_recorded_and_logged(caplog):
    """A fallback-served answer hides a misconfigured GEMINI_MODEL; it must be visible."""
    import logging as _logging

    from strategy.mcx_desk.llm_gateway import FALLBACK_MODEL, LlmGateway

    good = (
        '{"direction":"BULLISH","conviction":"HIGH","veto":false,"veto_reason":null,'
        '"horizon_view":"INTRADAY","rationale":"ok"}'
    )
    gw = LlmGateway(
        api_key="k",
        model="Gemma-4-31B",
        client=_llm_client({FALLBACK_MODEL: _llm_response(good)}),
    )

    with caplog.at_level(_logging.WARNING, logger="strategy.mcx_desk.llm_gateway"):
        verdict = gw.evaluate(
            "CRUDEOILM", "BULLISH", {"ltp": 6100.0, "atr_15m": 20.0}, ["news"], datetime.now(IST)
        )

    assert verdict.direction == "BULLISH"
    assert verdict.error_code is None
    assert gw.last_served_model == FALLBACK_MODEL
    assert any("fallback" in r.getMessage().lower() for r in caplog.records)
