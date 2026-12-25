"""Unit tests for McxGoldm5pmBuyerDesk orchestration, monitoring, exits, and reconciliation."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import pytest
from kiteconnect.exceptions import TokenException

from strategy.mcx_goldm_5pm_buyer import (
    Mcx5pmBuyerConfig,
    Mcx5pmPositionState,
    Mcx5pmQuoteFeed,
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


class FakeKite:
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
        self.hist_calls = 0
        self.net_positions: List[Dict[str, Any]] = []
        self.positions_error: Exception | None = None
        self.instruments_error: Exception | None = None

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
        if self.positions_error is not None:
            raise self.positions_error
        return {"net": list(self.net_positions), "day": []}


class FakeNotifier:
    def __init__(self, should_fail: bool = False) -> None:
        self.messages: List[str] = []
        self.should_fail = should_fail

    def send_message(self, msg: str) -> bool:
        if self.should_fail:
            raise RuntimeError("telegram unreachable")
        self.messages.append(msg)
        return True


class LiveFakeOM:
    def __init__(
        self,
        tp_status: Dict[str, Any] | None = None,
        order_statuses: Dict[str, Dict[str, Any]] | None = None,
        kite: Any = None,
    ) -> None:
        self.mode = "LIVE"
        self.kite = kite
        self.lot_size = 1
        self.tp_status = tp_status or {}
        self.order_statuses = order_statuses or {}
        self.cleared: List[str] = []
        self.sell_calls: List[Dict[str, Any]] = []
        self.cancel_calls: List[str] = []
        self.cancel_error: Exception | None = None
        self.status_error: Exception | None = None
        self.on_cancel: Any = None

    def set_lot_size(self, n: int) -> None:
        self.lot_size = n

    def clear_sliced_order(self, oid: str) -> None:
        self.cleared.append(oid)

    def get_order_status(self, oid: str) -> Dict[str, Any]:
        if self.status_error is not None:
            raise self.status_error
        if oid in self.order_statuses:
            return dict(self.order_statuses[oid])
        return dict(self.tp_status)

    def cancel_order(self, oid: str) -> bool:
        self.cancel_calls.append(oid)
        if self.cancel_error is not None:
            raise self.cancel_error
        if callable(self.on_cancel):
            self.on_cancel(oid)
        return True

    def buy(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise AssertionError(f"Unexpected live buy for {symbol}")

    def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise AssertionError(f"Unexpected live buy_to_cover for {symbol}")

    def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self.sell_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
        return {"order_id": f"TP_NEW_{len(self.sell_calls)}", "status": "OPEN", "filled_quantity": 0}


def test_desk_entry_throttled_bars_paper_tp_exit_and_no_same_bar_reentry(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    assert isinstance(kite, Mcx5pmQuoteFeed)
    notifier = FakeNotifier()
    cfg = Mcx5pmBuyerConfig(mode="PAPER", lots=2, tp_pct=0.10, state_file=str(tmp_path / "state.json"))
    om = OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "slices.json")

    desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om,
        config=cfg,
        notifier=notifier,
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "ledger.csv",
    )

    # 1. Enters BULL CE at 16:30:05
    res1 = desk.step()
    assert res1["action"] == "ENTERED"
    assert res1["opt_tsym"] == "MCX:GOLDM27JAN130000CE"
    assert desk.state.status == "OPEN"
    assert desk.state.filled_qty == 2
    assert desk.state.tp_price == 2200.0
    assert kite.hist_calls == 1
    assert any("ENTRY" in m for m in notifier.messages)

    # 2. Next 5s poll (16:30:10) throttles historical_data (still 1 call) and holds while bid < 2200
    clock[0] = datetime(2026, 12, 24, 16, 30, 10, tzinfo=IST)
    res2 = desk.step()
    assert res2["action"] == "HOLD"
    assert kite.hist_calls == 1

    # 3. Live bid hits 2205 >= 2200 -> PAPER TP_TARGET exits and logs multiplier=10 P&L minus charges
    clock[0] = datetime(2026, 12, 24, 16, 34, 10, tzinfo=IST)
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"] = {
        "last_price": 2205.0,
        "depth": {"buy": [{"price": 2205.0}], "sell": [{"price": 2210.0}]},
    }
    res3 = desk.step()
    assert res3["action"] == "EXITED"
    assert res3["reason"] == "TP_TARGET"
    assert desk.state.status == "IDLE"
    assert desk.state.trades_today == 1
    assert len(desk.state.closed_trades) == 1
    assert res3["net_pnl"] > 3500.0
    assert (tmp_path / "ledger.csv").exists()
    assert any("EXIT" in m for m in notifier.messages)

    # 4. Same bar / prior exit timestamp prevents immediate re-entry
    clock[0] = datetime(2026, 12, 24, 16, 34, 15, tzinfo=IST)
    assert desk.step()["action"] == "IDLE"


def test_desk_ema_exit_and_eod_exit_and_peer_collision(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)

    JsonStateStore(tmp_path / "mcx_goldm_spread_state.json", enable_fallback=False).save(
        {"status": "OPEN", "short_tsym": "MCX:GOLDM27JAN130000CE", "long_tsym": "MCX:GOLDM27JAN126000CE"}
    )
    cfg = Mcx5pmBuyerConfig(mode="PAPER", lots=2, state_file=str(tmp_path / "state.json"))
    om = OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "slices.json")
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    assert desk.step()["action"] == "SKIPPED_PEER_COLLISION"

    JsonStateStore(tmp_path / "mcx_goldm_spread_state.json", enable_fallback=False).save({"status": "IDLE"})
    clock[0] = datetime(2026, 12, 28, 16, 30, 5, tzinfo=IST)
    kite.bars = _make_uptrend_bars(datetime(2026, 12, 28, 16, 30, tzinfo=IST))
    assert desk.step()["action"] == "ENTERED"

    clock[0] = datetime(2026, 12, 28, 16, 45, 6, tzinfo=IST)
    kite.bars.append(
        {
            "date": datetime(2026, 12, 28, 16, 30, tzinfo=IST),
            "open": 130100.0,
            "high": 130100.0,
            "low": 124000.0,
            "close": 124000.0,
            "volume": 200,
        }
    )
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["depth"]["buy"][0]["price"] = 1850.0
    res_ema = desk.step()
    assert res_ema["action"] == "EXITED"
    assert res_ema["reason"] == "EMA_EXIT"

    desk.state.trades_today = 0
    desk.state.last_signal_bar_dt = ""
    desk.state.last_exit_dt = ""
    clock[0] = datetime(2026, 12, 29, 16, 30, 5, tzinfo=IST)
    kite.bars = _make_uptrend_bars(datetime(2026, 12, 29, 16, 30, tzinfo=IST))
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["depth"]["buy"][0]["price"] = 1995.0
    assert desk.step()["action"] == "ENTERED"

    clock[0] = datetime(2026, 12, 29, 23, 0, 5, tzinfo=IST)
    res_eod = desk.step()
    assert res_eod["action"] == "EXITED"
    assert res_eod["reason"] == "EOD"


def test_desk_live_reconciliation_two_empty_polls_and_resting_tp_fill(tmp_path: Path, caplog: Any) -> None:
    caplog.set_level(logging.WARNING, logger="strategy.mcx_goldm_5pm_buyer.desk")
    clock = [datetime(2026, 12, 24, 17, 0, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 17, 0, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    state_file = tmp_path / "state.json"
    JsonStateStore(state_file, enable_fallback=False).save(
        {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "OPEN",
            "trade_date": "2026-12-24",
            "trades_today": 1,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "opt_strike": 130000.0,
            "opt_expiry": "2027-01-25",
            "entry_time": "2026-12-24T16:30:05+05:30",
            "entry_bar_dt": "2026-12-24T16:30:00+05:30",
            "last_eval_bar_dt": "2026-12-24T16:30:00+05:30",
            "entry_order_id": "ENT100",
            "tp_order_id": "TP999",
            "filled_qty": 2,
            "entry_price": 2000.0,
            "tp_price": 2200.0,
            "entry_charges": 115.0,
            "_retired_order_ids": ["RET_SLICE_1"],
        }
    )

    om = LiveFakeOM(
        tp_status={"order_id": "TP999", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0},
        kite=kite,
    )
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(state_file))
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )

    res1 = desk.step()
    assert desk.state.status == "OPEN"
    assert res1["action"] == "HOLD"

    clock[0] = datetime(2026, 12, 24, 17, 1, 10, tzinfo=IST)
    om.tp_status = {"order_id": "TP999", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2200.0}
    res2 = desk.step()
    assert res2["action"] == "EXITED"
    assert res2["reason"] == "TP_TARGET"
    assert desk.state.status == "IDLE"
    assert len(desk.state.closed_trades) == 1
    assert set(om.cleared) == {"ENT100", "TP999", "RET_SLICE_1"}
    assert "MCX:GOLDM27JAN130000CE" not in om.cleared
    assert "_retired_order_ids" not in desk.state.extra


def test_desk_session_closed_date_rollover_and_max_trades_per_day(tmp_path: Path) -> None:
    # 2026-12-26 is Saturday (closed)
    clock = [datetime(2026, 12, 26, 17, 0, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 28, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    state_file = tmp_path / "state.json"
    JsonStateStore(state_file, enable_fallback=False).save(
        Mcx5pmPositionState(
            mode="PAPER",
            status="IDLE",
            trade_date="2026-12-24",
            trades_today=2,
            realized_net_pnl_today=1200.0,
            last_signal_bar_dt="2026-12-24T17:00:00+05:30",
            closed_trades=[{"date": "2026-12-24", "net_pnl": 1200.0}],
        ).to_dict()
    )
    cfg = Mcx5pmBuyerConfig(mode="PAPER", lots=2, max_trades_per_day=2, state_file=str(state_file))
    om = OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "slices.json")
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )

    assert desk.step()["action"] == "SESSION_CLOSED"

    # Roll over to Monday 2026-12-28 -> resets daily counters while keeping closed_trades
    clock[0] = datetime(2026, 12, 28, 16, 30, 5, tzinfo=IST)
    assert desk.step()["action"] == "ENTERED"
    assert desk.state.trade_date == "2026-12-28"
    assert desk.state.trades_today == 1
    assert len(desk.state.closed_trades) == 1

    # Exit trade 1 via TP
    clock[0] = datetime(2026, 12, 28, 16, 35, 0, tzinfo=IST)
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["depth"]["buy"][0]["price"] = 2210.0
    assert desk.step()["action"] == "EXITED"
    assert desk.state.trades_today == 1

    # Confirm max_trades_per_day=2 blocks new entries even on a fresh signal bar
    desk.state.trades_today = 2
    desk.state.last_signal_bar_dt = ""
    desk.state.last_exit_dt = ""
    desk.save_state()
    res_cap = desk.step()
    assert res_cap["action"] == "IDLE"
    assert "Daily cap reached" in res_cap["reason"]


def test_desk_option_sl_eod_carryover_dry_run_and_liquidity_skip(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    cfg = Mcx5pmBuyerConfig(
        mode="PAPER", lots=2, tp_pct=0.10, option_sl_pct=0.20, max_spread_pct=0.04, state_file=str(tmp_path / "state.json")
    )
    om = OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "slices.json")
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )

    # 1. Dry run signals without mutating state
    res_dry = desk.step(dry_run=True)
    assert res_dry["action"] == "DRY_RUN_SIGNAL"
    assert desk.state.status == "IDLE"
    assert desk.state.last_signal_bar_dt == ""
    assert desk.state.trades_today == 0

    # 2. Wide spread skips liquidity; dry_run=True must NOT mutate last_signal_bar_dt
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"] = {
        "last_price": 2000.0,
        "oi": 500,
        "depth": {"buy": [{"price": 1800.0}], "sell": [{"price": 2000.0}]},
    }
    assert desk.step(dry_run=True)["action"] == "SKIPPED_LIQUIDITY"
    assert desk.state.last_signal_bar_dt == ""
    assert desk.step()["action"] == "SKIPPED_LIQUIDITY"
    assert desk.state.last_signal_bar_dt != ""
    assert desk.state.status == "IDLE"

    # 3. Reset signal marker & tighten spread -> enter and trigger SL_OPTION
    desk.state.last_signal_bar_dt = ""
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"] = {
        "last_price": 2000.0,
        "oi": 500,
        "depth": {"buy": [{"price": 1995.0}], "sell": [{"price": 2000.0}]},
    }
    assert desk.step()["action"] == "ENTERED"
    assert desk.state.sl_price == 1600.0

    clock[0] = datetime(2026, 12, 24, 16, 40, 0, tzinfo=IST)
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["depth"]["buy"][0]["price"] = 1590.0
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["last_price"] = 1590.0
    res_sl = desk.step()
    assert res_sl["action"] == "EXITED"
    assert res_sl["reason"] == "SL_OPTION"

    # 4. Carryover from prior trade_date triggers EOD_CARRYOVER
    desk.state.status = "OPEN"
    desk.state.trade_date = "2026-12-23"
    desk.state.direction = "BULL"
    desk.state.opt_type = "CE"
    desk.state.opt_tsym = "MCX:GOLDM27JAN130000CE"
    desk.state.filled_qty = 2
    desk.state.entry_price = 2000.0
    desk.state.tp_price = 2200.0
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["depth"]["buy"][0]["price"] = 2050.0
    res_co = desk.step()
    assert res_co["action"] == "EXITED"
    assert res_co["reason"] == "EOD_CARRYOVER"


def test_desk_unresolved_entry_recovery_and_unconfirmed_blocking(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 35, 0, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 2000.0}]
    notifier = FakeNotifier()

    state_file = tmp_path / "state.json"
    JsonStateStore(state_file, enable_fallback=False).save(
        {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "ENTERING",
            "trade_date": "2026-12-24",
            "trades_today": 0,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "opt_strike": 130000.0,
            "opt_expiry": "2027-01-25",
            "entry_order_id": "ENT_UNRES",
            "unresolved_order_id": "ENT_UNRES",
            "unresolved_order_side": "ENTRY",
        }
    )
    om = LiveFakeOM(
        order_statuses={
            "ENT_UNRES": {"order_id": "ENT_UNRES", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2000.0},
            "TP_NEW_1": {"order_id": "TP_NEW_1", "status": "OPEN", "filled_quantity": 0, "average_price": 0.0},
        },
        kite=kite,
    )
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, tp_pct=0.10, option_sl_pct=0.15, state_file=str(state_file))
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=notifier, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )

    res = desk.step()
    assert res["action"] == "HOLD"
    assert desk.state.status == "OPEN"
    assert desk.state.filled_qty == 2
    assert desk.state.trades_today == 1
    assert desk.state.tp_price == 2200.0
    assert desk.state.sl_price == 1700.0
    assert desk.state.entry_time == clock[0].isoformat()
    assert len(om.sell_calls) == 1
    assert desk.state.tp_order_id == "TP_NEW_1"
    assert any("ENTRY" in m for m in notifier.messages)

    # UNCONFIRMED_ENTRY blocks orders and deduplicates alert using side as alert_key
    desk.state.reset_active_leg()
    desk.state.status = "ENTERING"
    desk.state.opt_tsym = "MCX:GOLDM27JAN130000CE"
    desk.state.unresolved_order_id = ""
    desk.state.unresolved_order_side = "UNCONFIRMED_ENTRY"
    desk.save_state()
    notifier.messages.clear()

    res_u1 = desk.step()
    res_u2 = desk.step()
    assert res_u1["action"] == "UNRESOLVED"
    assert res_u2["action"] == "UNRESOLVED"
    assert len(notifier.messages) == 1
    assert "UNCONFIRMED_ENTRY" in notifier.messages[0]


def test_desk_stale_live_entering_crash_recovery_promotes_and_guards_empty(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 40, 0, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    notifier = FakeNotifier()

    state_file = tmp_path / "state.json"
    JsonStateStore(state_file, enable_fallback=False).save(
        {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "ENTERING",
            "trade_date": "2026-12-24",
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "entry_order_id": "ENT_CRASH",
            "filled_qty": 0,
            "unresolved_order_id": "",
            "unresolved_order_side": "",
        }
    )
    om = LiveFakeOM(kite=kite)
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, tp_pct=0.10, state_file=str(state_file))
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=notifier, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )

    # 1. Empty broker net list on poll 1 must NOT wipe stale ENTERING state
    res_e1 = desk.step()
    assert desk.state.status == "ENTERING"
    assert res_e1["action"] == "HOLD"

    # 2. If broker shows open net qty=2 on poll 2, promote to OPEN, increment trades_today, hydrate prices & place resting TP
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 2000.0}]
    res_p = desk.step()
    assert res_p["action"] == "HOLD"
    assert desk.state.status == "OPEN"
    assert desk.state.filled_qty == 2
    assert desk.state.trades_today == 1
    assert desk.state.entry_price == 2000.0
    assert desk.state.tp_price == 2200.0
    assert desk.state.tp_order_id == "TP_NEW_1"
    assert any("RECONCILED" in m for m in notifier.messages)

    # 3. Stale EXITING with 2 consecutive empty broker polls resets to IDLE and clears order IDs
    desk.state.status = "EXITING"
    desk.state.filled_qty = 0
    desk.state.tp_order_id = ""
    desk.state.exit_order_id = "EXIT_STALE"
    desk.state.opt_tsym = "MCX:GOLDM27JAN130000CE"
    desk.save_state()
    kite.net_positions = []

    res_x1 = desk.step()
    assert desk.state.status == "EXITING"
    assert res_x1["action"] == "HOLD"
    res_x2 = desk.step()
    assert desk.state.status == "IDLE"
    assert res_x2["action"] == "RECONCILED_FLAT"
    assert "EXIT_STALE" in om.cleared


def test_desk_unresolved_exit_and_partial_tp_recovery(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 17, 10, 0, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 17, 0, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 1, "average_price": 2000.0}]
    state_file = tmp_path / "state.json"

    # 1. Partial resting TP recovery keeps remaining 1 lot OPEN and retires TP_PARTIAL
    JsonStateStore(state_file, enable_fallback=False).save(
        {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "OPEN",
            "trade_date": "2026-12-24",
            "trades_today": 1,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "entry_order_id": "ENT_P",
            "tp_order_id": "TP_PARTIAL",
            "unresolved_order_id": "TP_PARTIAL",
            "unresolved_order_side": "TP_RESTING",
            "filled_qty": 2,
            "entry_price": 2000.0,
            "tp_price": 2200.0,
            "entry_charges": 115.0,
        }
    )
    om = LiveFakeOM(
        order_statuses={
            "TP_PARTIAL": {"order_id": "TP_PARTIAL", "status": "CANCELLED", "filled_quantity": 1, "average_price": 2200.0},
            "EXIT_ZERO": {"order_id": "EXIT_ZERO", "status": "REJECTED", "filled_quantity": 0, "average_price": 0.0},
            "EXIT_DONE": {"order_id": "EXIT_DONE", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2150.0},
        },
        kite=kite,
    )
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(state_file))
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    assert desk.step()["action"] == "HOLD"
    assert desk.state.status == "OPEN"
    assert desk.state.filled_qty == 1
    assert desk.state.exit_filled_qty == 1
    assert desk.state.tp_order_id == ""
    assert "TP_PARTIAL" in desk.state.extra.get("_retired_order_ids", [])

    # 2. EXIT recovery with 0 exit fills reconciles flat instead of booking exit_price=0
    desk.state.status = "EXITING"
    desk.state.filled_qty = 0
    desk.state.exit_filled_qty = 0
    desk.state.exit_price = 0.0
    desk.state.exit_order_id = "EXIT_ZERO"
    desk.state.unresolved_order_id = "EXIT_ZERO"
    desk.state.unresolved_order_side = "EXIT"
    res_zero = desk.step()
    assert res_zero["action"] == "RECONCILED_FLAT"
    assert desk.state.status == "IDLE"
    assert len(desk.state.closed_trades) == 0
    assert {"ENT_P", "TP_PARTIAL", "EXIT_ZERO"}.issubset(set(om.cleared))

    # 3. EXIT recovery with fills finalizes closed trade as RECOVERED_EXIT
    om.cleared.clear()
    desk.state.status = "EXITING"
    desk.state.direction = "BULL"
    desk.state.opt_type = "CE"
    desk.state.opt_tsym = "MCX:GOLDM27JAN130000CE"
    desk.state.filled_qty = 2
    desk.state.entry_price = 2000.0
    desk.state.exit_order_id = "EXIT_DONE"
    desk.state.unresolved_order_id = "EXIT_DONE"
    desk.state.unresolved_order_side = "EXIT"
    res_done = desk.step()
    assert res_done["action"] == "EXITED"
    assert res_done["reason"] == "RECOVERED_EXIT"
    assert len(desk.state.closed_trades) == 1
    assert "EXIT_DONE" in om.cleared


def test_desk_flat_broker_cancels_open_resting_tp_and_blocks_if_unverified(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 17, 0, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 17, 0, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    notifier = FakeNotifier()
    state_file = tmp_path / "state.json"

    def _open_state() -> Dict[str, Any]:
        return {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "OPEN",
            "trade_date": "2026-12-24",
            "trades_today": 1,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "entry_order_id": "ENT1",
            "tp_order_id": "TP999",
            "filled_qty": 2,
            "entry_price": 2000.0,
            "tp_price": 2200.0,
            "entry_charges": 115.0,
        }

    # Subcase A: flat across 2 empty polls while TP999 is OPEN -> cancel succeeds -> safe IDLE
    JsonStateStore(state_file, enable_fallback=False).save(_open_state())
    om = LiveFakeOM(tp_status={"order_id": "TP999", "status": "OPEN", "filled_quantity": 0}, kite=kite)

    def _mark_cancelled(_oid: str) -> None:
        om.tp_status = {"order_id": "TP999", "status": "CANCELLED", "filled_quantity": 0}

    om.on_cancel = _mark_cancelled
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(state_file))
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=notifier, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    desk.executor.terminal_timeout_sec = 0.01
    desk.executor.poll_sleep_sec = 0.0

    assert desk.step()["action"] == "HOLD"
    clock[0] = datetime(2026, 12, 24, 17, 1, 10, tzinfo=IST)
    res_flat = desk.step()
    assert res_flat["action"] == "RECONCILED_FLAT"
    assert desk.state.status == "IDLE"
    assert "TP999" in om.cancel_calls
    assert "TP999" in om.cleared

    # Subcase B: broker_qty=0 while cancel/status leaves TP999 OPEN -> stays UNRESOLVED, never resets IDLE
    om_b = LiveFakeOM(tp_status={"order_id": "TP999", "status": "OPEN", "filled_quantity": 0}, kite=kite)
    om_b.cancel_error = RuntimeError("cancel timeout")
    om_b.status_error = RuntimeError("status timeout")
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "SILVERM27JAN100000CE", "quantity": 1}]
    JsonStateStore(state_file, enable_fallback=False).save(_open_state())
    notifier.messages.clear()
    desk_b = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om_b, config=cfg, notifier=notifier, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    desk_b.executor.terminal_timeout_sec = 0.01
    desk_b.executor.poll_sleep_sec = 0.0

    res_u1 = desk_b.step()
    assert res_u1["action"] == "UNRESOLVED"
    assert desk_b.state.status == "OPEN"
    assert desk_b.state.tp_order_id == "TP999"
    assert desk_b.state.unresolved_order_id == "TP999"
    assert len(notifier.messages) == 1
    assert "UNRESOLVED" in notifier.messages[0]
    # Next poll deduplicates alert and remains blocked
    assert desk_b.step()["action"] == "UNRESOLVED"
    assert len(notifier.messages) == 1

    # Subcase C: broker_qty=0 and cancel reveals full TP fill (2/2) -> records TP_TARGET exit
    om_c = LiveFakeOM(tp_status={"order_id": "TP999", "status": "OPEN", "filled_quantity": 0}, kite=kite)

    def _mark_filled(_oid: str) -> None:
        om_c.tp_status = {"order_id": "TP999", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2200.0}

    om_c.on_cancel = _mark_filled
    JsonStateStore(state_file, enable_fallback=False).save(_open_state())
    desk_c = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om_c, config=cfg, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    desk_c.executor.terminal_timeout_sec = 0.01
    desk_c.executor.poll_sleep_sec = 0.0

    res_tp = desk_c.step()
    assert res_tp["action"] == "EXITED"
    assert res_tp["reason"] == "TP_TARGET"
    assert desk_c.state.status == "IDLE"
    assert len(desk_c.state.closed_trades) == 1
    assert "TP999" in om_c.cancel_calls


def test_desk_partial_resting_tp_defers_downward_sync_until_complete(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 17, 0, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 17, 0, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 1, "average_price": 2000.0}]
    state_file = tmp_path / "state.json"
    JsonStateStore(state_file, enable_fallback=False).save(
        {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "OPEN",
            "trade_date": "2026-12-24",
            "trades_today": 1,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "entry_order_id": "ENT1",
            "tp_order_id": "TP999",
            "filled_qty": 2,
            "entry_price": 2000.0,
            "tp_price": 2200.0,
            "entry_charges": 115.0,
        }
    )
    om = LiveFakeOM(
        tp_status={"order_id": "TP999", "status": "OPEN", "filled_quantity": 1, "average_price": 2200.0},
        kite=kite,
    )
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(state_file))
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=cfg, now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )

    # Poll 1: broker shows 1 remaining while TP999 is OPEN with 1/2 partial -> MUST keep filled_qty=2
    assert desk.step()["action"] == "HOLD"
    assert desk.state.filled_qty == 2

    # Poll 2: TP999 completes 2/2 -> finalizes all 2 lots with full P&L
    clock[0] = datetime(2026, 12, 24, 17, 0, 10, tzinfo=IST)
    om.tp_status = {"order_id": "TP999", "status": "COMPLETE", "filled_quantity": 2, "average_price": 2200.0}
    res2 = desk.step()
    assert res2["action"] == "EXITED"
    assert res2["reason"] == "TP_TARGET"
    assert len(desk.state.closed_trades) == 1
    assert desk.state.closed_trades[0]["lots"] == 2
    assert desk.state.closed_trades[0]["exit_price"] == 2200.0


def test_desk_stale_exiting_with_fills_recovers_trade_and_ledger(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 17, 20, 0, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 17, 15, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "SILVERM27JAN100000CE", "quantity": 1}]

    def _exiting_payload(mode: str) -> Dict[str, Any]:
        return {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": mode,
            "status": "EXITING",
            "trade_date": "2026-12-24",
            "trades_today": 1,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "entry_order_id": "ENT1",
            "exit_order_id": "EXIT1",
            "filled_qty": 0,
            "entry_price": 2000.0,
            "exit_filled_qty": 2,
            "exit_price": 2150.0,
            "entry_charges": 115.0,
        }

    # PAPER restart recovery records trade + ledger
    paper_state = tmp_path / "paper_state.json"
    paper_ledger = tmp_path / "paper_ledger.csv"
    JsonStateStore(paper_state, enable_fallback=False).save(_exiting_payload("PAPER"))
    paper_desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "paper_slices.json"),
        config=Mcx5pmBuyerConfig(mode="PAPER", lots=2, state_file=str(paper_state)),
        now_fn=lambda: clock[0],
        ledger_path=paper_ledger,
    )
    res_p = paper_desk.step()
    assert res_p["action"] == "EXITED"
    assert res_p["reason"] == "RECOVERED_EXIT"
    assert len(paper_desk.state.closed_trades) == 1
    assert paper_desk.state.closed_trades[0]["lots"] == 2
    assert paper_ledger.exists()

    # LIVE restart recovery with broker flat records trade + ledger
    live_state = tmp_path / "live_state.json"
    live_ledger = tmp_path / "live_ledger.csv"
    JsonStateStore(live_state, enable_fallback=False).save(_exiting_payload("LIVE"))
    om = LiveFakeOM(kite=kite)
    live_desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om,
        config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(live_state)),
        now_fn=lambda: clock[0],
        ledger_path=live_ledger,
    )
    res_l = live_desk.step()
    assert res_l["action"] == "EXITED"
    assert res_l["reason"] == "RECOVERED_EXIT"
    assert len(live_desk.state.closed_trades) == 1
    assert live_desk.state.closed_trades[0]["exit_price"] == 2150.0
    assert live_ledger.exists()
    assert {"ENT1", "EXIT1"}.issubset(set(om.cleared))


def test_desk_token_exception_propagates_and_notifier_error_isolated(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)
    cfg = Mcx5pmBuyerConfig(mode="PAPER", lots=2, state_file=str(tmp_path / "state.json"))
    om = OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "slices.json")

    desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om,
        config=cfg,
        notifier=FakeNotifier(should_fail=True),
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "ledger.csv",
    )
    # Failing Telegram notifier must not break entry or persistence
    assert desk.step()["action"] == "ENTERED"
    assert desk.state.status == "OPEN"

    # TokenException must propagate
    kite.instruments_error = TokenException("expired token")
    desk._instruments_cache_date = None
    with pytest.raises(TokenException):
        desk.step()


def test_desk_dry_run_is_strictly_read_only_on_non_idle_and_prior_day_states(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    kite = FakeKite(instruments, bars)

    # 1. Non-IDLE + unresolved prior-day state -> returns DRY_RUN_SKIPPED, no recovery/exit/save
    non_idle_file = tmp_path / "non_idle.json"
    non_idle_payload: Dict[str, Any] = {
        "symbol": "GOLDM",
        "contract_multiplier": 10,
        "mode": "PAPER",
        "status": "OPEN",
        "trade_date": "2026-12-23",
        "trades_today": 1,
        "direction": "BULL",
        "opt_type": "CE",
        "opt_tsym": "MCX:GOLDM27JAN130000CE",
        "entry_order_id": "ENT1",
        "unresolved_order_id": "TP1",
        "unresolved_order_side": "TP_RESTING",
        "filled_qty": 2,
        "entry_price": 2000.0,
        "tp_price": 2200.0,
    }
    JsonStateStore(non_idle_file, enable_fallback=False).save(non_idle_payload)
    before_bytes = non_idle_file.read_bytes()
    om1 = LiveFakeOM(kite=kite)
    desk1 = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om1,
        config=Mcx5pmBuyerConfig(mode="PAPER", lots=2, state_file=str(non_idle_file)),
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "ledger1.csv",
    )
    res1 = desk1.step(dry_run=True)
    assert res1["action"] == "DRY_RUN_SKIPPED"
    assert res1["opt_tsym"] == "MCX:GOLDM27JAN130000CE"
    assert non_idle_file.read_bytes() == before_bytes
    assert desk1.state.status == "OPEN"
    assert desk1.state.unresolved_order_id == "TP1"
    assert om1.cancel_calls == []

    # 2. Prior-day IDLE state (with prior-day trades_today=2) -> evaluates signal read-only without reset_day or save_state
    prior_idle_file = tmp_path / "prior_idle.json"
    prior_idle_payload: Dict[str, Any] = {
        "symbol": "GOLDM",
        "contract_multiplier": 10,
        "mode": "PAPER",
        "status": "IDLE",
        "trade_date": "2026-12-23",
        "trades_today": 2,
        "closed_trades": [{"trade_date": "2026-12-23", "net_pnl": 500.0}],
    }
    JsonStateStore(prior_idle_file, enable_fallback=False).save(prior_idle_payload)
    before_idle_bytes = prior_idle_file.read_bytes()
    om2 = OrderManager(mode="PAPER", product="NRML", slice_state_file=tmp_path / "slices2.json")
    desk2 = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om2,
        config=Mcx5pmBuyerConfig(mode="PAPER", lots=2, max_trades_per_day=2, state_file=str(prior_idle_file)),
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "ledger2.csv",
    )
    res2 = desk2.step(dry_run=True)
    assert res2["action"] == "DRY_RUN_SIGNAL"
    assert prior_idle_file.read_bytes() == before_idle_bytes
    assert desk2.state.trade_date == "2026-12-23"
    assert desk2.state.trades_today == 2
    assert len(desk2.state.closed_trades) == 1
    assert desk2.state.last_signal_bar_dt == ""
    assert desk2.state.status == "IDLE"


def test_desk_unconfirmed_tp_does_not_block_monitoring_and_eod(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 17, 5, 0, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 17, 0, tzinfo=IST))

    class OrdersKite(FakeKite):
        def __init__(self) -> None:
            super().__init__(instruments, bars)
            self.order_rows: List[Dict[str, Any]] = []

        def orders(self) -> List[Dict[str, Any]]:
            return list(self.order_rows)

    class ExitLiveOM(LiveFakeOM):
        def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.sell_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
            return {"order_id": f"EX_{len(self.sell_calls)}", "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

    kite = OrdersKite()
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 2000.0}]
    om = ExitLiveOM(kite=kite)
    state_file = tmp_path / "state.json"

    def _open_unconfirmed_tp_payload() -> Dict[str, Any]:
        return {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "OPEN",
            "trade_date": "2026-12-24",
            "trades_today": 1,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "entry_order_id": "ENT1",
            "tp_order_id": "",
            "unresolved_order_id": "",
            "unresolved_order_side": "UNCONFIRMED_TP",
            "filled_qty": 2,
            "entry_price": 2000.0,
            "tp_price": 2200.0,
            "sl_price": 1600.0,
            "entry_charges": 115.0,
        }

    # 1. Quote-fallback TP_TARGET fires while UNCONFIRMED_TP is set
    JsonStateStore(state_file, enable_fallback=False).save(_open_unconfirmed_tp_payload())
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["depth"]["buy"][0]["price"] = 2210.0
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["last_price"] = 2210.0
    desk_tp = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, option_sl_pct=0.20, state_file=str(state_file)),
        now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    res_tp = desk_tp.step()
    assert res_tp["action"] == "EXITED"
    assert res_tp["reason"] == "TP_TARGET"

    # 2. Mandatory 23:00 EOD exit fires with MARKET while UNCONFIRMED_TP is set
    om.sell_calls.clear()
    JsonStateStore(state_file, enable_fallback=False).save(_open_unconfirmed_tp_payload())
    clock[0] = datetime(2026, 12, 24, 23, 0, 5, tzinfo=IST)
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["depth"]["buy"][0]["price"] = 2050.0
    kite.opt_quotes["MCX:GOLDM27JAN130000CE"]["last_price"] = 2050.0
    desk_eod = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, option_sl_pct=0.20, state_file=str(state_file)),
        now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    res_eod = desk_eod.step()
    assert res_eod["action"] == "EXITED"
    assert res_eod["reason"] == "EOD"
    assert om.sell_calls[-1]["order_type"] == "MARKET"


def test_desk_ema_exit_retry_gating_double_count_and_reconcile_timer_guards(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 16, 45, 6, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))
    bars.append(
        {
            "date": datetime(2026, 12, 24, 16, 30, tzinfo=IST),
            "open": 130100.0,
            "high": 130100.0,
            "low": 124000.0,
            "close": 124000.0,
            "volume": 200,
        }
    )
    kite = FakeKite(instruments, bars)
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 2000.0}]

    class FailFirstThenMarketOM(LiveFakeOM):
        def __init__(self) -> None:
            super().__init__(kite=kite)
            self.statuses: Dict[str, Dict[str, Any]] = {}

        def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.sell_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
            order_type = kwargs.get("order_type", "LIMIT")
            oid = f"EX_{len(self.sell_calls)}"
            if order_type == "LIMIT":
                self.statuses[oid] = {"order_id": oid, "status": "OPEN", "filled_quantity": 0, "average_price": 0.0}
                return {"order_id": oid, "status": "SUBMITTED"}
            self.statuses[oid] = {"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}
            return {"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}

        def cancel_order(self, oid: str) -> bool:
            self.cancel_calls.append(oid)
            if oid in self.statuses:
                self.statuses[oid]["status"] = "CANCELLED"
            return True

        def get_order_status(self, oid: str) -> Dict[str, Any]:
            return dict(self.statuses[oid])

    state_file = tmp_path / "state.json"
    JsonStateStore(state_file, enable_fallback=False).save(
        {
            "symbol": "GOLDM",
            "contract_multiplier": 10,
            "mode": "LIVE",
            "status": "OPEN",
            "trade_date": "2026-12-24",
            "trades_today": 1,
            "direction": "BULL",
            "opt_type": "CE",
            "opt_tsym": "MCX:GOLDM27JAN130000CE",
            "entry_order_id": "ENT1",
            "entry_time": "2026-12-24T16:30:05+05:30",
            "last_eval_bar_dt": "2026-12-24T16:30:00+05:30",
            "filled_qty": 2,
            "entry_price": 2000.0,
            "tp_price": 2200.0,
        }
    )
    om = FailFirstThenMarketOM()
    desk = McxGoldm5pmBuyerDesk(
        kite=kite, order_manager=om, config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(state_file)),
        now_fn=lambda: clock[0], ledger_path=tmp_path / "ledger.csv"
    )
    desk.executor.terminal_timeout_sec = 0.01
    desk.executor.poll_sleep_sec = 0.002

    # Poll 1: EMA_EXIT fails (LIMIT timed out & cancelled) -> MUST NOT advance last_eval_bar_dt
    r1 = desk.step()
    assert r1["action"] == "EXIT_FAILED"
    assert desk.state.last_eval_bar_dt == "2026-12-24T16:30:00+05:30"
    assert desk.state.status == "OPEN"

    # Poll 2 (5s later on SAME 16:45 bar): retries EMA_EXIT immediately and escalates to MARKET
    clock[0] = datetime(2026, 12, 24, 16, 45, 11, tzinfo=IST)
    r2 = desk.step()
    assert r2["action"] == "EXITED"
    assert r2["reason"] == "EMA_EXIT"
    assert om.sell_calls[1]["order_type"] == "MARKET"

    # _apply_resting_tp_status ignores double-count when filled_qty == 0 and exit_filled_qty > 0
    desk.state.status = "OPEN"
    desk.state.filled_qty = 0
    desk.state.exit_filled_qty = 2
    desk.state.exit_price = 2200.0
    desk.state.entry_price = 2000.0
    desk.state.opt_tsym = "MCX:GOLDM27JAN130000CE"
    desk._apply_resting_tp_status("TP_DUP", {"status": "COMPLETE", "filled_quantity": 2, "average_price": 2200.0}, clock[0])
    assert desk.state.closed_trades[-1]["lots"] == 2

    # _reconcile_live_position does NOT update _last_reconcile_at on positions() failure or 1/2 empty poll,
    # and resets _last_reconcile_at = None when _resolve_flat_broker_with_resting_tp returns UNRESOLVED
    desk.state.status = "OPEN"
    desk.state.filled_qty = 2
    desk.state.tp_order_id = "TP_STUCK"
    desk.state.opt_tsym = "MCX:GOLDM27JAN130000CE"
    desk._last_reconcile_at = None
    kite.positions_error = RuntimeError("timeout")
    assert desk._reconcile_live_position(clock[0]) is None
    assert desk._last_reconcile_at is None

    kite.positions_error = None
    kite.net_positions = []
    assert desk._reconcile_live_position(clock[0]) is None
    assert desk._last_reconcile_at is None  # 1/2 pending empty poll did NOT stamp timer

    om.status_error = RuntimeError("unreadable")
    om.cancel_error = RuntimeError("unreadable")
    res_unres = desk._reconcile_live_position(clock[0] + timedelta(seconds=5))
    assert res_unres is not None
    assert res_unres["action"] == "UNRESOLVED"
    assert desk._last_reconcile_at is None


def test_desk_morning_idle_skips_history_proactive_refresh_and_startup_idle_adoption(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 24, 10, 0, 0, tzinfo=IST)]
    instruments = _make_instruments(date(2027, 2, 5), date(2027, 1, 25))
    bars = _make_uptrend_bars(datetime(2026, 12, 24, 16, 30, tzinfo=IST))

    class StartupKite(FakeKite):
        def __init__(self) -> None:
            super().__init__(instruments, bars)
            self.ltp_calls = 0
            self.order_rows: List[Dict[str, Any]] = []

        def ltp(self, symbols: Any) -> Dict[str, Any]:
            self.ltp_calls += 1
            return super().ltp(symbols)

        def orders(self) -> List[Dict[str, Any]]:
            return list(self.order_rows)

    kite = StartupKite()
    # 1. External/manual MCX GOLDM option at startup (no matching desk BUY order today) -> warns once without taking over
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 1980.0}]
    notifier = FakeNotifier()
    refresher_calls: List[bool] = []
    refreshed_kite = StartupKite()

    def _refresher(cur_kite: Any, force_login: bool = False) -> Any:
        refresher_calls.append(force_login)
        return refreshed_kite

    om = LiveFakeOM(kite=kite)
    cfg = Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(tmp_path / "state_ext.json"))
    desk = McxGoldm5pmBuyerDesk(
        kite=kite,
        order_manager=om,
        config=cfg,
        notifier=notifier,
        now_fn=lambda: clock[0],
        session_refresher=_refresher,
        ledger_path=tmp_path / "ledger.csv",
    )

    r_morning = desk.step()
    assert r_morning["action"] == "IDLE"
    assert r_morning["reason"] == "Outside entry window"
    assert kite.hist_calls == 0
    assert kite.ltp_calls == 0
    assert desk.state.status == "IDLE"
    assert len(notifier.messages) == 1
    assert "RECONCILED" in notifier.messages[0]
    assert refresher_calls == []  # before 16:00

    # Second morning poll must NOT re-alert manual position or call historical_data
    clock[0] = datetime(2026, 12, 24, 10, 1, 0, tzinfo=IST)
    assert desk.step()["action"] == "IDLE"
    assert kite.hist_calls == 0
    assert len(notifier.messages) == 1

    # 2. At >= 16:00 IST, proactive session_refresher fires ONCE per day and updates kite + LIVE om.kite
    clock[0] = datetime(2026, 12, 24, 16, 0, 5, tzinfo=IST)
    desk.step()
    assert refresher_calls == [False]
    assert desk.kite is refreshed_kite
    assert om.kite is refreshed_kite

    clock[0] = datetime(2026, 12, 24, 16, 1, 0, tzinfo=IST)
    desk.step()
    assert refresher_calls == [False]  # still once today

    # 3. Fresh LIVE desk with matching BUY NRML order from today for active expiry adopts OPEN + places resting TP
    kite2 = StartupKite()
    kite2.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN130000CE", "quantity": 2, "average_price": 2000.0}]
    kite2.order_rows = [
        {
            "order_id": "DESK_BUY_1",
            "tradingsymbol": "GOLDM27JAN130000CE",
            "product": "NRML",
            "transaction_type": "BUY",
            "status": "COMPLETE",
            "filled_quantity": 2,
            "average_price": 2000.0,
            "order_timestamp": datetime(2026, 12, 24, 16, 30, 5),
        }
    ]
    om2 = LiveFakeOM(tp_status={"order_id": "TP_NEW_1", "status": "OPEN", "filled_quantity": 0}, kite=kite2)
    clock2 = [datetime(2026, 12, 24, 16, 35, 0, tzinfo=IST)]
    desk2 = McxGoldm5pmBuyerDesk(
        kite=kite2,
        order_manager=om2,
        config=Mcx5pmBuyerConfig(mode="LIVE", lots=2, state_file=str(tmp_path / "state_adopt.json")),
        notifier=FakeNotifier(),
        now_fn=lambda: clock2[0],
        ledger_path=tmp_path / "ledger2.csv",
    )
    res_adopt = desk2.step()
    assert res_adopt["action"] == "HOLD"
    assert desk2.state.status == "OPEN"
    assert desk2.state.filled_qty == 2
    assert desk2.state.entry_order_id == "DESK_BUY_1"
    assert desk2.state.tp_order_id == "TP_NEW_1"
    assert desk2.state.trades_today == 1
