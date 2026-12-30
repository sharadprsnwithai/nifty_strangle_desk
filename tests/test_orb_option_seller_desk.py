"""Unit tests for OrbOptionSellerDesk and run_orb_option_seller_desk CLI."""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pandas as pd
import pytest

from scripts.run_orb_option_seller_desk import build_parser, main as cli_main
from strategy.orb_option_seller_desk import OrbOptionSellerDesk, OrbSellerState
from strategy.order_manager import OrderManager


class _FakeKite:
    VARIETY_REGULAR = "regular"
    EXCHANGE_NFO = "NFO"
    TRANSACTION_TYPE_BUY = "BUY"
    TRANSACTION_TYPE_SELL = "SELL"
    PRODUCT_MIS = "MIS"
    VALIDITY_DAY = "DAY"
    ORDER_TYPE_LIMIT = "LIMIT"
    ORDER_TYPE_MARKET = "MARKET"

    def __init__(
        self,
        bars: List[Dict[str, Any]] | None = None,
        ltps: Dict[str, float] | None = None,
        net_positions: List[Dict[str, Any]] | None = None,
        raise_positions: bool = False,
    ) -> None:
        self._bars = bars or []
        self._ltps = ltps or {}
        self._net_positions = net_positions or []
        self._raise_positions = raise_positions
        self.orders: List[Dict[str, Any]] = []
        self.cancelled: List[str] = []
        self._histories: Dict[str, List[Dict[str, Any]]] = {}
        self._seq = 0
        self.last_hist_window: tuple[datetime, datetime] | None = None
        self.instruments_calls = 0

    def instruments(self, exchange: str = "NFO") -> List[Dict[str, Any]]:
        self.instruments_calls += 1
        return _instruments()

    def historical_data(self, token: int, from_dt: datetime, to_dt: datetime, interval: str) -> List[Dict[str, Any]]:
        self.last_hist_window = (from_dt, to_dt)
        return self._bars

    def ltp(self, symbols: List[str]) -> Dict[str, Dict[str, float]]:
        return {s: {"last_price": self._ltps[s]} for s in symbols if s in self._ltps}

    def positions(self) -> Dict[str, List[Dict[str, Any]]]:
        if self._raise_positions:
            raise RuntimeError("positions API timeout")
        return {"net": self._net_positions}

    def place_order(self, **kwargs: Any) -> str:
        self._seq += 1
        oid = f"ORD_{self._seq}"
        self.orders.append({"order_id": oid, **kwargs})
        self._histories[oid] = [{
            "status": "COMPLETE",
            "filled_quantity": int(kwargs["quantity"]),
            "average_price": float(kwargs.get("price") or 100.0),
        }]
        return oid

    def cancel_order(self, variety: str = "regular", order_id: str = "") -> bool:
        self.cancelled.append(order_id)
        if order_id in self._histories and self._histories[order_id]:
            last = dict(self._histories[order_id][-1])
            if str(last.get("status") or "").upper() not in ("COMPLETE", "REJECTED", "CANCELLED"):
                last["status"] = "CANCELLED"
                last["pending_quantity"] = 0
                self._histories[order_id].append(last)
        return True

    def order_history(self, order_id: str) -> List[Dict[str, Any]]:
        return self._histories.get(order_id, [])


def _instruments() -> List[Dict[str, Any]]:
    exp = date.today().strftime("%Y-%m-%d")
    return [
        {"name": "NIFTY", "instrument_type": "PE", "strike": 25050.0, "expiry": exp, "tradingsymbol": "NIFTY25050PE", "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "CE", "strike": 25050.0, "expiry": exp, "tradingsymbol": "NIFTY25050CE", "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "PE", "strike": 25000.0, "expiry": exp, "tradingsymbol": "NIFTY25000PE", "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "CE", "strike": 25000.0, "expiry": exp, "tradingsymbol": "NIFTY25000CE", "lot_size": 65},
        {"name": "NIFTY", "instrument_type": "CE", "strike": 24950.0, "expiry": exp, "tradingsymbol": "NIFTY24950CE", "lot_size": 65},
    ]


def _tag_exc(exc: BaseException, **attrs: Any) -> None:
    for key, val in attrs.items():
        setattr(exc, key, val)


def _trending_bars(day: date) -> List[Dict[str, Any]]:
    prev = day - timedelta(days=1)
    rows: List[Dict[str, Any]] = []
    cur = datetime(prev.year, prev.month, prev.day, 9, 15)
    for i in range(75):
        b = 25000.0 + (i % 3) * 2.0
        rows.append({"date": cur, "open": b, "high": b + 5.0, "low": b - 5.0, "close": b + 1.0})
        cur += timedelta(minutes=5)
    cur = datetime(day.year, day.month, day.day, 9, 15)
    for i in range(10):
        t = cur.time()
        if (t.hour, t.minute) == (9, 15):
            o, h, low, c = 25010.0, 25030.0, 24990.0, 25015.0
        elif (t.hour, t.minute) in ((9, 20), (9, 25)):
            o, h, low, c = 25010.0, 25050.0, 25000.0, 25025.0
        else:
            k = i - 2
            c = 25025.0 + k * 18.0
            o = c - 14.0
            h, low = c + 4.0, o - 4.0
        rows.append({"date": cur, "open": o, "high": h, "low": low, "close": c})
        cur += timedelta(minutes=5)
    return rows


def test_state_dataclass_round_trip_preserves_extra() -> None:
    raw = {"date": "2026-12-03", "mode": "LIVE", "status": "OPEN", "trades_today": 1, "custom_tag": "x"}
    restored = OrbSellerState.from_dict(raw).to_dict()
    assert restored["custom_tag"] == "x"
    assert restored["trades_today"] == 1


def test_entry_stop_single_reversal_and_max_two_trades(tmp_path: Path) -> None:
    today = datetime.now().date()
    bars = _trending_bars(today)
    kite = _FakeKite(
        bars=bars,
        ltps={
            "NFO:NIFTY25050PE": 120.0,
            "NFO:NIFTY25000CE": 110.0,
            "NSE:NIFTY 50": 25060.0,
        },
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    insts = _instruments()

    # 1. Breakout entry at 09:42 (after 09:35-09:40 bar closes > 25050)
    status = desk.step(kite, insts, lots=10, exit_cutoff_time=time(15, 10), skip_event_days=False, now_dt=datetime.combine(today, time(9, 42)))
    assert status == "OPEN"
    assert desk.state["opt_type"] == "PE"
    assert desk.state["trades_today"] == 1
    assert desk.state["quantity"] == 650

    # 2. Spot drops to range_low (25000) -> exits PE and reverses to CE
    kite._ltps["NSE:NIFTY 50"] = 24998.0
    status = desk.step(kite, insts, lots=10, exit_cutoff_time=time(15, 10), skip_event_days=False, now_dt=datetime.combine(today, time(10, 10)))
    assert status == "OPEN"
    assert desk.state["opt_type"] == "CE"
    assert desk.state["trades_today"] == 2

    # 3. Spot rallies to range_high (25050) -> exits CE and stays CLOSED (no 3rd trade)
    kite._ltps["NSE:NIFTY 50"] = 25052.0
    status = desk.step(kite, insts, lots=10, exit_cutoff_time=time(15, 10), skip_event_days=False, now_dt=datetime.combine(today, time(10, 30)))
    assert status == "CLOSED"
    assert desk.state["trades_today"] == 2
    assert desk.state["exit_reason"] == "SPOT_STOP_RH"


def test_eod_1510_square_off_fires_without_quotes(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={})  # Missing quotes
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 95.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })
    status = desk.step(kite, _instruments(), exit_cutoff_time=time(15, 10), now_dt=datetime.combine(today, time(15, 10)))
    assert status == "CLOSED"
    assert desk.state["exit_reason"] == "EOD_CUTOFF"


def test_live_entry_pending_recovery_adopts_or_resets(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite_short = _FakeKite(net_positions=[{"tradingsymbol": "NIFTY25050PE", "quantity": -650, "average_price": 115.0}])
    om = OrderManager(mode="LIVE", kite=kite_short)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live_state.json")
    desk.state.update({"status": "ENTRY_PENDING", "symbol": "NFO:NIFTY25050PE", "trades_today": 1, "quantity": 650})

    # Unreadable broker -> stays ENTRY_PENDING
    kite_short._raise_positions = True
    assert desk.step(kite_short, _instruments(), now_dt=datetime.combine(today, time(10, 0))) == "ENTRY_PENDING"

    # Broker confirms short -> adopts OPEN without re-selling
    kite_short._raise_positions = False
    kite_short._ltps = {"NFO:NIFTY25050PE": 110.0, "NSE:NIFTY 50": 25060.0}
    desk.state["range_high"] = 25050.0
    desk.state["range_low"] = 25000.0
    desk.state["opt_type"] = "PE"
    assert desk.step(kite_short, _instruments(), now_dt=datetime.combine(today, time(10, 1))) == "OPEN"
    assert desk.state["entry_price"] == 115.0
    assert len(kite_short.orders) == 0


def test_cli_defaults_and_refuses_once_with_live() -> None:
    parsed = build_parser().parse_args([])
    assert parsed.lots == 10
    assert parsed.exit_time == "15:10"
    assert parsed.profit_target == 0.0
    assert parsed.mtm_step_lock is True
    assert parsed.candle_buffer == 5
    custom = build_parser().parse_args(["--profit-target", "21000", "--no-mtm-step-lock", "--exit-time", "15:05"])
    assert custom.profit_target == 21000.0
    assert custom.mtm_step_lock is False
    assert custom.exit_time == "15:05"
    assert cli_main(["--live", "--once"]) == 2


def test_five_sec_buffer_and_ignores_current_forming_candle(tmp_path: Path) -> None:
    today = datetime.now().date()
    bars = _trending_bars(today)
    # Remove post-09:35 bars; make 09:30 bar stay inside range [25000, 25050],
    # while 09:35 (still forming during 09:35:00-09:39:59) has broken above 25050.
    filtered = [b for b in bars if b["date"] <= datetime.combine(today, time(9, 35))]
    for b in filtered:
        if b["date"] == datetime.combine(today, time(9, 30)):
            b.update({"open": 25020.0, "high": 25045.0, "low": 25010.0, "close": 25030.0})
        elif b["date"] == datetime.combine(today, time(9, 35)):
            b.update({"open": 25030.0, "high": 25070.0, "low": 25025.0, "close": 25065.0})

    kite = _FakeKite(
        bars=filtered,
        ltps={"NFO:NIFTY25050PE": 120.0, "NSE:NIFTY 50": 25065.0},
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    insts = _instruments()

    # At 09:35:04 (< 5s buffer), step stays IDLE and does not even evaluate bars
    status = desk.step(
        kite, insts, lots=10, candle_buffer_sec=5, skip_event_days=False,
        now_dt=datetime.combine(today, time(9, 35, 4)),
    )
    assert status == "IDLE"
    assert desk._last_checked_bar_start is None

    # At 09:35:05 (>= 5s buffer), 09:35 forming bar is ignored; only completed 09:30 (inside range) is checked -> IDLE
    status = desk.step(
        kite, insts, lots=10, candle_buffer_sec=5, skip_event_days=False,
        now_dt=datetime.combine(today, time(9, 35, 5)),
    )
    assert status == "IDLE"
    assert desk._last_checked_bar_start == datetime.combine(today, time(9, 35))

    # At 09:40:04 (< 5s buffer after 09:35 close), still waits in IDLE
    status = desk.step(
        kite, insts, lots=10, candle_buffer_sec=5, skip_event_days=False,
        now_dt=datetime.combine(today, time(9, 40, 4)),
    )
    assert status == "IDLE"

    # At 09:40:05 (>= 5s buffer), 09:35 bar is now complete -> triggers BULL entry
    status = desk.step(
        kite, insts, lots=10, candle_buffer_sec=5, skip_event_days=False,
        now_dt=datetime.combine(today, time(9, 40, 5)),
    )
    assert status == "OPEN"
    assert desk.state["opt_type"] == "PE"


def test_delayed_previous_bar_retries_instead_of_skipping(tmp_path: Path) -> None:
    today = datetime.now().date()
    bars = _trending_bars(today)
    lagging_bars = [b for b in bars if b["date"] < datetime.combine(today, time(9, 35))]
    complete_bars = [b for b in bars if b["date"] <= datetime.combine(today, time(9, 35))]
    for b in complete_bars:
        if b["date"] == datetime.combine(today, time(9, 35)):
            b.update({"open": 25030.0, "high": 25070.0, "low": 25025.0, "close": 25065.0})

    kite = _FakeKite(
        bars=lagging_bars,
        ltps={"NFO:NIFTY25050PE": 120.0, "NSE:NIFTY 50": 25065.0},
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")

    # At 09:40:05, 09:35 bar hasn't arrived from Kite yet -> must NOT lock _last_checked_bar_start
    assert desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(9, 40, 5))) == "IDLE"
    assert desk._last_checked_bar_start is None

    # At 09:40:10, 09:35 bar arrives -> immediately evaluates and enters
    kite._bars = complete_bars
    assert desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(9, 40, 10))) == "OPEN"
    assert desk.state["opt_type"] == "PE"


def test_reversal_failure_stays_closed_never_reverts_to_idle(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={
            "NFO:NIFTY25050PE": 130.0,
            "NSE:NIFTY 50": 24998.0,
            # NFO:NIFTY25000CE omitted -> ltp <= 0 on reversal
        }
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 125.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    status = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 15)))
    assert status == "CLOSED"
    assert desk.state["trades_today"] == 1

    # Also verify ENTRY_PENDING rollover for reversal (trades_today == 2) when broker confirms flat -> CLOSED
    desk_live = OrbOptionSellerDesk(OrderManager(mode="LIVE", kite=kite), state_file=tmp_path / "live.json")
    desk_live.state.update({"status": "ENTRY_PENDING", "symbol": "NFO:NIFTY25000CE", "trades_today": 2, "quantity": 650})
    assert desk_live.step(kite, _instruments(), now_dt=datetime.combine(today, time(10, 16))) == "CLOSED"
    assert desk_live.state["trades_today"] == 1


def test_partial_spot_stop_exit_completes_even_if_spot_bounces_inside_range(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={
            "NFO:NIFTY25050PE": 135.0,
            "NFO:NIFTY25000CE": 115.0,
            "NFO:NIFTY25050CE": 115.0,
            "NSE:NIFTY 50": 24998.0,
        }
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 130.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # First exit fills only 325/650
    orig_buy = om.buy_to_cover
    calls = {"n": 0}

    def _partial_then_full(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        calls["n"] += 1
        res = orig_buy(*args, **kwargs)
        if calls["n"] == 1:
            om._paper_orders[res["order_id"]]["filled_quantity"] = 325
        return res

    with patch.object(om, "buy_to_cover", side_effect=_partial_then_full):
        status = desk.step(kite, _instruments(), order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(10, 15)))
        assert status == "OPEN"
        assert desk.state["quantity"] == 325
        assert desk.state["exit_pending_reason"] == "SPOT_STOP_RL"

        # Spot bounces back inside range (25030 > 25000), yet exit MUST finish and reverse!
        kite._ltps["NSE:NIFTY 50"] = 25030.0
        status = desk.step(kite, _instruments(), order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(10, 15, 5)))
        assert status == "OPEN"
        assert desk.state["opt_type"] == "CE"
        assert desk.state["trades_today"] == 2
        assert desk.state["exit_pending_reason"] is None


def test_reversal_fetches_fresh_post_exit_spot_for_strike(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={"NFO:NIFTY25050PE": 140.0, "NFO:NIFTY24950CE": 125.0, "NSE:NIFTY 50": 24998.0}
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 130.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # Simulate spot moving down to 24960 while Trade 1 exit executes -> post-exit ATM is 24950CE
    orig_exit = desk.exit_position

    def _exit_with_spot_move(*args: Any, **kwargs: Any) -> bool:
        ok = orig_exit(*args, **kwargs)
        kite._ltps["NSE:NIFTY 50"] = 24960.0
        return ok

    with patch.object(desk, "exit_position", side_effect=_exit_with_spot_move):
        status = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 15)))
        assert status == "OPEN"
        assert desk.state["symbol"] == "NFO:NIFTY24950CE"
        assert desk.state["strike"] == 24950.0


def test_run_loop_respects_market_closed_and_midnight_rollover(tmp_path: Path) -> None:
    kite = _FakeKite()
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state["date"] = "2026-12-02"
    desk.state["status"] = "CLOSED"

    times = iter([
        datetime(2026, 12, 3, 9, 0),   # Market closed (tuple False) -> sleeps 60s, no instruments/step
        datetime(2026, 12, 3, 9, 31),  # New day open -> resets state, fetches instruments, runs step
    ])
    sleep_calls: List[int] = []

    def _fake_sleep(secs: int) -> None:
        sleep_calls.append(secs)
        if len(sleep_calls) >= 2:
            raise KeyboardInterrupt

    def _fake_market_open(dt: datetime, ignore_holidays: bool = False) -> tuple[bool, str]:
        if dt.hour < 9 or (dt.hour == 9 and dt.minute < 15):
            return False, "Pre-market"
        return True, "Open"

    with (
        patch("strategy.orb_option_seller_desk.datetime") as mock_dt,
        patch("strategy.orb_option_seller_desk.is_market_open", side_effect=_fake_market_open),
        patch("strategy.orb_option_seller_desk.py_time.sleep", side_effect=_fake_sleep),
    ):
        mock_dt.now.side_effect = lambda: next(times)
        mock_dt.strptime = datetime.strptime
        desk.run_loop(kite, poll_seconds=5, skip_event_days=False)

    assert sleep_calls == [60, 5]
    assert kite.instruments_calls == 1
    assert desk.state["date"] == "2026-12-03"
    assert desk.state["status"] == "IDLE"


def test_live_verify_cancels_on_timeout_and_recovers_slice_exception(tmp_path: Path) -> None:
    kite = _FakeKite()
    kite._histories["OPEN_ORD"] = [{"status": "OPEN", "filled_quantity": 0, "average_price": 0.0}]
    kite._histories["SLICE_1"] = [{"status": "COMPLETE", "filled_quantity": 325, "average_price": 130.0}]
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live.json")

    ok, fq, _, msg = desk._verify_order_fill("OPEN_ORD", fallback_price=100.0, expected_qty=650, timeout_sec=0)
    assert not ok
    assert fq == 0
    assert msg == "TIMEOUT_CANCELLED"
    assert kite.cancelled == ["OPEN_ORD"]

    # Simulate buy_to_cover raising with placed_order_ids on partial slice
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 130.0,
        "exit_pending_reason": "SPOT_STOP_RL",
    })
    err = RuntimeError("slice 2 failed")
    _tag_exc(err, placed_order_ids=["SLICE_1"])
    kite._net_positions = [{"tradingsymbol": "NIFTY25050PE", "quantity": -650, "average_price": 120.0}]

    def _buy_fail_after_slice1(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        kite._net_positions = [{"tradingsymbol": "NIFTY25050PE", "quantity": -325, "average_price": 120.0}]
        raise err

    with patch.object(om, "buy_to_cover", side_effect=_buy_fail_after_slice1):
        closed = desk.exit_position(kite, "SPOT_STOP_RL", order_type="MARKET")
    assert closed is False
    assert desk.state["quantity"] == 325
    assert desk.state["exit_pending_reason"] == "SPOT_STOP_RL"


def test_half_up_rounding_peer_orb_exclusion_and_range_persistence(tmp_path: Path) -> None:
    today = datetime.now().date()
    # Half-up rounding: 25025 -> 25050 (not 25000)
    sym, strike, _, _ = OrbOptionSellerDesk.resolve_option_contract(_instruments(), spot=25025.0, opt_type="PE", today_date=today)
    assert strike == 25050.0
    assert sym == "NFO:NIFTY25050PE"

    # Peer orb_option_seller_state.json holds NIFTY25050PE -> excludes it and shifts to NIFTY25000PE
    orb_state_path = tmp_path / "orb_option_seller_state.json"
    orb_state_path.write_text(
        json.dumps({"date": today.strftime("%Y-%m-%d"), "status": "OPEN", "symbol": "NFO:NIFTY25050PE"}),
        encoding="utf-8",
    )

    bars = _trending_bars(today)
    # Remove breakout bars past 09:30 and keep 09:30 inside range so IDLE persists range_high/low without entering
    pre_break = [b for b in bars if b["date"] <= datetime.combine(today, time(9, 30))]
    for b in pre_break:
        if b["date"] == datetime.combine(today, time(9, 30)):
            b.update({"open": 25020.0, "high": 25045.0, "low": 25010.0, "close": 25025.0})

    kite = _FakeKite(bars=pre_break, ltps={"NFO:NIFTY25000PE": 100.0})
    desk = OrbOptionSellerDesk(OrderManager(mode="PAPER"), state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(9, 35, 5)))
    assert kite.last_hist_window is not None
    assert (kite.last_hist_window[1] - kite.last_hist_window[0]).days == 12
    assert desk.state["range_high"] == 25050.0
    assert desk.state["range_low"] == 25000.0

    # Now enter BULL near 25050 -> skips peer NIFTY25050PE and picks NIFTY25000PE
    entered = desk.enter_position(
        kite,
        _instruments(),
        signal={"direction": "BULL", "opt_type": "PE", "spot": 25055.0, "orb_high": 25050.0, "orb_low": 25000.0},
        now_dt=datetime.combine(today, time(9, 40, 5)),
    )
    assert entered is True
    assert desk.state["symbol"] == "NFO:NIFTY25000PE"


def test_normal_return_sliced_exit_does_not_double_count_and_reconciles_flipped_long(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={"NFO:NIFTY25050PE": 130.0},
        net_positions=[{"tradingsymbol": "NIFTY25050PE", "quantity": -650, "average_price": 120.0}],
    )
    om = OrderManager(mode="LIVE", kite=kite)
    om._sliced_orders["ORD_1"] = ["ORD_1", "ORD_2"]
    kite._histories["ORD_1"] = [{"status": "OPEN", "filled_quantity": 0, "average_price": 0.0}]
    kite._histories["ORD_2"] = [{"status": "COMPLETE", "filled_quantity": 325, "average_price": 130.0}]
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 130.0,
        "exit_pending_reason": "SPOT_STOP_RL",
    })
    # Return normal sliced dict where _verify_order_fill yields 0 on first check,
    # then _recover_exit_slice_fills queries primary_id ONLY (325, not 325+325=650!).
    with (
        patch.object(om, "buy_to_cover", return_value={"order_id": "ORD_1", "order_ids": ["ORD_1", "ORD_2"]}),
        patch.object(desk, "_verify_order_fill", side_effect=[
            (False, 0, 130.0, "OPEN"),
            (True, 325, 130.0, "COMPLETE"),
        ]),
    ):
        closed = desk.exit_position(kite, "SPOT_STOP_RL", order_type="MARKET")
    assert closed is False
    assert desk.state["quantity"] == 325

    # Manual close flipped broker net long (+650) + stale exit_pending_reason -> reconciles CLOSED & clears pending
    kite._net_positions = [{"tradingsymbol": "NIFTY25050PE", "quantity": 650, "average_price": 130.0}]
    desk._last_reconcile_ts = 0.0
    assert desk.reconcile_positions(kite, now_dt=datetime.combine(today, time(10, 30))) is False
    assert desk.state["status"] == "CLOSED"
    assert desk.state["exit_pending_reason"] is None


def test_timeout_partial_reconciles_late_broker_fill_and_aware_utc_converts_to_ist(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={"NFO:NIFTY25050PE": 120.0},
        net_positions=[{"tradingsymbol": "NIFTY25050PE", "quantity": -650, "average_price": 118.0}],
    )
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live.json")
    with patch.object(desk, "_verify_order_fill", return_value=(True, 325, 120.0, "TIMEOUT_PARTIAL")):
        entered = desk.enter_position(
            kite,
            _instruments(),
            signal={"direction": "BULL", "opt_type": "PE", "spot": 25055.0, "orb_high": 25050.0, "orb_low": 25000.0},
            lots=10,
            now_dt=datetime.combine(today, time(9, 40, 5)),
        )
    assert entered is True
    assert desk.state["quantity"] == 650
    assert desk.state["entry_price"] == 118.0
    assert desk.state["lots"] == 10

    # UTC-aware 04:10:05 UTC == 09:40:05 IST -> evaluates completed 09:35 bar
    bars = _trending_bars(today)
    kite._bars = bars
    utc_dt = datetime.combine(today, time(4, 10, 5), tzinfo=timezone.utc)
    sig = OrbOptionSellerDesk.evaluate_signal(
        pd.DataFrame(bars),
        target_date=today,
        now_dt=utc_dt,
    )
    assert sig is not None
    assert sig["bar_time"] == "09:35"


def test_cli_rejects_invalid_lots_poll_and_time() -> None:
    with pytest.raises(SystemExit):
        cli_main(["--lots", "0"])
    with pytest.raises(SystemExit):
        cli_main(["--poll", "0"])
    with pytest.raises(SystemExit):
        cli_main(["--exit-time", "not-a-time"])
    with pytest.raises(SystemExit):
        cli_main(["--profit-target", "-100"])
    with pytest.raises(SystemExit):
        cli_main(["--max-loss", "-50"])


def test_live_eod_cutoff_uses_limit_first_and_market_sets_protection(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={"NFO:NIFTY26D1525900CE": 238.55, "NSE:NIFTY 50": 25950.0},
        net_positions=[{"tradingsymbol": "NIFTY26D1525900CE", "quantity": -650, "average_price": 210.0}],
    )
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY26D1525900CE",
        "quantity": 650,
        "entry_price": 210.0,
        "current_ltp": 238.55,
        "trades_today": 1,
    })

    status = desk.step(
        kite,
        _instruments(),
        order_type="LIMIT",
        limit_buffer_pct=0.05,
        exit_cutoff_time=time(15, 10),
        now_dt=datetime.combine(today, time(15, 10, 4)),
    )
    assert status == "CLOSED"
    assert desk.state["exit_reason"] == "EOD_CUTOFF"
    assert len(kite.orders) == 1
    assert kite.orders[0]["order_type"] == kite.ORDER_TYPE_LIMIT
    assert kite.orders[0]["price"] == 250.5

    # Explicit MARKET buy_to_cover must include market_protection=-1
    om.buy_to_cover("NFO:NIFTY26D1525900CE", 650, 238.55, reason="TEST_MKT", order_type="MARKET")
    assert kite.orders[-1]["order_type"] == kite.ORDER_TYPE_MARKET
    assert kite.orders[-1]["market_protection"] == -1


def test_live_market_exit_rejection_falls_back_to_limit(tmp_path: Path) -> None:
    kite = _FakeKite(
        ltps={"NFO:NIFTY26D1525900CE": 238.55},
        net_positions=[{"tradingsymbol": "NIFTY26D1525900CE", "quantity": -650, "average_price": 210.0}],
    )
    orig_place_order = kite.place_order

    def _reject_market(**kwargs: Any) -> str:
        if kwargs.get("order_type") == kite.ORDER_TYPE_MARKET:
            raise RuntimeError("Market orders without market protection are not allowed via API.")
        return orig_place_order(**kwargs)

    kite.place_order = _reject_market  # type: ignore[method-assign]
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY26D1525900CE",
        "quantity": 650,
        "entry_price": 210.0,
        "current_ltp": 238.55,
    })

    closed = desk.exit_position(kite, "EOD_CUTOFF", order_type="MARKET")
    assert closed is True
    assert desk.state["status"] == "CLOSED"
    assert desk.state["exit_reason"] == "EOD_CUTOFF"
    assert len(kite.orders) == 1
    assert kite.orders[0]["order_type"] == kite.ORDER_TYPE_LIMIT


def test_live_reconcile_skips_empty_net_positions(tmp_path: Path) -> None:
    kite = _FakeKite(net_positions=[])
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY26D1525900CE",
        "quantity": 650,
        "entry_price": 210.0,
        "current_ltp": 238.55,
    })

    still_open = desk.reconcile_positions(kite)
    assert still_open is True
    assert desk.state["status"] == "OPEN"


def test_order_manager_set_lot_size_and_paper_zero_fill(tmp_path: Path) -> None:
    kite = _FakeKite()
    om_live = OrderManager(mode="LIVE", kite=kite)
    om_live.set_lot_size(50)
    assert om_live.lot_size == 50
    om_live.sell("NFO:NIFTY26D1525900CE", 1800, 100.0, order_type="LIMIT")
    assert [o["quantity"] for o in kite.orders] == [1750, 50]

    om_paper = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om_paper, state_file=tmp_path / "paper.json")
    res = om_paper.buy_to_cover("NFO:NIFTY25050PE", 650, 120.0, reason="TEST")
    om_paper._paper_orders[res["order_id"]]["filled_quantity"] = 0
    ok, fq, _, msg = desk._verify_order_fill(res["order_id"], fallback_price=120.0, expected_qty=650)
    assert ok is False
    assert fq == 0
    assert msg == "PAPER_ZERO_FILL"


def test_live_verify_retries_transient_error_before_complete(tmp_path: Path) -> None:
    kite = _FakeKite()
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "live.json")

    calls = {"n": 0}

    def _flaky_status(_oid: str) -> Dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"order_id": "ORD_1", "status": "ERROR", "filled_quantity": 0, "average_price": 0.0}
        return {"order_id": "ORD_1", "status": "COMPLETE", "filled_quantity": 650, "average_price": 240.0}

    with patch.object(om, "get_order_status", side_effect=_flaky_status), patch("strategy.orb_option_seller_desk.py_time.sleep"):
        ok, fq, px, msg = desk._verify_order_fill("ORD_1", fallback_price=238.0, expected_qty=650, timeout_sec=5)
    assert ok is True
    assert fq == 650
    assert px == 240.0
    assert msg == "COMPLETE"


def test_empty_bars_does_not_skip_bar_and_reversal_pending_recovers(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(bars=[], ltps={"NSE:NIFTY 50": 24990.0, "NFO:NIFTY25000CE": 115.0})
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")

    status = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(9, 40, 10)))
    assert status == "IDLE"
    assert desk._last_checked_bar_start is None

    # Simulate crash recovery where reversal_pending=True while status=CLOSED after Trade 1
    desk.state.update({
        "status": "CLOSED",
        "reversal_pending": True,
        "trades_today": 1,
        "opt_type": "PE",
        "range_high": 25050.0,
        "range_low": 25000.0,
        "spot_ltp": 24990.0,
    })
    status = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 16)))
    assert status == "OPEN"
    assert desk.state["opt_type"] == "CE"
    assert desk.state["trades_today"] == 2
    assert desk.state["reversal_pending"] is False


def test_orb_desk_state_fallback_triggers_telegram_alert(tmp_path: Path) -> None:
    notifier_msgs: List[str] = []

    class _Notifier:
        def send_message(self, msg: str) -> None:
            notifier_msgs.append(msg)

    desk = OrbOptionSellerDesk(
        OrderManager(mode="PAPER"),
        state_file=tmp_path / "orb_state.json",
        notifier=_Notifier(),  # type: ignore[arg-type]
        event_file=tmp_path / "no_events.json",
    )
    fallback_path = desk._store.fallback_file
    if fallback_path.exists():
        fallback_path.unlink()

    with patch.object(desk._store, "_atomic_write_json", side_effect=[OSError("disk full"), None]):
        desk.save_state()

    assert len(notifier_msgs) == 1
    assert "State Warning" in notifier_msgs[0]
    assert "disk full" in notifier_msgs[0]


def test_orb_non_terminal_cancel_defers_market_escalation(tmp_path: Path) -> None:
    kite = _FakeKite(
        ltps={"NFO:NIFTY25050PE": 140.0},
        net_positions=[{"tradingsymbol": "NIFTY25050PE", "quantity": -650, "average_price": 120.0}],
    )
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "orb.json", event_file=tmp_path / "no_events.json")
    desk.state.update({"status": "OPEN", "symbol": "NFO:NIFTY25050PE", "quantity": 650, "entry_price": 120.0, "lot_size": 65})

    with patch.object(desk, "_verify_order_fill", return_value=(False, 0, 140.0, "NON_TERMINAL_CANCEL")), \
         patch.object(om, "buy_to_cover", return_value={"order_id": "EXIT_ORD_1"}) as mock_btc:
        closed = desk.exit_position(kite, "SPOT_STOP_RL", order_type="LIMIT")

    assert closed is False
    assert mock_btc.call_count == 1
    assert desk.state["exit_order_id"] == "EXIT_ORD_1"


def test_orb_recover_exit_slice_fills_blends_untracked_qty_at_fallback_ltp(tmp_path: Path) -> None:
    kite = _FakeKite(net_positions=[])
    om = OrderManager(mode="LIVE", kite=kite)
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "orb.json")

    with patch.object(desk, "_verify_order_fill", return_value=(True, 1755, 130.0, "COMPLETE")), \
         patch("strategy.orb_option_seller_desk.get_broker_net_short", return_value=(0, 0.0)):
        qty, avg_px = desk._recover_exit_slice_fills(kite, "NFO:NIFTY25050PE", 1950, ["SLICE_1"], fallback_ltp=140.0)

    assert qty == 1950
    # (1755 * 130 + 195 * 140) / 1950 = 131.0 (not 117.0)
    assert avg_px == 131.0


def test_compute_mtf_rsi_converts_utc_timestamps_to_ist() -> None:
    from datetime import timezone
    from strategy.indicators import compute_mtf_rsi

    rows = []
    for i in range(25):
        dt_utc = datetime(2026, 11, 3, 3, 45, tzinfo=timezone.utc) + timedelta(minutes=5 * i)
        rows.append({"date": dt_utc, "open": 25000 + i, "high": 25005 + i, "low": 24995 + i, "close": 25002 + i})
    df = pd.DataFrame(rows)
    res = compute_mtf_rsi(df, now_dt=datetime(2026, 11, 3, 11, 0))
    assert not res.empty
    assert res["dt"].min() == datetime(2026, 11, 3, 9, 15)


def test_profit_target_21k_books_full_profit_without_reversal(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={
            "NFO:NIFTY25050PE": 90.0,
            "NSE:NIFTY 50": 25120.0,
        }
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 120.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # Unrealized profit = (120 - 90) * 650 = 19,500 < 21,000 -> stays OPEN
    status = desk.step(
        kite, _instruments(), profit_target_rs=21000.0, skip_event_days=False, now_dt=datetime.combine(today, time(11, 0))
    )
    assert status == "OPEN"

    # Unrealized profit = (120 - 87) * 650 = 21,450 >= 21,000 -> books full profit & closes
    kite._ltps["NFO:NIFTY25050PE"] = 87.0
    status = desk.step(
        kite, _instruments(), profit_target_rs=21000.0, skip_event_days=False, now_dt=datetime.combine(today, time(11, 5))
    )
    assert status == "CLOSED"
    assert desk.state["exit_reason"] == "PROFIT_TARGET"
    assert desk.state["quantity"] == 0
    assert desk.state["trades_today"] == 1
    assert desk.state["reversal_pending"] is False
    assert desk.state["realized_pnl"] == 21450.0


def test_profit_target_configurable_and_zero_disables(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25050PE": 70.0, "NSE:NIFTY 50": 25150.0})
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 120.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # profit_target_rs=0 disables profit booking even at +32,500 Rs
    status = desk.step(
        kite, _instruments(), profit_target_rs=0.0, skip_event_days=False, now_dt=datetime.combine(today, time(12, 0))
    )
    assert status == "OPEN"

    # Custom target 30,000 triggers at +32,500
    status = desk.step(
        kite, _instruments(), profit_target_rs=30000.0, skip_event_days=False, now_dt=datetime.combine(today, time(12, 1))
    )
    assert status == "CLOSED"
    assert desk.state["exit_reason"] == "PROFIT_TARGET"


def test_profit_target_uses_total_daily_pnl_and_completes_partial_exit(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25000CE": 85.0, "NSE:NIFTY 50": 24900.0})
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25000CE",
        "opt_type": "CE",
        "direction": "BEAR",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 120.0,
        "realized_pnl": -6500.0,
        "trades_today": 2,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # Trade 2 unrealized = (120 - 85)*650 = 22,750, but net daily = 22,750 - 6,500 = 16,250 < 21,000
    status = desk.step(
        kite, _instruments(), profit_target_rs=21000.0, skip_event_days=False, now_dt=datetime.combine(today, time(13, 0))
    )
    assert status == "OPEN"

    # Trade 2 LTP drops to 77.0 -> net daily = (120 - 77)*650 - 6,500 = 21,450 >= 21,000
    # Simulate partial fill (325/650) on first poll, then LTP ticks up to 80.0 (below 21k) on second poll
    kite._ltps["NFO:NIFTY25000CE"] = 77.0
    orig_buy = om.buy_to_cover
    calls = {"n": 0}

    def _partial_then_full(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        calls["n"] += 1
        res = orig_buy(*args, **kwargs)
        if calls["n"] == 1:
            om._paper_orders[res["order_id"]]["filled_quantity"] = 325
        return res

    with patch.object(om, "buy_to_cover", side_effect=_partial_then_full):
        status = desk.step(
            kite, _instruments(), profit_target_rs=21000.0, order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(13, 5))
        )
        assert status == "OPEN"
        assert desk.state["quantity"] == 325
        assert desk.state["exit_pending_reason"] == "PROFIT_TARGET"

        # Even if LTP bounces up (net daily < 21k), pending PROFIT_TARGET exit finishes closing remainder
        kite._ltps["NFO:NIFTY25000CE"] = 80.0
        status = desk.step(
            kite, _instruments(), profit_target_rs=21000.0, order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(13, 5, 5))
        )
        assert status == "CLOSED"
        assert desk.state["exit_reason"] == "PROFIT_TARGET"
        assert desk.state["quantity"] == 0
        assert desk.state["exit_pending_reason"] is None


def test_mtm_step_lock_arms_ratchets_persists_and_exits_without_reversal(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25050PE": 90.0, "NSE:NIFTY 50": 25120.0})
    om = OrderManager(mode="PAPER")
    state_path = tmp_path / "state.json"
    desk = OrbOptionSellerDesk(om, state_file=state_path, event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 120.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # +21,450 < 24,000 -> step lock not armed yet
    kite._ltps["NFO:NIFTY25050PE"] = 87.0
    assert desk.step(kite, _instruments(), lots=10, skip_event_days=False, now_dt=datetime.combine(today, time(11, 0))) == "OPEN"
    assert desk.state["profit_step_armed"] is False
    assert desk.state["profit_lock_floor"] is None

    # +24,700 >= 24,000 -> arms step lock at 12,000 and persists immediately
    kite._ltps["NFO:NIFTY25050PE"] = 82.0
    assert desk.step(kite, _instruments(), lots=10, skip_event_days=False, now_dt=datetime.combine(today, time(11, 5))) == "OPEN"
    assert desk.state["profit_step_armed"] is True
    assert desk.state["profit_lock_floor"] == 12000.0
    assert desk.state["peak_mtm"] == 24700.0

    # +36,400 >= 36,000 -> ratchets floor to 24,000 and survives reload
    kite._ltps["NFO:NIFTY25050PE"] = 64.0
    assert desk.step(kite, _instruments(), lots=10, skip_event_days=False, now_dt=datetime.combine(today, time(11, 20))) == "OPEN"
    assert desk.state["profit_lock_floor"] == 24000.0
    reloaded = OrbOptionSellerDesk(om, state_file=state_path, event_file=tmp_path / "no_events.json")
    assert reloaded.state["profit_step_armed"] is True
    assert reloaded.state["profit_lock_floor"] == 24000.0

    # Pullback to +25,350 (> 24,000) stays OPEN with floor preserved at 24,000
    kite._ltps["NFO:NIFTY25050PE"] = 81.0
    assert reloaded.step(kite, _instruments(), lots=10, skip_event_days=False, now_dt=datetime.combine(today, time(11, 25))) == "OPEN"
    assert reloaded.state["profit_lock_floor"] == 24000.0

    # Pullback to +23,725 (<= 24,000) triggers PROFIT_STEP_LOCK with no reversal
    kite._ltps["NFO:NIFTY25050PE"] = 83.5
    status = reloaded.step(kite, _instruments(), lots=10, skip_event_days=False, now_dt=datetime.combine(today, time(11, 30)))
    assert status == "CLOSED"
    assert reloaded.state["exit_reason"] == "PROFIT_STEP_LOCK"
    assert reloaded.state["trades_today"] == 1
    assert reloaded.state["reversal_pending"] is False
    assert reloaded.state["realized_pnl"] == 23725.0


def test_mtm_step_lock_scales_with_lots_and_completes_partial_exit(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25000CE": 83.0, "NSE:NIFTY 50": 24900.0})
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25000CE",
        "opt_type": "CE",
        "direction": "BEAR",
        "lots": 5,
        "quantity": 325,
        "entry_price": 120.0,
        "current_ltp": 120.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # For 5 lots: arm threshold = 5 * 2400 = 12,000 -> floor = 5 * 1200 = 6,000
    # (120 - 83) * 325 = 12,025 >= 12,000
    assert desk.step(kite, _instruments(), lots=5, skip_event_days=False, now_dt=datetime.combine(today, time(12, 0))) == "OPEN"
    assert desk.state["profit_step_armed"] is True
    assert desk.state["profit_lock_floor"] == 6000.0

    # Pullback to 102.0 -> (120 - 102) * 325 = 5,850 <= 6,000 -> triggers PROFIT_STEP_LOCK with partial fill
    kite._ltps["NFO:NIFTY25000CE"] = 102.0
    orig_buy = om.buy_to_cover
    calls = {"n": 0}

    def _partial_then_full(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        calls["n"] += 1
        res = orig_buy(*args, **kwargs)
        if calls["n"] == 1:
            om._paper_orders[res["order_id"]]["filled_quantity"] = 162
        return res

    with patch.object(om, "buy_to_cover", side_effect=_partial_then_full):
        status = desk.step(
            kite, _instruments(), lots=5, order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(12, 5))
        )
        assert status == "OPEN"
        assert desk.state["quantity"] == 163
        assert desk.state["exit_pending_reason"] == "PROFIT_STEP_LOCK"

        # Even if LTP drops favorably on next poll (total PnL > 7500), pending PROFIT_STEP_LOCK completes exit
        kite._ltps["NFO:NIFTY25000CE"] = 90.0
        status = desk.step(
            kite, _instruments(), lots=5, order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(12, 5, 5))
        )
        assert status == "CLOSED"
        assert desk.state["exit_reason"] == "PROFIT_STEP_LOCK"
        assert desk.state["quantity"] == 0
        assert desk.state["exit_pending_reason"] is None


def test_mtm_step_lock_disabled_and_ignores_stale_quote(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25050PE": 85.0, "NSE:NIFTY 50": 25150.0})
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 120.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # Disabled via mtm_step_lock_enabled=False -> does not arm or exit on pullback
    assert desk.step(
        kite, _instruments(), lots=10, mtm_step_lock_enabled=False, skip_event_days=False, now_dt=datetime.combine(today, time(12, 0))
    ) == "OPEN"
    assert desk.state["profit_step_armed"] is False
    kite._ltps["NFO:NIFTY25050PE"] = 105.0
    assert desk.step(
        kite, _instruments(), lots=10, mtm_step_lock_enabled=False, skip_event_days=False, now_dt=datetime.combine(today, time(12, 5))
    ) == "OPEN"

    # Stale/zero quote does not arm or trigger step-lock
    kite._ltps["NFO:NIFTY25050PE"] = 0.0
    assert desk.step(
        kite, _instruments(), lots=10, mtm_step_lock_enabled=True, skip_event_days=False, now_dt=datetime.combine(today, time(12, 6))
    ) == "OPEN"
    assert desk.state["profit_step_armed"] is False


def test_cli_forwards_mtm_step_lock_flag(tmp_path: Path) -> None:
    fake_kite = _FakeKite()
    captured: Dict[str, Any] = {}

    def _fake_step(self: OrbOptionSellerDesk, kite: Any, instruments: List[Dict[str, Any]], **kwargs: Any) -> str:
        captured.update(kwargs)
        return "IDLE"

    with (
        patch("scripts.run_orb_option_seller_desk.get_kite_client", return_value=fake_kite),
        patch("scripts.run_orb_option_seller_desk.OrbOptionSellerDesk.step", autospec=True, side_effect=_fake_step),
    ):
        rc = cli_main([
            "--paper",
            "--once",
            "--state-file",
            str(tmp_path / "cli_state.json"),
            "--log-dir",
            str(tmp_path / "logs"),
            "--no-mtm-step-lock",
        ])

    assert rc == 0
    assert captured["mtm_step_lock_enabled"] is False


def test_cli_forwards_profit_target_and_exit_time(tmp_path: Path) -> None:
    fake_kite = _FakeKite()
    captured: Dict[str, Any] = {}

    def _fake_step(self: OrbOptionSellerDesk, kite: Any, instruments: List[Dict[str, Any]], **kwargs: Any) -> str:
        captured.update(kwargs)
        return "IDLE"

    with (
        patch("scripts.run_orb_option_seller_desk.get_kite_client", return_value=fake_kite),
        patch("scripts.run_orb_option_seller_desk.OrbOptionSellerDesk.step", autospec=True, side_effect=_fake_step),
    ):
        rc = cli_main([
            "--paper",
            "--once",
            "--state-file",
            str(tmp_path / "cli_state.json"),
            "--log-dir",
            str(tmp_path / "logs"),
            "--profit-target",
            "25000",
            "--exit-time",
            "15:10",
        ])

    assert rc == 0
    assert captured["profit_target_rs"] == 25000.0
    assert captured["exit_cutoff_time"] == time(15, 10)


def test_dte0_trail_arms_at_60pct_decay_and_exits_without_reversal(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25350CE": 15.0, "NSE:NIFTY 50": 25290.0})
    om = OrderManager(mode="PAPER")
    state_path = tmp_path / "state.json"
    desk = OrbOptionSellerDesk(om, state_file=state_path, event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25350CE",
        "opt_type": "CE",
        "direction": "BEAR",
        "expiry": str(today),
        "quantity": 650,
        "entry_price": 31.0,
        "current_ltp": 31.0,
        "peak_premium": 31.0,
        "trough_premium": 31.0,
        "trades_today": 1,
        "range_high": 25511.9,
        "range_low": 25448.85,
    })

    # 15.0 is ~51.6% decay -> not armed yet (< 60% decay)
    assert desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(13, 0))) == "OPEN"
    assert desk.state["trail_armed"] is False
    assert desk.state["trough_premium"] == 15.0

    # 8.25 is 73.4% decay -> arms trail (<= 12.40); persists across reload
    kite._ltps["NFO:NIFTY25350CE"] = 8.25
    assert desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(13, 14))) == "OPEN"
    assert desk.state["trail_armed"] is True
    assert desk.state["trough_premium"] == 8.25
    desk.save_state()
    reloaded = OrbOptionSellerDesk(om, state_file=state_path, event_file=tmp_path / "no_events.json")
    assert reloaded.state["trail_armed"] is True
    assert reloaded.state["trough_premium"] == 8.25

    # Bounce to 15.0 (< 2 * 8.25 = 16.50) stays OPEN
    kite._ltps["NFO:NIFTY25350CE"] = 15.0
    assert reloaded.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(13, 16))) == "OPEN"

    # Bounce to 16.90 (>= 16.50) triggers TRAIL_TROUGH_PCT with no reversal
    kite._ltps["NFO:NIFTY25350CE"] = 16.90
    status = reloaded.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(13, 18)))
    assert status == "CLOSED"
    assert reloaded.state["exit_reason"] == "TRAIL_TROUGH_PCT"
    assert reloaded.state["trades_today"] == 1
    assert reloaded.state["reversal_pending"] is False
    assert reloaded.state["realized_pnl"] == 9165.0


def test_dte0_trail_ignored_on_non_zero_dte_and_when_disabled(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25350CE": 8.25, "NSE:NIFTY 50": 25290.0})
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25350CE",
        "opt_type": "CE",
        "direction": "BEAR",
        "expiry": str(today + timedelta(days=2)),
        "quantity": 650,
        "entry_price": 31.0,
        "current_ltp": 31.0,
        "trough_premium": 31.0,
        "trades_today": 1,
        "range_high": 25511.9,
        "range_low": 25448.85,
    })

    assert desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(13, 14))) == "OPEN"
    kite._ltps["NFO:NIFTY25350CE"] = 17.0
    assert desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(13, 18))) == "OPEN"

    # Also ignored on 0-DTE when disabled via 0.0
    desk.state["expiry"] = str(today)
    desk.state["trough_premium"] = 31.0
    kite._ltps["NFO:NIFTY25350CE"] = 8.25
    assert desk.step(
        kite, _instruments(), dte0_trail_arm_decay_pct=0.0, dte0_trail_bounce_pct=0.0,
        skip_event_days=False, now_dt=datetime.combine(today, time(13, 19)),
    ) == "OPEN"
    kite._ltps["NFO:NIFTY25350CE"] = 17.0
    assert desk.step(
        kite, _instruments(), dte0_trail_arm_decay_pct=0.0, dte0_trail_bounce_pct=0.0,
        skip_event_days=False, now_dt=datetime.combine(today, time(13, 20)),
    ) == "OPEN"


def test_dte0_trail_partial_exit_completes_even_if_ltp_recedes(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(ltps={"NFO:NIFTY25350CE": 16.90, "NSE:NIFTY 50": 25320.0})
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25350CE",
        "opt_type": "CE",
        "direction": "BEAR",
        "expiry": str(today),
        "quantity": 650,
        "entry_price": 31.0,
        "current_ltp": 8.25,
        "trough_premium": 8.25,
        "trail_armed": True,
        "trades_today": 1,
        "range_high": 25511.9,
        "range_low": 25448.85,
    })

    orig_buy = om.buy_to_cover
    calls = {"n": 0}

    def _partial_then_full(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        calls["n"] += 1
        res = orig_buy(*args, **kwargs)
        if calls["n"] == 1:
            om._paper_orders[res["order_id"]]["filled_quantity"] = 325
        return res

    with patch.object(om, "buy_to_cover", side_effect=_partial_then_full):
        status = desk.step(
            kite, _instruments(), order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(13, 18))
        )
        assert status == "OPEN"
        assert desk.state["quantity"] == 325
        assert desk.state["exit_pending_reason"] == "TRAIL_TROUGH_PCT"

        kite._ltps["NFO:NIFTY25350CE"] = 14.0
        status = desk.step(
            kite, _instruments(), order_type="MARKET", skip_event_days=False, now_dt=datetime.combine(today, time(13, 18, 5))
        )
        assert status == "CLOSED"
        assert desk.state["exit_reason"] == "TRAIL_TROUGH_PCT"
        assert desk.state["quantity"] == 0
        assert desk.state["exit_pending_reason"] is None


def test_cli_forwards_dte0_trail_flags(tmp_path: Path) -> None:
    fake_kite = _FakeKite()
    captured: Dict[str, Any] = {}

    def _fake_step(self: OrbOptionSellerDesk, kite: Any, instruments: List[Dict[str, Any]], **kwargs: Any) -> str:
        captured.update(kwargs)
        return "IDLE"

    with (
        patch("scripts.run_orb_option_seller_desk.get_kite_client", return_value=fake_kite),
        patch("scripts.run_orb_option_seller_desk.OrbOptionSellerDesk.step", autospec=True, side_effect=_fake_step),
    ):
        rc = cli_main([
            "--paper",
            "--once",
            "--state-file",
            str(tmp_path / "cli_state.json"),
            "--log-dir",
            str(tmp_path / "logs"),
            "--no-dte0-trail",
        ])

    assert rc == 0
    assert captured["dte0_trail_arm_decay_pct"] == 0.0
    assert captured["dte0_trail_bounce_pct"] == 0.0



def test_reconcile_positions_isolates_exchange_and_product_and_normalizes_case(tmp_path: Path) -> None:
    today = datetime.now().date()
    om = OrderManager(mode="PAPER", product="MIS")
    om.mode = "LIVE"
    kite = _FakeKite(net_positions=[
        {"tradingsymbol": "NIFTY25050PE", "exchange": "NFO", "product": "NRML", "quantity": 0},
        {"tradingsymbol": "NIFTY25050PE", "exchange": "MCX", "product": "MIS", "quantity": 0},
        {"tradingsymbol": "NIFTY25050PE", "exchange": "NFO", "product": "MIS", "quantity": -650, "average_price": 120.0},
    ])
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "orb.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "date": str(today),
        "mode": "LIVE",
        "status": "OPEN",
        "symbol": "nfo:nifty25050pe",
        "product": "MIS",
        "quantity": 650,
        "entry_price": 120.0,
    })

    # Matching NFO/MIS short (-650) remains OPEN even when NRML/MCX rows have 0 qty
    assert desk.reconcile_positions(kite, now_dt=datetime.combine(today, time(10, 30))) is True
    assert desk.state["status"] == "OPEN"

    # Once matching NFO/MIS row is flat (quantity=0), case-normalized lookup closes state
    kite._net_positions = [
        {"tradingsymbol": "NIFTY25050PE", "exchange": "NFO", "product": "NRML", "quantity": -650},
        {"tradingsymbol": "NIFTY25050PE", "exchange": "NFO", "product": "MIS", "quantity": 0, "buy_price": 80.0},
    ]
    desk._last_reconcile_ts = 0.0
    assert desk.reconcile_positions(kite, now_dt=datetime.combine(today, time(10, 35))) is False
    assert desk.state["status"] == "CLOSED"
    assert desk.state["exit_reason"] == "BROKER_RECONCILED"


def test_orb_direct_step_refreshes_session_on_token_error(tmp_path: Path) -> None:
    from kiteconnect.exceptions import TokenException

    today = datetime.now().date()
    stale_kite = _FakeKite()
    fresh_kite = _FakeKite(net_positions=[{"tradingsymbol": "NIFTY25050PE", "exchange": "NFO", "product": "MIS", "quantity": -650, "average_price": 120.0}])
    fresh_kite._histories["ORD_PEND"] = [
        {"order_id": "ORD_PEND", "status": "COMPLETE", "filled_quantity": 650, "average_price": 120.0},
    ]
    om = OrderManager(mode="LIVE", kite=stale_kite)
    orig_get_status = om.get_order_status
    calls = {"n": 0}

    def _status_token_once(oid: str) -> Dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TokenException("expired")
        return orig_get_status(oid)

    refreshed_calls = {"n": 0}

    def _refresher(_k: Any) -> Any:
        refreshed_calls["n"] += 1
        return fresh_kite

    desk = OrbOptionSellerDesk(
        om,
        state_file=tmp_path / "orb_tok.json",
        event_file=tmp_path / "no_events.json",
        session_refresher=_refresher,
    )
    desk.state.update({
        "date": str(today),
        "mode": "LIVE",
        "status": "ENTRY_PENDING",
        "symbol": "NFO:NIFTY25050PE",
        "entry_order_id": "ORD_PEND",
        "quantity": 650,
        "entry_price": 120.0,
    })

    with patch.object(om, "get_order_status", side_effect=_status_token_once):
        status = desk.step(stale_kite, _instruments(), now_dt=datetime.combine(today, time(9, 45)))

    assert status == "OPEN"
    assert refreshed_calls["n"] == 1
    assert om.kite is fresh_kite


def test_orb_open_step_syncs_refreshed_kite_after_reconcile_token_error(tmp_path: Path) -> None:
    from kiteconnect.exceptions import TokenException

    today = datetime.now().date()
    stale_kite = _FakeKite()

    def _stale_positions() -> Dict[str, List[Dict[str, Any]]]:
        raise TokenException("positions expired")

    def _stale_ltp(_syms: List[str]) -> Dict[str, Dict[str, float]]:
        raise AssertionError("stale_kite.ltp must not be called after session refresh")

    fresh_kite = _FakeKite(
        ltps={"NFO:NIFTY25050PE": 105.0, "NSE:NIFTY 50": 25100.0},
        net_positions=[{"tradingsymbol": "NIFTY25050PE", "exchange": "NFO", "product": "MIS", "quantity": -650, "average_price": 120.0}],
    )
    om = OrderManager(mode="PAPER", product="MIS")
    om.mode = "LIVE"
    om.kite = stale_kite

    refreshed = {"n": 0}

    def _refresher(_k: Any) -> Any:
        refreshed["n"] += 1
        return fresh_kite

    desk = OrbOptionSellerDesk(
        om,
        state_file=tmp_path / "orb_open_tok.json",
        event_file=tmp_path / "no_events.json",
        session_refresher=_refresher,
    )
    desk.state.update({
        "date": str(today),
        "mode": "LIVE",
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "product": "MIS",
        "quantity": 650,
        "entry_price": 120.0,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    with patch.object(stale_kite, "positions", side_effect=_stale_positions), patch.object(stale_kite, "ltp", side_effect=_stale_ltp):
        status = desk.step(stale_kite, _instruments(), now_dt=datetime.combine(today, time(10, 15)))
    assert status == "OPEN"
    assert refreshed["n"] == 1
    assert om.kite is fresh_kite
    assert desk.state["current_ltp"] == pytest.approx(105.0)


def test_orb_entry_pending_without_order_id_cancels_working_orders(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(net_positions=[])
    working_orders = [
        {
            "order_id": "UNACK_SELL_1",
            "tradingsymbol": "NIFTY25050PE",
            "transaction_type": "SELL",
            "product": "MIS",
            "status": "OPEN",
        }
    ]
    om = OrderManager(mode="PAPER", product="MIS")
    om.mode = "LIVE"
    om.kite = kite
    cancelled: List[str] = []
    confirm_cancel = {"flag": False}

    def _rec_cancel(oid: str, variety: str = "regular") -> bool:
        cancelled.append(oid)
        if confirm_cancel["flag"]:
            working_orders[0]["status"] = "CANCELLED"
        return True

    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "orb_unack.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "date": str(today),
        "mode": "LIVE",
        "status": "ENTRY_PENDING",
        "symbol": "NFO:NIFTY25050PE",
        "product": "MIS",
        "entry_order_id": None,
        "trades_today": 1,
        "quantity": 650,
    })

    with patch.object(kite, "orders", lambda: working_orders), patch.object(om, "cancel_order", side_effect=_rec_cancel):
        status1 = desk.step(kite, _instruments(), now_dt=datetime.combine(today, time(9, 45)))
        assert cancelled == ["UNACK_SELL_1"]
        assert status1 == "ENTRY_PENDING"

        confirm_cancel["flag"] = True
        status2 = desk.step(kite, _instruments(), now_dt=datetime.combine(today, time(9, 45, 5)))
        assert status2 == "IDLE"


def test_live_unconfirmed_exit_cancels_working_buy_before_escalation(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={"NFO:NIFTY25050PE": 130.0, "NSE:NIFTY 50": 24998.0},
        net_positions=[{"tradingsymbol": "NIFTY25050PE", "exchange": "NFO", "product": "MIS", "quantity": -650, "average_price": 120.0}],
    )
    working_orders = [
        {
            "order_id": "UNACK_BUY_1",
            "tradingsymbol": "NIFTY25050PE",
            "transaction_type": "BUY",
            "product": "MIS",
            "status": "OPEN",
        }
    ]
    om = OrderManager(mode="PAPER", product="MIS")
    om.mode = "LIVE"
    om.kite = kite
    cancelled: List[str] = []
    buy_attempts = {"n": 0}
    confirm_cancel = {"flag": False}

    def _rec_cancel(oid: str, variety: str = "regular") -> bool:
        cancelled.append(oid)
        if confirm_cancel["flag"]:
            working_orders[0]["status"] = "CANCELLED"
        return True

    def _unconfirmed_then_ok(**kwargs: Any) -> Dict[str, Any]:
        buy_attempts["n"] += 1
        if buy_attempts["n"] == 1:
            err = TimeoutError("read timeout")
            _tag_exc(err, unconfirmed_submit=True)
            raise err
        return {
            "order_id": "CLEAN_BUY_2",
            "mode": "LIVE",
            "symbol": kwargs["symbol"],
            "transaction_type": "BUY",
            "quantity": kwargs["quantity"],
            "order_type": kwargs["order_type"],
            "status": "SUBMITTED",
        }

    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "orb_unack_exit.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "date": str(today),
        "mode": "LIVE",
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "product": "MIS",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 125.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    with (
        patch.object(kite, "orders", lambda: working_orders),
        patch.object(om, "cancel_order", side_effect=_rec_cancel),
        patch.object(om, "buy_to_cover", side_effect=_unconfirmed_then_ok),
        patch.object(desk, "_verify_order_fill", return_value=(True, 650, 131.0, "COMPLETE")),
    ):
        # Poll 1: LIMIT buy_to_cover times out unconfirmed, UNACK_BUY_1 stays OPEN -> MUST NOT fire MARKET_ESC!
        status1 = desk.step(kite, _instruments(), order_type="LIMIT", skip_event_days=False, now_dt=datetime.combine(today, time(10, 15)))
        assert status1 == "OPEN"
        assert buy_attempts["n"] == 1
        assert cancelled == ["UNACK_BUY_1"]
        assert desk.state["exit_unconfirmed"] is True

        # Poll 2: UNACK_BUY_1 cancels cleanly and broker was already filled by UNACK_BUY_1 -> closes flat with 0 extra BUY orders
        confirm_cancel["flag"] = True
        kite._net_positions[0]["quantity"] = 0
        status2 = desk.step(kite, _instruments(), order_type="LIMIT", skip_event_days=False, now_dt=datetime.combine(today, time(10, 15, 5)))
        assert status2 == "CLOSED"
        assert buy_attempts["n"] == 1
        assert desk.state["exit_unconfirmed"] is False
        assert desk.state["exit_reason"] == "SPOT_STOP_RL_BROKER_ALREADY_FLAT"


def test_reversal_trade_resets_exit_filled_qty_and_exit_price(tmp_path: Path) -> None:
    today = datetime.now().date()
    msgs: List[str] = []

    from notifications.telegram import TelegramNotifier

    class _Notifier(TelegramNotifier):
        def __init__(self) -> None:
            pass

        def send_message(self, message: str, parse_mode: str = "HTML") -> bool:
            msgs.append(message)
            return True

    kite = _FakeKite(
        ltps={
            "NFO:NIFTY25050PE": 150.0,
            "NFO:NIFTY25000CE": 115.0,
            "NSE:NIFTY 50": 24998.0,
        }
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", notifier=_Notifier(), event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 120.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # Trade 1 stops out at 150.0 and enters Trade 2 (CE @ 115.0)
    status1 = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 15)))
    assert status1 == "OPEN"
    assert desk.state["trades_today"] == 2
    assert desk.state["exit_filled_qty"] == 0
    assert desk.state["exit_price"] == 0.0

    # Trade 2 closes via EOD_CUTOFF at 90.0 -> alert & state must show qty=650, exit=90.0, pnl=+16,250.00
    kite._ltps["NFO:NIFTY25000CE"] = 90.0
    status2 = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(15, 10)))
    assert status2 == "CLOSED"
    assert desk.state["exit_filled_qty"] == 650
    assert desk.state["exit_price"] == 90.0
    exit_alerts = [m for m in msgs if "EXIT (EOD_CUTOFF)" in m]
    assert len(exit_alerts) == 1
    assert "x 650 @ ₹90.00" in exit_alerts[0]
    assert "+16,250.00" in exit_alerts[0]


def test_transient_zero_ltp_on_reversal_keeps_reversal_pending_and_recovers(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={
            "NFO:NIFTY25050PE": 130.0,
            "NSE:NIFTY 50": 24998.0,
        }
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "state.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 125.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    # Reversal CE quote missing transiently -> stays CLOSED with reversal_pending=True
    status1 = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 15)))
    assert status1 == "CLOSED"
    assert desk.state["reversal_pending"] is True

    # Next poll: CE quote recovers -> enters Trade 2
    kite._ltps["NFO:NIFTY25000CE"] = 115.0
    status2 = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 15, 5)))
    assert status2 == "OPEN"
    assert desk.state["trades_today"] == 2
    assert desk.state["opt_type"] == "CE"
    assert desk.state["reversal_pending"] is False


def test_duplicate_bars_do_not_break_orb_range_detection(tmp_path: Path) -> None:
    today = datetime.now().date()
    bars = _trending_bars(today)
    # Inject duplicate 09:20 and 09:25 bars as Kite historical_data occasionally returns
    dups = [dict(b) for b in bars if b["date"].date() == today and b["date"].time() in (time(9, 20), time(9, 25))]
    bars_with_dups = bars + dups
    df = pd.DataFrame(bars_with_dups)

    sig = OrbOptionSellerDesk.evaluate_signal(
        df, target_date=today, now_dt=datetime.combine(today, time(10, 5, 10)), candle_buffer_sec=5
    )
    assert sig is not None
    assert sig["direction"] == "BULL"

    desk = OrbOptionSellerDesk(OrderManager(mode="PAPER"), state_file=tmp_path / "dup.json")
    bounds = desk._extract_range_bounds(df, today, datetime.combine(today, time(10, 5, 10)))
    assert bounds == (25050.0, 25000.0)


def test_cli_wires_session_refresher_for_live_mode(tmp_path: Path) -> None:
    from kite.client import ensure_kite_session

    fake_kite = _FakeKite()
    seen_refreshers: List[Any] = []

    orig_init = OrbOptionSellerDesk.__init__

    def _spy_init(self: OrbOptionSellerDesk, *args: Any, **kwargs: Any) -> None:
        seen_refreshers.append(kwargs.get("session_refresher"))
        orig_init(self, *args, **kwargs)

    with (
        patch("scripts.run_orb_option_seller_desk.get_kite_client", return_value=fake_kite),
        patch("scripts.run_orb_option_seller_desk.OrbOptionSellerDesk.__init__", autospec=True, side_effect=_spy_init),
        patch("scripts.run_orb_option_seller_desk.OrbOptionSellerDesk.step", return_value="IDLE"),
    ):
        rc = cli_main([
            "--paper",
            "--once",
            "--state-file",
            str(tmp_path / "cli_paper.json"),
            "--log-dir",
            str(tmp_path / "logs"),
        ])
        assert rc == 0

    with (
        patch("scripts.run_orb_option_seller_desk.get_kite_client", return_value=fake_kite),
        patch("scripts.run_orb_option_seller_desk.OrbOptionSellerDesk.__init__", autospec=True, side_effect=_spy_init),
        patch("scripts.run_orb_option_seller_desk.OrbOptionSellerDesk.run_loop", return_value=None),
    ):
        rc_live = cli_main([
            "--live",
            "--state-file",
            str(tmp_path / "cli_live.json"),
            "--log-dir",
            str(tmp_path / "logs"),
        ])
        assert rc_live == 0

    assert seen_refreshers == [None, ensure_kite_session]


def test_can_reverse_skips_if_spot_whips_past_opposite_stop(tmp_path: Path) -> None:
    today = datetime.now().date()
    kite = _FakeKite(
        ltps={
            "NFO:NIFTY25050PE": 130.0,
            "NFO:NIFTY25050CE": 115.0,
            "NSE:NIFTY 50": 24998.0,
        }
    )
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "whip.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "OPEN",
        "symbol": "NFO:NIFTY25050PE",
        "opt_type": "PE",
        "direction": "BULL",
        "quantity": 650,
        "entry_price": 120.0,
        "current_ltp": 125.0,
        "trades_today": 1,
        "range_high": 25050.0,
        "range_low": 25000.0,
    })

    orig_exit = desk.exit_position

    def _exit_then_whip(*args: Any, **kwargs: Any) -> bool:
        ok = orig_exit(*args, **kwargs)
        # Simulate violent whip back above range_high while exit fill was confirming
        kite._ltps["NSE:NIFTY 50"] = 25060.0
        return ok

    with patch.object(desk, "exit_position", side_effect=_exit_then_whip):
        status = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 15)))

    assert status == "CLOSED"
    assert desk.state["trades_today"] == 1
    assert desk.state["reversal_pending"] is False


def test_reversal_zero_ltp_stops_retrying_after_max_attempts(tmp_path: Path) -> None:
    from strategy.orb_option_seller_desk import MAX_REVERSAL_LTP_RETRIES

    today = datetime.now().date()
    kite = _FakeKite(ltps={"NSE:NIFTY 50": 24990.0})  # NFO:NIFTY25000CE omitted -> ltp 0.0
    om = OrderManager(mode="PAPER")
    desk = OrbOptionSellerDesk(om, state_file=tmp_path / "max_retry.json", event_file=tmp_path / "no_events.json")
    desk.state.update({
        "status": "CLOSED",
        "reversal_pending": True,
        "reversal_retries": MAX_REVERSAL_LTP_RETRIES - 1,
        "trades_today": 1,
        "opt_type": "PE",
        "range_high": 25050.0,
        "range_low": 25000.0,
        "spot_ltp": 24990.0,
    })

    status = desk.step(kite, _instruments(), skip_event_days=False, now_dt=datetime.combine(today, time(10, 16)))
    assert status == "CLOSED"
    assert desk.state["reversal_retries"] == MAX_REVERSAL_LTP_RETRIES
    assert desk.state["reversal_pending"] is False
