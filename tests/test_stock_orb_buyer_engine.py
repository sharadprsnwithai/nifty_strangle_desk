"""Unit tests for the Stock ORB 4-ITM Option Buyer execution and reconciliation engine."""

from __future__ import annotations

import csv
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
from kiteconnect.exceptions import DataException, TokenException

from stock_orb_buyer_desk import HighBetaScreener, StockOrbBuyerDesk
from stock_orb_buyer_desk.models import (
    StockOrbConfig,
    StockPositionState,
    StockUniverseEntry,
    UniverseSnapshot,
)
from strategy.order_manager import OrderManager

_IST = ZoneInfo("Asia/Kolkata")


class _FakeNotifier:
    def __init__(self) -> None:
        self.messages: List[str] = []

    def send_message(self, message: str) -> bool:
        self.messages.append(message)
        return True


class _FakeScreener:
    def __init__(self, snapshot: UniverseSnapshot) -> None:
        self.snapshot = snapshot
        self.calls: int = 0

    def load_or_refresh(
        self,
        kite: Any,
        nfo_instruments: Optional[List[Dict[str, Any]]] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        force_refresh: bool = False,
        now_dt: Optional[datetime] = None,
    ) -> UniverseSnapshot:
        self.calls += 1
        return self.snapshot

    def refresh(
        self,
        kite: Any,
        nfo_instruments: Optional[List[Dict[str, Any]]] = None,
        nse_instruments: Optional[List[Dict[str, Any]]] = None,
        now_dt: Optional[datetime] = None,
    ) -> UniverseSnapshot:
        self.calls += 1
        return self.snapshot


class _FakeKite:
    def __init__(
        self,
        bars_by_token: Optional[Dict[int, Any]] = None,
        ltps: Optional[Dict[str, float]] = None,
        net_positions: Optional[List[Dict[str, Any]]] = None,
        nfo_instruments: Optional[List[Dict[str, Any]]] = None,
        raise_positions: bool = False,
        raise_token_on_ltp: bool = False,
        raise_token_on_hist_tokens: Optional[set[int]] = None,
    ) -> None:
        self.bars_by_token = bars_by_token or {}
        self.ltps = ltps or {}
        self.net_positions = net_positions if net_positions is not None else []
        self.nfo_instruments = nfo_instruments or []
        self.raise_positions = raise_positions
        self.raise_token_on_ltp = raise_token_on_ltp
        self.raise_token_on_hist_tokens = raise_token_on_hist_tokens or set()

        self.ltp_calls: List[List[str]] = []
        self.hist_calls: List[int] = []
        self.positions_calls: int = 0
        self.instruments_calls: List[str] = []
        self.orders: List[Dict[str, Any]] = []
        self.cancelled: List[str] = []
        self.histories: Dict[str, List[Dict[str, Any]]] = {}
        self._seq = 0

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        self.instruments_calls.append(str(exchange))
        return self.nfo_instruments

    def historical_data(
        self,
        instrument_token: int,
        from_dt: datetime,
        to_dt: datetime,
        interval: str,
    ) -> List[Dict[str, Any]]:
        self.hist_calls.append(instrument_token)
        if instrument_token in self.raise_token_on_hist_tokens:
            raise TokenException("session expired")
        payload = self.bars_by_token.get(instrument_token, [])
        if isinstance(payload, Exception):
            raise payload
        return payload

    def ltp(self, symbols: Any) -> Dict[str, Dict[str, float]]:
        sym_list = [symbols] if isinstance(symbols, str) else list(symbols)
        self.ltp_calls.append(sym_list)
        if self.raise_token_on_ltp:
            raise TokenException("access_token expired")
        return {s: {"last_price": self.ltps[s]} for s in sym_list if s in self.ltps}

    def positions(self) -> Dict[str, List[Dict[str, Any]]]:
        self.positions_calls += 1
        if self.raise_positions:
            raise RuntimeError("positions API timeout")
        return {"net": list(self.net_positions)}

    def place_order(self, **kwargs: Any) -> str:
        self._seq += 1
        oid = f"ORD_{self._seq}"
        self.orders.append({"order_id": oid, **kwargs})
        self.histories[oid] = [
            {
                "status": "COMPLETE",
                "filled_quantity": int(kwargs["quantity"]),
                "pending_quantity": 0,
                "average_price": float(kwargs.get("price") or 100.0),
                "status_message": None,
            }
        ]
        return oid

    def cancel_order(self, variety: str = "regular", order_id: str = "") -> bool:
        self.cancelled.append(order_id)
        return True

    def order_history(self, order_id: str) -> List[Dict[str, Any]]:
        return self.histories.get(order_id, [])


def _make_stock_chain(
    underlying: str,
    spot: float,
    expiry: date,
    step: float = 20.0,
    lot_size: int = 500,
    tick_size: float = 0.05,
) -> List[Dict[str, Any]]:
    atm = round(spot / step) * step
    strikes = [atm + i * step for i in range(-10, 11)]
    rows: List[Dict[str, Any]] = []
    for strike in strikes:
        for opt_type in ("CE", "PE"):
            rows.append(
                {
                    "name": underlying,
                    "instrument_type": opt_type,
                    "expiry": expiry,
                    "strike": float(strike),
                    "tradingsymbol": f"{underlying}26DEC{int(strike)}{opt_type}",
                    "lot_size": lot_size,
                    "tick_size": tick_size,
                }
            )
    return rows


def _build_5m_bars(
    day: date,
    mode: str = "BULL",
    post_bars: int = 2,
) -> List[Dict[str, Any]]:
    prev = day - timedelta(days=1)
    rows: List[Dict[str, Any]] = []
    cur = datetime(prev.year, prev.month, prev.day, 9, 15)
    for i in range(75):
        step_px = 3.0 if ((i // 3) % 2 == 0) else 0.0
        base = 1000.0 + step_px
        rows.append({"date": cur, "open": base, "high": base + 4.0, "low": base - 4.0, "close": base + 0.5})
        cur += timedelta(minutes=5)

    cur = datetime(day.year, day.month, day.day, 9, 15)
    for i in range(3 + post_bars):
        t = cur.time()
        if (t.hour, t.minute) == (9, 15):
            o, h, l, c = 1000.0, 1250.0, 750.0, 1002.0
        elif (t.hour, t.minute) in ((9, 20), (9, 25)):
            o, h, l, c = 1000.0, 1015.0, 985.0, 1002.0
        else:
            k = i - 2
            if mode == "BULL":
                c = 1010.0 + k * 14.0
                o = c - 10.0
                h, l = c + 3.0, o - 3.0
            elif mode == "BEAR":
                c = 990.0 - k * 14.0
                o = c + 10.0
                h, l = o + 3.0, c - 3.0
            else:
                o, h, l, c = 1000.0, 1008.0, 992.0, 1001.0
        rows.append({"date": cur, "open": o, "high": h, "low": l, "close": c})
        cur += timedelta(minutes=5)
    return rows


def _make_desk(
    tmp_path: Path,
    mode: str = "PAPER",
    kite: Any = None,
    universe_stocks: Optional[List[StockUniverseEntry]] = None,
    config: Optional[StockOrbConfig] = None,
    notifier: Optional[_FakeNotifier] = None,
    session_refresher: Any = None,
) -> tuple[StockOrbBuyerDesk, OrderManager, _FakeNotifier]:
    om = OrderManager(mode=mode, kite=kite if mode == "LIVE" else None)
    notif = notifier or _FakeNotifier()
    snap = UniverseSnapshot(
        updated_at="2026-12-08T09:05:00+05:30",
        stocks=universe_stocks or [],
    )
    screener = _FakeScreener(snap)
    desk = StockOrbBuyerDesk(
        order_manager=om,
        config=config or StockOrbConfig(),
        screener=screener,
        state_file=tmp_path / "desk_state.json",
        notifier=notif,
        event_file=tmp_path / "no_events.json",
        session_refresher=session_refresher,
        request_delay_sec=0.0,
    )
    return desk, om, notif


def test_exports_and_bull_breakout_buys_4itm_ce_with_target_and_sl(tmp_path: Path) -> None:
    assert StockOrbBuyerDesk is not None
    assert HighBetaScreener is not None

    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    # Last close ~1038 -> ATM = 1040 -> 4-ITM CE = 1040 - 4*20 = 960CE
    instruments = _make_stock_chain("TATAMOTORS", spot=1040.0, expiry=expiry, step=20.0, lot_size=550)
    bars = _build_5m_bars(today, mode="BULL", post_bars=2)
    kite = _FakeKite(
        bars_by_token={101: bars},
        ltps={"NFO:TATAMOTORS26DEC960CE": 120.0},
    )
    universe = [StockUniverseEntry(symbol="TATAMOTORS", nse_token=101, beta=1.8, avg_turnover_cr=500.0, lot_size=550)]
    desk, _, notif = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe)

    with patch.object(desk.order_manager, "buy", wraps=desk.order_manager.buy) as spy_buy:
        status = desk.step(
            kite,
            instruments=instruments,
            now_dt=datetime.combine(today, time(9, 40, 10)),
        )

    assert status == "OPEN"
    assert spy_buy.call_count == 1
    assert spy_buy.call_args.kwargs["symbol"] == "NFO:TATAMOTORS26DEC960CE"
    assert spy_buy.call_args.kwargs["quantity"] == 550
    pos = desk.state.positions["TATAMOTORS"]
    assert pos.status == "OPEN"
    assert pos.direction == "BULL"
    assert pos.opt_type == "CE"
    assert pos.symbol == "NFO:TATAMOTORS26DEC960CE"
    assert pos.strike == 960.0
    assert pos.entry_price == 120.0
    assert pos.target_price == 180.0
    assert pos.sl_price == 108.0
    assert pos.trades_today == 1
    assert any("ENTRY BULL" in msg for msg in notif.messages)


def test_bear_breakdown_buys_4itm_pe(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    # Last close ~962 -> ATM = 960 -> 4-ITM PE = 960 + 4*20 = 1040PE
    instruments = _make_stock_chain("RELIANCE", spot=960.0, expiry=expiry, step=20.0, lot_size=250)
    bars = _build_5m_bars(today, mode="BEAR", post_bars=2)
    kite = _FakeKite(
        bars_by_token={202: bars},
        ltps={"NFO:RELIANCE26DEC1040PE": 100.0},
    )
    universe = [StockUniverseEntry(symbol="RELIANCE", nse_token=202, beta=1.5, avg_turnover_cr=900.0, lot_size=250)]
    desk, _, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe)

    with patch.object(desk.order_manager, "buy", wraps=desk.order_manager.buy) as spy_buy:
        status = desk.step(
            kite,
            instruments=instruments,
            now_dt=datetime.combine(today, time(9, 40, 10)),
        )

    assert status == "OPEN"
    assert spy_buy.call_count == 1
    assert spy_buy.call_args.kwargs["symbol"] == "NFO:RELIANCE26DEC1040PE"
    pos = desk.state.positions["RELIANCE"]
    assert pos.direction == "BEAR"
    assert pos.opt_type == "PE"
    assert pos.strike == 1040.0
    assert pos.target_price == 150.0
    assert pos.sl_price == 90.0


def test_batched_ltp_target_50pct_exits_and_never_reenters_same_day(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = (
        _make_stock_chain("TATAMOTORS", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
        + _make_stock_chain("INFY", spot=1000.0, expiry=expiry, step=20.0, lot_size=100)
    )
    bull_bars = _build_5m_bars(today, mode="BULL", post_bars=2)
    flat_bars = _build_5m_bars(today, mode="FLAT", post_bars=2)
    kite = _FakeKite(
        bars_by_token={101: bull_bars, 102: flat_bars},
        ltps={
            "NFO:TATAMOTORS26DEC960CE": 150.0,
            "NFO:INFY26DEC920CE": 80.0,
        },
    )
    universe = [
        StockUniverseEntry(symbol="TATAMOTORS", nse_token=101, beta=1.9, lot_size=100),
        StockUniverseEntry(symbol="INFY", nse_token=102, beta=1.3, lot_size=100),
    ]
    desk, om, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe)
    desk.state.positions["TATAMOTORS"] = StockPositionState(
        stock="TATAMOTORS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TATAMOTORS26DEC960CE",
        direction="BULL",
        opt_type="CE",
        lots=1,
        lot_size=100,
        quantity=100,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=105.0,
        entry_time="09:40:10",
    )
    desk.state.positions["INFY"] = StockPositionState(
        stock="INFY",
        status="OPEN",
        trades_today=1,
        symbol="NFO:INFY26DEC920CE",
        direction="BULL",
        opt_type="CE",
        lots=1,
        lot_size=100,
        quantity=100,
        entry_price=80.0,
        target_price=120.0,
        sl_price=72.0,
        current_ltp=80.0,
        entry_time="09:40:10",
    )

    with patch.object(om, "sell", wraps=om.sell) as spy_sell:
        status = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(10, 15, 10)))

    # One batched ltp call covering both open symbols
    assert len(kite.ltp_calls) == 1
    assert set(kite.ltp_calls[0]) == {"NFO:TATAMOTORS26DEC960CE", "NFO:INFY26DEC920CE"}
    assert status == "OPEN"
    assert spy_sell.call_count == 1
    assert spy_sell.call_args.kwargs["symbol"] == "NFO:TATAMOTORS26DEC960CE"

    tata = desk.state.positions["TATAMOTORS"]
    assert tata.status == "CLOSED"
    assert tata.exit_reason == "TARGET_50_PCT"
    assert tata.realized_pnl == 5000.0
    assert desk.state.realized_pnl == 5000.0

    # Verify ledger row uses STOCK_ORB_OPTION_BUYER
    ledger_path = tmp_path / "trade_ledger.csv"
    assert ledger_path.exists()
    with ledger_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["desk"] == "STOCK_ORB_OPTION_BUYER"
    assert rows[0]["exit_reason"] == "TARGET_50_PCT"
    assert float(rows[0]["realized_pnl"]) == 5000.0

    # Next bar: TATAMOTORS still has bullish bars, yet must NOT be fetched or re-entered
    kite.hist_calls.clear()
    desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(10, 20, 10)))
    assert 101 not in kite.hist_calls
    assert desk.state.positions["TATAMOTORS"].status == "CLOSED"
    assert desk.state.positions["TATAMOTORS"].trades_today == 1


def test_sl_10pct_exits_via_market_sell_without_reversal(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = _make_stock_chain("SBIN", spot=1000.0, expiry=expiry, step=20.0, lot_size=750)
    bear_bars = _build_5m_bars(today, mode="BEAR", post_bars=2)
    kite = _FakeKite(
        bars_by_token={103: bear_bars},
        ltps={"NFO:SBIN26DEC920CE": 90.0},
    )
    universe = [StockUniverseEntry(symbol="SBIN", nse_token=103, beta=1.7, lot_size=750)]
    desk, om, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe)
    desk.state.positions["SBIN"] = StockPositionState(
        stock="SBIN",
        status="OPEN",
        trades_today=1,
        symbol="NFO:SBIN26DEC920CE",
        direction="BULL",
        opt_type="CE",
        lots=1,
        lot_size=750,
        quantity=750,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=98.0,
        entry_time="09:40:10",
    )

    with patch.object(om, "sell", wraps=om.sell) as spy_sell:
        status = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(10, 15, 10)))

    assert status == "CLOSED"
    assert spy_sell.call_count == 1
    assert spy_sell.call_args.kwargs["order_type"] == "MARKET"
    sbin = desk.state.positions["SBIN"]
    assert sbin.status == "CLOSED"
    assert sbin.exit_reason == "SL_10_PCT"
    assert sbin.realized_pnl == -7500.0
    assert sbin.trades_today == 1
    assert 103 not in kite.hist_calls


def test_eod_1510_exits_all_open_positions_even_without_ltp(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(ltps={})  # Missing quotes; EOD must still fire using fallback price
    desk, om, _ = _make_desk(tmp_path, mode="PAPER", kite=kite)
    desk.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        lots=1,
        lot_size=100,
        quantity=100,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=112.0,
    )
    desk.state.positions["AXISBANK"] = StockPositionState(
        stock="AXISBANK",
        status="OPEN",
        trades_today=1,
        symbol="NFO:AXISBANK26DEC1200PE",
        lots=1,
        lot_size=200,
        quantity=200,
        entry_price=50.0,
        target_price=75.0,
        sl_price=45.0,
        current_ltp=55.0,
    )

    with patch.object(om, "sell", wraps=om.sell) as spy_sell:
        status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(15, 10, 0)))

    assert status == "CLOSED"
    assert spy_sell.call_count == 2
    assert all(call.kwargs["order_type"] == "MARKET" for call in spy_sell.call_args_list)
    assert desk.state.positions["TCS"].exit_reason == "EOD_CUTOFF"
    assert desk.state.positions["AXISBANK"].exit_reason == "EOD_CUTOFF"
    assert desk.state.realized_pnl == 2200.0


def test_max_concurrent_stops_scanning_and_entering(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = (
        _make_stock_chain("A", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
        + _make_stock_chain("B", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
        + _make_stock_chain("C", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
    )
    bull_bars = _build_5m_bars(today, mode="BULL", post_bars=2)
    kite = _FakeKite(
        bars_by_token={1: bull_bars, 2: bull_bars, 3: bull_bars},
        ltps={
            "NFO:A26DEC960CE": 100.0,
            "NFO:B26DEC960CE": 100.0,
            "NFO:C26DEC960CE": 100.0,
        },
    )
    universe = [
        StockUniverseEntry(symbol="A", nse_token=1, beta=2.0, lot_size=100),
        StockUniverseEntry(symbol="B", nse_token=2, beta=1.9, lot_size=100),
        StockUniverseEntry(symbol="C", nse_token=3, beta=1.8, lot_size=100),
    ]
    cfg = StockOrbConfig(max_concurrent=2)
    desk, _, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe, config=cfg)

    status = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(9, 40, 10)))
    assert status == "OPEN"
    open_syms = [s for s, p in desk.state.positions.items() if p.status == "OPEN"]
    assert open_syms == ["A", "B"]
    assert 3 not in kite.hist_calls

    # Subsequent bar also skips scanning while open_count == max_concurrent
    kite.hist_calls.clear()
    desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(9, 45, 10)))
    assert kite.hist_calls == []


def test_max_loss_cap_exits_all_open_and_halts_day(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = _make_stock_chain("C", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
    bull_bars = _build_5m_bars(today, mode="BULL", post_bars=2)
    # Realized -3000 + unrealized (-1500 + -1000) = -5500 <= -5000 cap
    # Note: keep individual LTPs above each stock's SL (90 and 90) so MAX_LOSS_CAP triggers first!
    kite = _FakeKite(
        bars_by_token={3: bull_bars},
        ltps={
            "NFO:A26DEC960CE": 92.5,   # (92.5 - 100) * 200 = -1500 (> sl=85)
            "NFO:B26DEC960CE": 95.0,   # (95 - 100) * 200 = -1000 (> sl=85)
            "NFO:C26DEC960CE": 100.0,
        },
    )
    universe = [StockUniverseEntry(symbol="C", nse_token=3, beta=1.8, lot_size=100)]
    cfg = StockOrbConfig(max_loss_rs=5000.0)
    desk, _, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe, config=cfg)
    desk.state.realized_pnl = -3000.0
    desk.state.positions["A"] = StockPositionState(
        stock="A", status="OPEN", trades_today=1, symbol="NFO:A26DEC960CE",
        lots=2, lot_size=100, quantity=200, entry_price=100.0, target_price=150.0, sl_price=85.0, current_ltp=100.0,
    )
    desk.state.positions["B"] = StockPositionState(
        stock="B", status="OPEN", trades_today=1, symbol="NFO:B26DEC960CE",
        lots=2, lot_size=100, quantity=200, entry_price=100.0, target_price=150.0, sl_price=85.0, current_ltp=100.0,
    )

    status = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(10, 15, 10)))
    assert status == "HALTED"
    assert desk.state.halted_for_day is True
    assert desk.state.halt_reason == "MAX_LOSS_CAP"
    assert desk.state.positions["A"].exit_reason == "MAX_LOSS_CAP"
    assert desk.state.positions["B"].exit_reason == "MAX_LOSS_CAP"
    assert kite.hist_calls == []  # C must not be scanned after halt


def test_live_entry_pending_adopts_broker_long_or_resets_idle_or_keeps_unresolved(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(
        ltps={"NFO:HAL26DEC4000CE": 125.0},
        net_positions=[{"tradingsymbol": "HAL26DEC4000CE", "quantity": 150, "average_price": 120.0}],
    )
    desk, _, notif = _make_desk(tmp_path, mode="LIVE", kite=kite)
    desk.state.positions["HAL"] = StockPositionState(
        stock="HAL",
        status="ENTRY_PENDING",
        trades_today=1,
        symbol="NFO:HAL26DEC4000CE",
        direction="BULL",
        opt_type="CE",
        lots=1,
        lot_size=150,
        quantity=150,
        entry_price=118.0,
    )

    # 1. Unreadable broker positions -> stays ENTRY_PENDING
    kite.raise_positions = True
    assert desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 0, 10))) == "ENTRY_PENDING"
    assert any("ENTRY UNRESOLVED" in m for m in notif.messages)

    # 2. Broker confirms net long -> promotes to OPEN with broker qty/avg and target/SL recomputed
    kite.raise_positions = False
    status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 1, 10)))
    assert status == "OPEN"
    hal = desk.state.positions["HAL"]
    assert hal.entry_price == 120.0
    assert hal.target_price == 180.0
    assert hal.sl_price == 108.0
    assert len(kite.orders) == 0

    # 3. Another stock ENTRY_PENDING when broker is flat -> resets back to IDLE (trades_today=0)
    kite.net_positions = []
    desk.state.positions["HAL"].status = "CLOSED"
    desk.state.positions["BEL"] = StockPositionState(
        stock="BEL",
        status="ENTRY_PENDING",
        trades_today=1,
        symbol="NFO:BEL26DEC280CE",
        quantity=500,
    )
    status2 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 2, 10)))
    assert status2 == "IDLE"
    bel = desk.state.positions["BEL"]
    assert bel.status == "IDLE"
    assert bel.trades_today == 0
    assert bel.symbol is None
    assert any("ENTRY FAILED" in m for m in notif.messages)


def test_reconcile_pre_exit_long_skips_duplicate_sell_when_already_flat(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(
        ltps={"NFO:DLF26DEC800CE": 155.0},
        net_positions=[],  # already flat at broker!
    )
    desk, _, notif = _make_desk(tmp_path, mode="LIVE", kite=kite)
    desk.state.positions["DLF"] = StockPositionState(
        stock="DLF",
        status="OPEN",
        trades_today=1,
        symbol="NFO:DLF26DEC800CE",
        lots=1,
        lot_size=825,
        quantity=825,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
    )
    # Prevent periodic reconcile from running first so we isolate reconcile_pre_exit_long
    desk._last_reconcile_ts = 1e18

    status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 20, 10)))
    assert status == "CLOSED"
    assert len(kite.orders) == 0
    dlf = desk.state.positions["DLF"]
    assert dlf.exit_reason == "TARGET_50_PCT_BROKER_ALREADY_FLAT"
    assert dlf.quantity == 0
    assert any("ALREADY FLAT AT BROKER" in m for m in notif.messages)


def test_partial_exit_books_partial_pnl_and_finishes_on_next_step(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(ltps={"NFO:TRENT26DEC6000CE": 88.0})
    desk, om, notif = _make_desk(tmp_path, mode="PAPER", kite=kite)
    desk.state.positions["TRENT"] = StockPositionState(
        stock="TRENT",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TRENT26DEC6000CE",
        direction="BULL",
        opt_type="CE",
        lots=2,
        lot_size=100,
        quantity=200,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=95.0,
        entry_time="09:40:00",
    )

    orig_sell = om.sell
    calls = {"n": 0}

    def _partial_then_full(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        calls["n"] += 1
        res = orig_sell(*args, **kwargs)
        if calls["n"] == 1:
            om._paper_orders[res["order_id"]]["filled_quantity"] = 100
        return res

    with patch.object(om, "sell", side_effect=_partial_then_full):
        # Poll 1: SL_10_PCT triggers, fills 100/200 -> partial pnl = (88 - 100)*100 = -1200
        s1 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 15, 0)))
        assert s1 == "OPEN"
        trent = desk.state.positions["TRENT"]
        assert trent.quantity == 100
        assert trent.exit_pending_reason == "SL_10_PCT"
        assert trent.realized_pnl == -1200.0
        assert desk.state.realized_pnl == -1200.0
        assert any("PARTIAL EXIT" in m for m in notif.messages)

        # Poll 2: price bounces above SL (93 > 90), yet exit_pending_reason finishes remaining 100 @ 93 -> -700
        kite.ltps["NFO:TRENT26DEC6000CE"] = 93.0
        s2 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 15, 5)))
        assert s2 == "CLOSED"
        assert trent.quantity == 0
        assert trent.exit_pending_reason is None
        assert trent.exit_reason == "SL_10_PCT"
        assert trent.realized_pnl == -1900.0
        assert desk.state.realized_pnl == -1900.0


def test_reconcile_positions_queries_once_and_marks_missing_long_closed(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(
        ltps={
            "NFO:TCS26DEC3800CE": 130.0,
            "NFO:INFY26DEC1500PE": 70.0,
        },
        net_positions=[
            {"tradingsymbol": "INFY26DEC1500PE", "quantity": 300, "average_price": 60.0},
            # TCS26DEC3800CE missing / closed at broker
        ],
    )
    desk, _, notif = _make_desk(tmp_path, mode="LIVE", kite=kite)
    desk.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        lots=1,
        lot_size=150,
        quantity=150,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=125.0,
    )
    desk.state.positions["INFY"] = StockPositionState(
        stock="INFY",
        status="OPEN",
        trades_today=1,
        symbol="NFO:INFY26DEC1500PE",
        lots=1,
        lot_size=300,
        quantity=300,
        entry_price=60.0,
        target_price=90.0,
        sl_price=54.0,
        current_ltp=65.0,
    )

    still_open = desk.reconcile_positions(kite, now_dt=datetime.combine(today, time(11, 0, 0)))
    assert still_open is True
    assert kite.positions_calls == 1  # Queried ONCE for all open positions!
    tcs = desk.state.positions["TCS"]
    assert tcs.status == "CLOSED"
    assert tcs.exit_reason == "BROKER_RECONCILED"
    assert tcs.realized_pnl == 3750.0  # (125 - 100) * 150
    assert desk.state.positions["INFY"].status == "OPEN"
    assert any("BROKER RECONCILED" in m for m in notif.messages)


def test_token_errors_propagate_out_of_step_and_trigger_session_refresher_in_run_loop(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(raise_token_on_ltp=True)
    desk, _, _ = _make_desk(tmp_path, mode="LIVE", kite=kite)
    desk._last_reconcile_ts = 1e18
    desk.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        lots=1,
        lot_size=100,
        quantity=100,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
    )

    with pytest.raises(TokenException):
        desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 5, 0)))

    # Also verify TokenException in historical_data propagates (not swallowed by per-stock handler)
    bull_bars = _build_5m_bars(today, mode="BULL", post_bars=2)
    kite_hist = _FakeKite(
        bars_by_token={101: bull_bars},
        raise_token_on_hist_tokens={102},
    )
    universe = [
        StockUniverseEntry(symbol="A", nse_token=101, beta=2.0),
        StockUniverseEntry(symbol="B", nse_token=102, beta=1.9),
    ]
    desk2, _, _ = _make_desk(tmp_path / "d2", mode="PAPER", kite=kite_hist, universe_stocks=universe)
    with pytest.raises(TokenException):
        desk2.step(kite_hist, instruments=[], now_dt=datetime.combine(today, time(9, 40, 10)))

    # Verify run_loop catches TokenException, calls session_refresher, updates LIVE order_manager.kite, and continues
    fresh_kite = _FakeKite(ltps={"NFO:TCS26DEC3800CE": 110.0})
    refresh_calls: List[Any] = []

    def _refresher(old_kite: Any) -> Any:
        refresh_calls.append(old_kite)
        return fresh_kite

    desk3, om3, _ = _make_desk(tmp_path / "d3", mode="LIVE", kite=kite, session_refresher=_refresher)
    desk3._last_reconcile_ts = 1e18
    desk3.state.date = "2026-12-08"
    desk3.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        lots=1,
        lot_size=100,
        quantity=100,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
    )
    sleep_calls: List[int] = []

    def _fake_sleep(secs: int) -> None:
        sleep_calls.append(secs)
        if len(sleep_calls) >= 2:
            raise KeyboardInterrupt

    with (
        patch("stock_orb_buyer_desk.engine.datetime") as mock_dt,
        patch("stock_orb_buyer_desk.engine.is_market_open", return_value=(True, "OPEN")),
        patch("stock_orb_buyer_desk.engine.py_time.sleep", side_effect=_fake_sleep),
    ):
        mock_dt.now.return_value = datetime(2026, 12, 8, 10, 5, 0)
        desk3.run_loop(kite, instruments=[], poll_seconds=5, skip_event_days=False)

    assert refresh_calls == [kite]
    assert om3.kite is fresh_kite
    assert desk3.state.positions["TCS"].current_ltp == 110.0
    assert sleep_calls == [5, 5]


def test_per_stock_non_token_error_and_missing_ltp_do_not_crash_other_stocks(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = _make_stock_chain("GOOD", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
    bull_bars = _build_5m_bars(today, mode="BULL", post_bars=2)
    kite = _FakeKite(
        bars_by_token={
            101: DataException("network hiccup"),
            102: bull_bars,
        },
        ltps={"NFO:GOOD26DEC960CE": 120.0},
    )
    universe = [
        StockUniverseEntry(symbol="BAD", nse_token=101, beta=2.1, lot_size=100),
        StockUniverseEntry(symbol="GOOD", nse_token=102, beta=1.8, lot_size=100),
    ]
    desk, _, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe)

    status = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(9, 40, 10)))
    assert status == "OPEN"
    assert "GOOD" in desk.state.positions
    assert desk.state.positions["GOOD"].status == "OPEN"
    assert "BAD" not in desk.state.positions


def test_event_day_skips_new_entries_and_notifies_once(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    event_file = tmp_path / "events.json"
    event_file.write_text(
        json.dumps({"events": [{"date": "2026-12-08", "name": "RBI MPC Policy"}]}),
        encoding="utf-8",
    )
    kite = _FakeKite()
    notif = _FakeNotifier()
    om = OrderManager(mode="PAPER")
    desk = StockOrbBuyerDesk(
        order_manager=om,
        screener=_FakeScreener(UniverseSnapshot(stocks=[StockUniverseEntry(symbol="TCS", nse_token=1)])),
        state_file=tmp_path / "state.json",
        notifier=notif,
        event_file=event_file,
        request_delay_sec=0.0,
    )

    s1 = desk.step(kite, instruments=[], skip_event_days=True, now_dt=datetime.combine(today, time(9, 40, 10)))
    s2 = desk.step(kite, instruments=[], skip_event_days=True, now_dt=datetime.combine(today, time(9, 45, 10)))
    assert s1 == "SKIPPED_EVENT_DAY"
    assert s2 == "SKIPPED_EVENT_DAY"
    assert desk.state.skipped_event == "RBI MPC Policy"
    assert len(notif.messages) == 1
    assert "RBI MPC Policy" in notif.messages[0]
    assert kite.hist_calls == []


def test_live_limit_exit_timeout_cancels_and_escalates_to_market(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(
        ltps={"NFO:WIPRO26DEC500CE": 150.0},
        net_positions=[{"tradingsymbol": "WIPRO26DEC500CE", "quantity": 500, "average_price": 100.0}],
    )
    cfg = StockOrbConfig(order_type="LIMIT")
    desk, om, _ = _make_desk(tmp_path, mode="LIVE", kite=kite, config=cfg)
    desk._last_reconcile_ts = 1e18
    desk.state.positions["WIPRO"] = StockPositionState(
        stock="WIPRO",
        status="OPEN",
        trades_today=1,
        symbol="NFO:WIPRO26DEC500CE",
        lots=1,
        lot_size=500,
        quantity=500,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=140.0,
    )

    # First verify order fills 200 on LIMIT timeout, then MARKET escalation fills remaining 300
    with (
        patch.object(om, "sell", side_effect=[
            {"order_id": "ORD_LIM"},
            {"order_id": "ORD_MKT"},
        ]) as spy_sell,
        patch.object(desk, "_verify_order_fill", side_effect=[
            (True, 200, 151.0, "TIMEOUT_PARTIAL"),
            (True, 300, 149.0, "COMPLETE"),
        ]),
    ):
        status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 0)))

    assert status == "CLOSED"
    assert spy_sell.call_count == 2
    assert spy_sell.call_args_list[0].kwargs["order_type"] == "LIMIT"
    assert spy_sell.call_args_list[1].kwargs["order_type"] == "MARKET"
    wipro = desk.state.positions["WIPRO"]
    assert wipro.exit_reason == "TARGET_50_PCT"
    assert wipro.exit_price == 149.8  # (200*151 + 300*149) / 500
    assert wipro.realized_pnl == 24900.0


def test_delayed_5m_bar_waits_without_locking_bar_start(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = _make_stock_chain("HAL", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
    full_bars = _build_5m_bars(today, mode="BULL", post_bars=2)  # includes 09:30 and 09:35
    lagging_bars = [b for b in full_bars if b["date"] < datetime.combine(today, time(9, 35))]

    kite = _FakeKite(
        bars_by_token={101: lagging_bars},
        ltps={"NFO:HAL26DEC960CE": 120.0},
    )
    universe = [StockUniverseEntry(symbol="HAL", nse_token=101, beta=1.8, lot_size=100)]
    desk, _, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe)

    # At 09:40:05, 09:35 bar hasn't finalized yet -> must NOT lock _last_checked_bar_start
    s1 = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(9, 40, 5)))
    assert s1 == "IDLE"
    assert desk._last_checked_bar_start is None

    # At 09:40:10, 09:35 bar arrives -> evaluates and enters
    kite.bars_by_token[101] = full_bars
    s2 = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(9, 40, 10)))
    assert s2 == "OPEN"
    assert desk._last_checked_bar_start == datetime.combine(today, time(9, 40))


def test_run_loop_handles_market_closed_and_midnight_rollover(tmp_path: Path) -> None:
    kite = _FakeKite()
    desk, _, _ = _make_desk(tmp_path, mode="PAPER", kite=kite)
    desk.state.date = "2026-12-07"
    desk.state.halted_for_day = True
    desk.state.positions["TCS"] = StockPositionState(stock="TCS", status="CLOSED", trades_today=1)

    times = iter([
        datetime(2026, 12, 8, 9, 0),   # Pre-market -> sleep 60
        datetime(2026, 12, 8, 9, 25),  # Open before 09:30 -> resets daily state, fetches NFO, sleeps 5
    ])
    sleep_calls: List[int] = []

    def _fake_sleep(secs: int) -> None:
        sleep_calls.append(secs)
        if len(sleep_calls) >= 2:
            raise KeyboardInterrupt

    def _fake_market_open(dt: datetime, ignore_holidays: bool = False) -> tuple[bool, str]:
        if dt.hour < 9 or (dt.hour == 9 and dt.minute < 15):
            return False, "Pre-market"
        return True, "OPEN"

    with (
        patch("stock_orb_buyer_desk.engine.datetime") as mock_dt,
        patch("stock_orb_buyer_desk.engine.is_market_open", side_effect=_fake_market_open),
        patch("stock_orb_buyer_desk.engine.py_time.sleep", side_effect=_fake_sleep),
    ):
        mock_dt.now.side_effect = lambda: next(times)
        desk.run_loop(kite, poll_seconds=5, skip_event_days=False)

    assert sleep_calls == [60, 5]
    assert kite.instruments_calls == ["NFO"]
    assert desk.state.date == "2026-12-08"
    assert desk.state.halted_for_day is False
    assert desk.state.positions == {}


def test_live_entry_pending_cancels_working_order_before_resetting_idle(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(net_positions=[])
    kite.histories["ORD_OPEN_ENTRY"] = [{"status": "OPEN", "filled_quantity": 0, "average_price": 0.0}]
    desk, _, notif = _make_desk(tmp_path, mode="LIVE", kite=kite)
    desk.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="ENTRY_PENDING",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        pending_order_id="ORD_OPEN_ENTRY",
        quantity=150,
    )

    status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 0, 10)))
    assert status == "IDLE"
    assert kite.cancelled == ["ORD_OPEN_ENTRY"]
    assert desk.state.positions["TCS"].status == "IDLE"
    assert desk.state.positions["TCS"].pending_order_id is None
    assert any("ENTRY FAILED" in m for m in notif.messages)


def test_realized_sl_breaching_max_loss_halts_subsequent_entries(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = _make_stock_chain("B", spot=1040.0, expiry=expiry, step=20.0, lot_size=100)
    bull_bars = _build_5m_bars(today, mode="BULL", post_bars=2)
    kite = _FakeKite(
        bars_by_token={2: bull_bars},
        ltps={"NFO:A26DEC960CE": 80.0, "NFO:B26DEC960CE": 100.0},
    )
    universe = [StockUniverseEntry(symbol="B", nse_token=2, beta=1.8, lot_size=100)]
    cfg = StockOrbConfig(max_loss_rs=3000.0)
    desk, _, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, universe_stocks=universe, config=cfg)
    # Realized 0 + unrealized (80-100)*200 = -4000 <= -3000, AND verify even if A exited via SL first, B is not scanned
    desk.state.realized_pnl = -3500.0

    status = desk.step(kite, instruments=instruments, now_dt=datetime.combine(today, time(9, 40, 10)))
    assert status == "HALTED"
    assert desk.state.halted_for_day is True
    assert kite.hist_calls == []


def test_live_limit_exit_skips_escalation_when_broker_already_filled_all_or_cancel_failed(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    # Case 1: LIMIT order timed out with partial report (200 filled), yet broker net_long is already 0 -> skip MARKET sell!
    kite = _FakeKite(
        ltps={"NFO:WIPRO26DEC500CE": 150.0},
        net_positions=[],  # already 0 after LIMIT fill!
    )
    cfg = StockOrbConfig(order_type="LIMIT")
    desk, om, _ = _make_desk(tmp_path, mode="LIVE", kite=kite, config=cfg)
    desk._last_reconcile_ts = 1e18
    desk.state.positions["WIPRO"] = StockPositionState(
        stock="WIPRO",
        status="OPEN",
        trades_today=1,
        symbol="NFO:WIPRO26DEC500CE",
        lots=1,
        lot_size=500,
        quantity=500,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
    )

    with (
        patch("stock_orb_buyer_desk.engine.reconcile_pre_exit_long", return_value=(False, 500)),
        patch.object(om, "sell", return_value={"order_id": "ORD_LIM"}) as spy_sell,
        patch.object(desk, "_verify_order_fill", return_value=(True, 200, 151.0, "TIMEOUT_PARTIAL")),
    ):
        status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 0)))

    assert status == "CLOSED"
    assert spy_sell.call_count == 1  # No duplicate MARKET escalation order!
    assert desk.state.positions["WIPRO"].realized_pnl == 25500.0  # (151 - 100) * 500

    # Case 2: Cancel failed on LIMIT timeout -> must NOT fire overlapping MARKET order
    kite2 = _FakeKite(
        ltps={"NFO:TCS26DEC3800CE": 155.0},
        net_positions=[{"tradingsymbol": "TCS26DEC3800CE", "quantity": 150, "average_price": 100.0}],
    )
    desk2, om2, _ = _make_desk(tmp_path / "d2", mode="LIVE", kite=kite2, config=cfg)
    desk2._last_reconcile_ts = 1e18
    desk2.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        lots=1,
        lot_size=150,
        quantity=150,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
    )
    with (
        patch.object(om2, "sell", return_value={"order_id": "ORD_LIM2"}) as spy_sell2,
        patch.object(desk2, "_verify_order_fill", return_value=(False, 0, 155.0, "TIMEOUT_CANCEL_FAILED")),
    ):
        s2 = desk2.step(kite2, instruments=[], now_dt=datetime.combine(today, time(11, 5, 0)))

    assert s2 == "OPEN"
    assert spy_sell2.call_count == 1
    assert desk2.state.positions["TCS"].exit_pending_reason == "TARGET_50_PCT"


def test_live_verify_order_fill_empty_order_id_returns_missing_order_id(tmp_path: Path) -> None:
    kite = _FakeKite()
    desk, _, _ = _make_desk(tmp_path, mode="LIVE", kite=kite)

    ok, fq, px, msg = desk._verify_order_fill("", fallback_price=125.0, expected_qty=150, timeout_sec=0)
    assert ok is False
    assert fq == 0
    assert px == 125.0
    assert msg == "MISSING_ORDER_ID"


def test_partial_fill_with_failed_cancel_returns_timeout_cancel_failed_and_prevents_double_sell_or_lost_entry(
    tmp_path: Path,
) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = _make_stock_chain("WIPRO", spot=1040.0, expiry=expiry, step=20.0, lot_size=500)
    kite = _FakeKite(
        ltps={"NFO:WIPRO26DEC960CE": 155.0},
        net_positions=[{"tradingsymbol": "WIPRO26DEC960CE", "quantity": 500, "average_price": 100.0}],
    )
    kite.histories["ORD_PARTIAL_LIVE"] = [
        {"status": "OPEN", "filled_quantity": 200, "average_price": 151.0, "status_message": None}
    ]
    cfg = StockOrbConfig(order_type="LIMIT")
    desk, om, notif = _make_desk(tmp_path, mode="LIVE", kite=kite, config=cfg)

    # 1. _verify_order_fill preserves filled_qty=200 yet returns TIMEOUT_CANCEL_FAILED when cancel fails and non-terminal
    with patch.object(om, "cancel_order", return_value=False):
        ok, fq, px, msg = desk._verify_order_fill("ORD_PARTIAL_LIVE", fallback_price=150.0, expected_qty=500, timeout_sec=0)
    assert ok is False
    assert fq == 200
    assert px == 151.0
    assert msg == "TIMEOUT_CANCEL_FAILED"

    # 2. On LIMIT exit, partial fill + TIMEOUT_CANCEL_FAILED books partial 200 and MUST NOT escalate remaining 300 to MARKET
    desk._last_reconcile_ts = 1e18
    desk.state.positions["WIPRO"] = StockPositionState(
        stock="WIPRO",
        status="OPEN",
        trades_today=1,
        symbol="NFO:WIPRO26DEC960CE",
        lots=1,
        lot_size=500,
        quantity=500,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
    )
    fake_clock = {"t": 100.0}

    def _adv_time() -> float:
        return fake_clock["t"]

    def _adv_sleep(_secs: float) -> None:
        fake_clock["t"] += 20.0

    with (
        patch("stock_orb_buyer_desk.engine.py_time.time", side_effect=_adv_time),
        patch("stock_orb_buyer_desk.engine.py_time.sleep", side_effect=_adv_sleep),
        patch.object(om, "sell", return_value={"order_id": "ORD_PARTIAL_LIVE"}) as spy_sell,
        patch.object(om, "cancel_order", return_value=False),
    ):
        status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 0)))

    assert status == "OPEN"
    assert spy_sell.call_count == 1
    wipro = desk.state.positions["WIPRO"]
    assert wipro.quantity == 300
    assert wipro.realized_pnl == 10200.0  # (151 - 100) * 200
    assert wipro.exit_pending_reason == "TARGET_50_PCT"

    # 3. On entry, partial fill + TIMEOUT_CANCEL_FAILED keeps ENTRY_PENDING + pending_order_id intact
    kite2 = _FakeKite(
        ltps={"NFO:WIPRO26DEC960CE": 100.0},
        net_positions=[{"tradingsymbol": "WIPRO26DEC960CE", "quantity": 200, "average_price": 100.0}],
    )
    kite2.histories["ORD_ENT_PART"] = [
        {"status": "OPEN", "filled_quantity": 200, "average_price": 100.0, "status_message": None}
    ]
    desk2, om2, notif2 = _make_desk(tmp_path / "d2", mode="LIVE", kite=kite2, config=cfg)
    with (
        patch("stock_orb_buyer_desk.engine.py_time.time", side_effect=_adv_time),
        patch("stock_orb_buyer_desk.engine.py_time.sleep", side_effect=_adv_sleep),
        patch.object(om2, "buy", return_value={"order_id": "ORD_ENT_PART"}),
        patch.object(om2, "cancel_order", return_value=False),
    ):
        entered = desk2.enter_position(
            kite2,
            instruments,
            "WIPRO",
            {"direction": "BULL", "opt_type": "CE", "spot": 1040.0, "orb_high": 1015.0, "orb_low": 985.0},
            now_dt=datetime.combine(today, time(9, 40, 10)),
        )
    assert entered is False
    w2 = desk2.state.positions["WIPRO"]
    assert w2.status == "ENTRY_PENDING"
    assert w2.pending_order_id == "ORD_ENT_PART"
    assert any("ENTRY UNRESOLVED" in m for m in notif2.messages)


@pytest.mark.parametrize("verify_msg", ["VERIFY_ERROR: timeout", "EMPTY_HISTORY", "TIMEOUT_CANCEL_FAILED"])
def test_non_terminal_entry_error_preserves_entry_pending_and_order_id_when_broker_flat(
    tmp_path: Path,
    verify_msg: str,
) -> None:
    today = date(2026, 12, 8)
    expiry = date(2026, 12, 31)
    instruments = _make_stock_chain("HAL", spot=1040.0, expiry=expiry, step=20.0, lot_size=150)
    kite = _FakeKite(ltps={"NFO:HAL26DEC960CE": 120.0}, net_positions=[])
    desk, om, notif = _make_desk(tmp_path, mode="LIVE", kite=kite)

    with (
        patch.object(om, "buy", return_value={"order_id": "ORD_LIVE_1"}),
        patch.object(desk, "_verify_order_fill", return_value=(False, 0, 120.0, verify_msg)),
    ):
        entered = desk.enter_position(
            kite,
            instruments,
            "HAL",
            {"direction": "BULL", "opt_type": "CE", "spot": 1040.0, "orb_high": 1015.0, "orb_low": 985.0},
            now_dt=datetime.combine(today, time(9, 40, 10)),
        )

    assert entered is False
    hal = desk.state.positions["HAL"]
    assert hal.status == "ENTRY_PENDING"
    assert hal.pending_order_id == "ORD_LIVE_1"
    assert hal.trades_today == 1
    assert any("ENTRY UNRESOLVED" in m for m in notif.messages)


@pytest.mark.parametrize("verify_msg", ["VERIFY_ERROR: timeout", "EMPTY_HISTORY", "ERROR: history down"])
def test_non_terminal_exit_error_does_not_escalate_to_market(tmp_path: Path, verify_msg: str) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(
        ltps={"NFO:BEL26DEC280CE": 155.0},
        net_positions=[{"tradingsymbol": "BEL26DEC280CE", "quantity": 500, "average_price": 100.0}],
    )
    cfg = StockOrbConfig(order_type="LIMIT")
    desk, om, _ = _make_desk(tmp_path, mode="LIVE", kite=kite, config=cfg)
    desk._last_reconcile_ts = 1e18
    desk.state.positions["BEL"] = StockPositionState(
        stock="BEL",
        status="OPEN",
        trades_today=1,
        symbol="NFO:BEL26DEC280CE",
        lots=1,
        lot_size=500,
        quantity=500,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
    )

    with (
        patch.object(om, "sell", return_value={"order_id": "ORD_LIM_ERR"}) as spy_sell,
        patch.object(desk, "_verify_order_fill", return_value=(False, 0, 155.0, verify_msg)),
    ):
        status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 0)))

    assert status == "OPEN"
    assert spy_sell.call_count == 1
    assert desk.state.positions["BEL"].exit_pending_reason == "TARGET_50_PCT"


def test_recover_exit_slice_fills_weights_avg_px_when_broker_confirms_more_closed(tmp_path: Path) -> None:
    kite = _FakeKite(net_positions=[])  # broker_long == 0 -> confirmed_closed == 300
    desk, _, _ = _make_desk(tmp_path, mode="LIVE", kite=kite)

    with patch.object(desk, "_verify_order_fill", return_value=(True, 100, 120.0, "COMPLETE")):
        fq, avg_px = desk._recover_exit_slice_fills(
            kite=kite,
            symbol="NFO:INFY26DEC1500CE",
            initial_open_qty=300,
            order_ids=["ORD_S1"],
            fallback_ltp=150.0,
        )

    assert fq == 300
    assert avg_px == pytest.approx(140.0)


def test_exit_pending_sl_keeps_market_exit_even_if_quote_bounces_above_target(tmp_path: Path) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(ltps={"NFO:TRENT26DEC6000CE": 155.0})  # bounced >= target 150!
    cfg = StockOrbConfig(order_type="LIMIT")
    desk, om, _ = _make_desk(tmp_path, mode="PAPER", kite=kite, config=cfg)
    desk.state.positions["TRENT"] = StockPositionState(
        stock="TRENT",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TRENT26DEC6000CE",
        lots=1,
        lot_size=100,
        quantity=100,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=89.0,
        exit_pending_reason="SL_10_PCT",
    )

    with patch.object(om, "sell", wraps=om.sell) as spy_sell:
        status = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 20, 0)))

    assert status == "CLOSED"
    assert spy_sell.call_count == 1
    assert spy_sell.call_args.kwargs["order_type"] == "MARKET"
    assert desk.state.positions["TRENT"].exit_reason == "SL_10_PCT"


def test_unresolved_exit_order_is_persisted_and_blocks_duplicate_sell_on_next_poll_until_terminal(
    tmp_path: Path,
) -> None:
    today = date(2026, 12, 8)
    kite = _FakeKite(
        ltps={"NFO:TCS26DEC3800CE": 155.0},
        net_positions=[{"tradingsymbol": "TCS26DEC3800CE", "quantity": 150, "average_price": 100.0}],
    )
    kite.histories["ORD_EXIT_STUCK"] = [
        {"status": "OPEN", "filled_quantity": 0, "average_price": 0.0, "status_message": None}
    ]
    cfg = StockOrbConfig(order_type="LIMIT")
    desk, om, _ = _make_desk(tmp_path, mode="LIVE", kite=kite, config=cfg)
    desk._last_reconcile_ts = 1e18
    desk.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        lots=1,
        lot_size=150,
        quantity=150,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
    )

    # Poll 1: Exit order ORD_EXIT_STUCK times out and cancel fails -> non-terminal!
    with (
        patch.object(om, "sell", return_value={"order_id": "ORD_EXIT_STUCK"}) as spy_sell,
        patch.object(desk, "_verify_order_fill", return_value=(False, 0, 155.0, "TIMEOUT_CANCEL_FAILED")),
        patch.object(om, "cancel_order", return_value=False),
    ):
        s1 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 0)))
        assert s1 == "OPEN"
        assert spy_sell.call_count == 1
        assert desk.state.positions["TCS"].pending_exit_order_id == "ORD_EXIT_STUCK"

        # Poll 2 (5s later): ORD_EXIT_STUCK is still OPEN and cancel still fails -> MUST NOT place a 2nd sell!
        s2 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 5)))
        assert s2 == "OPEN"
        assert spy_sell.call_count == 1

    # Poll 3: Cancel now succeeds (prior order confirmed cancelled) -> safely places replacement sell order!
    with (
        patch.object(om, "sell", return_value={"order_id": "ORD_EXIT_RETRY"}) as spy_sell_retry,
        patch.object(desk, "_verify_order_fill", return_value=(True, 150, 155.0, "COMPLETE")),
    ):
        s3 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 10)))

    assert s3 == "CLOSED"
    assert "ORD_EXIT_STUCK" in kite.cancelled
    assert spy_sell_retry.call_count == 1
    assert desk.state.positions["TCS"].pending_exit_order_id is None


def test_reconcile_pre_exit_long_books_realized_pnl_and_ledger_on_already_flat_or_partial_broker_qty(
    tmp_path: Path,
) -> None:
    today = date(2026, 12, 8)
    # 1. Already flat at broker when SL hits -> books loss into pos.realized_pnl, state.realized_pnl, and ledger
    kite = _FakeKite(
        ltps={"NFO:DLF26DEC800CE": 80.0},
        net_positions=[],
    )
    cfg = StockOrbConfig(max_loss_rs=15000.0)
    desk, _, _ = _make_desk(tmp_path, mode="LIVE", kite=kite, config=cfg)
    desk._last_reconcile_ts = 1e18
    desk.state.positions["DLF"] = StockPositionState(
        stock="DLF",
        status="OPEN",
        trades_today=1,
        symbol="NFO:DLF26DEC800CE",
        direction="BULL",
        lots=1,
        lot_size=825,
        quantity=825,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=95.0,
        entry_time="09:40:00",
    )

    s1 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 20, 10)))
    dlf = desk.state.positions["DLF"]
    assert dlf.status == "CLOSED"
    assert dlf.realized_pnl == -16500.0  # (80 - 100) * 825
    assert desk.state.realized_pnl == -16500.0
    # Next scan step sees state.realized_pnl <= -15000 -> halts for day!
    s2 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(10, 25, 10)))
    assert s2 == "HALTED"

    # 2. Broker holds smaller long qty (200 < 300) -> books externally closed 100 + sells remaining 200
    kite2 = _FakeKite(
        ltps={"NFO:HAL26DEC4000CE": 150.0},
        net_positions=[{"tradingsymbol": "HAL26DEC4000CE", "quantity": 200, "average_price": 100.0}],
    )
    desk2, om2, _ = _make_desk(tmp_path / "d2", mode="LIVE", kite=kite2)
    desk2._last_reconcile_ts = 1e18
    desk2.state.positions["HAL"] = StockPositionState(
        stock="HAL",
        status="OPEN",
        trades_today=1,
        symbol="NFO:HAL26DEC4000CE",
        direction="BULL",
        lots=2,
        lot_size=150,
        quantity=300,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
        entry_time="09:40:00",
    )
    with (
        patch.object(om2, "sell", return_value={"order_id": "ORD_REM_200"}) as spy_sell2,
        patch.object(desk2, "_verify_order_fill", return_value=(True, 200, 150.0, "COMPLETE")),
    ):
        s3 = desk2.step(kite2, instruments=[], now_dt=datetime.combine(today, time(10, 30, 0)))

    assert s3 == "CLOSED"
    assert spy_sell2.call_args.kwargs["quantity"] == 200
    assert desk2.state.positions["HAL"].realized_pnl == 15000.0  # 100*50 + 200*50
    assert desk2.state.realized_pnl == 15000.0


def test_resolve_pending_exit_order_books_completed_fill_and_skips_duplicate_sell_even_when_positions_fail(
    tmp_path: Path,
) -> None:
    today = date(2026, 12, 8)
    # Sub-case A: 0 fill on Poll 1 (VERIFY_ERROR), order completes before Poll 2, kite.positions() raises RuntimeError
    kite = _FakeKite(
        ltps={"NFO:TCS26DEC3800CE": 155.0},
        net_positions=[{"tradingsymbol": "TCS26DEC3800CE", "quantity": 150, "average_price": 100.0}],
        raise_positions=True,
    )
    cfg = StockOrbConfig(order_type="LIMIT")
    desk, om, _ = _make_desk(tmp_path, mode="LIVE", kite=kite, config=cfg)
    desk._last_reconcile_ts = 1e18
    desk.state.positions["TCS"] = StockPositionState(
        stock="TCS",
        status="OPEN",
        trades_today=1,
        symbol="NFO:TCS26DEC3800CE",
        direction="BULL",
        lots=1,
        lot_size=150,
        quantity=150,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
        entry_time="09:40:00",
    )

    with (
        patch.object(om, "sell", return_value={"order_id": "ORD_EXIT_1"}) as spy_sell1,
        patch.object(desk, "_verify_order_fill", return_value=(False, 0, 155.0, "VERIFY_ERROR: timeout")),
    ):
        s1 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 0)))

    assert s1 == "OPEN"
    assert spy_sell1.call_count == 1
    assert desk.state.positions["TCS"].pending_exit_order_id == "ORD_EXIT_1"
    assert desk.state.positions["TCS"].pending_exit_booked_qty == 0

    # Before Poll 2, ORD_EXIT_1 fills completely at 152.50 on exchange; kite.positions() is STILL down!
    kite.histories["ORD_EXIT_1"] = [
        {"status": "COMPLETE", "filled_quantity": 150, "average_price": 152.5, "status_message": None}
    ]
    with patch.object(om, "sell") as spy_sell2:
        s2 = desk.step(kite, instruments=[], now_dt=datetime.combine(today, time(11, 0, 5)))

    assert s2 == "CLOSED"
    assert spy_sell2.call_count == 0
    tcs = desk.state.positions["TCS"]
    assert tcs.status == "CLOSED"
    assert tcs.quantity == 0
    assert tcs.exit_price == pytest.approx(152.5)
    assert tcs.realized_pnl == pytest.approx(7875.0)  # (152.5 - 100.0) * 150
    assert tcs.pending_exit_order_id is None
    assert tcs.pending_exit_booked_qty == 0
    assert (tmp_path / "stop_diagnostics.jsonl").exists()
    assert (tmp_path / "trade_ledger.csv").exists()

    # Sub-case B: Partial fill (200/500) on Poll 1 + TIMEOUT_CANCEL_FAILED, then full 500 completes before Poll 2
    d2_dir = tmp_path / "d2"
    kite2 = _FakeKite(
        ltps={"NFO:WIPRO26DEC500CE": 155.0},
        net_positions=[{"tradingsymbol": "WIPRO26DEC500CE", "quantity": 500, "average_price": 100.0}],
    )
    desk2, om2, _ = _make_desk(d2_dir, mode="LIVE", kite=kite2, config=cfg)
    desk2._last_reconcile_ts = 1e18
    desk2.state.positions["WIPRO"] = StockPositionState(
        stock="WIPRO",
        status="OPEN",
        trades_today=1,
        symbol="NFO:WIPRO26DEC500CE",
        direction="BULL",
        lots=1,
        lot_size=500,
        quantity=500,
        entry_price=100.0,
        target_price=150.0,
        sl_price=90.0,
        current_ltp=145.0,
        entry_time="09:40:00",
    )

    with (
        patch.object(om2, "sell", return_value={"order_id": "ORD_EXIT_PART"}) as spy_part1,
        patch.object(desk2, "_verify_order_fill", return_value=(False, 200, 151.0, "TIMEOUT_CANCEL_FAILED")),
    ):
        sp1 = desk2.step(kite2, instruments=[], now_dt=datetime.combine(today, time(11, 5, 0)))

    assert sp1 == "OPEN"
    assert spy_part1.call_count == 1
    wipro = desk2.state.positions["WIPRO"]
    assert wipro.quantity == 300
    assert wipro.realized_pnl == pytest.approx(10200.0)
    assert wipro.pending_exit_order_id == "ORD_EXIT_PART"
    assert wipro.pending_exit_booked_qty == 200

    # Exchange completes all 500 @ 152.0 before Poll 2 while kite.positions() throws RuntimeError
    kite2.raise_positions = True
    kite2.histories["ORD_EXIT_PART"] = [
        {"status": "COMPLETE", "filled_quantity": 500, "average_price": 152.0, "status_message": None}
    ]
    with patch.object(om2, "sell") as spy_part2:
        sp2 = desk2.step(kite2, instruments=[], now_dt=datetime.combine(today, time(11, 5, 5)))

    assert sp2 == "CLOSED"
    assert spy_part2.call_count == 0
    assert wipro.status == "CLOSED"
    assert wipro.quantity == 0
    assert wipro.exit_price == pytest.approx(152.0)
    assert wipro.realized_pnl == pytest.approx(25800.0)  # 10200 + (152 - 100)*300
    assert wipro.pending_exit_order_id is None
    assert wipro.pending_exit_booked_qty == 0

    # Sub-case C: reconcile_positions clears pending_exit_order_id and pending_exit_booked_qty on BROKER_RECONCILED
    d3_dir = tmp_path / "d3"
    kite3 = _FakeKite(net_positions=[])
    desk3, _, _ = _make_desk(d3_dir, mode="LIVE", kite=kite3, config=cfg)
    desk3.state.positions["INFY"] = StockPositionState(
        stock="INFY",
        status="OPEN",
        trades_today=1,
        symbol="NFO:INFY26DEC1500CE",
        quantity=300,
        entry_price=100.0,
        current_ltp=110.0,
        pending_exit_order_id="ORD_STALE",
        pending_exit_booked_qty=100,
    )
    desk3.reconcile_positions(kite3, now_dt=datetime.combine(today, time(11, 10, 0)))
    infy = desk3.state.positions["INFY"]
    assert infy.status == "CLOSED"
    assert infy.pending_exit_order_id is None
    assert infy.pending_exit_booked_qty == 0


def test_recover_exit_slice_fills_caps_closed_qty_down_when_broker_still_holds_long(tmp_path: Path) -> None:
    kite = _FakeKite(
        net_positions=[{"tradingsymbol": "INFY26DEC1500CE", "quantity": 250, "average_price": 100.0}]
    )
    desk, _, _ = _make_desk(tmp_path, mode="LIVE", kite=kite)

    with patch.object(desk, "_verify_order_fill", return_value=(True, 150, 120.0, "COMPLETE")):
        fq, avg_px = desk._recover_exit_slice_fills(
            kite=kite,
            symbol="NFO:INFY26DEC1500CE",
            initial_open_qty=300,
            order_ids=["ORD_S1"],
            fallback_ltp=140.0,
        )

    assert fq == 50  # Capped down from 150 to (300 - 250) = 50!
    assert avg_px == pytest.approx(120.0)

    # When broker still holds full 300 long -> confirmed_closed == 0
    kite.net_positions = [{"tradingsymbol": "INFY26DEC1500CE", "quantity": 300, "average_price": 100.0}]
    with patch.object(desk, "_verify_order_fill", return_value=(True, 150, 120.0, "COMPLETE")):
        fq_zero, avg_zero = desk._recover_exit_slice_fills(
            kite=kite,
            symbol="NFO:INFY26DEC1500CE",
            initial_open_qty=300,
            order_ids=["ORD_S1"],
            fallback_ltp=140.0,
        )
    assert fq_zero == 0
    assert avg_zero == pytest.approx(140.0)




