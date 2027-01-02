from __future__ import annotations

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pytest
from kiteconnect.exceptions import TokenException

from notifications.formatters import (
    format_nifty_180_already_flat,
    format_nifty_180_entry,
    format_nifty_180_error,
    format_nifty_180_exit,
    format_nifty_180_partial,
    format_nifty_180_unresolved,
)
from strategy.costs import calculate_long_option_costs
from strategy.logger import ACTIVE_LOG_NAMES
from strategy.nifty_180_buyer.desk import AlertNotifier, Nifty180BuyerDesk
from strategy.nifty_180_buyer.models import (
    Long180Position,
    Nifty180BuyerConfig,
    Nifty180BuyerState,
    WatchCandidate,
)
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore

_IST = ZoneInfo("Asia/Kolkata")


class StubNotifier:
    """AlertNotifier test double capturing sent HTML messages."""

    def __init__(self) -> None:
        self.messages: List[str] = []

    def send_message(self, message: str) -> bool:
        self.messages.append(message)
        return True


class StubKite:
    """In-memory Kite test double supporting instruments, quote, ltp, and positions."""

    def __init__(
        self,
        *,
        expiry: date = date(2026, 12, 24),
        spot_ltp: float = 24480.0,
        spot_open: Optional[float] = 24450.0,
        vix_ltp: float = 13.5,
    ) -> None:
        self.expiry = expiry
        self.spot_ltp = spot_ltp
        self.spot_open = spot_open
        self.vix_ltp = vix_ltp
        self.quotes: Dict[str, Dict[str, Any]] = {}
        self.ltp_overrides: Dict[str, Dict[str, Any]] = {}
        self.net_positions: List[Dict[str, Any]] = []
        self.positions_queue: List[Dict[str, Any]] = []
        self.open_orders: List[Dict[str, Any]] = []
        self.instruments_error: Optional[BaseException] = None
        self.next_instruments_error: Optional[BaseException] = None
        self.quote_calls = 0
        self.ltp_calls = 0
        self.instruments_calls = 0
        self.positions_calls = 0

    def set_option_price(
        self,
        symbol: str,
        *,
        bid: float,
        ask: float,
        ltp: float,
        oi: int = 5000,
    ) -> None:
        self.quotes[symbol] = {
            "last_price": ltp,
            "oi": oi,
            "depth": {"buy": [{"price": bid}], "sell": [{"price": ask}]},
        }
        self.ltp_overrides[symbol] = {"last_price": ltp}

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        self.instruments_calls += 1
        if self.instruments_error is not None:
            raise self.instruments_error
        if self.next_instruments_error is not None:
            err = self.next_instruments_error
            self.next_instruments_error = None
            raise err
        rows: List[Dict[str, Any]] = []
        for strike in (24400.0, 24450.0, 24500.0, 24550.0):
            for opt_type in ("CE", "PE"):
                tsym = f"NIFTY26DEC{int(strike)}{opt_type}"
                rows.append(
                    {
                        "name": "NIFTY",
                        "instrument_type": opt_type,
                        "tradingsymbol": tsym,
                        "strike": strike,
                        "expiry": self.expiry,
                        "lot_size": 65,
                        "tick_size": 0.05,
                    }
                )
        return rows

    def ltp(self, instruments: Any) -> Dict[str, Any]:
        self.ltp_calls += 1
        syms = list(instruments) if isinstance(instruments, (list, tuple, set)) else [str(instruments)]
        out: Dict[str, Any] = {}
        for sym in syms:
            if sym == "NSE:NIFTY 50":
                out[sym] = {"last_price": self.spot_ltp}
            elif sym == "NSE:INDIA VIX":
                out[sym] = {"last_price": self.vix_ltp}
            elif sym in self.ltp_overrides:
                out[sym] = dict(self.ltp_overrides[sym])
            elif sym in self.quotes:
                out[sym] = {"last_price": self.quotes[sym]["last_price"]}
        return out

    def historical_data(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        return []

    def quote(self, instruments: Any) -> Dict[str, Any]:
        self.quote_calls += 1
        syms = list(instruments) if isinstance(instruments, (list, tuple, set)) else [str(instruments)]
        out: Dict[str, Any] = {}
        for sym in syms:
            if sym == "NSE:NIFTY 50":
                payload: Dict[str, Any] = {"last_price": self.spot_ltp}
                if self.spot_open is not None and self.spot_open > 0.0:
                    payload["ohlc"] = {"open": self.spot_open}
                out[sym] = payload
            elif sym == "NSE:INDIA VIX":
                out[sym] = {"last_price": self.vix_ltp}
            elif sym in self.quotes:
                out[sym] = dict(self.quotes[sym])
        return out

    def positions(self) -> Dict[str, Any]:
        self.positions_calls += 1
        if self.positions_queue:
            return dict(self.positions_queue.pop(0))
        return {"net": [dict(row) for row in self.net_positions], "day": []}

    def orders(self) -> List[Dict[str, Any]]:
        return [dict(row) for row in self.open_orders]


class StubOrderPort:
    """Protocol-compliant OrderExecutionPort test double without concrete OrderManager."""

    def __init__(self, mode: str = "LIVE", kite: Any = None) -> None:
        self.mode = mode
        self.kite = kite
        self.lot_size = 65
        self.buy_calls: List[Dict[str, Any]] = []
        self.sell_calls: List[Dict[str, Any]] = []
        self.status_map: Dict[str, Dict[str, Any]] = {}
        self.next_buy_error: Optional[BaseException] = None
        self.next_buy_behaviors: List[Any] = []
        self.next_sell_behaviors: List[Any] = []
        self._seq = 0

    def set_lot_size(self, lot_size: int) -> None:
        self.lot_size = max(1, int(lot_size))

    def buy(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self.buy_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
        if self.next_buy_error is not None:
            err = self.next_buy_error
            self.next_buy_error = None
            raise err
        if self.next_buy_behaviors:
            nxt = self.next_buy_behaviors.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            if callable(nxt):
                return dict(nxt(symbol, quantity, price, **kwargs))
            return dict(nxt)
        self._seq += 1
        oid = f"BUY_{self._seq}"
        self.status_map[oid] = {"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}
        return {"order_id": oid, "status": "SUBMITTED"}

    def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self.sell_calls.append({"symbol": symbol, "quantity": quantity, "price": price, **kwargs})
        if self.next_sell_behaviors:
            nxt = self.next_sell_behaviors.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            if callable(nxt):
                return dict(nxt(symbol, quantity, price, **kwargs))
            return dict(nxt)
        self._seq += 1
        oid = f"SELL_{self._seq}"
        self.status_map[oid] = {"order_id": oid, "status": "COMPLETE", "filled_quantity": quantity, "average_price": price}
        return {"order_id": oid, "status": "SUBMITTED"}

    def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.buy(symbol, quantity, price, *args, **kwargs)

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        return dict(self.status_map.get(order_id, {"order_id": order_id, "status": "UNKNOWN", "filled_quantity": 0, "average_price": 0.0}))

    def cancel_order(self, order_id: str) -> bool:
        return True


def _seed_standard_0925_chain(kite: StubKite) -> None:
    kite.set_option_price("NFO:NIFTY26DEC24400CE", bid=209.0, ask=210.0, ltp=209.5)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=174.0, ask=175.0, ltp=174.5)
    kite.set_option_price("NFO:NIFTY26DEC24500CE", bid=141.0, ask=142.0, ltp=141.5)
    kite.set_option_price("NFO:NIFTY26DEC24550CE", bid=109.0, ask=110.0, ltp=109.5)
    kite.set_option_price("NFO:NIFTY26DEC24400PE", bid=119.0, ask=120.0, ltp=119.5)
    kite.set_option_price("NFO:NIFTY26DEC24450PE", bid=147.0, ask=148.0, ltp=147.5)
    kite.set_option_price("NFO:NIFTY26DEC24500PE", bid=175.0, ask=176.0, ltp=175.5)
    kite.set_option_price("NFO:NIFTY26DEC24550PE", bid=214.0, ask=215.0, ltp=214.5)


def test_formatters_escape_html_render_signed_pnl_and_logger_registered() -> None:
    assert "nifty_180_buyer_desk.log" in ACTIVE_LOG_NAMES

    entry_msg = format_nifty_180_entry(
        mode="PAPER&LIVE",
        opt_type="CE<1>",
        symbol="NFO:NIFTY<24450CE>",
        qty=650,
        lots=10,
        entry_price=185.0,
        watch_price=175.0,
        trigger_price=185.0,
        sl_price=165.0,
        tp_price=225.0,
        expiry="2026-12-24",
        exit_time_str="09:45",
    )
    assert "PAPER&amp;LIVE" in entry_msg
    assert "CE&lt;1&gt;" in entry_msg and "<1>" not in entry_msg
    assert "NFO:NIFTY&lt;24450CE&gt;" in entry_msg
    assert "650" in entry_msg and "10 lots" in entry_msg
    assert "185.00" in entry_msg and "165.00" in entry_msg and "225.00" in entry_msg

    exit_win = format_nifty_180_exit(
        mode="PAPER",
        reason="TP<HIT>",
        symbol="NFO:NIFTY26DEC24450CE",
        qty=650,
        entry_price=185.0,
        exit_price=225.0,
        net_pnl=25650.25,
        costs=349.75,
    )
    assert "TP&lt;HIT&gt;" in exit_win
    assert "Net P&amp;L" in exit_win
    assert "+25,650.25" in exit_win and "349.75" in exit_win

    exit_loss = format_nifty_180_exit(
        mode="LIVE",
        reason="SL_HIT",
        symbol="NFO:NIFTY26DEC24450CE",
        qty=650,
        entry_price=185.0,
        exit_price=165.0,
        net_pnl=-13300.5,
        costs=300.5,
    )
    assert "-13,300.50" in exit_loss and "300.50" in exit_loss

    part_msg = format_nifty_180_partial("LIVE", "BUY&1", "NFO:NIFTY<CE>", 325, 650)
    assert "BUY&amp;1" in part_msg and "NFO:NIFTY&lt;CE&gt;" in part_msg and "325/650" in part_msg

    unres_msg = format_nifty_180_unresolved("LIVE", "EXIT", "NFO:NIFTY<CE>", "timeout <err>")
    assert "timeout &lt;err&gt;" in unres_msg and "NFO:NIFTY&lt;CE&gt;" in unres_msg

    flat_msg = format_nifty_180_already_flat("NFO:NIFTY<CE>", "SL<HIT>", -1250.0)
    assert "NFO:NIFTY&lt;CE&gt;" in flat_msg and "SL&lt;HIT&gt;" in flat_msg and "-1,250.00" in flat_msg

    err_msg = format_nifty_180_error("boom <tag> & detail")
    assert "boom &lt;tag&gt; &amp; detail" in err_msg


@pytest.mark.parametrize(
    ("exit_scenario", "exit_bid", "exit_ltp", "exit_dt", "expected_reason"),
    [
        ("TP", 225.0, 225.5, datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST), "TP_HIT"),
        ("SL", 165.0, 165.5, datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST), "SL_HIT"),
        ("TIME", 192.0, 192.5, datetime(2026, 12, 24, 9, 45, 5, tzinfo=_IST), "TIME_EXIT"),
    ],
)
def test_full_e2e_intraday_timeline_entry_exit_alerts_ledger_and_diagnostics(
    tmp_path: Path,
    exit_scenario: str,
    exit_bid: float,
    exit_ltp: float,
    exit_dt: datetime,
    expected_reason: str,
) -> None:
    now_box = {"dt": datetime(2026, 12, 24, 9, 20, 0, tzinfo=_IST)}
    state_path = tmp_path / f"state_{exit_scenario}.json"
    cfg = Nifty180BuyerConfig(
        mode="PAPER",
        product="MIS",
        lots=10,
        entry_grace_seconds=300,
        spot_momentum_minutes=0,
        opp_decay_max_ratio=0.0,
        state_file=str(state_path),
    )
    kite = StubKite(expiry=date(2026, 12, 24), spot_ltp=24480.0)
    _seed_standard_0925_chain(kite)
    om = OrderManager(mode="PAPER", product="MIS")
    notifier = StubNotifier()
    assert isinstance(notifier, AlertNotifier)

    desk = Nifty180BuyerDesk(
        config=cfg,
        kite=kite,
        order_manager=om,
        notifier=notifier,
        now_fn=lambda: now_box["dt"],
    )

    # 09:20 -> wait silently
    r_pre = desk.step()
    assert r_pre["status"] == "IDLE"
    assert len(notifier.messages) == 0

    # 09:25:02 -> lock CE 24450 (ask=175 <= 180) and PE 24500 (ask=176 <= 180); zero Telegram spam
    now_box["dt"] = datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)
    r_watch = desk.step()
    assert r_watch["status"] == "WATCHING"
    assert desk.state.watch_ce is not None and desk.state.watch_ce.symbol == "NFO:NIFTY26DEC24450CE"
    assert desk.state.watch_pe is not None and desk.state.watch_pe.symbol == "NFO:NIFTY26DEC24500PE"
    assert len(notifier.messages) == 0

    # 09:30:05 -> CE breaks to 185 (ask=185) and PE stays 178 -> enters CE; sends Entry alert
    now_box["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    kite.set_option_price("NFO:NIFTY26DEC24500PE", bid=177.5, ask=178.0, ltp=177.8)
    r_ent = desk.step()
    assert r_ent["action"] == "ENTERED"
    assert desk.state.status == "OPEN"
    assert desk.state.position is not None
    assert desk.state.position.symbol == "NFO:NIFTY26DEC24450CE"
    assert desk.state.position.filled_qty == 650
    assert desk.state.position.lots == 10
    assert desk.state.position.entry_price == pytest.approx(185.0)
    assert desk.state.position.sl_price == pytest.approx(165.0)
    assert desk.state.position.tp_price == pytest.approx(225.0)
    assert len(notifier.messages) == 1
    assert "NIFTY26DEC24450CE" in notifier.messages[0]
    assert "650" in notifier.messages[0] and "10 lots" in notifier.messages[0]
    assert "185.00" in notifier.messages[0] and "165.00" in notifier.messages[0] and "225.00" in notifier.messages[0]

    # 09:32:00 -> mid-range hold
    now_box["dt"] = datetime(2026, 12, 24, 9, 32, 0, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=195.0, ask=195.5, ltp=195.2)
    r_hold = desk.step()
    assert r_hold["action"] == "HOLD" and desk.state.status == "OPEN"
    assert len(notifier.messages) == 1

    # Exit time / target / stop
    now_box["dt"] = exit_dt
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=exit_bid, ask=exit_bid + 0.5, ltp=exit_ltp)
    r_exit = desk.run_once()
    assert r_exit["action"] == "EXITED"
    assert r_exit["reason"] == expected_reason
    assert desk.state.status == "COMPLETED"

    expected_costs = calculate_long_option_costs(185.0, exit_bid, 650, slippage_per_share=0.0)
    assert desk.state.realized_pnl == pytest.approx(expected_costs["net_pnl"])
    assert len(notifier.messages) == 2
    assert expected_reason in notifier.messages[1]
    assert "Net P&amp;L" in notifier.messages[1]
    assert f"{expected_costs['total_costs']:,.2f}" in notifier.messages[1]

    # CSV ledger check
    ledger_path = tmp_path / "trade_ledger.csv"
    assert ledger_path.exists()
    with ledger_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["desk"] == "DESK5_NIFTY_180_BUYER"
    assert rows[0]["mode"] == "PAPER"
    assert rows[0]["direction"] == "LONG_CE"
    assert rows[0]["instrument"] == "NFO:NIFTY26DEC24450CE"
    assert rows[0]["exit_reason"] == expected_reason
    assert float(rows[0]["realized_pnl"]) == pytest.approx(expected_costs["net_pnl"])

    # Diagnostics JSONL check
    diag_path = tmp_path / "stop_diagnostics.jsonl"
    assert diag_path.exists()
    diag_lines = [json.loads(line) for line in diag_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(diag_lines) == 1
    assert diag_lines[0]["desk"] == "DESK5_NIFTY_180_BUYER"
    assert diag_lines[0]["reason"] == expected_reason
    assert diag_lines[0]["net_pnl"] == pytest.approx(expected_costs["net_pnl"])


def test_late_restart_past_0935_completes_without_entry_and_past_0945_forces_time_exit(tmp_path: Path) -> None:
    # 1. Restart at 09:35:00 with WATCHING and no position -> COMPLETED without entry (09:30-09:35 window ended)
    s1_path = tmp_path / "late_watch.json"
    store1 = JsonStateStore(s1_path, enable_fallback=False)
    store1.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="PAPER",
            status="WATCHING",
            open_spot=24450.0,
            watch_ce=WatchCandidate("CE", "NFO:NIFTY26DEC24450CE", 24450.0, "2026-12-24", 65, 0.05, 175.0, "2026-12-24T09:25:01"),
        ).to_dict()
    )
    om1 = StubOrderPort("LIVE")
    kite1 = StubKite()
    kite1.set_option_price("NFO:NIFTY26DEC24450CE", bid=190.0, ask=190.5, ltp=190.2)
    notifier1 = StubNotifier()
    desk1 = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", state_file=str(s1_path)),
        kite=kite1,
        order_manager=om1,
        notifier=notifier1,
        state_store=store1,
        now_fn=lambda: datetime(2026, 12, 24, 9, 35, 0, tzinfo=_IST),
    )
    res1 = desk1.step()
    assert res1["status"] == "COMPLETED"
    assert desk1.state.status == "COMPLETED"
    assert len(om1.buy_calls) == 0
    assert len(notifier1.messages) == 0

    # 2. Restart at 09:46:00 with OPEN position -> immediate TIME_EXIT
    s2_path = tmp_path / "late_open.json"
    store2 = JsonStateStore(s2_path, enable_fallback=False)
    store2.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="PAPER",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                entry_time="2026-12-24T09:30:05+05:30",
            ),
        ).to_dict()
    )
    kite2 = StubKite()
    kite2.set_option_price("NFO:NIFTY26DEC24450CE", bid=195.0, ask=195.5, ltp=195.2)
    om2 = OrderManager(mode="PAPER", product="MIS")
    notifier2 = StubNotifier()
    desk2 = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", state_file=str(s2_path)),
        kite=kite2,
        order_manager=om2,
        notifier=notifier2,
        state_store=store2,
        now_fn=lambda: datetime(2026, 12, 24, 9, 46, 0, tzinfo=_IST),
    )
    res2 = desk2.step()
    assert res2["action"] == "EXITED"
    assert res2["reason"] == "TIME_EXIT"
    assert desk2.state.status == "COMPLETED"
    assert len(notifier2.messages) == 1

    # 3. Prior-day OPEN position recovers BEFORE rolling over; next cycle rolls over to today IDLE
    s3_path = tmp_path / "prior_day_open.json"
    store3 = JsonStateStore(s3_path, enable_fallback=False)
    store3.save(
        Nifty180BuyerState(
            date="2026-12-23",
            mode="PAPER",
            status="OPEN",
            triggered_date="2026-12-23",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                entry_time="2026-12-23T09:30:05+05:30",
            ),
        ).to_dict()
    )
    now3 = {"dt": datetime(2026, 12, 24, 9, 20, 0, tzinfo=_IST)}
    desk3 = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", state_file=str(s3_path)),
        kite=kite2,
        order_manager=OrderManager(mode="PAPER", product="MIS"),
        notifier=StubNotifier(),
        state_store=store3,
        now_fn=lambda: now3["dt"],
    )
    r_prev = desk3.step()
    assert r_prev["action"] == "EXITED"
    assert desk3.state.status == "COMPLETED"
    r_roll = desk3.step()
    assert r_roll["status"] == "IDLE"
    assert desk3.state.date == "2026-12-24"
    assert desk3.state.position is None


def test_live_mis_reconciliation_partial_already_flat_peer_step_and_token_refresh(tmp_path: Path) -> None:
    # 1. 2-poll empty net deferral + external partial close with apply_cumulative_fill + MIS isolation
    s1_path = tmp_path / "live_rec.json"
    store1 = JsonStateStore(s1_path, enable_fallback=False)
    store1.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                last_bid=196.0,
                last_ltp=196.5,
                entry_time="2026-12-24T09:30:05+05:30",
            ),
        ).to_dict()
    )
    kite_live = StubKite()
    kite_live.set_option_price("NFO:NIFTY26DEC24450CE", bid=196.0, ask=196.5, ltp=196.2)
    om_live = StubOrderPort("LIVE", kite=kite_live)
    notifier_live = StubNotifier()
    now_live = {"dt": datetime(2026, 12, 24, 9, 33, 0, tzinfo=_IST)}
    desk_live = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(s1_path)),
        kite=kite_live,
        order_manager=om_live,
        notifier=notifier_live,
        state_store=store1,
        now_fn=lambda: now_live["dt"],
    )

    # First empty net=[] defers
    kite_live.net_positions = []
    r_emp1 = desk_live.step()
    assert desk_live.state.status == "OPEN" and r_emp1["action"] == "HOLD"

    # Non-empty net with peer NRML short -650 and MIS partial long +325 -> applies cumulative partial exit of 325
    kite_live.net_positions = [
        {"tradingsymbol": "NIFTY26DEC24450CE", "product": "NRML", "quantity": -650, "average_price": 175.0},
        {"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 325, "average_price": 185.0},
    ]
    r_part = desk_live.step()
    assert desk_live.state.status == "OPEN"
    assert desk_live.state.position is not None
    assert desk_live.state.position.exit_filled_qty == 325
    assert desk_live.state.position.remaining_qty == 325
    assert desk_live.state.position.exit_price == pytest.approx(196.0)
    assert any("PARTIAL" in m for m in notifier_live.messages)
    assert r_part["action"] == "HOLD"

    # Remaining 325 hits TP at 228.0 -> sells only 325 and blends weighted average exit price (196 + 228)/2 = 212.0
    now_live["dt"] = datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST)
    kite_live.set_option_price("NFO:NIFTY26DEC24450CE", bid=228.0, ask=228.5, ltp=228.2)
    r_tp = desk_live.step()
    assert r_tp["action"] == "EXITED" and r_tp["reason"] == "TP_HIT"
    assert len(om_live.sell_calls) == 1 and om_live.sell_calls[0]["quantity"] == 325
    assert desk_live.state.position.exit_filled_qty == 650
    assert desk_live.state.position.exit_price == pytest.approx(212.0)

    # 2 consecutive empty net=[] polls on OPEN position settle external flat close
    s_emp_path = tmp_path / "live_empty2.json"
    store_emp = JsonStateStore(s_emp_path, enable_fallback=False)
    store_emp.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                last_bid=190.0,
            ),
        ).to_dict()
    )
    kite_emp = StubKite()
    kite_emp.net_positions = []
    desk_emp = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(s_emp_path)),
        kite=kite_emp,
        order_manager=StubOrderPort("LIVE", kite=kite_emp),
        notifier=StubNotifier(),
        state_store=store_emp,
        now_fn=lambda: datetime(2026, 12, 24, 9, 35, 0, tzinfo=_IST),
    )
    assert desk_emp.step()["status"] == "OPEN"
    r_flat2 = desk_emp.step()
    assert desk_emp.state.status == "COMPLETED"
    assert r_flat2["action"] in ("EXITED", "RECONCILED_FLAT")

    # 2. ALREADY_FLAT via executor.exit_long: single ALREADY_FLAT alert, NO duplicate normal exit alert, CSV+diag written
    af_dir = tmp_path / "already_flat_dir"
    af_dir.mkdir()
    af_state_path = af_dir / "af_state.json"
    store_af = JsonStateStore(af_state_path, enable_fallback=False)
    store_af.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
            ),
        ).to_dict()
    )
    kite_af = StubKite()
    # Non-empty net with NRML long +650, MIS flat -> pre-exit check triggers ALREADY_FLAT
    kite_af.net_positions = [{"tradingsymbol": "NIFTY26DEC24450CE", "product": "NRML", "quantity": 650, "average_price": 180.0}]
    kite_af.set_option_price("NFO:NIFTY26DEC24450CE", bid=226.0, ask=226.5, ltp=226.2)
    om_af = StubOrderPort("LIVE", kite=kite_af)
    notif_af = StubNotifier()
    desk_af = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(af_state_path)),
        kite=kite_af,
        order_manager=om_af,
        notifier=notif_af,
        state_store=store_af,
        now_fn=lambda: datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST),
    )
    # Simulate race: reconcile saw MIS=650, then pre_exit sees NRML-only (MIS flat)
    kite_af.positions_queue = [
        {"net": [{"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 650, "average_price": 185.0}]},
        {"net": [{"tradingsymbol": "NIFTY26DEC24450CE", "product": "NRML", "quantity": 650, "average_price": 180.0}]},
    ]
    r_af = desk_af.step()
    assert r_af["action"] == "ALREADY_FLAT"
    assert desk_af.state.status == "COMPLETED"
    assert len(om_af.sell_calls) == 0
    assert len(notif_af.messages) == 1
    assert "ALREADY FLAT" in notif_af.messages[0]
    assert "EXIT (" not in notif_af.messages[0]
    assert (af_dir / "trade_ledger.csv").exists()
    assert (af_dir / "stop_diagnostics.jsonl").exists()

    # 3. ORB + Strangle peer symbol collision at 09:25 steps outward cleanly + TokenException refreshes kite & om.kite
    peer_dir = tmp_path / "peer_dir"
    peer_dir.mkdir()
    JsonStateStore(peer_dir / "orb_option_seller_paper_state.json", enable_fallback=False).save(
        {"date": "2026-12-24", "status": "OPEN", "symbol": "NFO:NIFTY26DEC24450CE"}
    )
    JsonStateStore(peer_dir / "paper_trades_today.json", enable_fallback=False).save(
        {
            "date": "2026-12-24",
            "status": "OPEN",
            "ce": {"symbol": "NIFTY26DEC24450CE", "status": "OPEN"},
            "pe": {"symbol": "NIFTY26DEC24500PE", "status": "OPEN"},
        }
    )

    class TokenOnceKite(StubKite):
        def __init__(self) -> None:
            super().__init__()
            self.fail_once = True

        def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
            if self.fail_once:
                self.fail_once = False
                raise TokenException("expired")
            return super().instruments(exchange)

    fresh_kite = StubKite()
    _seed_standard_0925_chain(fresh_kite)
    stale_kite = TokenOnceKite()
    _seed_standard_0925_chain(stale_kite)
    om_tok = StubOrderPort("LIVE", kite=stale_kite)

    desk_peer = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", min_watch_price=0.0, state_file=str(peer_dir / "nifty_180_buyer_paper_state.json")),
        kite=stale_kite,
        order_manager=om_tok,
        session_refresher=lambda _k: fresh_kite,
        now_fn=lambda: datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST),
    )
    r_peer = desk_peer.step()
    assert r_peer["status"] == "WATCHING"
    assert desk_peer.kite is fresh_kite
    assert om_tok.kite is fresh_kite
    assert desk_peer.state.watch_ce is not None and desk_peer.state.watch_ce.symbol == "NFO:NIFTY26DEC24500CE"
    assert desk_peer.state.watch_pe is not None and desk_peer.state.watch_pe.symbol == "NFO:NIFTY26DEC24450PE"


def test_optional_vix_max_and_skip_event_days_gates_and_holiday_guard(tmp_path: Path) -> None:
    # 2026-02-01 is Union Budget 2026-27 (in NIFTY_EVENT_DAYS), Sunday, so ignore_holidays=True tests event gate cleanly

    # 1. Default OFF (vix_max_level=0.0, skip_event_days=False) -> ALLOWS entry even with VIX=24 on event day
    kite_allow = StubKite(expiry=date(2026, 2, 5), spot_ltp=24480.0, vix_ltp=24.0)
    _seed_standard_0925_chain(kite_allow)
    now_allow = {"dt": datetime(2026, 2, 1, 9, 25, 2, tzinfo=_IST)}
    desk_allow = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            ignore_holidays=True,
            spot_momentum_minutes=0,
            opp_decay_max_ratio=0.0,
            state_file=str(tmp_path / "allow.json"),
        ),
        kite=kite_allow,
        order_manager=OrderManager(mode="PAPER", product="MIS"),
        now_fn=lambda: now_allow["dt"],
    )
    assert desk_allow.step()["status"] == "WATCHING"
    now_allow["dt"] = datetime(2026, 2, 1, 9, 30, 5, tzinfo=_IST)
    kite_allow.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    assert desk_allow.step()["action"] == "ENTERED"

    # 2. vix_max_level=16.0 blocks entry when VIX=18.5 > 16.0
    kite_vix = StubKite(expiry=date(2026, 12, 24), spot_ltp=24480.0, vix_ltp=18.5)
    _seed_standard_0925_chain(kite_vix)
    now_vix = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    om_vix = StubOrderPort("PAPER")
    desk_vix = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            vix_max_level=16.0,
            spot_momentum_minutes=0,
            opp_decay_max_ratio=0.0,
            state_file=str(tmp_path / "vix_block.json"),
        ),
        kite=kite_vix,
        order_manager=om_vix,
        now_fn=lambda: now_vix["dt"],
    )
    assert desk_vix.step()["status"] == "WATCHING"
    now_vix["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite_vix.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    r_vix = desk_vix.step()
    assert r_vix["action"] == "SKIPPED_VIX"
    assert desk_vix.state.status == "COMPLETED"
    assert len(om_vix.buy_calls) == 0

    # 2b. vix_min_level=10.5 blocks entry when VIX=10.1 < 10.5
    kite_vix_lo = StubKite(expiry=date(2026, 12, 24), spot_ltp=24480.0, vix_ltp=10.1)
    _seed_standard_0925_chain(kite_vix_lo)
    now_vix_lo = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    om_vix_lo = StubOrderPort("PAPER")
    desk_vix_lo = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            vix_min_level=10.5,
            vix_max_level=22.0,
            spot_momentum_minutes=0,
            opp_decay_max_ratio=0.0,
            state_file=str(tmp_path / "vix_min_block.json"),
        ),
        kite=kite_vix_lo,
        order_manager=om_vix_lo,
        now_fn=lambda: now_vix_lo["dt"],
    )
    assert desk_vix_lo.step()["status"] == "WATCHING"
    now_vix_lo["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite_vix_lo.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    r_vix_lo = desk_vix_lo.step()
    assert r_vix_lo["action"] == "SKIPPED_VIX"
    assert desk_vix_lo.state.status == "COMPLETED"
    assert len(om_vix_lo.buy_calls) == 0

    # 2c. vix_ma_days=20 blocks when VIX > prior 20d closing MA (strictly < today), and allows when VIX <= MA (with caching)
    from datetime import timedelta as _td

    def _hist_rows(closes: List[float], ref_day: date) -> List[Dict[str, Any]]:
        out = [
            {"date": datetime.combine(ref_day - _td(days=len(closes) - idx), datetime.min.time()), "close": c_val}
            for idx, c_val in enumerate(closes)
        ]
        # Include today's partial candle to verify zero-lookahead exclusion
        out.append({"date": datetime.combine(ref_day, datetime.min.time()), "close": 99.0})
        return out

    class HistKite(StubKite):
        def __init__(self, closes: List[float], **kw: Any) -> None:
            super().__init__(**kw)
            self._closes = closes
            self.hist_calls = 0

        def historical_data(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
            self.hist_calls += 1
            return _hist_rows(self._closes, date(2026, 12, 24))

    kite_ma_blk = HistKite([13.0] * 20, expiry=date(2026, 12, 24), spot_ltp=24480.0, vix_ltp=13.5)
    _seed_standard_0925_chain(kite_ma_blk)
    now_ma = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    om_ma_blk = StubOrderPort("PAPER")
    desk_ma_blk = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            vix_min_level=10.5,
            vix_max_level=22.0,
            vix_ma_days=20,
            spot_momentum_minutes=0,
            opp_decay_max_ratio=0.0,
            state_file=str(tmp_path / "vix_ma_blk.json"),
        ),
        kite=kite_ma_blk,
        order_manager=om_ma_blk,
        now_fn=lambda: now_ma["dt"],
    )
    assert desk_ma_blk.step()["status"] == "WATCHING"
    now_ma["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite_ma_blk.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    r_ma_blk = desk_ma_blk.step()
    assert r_ma_blk["action"] == "SKIPPED_VIX" and desk_ma_blk.state.status == "COMPLETED"
    assert len(om_ma_blk.buy_calls) == 0

    # VIX=13.5 <= 20d MA=15.0 (despite today's partial 99.0 row) -> enters cleanly
    kite_ma_ok = HistKite([15.0] * 20, expiry=date(2026, 12, 24), spot_ltp=24480.0, vix_ltp=13.5)
    _seed_standard_0925_chain(kite_ma_ok)
    now_ma_ok = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    om_ma_ok = StubOrderPort("PAPER")
    desk_ma_ok = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            vix_min_level=10.5,
            vix_max_level=22.0,
            vix_ma_days=20,
            spot_momentum_minutes=0,
            opp_decay_max_ratio=0.0,
            state_file=str(tmp_path / "vix_ma_ok.json"),
        ),
        kite=kite_ma_ok,
        order_manager=om_ma_ok,
        now_fn=lambda: now_ma_ok["dt"],
    )
    assert desk_ma_ok.step()["status"] == "WATCHING"
    now_ma_ok["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite_ma_ok.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    assert desk_ma_ok.step()["action"] == "ENTERED"
    assert kite_ma_ok.hist_calls == 1

    # Insufficient VIX history (< 20 prior bars) fails closed (defers entry without buying)
    kite_ma_short = HistKite([15.0] * 10, expiry=date(2026, 12, 24), spot_ltp=24480.0, vix_ltp=13.5)
    _seed_standard_0925_chain(kite_ma_short)
    now_ma_sh = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    om_ma_sh = StubOrderPort("PAPER")
    desk_ma_sh = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            vix_ma_days=20,
            spot_momentum_minutes=0,
            opp_decay_max_ratio=0.0,
            state_file=str(tmp_path / "vix_ma_short.json"),
        ),
        kite=kite_ma_short,
        order_manager=om_ma_sh,
        now_fn=lambda: now_ma_sh["dt"],
    )
    assert desk_ma_sh.step()["status"] == "WATCHING"
    now_ma_sh["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite_ma_short.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    r_sh = desk_ma_sh.step()
    assert r_sh["action"] == "NO_TRIGGER" and r_sh["reason"] == "VIX_MA_UNAVAILABLE"
    assert len(om_ma_sh.buy_calls) == 0

    # 3. skip_event_days=True blocks on event day without orders or Telegram spam
    kite_ev = StubKite(expiry=date(2026, 2, 5), spot_ltp=24480.0)
    _seed_standard_0925_chain(kite_ev)
    notif_ev = StubNotifier()
    om_ev = StubOrderPort("PAPER")
    desk_ev = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            skip_event_days=True,
            ignore_holidays=True,
            state_file=str(tmp_path / "ev_block.json"),
        ),
        kite=kite_ev,
        order_manager=om_ev,
        notifier=notif_ev,
        now_fn=lambda: datetime(2026, 2, 1, 9, 25, 2, tzinfo=_IST),
    )
    r_ev = desk_ev.step()
    assert r_ev["action"] == "SKIPPED_EVENT"
    assert desk_ev.state.status == "SKIPPED_EVENT"
    assert len(om_ev.buy_calls) == 0
    assert len(notif_ev.messages) == 0

    # 4. Holiday guard (2026-12-25 Christmas) returns MARKET_CLOSED with ignore_holidays=False
    kite_hol = StubKite()
    desk_hol = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", ignore_holidays=False, state_file=str(tmp_path / "hol.json")),
        kite=kite_hol,
        order_manager=OrderManager(mode="PAPER", product="MIS"),
        now_fn=lambda: datetime(2026, 12, 25, 9, 30, 5, tzinfo=_IST),
    )
    r_hol = desk_hol.step()
    assert r_hol["action"] == "MARKET_CLOSED"
    assert kite_hol.instruments_calls == 0


def test_run_forever_telegram_disabled_and_entering_crash_recovery(tmp_path: Path) -> None:
    # 1. telegram_enabled=False suppresses all alerts; run_forever catches error on cycle 1 & succeeds on cycle 2
    kite = StubKite()
    _seed_standard_0925_chain(kite)
    notif = StubNotifier()
    sleeps: List[float] = []
    kite.next_instruments_error = RuntimeError("transient broker hiccup")
    desk = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="PAPER",
            telegram_enabled=False,
            poll_seconds=3,
            state_file=str(tmp_path / "no_tg.json"),
        ),
        kite=kite,
        order_manager=OrderManager(mode="PAPER", product="MIS"),
        notifier=notif,
        now_fn=lambda: datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST),
        sleep_fn=lambda s: sleeps.append(s),
    )
    desk.run_forever(max_cycles=2)
    assert desk.state.status == "WATCHING"
    assert sleeps == [3.0]
    assert len(notif.messages) == 0

    # 2. run_forever with telegram_enabled=True emits error alert on exception
    notif_err = StubNotifier()
    kite_err = StubKite()
    kite_err.instruments_error = RuntimeError("api down")
    desk_err = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", state_file=str(tmp_path / "err_tg.json")),
        kite=kite_err,
        order_manager=OrderManager(mode="PAPER", product="MIS"),
        notifier=notif_err,
        now_fn=lambda: datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST),
        sleep_fn=lambda _s: None,
    )
    desk_err.run_forever(max_cycles=1)
    assert len(notif_err.messages) == 1 and "api down" in notif_err.messages[0]

    # 3. Crash recovery from ENTERING (UNCONFIRMED_ENTRY) adopts MIS fill, sends Entry alert, & transitions to OPEN
    rec_path = tmp_path / "recover_entering.json"
    store_rec = JsonStateStore(rec_path, enable_fallback=False)
    store_rec.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="ENTERING",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=0,
                entry_price=0.0,
                sl_price=0.0,
                tp_price=0.0,
                watch_price=175.0,
                trigger_price=185.0,
                unresolved_order_id="UNCONFIRMED_ENTRY",
                unresolved_order_side="ENTRY",
            ),
        ).to_dict()
    )
    kite_rec = StubKite()
    kite_rec.set_option_price("NFO:NIFTY26DEC24450CE", bid=190.0, ask=190.5, ltp=190.2)
    kite_rec.net_positions = [{"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 650, "average_price": 186.0}]
    notif_rec = StubNotifier()
    desk_rec = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(rec_path)),
        kite=kite_rec,
        order_manager=StubOrderPort("LIVE", kite=kite_rec),
        notifier=notif_rec,
        state_store=store_rec,
        now_fn=lambda: datetime(2026, 12, 24, 9, 30, 25, tzinfo=_IST),
    )
    r_rec = desk_rec.step()
    assert desk_rec.state.status == "OPEN"
    assert desk_rec.state.position is not None
    assert desk_rec.state.position.entry_price == pytest.approx(186.0)
    assert desk_rec.state.position.sl_price == pytest.approx(166.0)
    assert desk_rec.state.position.tp_price == pytest.approx(226.0)
    assert r_rec["action"] == "HOLD"
    assert len(notif_rec.messages) == 1
    assert "BUY CE ENTRY" in notif_rec.messages[0]


def test_partial_entry_partial_tp_exit_blended_pnl_and_enter_token_recovery(tmp_path: Path) -> None:
    # 1. Partial entry (325/650) -> PARTIAL + ENTRY alerts; partial TP exit (130/325) -> PARTIAL alert -> final 195 TP exit
    now_box = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    cfg = Nifty180BuyerConfig(
        mode="LIVE",
        product="MIS",
        lots=10,
        order_timeout_seconds=1,
        spot_momentum_minutes=0,
        opp_decay_max_ratio=0.0,
        state_file=str(tmp_path / "partial_flow.json"),
    )
    kite = StubKite()
    _seed_standard_0925_chain(kite)
    om = StubOrderPort("LIVE", kite=kite)

    # Custom executor with short timeout to test desk <-> executor integration cleanly
    from strategy.nifty_180_buyer.executor import Long180Executor

    notif = StubNotifier()
    desk = Nifty180BuyerDesk(
        config=cfg,
        kite=kite,
        order_manager=om,
        notifier=notif,
        now_fn=lambda: now_box["dt"],
    )
    desk.executor = Long180Executor(
        om, cfg, state_persist_fn=desk._save_state, fill_timeout_sec=0.01, poll_sleep_sec=0.002, now_fn=lambda: now_box["dt"]
    )

    assert desk.step()["status"] == "WATCHING"

    # 09:30:05 entry returns CANCELLED with 325/650 filled @ 184.0
    now_box["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=183.5, ask=184.0, ltp=183.8)

    om.status_map["PART_BUY_1"] = {
        "order_id": "PART_BUY_1",
        "status": "CANCELLED",
        "filled_quantity": 325,
        "average_price": 184.0,
    }
    om.next_buy_behaviors.append({"order_id": "PART_BUY_1", "status": "SUBMITTED"})
    r_ent = desk.step()
    assert r_ent["action"] == "ENTERED" and r_ent["qty"] == 325
    assert desk.state.position is not None
    assert desk.state.position.lots == 5
    assert desk.state.position.sl_price == pytest.approx(164.0)
    assert desk.state.position.tp_price == pytest.approx(224.0)
    assert len(notif.messages) == 2
    assert "ENTRY PARTIAL" in notif.messages[0] and "325/650" in notif.messages[0]
    assert "BUY CE ENTRY" in notif.messages[1]

    # Live net has 325 MIS; bid hits TP 224.0 -> first TP sell partially fills 130/325 @ 224.0
    kite.net_positions = [{"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 325, "average_price": 184.0}]
    now_box["dt"] = datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=224.0, ask=224.5, ltp=224.2)

    om.status_map["PART_SELL_1"] = {
        "order_id": "PART_SELL_1",
        "status": "CANCELLED",
        "filled_quantity": 130,
        "average_price": 224.0,
    }
    om.status_map["PART_SELL_2"] = {
        "order_id": "PART_SELL_2",
        "status": "COMPLETE",
        "filled_quantity": 195,
        "average_price": 226.0,
    }
    om.next_sell_behaviors.extend([{"order_id": "PART_SELL_1", "status": "SUBMITTED"}, {"order_id": "PART_SELL_2", "status": "SUBMITTED"}])
    r_pexit = desk.step()
    assert r_pexit["action"] == "EXIT_PARTIAL"
    assert desk.state.status == "OPEN"
    assert desk.state.position.remaining_qty == 195
    assert len(notif.messages) == 3 and "EXIT PARTIAL" in notif.messages[2]

    # Next tick: broker MIS now holds 195; bid=226.0 -> closes final 195 and blends exit price
    kite.net_positions = [{"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 195, "average_price": 184.0}]
    now_box["dt"] = datetime(2026, 12, 24, 9, 34, 5, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=226.0, ask=226.5, ltp=226.2)
    r_fexit = desk.step()
    assert r_fexit["action"] == "EXITED" and r_fexit["reason"] == "TP_HIT"
    assert desk.state.status == "COMPLETED"
    expected_avg_exit = (130 * 224.0 + 195 * 226.0) / 325.0
    assert desk.state.position.exit_price == pytest.approx(expected_avg_exit)
    expected_net = calculate_long_option_costs(184.0, expected_avg_exit, 325, slippage_per_share=0.0)["net_pnl"]
    assert desk.state.realized_pnl == pytest.approx(expected_net)
    assert len(notif.messages) == 4 and "EXIT (TP_HIT)" in notif.messages[3]

    # 2. TokenException during enter_long refreshes & rebinds kite + om.kite, then reconciles without double-buy
    now_tok = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    kite_stale = StubKite()
    _seed_standard_0925_chain(kite_stale)
    kite_fresh = StubKite()
    _seed_standard_0925_chain(kite_fresh)
    kite_fresh.net_positions = [{"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 650, "average_price": 185.0}]
    om_tok = StubOrderPort("LIVE", kite=kite_stale)
    om_tok.next_buy_error = TokenException("expired during place_order")
    desk_tok = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(
            mode="LIVE",
            product="MIS",
            spot_momentum_minutes=0,
            opp_decay_max_ratio=0.0,
            state_file=str(tmp_path / "tok_ent.json"),
        ),
        kite=kite_stale,
        order_manager=om_tok,
        notifier=StubNotifier(),
        session_refresher=lambda _k: kite_fresh,
        now_fn=lambda: now_tok["dt"],
    )
    assert desk_tok.step()["status"] == "WATCHING"
    now_tok["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite_stale.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    r_tok = desk_tok.step()
    assert r_tok["action"] == "ENTERED"
    assert desk_tok.kite is kite_fresh
    assert om_tok.kite is kite_fresh
    assert len(om_tok.buy_calls) == 1  # NO double-buy!
    assert desk_tok.state.status == "OPEN"
    assert desk_tok.state.position is not None and desk_tok.state.position.filled_qty == 650


def test_empty_net_poll1_deferral_pauses_execute_exit_day2_carryover_and_same_day_sl_time(tmp_path: Path) -> None:
    # (a) Day-2 LIVE MIS prior-day OPEN carryover with net=[] must HOLD on Poll 1 (zero sells),
    #     then RECONCILED_FLAT on Poll 2 (zero sells)
    d2_path = tmp_path / "day2_mis_empty.json"
    store_d2 = JsonStateStore(d2_path, enable_fallback=False)
    store_d2.save(
        Nifty180BuyerState(
            date="2026-12-23",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-23",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-23",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                product="MIS",
                last_bid=120.0,
                last_ltp=121.0,
            ),
        ).to_dict()
    )
    kite_d2 = StubKite()
    kite_d2.net_positions = []
    om_d2 = StubOrderPort("LIVE", kite=kite_d2)
    desk_d2 = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(d2_path)),
        kite=kite_d2,
        order_manager=om_d2,
        notifier=StubNotifier(),
        state_store=store_d2,
        now_fn=lambda: datetime(2026, 12, 24, 9, 20, 0, tzinfo=_IST),
    )

    r_d2_1 = desk_d2.step()
    assert r_d2_1["action"] == "HOLD"
    assert r_d2_1["reason"] == "RECONCILE_DEFER_EMPTY_NET"
    assert desk_d2.state.status == "OPEN"
    assert len(om_d2.sell_calls) == 0

    r_d2_2 = desk_d2.step()
    assert r_d2_2["action"] == "RECONCILED_FLAT"
    assert desk_d2.state.status == "COMPLETED"
    assert len(om_d2.sell_calls) == 0

    # (b) Same-day manual flat (net=[]) right when SL_HIT or TIME_EXIT is active -> Poll 1 HOLD, Poll 2 RECONCILED_FLAT
    for label, dt_check, bid_val in [
        ("sl", datetime(2026, 12, 24, 9, 35, 0, tzinfo=_IST), 160.0),
        ("time", datetime(2026, 12, 24, 9, 50, 5, tzinfo=_IST), 190.0),
    ]:
        s_path = tmp_path / f"same_day_{label}.json"
        store_s = JsonStateStore(s_path, enable_fallback=False)
        store_s.save(
            Nifty180BuyerState(
                date="2026-12-24",
                mode="LIVE",
                status="OPEN",
                triggered_date="2026-12-24",
                position=Long180Position(
                    symbol="NFO:NIFTY26DEC24450CE",
                    opt_type="CE",
                    strike=24450.0,
                    expiry="2026-12-24",
                    lots=10,
                    lot_size=65,
                    tick_size=0.05,
                    target_qty=650,
                    filled_qty=650,
                    entry_price=185.0,
                    sl_price=165.0,
                    tp_price=225.0,
                    watch_price=175.0,
                    trigger_price=185.0,
                    product="MIS",
                    last_bid=bid_val,
                    last_ltp=bid_val + 0.5,
                ),
            ).to_dict()
        )
        kite_s = StubKite()
        kite_s.set_option_price("NFO:NIFTY26DEC24450CE", bid=bid_val, ask=bid_val + 0.5, ltp=bid_val + 0.2)
        kite_s.net_positions = []
        om_s = StubOrderPort("LIVE", kite=kite_s)

        def _clock(dt: datetime = dt_check) -> datetime:
            return dt

        desk_s = Nifty180BuyerDesk(
            config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(s_path)),
            kite=kite_s,
            order_manager=om_s,
            notifier=StubNotifier(),
            state_store=store_s,
            now_fn=_clock,
        )

        r1 = desk_s.step()
        assert r1["action"] == "HOLD"
        assert r1["reason"] == "RECONCILE_DEFER_EMPTY_NET"
        assert desk_s.state.status == "OPEN"
        assert len(om_s.sell_calls) == 0

        r2 = desk_s.step()
        assert r2["action"] == "RECONCILED_FLAT"
        assert desk_s.state.status == "COMPLETED"
        assert len(om_s.sell_calls) == 0


def test_upward_reconcile_caps_at_target_qty_and_alerts_once(tmp_path: Path) -> None:
    s_path = tmp_path / "upward_cap.json"
    store = JsonStateStore(s_path, enable_fallback=False)
    store.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                product="MIS",
            ),
        ).to_dict()
    )
    kite = StubKite()
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=195.0, ask=195.5, ltp=195.2)
    kite.net_positions = [
        {"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 1300, "average_price": 192.0}
    ]
    notif = StubNotifier()
    desk = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(s_path)),
        kite=kite,
        order_manager=StubOrderPort("LIVE", kite=kite),
        notifier=notif,
        state_store=store,
        now_fn=lambda: datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST),
    )

    r1 = desk.step()
    assert r1["action"] == "HOLD"
    assert desk.state.position is not None
    assert desk.state.position.filled_qty == 650  # capped at target_qty=650, NOT 1300!
    assert desk.state.position.lots == 10
    assert desk.state.position.entry_price == pytest.approx(185.0)
    assert len(notif.messages) == 1
    assert "RECONCILE" in notif.messages[0]
    assert "1300" in notif.messages[0] and "650" in notif.messages[0]

    # Repeated 5s poll with same mismatch must not flood Telegram
    r2 = desk.step()
    assert r2["action"] == "HOLD"
    assert len(notif.messages) == 1

    # Partial entry (filled=325, target=650) with broker_long_qty=1300 also caps at target_qty=650
    s_part_path = tmp_path / "upward_cap_part.json"
    store_p = JsonStateStore(s_part_path, enable_fallback=False)
    store_p.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=5,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=325,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                product="MIS",
            ),
        ).to_dict()
    )
    notif_p = StubNotifier()
    desk_p = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(s_part_path)),
        kite=kite,
        order_manager=StubOrderPort("LIVE", kite=kite),
        notifier=notif_p,
        state_store=store_p,
        now_fn=lambda: datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST),
    )
    r_p = desk_p.step()
    assert r_p["action"] == "HOLD"
    assert desk_p.state.position is not None
    assert desk_p.state.position.filled_qty == 650
    assert desk_p.state.position.lots == 10
    assert len(notif_p.messages) == 1
    assert "RECONCILE" in notif_p.messages[0]


def test_urgent_exit_retry_emits_deduplicated_error_alert(tmp_path: Path) -> None:
    s_path = tmp_path / "exit_retry_alert.json"
    store = JsonStateStore(s_path, enable_fallback=False)
    store.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                product="MIS",
            ),
        ).to_dict()
    )
    kite = StubKite()
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=164.0, ask=164.5, ltp=164.2)
    kite.net_positions = [
        {"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 650, "average_price": 185.0}
    ]
    om = StubOrderPort("LIVE", kite=kite)
    # 1st SL_HIT -> LIMIT rejected + MARKET escalation rejected
    # 2nd SL_HIT -> identical rejection (deduplicated)
    # 3rd SL_HIT -> different rejection message (alerts again)
    om.next_sell_behaviors.extend(
        [
            RuntimeError("margin rejected"),
            RuntimeError("margin rejected"),
            RuntimeError("margin rejected"),
            RuntimeError("margin rejected"),
            RuntimeError("exchange freeze error"),
            RuntimeError("exchange freeze error"),
        ]
    )
    notif = StubNotifier()
    desk = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(s_path)),
        kite=kite,
        order_manager=om,
        notifier=notif,
        state_store=store,
        now_fn=lambda: datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST),
    )

    r1 = desk.step()
    assert r1["action"] == "EXIT_RETRY"
    assert len(notif.messages) == 1
    assert "SL_HIT" in notif.messages[0] and "margin rejected" in notif.messages[0]

    r2 = desk.step()
    assert r2["action"] == "EXIT_RETRY"
    assert len(notif.messages) == 1  # deduplicated identical retry failure

    r3 = desk.step()
    assert r3["action"] == "EXIT_RETRY"
    assert len(notif.messages) == 2
    assert "exchange freeze error" in notif.messages[1]

    # Non-urgent TP_HIT EXIT_RETRY does NOT emit urgent error alert
    s_tp_path = tmp_path / "tp_retry_no_alert.json"
    store_tp = JsonStateStore(s_tp_path, enable_fallback=False)
    store_tp.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="LIVE",
            status="OPEN",
            triggered_date="2026-12-24",
            position=Long180Position(
                symbol="NFO:NIFTY26DEC24450CE",
                opt_type="CE",
                strike=24450.0,
                expiry="2026-12-24",
                lots=10,
                lot_size=65,
                tick_size=0.05,
                target_qty=650,
                filled_qty=650,
                entry_price=185.0,
                sl_price=165.0,
                tp_price=225.0,
                watch_price=175.0,
                trigger_price=185.0,
                product="MIS",
            ),
        ).to_dict()
    )
    kite_tp = StubKite()
    kite_tp.set_option_price("NFO:NIFTY26DEC24450CE", bid=226.0, ask=226.5, ltp=226.2)
    kite_tp.net_positions = [
        {"tradingsymbol": "NIFTY26DEC24450CE", "product": "MIS", "quantity": 650, "average_price": 185.0}
    ]
    om_tp = StubOrderPort("LIVE", kite=kite_tp)
    om_tp.next_sell_behaviors.append(RuntimeError("limit tick rejected"))
    notif_tp = StubNotifier()
    desk_tp = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="LIVE", product="MIS", state_file=str(s_tp_path)),
        kite=kite_tp,
        order_manager=om_tp,
        notifier=notif_tp,
        state_store=store_tp,
        now_fn=lambda: datetime(2026, 12, 24, 9, 34, 0, tzinfo=_IST),
    )
    r_tp = desk_tp.step()
    assert r_tp["action"] == "EXIT_RETRY"
    assert len(notif_tp.messages) == 0


def test_u3b_window_retry_open_dir_rolling_exit_and_breakeven_persistence(tmp_path: Path) -> None:
    # 1. Watch at 09:25 records open_spot=24500. At 09:30 CE breaks >180 while spot<=open -> NO_TRIGGER.
    #    At 09:33:05 spot rises > open -> ENTERED; alerts show rolling exit 09:48.
    #    At 09:36 bid hits +15 (200.0) -> HOLDS and persists sl_price=186.0 (BE+1).
    #    Simulate restart: reloads sl_price=186.0, drops to 185.5 -> exits SL_HIT cleanly.
    now_box = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    state_path = tmp_path / "u3b_state.json"
    cfg = Nifty180BuyerConfig(
        mode="PAPER",
        product="MIS",
        lots=10,
        entry_grace_seconds=300,
        spot_momentum_minutes=0,
        opp_decay_max_ratio=0.0,
        state_file=str(state_path),
    )
    kite = StubKite(expiry=date(2026, 12, 24), spot_ltp=24490.0, spot_open=24500.0)
    _seed_standard_0925_chain(kite)
    om = OrderManager(mode="PAPER", product="MIS")
    notif = StubNotifier()

    desk = Nifty180BuyerDesk(config=cfg, kite=kite, order_manager=om, notifier=notif, now_fn=lambda: now_box["dt"])
    assert desk.step()["status"] == "WATCHING"
    assert desk.state.open_spot == pytest.approx(24500.0)

    # 09:30:05: CE breaks 185 while spot=24495 <= open=24500 -> rejected (NO_TRIGGER), stays WATCHING
    now_box["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite.spot_ltp = 24495.0
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    r_wait = desk.step()
    assert r_wait["action"] == "NO_TRIGGER" and desk.state.status == "WATCHING"

    # 09:33:05: spot crosses 24515 > open=24500 -> ENTERED within 09:30-09:35 grace window!
    now_box["dt"] = datetime(2026, 12, 24, 9, 33, 5, tzinfo=_IST)
    kite.spot_ltp = 24515.0
    r_ent = desk.step()
    assert r_ent["action"] == "ENTERED" and desk.state.status == "OPEN"
    assert "09:48" in notif.messages[0]

    # 09:36:00: bid hits 200.0 (+15.0 pts) -> HOLD on same poll, locks SL to 186.0 and persists
    now_box["dt"] = datetime(2026, 12, 24, 9, 36, 0, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=200.0, ask=200.5, ltp=200.2)
    r_be = desk.step()
    assert r_be["action"] == "HOLD"
    assert desk.state.position is not None
    assert desk.state.position.sl_price == pytest.approx(186.0)
    assert desk.state.position.extra.get("be_locked") is True

    # Verify still holds at 09:45:00 (rolling 15m ends at 09:48:05) after restart from disk
    desk_restarted = Nifty180BuyerDesk(
        config=cfg, kite=kite, order_manager=om, notifier=notif, now_fn=lambda: now_box["dt"]
    )
    assert desk_restarted.state.position is not None
    assert desk_restarted.state.position.sl_price == pytest.approx(186.0)
    now_box["dt"] = datetime(2026, 12, 24, 9, 45, 0, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=192.0, ask=192.5, ltp=192.2)
    assert desk_restarted.step()["action"] == "HOLD"

    # Drop to locked BE stop (185.5 <= 186.0) -> immediate SL_HIT exit above cost
    now_box["dt"] = datetime(2026, 12, 24, 9, 46, 0, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=185.5, ask=186.0, ltp=185.8)
    r_sl = desk_restarted.step()
    assert r_sl["action"] == "EXITED" and r_sl["reason"] == "SL_HIT"
    assert desk_restarted.state.status == "COMPLETED"


def test_nifty_180_trigger_fetches_quote_once_and_logs_spread(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    state_file = tmp_path / "nifty_180_buyer_paper_state.json"
    st = Nifty180BuyerState(
        date="2025-01-06",
        mode="PAPER",
        status="WATCHING",
        spot_history={"2025-01-06T09:27:05+05:30": 24010.0},
        watch_ce=WatchCandidate(
            "CE", "NFO:NIFTY2510924000CE", 24000.0, "2025-01-09", 65, 0.05, 175.0, "2025-01-06T09:25:00+05:30"
        ),
    )
    store = JsonStateStore(state_file)
    store.save(st.to_dict())

    kite = MagicMock()
    kite.quote.return_value = {
        "NFO:NIFTY2510924000CE": {
            "last_price": 185.0,
            "oi": 100000,
            "depth": {"buy": [{"price": 184.0}], "sell": [{"price": 186.0}]},
        },
        "NSE:NIFTY 50": {"last_price": 24050.0, "ohlc": {"open": 24000.0}},
    }
    kite.ltp.return_value = {
        "NFO:NIFTY2510924000CE": {"last_price": 185.0},
        "NSE:NIFTY 50": {"last_price": 24050.0},
    }
    om = StubOrderPort(mode="PAPER")
    om.status_map["BUY_1"] = {
        "order_id": "BUY_1",
        "status": "COMPLETE",
        "filled_quantity": 65,
        "average_price": 186.5,
    }

    clock = [datetime(2025, 1, 6, 9, 30, 5, tzinfo=_IST)]
    desk = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", lots=1, ignore_holidays=True, telegram_enabled=False),
        kite=kite,
        order_manager=om,
        state_store=store,
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "trade_ledger.csv",
    )
    res = desk.step()
    assert res["action"] == "ENTERED"
    assert kite.quote.call_count == 1  # single fetch — no extra post-trigger round-trip
    assert desk.state.position is not None
    assert desk.state.position.extra["entry_bid"] == 184.0
    assert desk.state.position.extra["entry_ask"] == 186.0
    assert desk.state.position.extra["entry_spread_pct"] == pytest.approx(2.0 / 185.0, abs=1e-5)


def test_nifty_180_spoofed_entry_ask_and_spot_ltp_fallback_sanitized(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    state_file = tmp_path / "nifty_180_buyer_paper_state.json"
    st = Nifty180BuyerState(
        date="2025-01-06",
        mode="PAPER",
        status="WATCHING",
        open_spot=24000.0,
        spot_history={"2025-01-06T09:27:05+05:30": 24010.0},
        watch_ce=WatchCandidate(
            "CE", "NFO:NIFTY2510924000CE", 24000.0, "2025-01-09", 65, 0.05, 175.0, "2025-01-06T09:25:00+05:30"
        ),
    )
    store = JsonStateStore(state_file)
    store.save(st.to_dict())

    kite = MagicMock()
    # Spoofed ask (999.0 > 2*185.0) and missing NSE:NIFTY 50 in quote(), present in ltp()
    kite.quote.return_value = {
        "NFO:NIFTY2510924000CE": {
            "last_price": 185.0,
            "oi": 100000,
            "depth": {"buy": [{"price": 184.0}], "sell": [{"price": 999.0}]},
        },
    }
    kite.ltp.return_value = {
        "NFO:NIFTY2510924000CE": {"last_price": 185.0},
        "NSE:NIFTY 50": {"last_price": 24060.0},
    }
    om = StubOrderPort(mode="PAPER")

    def _fill_at_186(_sym: str, qty: int, _px: float, **_kw: Any) -> Dict[str, Any]:
        om.status_map["BUY_1"] = {"order_id": "BUY_1", "status": "COMPLETE", "filled_quantity": qty, "average_price": 186.0}
        return {"order_id": "BUY_1", "status": "SUBMITTED"}

    om.next_buy_behaviors.append(_fill_at_186)

    clock = [datetime(2025, 1, 6, 9, 30, 5, tzinfo=_IST)]
    diag_path = tmp_path / "stop_diagnostics.jsonl"
    desk = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", lots=1, ignore_holidays=True, telegram_enabled=False),
        kite=kite,
        order_manager=om,
        state_store=store,
        now_fn=lambda: clock[0],
        ledger_path=tmp_path / "trade_ledger.csv",
    )
    res_ent = desk.step()
    assert res_ent["action"] == "ENTERED"
    assert desk.state.position is not None
    assert desk.state.position.extra["entry_ask"] == 0.0
    assert desk.state.position.extra["entry_spot"] == 24060.0

    # Trigger SL exit at 09:31 and verify entry_slippage uses trigger_price (185.0) instead of spoofed 999.0
    clock[0] = datetime(2025, 1, 6, 9, 31, 5, tzinfo=_IST)
    kite.quote.return_value = {
        "NFO:NIFTY2510924000CE": {
            "last_price": 164.0,
            "depth": {"buy": [{"price": 164.0}], "sell": [{"price": 999.0}]},
        }
    }
    kite.ltp.return_value = {"NFO:NIFTY2510924000CE": {"last_price": 164.0}}
    res_exit = desk.step()
    assert res_exit["action"] == "EXITED"
    diag_rows = [json.loads(line) for line in diag_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(diag_rows) == 1
    assert diag_rows[0]["entry_ask"] == 0.0
    assert diag_rows[0]["entry_slippage"] == pytest.approx(1.0)


def test_u4_e2e_open_extension_block_and_stall_exit(tmp_path: Path) -> None:
    now_box = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    state_path = tmp_path / "u4_state.json"
    cfg = Nifty180BuyerConfig(
        mode="PAPER",
        product="MIS",
        lots=10,
        spot_momentum_minutes=0,
        opp_decay_max_ratio=0.0,
        state_file=str(state_path),
    )
    assert cfg.entry_grace_seconds == 300
    kite = StubKite(expiry=date(2026, 12, 24), spot_ltp=24480.0, spot_open=24450.0)
    _seed_standard_0925_chain(kite)
    om = OrderManager(mode="PAPER", product="MIS")
    notif = StubNotifier()

    desk = Nifty180BuyerDesk(
        config=cfg,
        kite=kite,
        order_manager=om,
        notifier=notif,
        now_fn=lambda: now_box["dt"],
        ledger_path=tmp_path / "trade_ledger.csv",
    )
    assert desk.step()["status"] == "WATCHING"

    # 09:30:05 -> spot overextended >0.30% (+90 pts on 24450 = 0.368%) -> blocked cleanly
    now_box["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite.spot_ltp = 24540.0
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    r_ext = desk.step()
    assert r_ext["action"] == "NO_TRIGGER" and desk.state.status == "WATCHING"

    # 09:33:05 -> spot pulls back within 0.30% (+50 pts = 0.204%) inside 5m (300s) grace -> enters CE
    now_box["dt"] = datetime(2026, 12, 24, 9, 33, 5, tzinfo=_IST)
    kite.spot_ltp = 24500.0
    r_ent = desk.step()
    assert r_ent["action"] == "ENTERED" and desk.state.status == "OPEN"

    # 09:41:05 (8m elapsed) -> option bid 178 < entry 185 -> STALL_EXIT fires & records ledger
    now_box["dt"] = datetime(2026, 12, 24, 9, 41, 5, tzinfo=_IST)
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=178.0, ask=178.5, ltp=178.2)
    r_st = desk.step()
    assert r_st["action"] == "EXITED" and r_st["reason"] == "STALL_EXIT"
    assert desk.state.status == "COMPLETED"
    assert any("STALL_EXIT" in m for m in notif.messages)
    with (tmp_path / "trade_ledger.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and rows[0]["exit_reason"] == "STALL_EXIT"


def test_u4m_spot_3m_sampling_historical_backfill_and_opp_decay_e2e(tmp_path: Path) -> None:
    # 1. Warm daemon: 09:25 watch + 09:27/09:28/09:29 polls populate spot_history (throttled per 15s).
    #    09:30:05 blocks when spot <= 09:27 spot; 09:31:05 blocks when PE > 0.97*watch; 09:32:05 enters cleanly.
    now_box = {"dt": datetime(2026, 12, 24, 9, 25, 2, tzinfo=_IST)}
    cfg = Nifty180BuyerConfig(mode="PAPER", product="MIS", lots=2, state_file=str(tmp_path / "u4m_warm.json"))
    kite = StubKite(expiry=date(2026, 12, 24), spot_ltp=24480.0, spot_open=24450.0)
    _seed_standard_0925_chain(kite)
    om = OrderManager(mode="PAPER", product="MIS")
    notif = StubNotifier()
    desk = Nifty180BuyerDesk(
        config=cfg, kite=kite, order_manager=om, notifier=notif, now_fn=lambda: now_box["dt"]
    )

    assert desk.step()["status"] == "WATCHING"
    assert "2026-12-24T09:25:02+05:30" in desk.state.spot_history

    # 09:27:05 & 09:27:10: sample recorded at 09:27:05, throttled at 09:27:10
    now_box["dt"] = datetime(2026, 12, 24, 9, 27, 5, tzinfo=_IST)
    kite.spot_ltp = 24505.0
    assert desk.step()["action"] == "WAIT_ENTRY_TIME"
    now_box["dt"] = datetime(2026, 12, 24, 9, 27, 10, tzinfo=_IST)
    ltp_before = kite.ltp_calls
    assert desk.step()["action"] == "WAIT_ENTRY_TIME"
    assert kite.ltp_calls == ltp_before

    now_box["dt"] = datetime(2026, 12, 24, 9, 28, 5, tzinfo=_IST)
    kite.spot_ltp = 24502.0
    assert desk.step()["action"] == "WAIT_ENTRY_TIME"

    now_box["dt"] = datetime(2026, 12, 24, 9, 29, 5, tzinfo=_IST)
    kite.spot_ltp = 24495.0
    assert desk.step()["action"] == "WAIT_ENTRY_TIME"

    # 09:30:05 -> CE breaks 185 & PE dropped to 170 (<= 176*0.97=170.72), spot=24500 > open=24450, BUT spot <= 09:27:05 (24505)! Blocked!
    now_box["dt"] = datetime(2026, 12, 24, 9, 30, 5, tzinfo=_IST)
    kite.spot_ltp = 24500.0
    kite.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    kite.set_option_price("NFO:NIFTY26DEC24500PE", bid=169.5, ask=170.0, ltp=169.8)
    r_mom_blk = desk.step()
    assert r_mom_blk["action"] == "NO_TRIGGER" and "3m_ref" in r_mom_blk["reason"]

    # 09:31:05 -> spot 24508 > 09:28:05 (24502), BUT PE spiked back to 174 (> 170.72)! Blocked!
    now_box["dt"] = datetime(2026, 12, 24, 9, 31, 5, tzinfo=_IST)
    kite.spot_ltp = 24508.0
    kite.set_option_price("NFO:NIFTY26DEC24500PE", bid=173.5, ask=174.0, ltp=173.8)
    r_opp_blk = desk.step()
    assert r_opp_blk["action"] == "NO_TRIGGER" and "opp PE" in r_opp_blk["reason"]

    # 09:32:05 -> spot 24510 > 09:29:05 (24495) AND PE decayed to 170.0 <= 170.72 -> ENTERS!
    now_box["dt"] = datetime(2026, 12, 24, 9, 32, 5, tzinfo=_IST)
    kite.spot_ltp = 24510.0
    kite.set_option_price("NFO:NIFTY26DEC24500PE", bid=169.5, ask=170.0, ltp=169.8)
    r_ent = desk.step()
    assert r_ent["action"] == "ENTERED"
    assert desk.state.position is not None
    assert desk.state.position.extra["spot_3m_ref"] == pytest.approx(24495.0)
    assert desk.state.position.extra["opp_watch_price"] == pytest.approx(176.0)
    assert desk.state.position.extra["opp_trigger_price"] == pytest.approx(170.0)

    # 2. Cold restart at 09:30:10 with empty spot_history -> backfills completed 1m bars, skips in-progress 09:30 bar
    cold_path = tmp_path / "u4m_cold.json"
    store_cold = JsonStateStore(cold_path, enable_fallback=False)
    store_cold.save(
        Nifty180BuyerState(
            date="2026-12-24",
            mode="PAPER",
            status="WATCHING",
            open_spot=24450.0,
            watch_ce=WatchCandidate("CE", "NFO:NIFTY26DEC24450CE", 24450.0, "2026-12-24", 65, 0.05, 175.0, "2026-12-24T09:25:01"),
            watch_pe=WatchCandidate("PE", "NFO:NIFTY26DEC24500PE", 24500.0, "2026-12-24", 65, 0.05, 176.0, "2026-12-24T09:25:01"),
        ).to_dict()
    )

    class ColdHistKite(StubKite):
        def historical_data(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
            return [
                {"date": datetime(2026, 12, 24, 9, 27, 0, tzinfo=_IST), "open": 24475.0, "close": 24480.0},
                {"date": datetime(2026, 12, 24, 9, 30, 0, tzinfo=_IST), "open": 24999.0, "close": 24999.0},  # incomplete -> ignored!
            ]

    kite_cold = ColdHistKite(spot_ltp=24505.0, spot_open=24450.0)
    kite_cold.set_option_price("NFO:NIFTY26DEC24450CE", bid=184.5, ask=185.0, ltp=184.8)
    kite_cold.set_option_price("NFO:NIFTY26DEC24500PE", bid=169.5, ask=170.0, ltp=169.8)
    desk_cold = Nifty180BuyerDesk(
        config=Nifty180BuyerConfig(mode="PAPER", lots=2, state_file=str(cold_path)),
        kite=kite_cold,
        order_manager=OrderManager(mode="PAPER", product="MIS"),
        state_store=store_cold,
        now_fn=lambda: datetime(2026, 12, 24, 9, 30, 10, tzinfo=_IST),
    )
    r_cold = desk_cold.step()
    assert r_cold["action"] == "ENTERED"
    assert desk_cold.state.position is not None
    assert desk_cold.state.position.extra["spot_3m_ref"] == pytest.approx(24475.0)
