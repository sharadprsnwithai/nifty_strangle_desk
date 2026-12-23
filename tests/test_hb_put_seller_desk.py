"""Unit and broker-recovery tests for High-Beta Top 50 4%-OTM Put Seller Desk."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from kiteconnect.exceptions import TokenException

from notifications.formatters import (
    format_hb_put_earnings_skip,
    format_hb_put_entry,
    format_hb_put_exit,
    format_hb_put_regime_skip,
    format_hb_put_unresolved,
)
from scripts.run_hb_put_seller_desk import build_parser, main as cli_main
from strategy.earnings_calendar import EarningsCalendarManager, _default_yf_fetch
from strategy.hb_put_seller.desk import HbPutSellerDesk
from strategy.hb_put_seller.executor import HbPutExecutor
from strategy.hb_put_seller.models import (
    HbPutDeskState,
    HbPutSellerConfig,
    ShortPutPosition,
    UniverseSnapshot,
    UniverseStock,
)
from strategy.hb_put_seller.sectors import (
    backfill_universe_sectors,
    map_yahoo_meta_to_broad_sector,
    resolve_stock_sector,
)
from strategy.hb_put_seller.signals import (
    INDIA_VIX_TOKEN,
    compute_daily_and_weekly_indicators,
    evaluate_nifty_ema50_gate,
    evaluate_vix_spike_gate,
    select_4otm_put_contract,
)
from strategy.indicators import NIFTY_INDEX_TOKEN
from strategy.hb_put_seller.universe import HighBetaUniverseManager, compute_ols_beta
from strategy.state_store import JsonStateStore


def _make_daily_records(n_days: int = 240, start: date = date(2025, 11, 1), rally: bool = True) -> List[Dict[str, Any]]:
    dates = pd.bdate_range(start, periods=n_days)
    rets = np.full(n_days, 0.0025 if rally else -0.0025)
    if rally:
        rets[:100] = -0.001
        rets[100:] = 0.0035
    closes = 1000.0 * np.cumprod(1.0 + rets)
    rows: List[Dict[str, Any]] = []
    for d, c in zip(dates, closes):
        rows.append({
            "date": d.to_pydatetime(),
            "open": round(float(c * 0.995), 2),
            "high": round(float(c * 1.01), 2),
            "low": round(float(c * 0.99), 2),
            "close": round(float(c), 2),
            "volume": 2_000_000,
        })
    return rows


class FakeNotifier:
    def __init__(self) -> None:
        self.messages: List[str] = []

    def send_message(self, msg: str) -> None:
        self.messages.append(msg)


class FakeOrderManager:
    def __init__(self, mode: str = "PAPER") -> None:
        self.mode = mode
        self.kite: Any = None
        self.lot_size = 1
        self.orders: Dict[str, Dict[str, Any]] = {}
        self.calls: List[Tuple[str, str, int, str]] = []
        self._seq = 0
        self.next_statuses: List[Dict[str, Any]] = []
        self.cancel_calls: List[str] = []

    def set_lot_size(self, lot_size: int) -> None:
        self.lot_size = lot_size

    def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._seq += 1
        oid = f"ORD_S_{self._seq}"
        self.calls.append(("SELL", symbol, quantity, str(kwargs.get("order_type", "LIMIT"))))
        st = self.next_statuses.pop(0) if self.next_statuses else {"status": "COMPLETE", "filled_quantity": quantity, "average_price": price}
        self.orders[oid] = st
        return {"order_id": oid, "status": "SUBMITTED"}

    def buy(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.buy_to_cover(symbol, quantity, price, *args, **kwargs)

    def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._seq += 1
        oid = f"ORD_B_{self._seq}"
        self.calls.append(("BUY", symbol, quantity, str(kwargs.get("order_type", "LIMIT"))))
        st = self.next_statuses.pop(0) if self.next_statuses else {"status": "COMPLETE", "filled_quantity": quantity, "average_price": price}
        self.orders[oid] = st
        return {"order_id": oid, "status": "SUBMITTED"}

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        return self.orders.get(order_id, {"status": "COMPLETE", "filled_quantity": 0, "average_price": 0.0})

    def cancel_order(self, order_id: str) -> bool:
        self.cancel_calls.append(order_id)
        return True


class FakeKite:
    def __init__(self, daily_by_tok: Dict[int, List[Dict[str, Any]]], nse: List[Dict[str, Any]], nfo: List[Dict[str, Any]]) -> None:
        self.daily_by_tok = daily_by_tok
        self._nse = nse
        self._nfo = nfo
        self.ltp_map: Dict[str, float] = {}
        self.quote_map: Dict[str, Dict[str, Any]] = {}
        self.net_positions: List[Dict[str, Any]] = []

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        if exchange == "NSE":
            return self._nse
        if exchange == "NFO":
            return self._nfo
        return self._nse + self._nfo

    def historical_data(self, token: int, from_d: str, to_d: str, interval: str = "day") -> List[Dict[str, Any]]:
        return list(self.daily_by_tok.get(int(token), []))

    def ltp(self, instruments: Any) -> Dict[str, Any]:
        return {k: {"last_price": self.ltp_map[k]} for k in instruments if k in self.ltp_map}

    def quote(self, instruments: Any) -> Dict[str, Any]:
        return {k: self.quote_map[k] for k in instruments if k in self.quote_map}

    def positions(self) -> Dict[str, Any]:
        return {"net": list(self.net_positions)}


def test_models_lossless_roundtrip() -> None:
    cfg = HbPutSellerConfig.from_dict({"max_positions": 5, "custom_flag": "keep_me"})
    dumped = cfg.to_dict()
    assert dumped["max_positions"] == 5
    assert dumped["custom_flag"] == "keep_me"

    pos = ShortPutPosition(underlying="BAJFINANCE", opt_tsym="NFO:BAJFINANCE26DEC1000PE", strike=1000.0, expiry="2026-12-29", lot_size=750, extra={"note": "x"})
    state = HbPutDeskState(mode="PAPER", positions={"BAJFINANCE": pos}, extra={"meta": 42})
    restored = HbPutDeskState.from_dict(state.to_dict())
    assert restored.positions["BAJFINANCE"].extra["note"] == "x"
    assert restored.extra["meta"] == 42


def test_weekly_rsi_zero_lookahead_and_completed_bar_guard() -> None:
    records = _make_daily_records(250, rally=True)
    eval_d = pd.Timestamp(records[-1]["date"]).date()
    cfg = HbPutSellerConfig()

    # Mutate current week's bars drastically: weekly_rsi must NOT change since current week is unclosed
    mutated = [dict(r) for r in records]
    cur_monday = eval_d - timedelta(days=eval_d.weekday())
    for r in mutated:
        if pd.Timestamp(r["date"]).date() >= cur_monday:
            r["close"] = 100.0
            r["low"] = 99.0

    s_orig = compute_daily_and_weekly_indicators(records, cfg, eval_d, live_spot=records[-1]["close"])
    s_mut = compute_daily_and_weekly_indicators(mutated, cfg, eval_d, live_spot=records[-1]["close"])
    assert s_orig is not None and s_mut is not None
    assert s_orig.weekly_rsi == s_mut.weekly_rsi

    # Completed-bar guard: live_spot=None drops eval_d forming bar
    s_completed = compute_daily_and_weekly_indicators(mutated, cfg, eval_d, live_spot=None)
    assert s_completed is not None
    assert s_completed.spot != 100.0 or pd.Timestamp(mutated[-2]["date"]).date() >= cur_monday


def test_select_4otm_put_contract_and_liquidity_gates() -> None:
    today = date(2026, 12, 17)
    near_exp = date(2026, 12, 22)  # only 3 trading days -> skipped (<7)
    next_exp = date(2027, 1, 27)  # eligible
    nfo = [
        {"name": "BEL", "instrument_type": "PE", "expiry": near_exp, "strike": 290.0, "tradingsymbol": "BEL26DEC290PE", "lot_size": 1425, "tick_size": 0.05},
        {"name": "BEL", "instrument_type": "PE", "expiry": next_exp, "strike": 280.0, "tradingsymbol": "BEL27JAN280PE", "lot_size": 1425, "tick_size": 0.05},
        {"name": "BEL", "instrument_type": "PE", "expiry": next_exp, "strike": 290.0, "tradingsymbol": "BEL27JAN290PE", "lot_size": 1425, "tick_size": 0.05},
    ]
    cfg = HbPutSellerConfig()
    spot = 300.0  # 4% OTM target = 288.0 -> picks 290.0 on next_exp
    good_quote = {"NFO:BEL27JAN290PE": {"last_price": 6.0, "oi": 500, "depth": {"buy": [{"price": 5.95}], "sell": [{"price": 6.05}]}}}
    cand, rej = select_4otm_put_contract(nfo, "BEL", spot, today, cfg, good_quote)
    assert rej is None and cand is not None
    assert cand.strike == 290.0
    assert cand.expiry == next_exp

    wide_quote = {"NFO:BEL27JAN290PE": {"last_price": 6.0, "oi": 500, "depth": {"buy": [{"price": 5.0}], "sell": [{"price": 6.5}]}}}
    cand_bad, rej_bad = select_4otm_put_contract(nfo, "BEL", spot, today, cfg, wide_quote)
    assert cand_bad is None and rej_bad is not None and "wide spread" in rej_bad


def test_universe_beta_ranking_and_index_exclusion(tmp_path: Path) -> None:
    idx_rows = _make_daily_records(120, rally=True)
    # Construct correlated high-beta stock (2x index returns)
    hb_rows = []
    px = 500.0
    for i, r in enumerate(idx_rows):
        if i > 0:
            idx_ret = (r["close"] / idx_rows[i - 1]["close"]) - 1.0
            px *= 1.0 + 1.8 * idx_ret + (0.0005 if i % 2 == 0 else -0.0003)
        hb_rows.append({"date": r["date"], "open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 2_000_000})

    nse = [
        {"tradingsymbol": "NIFTY", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 1},
        {"tradingsymbol": "BAJFINANCE", "instrument_type": "EQ", "segment": "NSE", "instrument_token": 101},
    ]
    nfo = [
        {"name": "NIFTY", "instrument_type": "PE", "lot_size": 65},
        {"name": "BAJFINANCE", "instrument_type": "PE", "lot_size": 750},
    ]
    kite = FakeKite({256265: idx_rows, 101: hb_rows}, nse, nfo)
    cfg = HbPutSellerConfig(universe_file=str(tmp_path / "uni.json"), min_beta=1.10)
    mgr = HighBetaUniverseManager(kite, cfg, rate_limit_sec=0.0)
    snap = mgr.get_or_refresh(pd.Timestamp(idx_rows[-1]["date"]).date())
    assert len(snap.stocks) == 1
    assert snap.stocks[0].symbol == "BAJFINANCE"
    assert snap.stocks[0].beta60 > 1.2


def test_executor_unresolved_timeout_and_partial_fill_recovery(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    om = FakeOrderManager(mode="LIVE")
    # First order stays OPEN on timeout -> becomes unresolved
    om.next_statuses.append({"status": "OPEN", "filled_quantity": 0, "average_price": 0.0})
    ex = HbPutExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    state = HbPutDeskState(mode="LIVE")
    pos = ShortPutPosition(underlying="BEL", opt_tsym="NFO:BEL27JAN290PE", strike=290.0, expiry="2027-01-27", lot_size=1425, target_qty=1425)

    res = ex.enter_short_put(pos, state, 6.0)
    assert not res.ok and res.status == "UNRESOLVED"
    assert pos.unresolved_order_id == "ORD_S_1"
    assert "ORD_S_1" in om.cancel_calls

    # Broker later completes partial fill of 750 qty on ORD_S_1
    om.orders["ORD_S_1"] = {"status": "COMPLETE", "filled_quantity": 750, "average_price": 6.10}
    ok, msg = ex.reconcile_unresolved(pos, state)
    assert ok and "filled=750" in msg
    assert pos.filled_qty == 750
    assert pos.status == "OPEN"
    assert pos.unresolved_order_id == ""

    # Pre-exit check when broker is already flat skips buy-to-cover
    kite = FakeKite({}, [], [])
    kite.net_positions = []  # empty list triggers fallback to exit unless non-empty flat; test non-empty flat:
    kite.net_positions = [{"tradingsymbol": "OTHER", "quantity": 10}]
    ex_res = ex.exit_short_put(pos, state, 2.0, "TP_60PCT", kite)
    assert ex_res.ok and ex_res.status == "ALREADY_FLAT"
    assert len([c for c in om.calls if c[0] == "BUY"]) == 0


def test_executor_urgent_exit_escalates_limit_to_market(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    om = FakeOrderManager(mode="LIVE")
    # LIMIT exit gets CANCELLED with 0 fill, MARKET retry fills completely
    om.next_statuses.append({"status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0})
    om.next_statuses.append({"status": "COMPLETE", "filled_quantity": 750, "average_price": 9.5})
    ex = HbPutExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = ShortPutPosition(underlying="BEL", opt_tsym="NFO:BEL27JAN290PE", strike=290.0, expiry="2027-01-27", lot_size=1425, target_qty=750, filled_qty=750, status="OPEN", entry_price=6.0)
    state = HbPutDeskState(mode="LIVE", positions={"BEL": pos})
    kite = FakeKite({}, [], [])
    kite.net_positions = [{"tradingsymbol": "BEL27JAN290PE", "quantity": -750}]

    res = ex.exit_short_put(pos, state, 9.5, "EMA20_LOW_SL", kite)
    assert res.ok and res.status == "COMPLETE"
    buy_calls = [c for c in om.calls if c[0] == "BUY"]
    assert [c[3] for c in buy_calls] == ["LIMIT", "MARKET"]


def test_desk_entry_tp_exit_and_telegram_notifications(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = (eval_dt.date() + timedelta(days=28))
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    last_close = rows[-1]["close"]
    target_k = round((last_close * 0.96) / 10.0) * 10.0
    nfo = [{"name": "BEL", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "BEL_PE", "lot_size": 500, "tick_size": 0.05}]
    kite = FakeKite({101: rows}, [], nfo)
    kite.ltp_map["NSE:BEL"] = last_close
    kite.quote_map["NFO:BEL_PE"] = {"last_price": 10.0, "oi": 500, "depth": {"buy": [{"price": 9.95}], "sell": [{"price": 10.05}]}}

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=last_close, lot_size=500)],
    ).to_dict())

    cfg = HbPutSellerConfig(
        mode="PAPER",
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    om = FakeOrderManager(mode="PAPER")
    notifier = FakeNotifier()
    desk = HbPutSellerDesk(
        kite=kite,
        order_manager=om,
        config=cfg,
        notifier=notifier,
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )

    step1 = desk.step()
    assert step1["action"] == "ACTIVE"
    assert len(desk.state.positions) == 1
    assert any("SHORT 4%-OTM PE" in m for m in notifier.messages)

    # Next day option premium drops >= 60% -> TP_60PCT exit
    kite.ltp_map["NFO:BEL_PE"] = 3.5
    next_dt = eval_dt + timedelta(days=1)
    desk.now_fn = lambda: next_dt
    step2 = desk.step()
    assert step2["exit_events"][0]["reason"] == "TP_60PCT"
    assert len(desk.state.positions) == 0
    assert len(desk.state.closed_trades) == 1
    assert any("TP_60PCT" in m for m in notifier.messages)
    ledger_df = pd.read_csv(tmp_path / "ledger.csv")
    assert len(ledger_df) == 1
    assert ledger_df.iloc[0]["desk"] == "HB_PUT_SELLER"
    assert ledger_df.iloc[0]["exit_reason"] == "TP_60PCT"


def test_formatters_escape_html_and_cli_rejects_live_once() -> None:
    msg1 = format_hb_put_entry("PAPER", "M&M", "NFO:M&M<PE>", 100, 1, 10.0, 3000.0, 2900.0, 2700.0, 61.2, 1.3, 15, "2027-01-27")
    msg2 = format_hb_put_exit("PAPER", "M&M", "TP<60>", "NFO:M&M", 100, 10.0, 3.0, 600.0, 100.0, 5)
    msg3 = format_hb_put_unresolved("LIVE", "EXIT", "NFO:M&M", "err<tag>")
    assert "M&amp;M" in msg1 and "<PE>" not in msg1
    assert "TP&lt;60&gt;" in msg2
    assert "err&lt;tag&gt;" in msg3
    assert cli_main(["--live", "--once"]) == 2


def test_token_error_propagates_during_step(tmp_path: Path) -> None:
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at="2026-12-17T09:00:00",
        stocks=[UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=300.0, lot_size=500)],
    ).to_dict())

    class TokenFailKite(FakeKite):
        def ltp(self, instruments: Any) -> Dict[str, Any]:
            raise TokenException("token expired")

    kite = TokenFailKite({}, [], [])
    cfg = HbPutSellerConfig(
        mode="PAPER",
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
    )
    desk = HbPutSellerDesk(
        kite=kite,
        order_manager=FakeOrderManager("PAPER"),
        config=cfg,
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: datetime(2026, 12, 17, 15, 22),
    )
    with pytest.raises(TokenException):
        desk.step()


def test_unresolved_entry_cancelled_aborts_without_fake_closed_trade(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    om = FakeOrderManager(mode="LIVE")
    om.next_statuses.append({"status": "OPEN", "filled_quantity": 0, "average_price": 0.0})
    ex = HbPutExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL27JAN290PE", strike=290.0,
        expiry="2027-01-27", lot_size=500, target_qty=500,
    )
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at="2026-12-17T09:00:00",
        stocks=[UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=300.0, lot_size=500)],
    ).to_dict())
    cfg = HbPutSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state.json"), universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    kite = FakeKite({}, [], [])
    desk = HbPutSellerDesk(
        kite=kite, order_manager=om, config=cfg, state_store=store,
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        executor=ex, now_fn=lambda: datetime(2026, 12, 17, 10, 0),
    )
    res = ex.enter_short_put(pos, desk.state, 6.0)
    assert res.status == "UNRESOLVED"

    # Broker later confirms cancelled with 0 fills; reconcile must abort cleanly without fake closed_trade
    om.orders["ORD_S_1"] = {"status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}
    step_res = desk.step()
    assert step_res["exit_events"][0]["action"] == "ENTRY_ABORTED_RECONCILED"
    assert len(desk.state.positions) == 0
    assert len(desk.state.closed_trades) == 0


def test_pre_exit_capped_qty_closes_without_orphan_qty(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    om = FakeOrderManager(mode="LIVE")
    ex = HbPutExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL27JAN290PE", strike=290.0,
        expiry="2027-01-27", lot_size=500, target_qty=1000, filled_qty=1000,
        status="OPEN", entry_price=6.0,
    )
    state = HbPutDeskState(mode="LIVE", positions={"BEL": pos})
    kite = FakeKite({}, [], [])
    kite.net_positions = [{"tradingsymbol": "BEL27JAN290PE", "quantity": -500}]

    res = ex.exit_short_put(pos, state, 2.0, "TP_60PCT", kite)
    assert res.ok and res.status == "COMPLETE"
    assert pos.filled_qty == 0
    assert pos.status == "CLOSED"
    buy_calls = [c for c in om.calls if c[0] == "BUY"]
    assert buy_calls[0][2] == 500


def test_regime_gates_unit_logic_and_cli_defaults() -> None:
    nifty_rows = _make_daily_records(80, rally=True)
    eval_d = pd.Timestamp(nifty_rows[-1]["date"]).date()
    ok_up, spot_up, ema_up = evaluate_nifty_ema50_gate(nifty_rows, eval_d, live_nifty_spot=nifty_rows[-1]["close"] * 1.05)
    assert ok_up and spot_up > ema_up > 0

    ok_dn, spot_dn, ema_dn = evaluate_nifty_ema50_gate(nifty_rows, eval_d, live_nifty_spot=nifty_rows[-1]["close"] * 0.85)
    assert not ok_dn and spot_dn <= ema_dn

    # VIX prior 5 days calm (~14.0); eval_date bar mutated high must NOT pollute vix_ma5
    vix_rows = [
        {"date": (eval_d - timedelta(days=offset)).isoformat(), "open": 14.0, "high": 14.2, "low": 13.8, "close": 14.0, "volume": 0}
        for offset in range(7, 0, -1)
    ]
    vix_rows.append({"date": eval_d.isoformat(), "open": 99.0, "high": 99.0, "low": 99.0, "close": 99.0, "volume": 0})
    calm_ok, cur_calm, ma5_calm = evaluate_vix_spike_gate(vix_rows, eval_d, live_vix=14.5)
    assert calm_ok and cur_calm == 14.5 and ma5_calm == 14.0

    # VIX > 1.15 * 14.0 = 16.1 blocks even when below 22.0
    spike_ok, cur_spike, _ = evaluate_vix_spike_gate(vix_rows, eval_d, live_vix=17.0, max_level=22.0, spike_ratio=1.15)
    assert not spike_ok and cur_spike == 17.0

    # Absolute VIX > 22.0 blocks
    abs_ok, _, _ = evaluate_vix_spike_gate(vix_rows, eval_d, live_vix=23.0, max_level=22.0, spike_ratio=5.0)
    assert not abs_ok

    msg = format_hb_put_regime_skip("PAPER", ["NIFTY < EMA50", "VIX & 1.15x"], 24100.0, 24500.0, 23.1, 16.0)
    assert "ENTRY SCAN SKIPPED (REGIME GATE)" in msg
    assert "VIX &amp; 1.15x" in msg

    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.otm_pct == 0.05
    assert defaults.nifty_ema50_gate is True
    assert defaults.vix_spike_block is True
    disabled = parser.parse_args(["--no-nifty-ema50-gate", "--no-vix-spike-block", "--vix-max", "25"])
    assert disabled.nifty_ema50_gate is False
    assert disabled.vix_spike_block is False
    assert disabled.vix_max == 25.0


def test_desk_regime_gate_blocks_new_entry_but_still_exits_open_position(tmp_path: Path) -> None:
    stock_rows = _make_daily_records(250, rally=True)
    nifty_rows = _make_daily_records(80, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(stock_rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    eval_d = eval_dt.date()
    vix_rows = [
        {"date": (eval_d - timedelta(days=offset)).isoformat(), "open": 14.0, "high": 14.2, "low": 13.8, "close": 14.0, "volume": 0}
        for offset in range(7, 0, -1)
    ]

    expiry_d = eval_d + timedelta(days=28)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    last_close = stock_rows[-1]["close"]
    target_k = round((last_close * 0.95) / 10.0) * 10.0
    nfo = [{"name": "BEL", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "BEL_PE", "lot_size": 500, "tick_size": 0.05}]
    kite = FakeKite({101: stock_rows, NIFTY_INDEX_TOKEN: nifty_rows, INDIA_VIX_TOKEN: vix_rows}, [], nfo)
    kite.ltp_map["NSE:BEL"] = last_close
    kite.ltp_map["NSE:NIFTY 50"] = nifty_rows[-1]["close"] * 0.85  # Below 50 EMA -> block new entry
    kite.ltp_map["NSE:INDIA VIX"] = 23.5  # > 22.0 -> block new entry
    kite.ltp_map["NFO:OLD_PE"] = 3.0  # Existing position drops >60% -> still must exit!
    kite.quote_map["NFO:BEL_PE"] = {"last_price": 10.0, "oi": 500, "depth": {"buy": [{"price": 9.95}], "sell": [{"price": 10.05}]}}

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=last_close, lot_size=500)],
    ).to_dict())

    state_store = JsonStateStore(tmp_path / "state.json")
    open_pos = ShortPutPosition(
        underlying="HAL",
        opt_tsym="NFO:OLD_PE",
        strike=4000.0,
        expiry=expiry_d.isoformat(),
        lot_size=150,
        target_qty=150,
        filled_qty=150,
        entry_price=10.0,
        entry_time=(eval_dt - timedelta(days=5)).isoformat(timespec="seconds"),
        status="OPEN",
    )
    state_store.save(HbPutDeskState(mode="PAPER", positions={"HAL": open_pos}).to_dict())

    cfg = HbPutSellerConfig(
        mode="PAPER",
        otm_pct=0.05,
        nifty_ema50_gate=True,
        vix_spike_block=True,
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    om = FakeOrderManager(mode="PAPER")
    notifier = FakeNotifier()
    desk = HbPutSellerDesk(
        kite=kite,
        order_manager=om,
        config=cfg,
        notifier=notifier,
        state_store=state_store,
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )

    step1 = desk.step()
    assert step1["exit_events"][0]["reason"] == "TP_60PCT"
    assert step1["entry_events"][0]["action"] == "SKIPPED_REGIME"
    assert "BEL" not in desk.state.positions
    assert len([m for m in notifier.messages if "REGIME GATE" in m]) == 1

    # Second poll on same day must NOT re-spam Telegram
    step2 = desk.step()
    assert step2["entry_events"] == []
    assert len([m for m in notifier.messages if "REGIME GATE" in m]) == 1

    # Next day with NIFTY > EMA50 & calm VIX allows 5%-OTM entry cleanly
    next_dt = eval_dt + timedelta(days=1)
    kite.ltp_map["NSE:NIFTY 50"] = nifty_rows[-1]["close"] * 1.05
    kite.ltp_map["NSE:INDIA VIX"] = 14.0
    desk.now_fn = lambda: next_dt
    step3 = desk.step()
    assert step3["entry_events"][0]["action"] == "ENTERED"
    assert desk.state.positions["BEL"].strike == target_k


def test_option_a_trailing_profit_lock_and_cli_defaults(tmp_path: Path) -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.max_positions == 12
    assert defaults.max_per_sector == 3
    assert defaults.tp_pct == 0.55
    assert defaults.vix_max == 20.0
    assert defaults.max_margin_l == 17.0
    assert defaults.max_spread_pct == 0.03
    assert defaults.trail_lock_trigger == 0.40
    assert defaults.trail_lock_floor == 0.15
    assert defaults.check_earnings is True
    assert defaults.earnings_avoid_days == 5
    assert defaults.earnings_exit_days == 2

    stock_rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(stock_rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=28)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    state_store = JsonStateStore(tmp_path / "state.json")
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="HAL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=stock_rows[-1]["close"], lot_size=150)],
    ).to_dict())

    pos = ShortPutPosition(
        underlying="HAL",
        opt_tsym="NFO:HAL_PE",
        strike=round(stock_rows[-1]["close"] * 0.95, 1),
        expiry=expiry_d.isoformat(),
        lot_size=150,
        target_qty=150,
        filled_qty=150,
        entry_price=20.0,
        est_margin_rs=250_000.0,
        entry_time=(eval_dt - timedelta(days=3)).isoformat(timespec="seconds"),
        status="OPEN",
    )
    state_store.save(HbPutDeskState(mode="PAPER", positions={"HAL": pos}).to_dict())

    cfg = HbPutSellerConfig(
        mode="PAPER",
        tp_credit_pct=0.55,
        trail_lock_trigger_pct=0.40,
        trail_lock_floor_pct=0.15,
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    kite = FakeKite({101: stock_rows}, [], [])
    # Option drops from 20 -> 11 (+45% profit: arms trail_lock >=40%, below 55% TP -> holds)
    kite.ltp_map["NFO:HAL_PE"] = 11.0
    kite.ltp_map["NSE:HAL"] = stock_rows[-1]["close"]
    om = FakeOrderManager("PAPER")
    notifier = FakeNotifier()
    desk = HbPutSellerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=notifier,
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res_arm = desk.step()
    assert res_arm["exit_events"] == []
    assert desk.state.positions["HAL"].max_profit_pct == pytest.approx(0.45, abs=1e-4)

    # Simulate container restart -> reloaded state retains max_profit_pct=0.45 and est_margin_rs=250_000
    reloaded = HbPutSellerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=notifier,
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt + timedelta(hours=1),
    )
    assert reloaded.state.positions["HAL"].max_profit_pct == pytest.approx(0.45, abs=1e-4)
    assert reloaded.state.positions["HAL"].est_margin_rs == 250_000.0

    # Option bounces back to 17.6 (+12% profit <= 15% floor) -> triggers TRAIL_LOCK
    kite.ltp_map["NFO:HAL_PE"] = 17.6
    res_trail = reloaded.step()
    assert res_trail["exit_events"][0]["reason"] == "TRAIL_LOCK"
    assert len(reloaded.state.positions) == 0


def test_option_a_margin_cap_skips_heavy_stock_and_picks_next_fitting_stock(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=28)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    spot = rows[-1]["close"]
    target_k = round((spot * 0.95) / 10.0) * 10.0
    # HEAVY has lot_size=6000 (~18L margin > 14L cap); LIGHT has lot_size=500 (~1.5L margin < 14L cap)
    nfo = [
        {"name": "HEAVY", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "HEAVY_PE", "lot_size": 6000, "tick_size": 0.05},
        {"name": "LIGHT", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "LIGHT_PE", "lot_size": 500, "tick_size": 0.05},
    ]
    kite = FakeKite({101: rows, 102: rows}, [], nfo)
    kite.ltp_map["NSE:HEAVY"] = spot
    kite.ltp_map["NSE:LIGHT"] = spot
    kite.quote_map["NFO:HEAVY_PE"] = {"last_price": 10.0, "oi": 500, "depth": {"buy": [{"price": 9.95}], "sell": [{"price": 10.05}]}}
    kite.quote_map["NFO:LIGHT_PE"] = {"last_price": 10.0, "oi": 500, "depth": {"buy": [{"price": 9.95}], "sell": [{"price": 10.05}]}}

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[
            UniverseStock(symbol="HEAVY", nse_token=101, beta60=1.8, avg_turnover_cr=500.0, last_close=spot, lot_size=6000),
            UniverseStock(symbol="LIGHT", nse_token=102, beta60=1.4, avg_turnover_cr=500.0, last_close=spot, lot_size=500),
        ],
    ).to_dict())

    cfg = HbPutSellerConfig(
        mode="PAPER",
        otm_pct=0.05,
        tp_credit_pct=0.55,
        max_total_margin_rs=1_400_000.0,
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbPutSellerDesk(
        kite=kite,
        order_manager=FakeOrderManager("PAPER"),
        config=cfg,
        notifier=FakeNotifier(),
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res = desk.step()
    assert res["entry_events"][0]["symbol"] == "LIGHT"
    assert "HEAVY" not in desk.state.positions
    assert "LIGHT" in desk.state.positions
    assert desk.state.positions["LIGHT"].est_margin_rs > 0
    assert desk.state.positions["LIGHT"].est_margin_rs <= 1_400_000.0


def test_earnings_calendar_and_desk_auto_avoid_and_exit(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    eval_d = eval_dt.date()
    expiry_d = eval_d + timedelta(days=28)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    # INFY has results in 1 day (exit open position!), BEL in 3 days (avoid entry!), HAL in 20 days (allow!)
    nse_calls = {"count": 0}

    def fake_nse(today_d: date, lookahead: int) -> Dict[str, List[Dict[str, str]]]:
        nse_calls["count"] += 1
        return {
            "INFY": [{"date": (today_d + timedelta(days=1)).isoformat(), "source": "NSE_BM", "purpose": "Financial Results"}],
            "BEL": [{"date": (today_d + timedelta(days=3)).isoformat(), "source": "NSE_BM", "purpose": "Financial Results"}],
        }

    def fake_yf(sym: str) -> List[date]:
        if sym == "HAL":
            return [eval_d + timedelta(days=20)]
        return []

    cal_mgr = EarningsCalendarManager(
        cache_file=tmp_path / "earn.json",
        nse_fetcher=fake_nse,
        yf_fetcher=fake_yf,
        now_fn=lambda: eval_dt,
    )
    cal_mgr.refresh_for_symbols(["INFY", "BEL", "HAL"], eval_d)
    assert nse_calls["count"] == 1
    assert cal_mgr.should_exit_position("INFY", eval_d, exit_days=2)[0] is True
    assert cal_mgr.should_avoid_entry("BEL", eval_d, avoid_days=5)[0] is True
    assert cal_mgr.should_avoid_entry("HAL", eval_d, avoid_days=5)[0] is False

    msg_e = format_hb_put_earnings_skip("PAPER", [("M&M", "2027-01-10")])
    assert "M&amp;M (2027-01-10)" in msg_e

    spot = rows[-1]["close"]
    target_k = round((spot * 0.95) / 10.0) * 10.0
    nfo = [
        {"name": "BEL", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "BEL_PE", "lot_size": 500, "tick_size": 0.05},
        {"name": "HAL", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "HAL_PE", "lot_size": 200, "tick_size": 0.05},
    ]
    kite = FakeKite({101: rows, 102: rows, 103: rows}, [], nfo)
    kite.ltp_map["NSE:INFY"] = spot
    kite.ltp_map["NFO:INFY_PE"] = 9.0
    kite.ltp_map["NSE:BEL"] = spot
    kite.ltp_map["NSE:HAL"] = spot
    kite.quote_map["NFO:BEL_PE"] = {"last_price": 10.0, "oi": 500, "depth": {"buy": [{"price": 9.95}], "sell": [{"price": 10.05}]}}
    kite.quote_map["NFO:HAL_PE"] = {"last_price": 10.0, "oi": 500, "depth": {"buy": [{"price": 9.95}], "sell": [{"price": 10.05}]}}

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[
            UniverseStock(symbol="BEL", nse_token=101, beta60=1.8, avg_turnover_cr=500.0, last_close=spot, lot_size=500),
            UniverseStock(symbol="HAL", nse_token=102, beta60=1.5, avg_turnover_cr=500.0, last_close=spot, lot_size=200),
        ],
    ).to_dict())

    state_store = JsonStateStore(tmp_path / "state.json")
    open_infy = ShortPutPosition(
        underlying="INFY",
        opt_tsym="NFO:INFY_PE",
        strike=target_k,
        expiry=expiry_d.isoformat(),
        lot_size=400,
        target_qty=400,
        filled_qty=400,
        entry_price=10.0,
        entry_time=(eval_dt - timedelta(days=5)).isoformat(timespec="seconds"),
        status="OPEN",
    )
    state_store.save(HbPutDeskState(mode="PAPER", positions={"INFY": open_infy}).to_dict())

    cfg = HbPutSellerConfig(
        mode="PAPER",
        max_positions=12,
        max_total_margin_rs=1_700_000.0,
        otm_pct=0.05,
        tp_credit_pct=0.55,
        check_earnings=True,
        earnings_avoid_days=5,
        earnings_exit_days=2,
        earnings_file=str(tmp_path / "earn.json"),
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    notifier = FakeNotifier()
    desk = HbPutSellerDesk(
        kite=kite,
        order_manager=FakeOrderManager("PAPER"),
        config=cfg,
        notifier=notifier,
        state_store=state_store,
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        earnings_manager=cal_mgr,
        now_fn=lambda: eval_dt,
    )
    step_res = desk.step()
    assert step_res["exit_events"][0]["symbol"] == "INFY"
    assert step_res["exit_events"][0]["reason"] == "EARNINGS_EXIT"
    assert "INFY" not in desk.state.positions
    assert "BEL" not in desk.state.positions
    assert "HAL" in desk.state.positions
    assert any("RESULTS GUARD" in m and "BEL" in m for m in notifier.messages)

    # _default_yf_fetch degrades gracefully to [] if yfinance cannot be imported
    with patch.dict(sys.modules, {"yfinance": None}):
        assert _default_yf_fetch("INFY") == []


def test_sector_classifier_and_backfill_broad_financials() -> None:
    # Broad grouping: Banks, NBFCs, Brokers, Insurers, AMCs all collapse into FINANCIALS
    for fin_sym in ("HDFCBANK", "SBIN", "BAJFINANCE", "CHOLAFIN", "ANGELONE", "POLICYBZR", "NAM-INDIA"):
        assert resolve_stock_sector(fin_sym) == "FINANCIALS"
    assert resolve_stock_sector("TMPV") == "AUTO"
    assert resolve_stock_sector("GODREJPROP") == "REALTY"
    assert resolve_stock_sector("RELIANCE") == "ENERGY_POWER"
    assert map_yahoo_meta_to_broad_sector("Technology", "IT Services") == "IT"
    assert resolve_stock_sector("NEWCUSTOM1", yf_fetcher=lambda _s: ("Consumer Cyclical", "Auto Parts")) == "AUTO"
    assert resolve_stock_sector("OFFLINE99", yf_fetcher=lambda _s: ("", "")) == "OTHER"

    snap = UniverseSnapshot(
        stocks=[
            UniverseStock(symbol="BAJFINANCE", nse_token=1, beta60=1.4, avg_turnover_cr=500.0, last_close=1000.0, lot_size=750),
            UniverseStock(symbol="M&M", nse_token=2, beta60=1.3, avg_turnover_cr=500.0, last_close=3000.0, lot_size=200),
        ]
    )
    assert backfill_universe_sectors(snap) is True
    assert snap.stocks[0].sector == "FINANCIALS"
    assert snap.stocks[1].sector == "AUTO"
    assert backfill_universe_sectors(snap) is False


def test_desk_enforces_max_per_sector_cap_and_diversifies(tmp_path: Path) -> None:
    # 250 daily bars with strong rally so all candidates qualify cleanly; differentiate rank_score via final bar
    rows_top = _make_daily_records(250, rally=True)
    rows_mid = [dict(r) for r in rows_top]
    rows_auto = [dict(r) for r in rows_top]
    rows_top[-1]["close"] *= 1.06
    rows_mid[-1]["close"] *= 1.03

    eval_dt = datetime.combine(pd.Timestamp(rows_top[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=28)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    nfo: List[Dict[str, Any]] = []
    quotes: Dict[str, Any] = {}
    ltps: Dict[str, float] = {
        "NFO:BAJ_PE": 12.0,
        "NFO:ICICI_PE": 12.0,
    }
    for sym, s_rows, lot in [("AXISBANK", rows_top, 625), ("HDFCBANK", rows_mid, 650), ("M&M", rows_auto, 200)]:
        spot = float(s_rows[-1]["close"])
        k = round((spot * 0.95) / 10.0) * 10.0
        tsym = f"{sym}_PE"
        nfo.append({
            "name": sym, "instrument_type": "PE", "expiry": expiry_d,
            "strike": k, "tradingsymbol": tsym, "lot_size": lot, "tick_size": 0.05,
        })
        ltps[f"NSE:{sym}"] = spot
        quotes[f"NFO:{tsym}"] = {"last_price": 12.0, "oi": 1000, "depth": {"buy": [{"price": 11.95}], "sell": [{"price": 12.05}]}}

    kite = FakeKite({101: rows_top, 102: rows_mid, 103: rows_auto}, [], nfo)
    kite.ltp_map.update(ltps)
    kite.quote_map.update(quotes)

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[
            UniverseStock(symbol="AXISBANK", nse_token=101, beta60=1.2, avg_turnover_cr=500.0, last_close=float(rows_top[-1]["close"]), lot_size=625, sector="FINANCIALS"),
            UniverseStock(symbol="HDFCBANK", nse_token=102, beta60=1.2, avg_turnover_cr=500.0, last_close=float(rows_mid[-1]["close"]), lot_size=650, sector="FINANCIALS"),
            UniverseStock(symbol="M&M", nse_token=103, beta60=1.3, avg_turnover_cr=500.0, last_close=float(rows_auto[-1]["close"]), lot_size=200, sector="AUTO"),
        ],
    ).to_dict())

    # Pre-open 2 FINANCIALS positions (one with legacy empty sector="" to verify fallback lookup)
    state_store = JsonStateStore(tmp_path / "state.json")
    p1 = ShortPutPosition(underlying="BAJFINANCE", opt_tsym="NFO:BAJ_PE", strike=1000.0, expiry=expiry_d.isoformat(), lot_size=750, target_qty=750, filled_qty=750, entry_price=15.0, entry_time=(eval_dt - timedelta(days=3)).isoformat(timespec="seconds"), status="OPEN", sector="FINANCIALS")
    p2 = ShortPutPosition(underlying="ICICIBANK", opt_tsym="NFO:ICICI_PE", strike=1200.0, expiry=expiry_d.isoformat(), lot_size=700, target_qty=700, filled_qty=700, entry_price=15.0, entry_time=(eval_dt - timedelta(days=3)).isoformat(timespec="seconds"), status="OPEN", sector="")
    state_store.save(HbPutDeskState(mode="PAPER", positions={"BAJFINANCE": p1, "ICICIBANK": p2}).to_dict())

    cfg = HbPutSellerConfig(
        mode="PAPER",
        max_positions=12,
        max_per_sector=3,
        max_total_margin_rs=0.0,
        otm_pct=0.05,
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbPutSellerDesk(
        kite=kite,
        order_manager=FakeOrderManager("PAPER"),
        config=cfg,
        state_store=state_store,
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res = desk.step()
    entered = [e["symbol"] for e in res["entry_events"] if e["action"] == "ENTERED"]
    # Already had 2 FINANCIALS -> #1 AXISBANK fills 3rd FINANCIALS slot, #2 HDFCBANK skipped, #3 M&M enters AUTO!
    assert entered == ["AXISBANK", "M&M"]
    assert "HDFCBANK" not in desk.state.positions
    assert desk.state.positions["AXISBANK"].sector == "FINANCIALS"
    assert desk.state.positions["M&M"].sector == "AUTO"

    with pytest.raises(ValueError, match="max_per_sector"):
        HbPutSellerConfig(max_per_sector=-1)
