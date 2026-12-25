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

from kite.client import SAFE_RETRY_METHODS, ManagedKiteClient
from notifications.formatters import (
    format_hb_stock_earnings_skip,
    format_hb_stock_entry,
    format_hb_stock_exit,
    format_hb_stock_regime_skip,
    format_hb_stock_unresolved,
)
from scripts.run_hb_stock_seller_desk import build_parser, main as cli_main
from strategy.earnings_calendar import EarningsCalendarManager, _default_yf_fetch
from strategy.hb_stock_seller.desk import HbStockSellerDesk
from strategy.hb_stock_seller.executor import HbStockExecutor
from strategy.hb_stock_seller.models import (
    BearCallSpreadPosition,
    HbStockDeskState,
    HbStockSellerConfig,
    ShortPutPosition,
    UniverseSnapshot,
    UniverseStock,
)
from strategy.hb_stock_seller.spread_executor import BearSpreadExecutor
from strategy.hb_stock_seller.sectors import (
    backfill_universe_sectors,
    map_yahoo_meta_to_broad_sector,
    resolve_stock_sector,
)
from strategy.hb_stock_seller.signals import (
    INDIA_VIX_TOKEN,
    compute_daily_and_weekly_indicators,
    evaluate_nifty_ema50_gate,
    evaluate_vix_spike_gate,
    select_4otm_put_contract,
)
from strategy.indicators import NIFTY_INDEX_TOKEN
from strategy.hb_stock_seller.universe import HighBetaUniverseManager, compute_ols_beta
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

    def sell(
        self,
        symbol: str,
        quantity: int,
        price: float,
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        tick_size: float = 0.05,
        rollback_on_slice_error: bool = True,
    ) -> Dict[str, Any]:
        self._seq += 1
        oid = f"ORD_S_{self._seq}"
        self.calls.append(("SELL", symbol, quantity, str(order_type)))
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

    def orders(self) -> List[Dict[str, Any]]:
        return []


def test_models_lossless_roundtrip() -> None:
    cfg = HbStockSellerConfig.from_dict({"max_positions": 5, "custom_flag": "keep_me"})
    dumped = cfg.to_dict()
    assert dumped["max_positions"] == 5
    assert dumped["custom_flag"] == "keep_me"

    pos = ShortPutPosition(underlying="BAJFINANCE", opt_tsym="NFO:BAJFINANCE26DEC1000PE", strike=1000.0, expiry="2026-12-29", lot_size=750, extra={"note": "x"})
    state = HbStockDeskState(mode="PAPER", positions={"BAJFINANCE": pos}, extra={"meta": 42})
    restored = HbStockDeskState.from_dict(state.to_dict())
    assert restored.positions["BAJFINANCE"].extra["note"] == "x"
    assert restored.extra["meta"] == 42


def test_weekly_rsi_zero_lookahead_and_completed_bar_guard() -> None:
    records = _make_daily_records(250, rally=True)
    eval_d = pd.Timestamp(records[-1]["date"]).date()
    cfg = HbStockSellerConfig()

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
    cfg = HbStockSellerConfig()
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
    cfg = HbStockSellerConfig(universe_file=str(tmp_path / "uni.json"), min_beta=1.10)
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
    ex = HbStockExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    state = HbStockDeskState(mode="LIVE")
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
    ex = HbStockExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = ShortPutPosition(underlying="BEL", opt_tsym="NFO:BEL27JAN290PE", strike=290.0, expiry="2027-01-27", lot_size=1425, target_qty=750, filled_qty=750, status="OPEN", entry_price=6.0)
    state = HbStockDeskState(mode="LIVE", positions={"BEL": pos})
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

    cfg = HbStockSellerConfig(
        mode="PAPER",
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    om = FakeOrderManager(mode="PAPER")
    notifier = FakeNotifier()
    desk = HbStockSellerDesk(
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
    assert ledger_df.iloc[0]["desk"] == "HB_STOCK_SELLER"
    assert ledger_df.iloc[0]["exit_reason"] == "TP_60PCT"


def test_formatters_escape_html_and_cli_rejects_live_once() -> None:
    msg1 = format_hb_stock_entry("PAPER", "M&M", "NFO:M&M<PE>", 100, 1, 10.0, 3000.0, 2900.0, 2700.0, 61.2, 1.3, 15, "2027-01-27")
    msg2 = format_hb_stock_exit("PAPER", "M&M", "TP<60>", "NFO:M&M", 100, 10.0, 3.0, 600.0, 100.0, 5)
    msg3 = format_hb_stock_unresolved("LIVE", "EXIT", "NFO:M&M", "err<tag>")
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
    cfg = HbStockSellerConfig(
        mode="PAPER",
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
    )
    desk = HbStockSellerDesk(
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
    ex = HbStockExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL27JAN290PE", strike=290.0,
        expiry="2027-01-27", lot_size=500, target_qty=500,
    )
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at="2026-12-17T09:00:00",
        stocks=[UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=300.0, lot_size=500)],
    ).to_dict())
    cfg = HbStockSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state.json"), universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    kite = FakeKite({}, [], [])
    desk = HbStockSellerDesk(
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
    ex = HbStockExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL27JAN290PE", strike=290.0,
        expiry="2027-01-27", lot_size=500, target_qty=1000, filled_qty=1000,
        status="OPEN", entry_price=6.0,
    )
    state = HbStockDeskState(mode="LIVE", positions={"BEL": pos})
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

    msg = format_hb_stock_regime_skip("PAPER", ["NIFTY < EMA50", "VIX & 1.15x"], 24100.0, 24500.0, 23.1, 16.0)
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
    state_store.save(HbStockDeskState(mode="PAPER", positions={"HAL": open_pos}).to_dict())

    cfg = HbStockSellerConfig(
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
    desk = HbStockSellerDesk(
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
    state_store.save(HbStockDeskState(mode="PAPER", positions={"HAL": pos}).to_dict())

    cfg = HbStockSellerConfig(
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
    desk = HbStockSellerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=notifier,
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res_arm = desk.step()
    assert res_arm["exit_events"] == []
    assert desk.state.positions["HAL"].max_profit_pct == pytest.approx(0.45, abs=1e-4)

    # Simulate container restart -> reloaded state retains max_profit_pct=0.45 and est_margin_rs=250_000
    reloaded = HbStockSellerDesk(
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

    cfg = HbStockSellerConfig(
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
    desk = HbStockSellerDesk(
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

    msg_e = format_hb_stock_earnings_skip("PAPER", [("M&M", "2027-01-10")])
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
    state_store.save(HbStockDeskState(mode="PAPER", positions={"INFY": open_infy}).to_dict())

    cfg = HbStockSellerConfig(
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
    desk = HbStockSellerDesk(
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
    state_store.save(HbStockDeskState(mode="PAPER", positions={"BAJFINANCE": p1, "ICICIBANK": p2}).to_dict())

    cfg = HbStockSellerConfig(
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
    desk = HbStockSellerDesk(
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
        HbStockSellerConfig(max_per_sector=-1)


def test_prem_sl_mult_overrides_trail_lock_and_escalates_partial_fill(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("10:30", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=25)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    state_store = JsonStateStore(tmp_path / "state.json")
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="HAL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=rows[-1]["close"], lot_size=150)],
    ).to_dict())

    # Previously hit +45% max profit (arming trail_lock), then gaps to 31.0 (3.1x entry 10.0)
    pos = ShortPutPosition(
        underlying="HAL",
        opt_tsym="NFO:HAL_PE",
        strike=round(rows[-1]["close"] * 0.95, 1),
        expiry=expiry_d.isoformat(),
        lot_size=150,
        target_qty=150,
        filled_qty=150,
        entry_price=10.0,
        max_profit_pct=0.45,
        entry_time=(eval_dt - timedelta(days=2)).isoformat(timespec="seconds"),
        status="OPEN",
    )
    state_store.save(HbStockDeskState(mode="PAPER", positions={"HAL": pos}).to_dict())

    kite = FakeKite({101: rows}, [], [])
    kite.ltp_map["NSE:HAL"] = rows[-1]["close"]
    kite.ltp_map["NFO:HAL_PE"] = 31.0
    kite.quote_map["NFO:HAL_PE"] = {"last_price": 31.0, "oi": 500, "depth": {"buy": [{"price": 30.8}], "sell": [{"price": 31.5}]}}

    om = FakeOrderManager("PAPER")
    # 1st exit attempt (LIMIT) fills partial 50/150; 2nd attempt (MARKET escalation) closes remaining 100
    om.next_statuses = [
        {"status": "CANCELLED", "filled_quantity": 50, "average_price": 31.2},
        {"status": "COMPLETE", "filled_quantity": 100, "average_price": 31.5},
    ]
    cfg = HbStockSellerConfig(
        mode="PAPER",
        prem_sl_mult=3.0,
        trail_lock_trigger_pct=0.40,
        trail_lock_floor_pct=0.15,
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbStockSellerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=FakeNotifier(),
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res = desk.step()
    assert res["exit_events"][0]["reason"] == "PREM_SL"
    assert om.calls == [
        ("BUY", "NFO:HAL_PE", 150, "LIMIT"),
        ("BUY", "NFO:HAL_PE", 100, "MARKET"),
    ]
    assert len(desk.state.positions) == 0
    assert desk.state.closed_trades[-1]["reason"] == "PREM_SL"
    assert desk.state.closed_trades[-1]["exit_price"] == pytest.approx(31.4, abs=1e-2)


def test_earnings_exit_uses_live_ask_over_stale_ltp_and_escalates_and_recovers(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("11:00", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=25)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    cal_mgr = EarningsCalendarManager(
        cache_file=tmp_path / "earn.json",
        nse_fetcher=lambda d, _n: {"INFY": [{"date": (d + timedelta(days=1)).isoformat(), "source": "NSE_BM", "purpose": "Results"}]},
        yf_fetcher=lambda _s: [],
        now_fn=lambda: eval_dt,
    )
    state_store = JsonStateStore(tmp_path / "state.json")
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="INFY", nse_token=101, beta60=1.3, avg_turnover_cr=500.0, last_close=rows[-1]["close"], lot_size=400)],
    ).to_dict())
    open_pos = ShortPutPosition(
        underlying="INFY", opt_tsym="NFO:INFY_PE", strike=1500.0, expiry=expiry_d.isoformat(),
        lot_size=400, target_qty=400, filled_qty=400, entry_price=12.0,
        entry_time=(eval_dt - timedelta(days=3)).isoformat(timespec="seconds"), status="OPEN",
    )
    state_store.save(HbStockDeskState(mode="PAPER", positions={"INFY": open_pos}).to_dict())

    kite = FakeKite({101: rows}, [], [])
    kite.ltp_map["NSE:INFY"] = rows[-1]["close"]
    kite.ltp_map["NFO:INFY_PE"] = 10.0  # Stale LTP below live ask
    kite.quote_map["NFO:INFY_PE"] = {"last_price": 10.0, "oi": 200, "depth": {"buy": [{"price": 9.5}], "sell": [{"price": 14.5}]}}

    recorded_prices: List[float] = []

    class PriceTrackingOrderManager(FakeOrderManager):
        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            recorded_prices.append(float(price))
            return super().buy_to_cover(symbol, quantity, price, *args, **kwargs)

    om = PriceTrackingOrderManager("PAPER")
    # Simulate LIMIT miss (OPEN -> unresolved -> timeout cancel -> partial 100), leaving unresolved order on restart test first
    om.next_statuses = [
        {"status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0},
        {"status": "OPEN", "filled_quantity": 100, "average_price": 14.5},
    ]
    cfg = HbStockSellerConfig(
        mode="PAPER", check_earnings=True, earnings_exit_days=2, earnings_file=str(tmp_path / "earn.json"),
        ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state.json"), universe_file=str(tmp_path / "uni.json"), ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbStockSellerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=FakeNotifier(),
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        earnings_manager=cal_mgr, now_fn=lambda: eval_dt,
    )
    res1 = desk.step()
    assert res1["exit_events"][0]["action"] == "EXIT_UNRESOLVED"
    assert recorded_prices == [14.5, 14.5]  # Used live ask 14.5, NOT stale 10.0 LTP, and escalated LIMIT -> MARKET!

    # Simulate restart / next poll: reconcile_unresolved closes partial 100, then second poll completes remaining 300!
    om.orders[desk.state.positions["INFY"].unresolved_order_id] = {"status": "CANCELLED", "filled_quantity": 100, "average_price": 14.5}
    om.next_statuses = [{"status": "COMPLETE", "filled_quantity": 300, "average_price": 14.5}]
    reloaded = HbStockSellerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=FakeNotifier(),
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        earnings_manager=cal_mgr, now_fn=lambda: eval_dt + timedelta(minutes=1),
    )
    res2 = reloaded.step()
    assert res2["exit_events"][0]["action"] == "EXITED"
    assert res2["exit_events"][0]["reason"] == "EARNINGS_EXIT"
    assert len(reloaded.state.positions) == 0


def test_order_margins_port_notional_cap_and_hv20_iv_logging(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    # Add alternating daily noise so 20-day realized log-return volatility (HV20) is strictly > 0
    for idx in range(len(rows)):
        wiggle = 1.008 if (idx % 2 == 0) else 0.996
        for k in ("open", "high", "low", "close"):
            rows[idx][k] = round(float(rows[idx][k]) * wiggle, 2)
    spot = float(rows[-1]["close"])
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=28)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    target_k = round((spot * 0.95) / 10.0) * 10.0
    nfo = [
        {"name": "OVERSIZED", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "OVER_PE", "lot_size": 1000, "tick_size": 0.05},
        {"name": "BIGSPAN", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "BIG_PE", "lot_size": 500, "tick_size": 0.05},
        {"name": "SMALLOK", "instrument_type": "PE", "expiry": expiry_d, "strike": target_k, "tradingsymbol": "SMALL_PE", "lot_size": 500, "tick_size": 0.05},
    ]

    class MarginFakeKite(FakeKite):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.raise_token_on_margin = False
            self.raise_transient_on_margin = False

        def order_margins(self, params: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if self.raise_token_on_margin:
                raise TokenException("expired")
            if self.raise_transient_on_margin:
                raise RuntimeError("timeout")
            tsym = str(params[0]["tradingsymbol"])
            return [{"total": 900_000.0 if tsym == "BIG_PE" else 300_000.0}]

    kite = MarginFakeKite({101: rows, 102: rows, 103: rows}, [], nfo)
    for sym, tsym in [("OVERSIZED", "OVER_PE"), ("BIGSPAN", "BIG_PE"), ("SMALLOK", "SMALL_PE")]:
        kite.ltp_map[f"NSE:{sym}"] = spot
        kite.quote_map[f"NFO:{tsym}"] = {"last_price": 20.0, "oi": 500, "depth": {"buy": [{"price": 19.9}], "sell": [{"price": 20.1}]}}

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[
            UniverseStock(symbol="OVERSIZED", nse_token=101, beta60=1.6, avg_turnover_cr=500.0, last_close=spot, lot_size=1000),
            UniverseStock(symbol="BIGSPAN", nse_token=102, beta60=1.5, avg_turnover_cr=500.0, last_close=spot, lot_size=500),
            UniverseStock(symbol="SMALLOK", nse_token=103, beta60=1.4, avg_turnover_cr=500.0, last_close=spot, lot_size=500),
        ],
    ).to_dict())

    cfg = HbStockSellerConfig(
        mode="PAPER",
        otm_pct=0.05,
        tp_credit_pct=0.55,
        max_total_margin_rs=700_000.0,   # Static 22% of BIGSPAN (~2L) would fit, but live SPAN 9L > 7L!
        max_pos_notional_rs=spot * 800,  # Skips OVERSIZED (1000 * spot) immediately
        ignore_holidays=True,
        skip_event_days=False,
        state_file=str(tmp_path / "state.json"),
        universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbStockSellerDesk(
        kite=kite, order_manager=FakeOrderManager("PAPER"), config=cfg, notifier=FakeNotifier(),
        universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res = desk.step()
    entered = [e["symbol"] for e in res["entry_events"] if e["action"] == "ENTERED"]
    assert entered == ["SMALLOK"]
    pos = desk.state.positions["SMALLOK"]
    assert pos.est_margin_rs == 300_000.0
    assert pos.entry_hv20 > 0.0
    assert pos.entry_iv > 0.0

    # Exit via TP and verify hv20 & iv recorded in CSV ledger + lossless roundtrip
    kite.ltp_map["NFO:SMALL_PE"] = 5.0
    desk.now_fn = lambda: eval_dt + timedelta(days=1)
    desk.step()
    ledger = pd.read_csv(tmp_path / "ledger.csv")
    assert "hv20=" in str(ledger.iloc[0]["why_taken"])
    assert "iv=" in str(ledger.iloc[0]["why_taken"])

    # Verify fallback on transient margin error & strict TokenException propagation
    cand_obj, _ = select_4otm_put_contract(nfo, "SMALLOK", spot, eval_dt.date(), cfg, kite.quote_map)
    assert cand_obj is not None
    kite.raise_transient_on_margin = True
    cand = desk._estimate_candidate_margin_rs(cand_obj, 500, spot)
    assert cand == pytest.approx(spot * 500 * cfg.nrml_margin_pct)
    kite.raise_transient_on_margin = False
    kite.raise_token_on_margin = True
    with pytest.raises(TokenException):
        desk._estimate_candidate_margin_rs(cand_obj, 500, spot)


def test_new_config_validation_and_cli_flags() -> None:
    with pytest.raises(ValueError, match="prem_sl_mult"):
        HbStockSellerConfig(prem_sl_mult=1.0)
    with pytest.raises(ValueError, match="max_pos_notional_rs"):
        HbStockSellerConfig(max_pos_notional_rs=-10.0)
    parsed = build_parser().parse_args(["--prem-sl-mult", "3.0", "--max-pos-notional-l", "10.0", "--trail-lock-trigger", "0.0"])
    assert parsed.prem_sl_mult == 3.0
    assert parsed.max_pos_notional_l == 10.0
    assert parsed.trail_lock_trigger == 0.0
    with pytest.raises(SystemExit):
        cli_main(["--prem-sl-mult", "0.8"])


def test_real_order_manager_managed_kite_protocols_and_no_scipy_dep(tmp_path: Path) -> None:
    from kiteconnect import KiteConnect
    from kite.client import ManagedKiteClient, SAFE_RETRY_METHODS
    from strategy.hb_stock_seller.signals import estimate_put_iv
    from strategy.order_manager import OrderManager
    from strategy.protocols import MarginEstimator, QuoteFeed, PositionBook

    # 1. Production Docker --no-dev runtime safety: HB Put modules & IV work cleanly without scipy!
    assert "order_margins" in SAFE_RETRY_METHODS
    with patch.dict(sys.modules, {"scipy": None, "scipy.stats": None}):
        assert estimate_put_iv(1000.0, 950.0, 15.0, 12.0) > 0.0

    # 2. ManagedKiteClient satisfies Protocol isinstance() under Python 3.12 without __getattr__ failure
    raw_kc = KiteConnect(api_key="k")
    mkc = ManagedKiteClient(raw_kc, api_key="k", access_token="t")
    assert isinstance(mkc, QuoteFeed)
    assert isinstance(mkc, PositionBook)
    assert isinstance(mkc, MarginEstimator)

    # 3. Real OrderManager (PAPER) entry + TP exit works cleanly end-to-end (no sell(reason=...) TypeError!)
    rows = _make_daily_records(250, rally=True)
    spot = float(rows[-1]["close"])
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=28)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)
    k = round((spot * 0.95) / 10.0) * 10.0
    nfo = [{"name": "BEL", "instrument_type": "PE", "expiry": expiry_d, "strike": k, "tradingsymbol": "BEL_PE", "lot_size": 500, "tick_size": 0.05}]

    class RefreshMarginKite(FakeKite):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.fail_token_once = True

        def order_margins(self, params: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if self.fail_token_once:
                self.fail_token_once = False
                raise TokenException("expired")
            return [{"total": 250_000.0}]

    refreshed_kite = FakeKite({101: rows}, [], nfo)
    refreshed_kite.order_margins = lambda _p: [{"total": 275_000.0}]  # type: ignore[attr-defined]
    refreshed_kite.ltp_map["NSE:BEL"] = spot
    refreshed_kite.quote_map["NFO:BEL_PE"] = {"last_price": 12.0, "oi": 500, "depth": {"buy": [{"price": 11.95}], "sell": [{"price": 12.05}]}}

    kite1 = RefreshMarginKite({101: rows}, [], nfo)
    kite1.ltp_map["NSE:BEL"] = spot
    kite1.quote_map["NFO:BEL_PE"] = {"last_price": 12.0, "oi": 500, "depth": {"buy": [{"price": 11.95}], "sell": [{"price": 12.05}]}}

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=spot, lot_size=500)],
    ).to_dict())
    cfg = HbStockSellerConfig(
        mode="PAPER", otm_pct=0.05, tp_credit_pct=0.55, ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state.json"), universe_file=str(tmp_path / "uni.json"), ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbStockSellerDesk(
        kite=kite1,
        order_manager=OrderManager(mode="PAPER"),
        config=cfg,
        notifier=FakeNotifier(),
        universe_manager=HighBetaUniverseManager(kite1, cfg, state_store=uni_store),
        session_refresher=lambda _k, force_login=False: refreshed_kite,
        now_fn=lambda: eval_dt,
    )
    res_ent = desk.step()
    assert res_ent["entry_events"][0]["action"] == "ENTERED"
    assert desk.state.positions["BEL"].est_margin_rs == 275_000.0
    assert desk.kite is refreshed_kite

    # Next day TP exit using real OrderManager
    refreshed_kite.ltp_map["NFO:BEL_PE"] = 4.0
    desk.now_fn = lambda: eval_dt + timedelta(days=1)
    res_ex = desk.step()
    assert res_ex["exit_events"][0]["action"] == "EXITED"
    assert len(desk.state.closed_trades) == 1


def test_unconfirmed_sentinels_and_crash_window_recovery(tmp_path: Path) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    om = FakeOrderManager(mode="LIVE")
    ex = HbStockExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    kite = FakeKite({}, [], [])
    state = HbStockDeskState(mode="LIVE")

    # 1. UNCONFIRMED_EXIT resolves cleanly via broker positions (flat -> CLOSED, zero deadlock!)
    pos_ex = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=290.0, expiry="2027-01-27",
        lot_size=500, target_qty=500, filled_qty=500, status="EXITING", entry_price=10.0,
        last_opt_ltp=4.0, unresolved_order_id="UNCONFIRMED_EXIT", unresolved_order_side="EXIT",
    )
    state.positions["BEL"] = pos_ex
    orig_positions = kite.positions
    kite.positions = lambda: {"net": None}  # type: ignore[method-assign]
    ok_none, _ = ex.reconcile_unresolved(pos_ex, state, kite=kite)
    assert (not ok_none) and pos_ex.status != "CLOSED" and pos_ex.unresolved_order_id == "UNCONFIRMED_EXIT"
    kite.positions = orig_positions  # type: ignore[method-assign]
    kite.net_positions = []
    ok_e1, _ = ex.reconcile_unresolved(pos_ex, state, kite=kite)
    assert (not ok_e1) and pos_ex.status != "CLOSED" and pos_ex.unresolved_order_id == "UNCONFIRMED_EXIT"
    ok_e2, _ = ex.reconcile_unresolved(pos_ex, state, kite=kite)
    assert ok_e2 and pos_ex.status == "CLOSED" and pos_ex.filled_qty == 0 and pos_ex.unresolved_order_id == ""

    # 2. UNCONFIRMED_ENTRY resolves to OPEN when short present at broker, ABORTED when flat
    pos_ent = ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL_PE", strike=4000.0, expiry="2027-01-27",
        lot_size=150, target_qty=150, filled_qty=0, status="ENTERING", entry_price=0.0,
        last_opt_ltp=25.0, unresolved_order_id="UNCONFIRMED_ENTRY", unresolved_order_side="ENTRY",
    )
    state.positions["HAL"] = pos_ent
    kite.net_positions = [{"tradingsymbol": "HAL_PE", "quantity": -150, "average_price": 26.5}]
    ok2, _ = ex.reconcile_unresolved(pos_ent, state, kite=kite)
    assert ok2 and pos_ent.status == "OPEN" and pos_ent.filled_qty == 150 and pos_ent.entry_price == 26.5

    # 3. Crash window mid-EXITING before unresolved_order_id persisted: recovers exit_order_id without duplicate buyback!
    pos_crash = ShortPutPosition(
        underlying="SBIN", opt_tsym="NFO:SBIN_PE", strike=800.0, expiry="2027-01-27",
        lot_size=750, target_qty=750, filled_qty=750, status="EXITING", entry_price=15.0,
        exit_order_id="ORD_CRASH_1", pending_exit_reason="PREM_SL",
    )
    om.orders["ORD_CRASH_1"] = {"status": "COMPLETE", "filled_quantity": 750, "average_price": 32.0}
    state.positions["SBIN"] = pos_crash
    rec_ok, _ = ex.recover_interrupted_order(pos_crash, state, kite=kite)
    assert rec_ok and pos_crash.status == "CLOSED" and pos_crash.exit_filled_qty == 750
    assert len([c for c in om.calls if c[0] == "BUY"]) == 0

    # 4. UNCONFIRMED_ENTRY flat -> ABORTED (via non-empty net proving flat)
    pos_ue = ShortPutPosition(
        underlying="TCS", opt_tsym="NFO:TCS_PE", strike=3400.0, expiry="2027-01-27",
        lot_size=175, target_qty=175, filled_qty=0, status="ENTERING", unresolved_order_id="UNCONFIRMED_ENTRY",
    )
    state.positions["TCS"] = pos_ue
    kite.net_positions = [{"tradingsymbol": "OTHER", "quantity": -10}]
    ok_ue, _ = ex.reconcile_unresolved(pos_ue, state, kite=kite)
    assert ok_ue and pos_ue.status == "ABORTED" and pos_ue.filled_qty == 0 and pos_ue.unresolved_order_id == ""

    # 5. Partial UNCONFIRMED_EXIT reduces filled_qty to remaining short and returns status to OPEN
    pos_part = ShortPutPosition(
        underlying="WIPRO", opt_tsym="NFO:WIPRO_PE", strike=500.0, expiry="2027-01-27",
        lot_size=1500, target_qty=1500, filled_qty=1500, status="EXITING", entry_price=12.0, last_opt_ltp=6.0,
        pending_exit_reason="PREM_SL", unresolved_order_id="UNCONFIRMED_EXIT",
    )
    state.positions["WIPRO"] = pos_part
    kite.net_positions = [{"tradingsymbol": "WIPRO_PE", "quantity": -1000}]
    ok_part, _ = ex.reconcile_unresolved(pos_part, state, kite=kite)
    assert ok_part and pos_part.status == "OPEN" and pos_part.filled_qty == 1000
    assert pos_part.unresolved_order_id == "" and pos_part.pending_exit_reason == "PREM_SL"

    # 6. Crash window mid-ENTERING: (a) with entry_order_id settled COMPLETE, (b) without entry_order_id -> UNCONFIRMED_ENTRY
    pos_ent_id = ShortPutPosition(
        underlying="ICICIBANK", opt_tsym="NFO:ICICIBANK_PE", strike=1200.0, expiry="2027-01-27",
        lot_size=700, target_qty=700, filled_qty=0, status="ENTERING", entry_order_id="ORD_ENT_1",
    )
    om.orders["ORD_ENT_1"] = {"status": "COMPLETE", "filled_quantity": 700, "average_price": 14.5}
    state.positions["ICICIBANK"] = pos_ent_id
    rec_e1, _ = ex.recover_interrupted_order(pos_ent_id, state, kite=kite)
    assert rec_e1 and pos_ent_id.status == "OPEN" and pos_ent_id.filled_qty == 700
    assert pos_ent_id.entry_price == pytest.approx(14.5) and pos_ent_id.unresolved_order_id == ""

    pos_ent_noid = ShortPutPosition(
        underlying="INFY", opt_tsym="NFO:INFY_PE", strike=1800.0, expiry="2027-01-27",
        lot_size=400, target_qty=400, filled_qty=0, status="ENTERING", entry_order_id="",
    )
    state.positions["INFY"] = pos_ent_noid
    kite.net_positions = [{"tradingsymbol": "INFY_PE", "quantity": -400, "average_price": 18.0}]
    rec_e2, _ = ex.recover_interrupted_order(pos_ent_noid, state, kite=kite)
    assert rec_e2 and pos_ent_noid.status == "OPEN" and pos_ent_noid.filled_qty == 400
    assert pos_ent_noid.unresolved_order_id == ""


def test_sticky_prem_sl_partial_qty_closed_accounting_and_slice_recovery(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("11:30", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=25)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    state_store = JsonStateStore(tmp_path / "state.json")
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="OTHER", nse_token=999, beta60=1.2, avg_turnover_cr=100.0, last_close=100.0, lot_size=500)],
    ).to_dict())  # Non-empty fresh universe without HAL tests rotated-out nse_token!

    # Partial entry (500 of target 1000), PREM_SL previously timed out after exiting 200 (300 remaining),
    # and MARKET order left unresolved while premium pulled back to 25.0 (< 3.0x = 30.0)
    pos = ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL_PE", strike=round(rows[-1]["close"] * 0.95, 1),
        expiry=expiry_d.isoformat(), lot_size=500, target_qty=1000, filled_qty=300, exit_filled_qty=200,
        status="OPEN", entry_price=10.0, exit_price=31.0, max_profit_pct=0.0,
        pending_exit_reason="PREM_SL", unresolved_order_id="ORD_M_PART", unresolved_order_side="EXIT",
        nse_token=101, entry_time=(eval_dt - timedelta(days=2)).isoformat(timespec="seconds"),
    )
    state_store.save(HbStockDeskState(mode="LIVE", positions={"HAL": pos}).to_dict())

    kite = FakeKite({101: rows}, [], [])
    kite.net_positions = [{"exchange": "NFO", "tradingsymbol": "HAL_PE", "quantity": -300}]
    kite.ltp_map["NSE:HAL"] = rows[-1]["close"]
    kite.ltp_map["NFO:HAL_PE"] = 25.0  # Pulled back below 3.0x threshold, yet sticky PREM_SL must finish closing remaining 300!
    kite.quote_map["NFO:HAL_PE"] = {"last_price": 25.0, "oi": 500, "depth": {"buy": [{"price": 24.8}], "sell": [{"price": 25.2}]}}

    om = FakeOrderManager("LIVE")
    om.orders["ORD_M_PART"] = {"status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0}
    om.next_statuses = [{"status": "COMPLETE", "filled_quantity": 300, "average_price": 25.2}]

    cfg = HbStockSellerConfig(
        mode="LIVE", prem_sl_mult=3.0, ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state.json"), universe_file=str(tmp_path / "uni.json"), ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbStockSellerDesk(
        kite=kite, order_manager=om, config=cfg, notifier=FakeNotifier(),
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res = desk.step()
    assert res["exit_events"][0]["action"] == "EXITED"
    assert res["exit_events"][0]["reason"] == "PREM_SL"
    # Closed qty MUST equal 500 actual (200 prior + 300 final), NOT target_qty=1000!
    assert desk.state.closed_trades[-1]["qty"] == 500
    assert pd.read_csv(tmp_path / "ledger.csv").iloc[0]["quantity"] == 500


def test_quote_outage_spoofed_ask_zero_ask_and_rotated_token_guards(tmp_path: Path) -> None:
    rows_crash = _make_daily_records(250, rally=True)
    rows_crash[-1]["close"] *= 0.85  # Breaks well below EMA20_low
    eval_dt = datetime.combine(pd.Timestamp(rows_crash[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=25)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    state_store = JsonStateStore(tmp_path / "state.json")
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="OTHER", nse_token=999, beta60=1.2, avg_turnover_cr=100.0, last_close=100.0, lot_size=500)],
    ).to_dict())

    pos = ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL_PE", strike=1000.0, expiry=expiry_d.isoformat(),
        lot_size=150, target_qty=150, filled_qty=150, status="OPEN", entry_price=10.0, nse_token=101,
    )
    state_store.save(HbStockDeskState(mode="PAPER", positions={"HAL": pos}).to_dict())

    class QuoteEdgeKite(FakeKite):
        def quote(self, instruments: Any) -> Dict[str, Any]:
            if getattr(self, "raise_quote", False):
                raise RuntimeError("quote timeout")
            return super().quote(instruments)

    kite = QuoteEdgeKite({101: rows_crash}, [], [])
    kite.ltp_map["NSE:HAL"] = rows_crash[-1]["close"]
    kite.ltp_map["NFO:HAL_PE"] = 10.5

    # 1. Spoofed wide ask (bid=10.0, ask=35.0 -> 111% spread) must NOT trigger PREM_SL!
    # Also test rotated-out nse_token triggers EMA20_LOW_SL only when crash condition hits; check hold cleanly on non-crash first:
    rows_ok = _make_daily_records(250, rally=True)
    kite.daily_by_tok[101] = rows_ok
    kite.ltp_map["NSE:HAL"] = rows_ok[-1]["close"]
    kite.quote_map["NFO:HAL_PE"] = {"last_price": 10.5, "oi": 100, "depth": {"buy": [{"price": 10.0}], "sell": [{"price": 35.0}]}}

    cfg = HbStockSellerConfig(
        mode="PAPER", prem_sl_mult=3.0, ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state.json"), universe_file=str(tmp_path / "uni.json"), ledger_file=str(tmp_path / "ledger.csv"),
    )
    desk = HbStockSellerDesk(
        kite=kite, order_manager=FakeOrderManager("PAPER"), config=cfg, notifier=FakeNotifier(),
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    assert desk.step()["action"] == "HOLD"

    # 1b. Unbacked spoofed ask (raw_bid=0.0, raw_ask=35.0, last_price=10.5) must NOT trigger PREM_SL
    kite.quote_map["NFO:HAL_PE"] = {"last_price": 10.5, "oi": 100, "depth": {"buy": [], "sell": [{"price": 35.0}]}}
    assert desk.step()["action"] == "HOLD"

    # 2. Zero-ask deep-ITM crash (raw_ask=0.0, raw_bid=45.0, stale ltp=10.5) MUST trigger PREM_SL!
    kite.quote_map["NFO:HAL_PE"] = {"last_price": 10.5, "oi": 100, "depth": {"buy": [{"price": 45.0}], "sell": []}}
    assert desk.step()["exit_events"][0]["reason"] == "PREM_SL"

    # 3. Quote() outage falls back cleanly to ltp() and rotated nse_token triggers EMA20_LOW_SL!
    state_store.save(HbStockDeskState(mode="PAPER", positions={"HAL": ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL_PE", strike=1000.0, expiry=expiry_d.isoformat(),
        lot_size=150, target_qty=150, filled_qty=150, status="OPEN", entry_price=10.0, nse_token=101,
    )}).to_dict())
    desk2 = HbStockSellerDesk(
        kite=kite, order_manager=FakeOrderManager("PAPER"), config=cfg, notifier=FakeNotifier(),
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    kite.raise_quote = True  # type: ignore[attr-defined]
    kite.daily_by_tok[101] = rows_crash
    kite.ltp_map["NSE:HAL"] = rows_crash[-1]["close"]
    assert desk2.step()["exit_events"][0]["reason"] == "EMA20_LOW_SL"


def test_slice_exception_recovery_and_zero_avg_price_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zoneinfo import ZoneInfo
    from strategy.order_manager import OrderManager

    monkeypatch.setattr("strategy.order_manager._FREEZE_QTY_BY_PREFIX", (("BEL", 350, True),))

    class SliceBrokerStub:
        VARIETY_REGULAR = "regular"
        PRODUCT_NRML = "NRML"
        VALIDITY_DAY = "DAY"
        ORDER_TYPE_LIMIT = "LIMIT"
        ORDER_TYPE_MARKET = "MARKET"
        TRANSACTION_TYPE_BUY = "BUY"
        TRANSACTION_TYPE_SELL = "SELL"

        def __init__(self) -> None:
            self.place_calls = 0
            self.orders_list: List[Dict[str, Any]] = []
            self.history_map: Dict[str, List[Dict[str, Any]]] = {}
            self.net_positions: List[Dict[str, Any]] = [{"tradingsymbol": "BEL_PE", "quantity": -500}]

        def positions(self) -> Dict[str, Any]:
            return {"net": list(self.net_positions)}

        def place_order(self, **kwargs: Any) -> str:
            self.place_calls += 1
            if self.place_calls == 1:
                self.history_map["ORD_SL_1"] = [{
                    "status": "OPEN", "filled_quantity": 150, "pending_quantity": 200, "average_price": 12.0,
                }]
                return "ORD_SL_1"
            self.orders_list.append({
                "order_id": "ORD_SL_2",
                "tradingsymbol": "BEL_PE",
                "exchange": "NFO",
                "transaction_type": "BUY",
                "quantity": int(kwargs.get("quantity", 150)),
                "product": "NRML",
                "variety": "regular",
                "status": "OPEN",
                "order_timestamp": datetime.now(ZoneInfo("Asia/Kolkata")),
            })
            raise OSError("read timed out after ack")

        def orders(self) -> List[Dict[str, Any]]:
            return list(self.orders_list)

        def order_history(self, order_id: str) -> List[Dict[str, Any]]:
            return list(self.history_map.get(order_id, []))

        def cancel_order(self, variety: str, order_id: str) -> None:
            return None

    # (a) Slice 1 partial (350@12) -> timeout after Slice 2 landed -> cancel -> restart with fresh OrderManager -> cumulative 500
    store = JsonStateStore(tmp_path / "state.json")
    slice_file = tmp_path / "slices.json"
    broker_a = SliceBrokerStub()
    om = OrderManager(mode="LIVE", kite=broker_a, product="NRML", slice_state_file=slice_file)
    om.set_lot_size(50)
    ex = HbStockExecutor(om, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=500, filled_qty=500, status="OPEN", entry_price=10.0, last_opt_ltp=14.0,
    )
    state = HbStockDeskState(mode="LIVE", positions={"BEL": pos})

    res = ex.exit_short_put(pos, state, 12.0, "TP_55PCT", broker_a)
    assert res.status == "UNRESOLVED"
    assert pos.unresolved_order_id == "ORD_SL_1"
    assert slice_file.exists()

    broker_a.history_map["ORD_SL_1"] = [{"status": "COMPLETE", "filled_quantity": 350, "pending_quantity": 0, "average_price": 12.0}]
    broker_a.history_map["ORD_SL_2"] = [{"status": "COMPLETE", "filled_quantity": 150, "pending_quantity": 0, "average_price": 16.0}]
    om_restart = OrderManager(mode="LIVE", kite=broker_a, product="NRML", slice_state_file=slice_file)
    ex_restart = HbStockExecutor(om_restart, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    ok, _ = ex_restart.reconcile_unresolved(pos, state, kite=broker_a)
    assert ok and pos.status == "CLOSED" and pos.exit_filled_qty == 500 and pos.filled_qty == 0
    assert pos.exit_price == pytest.approx((350 * 12.0 + 150 * 16.0) / 500.0, abs=1e-2)

    # (b) Real _handle_slice_error (3 slices [200, 200, 100]: slice 1 partial 150@12 + slice 2 open + slice 3 raises ->
    # temporary unresolved_recorded_qty=150; later slice 2 cancelled -> cumulative 150 without double-decrement!)
    monkeypatch.setattr("strategy.order_manager._FREEZE_QTY_BY_PREFIX", (("BEL", 200, True),))

    class ThreeSliceFailBroker(SliceBrokerStub):
        def place_order(self, **kwargs: Any) -> str:
            self.place_calls += 1
            if self.place_calls == 1:
                self.history_map["ORD_SL_1"] = [{
                    "status": "OPEN", "filled_quantity": 150, "pending_quantity": 50, "average_price": 12.0,
                }]
                return "ORD_SL_1"
            if self.place_calls == 2:
                self.history_map["ORD_SL_2"] = [{
                    "status": "OPEN", "filled_quantity": 0, "pending_quantity": 200, "average_price": 0.0,
                }]
                return "ORD_SL_2"
            raise OSError("slice 3 transport failure")

    store_b = JsonStateStore(tmp_path / "state_b.json")
    slice_file_b = tmp_path / "slices_b.json"
    broker_b = ThreeSliceFailBroker()
    om_b = OrderManager(mode="LIVE", kite=broker_b, product="NRML", slice_state_file=slice_file_b)
    om_b.set_lot_size(50)
    ex_b = HbStockExecutor(om_b, store_b, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_b = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=500, filled_qty=500, status="OPEN", entry_price=10.0, last_opt_ltp=14.0,
    )
    state_b = HbStockDeskState(mode="LIVE", positions={"BEL": pos_b})
    res_b = ex_b.exit_short_put(pos_b, state_b, 12.0, "TP_55PCT", broker_b)
    assert res_b.status == "UNRESOLVED"
    assert pos_b.exit_order_id == "ORD_SL_1"
    assert pos_b.unresolved_order_id == "UNCONFIRMED_EXIT"
    assert pos_b.exit_filled_qty == 150 and pos_b.filled_qty == 350

    broker_b.history_map["ORD_SL_1"] = [{"status": "CANCELLED", "filled_quantity": 150, "pending_quantity": 0, "average_price": 12.0}]
    broker_b.history_map["ORD_SL_2"] = [{"status": "CANCELLED", "filled_quantity": 0, "pending_quantity": 0, "average_price": 0.0}]
    broker_b.net_positions = [{"tradingsymbol": "BEL_PE", "quantity": -350}]
    om_b_restart = OrderManager(mode="LIVE", kite=broker_b, product="NRML", slice_state_file=slice_file_b)
    ok_b, _ = HbStockExecutor(om_b_restart, store_b, fill_timeout_sec=0.02, poll_sleep_sec=0.005).reconcile_unresolved(
        pos_b, state_b, kite=broker_b,
    )
    assert ok_b and pos_b.status == "OPEN" and pos_b.exit_filled_qty == 150 and pos_b.filled_qty == 350
    assert pos_b.unresolved_recorded_qty == 0 and pos_b.unresolved_order_id == "" and pos_b.exit_order_id == ""

    # (c) Zero average_price fallback on terminal reconciliation uses last_opt_ltp instead of 0.0
    pos_z = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=500, filled_qty=350, exit_filled_qty=150, exit_price=12.0,
        status="EXITING", entry_price=10.0, last_opt_ltp=14.0,
        unresolved_order_id="ORD_Z", unresolved_order_side="EXIT",
        unresolved_recorded_qty=150, unresolved_recorded_px=12.0,
    )
    state_z = HbStockDeskState(mode="LIVE", positions={"BEL": pos_z})
    broker_a.history_map["ORD_Z"] = [{"status": "COMPLETE", "filled_quantity": 500, "pending_quantity": 0, "average_price": 0.0}]
    ok_z, _ = HbStockExecutor(
        OrderManager(mode="LIVE", kite=broker_a, product="NRML"),
        JsonStateStore(tmp_path / "state_z.json"),
    ).reconcile_unresolved(pos_z, state_z, kite=broker_a)
    assert ok_z and pos_z.status == "CLOSED" and pos_z.exit_filled_qty == 500 and pos_z.filled_qty == 0
    assert pos_z.exit_price == pytest.approx(14.0, abs=1e-2)


def test_crash_on_exit_retry_and_market_escalation_does_not_double_apply_fills(tmp_path: Path) -> None:
    class SimulatedProcessCrash(BaseException):
        pass

    # 1. Attempt 1 partial 50/100 settled -> retry crash BEFORE Attempt 2 returns while -50 still open
    store1 = JsonStateStore(tmp_path / "state1.json")

    class CrashOnRetryOM(FakeOrderManager):
        def __init__(self) -> None:
            super().__init__(mode="LIVE")
            self.buy_calls = 0
            self.saved_during_retry: Dict[str, Any] = {}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.buy_calls += 1
            if self.buy_calls == 1:
                oid = "ORD_RETRY_1"
                self.orders[oid] = {"status": "CANCELLED", "filled_quantity": 50, "average_price": 10.0}
                return {"order_id": oid, "status": "OPEN", "filled_quantity": 0}
            self.saved_during_retry = store1.load() or {}
            raise SimulatedProcessCrash("process crash before Attempt 2 ack")

    om1 = CrashOnRetryOM()
    ex1 = HbStockExecutor(om1, store1, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos1 = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=100, filled_qty=100, status="OPEN", entry_price=15.0, last_opt_ltp=10.0,
    )
    state1 = HbStockDeskState(mode="LIVE", positions={"BEL": pos1})
    kite1 = FakeKite({}, [], [])
    kite1.positions = (  # type: ignore[method-assign]
        lambda: {"net": [{"tradingsymbol": "BEL_PE", "quantity": -100 if om1.buy_calls == 0 else -50}]}
    )

    with pytest.raises(SimulatedProcessCrash, match="process crash"):
        res_att1 = ex1.exit_short_put(pos1, state1, 10.0, "TP_55PCT", kite1)
        assert (
            res_att1.status == "PARTIAL"
            and pos1.status == "OPEN"
            and pos1.filled_qty == 50
            and pos1.exit_filled_qty == 50
            and pos1.exit_order_id == ""
        )
        ex1.exit_short_put(pos1, state1, 10.0, "TP_55PCT", kite1)

    saved1 = om1.saved_during_retry["positions"]["BEL"]
    assert saved1["status"] == "EXITING" and saved1["exit_order_id"] == ""
    assert saved1["filled_qty"] == 50 and saved1["exit_filled_qty"] == 50

    # Fresh restart still sees ORD_RETRY_1 in broker history; recovery must NOT replay it!
    om1_restart = FakeOrderManager(mode="LIVE")
    om1_restart.orders["ORD_RETRY_1"] = {"status": "CANCELLED", "filled_quantity": 50, "average_price": 10.0}
    kite1.net_positions = [{"tradingsymbol": "BEL_PE", "quantity": -50}]
    kite1.positions = lambda: {"net": list(kite1.net_positions)}  # type: ignore[method-assign]
    raw1 = store1.load()
    assert raw1 is not None
    state1_reloaded = HbStockDeskState.from_dict(raw1)
    pos1_reloaded = state1_reloaded.positions["BEL"]
    ok1, _ = HbStockExecutor(om1_restart, store1, fill_timeout_sec=0.02, poll_sleep_sec=0.005).recover_interrupted_order(
        pos1_reloaded, state1_reloaded, kite=kite1,
    )
    assert ok1 and pos1_reloaded.status == "OPEN"
    assert pos1_reloaded.filled_qty == 50 and pos1_reloaded.exit_filled_qty == 50
    assert pos1_reloaded.exit_order_id == "" and pos1_reloaded.unresolved_order_id == ""

    # 2. Crash mid-MARKET escalation after LIMIT partial 50/150 while status remained "EXITING"
    store2 = JsonStateStore(tmp_path / "state2.json")

    class CrashOnMarketOM(FakeOrderManager):
        def __init__(self) -> None:
            super().__init__(mode="LIVE")
            self.buy_calls = 0
            self.saved_during_market: Dict[str, Any] = {}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.buy_calls += 1
            if self.buy_calls == 1:
                oid = "ORD_LIM_1"
                self.orders[oid] = {"status": "CANCELLED", "filled_quantity": 50, "average_price": 62.0}
                return {"order_id": oid, "status": "OPEN", "filled_quantity": 0}
            self.saved_during_market = store2.load() or {}
            raise SimulatedProcessCrash("process crash mid-MARKET escalation")

    om2 = CrashOnMarketOM()
    ex2 = HbStockExecutor(om2, store2, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos2 = ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL_PE", strike=4000.0, expiry="2027-01-27",
        lot_size=50, target_qty=150, filled_qty=150, status="OPEN", entry_price=20.0,
        last_opt_ltp=65.0, pending_exit_reason="PREM_SL",
    )
    state2 = HbStockDeskState(mode="LIVE", positions={"HAL": pos2})
    kite2 = FakeKite({}, [], [])
    kite2.positions = (  # type: ignore[method-assign]
        lambda: {"net": [{"tradingsymbol": "HAL_PE", "quantity": -150 if om2.buy_calls == 0 else -100}]}
    )

    with pytest.raises(SimulatedProcessCrash, match="mid-MARKET"):
        ex2.exit_short_put(pos2, state2, 65.0, "PREM_SL", kite2)

    saved2 = om2.saved_during_market["positions"]["HAL"]
    assert saved2["status"] == "EXITING" and saved2["exit_order_id"] == ""
    assert saved2["filled_qty"] == 100 and saved2["exit_filled_qty"] == 50

    om2_restart = FakeOrderManager(mode="LIVE")
    om2_restart.orders["ORD_LIM_1"] = {"status": "CANCELLED", "filled_quantity": 50, "average_price": 62.0}
    kite2.net_positions = [{"tradingsymbol": "HAL_PE", "quantity": -100}]
    kite2.positions = lambda: {"net": list(kite2.net_positions)}  # type: ignore[method-assign]
    raw2 = store2.load()
    assert raw2 is not None
    state2_reloaded = HbStockDeskState.from_dict(raw2)
    pos2_reloaded = state2_reloaded.positions["HAL"]
    ok2, _ = HbStockExecutor(om2_restart, store2, fill_timeout_sec=0.02, poll_sleep_sec=0.005).recover_interrupted_order(
        pos2_reloaded, state2_reloaded, kite=kite2,
    )
    assert ok2 and pos2_reloaded.status == "OPEN"
    assert pos2_reloaded.filled_qty == 100 and pos2_reloaded.exit_filled_qty == 50
    assert pos2_reloaded.pending_exit_reason == "PREM_SL"


def test_reconcile_live_positions_already_flat_qty_and_managed_kite_order_margins_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from kite.client import ManagedKiteClient
    from strategy.protocols import MarginEstimator, PositionBook, QuoteFeed

    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("11:30", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=25)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[
            UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=rows[-1]["close"], lot_size=500),
            UniverseStock(symbol="INFY", nse_token=102, beta60=1.5, avg_turnover_cr=500.0, last_close=rows[-1]["close"], lot_size=400),
            UniverseStock(symbol="HAL", nse_token=103, beta60=1.5, avg_turnover_cr=500.0, last_close=rows[-1]["close"], lot_size=400),
        ],
    ).to_dict())

    # 1. _reconcile_live_positions: empty net defers once, closes on 2nd with pending_exit_reason,
    # leaves ENTERING/EXITING alone, syncs partial qty, and blocks same-day re-entry
    state_store = JsonStateStore(tmp_path / "state_rec.json")
    state_store.save(HbStockDeskState(mode="LIVE", positions={
        "ENT": ShortPutPosition(underlying="ENT", opt_tsym="NFO:ENT_PE", strike=100.0, expiry=expiry_d.isoformat(), lot_size=100, target_qty=100, filled_qty=0, status="ENTERING", entry_order_id="E1"),
        "EXT": ShortPutPosition(underlying="EXT", opt_tsym="NFO:EXT_PE", strike=100.0, expiry=expiry_d.isoformat(), lot_size=100, target_qty=100, filled_qty=100, status="EXITING", exit_order_id="X1"),
        "BEL": ShortPutPosition(underlying="BEL", opt_tsym="NFO:BEL_PE", strike=round(rows[-1]["close"] * 0.96, 1), expiry=expiry_d.isoformat(), lot_size=500, target_qty=500, filled_qty=500, status="OPEN", entry_price=12.0, last_opt_ltp=8.0, pending_exit_reason="PREM_SL", nse_token=101),
        "INFY": ShortPutPosition(underlying="INFY", opt_tsym="NFO:INFY_PE", strike=round(rows[-1]["close"] * 0.96, 1), expiry=expiry_d.isoformat(), lot_size=400, target_qty=400, filled_qty=400, status="OPEN", entry_price=14.0, last_opt_ltp=7.0, nse_token=102),
    }).to_dict())
    cfg = HbStockSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_rec.json"), universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger_rec.csv"),
    )
    kite = FakeKite({101: rows, 102: rows, 103: rows}, [], [])
    kite.net_positions = []
    desk = HbStockSellerDesk(
        kite=kite, order_manager=FakeOrderManager("LIVE"), config=cfg, notifier=FakeNotifier(),
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    desk._reconcile_live_positions()
    assert "BEL" in desk.state.positions and "INFY" in desk.state.positions

    kite.net_positions = [{"exchange": "NFO", "tradingsymbol": "INFY_PE", "quantity": -200}]
    desk._reconcile_live_positions()
    assert "ENT" in desk.state.positions and "EXT" in desk.state.positions
    assert "BEL" not in desk.state.positions
    assert desk.state.closed_trades[-1]["underlying"] == "BEL"
    assert desk.state.closed_trades[-1]["reason"] == "PREM_SL"
    assert desk.state.positions["INFY"].filled_qty == 200

    # Verify same-day re-entry of BEL is blocked on desk.step()
    kite.ltp_map.update({
        "NSE:INFY": rows[-1]["close"], "NFO:INFY_PE": 7.0,
        "NSE:BEL": rows[-1]["close"], "NSE:HAL": rows[-1]["close"],
    })
    kite.quote_map["NFO:INFY_PE"] = {"last_price": 7.0, "oi": 100, "depth": {"buy": [{"price": 7.0}], "sell": [{"price": 7.1}]}}
    kite.positions = lambda: {"net": [{"exchange": "NFO", "tradingsymbol": "INFY_PE", "quantity": -200}]}  # type: ignore[method-assign]
    desk.state.positions.pop("ENT")
    desk.state.positions.pop("EXT")
    step_res = desk.step()
    assert "BEL" not in desk.state.positions
    assert all(e.get("symbol") != "BEL" for e in step_res.get("entry_events", []))

    # 2. ALREADY_FLAT end-to-end through desk.step() uses pre_exit_qty=400 for est_pnl (not 1 or target_qty=500)
    notifier_af = FakeNotifier()
    state_af = JsonStateStore(tmp_path / "state_af.json")
    state_af.save(HbStockDeskState(mode="LIVE", positions={
        "HAL": ShortPutPosition(
            underlying="HAL", opt_tsym="NFO:HAL_PE", strike=round(rows[-1]["close"] * 0.96, 1),
            expiry=expiry_d.isoformat(), lot_size=100, target_qty=500, filled_qty=400,
            status="OPEN", entry_price=15.0, last_opt_ltp=1.0, nse_token=103,
            entry_time=(eval_dt - timedelta(days=1)).isoformat(timespec="seconds"),
        ),
    }).to_dict())
    cfg_af = HbStockSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_af.json"), universe_file=str(tmp_path / "uni.json"),
        ledger_file=str(tmp_path / "ledger_af.csv"),
    )
    kite_af = FakeKite({103: rows}, [], [])
    kite_af.ltp_map["NSE:HAL"] = rows[-1]["close"]
    kite_af.quote_map["NFO:HAL_PE"] = {"last_price": 1.0, "oi": 100, "depth": {"buy": [{"price": 0.95}], "sell": [{"price": 1.0}]}}
    pos_calls = {"n": 0}

    def _positions_flip_flat() -> Dict[str, Any]:
        pos_calls["n"] += 1
        if pos_calls["n"] == 1:
            return {"net": [{"exchange": "NFO", "tradingsymbol": "HAL_PE", "quantity": -400}]}
        return {"net": [{"exchange": "NFO", "tradingsymbol": "OTHER", "quantity": -10}]}

    kite_af.positions = _positions_flip_flat  # type: ignore[method-assign]
    desk_af = HbStockSellerDesk(
        kite=kite_af, order_manager=FakeOrderManager("LIVE"), config=cfg_af, notifier=notifier_af,
        state_store=state_af, universe_manager=HighBetaUniverseManager(kite_af, cfg_af, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    af_res = desk_af.step()
    assert len(af_res["exit_events"]) == 1
    assert any("ALREADY_FLAT" in str(ev.values()) for ev in af_res["exit_events"])
    assert "HAL" not in desk_af.state.positions
    assert any(("5,600" in m or "5600" in m) for m in notifier_af.messages)
    assert desk_af.state.closed_trades[-1]["underlying"] == "HAL"

    # 3. ManagedKiteClient.order_margins() satisfies Protocol checks and refreshes token via _invoke_safe
    class RawMarginKite:
        def __init__(self) -> None:
            self.access_token = "OLD_TOKEN"

        def set_access_token(self, token: str) -> None:
            self.access_token = token

        def profile(self) -> Dict[str, Any]:
            return {"user_id": "U1"}

        def ltp(self, instruments: Any) -> Dict[str, Any]:
            return {}

        def quote(self, instruments: Any) -> Dict[str, Any]:
            return {}

        def ohlc(self, instruments: Any) -> Dict[str, Any]:
            return {}

        def historical_data(self, *args: Any, **kwargs: Any) -> List[Any]:
            return []

        def instruments(self, *args: Any, **kwargs: Any) -> List[Any]:
            return []

        def positions(self) -> Dict[str, Any]:
            return {"net": []}

        def orders(self) -> List[Any]:
            return []

        def order_history(self, order_id: str) -> List[Any]:
            return []

        def trades(self) -> List[Any]:
            return []

        def margins(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            return {}

        def order_margins(self, params: Any) -> List[Dict[str, Any]]:
            if self.access_token != "NEW_TOKEN":
                raise TokenException("token is invalid")
            return [{"total": 142000.0}]

    raw_k = RawMarginKite()
    managed = ManagedKiteClient(raw_k, api_key="KEY1", access_token="OLD_TOKEN", needs_validation=False)
    assert isinstance(managed, PositionBook)
    assert isinstance(managed, MarginEstimator)
    assert isinstance(managed, QuoteFeed)
    monkeypatch.setattr("kite.client.interprocess_auth_lock", lambda *a, **k: nullcontext())
    monkeypatch.setattr("kite.client.load_shared_session", lambda *a, **k: {})
    monkeypatch.setattr("kite.client.save_shared_session", lambda *a, **k: True)
    monkeypatch.setattr("kite.client.load_config", lambda *a, **k: SimpleNamespace(api_key="KEY1", access_token="OLD_TOKEN", user_id="U1"))
    monkeypatch.setattr("kite.client.login_with_totp", lambda *a, **k: "NEW_TOKEN")
    assert managed.order_margins([{"tradingsymbol": "HAL_PE"}]) == [{"total": 142000.0}]
    assert raw_k.access_token == "NEW_TOKEN"


def test_unconfirmed_working_orders_cancelled_before_settlement_and_single_snapshot(tmp_path: Path) -> None:
    rows = _make_daily_records(250, rally=True)
    eval_dt = datetime.combine(pd.Timestamp(rows[-1]["date"]).date(), datetime.strptime("11:30", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=25)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    # Scenario A: UNCONFIRMED_ENTRY with a resting OPEN SELL order must cancel and wait before ABORTED
    uni_store = JsonStateStore(tmp_path / "uni_unconf.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[
            UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=rows[-1]["close"], lot_size=150),
            UniverseStock(symbol="HAL", nse_token=102, beta60=1.5, avg_turnover_cr=500.0, last_close=rows[-1]["close"], lot_size=150),
        ],
    ).to_dict())

    class OrderBookKite(FakeKite):
        def __init__(self) -> None:
            super().__init__({101: rows, 102: rows}, [], [])
            self.broker_orders: List[Dict[str, Any]] = []

        def orders(self) -> List[Dict[str, Any]]:
            return [dict(r) for r in self.broker_orders]

    class CancellingOM(FakeOrderManager):
        def __init__(self, kite_ref: OrderBookKite) -> None:
            super().__init__(mode="LIVE")
            self.kite_ref = kite_ref
            self.confirm_cancel = False
            self.cancelled_ids: List[str] = []

        def cancel_order(self, order_id: str) -> bool:
            self.cancelled_ids.append(order_id)
            ok = super().cancel_order(order_id)
            if self.confirm_cancel:
                for row in self.kite_ref.broker_orders:
                    if str(row.get("order_id")) == order_id:
                        row["status"] = "CANCELLED"
            return ok

    state_a = JsonStateStore(tmp_path / "state_ua.json")
    state_a.save(HbStockDeskState(mode="LIVE", positions={
        "BEL": ShortPutPosition(
            underlying="BEL", opt_tsym="NFO:BEL_PE", strike=round(rows[-1]["close"] * 0.96, 1),
            expiry=expiry_d.isoformat(), lot_size=150, target_qty=150, filled_qty=0, status="ENTERING",
            unresolved_order_id="UNCONFIRMED_ENTRY", unresolved_order_side="ENTRY", nse_token=101,
        ),
    }).to_dict())
    kite_a = OrderBookKite()
    kite_a.broker_orders = [{
        "order_id": "ORD_OPEN_SELL", "tradingsymbol": "BEL_PE", "transaction_type": "SELL",
        "product": "NRML", "status": "OPEN",
    }]
    kite_a.net_positions = [{"exchange": "NFO", "tradingsymbol": "OTHER", "quantity": -10}]
    kite_a.ltp_map["NSE:BEL"] = rows[-1]["close"]
    om_a = CancellingOM(kite_a)
    cfg_a = HbStockSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_ua.json"), universe_file=str(tmp_path / "uni_unconf.json"),
        ledger_file=str(tmp_path / "ledger_ua.csv"),
    )
    desk_a = HbStockSellerDesk(
        kite=kite_a, order_manager=om_a, config=cfg_a, notifier=FakeNotifier(),
        state_store=state_a, universe_manager=HighBetaUniverseManager(kite_a, cfg_a, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    res_a1 = desk_a.step()
    assert "ORD_OPEN_SELL" in om_a.cancelled_ids
    assert "BEL" in desk_a.state.positions and desk_a.state.positions["BEL"].status == "ENTERING"
    assert any(ev.get("action") == "UNRESOLVED" for ev in res_a1["exit_events"])

    om_a.confirm_cancel = True
    res_a2 = desk_a.step()
    assert "BEL" not in desk_a.state.positions
    assert any(ev.get("action") == "ENTRY_ABORTED_RECONCILED" for ev in res_a2["exit_events"])

    # Scenario B: UNCONFIRMED_EXIT with resting OPEN BUY must cancel & wait, preventing double buyback
    state_b = JsonStateStore(tmp_path / "state_ub.json")
    state_b.save(HbStockDeskState(mode="LIVE", positions={
        "HAL": ShortPutPosition(
            underlying="HAL", opt_tsym="NFO:HAL_PE", strike=round(rows[-1]["close"] * 0.96, 1),
            expiry=expiry_d.isoformat(), lot_size=150, target_qty=150, filled_qty=150,
            status="EXITING", entry_price=10.0, last_opt_ltp=35.0, nse_token=102,
            pending_exit_reason="PREM_SL", unresolved_order_id="UNCONFIRMED_EXIT", unresolved_order_side="EXIT",
        ),
    }).to_dict())
    kite_b = OrderBookKite()
    kite_b.broker_orders = [{
        "order_id": "ORD_OPEN_BUY", "tradingsymbol": "HAL_PE", "transaction_type": "BUY",
        "product": "NRML", "status": "OPEN",
    }]
    kite_b.net_positions = [{"exchange": "NFO", "tradingsymbol": "HAL_PE", "quantity": -150}]
    kite_b.ltp_map.update({"NSE:HAL": rows[-1]["close"], "NFO:HAL_PE": 35.0})
    kite_b.quote_map["NFO:HAL_PE"] = {"last_price": 35.0, "oi": 200, "depth": {"buy": [{"price": 34.5}], "sell": [{"price": 35.0}]}}
    om_b = CancellingOM(kite_b)
    cfg_b = HbStockSellerConfig(
        mode="LIVE", prem_sl_mult=3.0, ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_ub.json"), universe_file=str(tmp_path / "uni_unconf.json"),
        ledger_file=str(tmp_path / "ledger_ub.csv"),
    )
    desk_b = HbStockSellerDesk(
        kite=kite_b, order_manager=om_b, config=cfg_b, notifier=FakeNotifier(),
        state_store=state_b, universe_manager=HighBetaUniverseManager(kite_b, cfg_b, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    desk_b.step()
    assert "ORD_OPEN_BUY" in om_b.cancelled_ids
    assert len([c for c in om_b.calls if c[0] == "BUY"]) == 0
    assert desk_b.state.positions["HAL"].status == "EXITING"

    om_b.confirm_cancel = True
    res_b2 = desk_b.step()
    assert "HAL" not in desk_b.state.positions
    assert len([c for c in om_b.calls if c[0] == "BUY"]) == 1
    assert res_b2["exit_events"][0]["reason"] == "PREM_SL"

    # Scenario C: _reconcile_unconfirmed_via_positions uses a single positions() snapshot (no 2nd call)
    single_calls = {"n": 0}

    def _single_pos_snapshot() -> Dict[str, Any]:
        single_calls["n"] += 1
        if single_calls["n"] > 1:
            raise AssertionError("reconcile called kite.positions() more than once!")
        return {"net": [{"tradingsymbol": "OTHER", "quantity": -10}]}

    kite_s = OrderBookKite()
    kite_s.positions = _single_pos_snapshot  # type: ignore[method-assign]
    pos_s = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=150, target_qty=150, filled_qty=150, status="EXITING", entry_price=10.0,
        last_opt_ltp=5.0, unresolved_order_id="UNCONFIRMED_EXIT", unresolved_order_side="EXIT",
    )
    state_s = HbStockDeskState(mode="LIVE", positions={"BEL": pos_s})
    ok_s, _ = HbStockExecutor(FakeOrderManager("LIVE"), JsonStateStore(tmp_path / "state_us.json")).reconcile_unresolved(
        pos_s, state_s, kite=kite_s,
    )
    assert ok_s and pos_s.status == "CLOSED" and single_calls["n"] == 1


def test_desk_reconcile_two_empty_polls_new_client_session_refresh_closed_deferral_and_nse_eq_filter(
    tmp_path: Path,
) -> None:
    rows_crash = _make_daily_records(250, rally=True)
    # Force last bar close well below EMA20_low so rotated nse_token=0 fallback triggers EMA20_LOW_SL
    rows_crash[-1]["close"] = round(rows_crash[-2]["close"] * 0.80, 2)
    rows_crash[-1]["low"] = rows_crash[-1]["close"] * 0.99
    eval_dt = datetime.combine(pd.Timestamp(rows_crash[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_d = eval_dt.date() + timedelta(days=25)
    while expiry_d.weekday() != 1:
        expiry_d += timedelta(days=1)

    uni_store = JsonStateStore(tmp_path / "uni_dec.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="OTHER", nse_token=999, beta60=1.2, avg_turnover_cr=500.0, last_close=100.0, lot_size=500)],
    ).to_dict())

    # Scenario A: session_refresher returning a NEW client object fixes bound self.kite.positions retry & _call_kite unresolved
    kite_new = FakeKite({101: rows_crash}, [], [])
    kite_new.net_positions = [{"exchange": "NFO", "tradingsymbol": "BEL_PE", "quantity": -150}]

    class ExpiredPositionsKite(FakeKite):
        def positions(self) -> Dict[str, Any]:
            raise TokenException("session expired")

    kite_old = ExpiredPositionsKite({101: rows_crash}, [], [])
    state_a = JsonStateStore(tmp_path / "state_ra.json")
    state_a.save(HbStockDeskState(mode="LIVE", positions={
        "BEL": ShortPutPosition(
            underlying="BEL", opt_tsym="NFO:BEL_PE", strike=round(rows_crash[-1]["close"] * 0.96, 1),
            expiry=expiry_d.isoformat(), lot_size=150, target_qty=150, filled_qty=150, status="OPEN",
            entry_price=12.0, last_opt_ltp=8.0, nse_token=101,
        ),
    }).to_dict())
    cfg_a = HbStockSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_ra.json"), universe_file=str(tmp_path / "uni_dec.json"),
        ledger_file=str(tmp_path / "ledger_ra.csv"),
    )
    om_a = FakeOrderManager("LIVE")
    om_a.kite = kite_old
    refresh_calls = {"n": 0}

    def _refresher(cur_kite: Any, force_login: bool = False) -> FakeKite:
        refresh_calls["n"] += 1
        return kite_new

    desk_a = HbStockSellerDesk(
        kite=kite_old, order_manager=om_a, config=cfg_a, notifier=FakeNotifier(),
        state_store=state_a, universe_manager=HighBetaUniverseManager(kite_old, cfg_a, state_store=uni_store),
        session_refresher=_refresher, now_fn=lambda: eval_dt,
    )
    desk_a._reconcile_live_positions()
    assert refresh_calls["n"] == 1
    assert desk_a.kite is kite_new and om_a.kite is kite_new and desk_a.universe_manager.kite is kite_new
    assert desk_a.state.positions["BEL"].filled_qty == 150

    # Also verify _monitor_open_positions wraps reconcile_unresolved in _call_kite (TokenException inside reconcile_unresolved!)
    kite_u1 = FakeKite({101: rows_crash}, [], [])
    kite_u1.ltp_map.update({"NSE:BEL": rows_crash[-1]["close"], "NFO:BEL_PE": 10.0})
    kite_u1.quote_map["NFO:BEL_PE"] = {"last_price": 10.0, "oi": 200, "depth": {"buy": [{"price": 9.8}], "sell": [{"price": 10.0}]}}
    u1_pos_calls = {"n": 0}

    def _u1_positions() -> Dict[str, Any]:
        u1_pos_calls["n"] += 1
        if u1_pos_calls["n"] == 1:
            return {"net": [{"exchange": "NFO", "tradingsymbol": "BEL_PE", "quantity": -150}]}
        raise TokenException("expired in unresolved")

    kite_u1.positions = _u1_positions  # type: ignore[method-assign]
    kite_u2 = FakeKite({101: rows_crash}, [], [])
    kite_u2.net_positions = [{"exchange": "NFO", "tradingsymbol": "BEL_PE", "quantity": -150}]
    kite_u2.ltp_map.update({"NSE:BEL": rows_crash[-1]["close"], "NFO:BEL_PE": 10.0})
    kite_u2.quote_map["NFO:BEL_PE"] = {"last_price": 10.0, "oi": 200, "depth": {"buy": [{"price": 9.8}], "sell": [{"price": 10.0}]}}
    state_u = JsonStateStore(tmp_path / "state_ru.json")
    state_u.save(HbStockDeskState(mode="LIVE", positions={
        "BEL": ShortPutPosition(
            underlying="BEL", opt_tsym="NFO:BEL_PE", strike=round(rows_crash[-1]["close"] * 0.96, 1),
            expiry=expiry_d.isoformat(), lot_size=150, target_qty=150, filled_qty=150, status="EXITING",
            entry_price=12.0, last_opt_ltp=10.0, nse_token=101,
            unresolved_order_id="UNCONFIRMED_EXIT", unresolved_order_side="EXIT",
        ),
    }).to_dict())
    cfg_u = HbStockSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_ru.json"), universe_file=str(tmp_path / "uni_dec.json"),
        ledger_file=str(tmp_path / "ledger_ru.csv"),
    )
    u_ref_calls = {"n": 0}

    def _u_refresher(cur_kite: Any, force_login: bool = False) -> FakeKite:
        u_ref_calls["n"] += 1
        return kite_u2

    desk_u = HbStockSellerDesk(
        kite=kite_u1, order_manager=FakeOrderManager("LIVE"), config=cfg_u, notifier=FakeNotifier(),
        state_store=state_u, universe_manager=HighBetaUniverseManager(kite_u1, cfg_u, state_store=uni_store),
        session_refresher=_u_refresher, now_fn=lambda: eval_dt,
    )
    res_u = desk_u.step()
    assert u1_pos_calls["n"] == 2 and u_ref_calls["n"] == 1
    assert desk_u.kite is kite_u2
    assert "BEL" not in desk_u.state.positions
    assert res_u["exit_events"][0]["reason"] == "EMA20_LOW_SL"

    # Scenario B & C: 2 consecutive empty net=[] polls close OPEN but defer ENTERING/EXITING/CLOSED/ABORTED;
    # plus legacy nse_token=0 rotated-out stock ignores NFO/FUT row and selects NSE/EQ row
    class MixedInstKite(FakeKite):
        def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
            if exchange == "NSE":
                return [
                    {"tradingsymbol": "BEL", "segment": "NFO", "instrument_type": "FUT", "instrument_token": 999999},
                    {"tradingsymbol": "BEL", "segment": "NSE", "instrument_type": "EQ", "instrument_token": 101},
                ]
            return []

    kite_b = MixedInstKite({101: rows_crash}, [], [])
    kite_b.net_positions = []
    state_b = JsonStateStore(tmp_path / "state_rb.json")
    state_b.save(HbStockDeskState(mode="LIVE", positions={
        "OPEN_S": ShortPutPosition(underlying="OPEN_S", opt_tsym="NFO:OPEN_S_PE", strike=100.0, expiry=expiry_d.isoformat(), lot_size=100, target_qty=100, filled_qty=100, status="OPEN", entry_price=10.0),
        "ENT_S": ShortPutPosition(underlying="ENT_S", opt_tsym="NFO:ENT_S_PE", strike=100.0, expiry=expiry_d.isoformat(), lot_size=100, target_qty=100, filled_qty=0, status="ENTERING", entry_order_id="E1"),
        "EXT_S": ShortPutPosition(underlying="EXT_S", opt_tsym="NFO:EXT_S_PE", strike=100.0, expiry=expiry_d.isoformat(), lot_size=100, target_qty=100, filled_qty=100, status="EXITING", exit_order_id="X1"),
        "CL_S": ShortPutPosition(underlying="CL_S", opt_tsym="NFO:CL_S_PE", strike=100.0, expiry=expiry_d.isoformat(), lot_size=100, target_qty=100, filled_qty=0, exit_filled_qty=100, status="CLOSED", entry_price=10.0, exit_price=4.0, pending_exit_reason="TP_60PCT"),
        "AB_S": ShortPutPosition(underlying="AB_S", opt_tsym="NFO:AB_S_PE", strike=100.0, expiry=expiry_d.isoformat(), lot_size=100, target_qty=100, filled_qty=0, status="ABORTED"),
    }).to_dict())
    cfg_b = HbStockSellerConfig(
        mode="LIVE", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_rb.json"), universe_file=str(tmp_path / "uni_dec.json"),
        ledger_file=str(tmp_path / "ledger_rb.csv"),
    )
    desk_b = HbStockSellerDesk(
        kite=kite_b, order_manager=FakeOrderManager("LIVE"), config=cfg_b, notifier=FakeNotifier(),
        state_store=state_b, universe_manager=HighBetaUniverseManager(kite_b, cfg_b, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    # Non-empty net_positions closes OPEN_S but defers ENTERING/EXITING/CLOSED/ABORTED
    kite_b.net_positions = [{"exchange": "NFO", "tradingsymbol": "OTHER", "quantity": -10}]
    desk_b._reconcile_live_positions()
    assert "OPEN_S" not in desk_b.state.positions
    assert {"ENT_S", "EXT_S", "CL_S", "AB_S"}.issubset(desk_b.state.positions.keys())

    # 2 consecutive empty net=[] polls close OPEN_S2 only on Poll 2 while still deferring ENTERING/EXITING/CLOSED/ABORTED
    desk_b.state.positions["OPEN_S2"] = ShortPutPosition(
        underlying="OPEN_S2", opt_tsym="NFO:OPEN_S2_PE", strike=100.0, expiry=expiry_d.isoformat(),
        lot_size=100, target_qty=100, filled_qty=100, status="OPEN", entry_price=10.0,
    )
    kite_b.net_positions = []
    desk_b._reconcile_live_positions()
    assert "OPEN_S2" in desk_b.state.positions
    desk_b._reconcile_live_positions()
    assert "OPEN_S2" not in desk_b.state.positions
    assert desk_b.state.closed_trades[-1]["reason"] == "RECONCILED_FLAT"
    assert {"ENT_S", "EXT_S", "CL_S", "AB_S"}.issubset(desk_b.state.positions.keys())

    # Legacy nse_token=0 NSE/EQ resolution on rotated-out stock triggers EMA20_LOW_SL (not 999999!)
    state_tok = JsonStateStore(tmp_path / "state_tok.json")
    state_tok.save(HbStockDeskState(mode="PAPER", positions={
        "BEL": ShortPutPosition(
            underlying="BEL", opt_tsym="NFO:BEL_PE", strike=round(rows_crash[-1]["close"] * 0.96, 1),
            expiry=expiry_d.isoformat(), lot_size=150, target_qty=150, filled_qty=150, status="OPEN",
            entry_price=12.0, last_opt_ltp=10.0, nse_token=0,
        ),
    }).to_dict())
    kite_b.ltp_map.update({"NSE:BEL": rows_crash[-1]["close"], "NFO:BEL_PE": 10.0})
    kite_b.quote_map["NFO:BEL_PE"] = {"last_price": 10.0, "oi": 200, "depth": {"buy": [{"price": 9.8}], "sell": [{"price": 10.0}]}}
    cfg_tok = HbStockSellerConfig(
        mode="PAPER", ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state_tok.json"), universe_file=str(tmp_path / "uni_dec.json"),
        ledger_file=str(tmp_path / "ledger_tok.csv"),
    )
    res_tok = HbStockSellerDesk(
        kite=kite_b, order_manager=FakeOrderManager("PAPER"), config=cfg_tok, notifier=FakeNotifier(),
        state_store=state_tok, universe_manager=HighBetaUniverseManager(kite_b, cfg_tok, state_store=uni_store),
        now_fn=lambda: eval_dt,
    ).step()
    assert res_tok["exit_events"][0]["reason"] == "EMA20_LOW_SL"
    raw_tok = state_tok.load()
    assert raw_tok is not None and "BEL" not in raw_tok["positions"]


def test_multislice_unconfirmed_submit_token_error_backout_math_nonurgent_clear_and_entry_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from strategy.order_manager import OrderManager

    monkeypatch.setattr("strategy.order_manager._FREEZE_QTY_BY_PREFIX", (("BEL", 200, True),))

    class MultiSliceTimeoutBroker:
        VARIETY_REGULAR = "regular"
        PRODUCT_NRML = "NRML"
        VALIDITY_DAY = "DAY"
        ORDER_TYPE_LIMIT = "LIMIT"
        ORDER_TYPE_MARKET = "MARKET"
        TRANSACTION_TYPE_BUY = "BUY"
        TRANSACTION_TYPE_SELL = "SELL"

        def __init__(self, mode_case: str) -> None:
            self.mode_case = mode_case
            self.place_calls = 0
            self.cancelled: List[str] = []
            self.orders_rows: List[Dict[str, Any]] = []
            self.history_map: Dict[str, List[Dict[str, Any]]] = {}
            self.net_positions: List[Dict[str, Any]] = [{"tradingsymbol": "BEL_PE", "quantity": -500}]

        def positions(self) -> Dict[str, Any]:
            return {"net": list(self.net_positions)}

        def orders(self) -> List[Dict[str, Any]]:
            return list(self.orders_rows)

        def order_history(self, order_id: str) -> List[Dict[str, Any]]:
            return list(self.history_map.get(order_id, []))

        def cancel_order(self, variety: str, order_id: str) -> None:
            self.cancelled.append(order_id)
            for row in self.orders_rows:
                if str(row.get("order_id")) == order_id:
                    row["status"] = "CANCELLED"

        def place_order(self, **kwargs: Any) -> str:
            self.place_calls += 1
            if self.mode_case == "unconfirmed_slice3":
                if self.place_calls == 1:
                    self.history_map["ORD_S1"] = [{"status": "OPEN", "filled_quantity": 150, "pending_quantity": 50, "average_price": 12.0}]
                    return "ORD_S1"
                if self.place_calls == 2:
                    self.history_map["ORD_S2"] = [{"status": "OPEN", "filled_quantity": 0, "pending_quantity": 200, "average_price": 0.0}]
                    return "ORD_S2"
                raise TimeoutError("Read timed out")
            if self.mode_case == "token_slice2":
                if self.place_calls == 1:
                    self.history_map["ORD_T1"] = [{"status": "OPEN", "filled_quantity": 150, "pending_quantity": 50, "average_price": 12.0}]
                    return "ORD_T1"
                raise TokenException("token expired on slice 2")
            # entry_rollback: [200, 200]
            if self.place_calls == 1:
                self.history_map["ORD_E1"] = [{"status": "OPEN", "filled_quantity": 0, "pending_quantity": 200, "average_price": 0.0}]
                self.orders_rows.append({"order_id": "ORD_E1", "tradingsymbol": "BEL_PE", "transaction_type": "SELL", "product": "NRML", "status": "OPEN"})
                return "ORD_E1"
            raise OSError("entry slice 2 transport failure")

    # Scenario A: Slice 3 timeout triggers unconfirmed_submit=True WITHOUT losing ORD_S1, plus non-urgent reason clears on settle
    store_a = JsonStateStore(tmp_path / "state_ms_a.json")
    slice_a = tmp_path / "slices_ms_a.json"
    br_a = MultiSliceTimeoutBroker("unconfirmed_slice3")
    om_a = OrderManager(mode="LIVE", kite=br_a, product="NRML", slice_state_file=slice_a)
    om_a.set_lot_size(50)
    ex_a = HbStockExecutor(om_a, store_a, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_a = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=500, filled_qty=500, status="OPEN", entry_price=10.0, last_opt_ltp=14.0,
    )
    state_a = HbStockDeskState(mode="LIVE", positions={"BEL": pos_a})
    res_a = ex_a.exit_short_put(pos_a, state_a, 12.0, "TP_55PCT", br_a)
    assert res_a.status == "UNRESOLVED"
    assert pos_a.exit_order_id == "ORD_S1"
    assert pos_a.unresolved_order_id == "UNCONFIRMED_EXIT"
    assert pos_a.exit_filled_qty == 150 and pos_a.filled_qty == 350 and pos_a.pending_exit_reason == "TP_55PCT"

    # Unacked Slice 3 had filled 100 on the broker (remaining net = -250), and ORD_S1/S2 cancelled
    br_a.net_positions = [{"tradingsymbol": "BEL_PE", "quantity": -250}]
    ok_a, _ = ex_a.reconcile_unresolved(pos_a, state_a, kite=br_a)
    assert ok_a and pos_a.status == "OPEN"
    assert pos_a.filled_qty == 250 and pos_a.exit_filled_qty == 250
    assert pos_a.unresolved_order_id == "" and pos_a.exit_order_id == "" and pos_a.pending_exit_reason == ""

    # Scenario B: Mid-slice TokenException preserves slice fills & IDs before propagating
    store_b = JsonStateStore(tmp_path / "state_ms_b.json")
    br_b = MultiSliceTimeoutBroker("token_slice2")
    monkeypatch.setattr("kite.client.ensure_kite_session", lambda kite, force_login=False: kite)
    om_b = OrderManager(mode="LIVE", kite=br_b, product="NRML", slice_state_file=tmp_path / "slices_ms_b.json")
    om_b.set_lot_size(50)
    ex_b = HbStockExecutor(om_b, store_b, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_b = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=500, filled_qty=500, status="OPEN", entry_price=10.0, last_opt_ltp=14.0,
    )
    state_b = HbStockDeskState(mode="LIVE", positions={"BEL": pos_b})
    with pytest.raises(TokenException):
        ex_b.exit_short_put(pos_b, state_b, 12.0, "PREM_SL", br_b)
    raw_b = store_b.load()
    assert raw_b is not None
    persisted_b = raw_b["positions"]["BEL"]
    assert persisted_b["exit_order_id"] == "ORD_T1" and persisted_b["unresolved_order_id"] == "ORD_T1"
    assert persisted_b["exit_filled_qty"] == 150 and persisted_b["unresolved_recorded_qty"] == 150

    # Scenario C: prior_qty > 0 back-out arithmetic AND filled == unresolved_recorded_qty updated average_price (Low #8)
    om_c = FakeOrderManager("LIVE")
    ex_c = HbStockExecutor(om_c, JsonStateStore(tmp_path / "state_ms_c.json"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_c1 = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=500, filled_qty=250, exit_filled_qty=250, exit_price=11.2,
        status="EXITING", entry_price=10.0, pending_exit_reason="TP_55PCT",
        unresolved_order_id="ORD_C1", unresolved_order_side="EXIT",
        unresolved_recorded_qty=150, unresolved_recorded_px=12.0,
    )
    om_c.orders["ORD_C1"] = {"status": "COMPLETE", "filled_quantity": 400, "average_price": 15.0}
    ok_c1, _ = ex_c.reconcile_unresolved(pos_c1, HbStockDeskState(mode="LIVE", positions={"BEL": pos_c1}), kite=FakeKite({}, [], []))
    assert ok_c1 and pos_c1.status == "CLOSED" and pos_c1.exit_filled_qty == 500 and pos_c1.filled_qty == 0
    assert pos_c1.exit_price == pytest.approx((100 * 10.0 + 400 * 15.0) / 500.0, abs=1e-2)

    pos_c2 = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=500, filled_qty=350, exit_filled_qty=150, exit_price=12.0,
        status="EXITING", entry_price=10.0, pending_exit_reason="TP_55PCT",
        unresolved_order_id="ORD_C2", unresolved_order_side="EXIT",
        unresolved_recorded_qty=150, unresolved_recorded_px=12.0,
    )
    om_c.orders["ORD_C2"] = {"status": "CANCELLED", "filled_quantity": 150, "average_price": 13.5}
    ok_c2, _ = ex_c.reconcile_unresolved(pos_c2, HbStockDeskState(mode="LIVE", positions={"BEL": pos_c2}), kite=FakeKite({}, [], []))
    assert ok_c2 and pos_c2.status == "OPEN" and pos_c2.exit_filled_qty == 150 and pos_c2.filled_qty == 350
    assert pos_c2.exit_price == pytest.approx(13.5, abs=1e-2)
    assert pos_c2.pending_exit_reason == ""

    # Scenario E: Real OrderManager.sell() multi-slice rollback on enter_short_put -> ABORTED cleanly
    br_e = MultiSliceTimeoutBroker("entry_rollback")
    br_e.net_positions = [{"exchange": "NFO", "tradingsymbol": "OTHER", "quantity": -10}]
    om_e = OrderManager(mode="LIVE", kite=br_e, product="NRML", slice_state_file=tmp_path / "slices_ms_e.json")
    om_e.set_lot_size(50)
    ex_e = HbStockExecutor(om_e, JsonStateStore(tmp_path / "state_ms_e.json"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_e = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2027-01-27",
        lot_size=50, target_qty=400, filled_qty=0, status="ENTERING",
    )
    state_e = HbStockDeskState(mode="LIVE", positions={"BEL": pos_e})
    res_e = ex_e.enter_short_put(pos_e, state_e, 15.0)
    assert res_e.status == "UNRESOLVED" and "ORD_E1" in br_e.cancelled
    br_e.history_map["ORD_E1"] = [{"status": "CANCELLED", "filled_quantity": 0, "pending_quantity": 0, "average_price": 0.0}]
    ok_e, _ = ex_e.reconcile_unresolved(pos_e, state_e, kite=br_e)
    assert ok_e and pos_e.status == "ABORTED" and pos_e.filled_qty == 0


def test_bear_spread_config_cli_roundtrip_and_formatters(tmp_path: Path) -> None:
    from notifications.formatters import format_hb_bear_spread_entry, format_hb_bear_spread_exit
    from strategy.hb_stock_seller.models import BearCallSpreadPosition

    # Invalid bear spread parameters fail fast
    with pytest.raises(ValueError, match="bear_long_otm_pct"):
        HbStockSellerConfig(bear_short_otm_pct=0.05, bear_long_otm_pct=0.04)
    with pytest.raises(ValueError, match="bear_lots"):
        HbStockSellerConfig(bear_lots=0)
    with pytest.raises(ValueError, match="bear_tp_pct"):
        HbStockSellerConfig(bear_tp_pct=1.0)
    with pytest.raises(ValueError, match="bear_sl_mult"):
        HbStockSellerConfig(bear_sl_mult=1.0)
    with pytest.raises(ValueError, match="bear_min_entry_dte"):
        HbStockSellerConfig(bear_min_entry_dte=1, bear_exit_dte=2)

    # CLI flags & default False for --enable-bear-spread
    parser = build_parser()
    assert parser.parse_args([]).enable_bear_spread is False
    parsed = parser.parse_args([
        "--enable-bear-spread", "--bear-lots", "12", "--bear-short-otm-pct", "0.03",
        "--bear-long-otm-pct", "0.07", "--bear-tp-pct", "0.50", "--bear-sl-mult", "2.2",
        "--bear-min-dte", "5", "--bear-exit-dte", "1", "--bear-vix-max", "24.0",
    ])
    assert parsed.enable_bear_spread is True
    assert parsed.bear_lots == 12
    assert parsed.bear_vix_max == 24.0

    # Lossless state roundtrip with unknown extra keys preserved across positions & bear_spreads
    sp = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:NIFTY_S", long_tsym="NFO:NIFTY_L",
        short_strike=24700.0, long_strike=25700.0, expiry="2026-12-31",
        lot_size=75, lots=8, target_qty=600, short_filled_qty=600, long_filled_qty=600,
        status="OPEN", short_entry_price=80.0, long_entry_price=20.0, entry_credit=60.0,
        extra={"custom_tag": "preserve_me"},
    )
    st = HbStockDeskState(mode="PAPER", bear_spreads={"NIFTY": sp}, extra={"desk_rev": 2})
    restored = HbStockDeskState.from_dict(st.to_dict())
    assert restored.extra["desk_rev"] == 2
    assert restored.bear_spreads["NIFTY"].extra["custom_tag"] == "preserve_me"
    assert restored.bear_spreads["NIFTY"].entry_credit == 60.0

    # Bear formatters escape HTML special characters
    m_in = format_hb_bear_spread_entry(
        "PAPER", "NIFTY", "NFO:S<CE>", "NFO:L&CE", 600, 8, 60.0, 80.0, 20.0,
        24000.0, 24300.0, 24600.0, 18.5, 14, "2026-12-31",
    )
    m_ex = format_hb_bear_spread_exit(
        "PAPER", "NIFTY", "EMA20>SPOT", "NFO:S<CE>", "NFO:L&CE", 600, 60.0, 25.0, 19500.0, 150.0, 4,
    )
    assert "[HB-STOCK-BEAR-PAPER]" in m_in and "NFO:S&lt;CE&gt;" in m_in and "NFO:L&amp;CE" in m_in
    assert "[HB-STOCK-BEAR-PAPER]" in m_ex and "EMA20&gt;SPOT" in m_ex


def test_select_nifty_bear_call_spread_picks_monthly_expiry_and_checks_liquidity() -> None:
    from strategy.hb_stock_seller.signals import select_nifty_bear_call_spread

    today_d = date(2026, 12, 10)
    # Mix weekly expiries (Dec 17, Dec 24) + monthly expiry (Dec 31, max in 2026-12)
    nfo = [
        {"name": "NIFTY", "instrument_type": "CE", "expiry": date(2026, 12, 17), "strike": 24700.0, "tradingsymbol": "NIFTY_WK1_S", "lot_size": 75, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "expiry": date(2026, 12, 17), "strike": 25700.0, "tradingsymbol": "NIFTY_WK1_L", "lot_size": 75, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "expiry": date(2026, 12, 31), "strike": 24700.0, "tradingsymbol": "NIFTY_DEC_S", "lot_size": 75, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "expiry": date(2026, 12, 31), "strike": 25700.0, "tradingsymbol": "NIFTY_DEC_L", "lot_size": 75, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "expiry": date(2026, 12, 24), "strike": 24700.0, "tradingsymbol": "NIFTY_WK2_S", "lot_size": 75, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "expiry": date(2026, 12, 24), "strike": 25700.0, "tradingsymbol": "NIFTY_WK2_L", "lot_size": 75, "tick_size": 0.05},
    ]
    quotes = {
        "NFO:NIFTY_DEC_S": {"last_price": 82.0, "oi": 5000, "depth": {"buy": [{"price": 81.0}], "sell": [{"price": 82.0}]}},
        "NFO:NIFTY_DEC_L": {"last_price": 19.0, "oi": 4000, "depth": {"buy": [{"price": 18.8}], "sell": [{"price": 19.5}]}},
    }
    cfg = HbStockSellerConfig(bear_spread_enabled=True, bear_min_entry_dte=5)
    cand, err = select_nifty_bear_call_spread(nfo, spot=24000.0, today_date=today_d, cfg=cfg, quote_lookup=quotes)
    assert err is None and cand is not None
    assert cand.expiry == date(2026, 12, 31)
    assert cand.short_tsym == "NFO:NIFTY_DEC_S" and cand.long_tsym == "NFO:NIFTY_DEC_L"
    assert cand.expected_credit_pts == pytest.approx(61.5, abs=0.1)

    # Low net credit rejected
    low_quotes = {
        "NFO:NIFTY_DEC_S": {"last_price": 22.0, "oi": 5000, "depth": {"buy": [{"price": 22.0}], "sell": [{"price": 22.2}]}},
        "NFO:NIFTY_DEC_L": {"last_price": 20.0, "oi": 4000, "depth": {"buy": [{"price": 19.8}], "sell": [{"price": 20.2}]}},
    }
    cand2, err2 = select_nifty_bear_call_spread(nfo, spot=24000.0, today_date=today_d, cfg=cfg, quote_lookup=low_quotes)
    assert cand2 is None and err2 is not None and "low spread credit" in err2


def test_bear_spread_executor_lifecycle_hedged_recovery_and_multislice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from strategy.hb_stock_seller.models import BearCallSpreadPosition
    from strategy.hb_stock_seller.spread_executor import BearSpreadExecutor
    from strategy.order_manager import OrderManager

    cfg = HbStockSellerConfig(mode="LIVE", product="NRML", bear_spread_enabled=True)

    # 1. Hedge-first entry, partial short fill trims excess long, and short-first urgent MARKET exit
    store1 = JsonStateStore(tmp_path / "b1.json")
    om1 = FakeOrderManager(mode="LIVE")
    # Long BUY fills 300; short SELL fills partial 150 -> trim SELL 150 long; then exit BUY_TO_COVER LIMIT cancels 0 -> MARKET fills 150, SELL long fills 150
    om1.next_statuses = [
        {"status": "COMPLETE", "filled_quantity": 300, "average_price": 20.0},
        {"status": "CANCELLED", "filled_quantity": 150, "average_price": 80.0},
        {"status": "COMPLETE", "filled_quantity": 150, "average_price": 21.0},
        {"status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0},
        {"status": "COMPLETE", "filled_quantity": 150, "average_price": 165.0},
        {"status": "COMPLETE", "filled_quantity": 150, "average_price": 60.0},
    ]
    st1 = HbStockDeskState(mode="LIVE")
    sp1 = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:NIFTY_S", long_tsym="NFO:NIFTY_L",
        short_strike=24700.0, long_strike=25700.0, expiry="2026-12-31",
        lot_size=75, lots=4, target_qty=300,
    )
    st1.bear_spreads["NIFTY"] = sp1
    bex1 = BearSpreadExecutor(om1, cfg, state_persist_fn=lambda: store1.save(st1.to_dict()), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    res_in = bex1.enter_bear_spread(sp1, long_ask=20.0, short_bid=80.0)
    assert res_in.success and sp1.status == "OPEN"
    assert sp1.short_filled_qty == 150 and sp1.long_filled_qty == 150
    assert sp1.entry_credit == pytest.approx(60.0, abs=0.01)
    assert om1.calls[0][0] == "BUY" and om1.calls[0][1] == "NFO:NIFTY_L"  # Hedge wing bought FIRST!
    assert om1.calls[1][0] == "SELL" and om1.calls[1][1] == "NFO:NIFTY_S"
    assert om1.calls[2][0] == "SELL" and om1.calls[2][1] == "NFO:NIFTY_L" and om1.calls[2][2] == 150  # Excess long trimmed!

    kite1 = FakeKite({}, [], [])
    kite1.net_positions = [
        {"tradingsymbol": "NIFTY_S", "quantity": -150},
        {"tradingsymbol": "NIFTY_L", "quantity": 150},
    ]
    res_ex = bex1.exit_bear_spread(sp1, short_ask=165.0, long_bid=60.0, reason="PREM_SL", kite=kite1)
    assert res_ex.success and sp1.status == "CLOSED"
    assert om1.calls[3][:2] == ("BUY", "NFO:NIFTY_S") and om1.calls[4][:2] == ("BUY", "NFO:NIFTY_S")
    assert om1.calls[5][:2] == ("SELL", "NFO:NIFTY_L")  # Short covered BEFORE long sold!

    # 2. Short ALREADY_FLAT with surviving long wing MUST NOT mark CLOSED until long is exited!
    sp2 = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:NIFTY_S", long_tsym="NFO:NIFTY_L",
        lot_size=75, lots=2, target_qty=150, short_filled_qty=150, long_filled_qty=150,
        status="OPEN", short_entry_price=80.0, long_entry_price=20.0, entry_credit=60.0,
    )
    om2 = FakeOrderManager(mode="LIVE")
    om2.next_statuses = [{"status": "COMPLETE", "filled_quantity": 150, "average_price": 18.0}]
    kite2 = FakeKite({}, [], [])
    kite2.net_positions = [{"tradingsymbol": "NIFTY_L", "quantity": 150}]
    bex2 = BearSpreadExecutor(om2, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    res2 = bex2.exit_bear_spread(sp2, short_ask=50.0, long_bid=18.0, reason="TP_50PCT", kite=kite2)
    assert res2.success and sp2.status == "CLOSED"
    assert len([c for c in om2.calls if c[1] == "NFO:NIFTY_S"]) == 0
    assert om2.calls[0][:2] == ("SELL", "NFO:NIFTY_L")

    # 3. unconfirmed_submit=True on short entry NEVER blindly liquidates long wing; recovers to OPEN if short landed
    class UnconfShortOM(FakeOrderManager):
        def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            exc = TimeoutError("short timeout")
            setattr(exc, "unconfirmed_submit", True)
            raise exc

    om3 = UnconfShortOM(mode="LIVE")
    om3.next_statuses = [{"status": "COMPLETE", "filled_quantity": 150, "average_price": 20.0}]
    sp3 = BearCallSpreadPosition(underlying="NIFTY", short_tsym="NFO:NIFTY_S", long_tsym="NFO:NIFTY_L", lot_size=75, lots=2, target_qty=150)
    st3 = HbStockDeskState(mode="LIVE", bear_spreads={"NIFTY": sp3})
    bex3 = BearSpreadExecutor(om3, cfg, state_persist_fn=lambda: store1.save(st3.to_dict()), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    res3 = bex3.enter_bear_spread(sp3, long_ask=20.0, short_bid=80.0)
    assert res3.unresolved and sp3.unresolved_order_id == "UNCONFIRMED_ENTRY_SHORT"
    assert sp3.long_filled_qty == 150  # Long hedge preserved!
    kite3 = FakeKite({}, [], [])
    kite3.net_positions = [{"tradingsymbol": "NIFTY_S", "quantity": -150, "average_price": 78.0}]
    res3_rec = bex3.reconcile_unresolved_spread(sp3, kite=kite3)
    assert res3_rec.success and sp3.status == "OPEN" and sp3.entry_credit == pytest.approx(58.0, abs=0.01)

    # 4. Closing long wing passes rollback_on_slice_error=False to real OrderManager (never buy_to_cover on SELL failure!)
    monkeypatch.setattr("strategy.order_manager._FREEZE_QTY_BY_PREFIX", (("NIFTY", 300, True),))

    class MultiSliceLongExitBroker:
        VARIETY_REGULAR = "regular"
        PRODUCT_NRML = "NRML"
        VALIDITY_DAY = "DAY"
        ORDER_TYPE_LIMIT = "LIMIT"
        ORDER_TYPE_MARKET = "MARKET"
        TRANSACTION_TYPE_BUY = "BUY"
        TRANSACTION_TYPE_SELL = "SELL"

        def __init__(self) -> None:
            self.tx_types: List[str] = []
            self.orders_list: List[Dict[str, Any]] = []
            self.hist: Dict[str, List[Dict[str, Any]]] = {}

        def positions(self) -> Dict[str, Any]:
            return {"net": [{"tradingsymbol": "NIFTY_L", "quantity": 600}]}

        def orders(self) -> List[Dict[str, Any]]:
            return list(self.orders_list)

        def order_history(self, oid: str) -> List[Dict[str, Any]]:
            return list(self.hist.get(oid, []))

        def cancel_order(self, variety: str, order_id: str) -> None:
            return None

        def place_order(self, **kwargs: Any) -> str:
            self.tx_types.append(str(kwargs.get("transaction_type")))
            if len(self.tx_types) == 1:
                self.hist["ORD_L1"] = [{"status": "OPEN", "filled_quantity": 0, "pending_quantity": 300, "average_price": 0.0}]
                return "ORD_L1"
            raise OSError("long exit slice 2 failed")

    br4 = MultiSliceLongExitBroker()
    om4 = OrderManager(mode="LIVE", kite=br4, product="NRML", slice_state_file=tmp_path / "b_slices.json")
    om4.set_lot_size(75)
    sp4 = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:NIFTY_S", long_tsym="NFO:NIFTY_L",
        lot_size=75, lots=8, target_qty=600, short_filled_qty=600, short_exit_filled_qty=600,
        long_filled_qty=600, status="EXITING_LONG", short_entry_price=80.0, long_entry_price=20.0,
    )
    bex4 = BearSpreadExecutor(om4, cfg, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    res4 = bex4.exit_bear_spread(sp4, short_ask=0.0, long_bid=18.0, reason="TP_50PCT", kite=br4)
    assert res4.unresolved and br4.tx_types == ["SELL", "SELL"]  # ZERO accidental BUY rollback on long wing SELL!


def test_unified_desk_bear_regime_shared_margin_and_exits(tmp_path: Path) -> None:
    # Build NIFTY-scaled daily history (~24,000) so live spot < EMA50 and < EMA20 cleanly separates 3%/7% CE strikes
    nifty_rows = [
        {
            "date": r["date"],
            "open": round(float(r["open"]) * 20.0, 2),
            "high": round(float(r["high"]) * 20.0, 2),
            "low": round(float(r["low"]) * 20.0, 2),
            "close": round(float(r["close"]) * 20.0, 2),
            "volume": r["volume"],
        }
        for r in _make_daily_records(80, rally=True)
    ]
    eval_dt = datetime.combine(pd.Timestamp(nifty_rows[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    eval_d = eval_dt.date()
    bear_spot = round(nifty_rows[-1]["close"] * 0.85, 2)  # Clearly < EMA50 & < EMA20
    vix_rows = [
        {"date": (eval_d - timedelta(days=offset)).isoformat(), "open": 18.0, "high": 18.2, "low": 17.8, "close": 18.0, "volume": 0}
        for offset in range(7, 0, -1)
    ]
    monthly_exp = eval_d + timedelta(days=25)
    while monthly_exp.weekday() != 3:
        monthly_exp += timedelta(days=1)

    short_k = round((bear_spot * 1.03) / 100.0) * 100.0
    long_k = round((bear_spot * 1.07) / 100.0) * 100.0
    nfo = [
        {"name": "NIFTY", "instrument_type": "CE", "expiry": monthly_exp, "strike": short_k, "tradingsymbol": "NIFTY_DEC_S", "lot_size": 75, "tick_size": 0.05},
        {"name": "NIFTY", "instrument_type": "CE", "expiry": monthly_exp, "strike": long_k, "tradingsymbol": "NIFTY_DEC_L", "lot_size": 75, "tick_size": 0.05},
    ]

    class BearMarginKite(FakeKite):
        def order_margins(self, params: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            # Rs 75,000 per NIFTY bear spread lot
            qty = int(params[0]["quantity"])
            lots_n = max(1, qty // 75)
            return [{"total": float(lots_n * 75_000.0)}, {"total": 0.0}]

    kite = BearMarginKite({NIFTY_INDEX_TOKEN: nifty_rows, INDIA_VIX_TOKEN: vix_rows}, [], nfo)
    kite.ltp_map["NSE:NIFTY 50"] = bear_spot
    kite.ltp_map["NSE:INDIA VIX"] = 18.5
    kite.quote_map["NFO:NIFTY_DEC_S"] = {"last_price": 80.0, "oi": 5000, "depth": {"buy": [{"price": 80.0}], "sell": [{"price": 81.0}]}}
    kite.quote_map["NFO:NIFTY_DEC_L"] = {"last_price": 20.0, "oi": 4000, "depth": {"buy": [{"price": 19.5}], "sell": [{"price": 20.0}]}}

    # Leftover Bull Put occupies Rs 11L of the shared Rs 17L margin pool -> remaining Rs 6L -> Bear scales to 8 lots!
    uni_store = JsonStateStore(tmp_path / "uni.json")
    uni_store.save(UniverseSnapshot(
        updated_at=eval_dt.isoformat(),
        stocks=[UniverseStock(symbol="BEL", nse_token=101, beta60=1.5, avg_turnover_cr=500.0, last_close=300.0, lot_size=500)],
    ).to_dict())
    state_store = JsonStateStore(tmp_path / "state.json")
    state_store.save(HbStockDeskState(
        mode="PAPER",
        positions={
            "BEL": ShortPutPosition(
                underlying="BEL", opt_tsym="NFO:BEL_PE", strike=285.0, expiry=(eval_d + timedelta(days=40)).isoformat(),
                lot_size=500, target_qty=500, filled_qty=500, entry_price=10.0, last_opt_ltp=8.0,
                est_margin_rs=1_100_000.0, status="OPEN", entry_time=(eval_dt - timedelta(days=3)).isoformat(),
            )
        },
    ).to_dict())
    kite.ltp_map["NSE:BEL"] = 310.0
    kite.ltp_map["NFO:BEL_PE"] = 8.0

    cfg = HbStockSellerConfig(
        mode="PAPER", max_positions=12, max_total_margin_rs=1_700_000.0,
        nifty_ema50_gate=True, vix_spike_block=True,
        bear_spread_enabled=True, bear_lots=12, bear_tp_pct=0.50, bear_sl_mult=2.2,
        ignore_holidays=True, skip_event_days=False,
        state_file=str(tmp_path / "state.json"), universe_file=str(tmp_path / "uni.json"), ledger_file=str(tmp_path / "ledger.csv"),
    )
    notifier = FakeNotifier()
    desk = HbStockSellerDesk(
        kite=kite, order_manager=FakeOrderManager("PAPER"), config=cfg, notifier=notifier,
        state_store=state_store, universe_manager=HighBetaUniverseManager(kite, cfg, state_store=uni_store),
        now_fn=lambda: eval_dt,
    )
    step1 = desk.step()
    assert any(e.get("underlying") == "NIFTY" and e.get("lots") == 8 for e in step1["entry_events"])
    sp = desk.state.bear_spreads["NIFTY"]
    assert sp.lots == 8 and sp.est_margin_rs == 600_000.0
    assert desk._used_margin_rs() == 1_700_000.0
    assert any("[HB-STOCK-BEAR-PAPER]" in m for m in notifier.messages)

    # Next day spoofed ask on short leg must HOLD; then NIFTY rallies > EMA20 at 15:22 -> EMA20_BREAK exit!
    next_dt = eval_dt + timedelta(days=1)
    desk.now_fn = lambda: next_dt
    kite.quote_map["NFO:NIFTY_DEC_S"] = {"last_price": 60.0, "oi": 5000, "depth": {"buy": [], "sell": [{"price": 200.0}]}}
    kite.quote_map["NFO:NIFTY_DEC_L"] = {"last_price": 15.0, "oi": 4000, "depth": {"buy": [{"price": 14.5}], "sell": [{"price": 15.5}]}}
    assert desk.step()["action"] == "HOLD"

    # Break above EMA20 triggers EMA20_BREAK and records closed bear spread to state + CSV ledger
    kite.ltp_map["NSE:NIFTY 50"] = round(nifty_rows[-1]["close"] * 1.05, 2)
    kite.quote_map["NFO:NIFTY_DEC_S"] = {"last_price": 45.0, "oi": 5000, "depth": {"buy": [{"price": 44.0}], "sell": [{"price": 45.0}]}}
    step3 = desk.step()
    assert step3["exit_events"][0]["reason"] == "EMA20_BREAK"
    assert "NIFTY" not in desk.state.bear_spreads
    assert desk.state.closed_trades[-1]["desk"] == "HB_STOCK_SELLER_BEAR"
    assert desk.state.closed_trades[-1]["reason"] == "EMA20_BREAK"
    ledger = pd.read_csv(tmp_path / "ledger.csv")
    assert (ledger["desk"] == "HB_STOCK_SELLER_BEAR").any()


def test_bear_reconcile_external_long_closure_and_partial_reduction(tmp_path: Path) -> None:
    """Critical #1 & Medium #7: Missing or reduced long wing triggers emergency short exit & orphan short price fallback."""
    today = date(2026, 12, 18)
    now_ist = datetime.combine(today, datetime.strptime("11:00", "%H:%M").time())

    # Scenario A: Long wing externally closed (b_short=300, b_long=0) -> UNHEDGED_SHORT_EMERGENCY MARKET close + full P&L
    cfg_a = HbStockSellerConfig(
        mode="LIVE",
        bear_spread_enabled=True,
        state_file=str(tmp_path / "st_a.json"),
        universe_file=str(tmp_path / "u_a.json"),
        ledger_file=str(tmp_path / "l_a.csv"),
    )
    kite_a = FakeKite({}, [], [])
    kite_a.net_positions = [
        {"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -300, "average_price": 80.0},
        {"tradingsymbol": "NIFTY26DEC25800CE", "quantity": 0, "average_price": 0.0},
    ]
    om_a = FakeOrderManager("LIVE")
    desk_a = HbStockSellerDesk(cfg_a, kite_a, om_a, FakeNotifier(), now_fn=lambda: now_ist)
    desk_a.state.bear_spreads["NIFTY"] = BearCallSpreadPosition(
        underlying="NIFTY",
        short_tsym="NFO:NIFTY26DEC25000CE",
        long_tsym="NFO:NIFTY26DEC25800CE",
        short_strike=25000.0,
        long_strike=25800.0,
        expiry="2026-12-31",
        lot_size=75,
        lots=4,
        target_qty=300,
        short_filled_qty=300,
        long_filled_qty=300,
        status="OPEN",
        short_entry_price=80.0,
        long_entry_price=20.0,
        entry_credit=60.0,
        last_short_ask=85.0,
        last_long_bid=25.0,
        entry_time=now_ist.isoformat(),
    )
    ev_a = desk_a._reconcile_live_positions(now_ist)
    assert any(e["action"] == "UNHEDGED_SHORT_EMERGENCY" for e in ev_a)
    assert "NIFTY" not in desk_a.state.bear_spreads
    assert ("BUY", "NFO:NIFTY26DEC25000CE", 300, "MARKET") in om_a.calls
    assert not any(c[0] == "SELL" for c in om_a.calls)
    assert desk_a.state.closed_trades[-1]["reason"] == "UNHEDGED_SHORT_EMERGENCY"
    assert desk_a.state.closed_trades[-1]["qty"] == 300

    # Scenario B: Partial long wing reduction (b_short=300, b_long=150) -> closes 300 short MARKET then sells remaining 150 long
    cfg_b = HbStockSellerConfig(
        mode="LIVE",
        bear_spread_enabled=True,
        state_file=str(tmp_path / "st_b.json"),
        universe_file=str(tmp_path / "u_b.json"),
        ledger_file=str(tmp_path / "l_b.csv"),
    )
    kite_b = FakeKite({}, [], [])
    kite_b.net_positions = [
        {"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -300, "average_price": 80.0},
        {"tradingsymbol": "NIFTY26DEC25800CE", "quantity": 150, "average_price": 20.0},
    ]
    om_b = FakeOrderManager("LIVE")
    desk_b = HbStockSellerDesk(cfg_b, kite_b, om_b, FakeNotifier(), now_fn=lambda: now_ist)
    desk_b.state.bear_spreads["NIFTY"] = BearCallSpreadPosition(
        underlying="NIFTY",
        short_tsym="NFO:NIFTY26DEC25000CE",
        long_tsym="NFO:NIFTY26DEC25800CE",
        short_strike=25000.0,
        long_strike=25800.0,
        expiry="2026-12-31",
        lot_size=75,
        lots=4,
        target_qty=300,
        short_filled_qty=300,
        long_filled_qty=300,
        status="OPEN",
        short_entry_price=80.0,
        long_entry_price=20.0,
        entry_credit=60.0,
        last_short_ask=85.0,
        last_long_bid=25.0,
        entry_time=now_ist.isoformat(),
    )
    ev_b = desk_b._reconcile_live_positions(now_ist)
    assert any(e["action"] == "UNHEDGED_SHORT_EMERGENCY" for e in ev_b)
    assert ("BUY", "NFO:NIFTY26DEC25000CE", 300, "MARKET") in om_b.calls
    assert ("SELL", "NFO:NIFTY26DEC25800CE", 150, "MARKET") in om_b.calls
    assert "NIFTY" not in desk_b.state.bear_spreads

    # Scenario C: ORPHAN_LONG_CLEANUP preserves non-zero short_exit_price fallback (#7)
    cfg_c = HbStockSellerConfig(
        mode="LIVE",
        bear_spread_enabled=True,
        state_file=str(tmp_path / "st_c.json"),
        universe_file=str(tmp_path / "u_c.json"),
        ledger_file=str(tmp_path / "l_c.csv"),
    )
    kite_c = FakeKite({}, [], [])
    kite_c.net_positions = [{"tradingsymbol": "NIFTY26DEC25800CE", "quantity": 300, "average_price": 20.0}]
    om_c = FakeOrderManager("LIVE")
    desk_c = HbStockSellerDesk(cfg_c, kite_c, om_c, FakeNotifier(), now_fn=lambda: now_ist)
    sp_c = BearCallSpreadPosition(
        underlying="NIFTY",
        short_tsym="NFO:NIFTY26DEC25000CE",
        long_tsym="NFO:NIFTY26DEC25800CE",
        short_strike=25000.0,
        long_strike=25800.0,
        expiry="2026-12-31",
        lot_size=75,
        lots=4,
        target_qty=300,
        short_filled_qty=300,
        long_filled_qty=300,
        status="OPEN",
        short_entry_price=80.0,
        long_entry_price=20.0,
        entry_credit=60.0,
        last_short_ask=70.0,
        last_long_bid=15.0,
        entry_time=now_ist.isoformat(),
    )
    desk_c.state.bear_spreads["NIFTY"] = sp_c
    ev_c = desk_c._reconcile_live_positions(now_ist)
    assert any(e["action"] == "ORPHAN_LONG_CLEANUP" for e in ev_c)
    assert sp_c.short_exit_price == pytest.approx(70.0)


def test_spread_and_put_retry_recovery_and_unpersisted_order_cancel(tmp_path: Path) -> None:
    """Critical #2A/#2B & Medium #7: Retry recovery honors partial exit_filled_qty & cancels unpersisted orders."""
    # 1. BearSpread retry with short_exit_filled_qty=150 > 0 settles remaining 150 from exit_short_order_id without duplicate buy
    store_s = JsonStateStore(tmp_path / "bear_retry_s.json")
    om_s = FakeOrderManager("LIVE")
    om_s.orders["ORD_S_RETRY"] = {"status": "COMPLETE", "filled_quantity": 150, "average_price": 44.0}
    kite_s = FakeKite({}, [], [])
    kite_s.net_positions = [{"tradingsymbol": "NIFTY26DEC25800CE", "quantity": 300}]
    ex_s = BearSpreadExecutor(om_s, HbStockSellerConfig(mode="LIVE"), state_persist_fn=lambda: store_s.save({}), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    sp_s = BearCallSpreadPosition(
        underlying="NIFTY",
        short_tsym="NFO:NIFTY26DEC25000CE",
        long_tsym="NFO:NIFTY26DEC25800CE",
        lot_size=75,
        lots=4,
        target_qty=300,
        short_filled_qty=300,
        long_filled_qty=300,
        short_exit_filled_qty=150,
        short_exit_price=40.0,
        exit_short_order_id="ORD_S_RETRY",
        status="EXITING_SHORT",
        short_entry_price=80.0,
        long_entry_price=20.0,
        last_short_ask=44.0,
        last_long_bid=18.0,
        pending_exit_reason="PREM_SL",
    )
    res_s = ex_s.recover_interrupted_spread(sp_s, kite=kite_s)
    assert res_s.success and sp_s.status == "CLOSED"
    assert sp_s.short_exit_filled_qty == 300
    assert sp_s.short_exit_price == pytest.approx(42.0)
    assert not any(c[0] == "BUY" for c in om_s.calls)
    assert ("SELL", "NFO:NIFTY26DEC25800CE", 300, "MARKET") in om_s.calls

    # 2. BearSpread retry with long_exit_filled_qty=150 > 0 settles remaining 150 from exit_long_order_id without duplicate sell
    om_l = FakeOrderManager("LIVE")
    om_l.orders["ORD_L_RETRY"] = {"status": "COMPLETE", "filled_quantity": 150, "average_price": 14.0}
    ex_l = BearSpreadExecutor(om_l, HbStockSellerConfig(mode="LIVE"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    sp_l = BearCallSpreadPosition(
        underlying="NIFTY",
        short_tsym="NFO:NIFTY26DEC25000CE",
        long_tsym="NFO:NIFTY26DEC25800CE",
        lot_size=75,
        lots=4,
        target_qty=300,
        short_filled_qty=300,
        long_filled_qty=300,
        short_exit_filled_qty=300,
        long_exit_filled_qty=150,
        long_exit_price=16.0,
        exit_long_order_id="ORD_L_RETRY",
        status="EXITING_LONG",
        pending_exit_reason="PREM_SL",
    )
    res_l = ex_l.recover_interrupted_spread(sp_l, kite=kite_s)
    assert res_l.success and sp_l.status == "CLOSED"
    assert sp_l.long_exit_filled_qty == 300 and sp_l.long_exit_price == pytest.approx(15.0)
    assert om_l.calls == []

    # 3. Crash after place_order before exit_order_id persisted: working OPEN order on Kite must cancel & wait (#2B)
    class WorkingOrderKite(FakeKite):
        def orders(self) -> List[Dict[str, Any]]:
            return [{"order_id": "UNSAVED_EXIT_1", "tradingsymbol": "NIFTY26DEC25000CE", "transaction_type": "BUY", "product": "NRML", "status": "OPEN"}]

    kite_w = WorkingOrderKite({}, [], [])
    om_w = FakeOrderManager("LIVE")
    ex_w = BearSpreadExecutor(om_w, HbStockSellerConfig(mode="LIVE"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    sp_w = BearCallSpreadPosition(
        underlying="NIFTY",
        short_tsym="NFO:NIFTY26DEC25000CE",
        long_tsym="NFO:NIFTY26DEC25800CE",
        short_filled_qty=300,
        long_filled_qty=300,
        status="EXITING_SHORT",
        exit_short_order_id="",
        pending_exit_reason="PREM_SL",
    )
    res_w = ex_w.recover_interrupted_spread(sp_w, kite=kite_w)
    assert res_w.unresolved and om_w.cancel_calls == ["UNSAVED_EXIT_1"] and om_w.calls == []

    # Same unpersisted working order cancel & flat exit credit for ShortPutPosition (#2B & #7)
    class WorkingPutKite(FakeKite):
        def __init__(self, working: bool) -> None:
            super().__init__({}, [], [])
            self._working = working

        def orders(self) -> List[Dict[str, Any]]:
            if self._working:
                return [{"order_id": "UNSAVED_PUT_B1", "tradingsymbol": "HAL26DEC4000PE", "transaction_type": "BUY", "product": "NRML", "status": "OPEN"}]
            return []

    om_pw = FakeOrderManager("LIVE")
    ex_pw = HbStockExecutor(om_pw, JsonStateStore(tmp_path / "put_rec.json"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_pw = ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL26DEC4000PE", strike=4000.0, expiry="2026-12-31",
        lot_size=150, target_qty=150, filled_qty=150, entry_price=40.0, last_opt_ltp=15.0,
        status="EXITING", exit_order_id="", pending_exit_reason="TP_55PCT",
    )
    res_pw1 = ex_pw.recover_interrupted_position(pos_pw, kite=WorkingPutKite(True))
    assert res_pw1.unresolved and om_pw.cancel_calls == ["UNSAVED_PUT_B1"] and om_pw.calls == []

    # When broker already flat on recovery with exit_order_id="", preserve exit_filled_qty & exit_price (#7)
    pos_pw.unresolved_order_id = ""
    pos_pw.unresolved_order_side = ""
    kite_flat = WorkingPutKite(False)
    kite_flat.net_positions = [{"tradingsymbol": "HAL26DEC4000PE", "quantity": 0}]
    res_pw2 = ex_pw.recover_interrupted_position(pos_pw, kite=kite_flat)
    assert res_pw2.success and pos_pw.status == "CLOSED"
    assert pos_pw.exit_filled_qty == 150 and pos_pw.exit_price == pytest.approx(15.0)


def test_transient_error_preserves_fills_and_partial_tp_reopens_spread(tmp_path: Path) -> None:
    """High #3, #5 & Medium #6, #8: Transient ERROR/UNKNOWN preserves fills; cancelled TP reopens spread; _reconcile_unconfirmed sets exit px & ABORTED."""
    # 1. Transient ERROR / UNKNOWN must preserve exit_filled_qty and unresolved_recorded_qty (#3)
    om_t = FakeOrderManager("LIVE")
    om_t.orders["ORD_ERR"] = {"status": "ERROR", "filled_quantity": 0, "average_price": 0.0}
    ex_p = HbStockExecutor(om_t, JsonStateStore(tmp_path / "err_p.json"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_e = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry="2026-12-31",
        lot_size=50, target_qty=500, filled_qty=350, exit_filled_qty=150, exit_price=12.0,
        status="EXITING", entry_price=20.0, pending_exit_reason="TP_55PCT",
        unresolved_order_id="ORD_ERR", unresolved_order_side="EXIT",
        unresolved_recorded_qty=150, unresolved_recorded_px=12.0,
    )
    res_e = ex_p.reconcile_unresolved_order(pos_e, kite=FakeKite({}, [], []))
    assert res_e.unresolved
    assert pos_e.exit_filled_qty == 150 and pos_e.filled_qty == 350 and pos_e.unresolved_recorded_qty == 150

    ex_b = BearSpreadExecutor(om_t, HbStockSellerConfig(mode="LIVE"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    om_t.orders["ORD_B_ERR"] = {"status": "UNKNOWN", "filled_quantity": 0, "average_price": 0.0}
    sp_e = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:N_S", long_tsym="NFO:N_L",
        lot_size=75, lots=4, target_qty=300, short_filled_qty=300, long_filled_qty=300,
        short_exit_filled_qty=150, short_exit_price=40.0, status="EXITING_SHORT",
        unresolved_order_id="ORD_B_ERR", unresolved_order_side="EXIT_SHORT",
        unresolved_recorded_qty=150, unresolved_recorded_px=40.0,
    )
    res_be = ex_b.reconcile_unresolved_spread(sp_e, kite=FakeKite({}, [], []))
    assert res_be.unresolved and sp_e.short_exit_filled_qty == 150 and sp_e.unresolved_recorded_qty == 150

    # Refresh avg price even when filled == unresolved_recorded_qty (#8)
    om_t.orders["ORD_B_ERR"] = {"status": "COMPLETE", "filled_quantity": 150, "average_price": 46.0}
    om_t.orders["ORD_L_ERR"] = {"status": "OPEN", "filled_quantity": 0, "average_price": 0.0}
    sp_e.short_exit_filled_qty = 150
    res_be2 = ex_b._apply_short_exit_status(sp_e, "ORD_B_ERR", "COMPLETE", 150, 46.0, already_recorded_qty=150, already_recorded_px=40.0)
    assert not res_be2.unresolved and sp_e.short_exit_price == pytest.approx(46.0)

    # 2. Cancelled non-urgent TP_50PCT returns bear spread to OPEN and clears pending_exit_reason (#5)
    om_tp = FakeOrderManager("LIVE")
    om_tp.next_statuses.append({"status": "CANCELLED", "filled_quantity": 0, "average_price": 0.0})
    ex_tp = BearSpreadExecutor(om_tp, HbStockSellerConfig(mode="LIVE"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    sp_tp = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:N_S", long_tsym="NFO:N_L",
        lot_size=75, lots=4, target_qty=300, short_filled_qty=300, long_filled_qty=300,
        short_entry_price=80.0, long_entry_price=20.0, entry_credit=60.0, status="OPEN",
    )
    res_tp = ex_tp.exit_bear_spread(sp_tp, short_ask=35.0, long_bid=10.0, reason="TP_50PCT", kite=None)
    assert not res_tp.success and sp_tp.status == "OPEN" and sp_tp.pending_exit_reason == "" and sp_tp.exit_short_order_id == ""

    # 3. _reconcile_unconfirmed populates exit prices, clears slice map, and honors ABORTED status (#6)
    class SliceFakeOM(FakeOrderManager):
        def __init__(self) -> None:
            super().__init__("LIVE")
            self.cleared_slices: List[str] = []

        def clear_sliced_order(self, order_id: str) -> None:
            self.cleared_slices.append(order_id)

    om_u = SliceFakeOM()
    om_u.orders["SL_S1"] = {"status": "COMPLETE", "filled_quantity": 300, "average_price": 42.0}
    om_u.orders["SL_L1"] = {"status": "COMPLETE", "filled_quantity": 300, "average_price": 17.5}
    kite_u = FakeKite({}, [], [])
    kite_u.net_positions = [{"tradingsymbol": "OTHER", "quantity": 1}]
    ex_u = BearSpreadExecutor(om_u, HbStockSellerConfig(mode="LIVE"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    sp_u = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:N_S", long_tsym="NFO:N_L",
        lot_size=75, lots=4, target_qty=300, short_filled_qty=300, long_filled_qty=300,
        status="EXITING_SHORT", exit_short_order_id="SL_S1", exit_long_order_id="SL_L1",
        unresolved_order_id="UNCONFIRMED_EXIT_SHORT", unresolved_order_side="EXIT_SHORT",
        pending_exit_reason="PREM_SL",
    )
    res_us = ex_u.reconcile_unresolved_spread(sp_u, kite=kite_u)
    assert res_us.success and sp_u.short_exit_price == pytest.approx(42.0) and "SL_S1" in om_u.cleared_slices

    sp_ua = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym="NFO:N_S", long_tsym="NFO:N_L",
        lot_size=75, lots=4, target_qty=300, short_filled_qty=0, long_filled_qty=300,
        status="EXITING_LONG", exit_long_order_id="SL_L1",
        unresolved_order_id="UNCONFIRMED_EXIT_LONG", unresolved_order_side="EXIT_LONG",
        pending_exit_reason="ABORT_SHORT_FAILED",
    )
    res_ua = ex_u.reconcile_unresolved_spread(sp_ua, kite=kite_u)
    assert res_ua.status == "ABORTED" and sp_ua.status == "ABORTED"
    assert sp_ua.long_exit_price == pytest.approx(17.5) and "SL_L1" in om_u.cleared_slices


def test_basket_margin_priority_non_pos_credit_abort_ledger_and_quote_guards(tmp_path: Path) -> None:
    """High #4, Medium #7, Low #9/#10/#11: Basket margin preferred, NON_POSITIVE_CREDIT & funded abort logged, stale/thin quote & NIFTY=0 guards, token refresh rebinding, CLI market hours."""
    assert "basket_order_margins" in SAFE_RETRY_METHODS

    # 1. basket_order_margins preferred over order_margins (#4)
    from strategy.hb_stock_seller.signals import BearCallSpreadCandidate

    class BasketKite(FakeKite):
        def __init__(self) -> None:
            super().__init__({}, [], [])
            self.order_margin_calls = 0

        def basket_order_margins(self, params: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {"initial": {"total": 165000.0}, "final": {"total": 135000.0}}

        def order_margins(self, params: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            self.order_margin_calls += 1
            return [{"total": 999999.0}]

    bk = BasketKite()
    desk_m = HbStockSellerDesk(
        HbStockSellerConfig(mode="PAPER", state_file=str(tmp_path / "m.json"), universe_file=str(tmp_path / "mu.json"), ledger_file=str(tmp_path / "ml.csv")),
        bk,
        FakeOrderManager("PAPER"),
        FakeNotifier(),
    )
    cand = BearCallSpreadCandidate(
        underlying="NIFTY",
        short_tsym="NFO:NIFTY26DEC25000CE",
        long_tsym="NFO:NIFTY26DEC25800CE",
        short_strike=25000.0,
        long_strike=25800.0,
        expiry=date(2026, 12, 31),
        dte_trading=10,
        lot_size=75,
        tick_size=0.05,
        short_bid=80.0,
        short_ask=81.0,
        long_bid=19.0,
        long_ask=20.0,
        short_oi=50000,
        long_oi=20000,
        expected_credit_pts=60.0,
        expected_credit_per_lot_rs=4500.0,
    )
    assert desk_m._estimate_bear_spread_margin_rs(cand, lots=2) == pytest.approx(135000.0)
    assert bk.order_margin_calls == 0

    # 2. Synchronous NON_POSITIVE_CREDIT entry logs closed trade & pops active spread (#7)
    rows_bear = [
        {
            "date": r["date"],
            "open": round(r["open"] * 25.0, 2),
            "high": round(r["high"] * 25.0, 2),
            "low": round(r["low"] * 25.0, 2),
            "close": round(r["close"] * 25.0, 2),
            "volume": r["volume"],
        }
        for r in _make_daily_records(250, rally=False)
    ]
    eval_dt = datetime.combine(pd.Timestamp(rows_bear[-1]["date"]).date(), datetime.strptime("15:22", "%H:%M").time())
    expiry_m = eval_dt.date() + timedelta(days=14)
    n_spot = float(rows_bear[-1]["close"])
    vix_rows = [{"date": r["date"], "open": 15.0, "high": 15.5, "low": 14.5, "close": 15.0, "volume": 100} for r in rows_bear]
    short_k = round(n_spot * 1.03 / 50.0) * 50.0
    long_k = round(n_spot * 1.07 / 50.0) * 50.0
    short_t = "NFO:NIFTY_SHORT_CE"
    long_t = "NFO:NIFTY_LONG_CE"
    kite_np = FakeKite(
        {NIFTY_INDEX_TOKEN: rows_bear, INDIA_VIX_TOKEN: vix_rows},
        [{"tradingsymbol": "NIFTY 50", "instrument_token": NIFTY_INDEX_TOKEN}],
        [
            {"instrument_type": "CE", "name": "NIFTY", "tradingsymbol": "NIFTY_SHORT_CE", "strike": short_k, "expiry": expiry_m, "lot_size": 75, "tick_size": 0.05},
            {"instrument_type": "CE", "name": "NIFTY", "tradingsymbol": "NIFTY_LONG_CE", "strike": long_k, "expiry": expiry_m, "lot_size": 75, "tick_size": 0.05},
        ],
    )
    kite_np.ltp_map = {"NSE:NIFTY 50": n_spot, "NSE:INDIA VIX": 15.0}
    kite_np.quote_map = {
        short_t: {"last_price": 60.0, "oi": 50000, "depth": {"buy": [{"price": 60.0}], "sell": [{"price": 61.0}]}},
        long_t: {"last_price": 20.0, "oi": 20000, "depth": {"buy": [{"price": 19.5}], "sell": [{"price": 20.0}]}},
    }
    om_np = FakeOrderManager("PAPER")
    # Force adverse fills so net entry credit <= 0 -> triggers NON_POSITIVE_CREDIT synchronous exit
    om_np.next_statuses = [
        {"status": "COMPLETE", "filled_quantity": 900, "average_price": 40.0},   # BUY long high
        {"status": "COMPLETE", "filled_quantity": 900, "average_price": 30.0},   # SELL short low -> credit = -10 <= 0
    ]
    notif_np = FakeNotifier()
    cfg_np = HbStockSellerConfig(
        mode="PAPER",
        bear_spread_enabled=True,
        state_file=str(tmp_path / "np_st.json"),
        universe_file=str(tmp_path / "np_u.json"),
        ledger_file=str(tmp_path / "np_l.csv"),
    )
    desk_np = HbStockSellerDesk(cfg_np, kite_np, om_np, notif_np, now_fn=lambda: eval_dt)
    desk_np._ensure_instruments(eval_dt.date())
    ev_np = desk_np._scan_bear_spread(eval_dt, eval_dt.date(), n_spot, ema20=n_spot * 1.05, ema50=n_spot * 1.10, live_vix=15.0)
    assert ev_np is not None and ev_np["reason"] == "NON_POSITIVE_CREDIT"
    assert "NIFTY" not in desk_np.state.bear_spreads
    assert desk_np.state.closed_trades[-1]["reason"] == "NON_POSITIVE_CREDIT"

    # 3. Bear _monitor_bear_spreads stale quote, thin long bid, NIFTY=0 EOD skip, & ALREADY_FLAT single alert (#7, #9)
    sp_mon = BearCallSpreadPosition(
        underlying="NIFTY",
        short_tsym=short_t,
        long_tsym=long_t,
        short_strike=short_k,
        long_strike=long_k,
        expiry=expiry_m.isoformat(),
        lot_size=75,
        lots=2,
        target_qty=150,
        short_filled_qty=150,
        long_filled_qty=150,
        status="OPEN",
        short_entry_price=80.0,
        long_entry_price=20.0,
        entry_credit=60.0,
        entry_time=eval_dt.isoformat(),
    )
    desk_mon = HbStockSellerDesk(cfg_np, kite_np, FakeOrderManager("PAPER"), FakeNotifier(), now_fn=lambda: eval_dt)
    desk_mon.state.bear_spreads["NIFTY"] = sp_mon
    # Stale short quote (>1% off LTP) & thin far-OTM long bid (0.05 vs LTP=20) would falsely produce 110+ SL without guards!
    kite_np.ltp_map = {short_t: 75.0, long_t: 20.0}  # NIFTY omitted -> live_nifty=0 suppresses EMA20_BREAK too!
    kite_np.quote_map = {
        short_t: {"last_price": 150.0, "depth": {"buy": [{"price": 140.0}], "sell": [{"price": 160.0}]}},
        long_t: {"last_price": 20.0, "depth": {"buy": [{"price": 0.05}], "sell": [{"price": 25.0}]}},
    }
    mon_res = desk_mon._monitor_bear_spreads(eval_dt)
    assert mon_res == [] and sp_mon.status == "OPEN"
    assert sp_mon.last_spread_val == pytest.approx(55.0)

    # 3b. Monitor ALREADY_FLAT records closed trade & sends single ALREADY_FLAT alert without duplicate exit alert (#7)
    cfg_af = HbStockSellerConfig(
        mode="LIVE", bear_spread_enabled=True,
        state_file=str(tmp_path / "af_st.json"), universe_file=str(tmp_path / "af_u.json"), ledger_file=str(tmp_path / "af_l.csv"),
    )
    kite_af = FakeKite({}, [], [])
    kite_af.net_positions = [{"tradingsymbol": "OTHER", "quantity": 1}]
    kite_af.ltp_map = {short_t: 25.0, long_t: 5.0}
    kite_af.quote_map = {
        short_t: {"last_price": 25.0, "depth": {"buy": [{"price": 24.5}], "sell": [{"price": 25.0}]}},
        long_t: {"last_price": 5.0, "depth": {"buy": [{"price": 5.0}], "sell": [{"price": 5.5}]}},
    }
    notif_af = FakeNotifier()
    desk_af = HbStockSellerDesk(cfg_af, kite_af, FakeOrderManager("LIVE"), notif_af, now_fn=lambda: eval_dt)
    desk_af.state.bear_spreads["NIFTY"] = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=short_t, long_tsym=long_t, short_strike=short_k, long_strike=long_k,
        expiry=expiry_m.isoformat(), lot_size=75, lots=2, target_qty=150, short_filled_qty=150, long_filled_qty=150,
        status="OPEN", short_entry_price=80.0, long_entry_price=20.0, entry_credit=60.0, entry_time=eval_dt.isoformat(),
    )
    res_af = desk_af._monitor_bear_spreads(eval_dt)
    assert len(res_af) == 1 and res_af[0]["action"] == "ALREADY_FLAT"
    assert "NIFTY" not in desk_af.state.bear_spreads
    assert desk_af.state.closed_trades[-1]["desk"] == "HB_STOCK_SELLER_BEAR"
    assert len(notif_af.messages) == 1 and "ALREADY FLAT" in notif_af.messages[0].upper()

    # 3c. Slice-exception partial fills in _submit_buy_to_cover are never double-counted when await completes
    class SliceOnceExitOM(FakeOrderManager):
        def __init__(self) -> None:
            super().__init__("LIVE")
            self.orders["SL_EX_1"] = {"status": "COMPLETE", "filled_quantity": 1000, "average_price": 12.0}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.calls.append(("BUY", symbol, quantity, str(kwargs.get("order_type", "LIMIT"))))
            exc = RuntimeError("slice 2 transient fail")
            setattr(exc, "placed_order_ids", ["SL_EX_1"])
            setattr(exc, "unconfirmed_submit", False)
            setattr(exc, "filled_quantity", 500)
            setattr(exc, "average_price", 10.0)
            raise exc

    om_sx = SliceOnceExitOM()
    ex_sx = HbStockExecutor(om_sx, JsonStateStore(tmp_path / "sx.json"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_sx = ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL_PE", strike=4000.0, expiry=expiry_m.isoformat(),
        lot_size=150, target_qty=1000, filled_qty=1000, status="OPEN", entry_price=25.0,
    )
    res_sx = ex_sx.exit_short_put(pos_sx, None, 12.0, "TP_55PCT", kite=None)
    assert res_sx.success and pos_sx.status == "CLOSED"
    assert pos_sx.exit_filled_qty == 1000 and pos_sx.filled_qty == 0

    # 4. Funded ABORT recovery logs long-wing costs without phantom short-leg brokerage (#7)
    desk_ab = HbStockSellerDesk(
        HbStockSellerConfig(mode="PAPER", bear_spread_enabled=True, state_file=str(tmp_path / "ab_st.json"), universe_file=str(tmp_path / "ab_u.json"), ledger_file=str(tmp_path / "ab_l.csv")),
        kite_np,
        FakeOrderManager("PAPER"),
        FakeNotifier(),
        now_fn=lambda: eval_dt,
    )
    desk_ab.state.bear_spreads["NIFTY"] = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=short_t, long_tsym=long_t, lot_size=75, lots=1, target_qty=75,
        long_filled_qty=75, long_exit_filled_qty=75, long_entry_price=20.0, long_exit_price=19.0,
        status="ABORTED", pending_exit_reason="ABORT_SHORT_FAILED", entry_time=eval_dt.isoformat(),
    )
    rec_pnl = desk_ab._record_closed_bear_spread(desk_ab.state.bear_spreads["NIFTY"], "ABORT_SHORT_FAILED", eval_dt)
    assert rec_pnl > -130.0  # -75 gross - ~45 long-only costs (no extra Rs 40 phantom short brokerage)

    # 5. run_forever rebinds kite across order_manager and universe_manager (#10) & CLI passes check_market_hours (#11)
    class TokenStepDesk(HbStockSellerDesk):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls = 0

        def step(self) -> Dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                raise TokenException("token expired")
            return {"action": "HOLD"}

    kite_old = FakeKite({}, [], [])
    kite_new = FakeKite({}, [], [])
    om_rf = FakeOrderManager("LIVE")
    om_rf.kite = kite_old
    desk_rf = TokenStepDesk(cfg_np, kite_old, om_rf, FakeNotifier(), session_refresher=lambda _c: kite_new, sleep_fn=lambda _s: None)
    desk_rf.run_forever(max_cycles=2)
    assert desk_rf.kite is kite_new and om_rf.kite is kite_new and desk_rf.universe_manager.kite is kite_new

    with patch("scripts.run_hb_stock_seller_desk.load_config") as mock_lcfg, \
         patch("scripts.run_hb_stock_seller_desk.get_kite_client") as mock_gkc, \
         patch("scripts.run_hb_stock_seller_desk.TelegramNotifier"), \
         patch("scripts.run_hb_stock_seller_desk.HbStockSellerDesk") as mock_desk_cls:
        mock_lcfg.return_value = type("C", (), {"telegram_bot_token": "", "telegram_chat_id": ""})()
        mock_gkc.return_value = kite_new
        cli_main(["--once", "--state-file", str(tmp_path / "cli_s.json")])
        assert mock_gkc.call_args.kwargs["check_market_hours"] is True
        assert mock_gkc.call_args.kwargs["ignore_holidays"] is False
        mock_desk_cls.return_value.run_once.assert_called_once()


def test_review_round2_invariants_and_unverified_recovery_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers Critical #1, Medium #3/#4/#5, slice-exception spread legs, ManagedKiteClient basket refresh, and restart recovery."""
    eval_dt = datetime(2026, 12, 22, 11, 15)
    exp_s = "2026-12-31"
    s_tsym = "NFO:NIFTY26DEC25000CE"
    l_tsym = "NFO:NIFTY26DEC25800CE"

    # 1. Critical #1: After partial short exit (150/300 closed), broker has 150 short / 300 long -> _reconcile_live_positions preserves short_filled_qty=300
    cfg_r1 = HbStockSellerConfig(
        mode="LIVE", bear_spread_enabled=True,
        state_file=str(tmp_path / "r1_s.json"), universe_file=str(tmp_path / "r1_u.json"), ledger_file=str(tmp_path / "r1_l.csv"),
    )
    kite_r1 = FakeKite({}, [], [])
    kite_r1.net_positions = [
        {"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -150, "average_price": 80.0},
        {"tradingsymbol": "NIFTY26DEC25800CE", "quantity": 300, "average_price": 20.0},
    ]
    om_r1 = FakeOrderManager("LIVE")
    desk_r1 = HbStockSellerDesk(cfg_r1, kite_r1, om_r1, FakeNotifier(), now_fn=lambda: eval_dt)
    sp_r1 = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=s_tsym, long_tsym=l_tsym, short_strike=25000.0, long_strike=25800.0,
        expiry=exp_s, lot_size=75, lots=4, target_qty=300,
        short_filled_qty=300, long_filled_qty=300, short_exit_filled_qty=150, short_exit_price=40.0,
        status="OPEN", short_entry_price=80.0, long_entry_price=20.0, entry_credit=60.0, entry_time=eval_dt.isoformat(),
    )
    desk_r1.state.bear_spreads["NIFTY"] = sp_r1
    desk_r1._reconcile_live_positions(eval_dt)
    assert sp_r1.short_filled_qty == 300 and sp_r1.short_exit_filled_qty == 150
    res_r1 = desk_r1.spread_executor.exit_bear_spread(sp_r1, short_ask=50.0, long_bid=15.0, reason="PREM_SL", kite=kite_r1)
    assert res_r1.success and sp_r1.status == "CLOSED"
    assert ("BUY", s_tsym, 150, "LIMIT") in om_r1.calls
    assert ("SELL", l_tsym, 300, "MARKET") in om_r1.calls

    # Same Critical #1 guard after partial emergency exit (150/300 closed on both legs, broker holds -150/+150)
    sp_r1b = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=s_tsym, long_tsym=l_tsym, short_strike=25000.0, long_strike=25800.0,
        expiry=exp_s, lot_size=75, lots=4, target_qty=300,
        short_filled_qty=300, long_filled_qty=300,
        short_exit_filled_qty=150, short_exit_price=45.0,
        long_exit_filled_qty=150, long_exit_price=25.0,
        status="OPEN", short_entry_price=80.0, long_entry_price=20.0, entry_credit=60.0, entry_time=eval_dt.isoformat(),
    )
    kite_r1.net_positions = [
        {"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -150},
        {"tradingsymbol": "NIFTY26DEC25800CE", "quantity": 150},
    ]
    desk_r1.state.bear_spreads["NIFTY"] = sp_r1b
    desk_r1._reconcile_live_positions(eval_dt)
    assert sp_r1b.short_filled_qty == 300 and sp_r1b.long_filled_qty == 300

    # 2. Medium #4: Prior partial exit followed by external closure preserves cumulative qty & blended price
    kite_m4 = FakeKite({}, [], [])
    kite_m4.net_positions = [{"tradingsymbol": "OTHER", "quantity": 1}]
    desk_m4 = HbStockSellerDesk(cfg_r1, kite_m4, FakeOrderManager("LIVE"), FakeNotifier(), now_fn=lambda: eval_dt)
    pos_m4 = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry=exp_s, lot_size=50, target_qty=500,
        filled_qty=300, exit_filled_qty=200, exit_price=12.0, last_opt_ltp=8.0, entry_price=20.0,
        status="OPEN", entry_time=eval_dt.isoformat(),
    )
    sp_m4 = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=s_tsym, long_tsym=l_tsym, lot_size=75, lots=4, target_qty=300,
        short_filled_qty=300, long_filled_qty=300, short_exit_filled_qty=150, short_exit_price=40.0,
        long_entry_price=20.0, short_entry_price=80.0, last_short_ask=50.0, last_long_bid=16.0,
        status="OPEN", entry_time=eval_dt.isoformat(),
    )
    desk_m4.state.positions["BEL"] = pos_m4
    desk_m4.state.bear_spreads["NIFTY"] = sp_m4
    desk_m4._reconcile_live_positions(eval_dt)
    assert pos_m4.exit_filled_qty == 500 and pos_m4.exit_price == pytest.approx(9.6)
    assert sp_m4.short_exit_filled_qty == 300 and sp_m4.short_exit_price == pytest.approx(45.0)
    assert sp_m4.long_exit_filled_qty == 300 and sp_m4.long_exit_price == pytest.approx(16.0)

    # 3. Medium #3: Non-terminal partial fill with average_price=0.0 persists fallback_px instead of 0.0
    om_m3 = FakeOrderManager("LIVE")
    ex_m3p = HbStockExecutor(om_m3, JsonStateStore(tmp_path / "m3p.json"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos_m3 = ShortPutPosition(
        underlying="BEL", opt_tsym="NFO:BEL_PE", strike=300.0, expiry=exp_s, lot_size=50,
        target_qty=200, filled_qty=200, status="EXITING", entry_price=25.0,
    )
    r_nt = ex_m3p._apply_exit_status(pos_m3, "ORD_M3", "OPEN", 100, 0.0, "TP_55PCT", fallback_px=20.0)
    assert r_nt.unresolved and pos_m3.unresolved_recorded_px == pytest.approx(20.0)
    om_m3.orders["ORD_M3"] = {"status": "COMPLETE", "filled_quantity": 200, "average_price": 24.0}
    r_ok = ex_m3p.reconcile_unresolved_order(pos_m3, kite=kite_r1)
    assert r_ok.success and pos_m3.exit_price == pytest.approx(24.0)

    # BearSpreadExecutor non-terminal avg_px=0.0 stores fallback_px on short & long
    ex_m3b = BearSpreadExecutor(om_m3, HbStockSellerConfig(mode="LIVE"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    sp_m3 = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=s_tsym, long_tsym=l_tsym, lot_size=75, lots=4, target_qty=300,
        short_filled_qty=300, long_filled_qty=300, status="EXITING_SHORT",
    )
    r_bnt = ex_m3b._apply_short_exit_status(sp_m3, "ORD_BM3", "OPEN", 150, 0.0, fallback_px=40.0)
    assert r_bnt.unresolved and sp_m3.unresolved_recorded_px == pytest.approx(40.0)
    r_bok = ex_m3b._apply_short_exit_status(sp_m3, "ORD_BM3", "COMPLETE", 300, 44.0, already_recorded_qty=sp_m3.unresolved_recorded_qty, already_recorded_px=sp_m3.unresolved_recorded_px)
    assert r_bok.success and sp_m3.short_exit_price == pytest.approx(44.0)

    # 4. Medium #5: Dead long quote + LTP (l_pay={}, l_ltp=0.0) skips spread valuation even if last_long_bid > 0
    kite_m5 = FakeKite({}, [], [])
    kite_m5.ltp_map = {s_tsym: 120.0}  # no l_tsym LTP & no quotes
    kite_m5.quote_map = {s_tsym: {"last_price": 120.0, "depth": {"buy": [{"price": 119.0}], "sell": [{"price": 120.0}]}}}
    desk_m5 = HbStockSellerDesk(
        HbStockSellerConfig(mode="PAPER", bear_spread_enabled=True, bear_sl_mult=1.5, state_file=str(tmp_path / "m5.json"), universe_file=str(tmp_path / "m5u.json"), ledger_file=str(tmp_path / "m5l.csv")),
        kite_m5, FakeOrderManager("PAPER"), FakeNotifier(), now_fn=lambda: eval_dt,
    )
    sp_m5 = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=s_tsym, long_tsym=l_tsym, expiry=exp_s, lot_size=75, lots=2, target_qty=150,
        short_filled_qty=150, long_filled_qty=150, status="OPEN", short_entry_price=80.0, long_entry_price=20.0,
        entry_credit=60.0, last_long_bid=35.0, last_spread_val=45.0,
    )
    desk_m5.state.bear_spreads["NIFTY"] = sp_m5
    assert desk_m5._monitor_bear_spreads(eval_dt) == []
    assert sp_m5.status == "OPEN" and sp_m5.last_spread_val == pytest.approx(45.0)

    # 5. Slice-exception partial fills in BearSpreadExecutor _exit_short_leg & _submit_long_sell are never double-counted
    class SpreadSliceOM(FakeOrderManager):
        def __init__(self) -> None:
            super().__init__("LIVE")
            self.orders["SL_B_SH"] = {"status": "COMPLETE", "filled_quantity": 300, "average_price": 50.0}
            self.orders["SL_B_LG"] = {"status": "COMPLETE", "filled_quantity": 300, "average_price": 16.0}

        def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.calls.append(("BUY", symbol, quantity, str(kwargs.get("order_type", "LIMIT"))))
            exc = RuntimeError("short slice 2 fail")
            setattr(exc, "placed_order_ids", ["SL_B_SH"])
            setattr(exc, "unconfirmed_submit", False)
            setattr(exc, "filled_quantity", 150)
            setattr(exc, "average_price", 46.0)
            raise exc

        def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            self.calls.append(("SELL", symbol, quantity, str(kwargs.get("order_type", "LIMIT"))))
            exc = RuntimeError("long slice 2 fail")
            setattr(exc, "placed_order_ids", ["SL_B_LG"])
            setattr(exc, "unconfirmed_submit", False)
            setattr(exc, "filled_quantity", 150)
            setattr(exc, "average_price", 18.0)
            raise exc

    ex_ss = BearSpreadExecutor(SpreadSliceOM(), HbStockSellerConfig(mode="LIVE"), fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    sp_ss = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=s_tsym, long_tsym=l_tsym, lot_size=75, lots=4, target_qty=300,
        short_filled_qty=300, long_filled_qty=300, status="OPEN", short_entry_price=80.0, long_entry_price=20.0,
    )
    res_ss = ex_ss.exit_bear_spread(sp_ss, short_ask=50.0, long_bid=16.0, reason="PREM_SL", kite=None)
    assert res_ss.success and sp_ss.status == "CLOSED"
    assert sp_ss.short_exit_filled_qty == 300 and sp_ss.long_exit_filled_qty == 300

    # 6. ManagedKiteClient.basket_order_margins TokenException refresh & retry
    class RawBasketBroker:
        def __init__(self) -> None:
            self.calls = 0
            self.tokens: List[str] = []

        def set_access_token(self, access_token: str) -> None:
            self.tokens.append(access_token)

        def basket_order_margins(self, params: List[Dict[str, Any]]) -> Dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                raise TokenException("session expired")
            return {"final": {"total": 120000.0}}

        def profile(self) -> Dict[str, Any]:
            return {"user_id": "TEST"}

    raw_bk: Any = RawBasketBroker()
    managed_bk = ManagedKiteClient(raw_bk, api_key="k1", access_token="old_tok", needs_validation=False)
    monkeypatch.setattr(managed_bk, "_sync_from_shared_session", lambda: False)

    def _fake_recover(failed_token: Optional[str] = None) -> bool:
        managed_bk.set_access_token("new_tok")
        return True

    monkeypatch.setattr(managed_bk, "_recover_session", _fake_recover)
    out_bm = managed_bk.basket_order_margins([{"tradingsymbol": "NIFTY26DEC25000CE"}])
    assert out_bm["final"]["total"] == pytest.approx(120000.0) and raw_bk.calls == 2 and raw_bk.tokens == ["new_tok"]

    # 7. Flat EXITING ShortPut recovery via desk._recover_interrupted_positions + ORPHAN_LONG_CLEANUP restart recovery
    cfg_rec = HbStockSellerConfig(
        mode="LIVE", bear_spread_enabled=True,
        state_file=str(tmp_path / "rec_s.json"), universe_file=str(tmp_path / "rec_u.json"), ledger_file=str(tmp_path / "rec_l.csv"),
    )
    kite_rec = FakeKite({}, [], [])
    kite_rec.net_positions = [{"tradingsymbol": "NIFTY26DEC25800CE", "quantity": 300}]
    om_rec = FakeOrderManager("LIVE")
    desk_rec = HbStockSellerDesk(cfg_rec, kite_rec, om_rec, FakeNotifier(), now_fn=lambda: eval_dt)
    desk_rec.state.positions["HAL"] = ShortPutPosition(
        underlying="HAL", opt_tsym="NFO:HAL_PE", strike=4000.0, expiry=exp_s, lot_size=150,
        target_qty=300, filled_qty=300, status="EXITING", exit_order_id="", entry_price=40.0, last_opt_ltp=15.0,
        pending_exit_reason="TP_55PCT", entry_time=eval_dt.isoformat(),
    )
    desk_rec.state.positions["INFY"] = ShortPutPosition(
        underlying="INFY", opt_tsym="NFO:INFY_PE", strike=1800.0, expiry=exp_s, lot_size=400,
        target_qty=400, filled_qty=0, exit_filled_qty=400, exit_price=8.0, status="EXITING", exit_order_id="",
        entry_price=20.0, pending_exit_reason="TP_55PCT", entry_time=eval_dt.isoformat(),
    )
    desk_rec.state.bear_spreads["NIFTY"] = BearCallSpreadPosition(
        underlying="NIFTY", short_tsym=s_tsym, long_tsym=l_tsym, lot_size=75, lots=4, target_qty=300,
        short_filled_qty=300, short_exit_filled_qty=300, short_exit_price=70.0, short_entry_price=80.0,
        long_filled_qty=300, long_entry_price=20.0, last_long_bid=16.0,
        status="EXITING_LONG", exit_long_order_id="", pending_exit_reason="ORPHAN_LONG_CLEANUP", entry_time=eval_dt.isoformat(),
    )
    rec_events = desk_rec._recover_interrupted_positions(eval_dt)
    assert len(rec_events) == 3
    assert "HAL" not in desk_rec.state.positions and "INFY" not in desk_rec.state.positions and "NIFTY" not in desk_rec.state.bear_spreads
    assert len(desk_rec.state.closed_trades) == 3
    assert ("SELL", l_tsym, 300, "MARKET") in om_rec.calls







