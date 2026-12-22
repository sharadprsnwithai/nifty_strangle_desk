from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

from kiteconnect.exceptions import TokenException
import pytest

from notifications.formatters import format_mcx_buyer_entry, format_mcx_buyer_error, format_mcx_buyer_exit
from scripts import run_mcx_option_buyer_desk as cli
from strategy.mcx_option_buyer.desk import McxOptionBuyerDesk
from strategy.mcx_option_buyer.executor import McxOptionBuyerExecutor
from strategy.mcx_option_buyer.models import (
    McxOptionBuyerConfig,
    OptionBuyerDeskState,
    OptionBuyerPositionState,
)
from strategy.mcx_option_buyer.signals import (
    evaluate_breakout_signal,
    evaluate_chandelier_on_completed_bars,
    evaluate_daily_regime_and_iv,
    resolve_option_and_futures,
    solve_itm_strike,
    validate_long_option_liquidity,
)
from strategy.mcx_option_buyer.specs import get_mcx_option_buyer_spec
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore


def _make_daily_bars(end_day: date, n_days: int = 90, trend: str = "BULL", spike_last_vol: bool = False) -> List[Dict[str, Any]]:
    bars: List[Dict[str, Any]] = []
    px = 117000.0 if trend == "BULL" else 135000.0
    start_day = end_day - timedelta(days=n_days)
    for i in range(n_days):
        d = start_day + timedelta(days=i)
        if d.weekday() >= 5:
            continue
        if trend == "BULL":
            px *= 1.002 if i % 2 == 0 else 0.9995
        else:
            px *= 0.998 if i % 2 == 0 else 1.0005
        if spike_last_vol and i >= n_days - 10:
            px *= 1.045 if i % 2 == 0 else 0.955
        bars.append({"date": d, "open": px * 0.999, "high": px * 1.003, "low": px * 0.997, "close": px, "volume": 10000})
    if not spike_last_vol and bars:
        # Anchor last prior daily close near 125000 so causal basis_factor ~ 1.0 in tests
        target = 125000.0 if trend == "BULL" else 124500.0
        bars[-1]["close"] = target
    return bars


def _make_15m_breakout_bars(now_ist: datetime, n_bars: int = 240, direction: str = "BULL") -> List[Dict[str, Any]]:
    bars: List[Dict[str, Any]] = []
    base = 125000.0
    start = now_ist - timedelta(minutes=15 * n_bars)
    for i in range(n_bars - 1):
        ts = start + timedelta(minutes=15 * i)
        o = base + (i % 5) * 15.0
        c = o + (10.0 if i % 2 == 0 else -10.0)
        h = max(o, c) + 30.0
        l = min(o, c) - 30.0
        bars.append({"date": ts, "open": o, "high": h, "low": l, "close": c, "volume": 500})

    # Final completed breakout bar (ending at now_ist - 15m -> ts = now_ist - 15m)
    b_ts = now_ist - timedelta(minutes=15)
    if direction == "BULL":
        bars.append({"date": b_ts, "open": 125050.0, "high": 125500.0, "low": 125040.0, "close": 125480.0, "volume": 2500})
    else:
        bars.append({"date": b_ts, "open": 125050.0, "high": 125060.0, "low": 124600.0, "close": 124620.0, "volume": 2500})
    return bars


class FakeKite:
    def __init__(self, direction: str = "BULL", opt_bid: float = 3190.0, opt_ask: float = 3205.0, spike_iv: bool = False) -> None:
        self.direction = direction
        self.opt_bid = opt_bid
        self.opt_ask = opt_ask
        self.spike_iv = spike_iv
        self.calls: List[str] = []
        self.net_positions: List[Dict[str, Any]] = []
        self.now_ref = datetime(2026, 12, 21, 18, 15)
        self.custom_intraday: List[Dict[str, Any]] | None = None

    def instruments(self, exchange: Any = None) -> List[Dict[str, Any]]:
        self.calls.append("instruments")
        return [
            {"name": "GOLDM", "instrument_type": "CE", "expiry": date(2026, 12, 24), "tradingsymbol": "GOLDM26DEC125000CE_NEAR", "strike": 125000.0, "instrument_token": 99},
            {"name": "GOLDM", "instrument_type": "CE", "expiry": date(2027, 1, 29), "tradingsymbol": "GOLDM27JAN125000CE", "strike": 125000.0, "instrument_token": 101},
            {"name": "GOLDM", "instrument_type": "PE", "expiry": date(2027, 1, 29), "tradingsymbol": "GOLDM27JAN125000PE", "strike": 125000.0, "instrument_token": 102},
            {"name": "GOLDM", "instrument_type": "FUT", "expiry": date(2027, 2, 5), "tradingsymbol": "GOLDM27FEBFUT", "strike": 0.0, "instrument_token": 201},
        ]

    def historical_data(self, token: Any, from_dt: Any, to_dt: Any, interval: str, continuous: bool = False) -> List[Dict[str, Any]]:
        self.calls.append(f"hist:{interval}:cont={continuous}")
        if interval == "day":
            return _make_daily_bars(self.now_ref.date(), 110, trend=self.direction, spike_last_vol=self.spike_iv)
        if self.custom_intraday is not None:
            return self.custom_intraday
        return _make_15m_breakout_bars(self.now_ref, 240, direction=self.direction)

    def ltp(self, *syms: Any) -> Dict[str, Any]:
        return {"MCX:GOLDM27FEBFUT": {"last_price": 125480.0}}

    def quote(self, syms: Any) -> Dict[str, Any]:
        self.calls.append("quote")
        return {
            "MCX:GOLDM27JAN125000CE": {
                "last_price": 0.5 * (self.opt_bid + self.opt_ask),
                "oi": 2500,
                "depth": {"buy": [{"price": self.opt_bid}], "sell": [{"price": self.opt_ask}]},
            },
            "MCX:GOLDM27JAN125000PE": {
                "last_price": 0.5 * (self.opt_bid + self.opt_ask),
                "oi": 2500,
                "depth": {"buy": [{"price": self.opt_bid}], "sell": [{"price": self.opt_ask}]},
            },
            "MCX:GOLDM27FEBFUT": {
                "last_price": 125480.0,
                "oi": 5000,
                "depth": {"buy": [{"price": 125475.0}], "sell": [{"price": 125485.0}]},
            },
        }

    def positions(self) -> Dict[str, Any]:
        return {"net": self.net_positions, "day": []}


class StubOrderManager:
    def __init__(self, mode: str = "LIVE", kite: Any = None) -> None:
        self.mode = mode
        self.kite = kite
        self.lot_size = 1
        self.statuses: Dict[str, Dict[str, Any]] = {}
        self.placed: List[Dict[str, Any]] = []
        self.cancelled: List[str] = []
        self._seq = 0

    def set_lot_size(self, lot_size: int) -> None:
        self.lot_size = lot_size

    def buy(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._seq += 1
        oid = f"BUY-{self._seq}"
        self.placed.append({"side": "BUY", "symbol": symbol, "qty": quantity, "price": price, "oid": oid})
        return {"order_id": oid, "status": "SUBMITTED"}

    def sell(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._seq += 1
        oid = f"SELL-{self._seq}"
        self.placed.append({"side": "SELL", "symbol": symbol, "qty": quantity, "price": price, "oid": oid})
        return {"order_id": oid, "status": "SUBMITTED"}

    def buy_to_cover(self, symbol: str, quantity: int, price: float, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.buy(symbol, quantity, price, *args, **kwargs)

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        return self.statuses.get(order_id, {"status": "COMPLETE", "filled_quantity": 1, "average_price": 3205.0})

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.append(order_id)
        return True


def test_models_lossless_roundtrip_and_specs() -> None:
    cfg = McxOptionBuyerConfig.from_dict(
        {"symbols": ["goldm"], "strategy_mode": "intraday", "lots": 2, "custom_flag": "keep_me"}
    )
    assert cfg.symbols == ("GOLDM",)
    assert cfg.is_intraday is True
    assert cfg.bar_interval == "60minute"
    assert cfg.chandelier_atr_mult == 2.2
    assert cfg.to_dict()["custom_flag"] == "keep_me"
    assert McxOptionBuyerConfig.from_dict(cfg.to_dict()) == cfg

    desk_state = OptionBuyerDeskState.from_dict(
        {
            "mode": "PAPER",
            "strategy_mode": "SWING",
            "positions": {"GOLDM": {"status": "OPEN", "symbol": "GOLDM", "opt_tsym": "MCX:G", "extra_pos_key": 7}},
            "closed_trades": [{"net_pnl": 1200.0}],
            "desk_extra": "preserved",
        }
    )
    roundtrip = desk_state.to_dict()
    assert roundtrip["desk_extra"] == "preserved"
    assert roundtrip["positions"]["GOLDM"]["extra_pos_key"] == 7
    assert get_mcx_option_buyer_spec("MCX:SILVERM27FEBFUT").strike_step == 1000.0
    with pytest.raises(ValueError):
        get_mcx_option_buyer_spec("CRUDEOIL")


def test_signals_and_liquidity_gates() -> None:
    today = date(2026, 12, 21)
    pair = resolve_option_and_futures(FakeKite().instruments(), "GOLDM", today, min_dte=8)
    assert pair is not None
    assert pair.opt_expiry == date(2027, 1, 29)  # skipped 2026-12-24 (< 8 DTE)

    assert solve_itm_strike(125480.0, "CE", 500.0, itm_steps=1) == 125000.0
    assert solve_itm_strike(125480.0, "PE", 500.0, itm_steps=1) == 126000.0

    ok_liq, _, bid, ask, oi = validate_long_option_liquidity(
        {"oi": 500, "depth": {"buy": [{"price": 3190.0}], "sell": [{"price": 3205.0}]}}
    )
    assert ok_liq is True and bid == 3190.0 and ask == 3205.0 and oi == 500

    bad_spread, reason, *_ = validate_long_option_liquidity(
        {"oi": 500, "depth": {"buy": [{"price": 3000.0}], "sell": [{"price": 3200.0}]}},
        max_spread_pct=0.015,
    )
    assert bad_spread is False and "Wide spread" in reason

    now_ist = datetime(2026, 12, 21, 18, 15)
    reg_ok = evaluate_daily_regime_and_iv(_make_daily_bars(today, 110, "BULL", False), today, 0.90, 0.20, 0.80)
    assert reg_ok is not None and reg_ok.bull_regime is True and reg_ok.iv_ok is True

    sig = evaluate_breakout_signal(_make_15m_breakout_bars(now_ist, 240, "BULL"), reg_ok, is_intraday=False, now_ist=now_ist, today=today)
    assert sig is not None and sig[0] == "BULL"

    reg_spike = evaluate_daily_regime_and_iv(_make_daily_bars(today, 110, "BULL", True), today, 0.90, 0.20, 0.80)
    assert reg_spike is not None and reg_spike.iv_ok is False
    assert evaluate_breakout_signal(_make_15m_breakout_bars(now_ist, 240, "BULL"), reg_spike, is_intraday=False, now_ist=now_ist, today=today) is None


def test_desk_paper_lifecycle_entry_hold_hard_sl_and_atr_trail(tmp_path: Path) -> None:
    state_path = tmp_path / "buyer_state.json"
    ledger_path = tmp_path / "ledger.csv"
    cfg = McxOptionBuyerConfig(symbols=("GOLDM",), lots=1, mode="PAPER", strategy_mode="SWING", state_file=str(state_path))
    kite = FakeKite("BULL", opt_bid=3190.0, opt_ask=3205.0)
    desk = McxOptionBuyerDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=ledger_path,
    )

    # Off-market Sunday -> zero Kite API calls
    closed_res = desk.step(now_ist=datetime(2026, 12, 20, 18, 15))
    assert closed_res["action"] == "SESSION_CLOSED"
    assert kite.calls == []

    # Monday 18:15 IST -> enters GOLDM27JAN125000CE
    res_ent = desk.step(now_ist=datetime(2026, 12, 21, 18, 15))
    assert res_ent["action"] == "OK"
    assert res_ent["results"]["GOLDM"]["action"] == "ENTERED"
    assert desk.state.positions["GOLDM"].status == "OPEN"

    # Price holds -> HOLD
    res_hold = desk.step(now_ist=datetime(2026, 12, 21, 18, 20))
    assert res_hold["results"]["GOLDM"]["action"] == "HOLD"

    # Option bid drops >= 28% -> HARD_OPT_SL triggers and records CSV ledger
    kite.opt_bid = 2250.0
    kite.opt_ask = 2265.0
    res_sl = desk.step(now_ist=datetime(2026, 12, 21, 18, 25))
    assert res_sl["results"]["GOLDM"]["action"] == "EXITED"
    assert res_sl["results"]["GOLDM"]["reason"] == "HARD_OPT_SL"
    assert desk.state.positions["GOLDM"].status == "IDLE"
    assert len(desk.state.closed_trades) == 1
    assert ledger_path.exists()

    # Verify ATR Chandelier exit on completed bar drop
    bars = _make_15m_breakout_bars(datetime(2026, 12, 22, 18, 15), 240, "BULL")
    entry_ts = bars[-1]["date"].isoformat()
    bars.append({"date": datetime(2026, 12, 22, 18, 15), "open": 125480.0, "high": 125600.0, "low": 125400.0, "close": 125550.0, "volume": 1000})
    bars.append({"date": datetime(2026, 12, 22, 18, 30), "open": 125550.0, "high": 125560.0, "low": 124400.0, "close": 124500.0, "volume": 2000})
    hit, best_sp, nb, _ = evaluate_chandelier_on_completed_bars(
        bars, entry_ts, entry_ts, "CE", 125480.0, 5.5, datetime(2026, 12, 22, 18, 45), False, date(2026, 12, 22), 0.0
    )
    assert hit is True and best_sp >= 125600.0 and nb >= 1


def test_live_unresolved_exit_reconciliation_and_pre_exit_flat(tmp_path: Path) -> None:
    state_path = tmp_path / "live_state.json"
    ledger_path = tmp_path / "live_ledger.csv"
    cfg = McxOptionBuyerConfig(symbols=("GOLDM",), lots=2, mode="LIVE", strategy_mode="SWING", state_file=str(state_path))
    kite = FakeKite("BULL", opt_bid=3500.0, opt_ask=3515.0)
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN125000CE", "quantity": 2}]
    om = StubOrderManager(mode="LIVE", kite=kite)

    # Simulate timeout on SELL exit order -> stays unresolved EXITING
    om.statuses["SELL-1"] = {"status": "OPEN", "filled_quantity": 0, "average_price": 0.0}
    spec = get_mcx_option_buyer_spec("GOLDM")
    store = JsonStateStore(state_path)
    executor = McxOptionBuyerExecutor(om, spec, store, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    desk = McxOptionBuyerDesk(kite=kite, order_manager=om, config=cfg, state_store=store, ledger_path=ledger_path, executors={"GOLDM": executor})

    pos = desk.state.get_position("GOLDM", 10, "LIVE")
    pos.status = "OPEN"
    pos.direction = "BULL"
    pos.opt_type = "CE"
    pos.opt_tsym = "MCX:GOLDM27JAN125000CE"
    pos.opt_expiry = "2027-01-29"
    pos.fut_symbol = "MCX:GOLDM27FEBFUT"
    pos.fut_token = 201
    pos.lots = 2
    pos.filled_qty = 2
    pos.entry_price = 3000.0
    pos.entry_spot = 125480.0
    pos.best_spot = 125480.0
    pos.entry_time = "2026-12-21T18:15:00"
    pos.entry_bar_ts = "2026-12-21T18:00:00"
    pos.last_bar_ts = "2026-12-21T18:00:00"
    desk.save_state()

    # Trigger HARD_OPT_SL -> SELL-1 times out as OPEN -> EXIT_PENDING
    kite.opt_bid = 2100.0
    res1 = desk.step(now_ist=datetime(2026, 12, 21, 18, 25))
    assert res1["results"]["GOLDM"]["action"] == "EXIT_PENDING"
    assert desk.state.positions["GOLDM"].unresolved_order_id == "SELL-1"
    assert len(om.cancelled) == 1

    # On next poll, broker confirms SELL-1 filled completely & position is now 0 in net_positions!
    om.statuses["SELL-1"] = {"status": "COMPLETE", "filled_quantity": 2, "average_price": 2120.0}
    kite.net_positions = []
    res2 = desk.step(now_ist=datetime(2026, 12, 21, 18, 26))
    assert res2["results"]["GOLDM"]["action"] == "EXITED"
    assert desk.state.positions["GOLDM"].status == "IDLE"
    assert len(desk.state.closed_trades) == 1
    assert desk.state.closed_trades[0]["exit_price"] == 2120.0

    # Also test pre-exit already flat (explicit 0 qty in broker net list) skips placing a new sell order
    kite.net_positions = [{"exchange": "MCX", "tradingsymbol": "GOLDM27JAN125000CE", "quantity": 0}]
    pos2 = desk.state.get_position("GOLDM", 10, "LIVE")
    pos2.status = "OPEN"
    pos2.opt_tsym = "MCX:GOLDM27JAN125000CE"
    pos2.filled_qty = 1
    pos2.entry_price = 3000.0
    placed_before = len(om.placed)
    r_flat = executor.exit_long(pos2, 3100.0, "ATR_TRAIL", desk.save_state)
    assert r_flat.ok is True
    assert len(om.placed) == placed_before


def test_intraday_eod_and_pre_expiry_exits(tmp_path: Path) -> None:
    kite = FakeKite("BULL", opt_bid=3300.0, opt_ask=3315.0)
    cfg = McxOptionBuyerConfig(
        symbols=("GOLDM",),
        lots=1,
        mode="PAPER",
        strategy_mode="INTRADAY",
        state_file=str(tmp_path / "intra.json"),
    )
    desk = McxOptionBuyerDesk(
        kite=kite,
        order_manager=OrderManager("PAPER", product="NRML"),
        config=cfg,
        ledger_path=tmp_path / "intra_ledger.csv",
    )
    pos = desk.state.get_position("GOLDM", 10, "PAPER")
    pos.status = "OPEN"
    pos.direction = "BULL"
    pos.opt_type = "CE"
    pos.opt_tsym = "MCX:GOLDM27JAN125000CE"
    pos.opt_expiry = "2027-01-29"
    pos.fut_symbol = "MCX:GOLDM27FEBFUT"
    pos.fut_token = 201
    pos.lots = 1
    pos.filled_qty = 1
    pos.entry_price = 3100.0
    pos.entry_spot = 125480.0
    pos.best_spot = 125480.0
    pos.entry_time = "2026-12-21T18:15:00"
    desk.save_state()

    res_eod = desk.step(now_ist=datetime(2026, 12, 21, 23, 12))
    assert res_eod["results"]["GOLDM"]["action"] == "EXITED"
    assert res_eod["results"]["GOLDM"]["reason"] == "INTRADAY_EOD"

    # Pre-expiry exit in SWING mode when <= 3 DTE
    cfg_sw = McxOptionBuyerConfig(symbols=("GOLDM",), lots=1, mode="PAPER", strategy_mode="SWING", state_file=str(tmp_path / "sw.json"))
    desk_sw = McxOptionBuyerDesk(kite=kite, order_manager=OrderManager("PAPER", product="NRML"), config=cfg_sw, ledger_path=tmp_path / "sw_ledger.csv")
    pos_sw = desk_sw.state.get_position("GOLDM", 10, "PAPER")
    pos_sw.status = "OPEN"
    pos_sw.direction = "BULL"
    pos_sw.opt_type = "CE"
    pos_sw.opt_tsym = "MCX:GOLDM27JAN125000CE"
    pos_sw.opt_expiry = "2026-12-24"
    pos_sw.fut_symbol = "MCX:GOLDM27FEBFUT"
    pos_sw.fut_token = 201
    pos_sw.lots = 1
    pos_sw.filled_qty = 1
    pos_sw.entry_price = 3100.0
    pos_sw.entry_time = "2026-12-15T18:15:00"
    desk_sw.save_state()

    res_pre = desk_sw.step(now_ist=datetime(2026, 12, 21, 18, 15))
    assert res_pre["results"]["GOLDM"]["action"] == "EXITED"
    assert res_pre["results"]["GOLDM"]["reason"] == "PRE_EXPIRY"


def test_token_refresh_formatters_and_cli_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Token refresh path
    class TokenThenOkKite(FakeKite):
        def __init__(self) -> None:
            super().__init__()
            self.fail_once = True

        def instruments(self, exchange: Any = None) -> List[Dict[str, Any]]:
            if self.fail_once:
                self.fail_once = False
                raise TokenException("token expired")
            return super().instruments(exchange)

    refreshed_calls = 0

    def refresher(k: Any, force_login: bool = False) -> Any:
        nonlocal refreshed_calls
        refreshed_calls += 1
        return k

    desk = McxOptionBuyerDesk(
        kite=TokenThenOkKite(),
        order_manager=OrderManager("PAPER", product="NRML"),
        config=McxOptionBuyerConfig(symbols=("GOLDM",), state_file=str(tmp_path / "tok.json")),
        session_refresher=refresher,
        ledger_path=tmp_path / "tok_ledger.csv",
    )
    res = desk.step(now_ist=datetime(2026, 12, 21, 18, 15))
    assert refreshed_calls == 1
    assert res["results"]["GOLDM"]["action"] == "ENTERED"

    # Formatters escape HTML cleanly
    msg_e = format_mcx_buyer_entry("PAPER", "SWING", "GOLDM", "BULL", "MCX:G<1>", 1, 3200.0, 2304.0, 125480.0, 18, 0.22)
    msg_x = format_mcx_buyer_exit("PAPER", "SWING", "GOLDM", "ATR_TRAIL", "MCX:G<1>", 1, 3200.0, 4100.0, 8800.0, 200.0)
    msg_err = format_mcx_buyer_error("GOLDM", "bad <err>")
    assert "&lt;1&gt;" in msg_e and "&lt;1&gt;" in msg_x and "&lt;err&gt;" in msg_err

    # CLI refuses --live --once
    monkeypatch.setattr(cli, "setup_logging", lambda **kwargs: None)
    assert cli.main(["--live", "--once", "--log-dir", str(tmp_path)]) == 2
