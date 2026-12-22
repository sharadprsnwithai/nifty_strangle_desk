"""Unit, signal, execution, recovery, and CLI tests for index_gamma_buyer (--paper default)."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from scripts import run_index_gamma_buyer_desk as cli
from strategy.index_gamma_buyer.desk import IndexGammaBuyerDesk
from strategy.index_gamma_buyer.executor import IndexGammaBuyerExecutor
from strategy.index_gamma_buyer.models import (
    GammaBuyerDeskState,
    GammaBuyerPositionState,
    IndexGammaBuyerConfig,
)
from strategy.index_gamma_buyer.signals import (
    check_oi_unwinding,
    check_option_volume_surge,
    evaluate_gamma_exit,
    evaluate_spot_ema_exit,
    find_day_hl_5m_breakout,
    find_spot_coil_breakout,
    resolve_zero_dte_expiry,
    solve_strike_for_offset,
)
from strategy.index_gamma_buyer.specs import (
    calculate_long_option_costs,
    get_index_gamma_buyer_spec,
)
from strategy.order_manager import OrderManager
from strategy.state_store import JsonStateStore


def _make_instruments(nifty_exp: date, sensex_exp: date) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for k in (25250.0, 25300.0, 25350.0, 25400.0, 25450.0):
        for ot, offset in (("CE", 10), ("PE", 20)):
            rows.append({
                "name": "NIFTY",
                "tradingsymbol": f"NIFTY26D22{int(k)}{ot}",
                "instrument_type": ot,
                "expiry": nifty_exp.isoformat(),
                "strike": k,
                "lot_size": 65,
                "instrument_token": int(k) * 10 + offset,
            })
    for k in (82700.0, 82800.0, 82900.0):
        for ot, offset in (("CE", 30), ("PE", 40)):
            rows.append({
                "name": "SENSEX",
                "tradingsymbol": f"SENSEX26D24{int(k)}{ot}",
                "instrument_type": ot,
                "expiry": sensex_exp.isoformat(),
                "strike": k,
                "lot_size": 20,
                "instrument_token": int(k) * 10 + offset,
            })
    return rows


def _make_coil_spot_1m(trade_day: date, break_up: bool = True) -> List[Dict[str, Any]]:
    bars: List[Dict[str, Any]] = []
    start = datetime.combine(trade_day, time(13, 30))
    # Build 55 bars: gradual rise up to TWAP then tight 20m coil around 25350, then breakout bar
    for i in range(55):
        dt = start + timedelta(minutes=i)
        if i < 34:
            px = 25310.0 + i * 1.2
            bars.append({"date": dt, "open": px - 1.0, "high": px + 2.0, "low": px - 2.0, "close": px, "volume": 0})
        elif i < 54:
            # 20m tight coil in [25345, 25360] (width 15 pts = 0.059%)
            px = 25350.0 + (2.0 if i % 2 == 0 else -2.0)
            bars.append({"date": dt, "open": px, "high": 25359.0, "low": 25346.0, "close": px, "volume": 0})
        else:
            if break_up:
                bars.append({"date": dt, "open": 25354.0, "high": 25375.0, "low": 25353.0, "close": 25372.0, "volume": 0})
            else:
                bars.append({"date": dt, "open": 25348.0, "high": 25350.0, "low": 25325.0, "close": 25328.0, "volume": 0})
    return bars


def _make_opt_1m_bars(trade_day: date, surge: bool = True) -> List[Dict[str, Any]]:
    bars: List[Dict[str, Any]] = []
    start = datetime.combine(trade_day, time(14, 0))
    for i in range(25):
        dt = start + timedelta(minutes=i)
        vol = 17_200_000 if (i == 24 and surge) else 4_900_000
        bars.append({"date": dt, "open": 25.0, "high": 35.0, "low": 24.0, "close": 33.5, "volume": vol})
    return bars


class _FakeBroker:
    def __init__(
        self,
        instruments_by_exch: Dict[str, List[Dict[str, Any]]],
        ltps: Dict[str, float],
        quotes: Dict[str, Dict[str, Any]],
        bars_by_token: Dict[int, List[Dict[str, Any]]],
        net_positions: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._insts = instruments_by_exch
        self._ltps = ltps
        self._quotes = quotes
        self._bars = bars_by_token
        self._net = net_positions if net_positions is not None else []
        self.calls: List[str] = []

    def instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        if exchange is None:
            return [row for rows in self._insts.values() for row in rows]
        return list(self._insts.get(exchange, []))

    def ltp(self, symbols: Any) -> Dict[str, Any]:
        return {s: {"last_price": self._ltps[s]} for s in symbols if s in self._ltps}

    def quote(self, symbols: Any) -> Dict[str, Any]:
        return {s: self._quotes[s] for s in symbols if s in self._quotes}

    def historical_data(self, token: int, from_dt: Any, to_dt: Any, interval: str = "minute") -> List[Dict[str, Any]]:
        return list(self._bars.get(int(token), []))

    def positions(self) -> Dict[str, Any]:
        return {"net": list(self._net)}


def _quote_payload(ltp: float, bid: float, ask: float, oi: int, vol: int = 10_000_000) -> Dict[str, Any]:
    return {
        "last_price": ltp,
        "oi": oi,
        "volume": vol,
        "depth": {"buy": [{"price": bid}], "sell": [{"price": ask}]},
    }


def test_specs_long_costs_and_sensex_freeze_slicing() -> None:
    nifty = get_index_gamma_buyer_spec("NIFTY")
    sensex = get_index_gamma_buyer_spec("BFO:SENSEX26D2482800CE")
    assert nifty.options_exchange == "NFO" and nifty.spot_token == 256265 and nifty.default_lot_size == 65
    assert nifty.min_premium == 10.0 and nifty.max_premium == 300.0
    assert sensex.options_exchange == "BFO" and sensex.spot_token == 265 and sensex.default_lot_size == 20
    assert sensex.max_premium == 900.0

    # Long option: STT 0.1% hits SELL exit (100), stamp 0.003% hits BUY entry (40)
    costs = calculate_long_option_costs(entry_price=40.0, exit_price=100.0, quantity=65, slippage_per_share=0.0)
    assert costs["gross_pnl"] == 3900.0
    assert costs["stt"] == round(0.001 * 100.0 * 65, 2)
    assert costs["stamp_duty"] == round(0.00003 * 40.0 * 65, 2)

    # OrderManager splits BFO:SENSEX orders above 1000 qty aligned to lot_size=20
    slices = OrderManager._split_freeze_quantities(2040, "BFO:SENSEX26D2482800CE", lot_size=20)
    assert slices == [1000, 1000, 40]


def test_models_lossless_roundtrip_and_rollover() -> None:
    cfg = IndexGammaBuyerConfig.from_dict({"symbols": "nifty,sensex", "lots": 2, "custom_tag": "keep_me"})
    assert cfg.symbols == ("NIFTY", "SENSEX")
    assert cfg.signal_mode == "DAY_HL_5M"
    assert cfg.strike_offsets == (-2, -1)
    assert cfg.min_adx == 20.0
    assert cfg.spot_exit_ema_span == 9
    assert cfg.max_trades_per_symbol_per_day == 1
    assert cfg.to_dict()["custom_tag"] == "keep_me"

    coil_cfg = IndexGammaBuyerConfig.from_dict({"signal_mode": "COIL_1M"})
    assert coil_cfg.scan_start_ist == "13:15"
    assert coil_cfg.entry_cutoff_ist == "14:50"
    assert coil_cfg.spot_exit_ema_span == 0
    assert coil_cfg.vol_surge_mult == 2.0
    assert coil_cfg.require_oi_unwind is True
    assert coil_cfg.strike_offsets == (0, 1)
    assert coil_cfg.hard_sl_pct == 0.28
    assert coil_cfg.time_stop_minutes == 7
    assert coil_cfg.max_trades_per_symbol_per_day == 2

    raw_state = {
        "mode": "PAPER",
        "positions": {
            "NIFTY": {"symbol": "NIFTY", "status": "IDLE", "trade_date": "2026-12-21", "trades_today": 2, "extra_k": 42}
        },
        "oi_peaks": {"NFO:NIFTY26D2225350CE": {"prev_oi": 10000, "peak_oi": 12000}},
        "extra_desk": "preserved",
    }
    st = GammaBuyerDeskState.from_dict(raw_state)
    dumped = st.to_dict()
    assert dumped["extra_desk"] == "preserved"
    assert dumped["positions"]["NIFTY"]["extra_k"] == 42

    pos = st.positions["NIFTY"]
    pos.rollover_day("2026-12-22")
    assert pos.trades_today == 0 and pos.trade_date == "2026-12-22"


def test_signals_coil_volume_oi_and_exit_hierarchy() -> None:
    tday = date(2026, 12, 22)
    insts = _make_instruments(tday, date(2026, 12, 24))
    assert resolve_zero_dte_expiry(insts, "NIFTY", tday, max_dte=0) == tday
    assert resolve_zero_dte_expiry(insts, "SENSEX", tday, max_dte=0) is None
    assert solve_strike_for_offset(25372.0, "CE", 50.0, offset_steps=1) == 25400.0
    assert solve_strike_for_offset(25372.0, "PE", 50.0, offset_steps=1) == 25300.0

    bars = _make_coil_spot_1m(tday, break_up=True)
    sig = find_spot_coil_breakout(bars, now_ist=datetime.combine(tday, time(14, 25, 5)), coil_bars_1m=20, coil_max_range_pct=0.0022)
    assert sig is not None and sig.direction == "BULL" and sig.opt_type == "CE"

    ok_v, _, _, ratio = check_option_volume_surge(_make_opt_1m_bars(tday, surge=True), datetime.combine(tday, time(14, 25, 5)))
    assert ok_v is True and ratio > 3.0
    no_v, _, _, _ = check_option_volume_surge(_make_opt_1m_bars(tday, surge=False), datetime.combine(tday, time(14, 25, 5)))
    assert no_v is False

    assert check_oi_unwinding(cur_oi=9000, prev_oi=10000, peak_oi=11000)[0] is True
    assert check_oi_unwinding(cur_oi=12000, prev_oi=10000, peak_oi=11000)[0] is False

    # Exit hierarchy: HARD_OPT_SL, SCALE_OUT, TRAIL_PEAK_PCT, TIME_STOP, EOD
    act, rsn, q, _ = evaluate_gamma_exit(
        now_ist=datetime.combine(tday, time(14, 30)), squareoff_t=time(15, 15),
        entry_price=30.0, entry_time_iso=datetime.combine(tday, time(14, 25)).isoformat(),
        cur_bid=21.5, peak_price=32.0, trail_armed=False, scaled_out=False,
        lots=2, lot_size=65, filled_qty=130, hard_sl_pct=0.28,
        time_stop_minutes=7, time_stop_min_gain_pct=0.20, scale_out_trigger_pct=0.80,
        trail_arm_gain_pct=0.35, trail_drawdown_pct=0.22,
    )
    assert (act, rsn, q) == ("EXIT_FULL", "HARD_OPT_SL", 130)

    act2, rsn2, q2, armed2 = evaluate_gamma_exit(
        now_ist=datetime.combine(tday, time(14, 31)), squareoff_t=time(15, 15),
        entry_price=30.0, entry_time_iso=datetime.combine(tday, time(14, 25)).isoformat(),
        cur_bid=55.0, peak_price=55.0, trail_armed=False, scaled_out=False,
        lots=2, lot_size=65, filled_qty=130, hard_sl_pct=0.28,
        time_stop_minutes=7, time_stop_min_gain_pct=0.20, scale_out_trigger_pct=0.80,
        trail_arm_gain_pct=0.35, trail_drawdown_pct=0.22,
    )
    assert (act2, rsn2, q2, armed2) == ("SCALE_OUT", "SCALE_OUT_TARGET", 65, True)

    act3, rsn3, _, _ = evaluate_gamma_exit(
        now_ist=datetime.combine(tday, time(14, 33)), squareoff_t=time(15, 15),
        entry_price=30.0, entry_time_iso=datetime.combine(tday, time(14, 25)).isoformat(),
        cur_bid=31.0, peak_price=32.0, trail_armed=False, scaled_out=False,
        lots=1, lot_size=65, filled_qty=65, hard_sl_pct=0.28,
        time_stop_minutes=7, time_stop_min_gain_pct=0.20, scale_out_trigger_pct=0.80,
        trail_arm_gain_pct=0.35, trail_drawdown_pct=0.22,
    )
    assert (act3, rsn3) == ("EXIT_FULL", "TIME_STOP")


def test_desk_paper_full_lifecycle_with_scaleout_trail_and_snapshots(tmp_path: Path) -> None:
    tday = date(2026, 12, 22)  # Tuesday: NIFTY 0-DTE, SENSEX 2-DTE
    insts = _make_instruments(tday, date(2026, 12, 24))
    nfo_insts = [r for r in insts if r["name"] == "NIFTY"]
    bfo_insts = [r for r in insts if r["name"] == "SENSEX"]

    opt_tsym = "NFO:NIFTY26D2225350CE"
    quotes = {
        opt_tsym: _quote_payload(33.5, 33.4, 33.6, oi=500_000),
        "NFO:NIFTY26D2225300CE": _quote_payload(60.0, 59.8, 60.2, oi=200_000),
        "NFO:NIFTY26D2225400CE": _quote_payload(14.0, 13.9, 14.1, oi=400_000),
    }
    bars = {
        256265: _make_coil_spot_1m(tday, break_up=True)[:-1],  # poll 1: before breakout bar completes
        253510: _make_opt_1m_bars(tday, surge=True),
    }
    broker = _FakeBroker(
        instruments_by_exch={"NFO": nfo_insts, "BFO": bfo_insts},
        ltps={"NSE:NIFTY 50": 25355.0, "BSE:SENSEX": 82830.0},
        quotes=quotes,
        bars_by_token=bars,
    )
    cfg = IndexGammaBuyerConfig(
        symbols=("NIFTY", "SENSEX"),
        lots=2,
        mode="PAPER",
        signal_mode="COIL_1M",
        scan_start_ist="13:15",
        entry_cutoff_ist="14:50",
        spot_exit_ema_span=0,
        vol_surge_mult=2.0,
        require_oi_unwind=True,
        strike_offsets=(0, 1),
        hard_sl_pct=0.28,
        time_stop_minutes=7,
        scale_out_trigger_pct=0.80,
        trail_arm_gain_pct=0.35,
        trail_drawdown_pct=0.22,
        max_trades_per_symbol_per_day=2,
        state_file=str(tmp_path / "gamma_state.json"),
    )
    om = OrderManager(mode="PAPER", product="MIS")
    desk = IndexGammaBuyerDesk(
        kite=broker,
        order_manager=om,
        config=cfg,
        ledger_path=tmp_path / "ledger.csv",
        snapshot_dir=tmp_path,
    )

    # Poll 1 at 14:24:05 -> records OI baseline & snapshot CSV, SENSEX skipped (2-DTE)
    r1 = desk.step(now_ist=datetime.combine(tday, time(14, 24, 5)))
    assert r1["action"] == "OK"
    assert r1["results"]["SENSEX"]["action"] == "IDLE"
    assert (tmp_path / "gamma_snapshots_2026-12-22.csv").exists()
    assert desk.state.oi_peaks[opt_tsym]["prev_oi"] == 500_000

    # Poll 2 at 14:25:05 -> spot breaks out + 3.5x volume + OI unwinds (500k -> 450k) -> enters 2 lots (130 qty)
    bars[256265] = _make_coil_spot_1m(tday, break_up=True)
    broker._ltps["NSE:NIFTY 50"] = 25372.0
    quotes[opt_tsym] = _quote_payload(33.5, 33.4, 33.6, oi=450_000)
    r2 = desk.step(now_ist=datetime.combine(tday, time(14, 25, 5)))
    assert r2["results"]["NIFTY"]["action"] == "ENTERED"
    assert r2["results"]["NIFTY"]["qty"] == 130
    assert desk.state.positions["NIFTY"].entry_price == 33.6

    # Poll 3 at 14:32:00 -> option rockets +100% (bid 68.0 >= 33.6 * 1.80) -> SCALED_OUT 1 lot (65 qty)
    quotes[opt_tsym] = _quote_payload(68.2, 68.0, 68.5, oi=400_000)
    r3 = desk.step(now_ist=datetime.combine(tday, time(14, 32, 0)))
    assert r3["results"]["NIFTY"]["action"] == "SCALED_OUT"
    assert r3["results"]["NIFTY"]["rem_qty"] == 65
    assert desk.state.positions["NIFTY"].scaled_out is True
    assert desk.state.positions["NIFTY"].trail_armed is True

    # Poll 4 at 14:40:00 -> peak reaches 100.0, then poll 5 drops to 76.0 (<= 100 * 0.78) -> TRAIL_PEAK_PCT exit
    quotes[opt_tsym] = _quote_payload(100.5, 100.0, 101.0, oi=380_000)
    assert desk.step(now_ist=datetime.combine(tday, time(14, 40, 0)))["results"]["NIFTY"]["action"] == "HOLD"

    quotes[opt_tsym] = _quote_payload(76.5, 76.0, 76.5, oi=380_000)
    r5 = desk.step(now_ist=datetime.combine(tday, time(14, 45, 0)))
    assert r5["results"]["NIFTY"]["action"] == "EXITED"
    assert r5["results"]["NIFTY"]["reason"] == "TRAIL_PEAK_PCT"
    assert r5["results"]["NIFTY"]["net_pnl"] > 4500.0
    assert (tmp_path / "ledger.csv").exists()


def test_executor_unresolved_order_blocks_duplicate_retry_and_reconciles(tmp_path: Path) -> None:
    spec = get_index_gamma_buyer_spec("SENSEX")
    store = JsonStateStore(tmp_path / "st.json")
    om = OrderManager(mode="PAPER", product="MIS")
    ex = IndexGammaBuyerExecutor(om, spec=spec, fill_timeout_sec=0.02, poll_sleep_sec=0.005)
    pos = GammaBuyerPositionState(
        symbol="SENSEX",
        status="OPEN",
        opt_tsym="BFO:SENSEX26D2482800CE",
        opt_exchange="BFO",
        lot_size=20,
        lots=2,
        filled_qty=40,
        entry_price=80.0,
        unresolved_order_id="ORD_OPEN_1",
        unresolved_order_side="EXIT",
        exit_order_ids=["ORD_OPEN_1", "ORD_OPEN_2"],
    )

    with (
        patch.object(om, "get_order_status", return_value={"status": "OPEN", "filled_quantity": 0}),
        patch.object(om, "cancel_order", return_value=True),
        patch.object(om, "sell") as mock_sell,
    ):
        res = ex.exit_long(pos, bid_price=95.0, reason="TRAIL_PEAK_PCT", desk_state_saver=lambda: store.save(pos.to_dict()))
    assert res.ok is False
    assert "non-terminal" in (res.error or "")
    mock_sell.assert_not_called()

    # Once broker confirms terminal partial fill (20/40), executor adjusts remaining qty and completes exit of remaining 20
    with (
        patch.object(om, "get_order_status", side_effect=[
            {"status": "CANCELLED", "filled_quantity": 20, "average_price": 94.0},
            {"status": "COMPLETE", "filled_quantity": 20, "average_price": 96.0},
        ]),
        patch.object(om, "sell", return_value={"order_id": "ORD_REM_2"}) as mock_sell2,
    ):
        res2 = ex.exit_long(pos, bid_price=96.0, reason="TRAIL_PEAK_PCT", desk_state_saver=lambda: store.save(pos.to_dict()))
    assert res2.ok is True
    assert res2.filled_qty == 40
    assert res2.fill_price == 95.0  # weighted average of 20@94 + 20@96
    assert mock_sell2.call_args.kwargs["quantity"] == 20


def test_cli_defaults_paper_and_refuses_once_with_live(tmp_path: Path) -> None:
    parsed = cli.build_parser().parse_args([])
    assert parsed.paper is False and parsed.live is False
    assert parsed.symbols == ["NIFTY", "SENSEX"]
    assert parsed.max_dte == 0
    assert cli.main(["--live", "--once"]) == 2

    fake_cfg = type("Cfg", (), {"telegram_bot_token": "", "telegram_chat_id": ""})()
    fake_broker = _FakeBroker(instruments_by_exch={"NFO": [], "BFO": []}, ltps={}, quotes={}, bars_by_token={})
    with (
        patch("scripts.run_index_gamma_buyer_desk.load_config", return_value=fake_cfg),
        patch("scripts.run_index_gamma_buyer_desk.get_kite_client", return_value=fake_broker),
    ):
        rc = cli.main([
            "--once",
            "--ignore-holidays",
            "--state-file",
            str(tmp_path / "cli_gamma.json"),
            "--log-dir",
            str(tmp_path / "logs"),
        ])
    assert rc == 0
    loaded = GammaBuyerDeskState.from_dict(JsonStateStore(tmp_path / "cli_gamma.json").load() or {})
    assert loaded.mode == "PAPER"


def _make_day_hl_5m_bars(
    trade_day: date,
    *,
    break_up: bool = True,
    choppy: bool = False,
    exit_reversal: bool = False,
) -> List[Dict[str, Any]]:
    """Build 5-minute spot bars from 09:15 to 13:10 (48 bars) with optional breakout & reversal."""
    bars: List[Dict[str, Any]] = []
    start = datetime.combine(trade_day, time(9, 15))
    # 46 morning/midday bars (09:15 .. 13:00 inclusive)
    for i in range(46):
        dt = start + timedelta(minutes=5 * i)
        if choppy:
            # Balanced alternating up/down bars so +DM and -DM cancel -> ADX14 stays < 20
            if i % 2 == 0:
                bars.append({"date": dt, "open": 25336.0, "high": 25350.0, "low": 25338.0, "close": 25348.0, "volume": 0})
            else:
                bars.append({"date": dt, "open": 25344.0, "high": 25342.0, "low": 25330.0, "close": 25332.0, "volume": 0})
        elif break_up:
            # Steady morning trend from 25200 up to 25352 (+DM dominant -> high ADX14),
            # capping high <= 25356 so 13:05 bar breaks the true intraday high cleanly.
            if i < 40:
                px = 25200.0 + i * 3.8
                bars.append({"date": dt, "open": px - 3.0, "high": px + 2.0, "low": px - 4.0, "close": px, "volume": 0})
            else:
                px = 25342.0 + (i - 40) * 1.5
                bars.append({"date": dt, "open": px - 1.0, "high": 25355.0, "low": px - 3.0, "close": px, "volume": 0})
        else:
            # Steady morning downtrend from 25500 down to 25350, flooring low >= 25345
            if i < 40:
                px = 25500.0 - i * 3.8
                bars.append({"date": dt, "open": px + 3.0, "high": px + 4.0, "low": px - 2.0, "close": px, "volume": 0})
            else:
                px = 25358.0 - (i - 40) * 1.5
                bars.append({"date": dt, "open": px + 1.0, "high": px + 3.0, "low": 25345.0, "close": px, "volume": 0})

    # Bar 46 (13:05): breakout bar (if not choppy)
    dt_brk = start + timedelta(minutes=5 * 46)
    if choppy:
        bars.append({"date": dt_brk, "open": 25342.0, "high": 25360.0, "low": 25340.0, "close": 25358.0, "volume": 0})
    elif break_up:
        bars.append({"date": dt_brk, "open": 25350.0, "high": 25375.0, "low": 25349.0, "close": 25372.0, "volume": 0})
    else:
        bars.append({"date": dt_brk, "open": 25350.0, "high": 25351.0, "low": 25320.0, "close": 25322.0, "volume": 0})

    # Bar 47 (13:10): optional reversal below/above EMA9 or quiet continuation
    dt_next = start + timedelta(minutes=5 * 47)
    if exit_reversal and break_up:
        bars.append({"date": dt_next, "open": 25370.0, "high": 25371.0, "low": 25285.0, "close": 25290.0, "volume": 0})
    elif exit_reversal and not break_up:
        bars.append({"date": dt_next, "open": 25324.0, "high": 25415.0, "low": 25323.0, "close": 25410.0, "volume": 0})
    elif break_up:
        bars.append({"date": dt_next, "open": 25372.0, "high": 25374.0, "low": 25362.0, "close": 25368.0, "volume": 0})
    else:
        bars.append({"date": dt_next, "open": 25322.0, "high": 25330.0, "low": 25318.0, "close": 25324.0, "volume": 0})
    return bars


def test_signals_day_hl_5m_and_spot_ema_exit() -> None:
    tday = date(2026, 12, 22)

    # Fresh BULL Day-High breakout on 13:05 completed bar when checked at 13:10:05
    bull_bars = _make_day_hl_5m_bars(tday, break_up=True, exit_reversal=False)
    sig_bull = find_day_hl_5m_breakout(bull_bars[:47], now_ist=datetime.combine(tday, time(13, 10, 5)), min_adx=20.0)
    assert sig_bull is not None
    assert sig_bull.direction == "BULL" and sig_bull.opt_type == "CE"

    # Next bar does not print a fresh high above 25375 -> must not re-signal
    assert find_day_hl_5m_breakout(bull_bars, now_ist=datetime.combine(tday, time(13, 15, 5)), min_adx=20.0) is None

    # Low-ADX sideways chop breaching day-high is rejected
    chop_bars = _make_day_hl_5m_bars(tday, choppy=True)
    assert find_day_hl_5m_breakout(chop_bars[:47], now_ist=datetime.combine(tday, time(13, 10, 5)), min_adx=20.0) is None

    # Fresh BEAR Day-Low breakdown
    bear_bars = _make_day_hl_5m_bars(tday, break_up=False, exit_reversal=False)
    sig_bear = find_day_hl_5m_breakout(bear_bars[:47], now_ist=datetime.combine(tday, time(13, 10, 5)), min_adx=20.0)
    assert sig_bear is not None
    assert sig_bear.direction == "BEAR" and sig_bear.opt_type == "PE"

    # SPOT EMA9 exit ignores entry bar (13:05) and triggers only when a later completed bar crosses EMA9
    entry_ts = datetime.combine(tday, time(13, 5)).isoformat()
    rev_bull = _make_day_hl_5m_bars(tday, break_up=True, exit_reversal=True)
    broken_at_entry, _, _ = evaluate_spot_ema_exit(rev_bull[:47], datetime.combine(tday, time(13, 10, 5)), "CE", entry_ts, ema_span=9)
    assert broken_at_entry is False
    broken_after, close_px, ema_px = evaluate_spot_ema_exit(rev_bull, datetime.combine(tday, time(13, 15, 5)), "CE", entry_ts, ema_span=9)
    assert broken_after is True and close_px < ema_px

    rev_bear = _make_day_hl_5m_bars(tday, break_up=False, exit_reversal=True)
    broken_pe, close_pe, ema_pe = evaluate_spot_ema_exit(rev_bear, datetime.combine(tday, time(13, 15, 5)), "PE", entry_ts, ema_span=9)
    assert broken_pe is True and close_pe > ema_pe


def test_desk_day_hl_5m_2itm_and_spot_ema_exit(tmp_path: Path) -> None:
    tday = date(2026, 12, 22)
    nifty_exp = tday
    sensex_exp = date(2026, 12, 24)
    all_insts = _make_instruments(nifty_exp, sensex_exp)
    inst_by_exch = {
        "NFO": [r for r in all_insts if r["name"] == "NIFTY"],
        "BFO": [r for r in all_insts if r["name"] == "SENSEX"],
    }
    bars_5m = _make_day_hl_5m_bars(tday, break_up=True, exit_reversal=True)

    # Spot at breakout = 25372 -> ATM=25350, offset -2 CE = 25250CE (2-ITM)
    ltps: Dict[str, float] = {
        "NSE:NIFTY 50": 25372.0,
        "BSE:SENSEX": 83100.0,
        "NFO:NIFTY26D2225250CE": 135.0,
        "NFO:NIFTY26D2225300CE": 92.0,
        "NFO:NIFTY26D2225350CE": 55.0,
        "NFO:NIFTY26D2225250PE": 12.0,
    }
    quotes: Dict[str, Dict[str, Any]] = {
        "NFO:NIFTY26D2225250CE": _quote_payload(135.0, bid=134.5, ask=135.5, oi=500_000),
        "NFO:NIFTY26D2225300CE": _quote_payload(92.0, bid=91.5, ask=92.5, oi=600_000),
        "NFO:NIFTY26D2225350CE": _quote_payload(55.0, bid=54.5, ask=55.5, oi=700_000),
    }
    broker = _FakeBroker(
        instruments_by_exch=inst_by_exch,
        ltps=ltps,
        quotes=quotes,
        bars_by_token={256265: bars_5m[:47]},
    )
    cfg = IndexGammaBuyerConfig(
        symbols=("NIFTY", "SENSEX"),
        lots=1,
        mode="PAPER",
        state_file=str(tmp_path / "day_hl_state.json"),
    )
    alerts: List[str] = []

    class _StubNotifier:
        def send_message(self, msg: str) -> None:
            alerts.append(msg)

    om = OrderManager(mode="PAPER", product="MIS")
    desk = IndexGammaBuyerDesk(
        kite=broker,
        order_manager=om,
        config=cfg,
        ledger_path=tmp_path / "day_hl_ledger.csv",
        snapshot_dir=tmp_path,
        notifier=_StubNotifier(),
    )

    # 1. Before 12:30 window -> no entry
    r0 = desk.step(now_ist=datetime.combine(tday, time(11, 30, 5)))
    assert r0["results"]["NIFTY"]["action"] == "IDLE"
    assert desk.state.positions["NIFTY"].status == "IDLE"

    # 2. At 13:10:05 -> DAY_HL_5M triggers 2-ITM 25250CE entry
    r1 = desk.step(now_ist=datetime.combine(tday, time(13, 10, 5)))
    assert r1["results"]["NIFTY"]["action"] == "ENTERED"
    pos = desk.state.positions["NIFTY"]
    assert pos.status == "OPEN"
    assert pos.opt_tsym == "NFO:NIFTY26D2225250CE"
    assert pos.strike == 25250.0
    assert pos.filled_qty == 65
    assert pos.entry_price == 135.5
    assert any("DAY_HL_5M" in a for a in alerts)

    # 3. At 13:15:05, next 5m bar closes below EMA9 -> SPOT_EMA9 exits full position
    broker._bars[256265] = bars_5m
    broker._ltps["NSE:NIFTY 50"] = 25290.0
    broker._ltps["NFO:NIFTY26D2225250CE"] = 148.0
    broker._quotes["NFO:NIFTY26D2225250CE"] = _quote_payload(148.0, bid=147.0, ask=148.5, oi=480_000)
    r2 = desk.step(now_ist=datetime.combine(tday, time(13, 15, 5)))
    assert r2["results"]["NIFTY"]["action"] == "EXITED"
    assert r2["results"]["NIFTY"]["reason"] == "SPOT_EMA9"
    assert desk.state.positions["NIFTY"].status == "IDLE"
    assert desk.state.positions["NIFTY"].trades_today == 1
    assert any("SPOT_EMA9" in a for a in alerts)

    # 4. max_trades_per_symbol_per_day == 1 prevents a second entry on the same day
    r3 = desk.step(now_ist=datetime.combine(tday, time(13, 25, 5)))
    assert r3["results"]["NIFTY"]["action"] == "IDLE"
    assert desk.state.positions["NIFTY"].status == "IDLE"
    assert desk.state.positions["NIFTY"].trades_today == 1

    # 5. HARD_OPT_SL (-30%) unit check under DAY_HL_5M config
    act_sl, rsn_sl, qty_sl, _ = evaluate_gamma_exit(
        now_ist=datetime.combine(tday, time(13, 12)),
        squareoff_t=time(15, 15),
        entry_price=135.5,
        entry_time_iso=datetime.combine(tday, time(13, 10, 5)).isoformat(),
        cur_bid=94.0,
        peak_price=135.5,
        trail_armed=False,
        scaled_out=False,
        lots=1,
        lot_size=65,
        filled_qty=65,
        hard_sl_pct=cfg.hard_sl_pct,
        time_stop_minutes=cfg.time_stop_minutes,
        time_stop_min_gain_pct=cfg.time_stop_min_gain_pct,
        scale_out_trigger_pct=cfg.scale_out_trigger_pct,
        trail_arm_gain_pct=cfg.trail_arm_gain_pct,
        trail_drawdown_pct=cfg.trail_drawdown_pct,
        spot_ema_broken=False,
        spot_exit_reason="SPOT_EMA9",
    )
    assert (act_sl, rsn_sl, qty_sl) == ("EXIT_FULL", "HARD_OPT_SL", 65)
