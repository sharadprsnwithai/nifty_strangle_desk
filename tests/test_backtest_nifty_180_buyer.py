"""Unit tests for scripts.backtest_nifty_180_buyer."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from scripts.backtest_nifty_180_buyer import (
    BacktestConfig,
    OptionChain1m,
    build_option_chain_1m,
    build_parser,
    run_nifty_180_1m,
    simulate_long_option_trade,
    summarize_trades,
)


def _make_synthetic_chain(
    day_specs: List[Tuple[date, float, float, float, Dict[Tuple[str, int, int], Tuple[float, float, float, float]]]],
    min_day_bars: int = 30,
) -> OptionChain1m:
    """Build a small 1-minute OptionChain1m covering minutes 0..34 (09:15..09:49)."""
    rows: List[Dict[str, object]] = []
    for t_date, open_0915, close_0919, base_spot, overrides in day_specs:
        for m in range(35):
            ts = datetime(t_date.year, t_date.month, t_date.day, 9, 15) + timedelta(minutes=m)
            sp = open_0915 if m == 0 else (close_0919 if m <= 4 else base_spot)
            atm = int(round(sp / 50.0) * 50)
            for off in (-1, 0, 1):
                strike = float(atm + 50 * off)
                for opt_type in ("CALL", "PUT"):
                    key = (opt_type, int(strike), m)
                    if key in overrides:
                        o, h, lo, c = overrides[key]
                    else:
                        default_px = 160.0 if (opt_type == "CALL" and off == -1) or (opt_type == "PUT" and off == 1) else 120.0
                        o = h = lo = c = default_px
                    rows.append({
                        "ist": ts,
                        "strike_offset": off,
                        "option_type": opt_type,
                        "strike": strike,
                        "spot": sp,
                        "open": o,
                        "high": h,
                        "low": lo,
                        "close": c,
                    })
    return build_option_chain_1m(pd.DataFrame(rows), min_day_bars=min_day_bars)


def test_simulate_pessimistic_sl_before_tp_and_gap_fill() -> None:
    ov = {
        ("CALL", 24000, 5): (100.0, 102.0, 99.0, 101.0),
        ("CALL", 24000, 6): (95.0, 145.0, 75.0, 120.0),
    }
    chain = _make_synthetic_chain([(date(2025, 1, 2), 24000.0, 24000.0, 24000.0, ov)])
    tr = simulate_long_option_trade(
        chain=chain,
        strategy="T",
        day_idx=0,
        trade_date=date(2025, 1, 2),
        is_expiry=False,
        opt_type="CE",
        strike_i=24000,
        entry_min=5,
        entry_spot=24000.0,
        spot_by_min=np.full(375, 24000.0),
        quantity=75,
        hold_mins=15,
        sl_points=20.0,
        tp_points=40.0,
        slippage_per_share=0.0,
    )
    assert tr is not None
    assert tr.exit_reason == "SL_HIT"
    assert tr.exit_price == pytest.approx(80.0)

    ov_gap = {
        ("CALL", 24000, 5): (100.0, 101.0, 99.0, 100.0),
        ("CALL", 24000, 6): (72.0, 82.0, 70.0, 78.0),
    }
    chain_gap = _make_synthetic_chain([(date(2025, 1, 2), 24000.0, 24000.0, 24000.0, ov_gap)])
    tr_gap = simulate_long_option_trade(
        chain=chain_gap,
        strategy="T",
        day_idx=0,
        trade_date=date(2025, 1, 2),
        is_expiry=False,
        opt_type="CE",
        strike_i=24000,
        entry_min=5,
        entry_spot=24000.0,
        spot_by_min=np.full(375, 24000.0),
        quantity=75,
        hold_mins=15,
        sl_points=20.0,
        tp_points=40.0,
        slippage_per_share=0.0,
    )
    assert tr_gap is not None
    assert tr_gap.exit_reason == "SL_HIT"
    assert tr_gap.exit_price == pytest.approx(72.0)


def test_nifty_180_tiebreak_and_tp_exit() -> None:
    ov = {
        ("CALL", 24000, 10): (178.0, 179.0, 177.0, 178.0),
        ("PUT", 24000, 10): (178.0, 179.0, 177.0, 178.0),
        ("CALL", 24000, 15): (188.0, 192.0, 185.0, 190.0),
        ("PUT", 24000, 15): (188.0, 192.0, 185.0, 190.0),
        ("CALL", 24000, 16): (190.0, 195.0, 188.0, 192.0),
        ("CALL", 24000, 17): (192.0, 212.0, 191.0, 210.0),
        ("CALL", 24000, 18): (210.0, 232.0, 208.0, 225.0),
    }
    chain = _make_synthetic_chain([(date(2025, 1, 2), 24000.0, 24000.0, 24000.0, ov)])
    cfg = BacktestConfig(
        lot_size=75,
        lots=1,
        slippage_per_share=0.0,
        require_open_dir=False,
        entry_end_min=15,
        be_trigger_pts=0.0,
        spot_momentum_mins=0,
        opp_decay_max_ratio=0.0,
    )
    trades = run_nifty_180_1m(chain, cfg, skip_dte0=False)

    assert len(trades) == 1
    assert trades[0].opt_type == "CE"
    assert trades[0].strike == 24000
    assert trades[0].entry_min == 15
    assert trades[0].exit_reason == "TP_HIT"
    assert trades[0].exit_price == pytest.approx(228.0)


def test_nifty_180_u3b_open_dir_continuous_window_and_causal_breakeven() -> None:
    ov = {
        ("CALL", 24000, 10): (175.0, 176.0, 174.0, 175.0),
        ("PUT", 24000, 10): (178.0, 179.0, 177.0, 178.0),
        ("CALL", 24000, 15): (178.0, 179.0, 177.0, 178.0),
        ("PUT", 24000, 15): (190.0, 192.0, 188.0, 190.0),
        ("CALL", 24000, 16): (179.0, 180.0, 178.0, 179.0),
        ("CALL", 24000, 17): (186.0, 190.0, 185.0, 189.0),
        ("CALL", 24000, 18): (189.0, 204.0, 188.0, 201.0),
        ("CALL", 24000, 19): (200.0, 201.0, 184.0, 185.0),
    }
    chain = _make_synthetic_chain([(date(2025, 1, 2), 24000.0, 24020.0, 24030.0, ov)])
    cfg = BacktestConfig(lot_size=75, lots=1, slippage_per_share=0.0, entry_end_min=19, spot_momentum_mins=0, opp_decay_max_ratio=0.0)
    trades = run_nifty_180_1m(chain, cfg, skip_dte0=False)

    assert len(trades) == 1
    assert trades[0].opt_type == "CE"
    assert trades[0].entry_min == 17
    assert trades[0].entry_price == pytest.approx(186.0)
    assert trades[0].exit_min == 19
    assert trades[0].exit_reason == "SL_HIT"
    assert trades[0].exit_price == pytest.approx(187.0)
    assert trades[0].gross_pnl == pytest.approx(75.0)
    summary = summarize_trades("U3b", trades, [date(2025, 1, 2)])
    assert summary.trades == 1
    assert summary.gross_pnl == pytest.approx(75.0)
    assert summary.net_pnl == pytest.approx(trades[0].net_pnl)


def test_cli_validation(tmp_path: Path) -> None:
    from scripts.backtest_nifty_180_buyer import main

    args = build_parser().parse_args(["--skip-dte0", "--legacy-180", "--lots", "10"])
    assert args.skip_dte0 is True
    assert args.legacy_180 is True
    assert args.lots == 10
    assert BacktestConfig(hold_mins=0).hold_mins == 0
    with pytest.raises(ValueError, match="entry_end_min"):
        BacktestConfig(entry_end_min=14)
    with pytest.raises(ValueError, match="be_offset_pts"):
        BacktestConfig(be_trigger_pts=10.0, be_offset_pts=12.0)

    empty_pq = tmp_path / "empty.parquet"
    pd.DataFrame({
        "ist": [datetime(2025, 1, 2, 9, 15)],
        "strike_offset": [0],
        "option_type": ["CALL"],
        "strike": [24000.0],
        "spot": [24000.0],
        "open": [100.0],
        "high": [100.0],
        "low": [100.0],
        "close": [100.0],
    }).to_parquet(empty_pq)
    assert main(["--parquet", str(empty_pq)]) == 1


def test_simulate_long_option_trade_zero_hold_mins_uses_fixed_cap() -> None:
    ov: Dict[Tuple[str, int, int], Tuple[float, float, float, float]] = {
        ("CALL", 24000, 10): (178.0, 179.0, 177.0, 178.0),
        ("CALL", 24000, 15): (185.0, 190.0, 184.0, 188.0),
        ("CALL", 24000, 29): (195.0, 198.0, 192.0, 196.0),
    }
    for m in range(16, 29):
        ov[("CALL", 24000, m)] = (188.0, 192.0, 184.0, 190.0)
    chain = _make_synthetic_chain([(date(2025, 1, 2), 24000.0, 24010.0, 24020.0, ov)])
    trade = simulate_long_option_trade(
        chain=chain,
        strategy="FIXED_EXIT",
        day_idx=0,
        trade_date=date(2025, 1, 2),
        is_expiry=False,
        opt_type="CE",
        strike_i=24000,
        entry_min=15,
        entry_spot=24010.0,
        spot_by_min=np.full(35, 24010.0),
        quantity=75,
        hold_mins=0,
        max_exit_min=29,
        slippage_per_share=0.0,
    )
    assert trade is not None
    assert trade.exit_reason == "TIME_EXIT"
    assert trade.exit_min == 29
    assert trade.exit_price == pytest.approx(196.0)


def test_ltp_schema_loader_auto_lot_size_and_cost_breakdown(tmp_path: Path) -> None:
    from scripts.backtest_nifty_180_buyer import _format_monthly_detail_table, load_1m_option_chain

    rows: List[Dict[str, object]] = []
    # Day 1: 2025-01-01 (non-expiry, lot size 75 via volume GCD, nearest expiry 2025-01-02)
    # Day 2: 2025-01-02 (0-DTE expiry, skipped when skip_dte0=True)
    for d, exp_d, vol in ((date(2025, 1, 1), date(2025, 1, 2), 750), (date(2025, 1, 2), date(2025, 1, 2), 750)):
        for m in range(36):
            ts = datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=m)
            sp = 24000.0 if m == 0 else 24025.0
            for opt_type, strike in (("CE", 24000.0), ("PE", 24000.0)):
                ltp = 175.0
                if d == date(2025, 1, 1) and opt_type == "CE":
                    if m == 10:
                        ltp = 178.0
                    elif m == 15:
                        ltp = 186.0
                    elif m >= 16:
                        ltp = 228.0
                # Include one NaN spot row on a non-entry minute to verify resilience
                row_spot = float("nan") if (d == date(2025, 1, 1) and m == 25 and opt_type == "PE") else sp
                rows.append(
                    {
                        "timestamp": ts,
                        "expiry": datetime(exp_d.year, exp_d.month, exp_d.day, 15, 30),
                        "strike_price": strike,
                        "option_type": opt_type,
                        "ltp": ltp,
                        "underlying_spot_price": row_spot,
                        "volume": vol,
                    }
                )
    pq_path = tmp_path / "fmo_sample.parquet"
    pd.DataFrame(rows).to_parquet(pq_path)

    chain = load_1m_option_chain(pq_path)
    assert chain.valid_days == (date(2025, 1, 1), date(2025, 1, 2))
    assert list(chain.is_expiry_by_day) == [False, True]
    assert chain.lot_size_by_day == (75, 75)

    cfg = BacktestConfig(lot_size=65, lots=2, slippage_per_share=0.25, skip_dte0=True, spot_momentum_mins=0, opp_decay_max_ratio=0.0)
    trades = run_nifty_180_1m(chain, cfg, auto_lot_size=True)
    assert len(trades) == 1
    tr = trades[0]
    assert tr.quantity == 150
    assert tr.exit_reason == "TP_HIT"
    assert tr.brokerage == pytest.approx(40.0)
    assert tr.stt > 0.0
    assert tr.other_taxes > 0.0
    assert tr.slippage == pytest.approx(0.25 * 2.0 * 150)
    assert tr.total_costs == pytest.approx(tr.brokerage + tr.stt + tr.other_taxes + tr.slippage, abs=0.02)
    assert tr.net_pnl == pytest.approx(tr.gross_pnl - tr.total_costs, abs=0.02)
    detail = _format_monthly_detail_table(trades)
    assert "2025-01" in detail
    assert "TOTAL" in detail


def test_backtest_u4_min_watch_open_ext_and_stall_exit() -> None:
    # Day 1: watch=150 (<155) -> filtered when min_watch_price=155
    # Day 2: spot overextended +80 pts (+0.333% > 0.30%) -> filtered when max_open_ext_pct=0.30
    # Day 3: valid entry at m=15 (186.0), holds underwater at 181.0 through m=22 (8th bar) -> STALL_EXIT
    ov1 = {("CALL", 24000, 10): (150.0, 151.0, 149.0, 150.0), ("CALL", 24000, 15): (186.0, 190.0, 185.0, 188.0)}
    ov2 = {("CALL", 24000, 10): (175.0, 176.0, 174.0, 175.0), ("CALL", 24000, 15): (186.0, 190.0, 185.0, 188.0)}
    ov3 = {("CALL", 24000, 10): (175.0, 176.0, 174.0, 175.0), ("CALL", 24000, 15): (186.0, 188.0, 185.0, 186.0)}
    for m in range(16, 25):
        ov3[("CALL", 24000, m)] = (182.0, 183.0, 180.0, 181.0)
    chain = _make_synthetic_chain([
        (date(2025, 1, 2), 24000.0, 24010.0, 24020.0, ov1),
        (date(2025, 1, 3), 24000.0, 24080.0, 24080.0, ov2),
        (date(2025, 1, 6), 24000.0, 24020.0, 24020.0, ov3),
    ])
    cfg_u4 = BacktestConfig(lot_size=75, lots=1, slippage_per_share=0.0, spot_momentum_mins=0, opp_decay_max_ratio=0.0)
    trades_u4 = run_nifty_180_1m(chain, cfg_u4, skip_dte0=False)
    assert len(trades_u4) == 1
    assert trades_u4[0].trade_date == date(2025, 1, 6)
    assert trades_u4[0].exit_reason == "STALL_EXIT"
    assert trades_u4[0].exit_min == 22
    assert trades_u4[0].exit_price == pytest.approx(181.0)

    with pytest.raises(ValueError, match="min_watch_price"):
        BacktestConfig(min_watch_price=-1.0)
    with pytest.raises(ValueError, match="max_open_ext_pct"):
        BacktestConfig(max_open_ext_pct=-0.1)
    with pytest.raises(ValueError, match="stall_exit_mins"):
        BacktestConfig(stall_exit_mins=-1)
    with pytest.raises(ValueError, match="spot_momentum_mins"):
        BacktestConfig(spot_momentum_mins=-1)
    with pytest.raises(ValueError, match="opp_decay_max_ratio"):
        BacktestConfig(opp_decay_max_ratio=-0.1)

    vix_ctx = {
        date(2025, 1, 2): (14.0, 15.0),
        date(2025, 1, 3): (14.0, 15.0),
        date(2025, 1, 6): (16.0, 15.0),  # VIX > MA blocks 2025-01-06
    }
    trades_vix = run_nifty_180_1m(
        chain, cfg_u4, skip_dte0=False,
        vix_context=vix_ctx, vix_min=10.5, vix_max=22.0, require_vix_le_ma=True,
    )
    assert trades_vix == []


def test_backtest_u4m_spot_3m_momentum_and_opp_decay() -> None:
    # Build 2 days with 1m spot progression from 09:27 (m=12) to 09:30 (m=15):
    # Day 1: spot stalls/dips between m=12 (24020) and m=15 (24015), even though > open (24000) -> rejected.
    # Day 2: spot rises from m=12 (24010) to m=15 (24025); first m=15 PE=175 (>0.97*176) rejected, m=16 PE=170 (<=170.72) enters!
    rows: List[Dict[str, object]] = []
    for d_idx, t_date in enumerate((date(2025, 1, 2), date(2025, 1, 3))):
        for m in range(35):
            ts = datetime(t_date.year, t_date.month, t_date.day, 9, 15) + timedelta(minutes=m)
            if d_idx == 0:
                sp = 24000.0 if m == 0 else (24020.0 if m <= 14 else 24015.0)
            else:
                if m == 0:
                    sp = 24000.0
                elif m <= 13:
                    sp = 24010.0
                elif m == 15:
                    sp = 24025.0
                else:
                    sp = 24030.0
            for off, strike in ((-1, 23950.0), (0, 24000.0), (1, 24050.0)):
                for opt_type in ("CALL", "PUT"):
                    px = 120.0
                    if off == 0 and opt_type == "CALL":
                        if m == 10:
                            px = 175.0
                        elif m >= 15:
                            px = 186.0 if m == 15 else (187.0 if m == 16 else 228.0)
                    elif off == 0 and opt_type == "PUT":
                        if m == 10:
                            px = 176.0
                        elif d_idx == 0 and m >= 15:
                            px = 165.0
                        elif d_idx == 1 and m == 15:
                            px = 175.0  # > 170.72
                        elif d_idx == 1 and m >= 16:
                            px = 170.0  # <= 170.72
                    rows.append(
                        {
                            "ist": ts,
                            "strike_offset": off,
                            "option_type": opt_type,
                            "strike": strike,
                            "spot": sp,
                            "open": px,
                            "high": px,
                            "low": px,
                            "close": px,
                        }
                    )
    chain = build_option_chain_1m(pd.DataFrame(rows), min_day_bars=30)
    cfg = BacktestConfig(lot_size=75, lots=1, slippage_per_share=0.0)
    assert cfg.spot_momentum_mins == 3 and cfg.opp_decay_max_ratio == pytest.approx(0.97)
    trades = run_nifty_180_1m(chain, cfg, skip_dte0=False)
    assert len(trades) == 1
    assert trades[0].trade_date == date(2025, 1, 3)
    assert trades[0].entry_min == 16
    assert trades[0].entry_price == pytest.approx(187.0)
    assert trades[0].exit_reason == "TP_HIT"

