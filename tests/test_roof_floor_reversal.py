"""Unit tests for the 10:15 1H Roof & Floor Reversal strategy."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from strategy.roof_floor_reversal import (
    Candle,
    RoofFloorConfig,
    StrategyState,
    construct_zones,
    is_doji,
    is_strong_green,
    is_strong_red,
    run_backtest,
    run_session,
)


def _bar(hhmm: str, o: float, h: float, low: float, c: float, day: date = date(2026, 11, 12)) -> Candle:
    hh, mm = map(int, hhmm.split(":"))
    return Candle(
        timestamp=datetime.combine(day, time(hh, mm, 0)),
        open=o,
        high=h,
        low=low,
        close=c,
    )


def _make_anchor_bars(o: float, h: float, low: float, c: float, day: date = date(2026, 11, 12)) -> list[Candle]:
    """Create 09:15..10:10 5m bars that aggregate to (o, h, low, c)."""
    mid = (o + c) / 2.0
    return [
        _bar("09:15", o, max(o, mid), min(o, mid), mid, day),
        _bar("09:30", mid, h, low, mid, day),
        _bar("10:10", mid, max(mid, c), min(mid, c), c, day),
    ]


def test_config_roundtrip_preserves_extra() -> None:
    cfg = RoofFloorConfig.from_dict({"rr_ratio": 2.5, "custom_tag": "v1"})
    assert cfg.rr_ratio == 2.5
    dumped = cfg.to_dict()
    assert dumped["rr_ratio"] == 2.5
    assert dumped["custom_tag"] == "v1"


def test_zone_construction_standard_vs_long_wick_twist() -> None:
    cfg = RoofFloorConfig()
    # Bullish anchor: O=100, H=110, L=95, C=108 -> Range=15, UpperWick=2 (13.3%), LowerWick=5 (33.3%)
    std_anchor = _bar("09:15", 100.0, 110.0, 95.0, 108.0)
    z_std = construct_zones(std_anchor, cfg)
    assert z_std is not None
    assert not z_std.roof_collapsed
    assert not z_std.floor_collapsed
    assert z_std.roof_high == 110.0 and z_std.roof_low == 108.0
    assert z_std.floor_high == 100.0 and z_std.floor_low == 95.0

    # Long upper wick: O=100, H=120, L=98, C=105 -> Range=22, UpperWick=15 (68.2% > 35%)
    wick_anchor = _bar("09:15", 100.0, 120.0, 98.0, 105.0)
    z_wick = construct_zones(wick_anchor, cfg)
    assert z_wick is not None
    assert z_wick.roof_collapsed
    assert z_wick.roof_high == 120.0
    assert abs(z_wick.roof_low - (120.0 - 2 * 0.05)) < 1e-9
    assert not z_wick.floor_collapsed


def test_anchor_doji_aborts_session() -> None:
    bars = _make_anchor_bars(100.0, 120.0, 90.0, 102.0)  # body=2, range=30 -> 6.7% <= 15%
    bars.append(_bar("10:15", 102.0, 103.0, 100.0, 101.0))
    res = run_session("NIFTY", date(2026, 11, 12), bars)
    assert res.terminal_state == StrategyState.SESSION_ABORTED
    assert res.zones is None
    assert res.trades == ()


def test_candle_classification_helpers() -> None:
    cfg = RoofFloorConfig()
    doji = _bar("10:15", 100.0, 110.0, 90.0, 101.0)  # 1/20 = 5%
    red = _bar("10:20", 110.0, 111.0, 100.0, 101.0)  # 9/11 = 81.8%
    green = _bar("10:25", 100.0, 111.0, 99.0, 110.0)  # 10/12 = 83.3%
    assert is_doji(doji, cfg)
    assert is_strong_red(red, cfg)
    assert is_strong_green(green, cfg)


def test_roof_short_entry_and_target_win() -> None:
    # Anchor: O=100, H=112, L=90, C=110 -> Roof=[110, 112], Floor=[90, 100]
    bars = _make_anchor_bars(100.0, 112.0, 90.0, 110.0)
    # 10:15: touches roof (H=111 >= 110), strong red (O=111, H=111, L=105, C=106 -> body 5/6=83.3%)
    bars.append(_bar("10:15", 111.0, 111.0, 105.0, 106.0))
    # 10:20: confirms breakdown (C=104 < L_sig=105, not doji) -> Entry=104, SL=112+2=114, Risk=10, Target=104-20=84
    bars.append(_bar("10:20", 106.0, 106.5, 103.5, 104.0))
    # 10:25: hits target (L=83 <= 84)
    bars.append(_bar("10:25", 104.0, 104.5, 83.0, 85.0))

    res = run_session("NIFTY", date(2026, 11, 12), bars)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.side == "SHORT"
    assert t.entry_price == 104.0
    assert t.sl == 114.0
    assert t.target == 84.0
    assert t.exit_reason == "TARGET"
    assert t.pnl_points == 20.0
    assert t.r_multiple == 2.0


def test_simultaneous_sl_and_target_hits_sl_first() -> None:
    bars = _make_anchor_bars(100.0, 112.0, 90.0, 110.0)
    bars.append(_bar("10:15", 111.0, 111.0, 105.0, 106.0))
    bars.append(_bar("10:20", 106.0, 106.5, 103.5, 104.0))
    # Wide bar spanning both SL=114 and Target=84
    bars.append(_bar("10:25", 104.0, 115.0, 80.0, 90.0))

    res = run_session("NIFTY", date(2026, 11, 12), bars)
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "SL"
    assert res.trades[0].pnl_points == -10.0


def test_floor_long_eod_squareoff_and_zone_lock() -> None:
    # Anchor: O=110, H=112, L=90, C=92 -> Roof=[110, 112], Floor=[90, 92]
    bars = _make_anchor_bars(110.0, 112.0, 90.0, 92.0)
    # 10:15: touches floor (L=91 <= 92), strong green (O=92, H=98, L=91, C=97 -> 5/7=71%)
    bars.append(_bar("10:15", 92.0, 98.0, 91.0, 97.0))
    # 10:20: confirms breakout (C=99 > H_sig=98) -> Entry=99, SL=90-2=88, Risk=11, Target=121
    bars.append(_bar("10:20", 97.0, 99.5, 96.5, 99.0))
    # 15:10 (closes at 15:15 EOD): close=105
    bars.append(_bar("15:10", 104.0, 106.0, 103.0, 105.0))

    res = run_session("NIFTY", date(2026, 11, 12), bars)
    assert res.terminal_state == StrategyState.SESSION_DONE
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.side == "LONG"
    assert t.exit_reason == "EOD_SQUAREOFF"
    assert t.exit_price == 105.0
    assert t.pnl_points == 6.0


def test_doji_confirmation_invalidates_setup_and_backtest_aggregates() -> None:
    day = date(2026, 11, 12)
    bars = _make_anchor_bars(100.0, 112.0, 90.0, 110.0, day)
    # 10:15: strong red touching roof
    bars.append(_bar("10:15", 111.0, 111.0, 105.0, 106.0, day))
    # 10:20: doji (even though close < 105, body=0.5 / range=10 = 5% <= 15%) -> invalidated!
    bars.append(_bar("10:20", 104.5, 110.0, 100.0, 104.0, day))

    summary = run_backtest("NIFTY", {day: bars})
    assert summary.trading_days == 1
    assert summary.total_trades == 0
    assert summary.total_pnl_points == 0.0


def test_rolling_anchor_switches_at_1115_when_no_trade() -> None:
    day = date(2026, 11, 12)
    # 09:15-10:15 is a doji (aborted under fixed anchor, waits for 11:15 under rolling)
    bars = _make_anchor_bars(100.0, 120.0, 90.0, 102.0, day)
    # 10:15-11:15 forms a valid bullish anchor: O=102, H=115, L=100, C=113 -> Roof=[113, 115]
    bars.extend(
        [
            _bar("10:15", 102.0, 108.0, 100.0, 106.0, day),
            _bar("10:45", 106.0, 115.0, 105.0, 110.0, day),
            _bar("11:10", 110.0, 114.0, 109.0, 113.0, day),
        ]
    )
    # 11:15 (closes 11:20): touches new roof (114 >= 113), strong red (O=114, H=114, L=108, C=109)
    bars.append(_bar("11:15", 114.0, 114.0, 108.0, 109.0, day))
    # 11:20 (closes 11:25): confirms breakdown (C=107 < 108) -> Entry=107, SL=117, Risk=10, Target=87
    bars.append(_bar("11:20", 109.0, 109.5, 106.5, 107.0, day))
    # 11:25: hits target (L=86 <= 87)
    bars.append(_bar("11:25", 107.0, 107.5, 86.0, 88.0, day))

    cfg = RoofFloorConfig(rolling_anchor=True)
    res = run_session("NIFTY", day, bars, cfg)
    assert len(res.trades) == 1
    assert res.trades[0].side == "SHORT"
    assert res.trades[0].exit_reason == "TARGET"
    assert res.trades[0].pnl_points == 20.0

