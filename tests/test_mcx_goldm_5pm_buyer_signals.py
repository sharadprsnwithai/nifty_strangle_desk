from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from strategy.mcx_goldm_5pm_buyer.signals import (
    IST,
    compute_dual_ema_ha_indicators,
    evaluate_ema_exit,
    evaluate_entry_signal,
    filter_completed_15m_bars,
    get_active_mcx_5pm_buyer_symbols,
    get_active_mcx_spread_symbols,
    normalize_ist_dt,
    validate_option_liquidity,
)
from strategy.state_store import JsonStateStore


def _make_bars(
    start_dt: datetime,
    closes: List[float],
    ha_bias: float = 0.0,
) -> List[Dict[str, Any]]:
    bars: List[Dict[str, Any]] = []
    for idx, c in enumerate(closes):
        dt = start_dt + timedelta(minutes=15 * idx)
        o = c - 10.0 if ha_bias >= 0 else c + 10.0
        bars.append(
            {
                "date": dt,
                "open": o,
                "high": max(o, c) + 5.0 + max(0.0, ha_bias),
                "low": min(o, c) - 5.0 - max(0.0, -ha_bias),
                "close": c,
                "volume": 100,
            }
        )
    return bars


def test_filter_completed_15m_bars_drops_incomplete_within_guard() -> None:
    base = datetime(2026, 12, 24, 16, 0, tzinfo=IST)
    bars = [
        {"date": base, "open": 100, "high": 105, "low": 95, "close": 102},
        {"date": base + timedelta(minutes=15), "open": 102, "high": 108, "low": 101, "close": 107},
        {"date": base + timedelta(minutes=30), "open": 107, "high": 109, "low": 106, "close": 108},
    ]
    # At 16:30:04, the 16:15 bar closed 4s ago (< 5s guard), so only 16:00 bar is eligible.
    kept_early = filter_completed_15m_bars(bars, datetime(2026, 12, 24, 16, 30, 4, tzinfo=IST), guard_seconds=5)
    assert len(kept_early) == 1
    assert kept_early[0]["close"] == 102

    # At 16:30:05, the 16:15 bar is eligible; 16:30 forming bar is dropped.
    kept_exact = filter_completed_15m_bars(bars, datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST), guard_seconds=5)
    assert len(kept_exact) == 2
    assert kept_exact[-1]["close"] == 107


def test_compute_dual_ema_and_ha_matches_exact_formulas() -> None:
    closes = [100.0 + i for i in range(100)]
    bars = _make_bars(datetime(2026, 12, 23, 9, 0, tzinfo=IST), closes, ha_bias=2.0)
    inds = compute_dual_ema_ha_indicators(bars, min_bars=90)
    assert len(inds) == 100
    last = inds[-1]
    assert last.bull_ok is True
    assert last.bear_ok is False
    assert last.ha_bull is True
    assert last.ha_bear is False

    # Independent iterative check on EMA8
    alpha8 = 2.0 / 9.0
    ema8 = closes[0]
    for c in closes[1:]:
        ema8 = alpha8 * c + (1.0 - alpha8) * ema8
    assert last.ema8 == pytest.approx(ema8, rel=1e-9)


def test_evaluate_entry_signal_1630_open_exception_transition_and_2130_cutoff() -> None:
    # 110 bars ending at 16:15 bar start (bar_close_dt = 16:30) where trend was ALREADY aligned before 16:30.
    start = datetime(2026, 12, 24, 16, 15, tzinfo=IST) - timedelta(minutes=15 * 109)
    closes = [129000.0 + i * 20.0 for i in range(110)]
    bars = _make_bars(start, closes, ha_bias=5.0)
    inds = compute_dual_ema_ha_indicators(bars, min_bars=90)
    assert inds[-2].bull_ok is True
    assert inds[-1].bar_close_dt == datetime(2026, 12, 24, 16, 30, tzinfo=IST)

    # At 16:30:05 the window-open bar triggers BULL even though prev.bull_ok was already True.
    sig_open = evaluate_entry_signal(inds, datetime(2026, 12, 24, 16, 30, 5, tzinfo=IST))
    assert sig_open is not None
    assert sig_open[0] == "BULL"

    # At 16:45 close when prev.bull_ok is ALREADY True (no transition), no entry triggers.
    bars_next = _make_bars(start, closes + [closes[-1] + 20.0], ha_bias=5.0)
    inds_next = compute_dual_ema_ha_indicators(bars_next, min_bars=90)
    assert inds_next[-1].bar_close_dt == datetime(2026, 12, 24, 16, 45, tzinfo=IST)
    assert evaluate_entry_signal(inds_next, datetime(2026, 12, 24, 16, 45, 5, tzinfo=IST)) is None

    # After 21:30 window close (21:45 bar close), entry is blocked.
    bars_late = _make_bars(
        datetime(2026, 12, 24, 21, 30, tzinfo=IST) - timedelta(minutes=15 * 99),
        [130000.0 - i * 30.0 for i in range(100)],
        ha_bias=-5.0,
    )
    inds_late = compute_dual_ema_ha_indicators(bars_late, min_bars=90)
    assert evaluate_entry_signal(inds_late, datetime(2026, 12, 24, 21, 45, 5, tzinfo=IST)) is None


def test_evaluate_entry_signal_fires_symmetric_bear_pe_on_transition() -> None:
    # Build bars transitioning from uptrend/flat to clean bear alignment on final bar.
    closes = [132000.0] * 95 + [131000.0, 130000.0, 129000.0, 128000.0, 126500.0]
    bars = _make_bars(
        datetime(2026, 12, 24, 17, 15, tzinfo=IST) - timedelta(minutes=15 * 99),
        closes,
        ha_bias=-15.0,
    )
    inds = compute_dual_ema_ha_indicators(bars, min_bars=90)
    # Find index where bear_ok transitions from False -> True
    trans_idx = next(
        i for i in range(1, len(inds)) if inds[i].bear_ok and not inds[i - 1].bear_ok and inds[i].ha_bear
    )
    sub_inds = inds[: trans_idx + 1]
    now = sub_inds[-1].bar_close_dt + timedelta(seconds=6)
    sig = evaluate_entry_signal(sub_inds, now, entry_start_ist="09:00", entry_end_ist="23:00")
    assert sig is not None
    assert sig[0] == "BEAR"
    assert evaluate_ema_exit(sub_inds[-1], "BEAR") is False


def test_validate_liquidity_and_peer_symbols(tmp_path: Path) -> None:
    good_q = {
        "last_price": 1995.0,
        "oi": 500,
        "depth": {"buy": [{"price": 1990.0}], "sell": [{"price": 2005.0}]},
    }
    ok, _, bid, ask, last = validate_option_liquidity(good_q, max_spread_pct=0.04)
    assert ok is True
    assert bid == 1990.0
    assert ask == 2005.0
    assert last == 1995.0

    wide_q = {
        "last_price": 2000.0,
        "depth": {"buy": [{"price": 1900.0}], "sell": [{"price": 2050.0}]},
    }
    ok_wide, reason, _, _, _ = validate_option_liquidity(wide_q, max_spread_pct=0.04)
    assert ok_wide is False
    assert "wide spread" in reason

    spread_store = JsonStateStore(tmp_path / "mcx_goldm_spread_state.json", enable_fallback=False)
    spread_store.save(
        {
            "status": "OPEN",
            "short_tsym": "MCX:GOLDM27JAN130000PE",
            "long_tsym": "MCX:GOLDM27JAN126000PE",
        }
    )
    assert get_active_mcx_spread_symbols(tmp_path) == {"GOLDM27JAN130000PE", "GOLDM27JAN126000PE"}

    buyer_store = JsonStateStore(tmp_path / "mcx_goldm_5pm_buyer_state.json", enable_fallback=False)
    buyer_store.save({"status": "OPEN", "opt_tsym": "MCX:GOLDM27JAN130000CE"})
    assert get_active_mcx_5pm_buyer_symbols(tmp_path) == {"GOLDM27JAN130000CE"}


def test_normalize_ist_dt_and_edge_cases(tmp_path: Path) -> None:
    assert normalize_ist_dt(None) is None
    assert normalize_ist_dt("") is None
    assert normalize_ist_dt("not-a-date") is None

    naive = datetime(2026, 12, 24, 16, 30)
    assert normalize_ist_dt(naive) == datetime(2026, 12, 24, 16, 30, tzinfo=IST)

    utc_dt = datetime(2026, 12, 24, 11, 0, tzinfo=timezone.utc)
    assert normalize_ist_dt(utc_dt) == datetime(2026, 12, 24, 16, 30, tzinfo=IST)
    assert normalize_ist_dt("2026-12-24T11:00:00+00:00") == datetime(2026, 12, 24, 16, 30, tzinfo=IST)

    # Fewer than min_bars returns empty list
    short_bars = _make_bars(datetime(2026, 12, 24, 9, 0, tzinfo=IST), [100.0 + i for i in range(10)])
    assert compute_dual_ema_ha_indicators(short_bars, min_bars=90) == []

    # Invalid depth and low OI checks
    ok_depth, reason_depth, _, _, _ = validate_option_liquidity({"depth": {"buy": [], "sell": []}})
    assert ok_depth is False
    assert "invalid depth" in reason_depth

    low_oi_q = {"last_price": 100.0, "oi": 5, "depth": {"buy": [{"price": 99.0}], "sell": [{"price": 101.0}]}}
    ok_oi, reason_oi, _, _, _ = validate_option_liquidity(low_oi_q, max_spread_pct=0.05, min_oi=10)
    assert ok_oi is False
    assert "low OI" in reason_oi

    # IDLE or absent state files yield empty peer sets
    assert get_active_mcx_spread_symbols(tmp_path) == set()
    assert get_active_mcx_5pm_buyer_symbols(tmp_path) == set()
    JsonStateStore(tmp_path / "mcx_goldm_spread_state.json", enable_fallback=False).save(
        {"status": "IDLE", "short_tsym": "MCX:GOLDM27JAN130000PE"}
    )
    assert get_active_mcx_spread_symbols(tmp_path) == set()
