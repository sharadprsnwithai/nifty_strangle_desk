"""Tests for the per-stock 09:20-09:30 ORB signal evaluator."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import pandas as pd

from stock_orb_buyer_desk.signals import (
    evaluate_stock_orb_signal,
    extract_opening_range,
    to_ist_naive,
)

_IST = ZoneInfo("Asia/Kolkata")


def _build_orb_bars(
    day: date,
    direction: str = "BULL",
    spike_0915: bool = True,
    choppy: bool = False,
    post_bars: int = 8,
    include_forming_bar: bool = False,
    tz: Any = None,
) -> List[Dict[str, Any]]:
    """Construct prior-day + intraday 5m OHLC bars for deterministic ORB tests."""
    prev = day - timedelta(days=1)
    rows: List[Dict[str, Any]] = []
    cur = datetime(prev.year, prev.month, prev.day, 9, 15)
    for i in range(75):
        if choppy:
            # Symmetric alternating high/low gives balanced +DM/-DM so ADX14 < 10
            o, h, l, c = (1000.0, 1007.0, 997.0, 1000.0) if i % 2 == 0 else (1000.0, 1005.0, 995.0, 1000.0)
        else:
            # Alternate across 15m buckets so prior-day 5m and 15m RSI settle near 50
            step = 3.0 if ((i // 3) % 2 == 0) else 0.0
            base = 1000.0 + step
            o, h, l, c = base, base + 4.0, base - 4.0, base + 0.5
        ts = cur.replace(tzinfo=tz) if tz is not None else cur
        rows.append({"date": ts, "open": o, "high": h, "low": l, "close": c})
        cur += timedelta(minutes=5)

    cur = datetime(day.year, day.month, day.day, 9, 15)
    total_bars = 3 + post_bars + (1 if include_forming_bar else 0)
    for i in range(total_bars):
        t = cur.time()
        if (t.hour, t.minute) == (9, 15):
            if spike_0915:
                # Extreme spike in both directions that MUST be excluded from 09:20-09:30 ORB
                o, h, l, c = 1000.0, 1400.0, 600.0, 1002.0
            elif choppy:
                o, h, l, c = 1000.0, 1005.0, 995.0, 1000.0
            else:
                o, h, l, c = 1000.0, 1006.0, 996.0, 1002.0
        elif (t.hour, t.minute) in ((9, 20), (9, 25)):
            if choppy:
                o, h, l, c = (1000.0, 1007.0, 997.0, 1000.0) if i % 2 == 1 else (1000.0, 1005.0, 995.0, 1000.0)
            else:
                o, h, l, c = 1000.0, 1015.0, 985.0, 1002.0
        elif include_forming_bar and i == total_bars - 1:
            # Forming candle with an opposite crash/spike; must be dropped when now_dt is passed
            if direction == "BULL":
                o, h, l, c = 1120.0, 1120.0, 900.0, 905.0
            else:
                o, h, l, c = 880.0, 1100.0, 880.0, 1095.0
        else:
            k = i - 2
            if choppy:
                # Keep ADX < 20, then last bar nudges above 1007 range_high
                if i == total_bars - 1:
                    o, h, l, c = 1005.0, 1009.0, 1004.0, 1008.0
                else:
                    o, h, l, c = (1000.0, 1007.0, 997.0, 1000.0) if i % 2 == 1 else (1000.0, 1005.0, 995.0, 1000.0)
            elif direction == "BULL":
                c = 1010.0 + k * 14.0
                o = c - 10.0
                h, l = c + 3.0, o - 3.0
            else:
                c = 990.0 - k * 14.0
                o = c + 10.0
                h, l = o + 3.0, c - 3.0
        ts = cur.replace(tzinfo=tz) if tz is not None else cur
        rows.append({"date": ts, "open": o, "high": h, "low": l, "close": c})
        cur += timedelta(minutes=5)
    return rows


def test_to_ist_naive_handles_naive_ist_and_utc() -> None:
    naive = datetime(2026, 12, 8, 9, 40, 5)
    assert to_ist_naive(naive) == naive

    ist_aware = datetime(2026, 12, 8, 9, 40, 5, tzinfo=_IST)
    assert to_ist_naive(ist_aware) == naive

    utc_aware = datetime(2026, 12, 8, 4, 10, 5, tzinfo=timezone.utc)
    assert to_ist_naive(utc_aware) == naive


def test_bullish_breakout_returns_ce_and_ignores_0915_spike() -> None:
    today = date(2026, 12, 8)
    bars = _build_orb_bars(today, direction="BULL", spike_0915=True, post_bars=2)
    df = pd.DataFrame(bars)
    # 09:30, 09:35 -> latest completed bar is 09:35
    now_dt = datetime.combine(today, time(9, 40, 10))

    sig = evaluate_stock_orb_signal(df, target_date=today, now_dt=now_dt)

    assert sig is not None
    assert sig["direction"] == "BULL"
    assert sig["opt_type"] == "CE"
    assert sig["orb_high"] == 1015.0
    assert sig["orb_low"] == 985.0
    assert sig["spot"] > sig["orb_high"]
    assert sig["spot"] > sig["twap"]
    assert sig["adx14"] >= 20.0
    assert sig["rsi5"] > sig["rsi15"]
    assert sig["rsi5"] > 50.0
    assert sig["bar_time"] == "09:35"


def test_bearish_breakdown_returns_pe_and_ignores_0915_spike() -> None:
    today = date(2026, 12, 8)
    bars = _build_orb_bars(today, direction="BEAR", spike_0915=True, post_bars=2)
    df = pd.DataFrame(bars)
    now_dt = datetime.combine(today, time(9, 40, 10))

    sig = evaluate_stock_orb_signal(df, target_date=today, now_dt=now_dt)

    assert sig is not None
    assert sig["direction"] == "BEAR"
    assert sig["opt_type"] == "PE"
    assert sig["orb_high"] == 1015.0
    assert sig["orb_low"] == 985.0
    assert sig["spot"] < sig["orb_low"]
    assert sig["spot"] < sig["twap"]
    assert sig["adx14"] >= 20.0
    assert sig["rsi5"] < sig["rsi15"]
    assert sig["rsi5"] < 50.0
    assert sig["bar_time"] == "09:35"


def test_candle_buffer_and_forming_bar_exclusion() -> None:
    today = date(2026, 12, 8)
    bars = _build_orb_bars(
        today,
        direction="BULL",
        spike_0915=True,
        post_bars=2,
        include_forming_bar=True,
    )
    df = pd.DataFrame(bars)

    # Forming bar is 09:40. Within 5s buffer at 09:40:03 -> must return None
    early_sig = evaluate_stock_orb_signal(
        df,
        target_date=today,
        now_dt=datetime.combine(today, time(9, 40, 3)),
        candle_buffer_sec=5,
    )
    assert early_sig is None

    # At 09:40:05 -> buffer passed, forming 09:40 crash bar dropped, evaluates 09:35 bar
    ready_sig = evaluate_stock_orb_signal(
        df,
        target_date=today,
        now_dt=datetime.combine(today, time(9, 40, 5)),
        candle_buffer_sec=5,
    )
    assert ready_sig is not None
    assert ready_sig["direction"] == "BULL"
    assert ready_sig["opt_type"] == "CE"
    assert ready_sig["bar_time"] == "09:35"


def test_adx_below_min_adx_suppresses_signal() -> None:
    today = date(2026, 12, 8)
    bars = _build_orb_bars(today, direction="BULL", choppy=True, post_bars=8, spike_0915=False)
    df = pd.DataFrame(bars)
    now_dt = datetime.combine(today, time(10, 10, 10))

    suppressed = evaluate_stock_orb_signal(
        df,
        target_date=today,
        min_adx=20.0,
        use_trend_filters=False,
        use_rsi_filter=False,
        now_dt=now_dt,
    )
    assert suppressed is None

    unfiltered = evaluate_stock_orb_signal(
        df,
        target_date=today,
        min_adx=0.0,
        use_trend_filters=False,
        use_rsi_filter=False,
        now_dt=now_dt,
    )
    assert unfiltered is not None
    assert unfiltered["direction"] == "BULL"
    assert unfiltered["opt_type"] == "CE"
    assert unfiltered["adx14"] < 20.0


def test_tz_aware_kite_ist_and_utc_timestamps_supported() -> None:
    today = date(2026, 12, 8)
    ist_bars = _build_orb_bars(today, direction="BULL", post_bars=2, tz=_IST)
    df_ist = pd.DataFrame(ist_bars)
    # 04:10:10 UTC == 09:40:10 IST
    utc_now = datetime(2026, 12, 8, 4, 10, 10, tzinfo=timezone.utc)

    sig = evaluate_stock_orb_signal(df_ist, target_date=today, now_dt=utc_now)
    assert sig is not None
    assert sig["direction"] == "BULL"
    assert sig["opt_type"] == "CE"
    assert sig["bar_time"] == "09:35"

    # Also support UTC-aware bars and alternate "timestamps" column
    df_utc = df_ist.rename(columns={"date": "timestamps"}).copy()
    df_utc["timestamps"] = df_utc["timestamps"].dt.tz_convert(timezone.utc)
    sig_utc = evaluate_stock_orb_signal(df_utc, target_date=today, now_dt=utc_now)
    assert sig_utc == sig


def test_extract_opening_range_waits_for_both_completed_bars() -> None:
    today = date(2026, 12, 8)
    bars = _build_orb_bars(today, direction="BULL", spike_0915=True, post_bars=2, tz=_IST)
    df = pd.DataFrame(bars)

    # At 09:27:00 IST, 09:25 bar is still forming -> only 09:20 completed -> None
    assert extract_opening_range(df, today, datetime(2026, 12, 8, 9, 27, 0, tzinfo=_IST)) is None

    # At 09:30:05 IST (04:00:05 UTC), both 09:20 and 09:25 completed -> ignores 09:15 spike
    bounds = extract_opening_range(df, today, datetime(2026, 12, 8, 4, 0, 5, tzinfo=timezone.utc))
    assert bounds == (1015.0, 985.0)

    assert extract_opening_range(pd.DataFrame(), today, datetime(2026, 12, 8, 9, 35, 0)) is None


def test_empty_or_post_cutoff_returns_none() -> None:
    today = date(2026, 12, 8)
    assert evaluate_stock_orb_signal(pd.DataFrame(), target_date=today) is None

    bars = _build_orb_bars(today, direction="BULL", post_bars=6)
    df = pd.DataFrame(bars)
    # Cutoff before any post-range bar (09:30) -> no eligible bars
    assert evaluate_stock_orb_signal(
        df,
        target_date=today,
        entry_cutoff_time=time(9, 30),
        now_dt=datetime.combine(today, time(10, 0, 10)),
    ) is None

    # Missing one of the two 09:20-09:30 range bars -> returns None
    df_missing_0925 = df[df["date"] != datetime.combine(today, time(9, 25))].copy()
    assert evaluate_stock_orb_signal(
        df_missing_0925,
        target_date=today,
        now_dt=datetime.combine(today, time(9, 40, 10)),
    ) is None


def test_trend_and_rsi_filters_can_suppress_and_toggle_off() -> None:
    today = date(2026, 12, 8)
    bars = _build_orb_bars(today, direction="BULL", spike_0915=False, post_bars=2)
    # Force 09:35 close slightly above range_high (1015) while keeping EMA9 <= EMA21 or RSI weak
    # First verify a strong prior-day downtrend causes EMA9 < EMA21 even on small 09:35 breakout
    for row in bars[:75]:
        row["open"] += 200.0
        row["high"] += 200.0
        row["low"] += 200.0
        row["close"] += 200.0
    # 09:35 nudges just above 1015 range_high
    bars[-1]["open"] = 1010.0
    bars[-1]["high"] = 1018.0
    bars[-1]["low"] = 1009.0
    bars[-1]["close"] = 1016.0
    df = pd.DataFrame(bars)
    now_dt = datetime.combine(today, time(9, 40, 10))

    # Trend / RSI filters suppress the counter-trend breakout
    assert evaluate_stock_orb_signal(df, target_date=today, now_dt=now_dt) is None

    # Turning off trend & RSI filters allows pure ORB + ADX breakout
    sig = evaluate_stock_orb_signal(
        df,
        target_date=today,
        use_trend_filters=False,
        use_rsi_filter=False,
        min_adx=0.0,
        now_dt=now_dt,
    )
    assert sig is not None
    assert sig["direction"] == "BULL"
    assert sig["opt_type"] == "CE"
