from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from ml.kronos_intraday.session_clock import (
    evaluate_session_blackout,
    is_us_dst,
    resolve_session_window,
)

IST = ZoneInfo("Asia/Kolkata")


def test_us_dst_detection():
    assert is_us_dst(date(2026, 7, 15)) is True
    assert is_us_dst(date(2026, 12, 5)) is False


def test_session_windows_exact_bar_counts_and_timestamps():
    nse = resolve_session_window("NSE", date(2026, 12, 7))
    assert nse.trigger_ist == time(10, 0, 5)
    assert nse.square_off_ist == time(15, 15, 0)
    assert nse.pred_len == 21
    assert len(nse.expected_y_timestamps) == 21
    assert nse.expected_y_timestamps.iloc[0] == datetime(2026, 12, 7, 10, 0)
    assert nse.expected_y_timestamps.iloc[-1] == datetime(2026, 12, 7, 15, 0)

    mcx_day = resolve_session_window("MCX_DAY", date(2026, 12, 7))
    assert mcx_day.trigger_ist == time(10, 0, 5)
    assert mcx_day.pred_len == 28
    assert len(mcx_day.expected_y_timestamps) == 28
    assert mcx_day.expected_y_timestamps.iloc[0] == datetime(2026, 12, 7, 10, 0)
    assert mcx_day.expected_y_timestamps.iloc[-1] == datetime(2026, 12, 7, 16, 45)
    assert mcx_day.square_off_ist == time(17, 0, 0)

    mcx_eve_dst = resolve_session_window("MCX_EVE", date(2026, 7, 15))
    assert mcx_eve_dst.trigger_ist == time(18, 30, 5)
    assert mcx_eve_dst.square_off_ist == time(22, 30, 0)
    assert mcx_eve_dst.pred_len == 16
    assert len(mcx_eve_dst.expected_y_timestamps) == 16
    assert mcx_eve_dst.expected_y_timestamps.iloc[0] == datetime(2026, 7, 15, 18, 30)
    assert mcx_eve_dst.expected_y_timestamps.iloc[-1] == datetime(2026, 7, 15, 22, 15)

    mcx_eve_std = resolve_session_window("MCX_EVE", date(2026, 12, 7))
    assert mcx_eve_std.trigger_ist == time(19, 15, 5)
    assert mcx_eve_std.square_off_ist == time(23, 15, 0)
    assert mcx_eve_std.pred_len == 16
    assert len(mcx_eve_std.expected_y_timestamps) == 16
    assert mcx_eve_std.expected_y_timestamps.iloc[0] == datetime(2026, 12, 7, 19, 15)
    assert mcx_eve_std.expected_y_timestamps.iloc[-1] == datetime(2026, 12, 7, 23, 0)


def test_eia_and_rbi_blackout_rules():
    # Wednesday 2026-12-09 (Std time): EIA Crude at 21:00 IST -> blocks CRUDEOILM in MCX_EVE
    wed_eve = datetime(2026, 12, 9, 19, 15, 5, tzinfo=IST)
    crude_blocks = evaluate_session_blackout("MCX_EVE", "CRUDEOILM", date(2026, 12, 9), wed_eve)
    gold_blocks = evaluate_session_blackout("MCX_EVE", "GOLDM", date(2026, 12, 9), wed_eve)
    assert any("EIA_CRUDE" in b for b in crude_blocks)
    assert gold_blocks == []

    # Thursday 2026-12-10: EIA NatGas blocks NATGASMINI
    thu_eve = datetime(2026, 12, 10, 19, 15, 5, tzinfo=IST)
    ng_blocks = evaluate_session_blackout("MCX_EVE", "NATGASMINI", date(2026, 12, 10), thu_eve)
    assert any("EIA_NATGAS" in b for b in ng_blocks)

    # RBI MPC day 2026-12-04 blocks NSE
    rbi_blocks = evaluate_session_blackout(
        "NSE",
        "NIFTY 50",
        date(2026, 12, 4),
        datetime(2026, 12, 4, 10, 0, 5, tzinfo=IST),
    )
    assert any("MACRO_EVENT" in b for b in rbi_blocks)


def test_extra_macro_events_segment_and_session_filtering():
    dt = date(2026, 12, 11)
    now = datetime(2026, 12, 11, 19, 15, 5, tzinfo=IST)
    events = [
        {"date": "2026-12-11", "segment": "MCX", "name": "US CPI"},
        {"date": "2026-12-11", "segment": "NSE", "name": "NSE Only"},
        {"date": "2026-12-12", "segment": "ALL", "name": "Other Day"},
    ]
    mcx_blocks = evaluate_session_blackout("MCX_EVE", "GOLDM", dt, now, extra_macro_events=events)
    assert mcx_blocks == ["CALENDAR_BLACKOUT:US CPI"]

    nse_blocks = evaluate_session_blackout("NSE", "NIFTY 50", dt, now, extra_macro_events=events)
    assert nse_blocks == ["CALENDAR_BLACKOUT:NSE Only"]


def test_unknown_session_raises_value_error():
    dt = date(2026, 12, 7)
    now = datetime(2026, 12, 7, 10, 0, 5, tzinfo=IST)

    with pytest.raises(ValueError, match="Unknown session: INVALID"):
        resolve_session_window("INVALID", dt)

    with pytest.raises(ValueError, match="Unknown session: INVALID"):
        evaluate_session_blackout(
            "INVALID",
            "CRUDEOILM",
            dt,
            now,
            extra_macro_events=[{"date": "2026-12-07", "segment": "MCX", "name": "FOMC"}],
        )
