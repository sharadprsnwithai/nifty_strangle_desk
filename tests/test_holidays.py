from datetime import date, datetime
import json
from strategy.holidays import is_mcx_market_open, is_trading_holiday


def test_is_trading_holiday_weekend():
    # Saturday
    is_sat, reason_sat = is_trading_holiday(date(2026, 11, 7))
    assert is_sat is True
    assert "Saturday" in reason_sat

    # Sunday
    is_sun, reason_sun = is_trading_holiday(date(2026, 11, 8))
    assert is_sun is True
    assert is_sun is True


def test_is_trading_holiday_regular_trading_day():
    # Tuesday Nov 3, 2026
    is_hol, reason = is_trading_holiday(date(2026, 11, 3))
    assert is_hol is False
    assert reason is None


def test_is_trading_holiday_official_nse_holiday():
    # Republic day Monday Jan 26, 2026
    is_hol, reason = is_trading_holiday(date(2026, 1, 26))
    assert is_hol is True
    assert "Republic Day" in reason

    # Good Friday Apr 3, 2026
    is_gf, reason_gf = is_trading_holiday(date(2026, 4, 3))
    assert is_gf is True
    assert "Good Friday" in reason_gf


def test_exchange_holiday_json_override_and_mcx_dst_close(tmp_path, monkeypatch):
    hol_file = tmp_path / "exchange_holidays.json"
    hol_file.write_text(
        json.dumps({
            "nse_holidays": {"2027-03-08": "Holi 2027"},
            "mcx_full_holidays": {"2027-03-26": "Good Friday 2027"},
            "mcx_evening_only_holidays": {"2027-03-08": "Holi 2027"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr("strategy.holidays.DEFAULT_HOLIDAY_FILE", hol_file)

    assert is_trading_holiday(date(2027, 3, 8)) == (True, "NSE Holiday: Holi 2027")
    # MCX Holi 2027: closed at 10:00, open at 17:30
    assert is_mcx_market_open(datetime(2027, 3, 8, 10, 0))[0] is False
    assert is_mcx_market_open(datetime(2027, 3, 8, 17, 30))[0] is True
    # US Standard Time (Dec) -> 23:45 IST open; US DST (Jul) -> 23:45 IST closed
    assert is_mcx_market_open(datetime(2026, 12, 10, 23, 45))[0] is True
    assert is_mcx_market_open(datetime(2026, 7, 15, 23, 45))[0] is False
