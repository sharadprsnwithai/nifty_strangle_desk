from datetime import date, datetime
import json
from unittest.mock import MagicMock, patch

from scripts.update_calendars import next_monthly_run, refresh_calendars


def test_next_monthly_run_schedules_1st_at_0800_ist():
    assert next_monthly_run(datetime(2026, 12, 1, 7, 59)) == datetime(2026, 12, 1, 8, 0)
    assert next_monthly_run(datetime(2026, 12, 1, 8, 0)) == datetime(2027, 1, 1, 8, 0)
    assert next_monthly_run(datetime(2026, 12, 12, 22, 10)) == datetime(2027, 1, 1, 8, 0)


def test_refresh_calendars_merges_holidays_and_alerts_on_missing_next_year(tmp_path):
    hol_file = tmp_path / "exchange_holidays.json"
    hol_file.write_text(
        json.dumps({"mcx_full_holidays": {"2027-01-26": "Republic Day"}}),
        encoding="utf-8",
    )
    event_file = tmp_path / "nifty_event_days.json"
    notifier = MagicMock()

    with patch("scripts.update_calendars.fetch_nse_holidays", return_value={"2027-03-08": "Holi"}):
        summary = refresh_calendars(
            holiday_file=hol_file,
            event_file=event_file,
            notifier=notifier,
            today_d=date(2026, 12, 12),
        )

    assert summary["added_nse"] == ["2027-03-08 (Holi)"]
    assert summary["errors"] == []
    saved = json.loads(hol_file.read_text(encoding="utf-8"))
    assert saved["nse_holidays"] == {"2027-03-08": "Holi"}
    assert saved["mcx_full_holidays"] == {"2027-01-26": "Republic Day"}
    notifier.send_message.assert_called_once()
