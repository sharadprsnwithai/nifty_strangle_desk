from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pytest
from strategy.mcx_desk.calendar_events import MacroEvent, EventBlackoutEngine, load_events

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")


@pytest.mark.parametrize("et_dt, ist_hhmm", [
    (datetime(2026, 11, 25, 10, 30, tzinfo=NY), (21, 0)),  # EST: 10:30 ET = 21:00 IST
    (datetime(2026, 7, 15, 10, 30, tzinfo=NY), (20, 0)),   # EDT: 10:30 ET = 20:00 IST
])
def test_eia_blackout_tracks_us_dst(et_dt, ist_hhmm):
    eng = EventBlackoutEngine([MacroEvent("EIA Crude", et_dt, ["CRUDEOILM"], "HIGH")])
    ist = et_dt.astimezone(IST)
    assert (ist.hour, ist.minute) == ist_hhmm
    assert eng.is_entry_blocked("CRUDEOILM", ist - timedelta(minutes=50))[0] is True
    assert eng.is_entry_blocked("CRUDEOILM", ist + timedelta(minutes=35))[0] is False
    assert eng.is_entry_blocked("GOLDM", ist - timedelta(minutes=50))[0] is False


def test_post_close_event_flattens_before_session_flatten_time():
    fomc_winter = datetime(2026, 12, 9, 14, 0, tzinfo=NY)  # = 00:30 IST next day
    eng = EventBlackoutEngine([MacroEvent("FOMC", fomc_winter, ["GOLDM", "SILVERM"], "HIGH")])
    dl = eng.flatten_deadline("GOLDM", datetime(2026, 12, 9, 18, 0, tzinfo=IST))
    assert dl is not None and (dl.hour, dl.minute) == (23, 5)


def test_summer_fomc_at_close_uses_summer_flatten_time():
    fomc_summer = datetime(2026, 7, 29, 14, 0, tzinfo=NY)  # = 23:30 IST (summer close)
    eng = EventBlackoutEngine([MacroEvent("FOMC", fomc_summer, ["GOLDM"], "HIGH")])
    dl = eng.flatten_deadline("GOLDM", datetime(2026, 7, 29, 18, 0, tzinfo=IST))
    assert dl is not None and (dl.hour, dl.minute) == (22, 40)


def test_macro_events_json_loads_and_has_upcoming_events():
    events = load_events("data/macro_events.json")
    assert len(events) >= 1
