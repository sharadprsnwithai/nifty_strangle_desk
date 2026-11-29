from datetime import date, datetime, time
from zoneinfo import ZoneInfo
from strategy.mcx_desk.session import next_mcx_open, session_for

IST = ZoneInfo("Asia/Kolkata")


def test_session_follows_us_dst_per_exchange_circulars():
    w = session_for(date(2026, 11, 2))  # winter hours start 2 Nov 2026
    assert (w.close, w.squareoff) == (time(23, 55), time(23, 25))
    assert w.flatten_time() == time(23, 5)

    s = session_for(date(2026, 3, 9))  # summer hours start 9 Mar 2026
    assert (s.close, s.squareoff) == (time(23, 30), time(23, 0))
    assert s.flatten_time() == time(22, 40)

    assert session_for(date(2026, 10, 30)).close == time(23, 30)
    assert session_for(date(2027, 3, 12)).close == time(23, 55)
    assert session_for(date(2027, 3, 15)).close == time(23, 30)


def test_next_mcx_open_skips_weekends():
    sunday_noon = datetime(2026, 11, 29, 14, 0, tzinfo=IST)
    nxt = next_mcx_open(sunday_noon)
    assert nxt.date() == date(2026, 11, 30)  # Monday
    assert nxt.time() == time(9, 0)
