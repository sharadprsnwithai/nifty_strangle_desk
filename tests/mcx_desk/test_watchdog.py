import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from strategy.mcx_desk.session import session_for
from strategy.mcx_desk.watchdog import (
    is_killswitch_active,
    run_watchdog_once,
    write_heartbeat,
)

IST = ZoneInfo("Asia/Kolkata")


def test_watchdog_latch_killswitch_and_idle_guards(tmp_path):
    hb = tmp_path / "hb.json"
    state_file = tmp_path / "state.json"
    latch = tmp_path / "wd.latch"
    ks = tmp_path / "killswitch"

    now = datetime(2026, 11, 30, 19, 0, tzinfo=IST)  # Monday 19:00 IST (in-session)
    sess = session_for(now.date())
    flattened = []
    alerts = []

    # 1. No open positions -> stale heartbeat does NOT trigger
    state_file.write_text(json.dumps({"positions": []}), encoding="utf-8")
    res0 = run_watchdog_once(hb, state_file, latch, ks, 60, lambda p: flattened.append(p), lambda m: alerts.append(m), now, sess)
    assert res0 == "NO_OPEN_POSITIONS"
    assert flattened == []

    # 2. Open position + fresh heartbeat -> OK
    state_file.write_text(json.dumps({"positions": [{"position_id": "P1", "status": "OPEN"}]}), encoding="utf-8")
    write_heartbeat(hb, now - timedelta(seconds=20), "monitor", 1)
    res1 = run_watchdog_once(hb, state_file, latch, ks, 60, lambda p: flattened.append(p), lambda m: alerts.append(m), now, sess)
    assert res1 == "HEALTHY"
    assert is_killswitch_active(ks) is False

    # 3. Open position + stale heartbeat -> flattens once, sets latch & killswitch
    res2 = run_watchdog_once(hb, state_file, latch, ks, 60, lambda p: flattened.append(p), lambda m: alerts.append(m), now + timedelta(seconds=90), sess)
    assert res2 == "FLATTENED"
    assert len(flattened) == 1
    assert is_killswitch_active(ks) is True

    # 4. Next poll with latch present -> LATCHED, does not repeat flatten
    res3 = run_watchdog_once(hb, state_file, latch, ks, 60, lambda p: flattened.append(p), lambda m: alerts.append(m), now + timedelta(seconds=120), sess)
    assert res3 == "LATCHED"
    assert len(flattened) == 1
