from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd

from strategy.mcx_desk.technical_gateway import TechnicalGateway, TechnicalSnapshot

IST = ZoneInfo("Asia/Kolkata")


def _make_bars(n: int, start: float, step: float, freq_min: int, end_at: datetime, wiggle: float = 1.0) -> pd.DataFrame:
    t0 = end_at - timedelta(minutes=n * freq_min)
    rows = []
    px = start
    for i in range(n):
        b_start = t0 + timedelta(minutes=i * freq_min)
        b_end = b_start + timedelta(minutes=freq_min)
        o = px
        c = px + step
        h = max(o, c) + abs(step) * 0.25 + wiggle
        l = min(o, c) - abs(step) * 0.20 - wiggle
        rows.append({"date": b_start, "bar_end": b_end, "open": o, "high": h, "low": l, "close": c, "volume": 1000})
        px = c
    return pd.DataFrame(rows)


def _make_chop_bars(n: int, center: float, freq_min: int, end_at: datetime) -> pd.DataFrame:
    t0 = end_at - timedelta(minutes=n * freq_min)
    rows = []
    for i in range(n):
        b_start = t0 + timedelta(minutes=i * freq_min)
        b_end = b_start + timedelta(minutes=freq_min)
        delta = 1.5 if i % 2 == 0 else -1.5
        o = center - delta * 0.5
        c = center + delta * 0.5
        rows.append({"date": b_start, "bar_end": b_end, "open": o, "high": center + 2.0, "low": center - 2.0, "close": c, "volume": 1000})
    return pd.DataFrame(rows)


def test_technical_gateway_positional_and_completed_bars_only():
    gw = TechnicalGateway()
    now = datetime(2026, 11, 29, 19, 0, tzinfo=IST)
    b5 = _make_bars(60, 6000.0, 2.0, 5, now)
    b15 = _make_bars(60, 5950.0, 4.0, 15, now)
    b1h = _make_bars(40, 5800.0, 8.0, 60, now)
    b1d = _make_bars(80, 5200.0, 12.0, 1440, now)

    # Append a future incomplete 5m bar that reverses hard — must be ignored!
    future_row = pd.DataFrame([{
        "date": now,
        "bar_end": now + timedelta(minutes=5),
        "open": 6120.0,
        "high": 6120.0,
        "low": 5000.0,
        "close": 5000.0,
        "volume": 5000,
    }])
    b5_with_future = pd.concat([b5, future_row], ignore_index=True)

    snap = TechnicalSnapshot(
        symbol="CRUDEOILM",
        underlying_future="CRUDEOILM26DECFUT",
        ltp=float(b5["close"].iloc[-1]),
        bars_5m=b5_with_future,
        bars_15m=b15,
        bars_1h=b1h,
        bars_1d_adjusted=b1d,
        atm_iv=0.32,
        pcr=1.15,
        call_wall=6500.0,
        put_wall=5900.0,
    )
    v = gw.evaluate(snap, now)
    assert v.direction == "BULLISH"
    assert v.horizon == "POSITIONAL"
    assert v.confidence >= 0.65


def test_technical_gateway_neutral_on_chop_and_vwap_warmup():
    gw = TechnicalGateway()
    now = datetime(2026, 11, 29, 19, 0, tzinfo=IST)
    b5 = _make_chop_bars(60, 6000.0, 5, now)
    b15 = _make_chop_bars(60, 6000.0, 15, now)
    b1h = _make_chop_bars(40, 6000.0, 60, now)
    b1d = _make_chop_bars(80, 6000.0, 1440, now)

    snap = TechnicalSnapshot(
        symbol="CRUDEOILM",
        underlying_future="CRUDEOILM26DECFUT",
        ltp=6000.0,
        bars_5m=b5,
        bars_15m=b15,
        bars_1h=b1h,
        bars_1d_adjusted=b1d,
        atm_iv=0.30,
        pcr=1.0,
        call_wall=6200.0,
        put_wall=5800.0,
    )
    v_chop = gw.evaluate(snap, now)
    assert v_chop.direction == "NEUTRAL"
    assert v_chop.horizon == "NONE"

    # Within first 30m of 17:00 VWAP anchor -> NEUTRAL warmup
    warmup_now = datetime(2026, 11, 29, 17, 15, tzinfo=IST)
    v_warm = gw.evaluate(snap, warmup_now)
    assert v_warm.direction == "NEUTRAL"
