from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
from unittest.mock import MagicMock

from strategy.mcx_desk.ratelimit import TokenBucket
from strategy.mcx_desk.market_data import (
    InstrumentCache,
    ChainSnapshotter,
    CandleBuilder,
    back_adjust_daily_continuous,
)

IST = ZoneInfo("Asia/Kolkata")


def test_token_bucket_spaces_calls():
    now = [0.0]
    sleeps = []
    tb = TokenBucket(rate_per_sec=1.0, clock=lambda: now[0], sleep_fn=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)))
    tb.acquire()
    tb.acquire()
    assert len(sleeps) == 1 and sleeps[0] >= 0.99


def test_candle_builder_completed_bars_only_and_back_adjust():
    cb = CandleBuilder(intervals=("5m",))
    t0 = datetime(2026, 11, 29, 17, 0, 10, tzinfo=IST)
    cb.on_tick(101, t0, 6000.0, 10)
    cb.on_tick(101, t0 + timedelta(minutes=2), 6010.0, 15)
    # At 17:04:00, the 17:00-17:05 bar is NOT completed yet
    assert len(cb.bars(101, "5m", now_ist=datetime(2026, 11, 29, 17, 4, 0, tzinfo=IST))) == 0
    # At 17:05:05, a new tick arrives or clock advances -> 17:00 bar is completed
    cb.on_tick(101, datetime(2026, 11, 29, 17, 5, 5, tzinfo=IST), 6015.0, 5)
    df = cb.bars(101, "5m", now_ist=datetime(2026, 11, 29, 17, 5, 5, tzinfo=IST))
    assert len(df) == 1
    assert df.iloc[0]["close"] == 6010.0

    # Back-adjust removes a +100 roll gap
    daily = pd.DataFrame([
        {"date": date(2026, 11, 27), "open": 5900.0, "high": 5910.0, "low": 5890.0, "close": 5905.0, "roll_gap": 0.0},
        {"date": date(2026, 11, 28), "open": 6005.0, "high": 6015.0, "low": 5995.0, "close": 6010.0, "roll_gap": 100.0},
    ])
    adj = back_adjust_daily_continuous(daily)
    assert adj.iloc[0]["close"] == 6005.0  # 5905 + 100 roll adjustment
    assert adj.iloc[1]["close"] == 6010.0


def test_chain_snapshotter_drops_empty_depth():
    kite = MagicMock()
    kite.quote.return_value = {
        "MCX:CRUDEOILM26DEC6000CE": {"last_price": 100.0, "oi": 500, "volume": 50, "depth": {"buy": [{"price": 99.0}], "sell": [{"price": 101.0}]}},
        "MCX:CRUDEOILM26DEC6100CE": {"last_price": 50.0, "oi": 10, "volume": 0, "depth": {"buy": [], "sell": []}},
    }
    opts = [
        {"tradingsymbol": "CRUDEOILM26DEC6000CE", "instrument_type": "CE", "strike": 6000.0, "tick_size": 0.1, "lot_size": 10},
        {"tradingsymbol": "CRUDEOILM26DEC6100CE", "instrument_type": "CE", "strike": 6100.0, "tick_size": 0.1, "lot_size": 10},
    ]
    snap = ChainSnapshotter(kite, quote_limiter=TokenBucket(100.0)).snapshot(opts)
    assert len(snap) == 1
    assert snap[0]["tradingsymbol"] == "CRUDEOILM26DEC6000CE"
