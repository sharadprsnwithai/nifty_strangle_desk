from datetime import datetime, timedelta
import pandas as pd

from scripts.backtest_mcx_us_open_orb import (
    McxOrbConfig,
    compute_futures_charges,
    run_mcx_us_open_orb,
)


def test_compute_futures_charges_positive() -> None:
    buy_fee = compute_futures_charges("BUY", 6000.0, lot_size=10, lots=2)
    sell_fee = compute_futures_charges("SELL", 6000.0, lot_size=10, lots=2)
    assert buy_fee > 20.0
    assert sell_fee > buy_fee  # CTT applies on sell


def test_us_open_orb_futures_and_options_breakout() -> None:
    rows = []
    # Aug 10, 2026 (EDT): OR is [17:00, 19:00) IST, US open is 19:00 IST
    day = datetime(2026, 8, 10, 16, 0)
    for h in range(8):
        ts = day + timedelta(hours=h)
        if ts.hour in (17, 18):
            o, hi, lo, c = 6000.0, 6020.0, 5980.0, 6000.0
        elif ts.hour == 19:
            o, hi, lo, c = 6005.0, 6040.0, 6000.0, 6035.0  # Breaks above 6020
        elif ts.hour == 20:
            o, hi, lo, c = 6035.0, 6120.0, 6030.0, 6110.0  # Hits 2R TP
        else:
            o, hi, lo, c = 6110.0, 6115.0, 6100.0, 6105.0
        rows.append({"date": ts, "open": o, "high": hi, "low": lo, "close": c, "volume": 100})

    bars = pd.DataFrame(rows)

    fut_df, fut_sum = run_mcx_us_open_orb(bars, McxOrbConfig(symbol="CRUDEM", mode="FUTURES", lots=2, months=1))
    assert fut_sum["trades"] == 1
    assert fut_df.iloc[0]["direction"] == 1
    assert fut_df.iloc[0]["exit_reason"] == "TP"
    assert fut_sum["net_pnl"] > 0

    opt_df, opt_sum = run_mcx_us_open_orb(bars, McxOrbConfig(symbol="CRUDEM", mode="OPTIONS", lots=2, months=1))
    assert opt_sum["trades"] == 1
    assert opt_df.iloc[0]["opt_type"] == "CE"
    assert opt_sum["net_pnl"] > 0
