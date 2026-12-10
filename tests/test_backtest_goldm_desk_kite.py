from datetime import date, timedelta
import pandas as pd

from scripts.backtest_goldm_desk_kite import run_actual_desk_backtest


def test_actual_desk_backtest_smoke_on_synthetic_kite_daily() -> None:
    rows = []
    start = date(2026, 9, 1)
    price = 120000.0
    for i in range(95):
        d = start + timedelta(days=i)
        if d.weekday() >= 5:
            continue
        # Realistic daily oscillation (~20% annualized vol) around an upward drift
        delta = 2200.0 if i % 2 == 0 else -1600.0
        price += delta
        rows.append(
            {
                "date": d,
                "trade_date": d,
                "open": price - 200.0,
                "high": price + 500.0,
                "low": price - 500.0,
                "close": price,
                "volume": 10000,
            }
        )
    df = pd.DataFrame(rows)
    tdf, summary = run_actual_desk_backtest(df, months=2, lots=2)
    assert summary["trades"] >= 1
    assert not tdf.empty
    assert summary["net_pnl"] > 0
