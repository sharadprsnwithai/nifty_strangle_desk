from datetime import datetime, timedelta
import pandas as pd

from scripts.backtest_stock_options_ideas import (
    StockOptionBacktestConfig,
    run_positional_stock_credit_spreads,
    run_stock_orb_option_selling,
)


def test_stock_orb_and_credit_spreads_smoke() -> None:
    rows = []
    start = datetime(2026, 9, 1, 9, 15)
    for d_idx in range(25):
        day = start + timedelta(days=d_idx)
        for m in range(0, 365, 5):
            ts = day + timedelta(minutes=m)
            base = 1000.0 + d_idx * 5.0
            if ts.time().hour == 9 and ts.time().minute < 30:
                px = base
            elif ts.time().hour >= 10:
                px = base + 12.0  # Breaks above OR high
            else:
                px = base + 2.0
            rows.append(
                {
                    "date": ts,
                    "open": px,
                    "high": px + 2.0,
                    "low": px - 2.0,
                    "close": px,
                    "volume": 10000,
                    "symbol": "TESTSTOCK",
                }
            )

    df = pd.DataFrame(rows)
    cfg = StockOptionBacktestConfig(max_stocks=5, min_adx=0.0)
    orb_df, orb_sum = run_stock_orb_option_selling(df, cfg)
    assert orb_sum["trades"] > 0
    assert not orb_df.empty

    cs_df, cs_sum = run_positional_stock_credit_spreads(df, cfg)
    assert cs_sum["trades"] >= 0
    assert isinstance(cs_df, pd.DataFrame)
