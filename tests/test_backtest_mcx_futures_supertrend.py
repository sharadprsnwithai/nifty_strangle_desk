from datetime import datetime, timedelta
import pandas as pd

from scripts.backtest_mcx_futures_supertrend import McxFuturesStConfig, run_mcx_futures_supertrend


def test_positional_futures_supertrend_flips_and_holds_overnight() -> None:
    rows = []
    start = datetime(2026, 10, 1, 9, 0)
    # 20 bars uptrend followed by 20 bars sharp downtrend across multiple days
    for i in range(40):
        ts = start + timedelta(hours=4 * i)
        price = 6000.0 + i * 30.0 if i < 20 else 6570.0 - (i - 20) * 80.0
        rows.append(
            {
                "date": ts,
                "open": price,
                "high": price + 20.0,
                "low": price - 20.0,
                "close": price,
                "volume": 100,
            }
        )

    cfg = McxFuturesStConfig(symbol="CRUDEM", timeframe="4h", st_period=5, st_multiplier=1.5, lots=2, months=1)
    tdf, summary = run_mcx_futures_supertrend(pd.DataFrame(rows), cfg)

    assert summary["trades"] == 2
    assert tdf.iloc[0]["direction"] == 1
    assert tdf.iloc[0]["exit_reason"] == "ST_FLIP"
    assert tdf.iloc[1]["direction"] == -1
    assert tdf.iloc[1]["exit_reason"] == "EOD_MTM"
    assert summary["net_pnl"] > 0
