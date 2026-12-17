"""Unit tests for scripts/backtest_nifty50_weekly_rsi_ema.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.backtest_nifty50_weekly_rsi_ema import (
    SwingBacktestConfig,
    add_strategy_indicators,
    compute_cnc_costs,
    run_portfolio_backtest,
)


def _make_synthetic_daily(n_days: int = 340) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rets = np.full(n_days, 0.004)
    rets[:120] = -0.0015
    rets[-40:] = -0.008
    close = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(n_days, 1_000_000.0),
        },
        index=dates,
    )


def test_weekly_rsi_zero_lookahead() -> None:
    df_a = _make_synthetic_daily(260)
    df_b = df_a.copy()
    # Mutate the final Friday close inside the last week; Monday-Thursday of that same week must be unchanged
    last_idx = df_b.index[-1]
    df_b.loc[last_idx, "Close"] = df_b.loc[last_idx, "Close"] * 1.5
    df_b.loc[last_idx, "High"] = df_b.loc[last_idx, "Close"] * 1.02

    cfg = SwingBacktestConfig()
    ind_a = add_strategy_indicators(df_a, cfg)
    ind_b = add_strategy_indicators(df_b, cfg)

    # Prior week's Friday vs Monday-Thursday of final week: w_rsi must be identical before final week finishes
    assert np.allclose(
        ind_a["w_rsi"].iloc[:-1].fillna(-1.0),
        ind_b["w_rsi"].iloc[:-1].fillna(-1.0),
    )


def test_cnc_costs_deducted() -> None:
    gross, costs, net = compute_cnc_costs(100.0, 110.0, 100, slippage_bps_per_side=5.0)
    assert gross == 1000.0
    assert costs > 35.0
    assert round(gross - costs, 2) == net


def test_portfolio_backtest_executes_trades_without_error() -> None:
    df = _make_synthetic_daily(340)
    cfg = SwingBacktestConfig(rsi_mode="above_50", max_slots=5, use_nifty_regime=False)
    prepared = {"TEST.NS": add_strategy_indicators(df, cfg)}
    res = run_portfolio_backtest(prepared, df, cfg)
    assert not res["nav_df"].empty
    assert not res["trades_df"].empty
    assert (res["trades_df"]["net_pnl"] > 0).any()
