"""Backtest runner for EMA10 + Fibonacci Pivot strategy on Nifty 50 Futures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from strategy.ema_fib_pivot_futures import (  # noqa: E402
    BacktestResult,
    FuturesBacktestConfig,
    run_futures_backtest,
)


def _print_result(title: str, res: BacktestResult) -> None:
    m = res.summary_metrics
    print(f"\n=== {title} ===")
    print(
        f"Trades: {m['total_trades']} | WinRate: {m['win_rate_pct']}% | "
        f"PF: {m['profit_factor']} | Exp: {m['expectancy_r']}R (Rs {m['expectancy_inr']:,.0f})"
    )
    print(
        f"Net PnL: Rs {m['net_profit_inr']:,.0f} ({m['net_return_pct']}%) | "
        f"Total Pts: {m['total_pts_pnl']:,.1f} | CAGR: {m['cagr_pct']}% | "
        f"MaxDD: {m['max_drawdown_pct']}% | Sharpe: {m['sharpe_ratio']}"
    )
    if m["by_direction"]:
        print("By Direction:", m["by_direction"])
    if m["by_exit_reason"]:
        print("By Exit Reason:", m["by_exit_reason"])
    if m["by_pivot"]:
        print("By Pivot:", m["by_pivot"])


def main() -> None:
    futs_path = Path("data/cache_5m_index_futs.parquet")
    spot_3y_path = Path("data/nifty_5m_3y.parquet")

    if futs_path.exists():
        futs_df = pd.read_parquet(futs_path)
        nifty_fut = futs_df[futs_df["symbol"] == "NIFTY26DECFUT"].copy()

        res_fut_base = run_futures_backtest(
            nifty_fut,
            FuturesBacktestConfig(use_volume_gate=True, fixed_lots=1),
        )
        _print_result("NIFTY26DECFUT (39d, Real Vol Gate, 1 Lot, TimeStop+BE)", res_fut_base)

        res_fut_notime = run_futures_backtest(
            nifty_fut,
            FuturesBacktestConfig(use_volume_gate=True, use_time_stop=False, fixed_lots=1),
        )
        _print_result("NIFTY26DECFUT (39d, Real Vol Gate, 1 Lot, No TimeStop)", res_fut_notime)

        res_fut_pure = run_futures_backtest(
            nifty_fut,
            FuturesBacktestConfig(
                use_volume_gate=True,
                use_time_stop=False,
                use_breakeven_trail=False,
                fixed_lots=1,
            ),
        )
        _print_result("NIFTY26DECFUT (39d, Real Vol Gate, 1 Lot, Pure SL/TP)", res_fut_pure)

    if spot_3y_path.exists():
        spot_3y = pd.read_parquet(spot_3y_path)

        res_3y_base = run_futures_backtest(
            spot_3y,
            FuturesBacktestConfig(use_volume_gate=False, fixed_lots=1),
        )
        _print_result("NIFTY 3Y 5m (VolGate OFF, 1 Lot, TimeStop+BE)", res_3y_base)

        res_3y_notime = run_futures_backtest(
            spot_3y,
            FuturesBacktestConfig(use_volume_gate=False, use_time_stop=False, fixed_lots=1),
        )
        _print_result("NIFTY 3Y 5m (VolGate OFF, 1 Lot, No TimeStop + BE)", res_3y_notime)

        res_3y_pure = run_futures_backtest(
            spot_3y,
            FuturesBacktestConfig(
                use_volume_gate=False,
                use_time_stop=False,
                use_breakeven_trail=False,
                fixed_lots=1,
            ),
        )
        _print_result("NIFTY 3Y 5m (VolGate OFF, 1 Lot, Pure SL/TP)", res_3y_pure)

        res_3y_close = run_futures_backtest(
            spot_3y,
            FuturesBacktestConfig(
                use_volume_gate=False,
                use_time_stop=False,
                use_breakeven_trail=False,
                entry_fill_mode="close",
                fixed_lots=1,
            ),
        )
        _print_result("NIFTY 3Y 5m (VolGate OFF, 1 Lot, Pure SL/TP, Close Fill)", res_3y_close)

        res_3y_dyn = run_futures_backtest(
            spot_3y,
            FuturesBacktestConfig(
                use_volume_gate=False,
                use_time_stop=False,
                use_breakeven_trail=False,
                fixed_lots=0,
                initial_equity=1_000_000.0,
                risk_per_trade_pct=0.01,
            ),
        )
        _print_result("NIFTY 3Y 5m (VolGate OFF, 1% Risk Sizing, Pure SL/TP)", res_3y_dyn)
        if not res_3y_dyn.trades_df.empty:
            res_3y_dyn.trades_df.to_csv("data/ema10_fib_pivot_futures_3y_trades.csv", index=False)


if __name__ == "__main__":
    main()
