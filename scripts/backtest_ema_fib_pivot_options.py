"""Backtest runner for 10-lot Nifty & Sensex Options (EMA10_FIB_PIVOT_OPT_V1)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from strategy.ema_fib_pivot_options import OptionsBacktestConfig, run_options_backtest  # noqa: E402


def _print_opt_summary(title: str, res: dict) -> None:
    m = res["summary_metrics"]
    print(f"\n=== {title} ===")
    print(
        f"Trades: {m['total_trades']} | WinRate: {m['win_rate_pct']}% | "
        f"PF: {m['profit_factor']} | Exp: {m['expectancy_r']}R (Rs {m['expectancy_inr']:,.0f})"
    )
    print(
        f"Net PnL: Rs {m['net_profit_inr']:,.0f} ({m['net_return_pct']}%) | "
        f"CAGR: {m['cagr_pct']}% | MaxDD: {m['max_drawdown_pct']}% | Sharpe: {m['sharpe_ratio']}"
    )
    if m["by_exit_reason"]:
        print("By Exit Reason:", m["by_exit_reason"])


def main() -> None:
    nifty_path = Path("data/nifty_vix_5m.parquet")
    if nifty_path.exists():
        nifty_df = pd.read_parquet(nifty_path)
        for label, cfg in [
            (
                "NIFTY Options 10 Lots (750 qty) | 3Y | Exact Spec (TimeStop+BE)",
                OptionsBacktestConfig(
                    lot_size=75,
                    fixed_lots=10,
                    strike_step=50,
                    expiry_weekday=3,
                ),
            ),
            (
                "NIFTY Options 10 Lots (750 qty) | 3Y | Pure SL/TP (No TimeStop/BE)",
                OptionsBacktestConfig(
                    lot_size=75,
                    fixed_lots=10,
                    strike_step=50,
                    expiry_weekday=3,
                    use_time_stop=False,
                    use_breakeven_trail=False,
                ),
            ),
            (
                "NIFTY Options 10 Lots (750 qty) | 3Y | 1.0*ATR SL + 09:30-13:00 (No TimeStop/BE)",
                OptionsBacktestConfig(
                    lot_size=75,
                    fixed_lots=10,
                    strike_step=50,
                    expiry_weekday=3,
                    spot_sl_atr_buffer=1.0,
                    signal_end="13:00",
                    use_time_stop=False,
                    use_breakeven_trail=False,
                ),
            ),
        ]:
            _print_opt_summary(label, run_options_backtest(nifty_df, cfg))

    s25_path = Path("data/sensex_5m_2025.parquet")
    s1y_path = Path("data/sensex_5m_1y.parquet")
    frames = [pd.read_parquet(p) for p in (s25_path, s1y_path) if p.exists()]
    if frames:
        sensex_df = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["date"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        for label, cfg in [
            (
                "SENSEX Options 10 Lots (200 qty) | 2Y | Exact Spec (TimeStop+BE)",
                OptionsBacktestConfig(
                    lot_size=20,
                    fixed_lots=10,
                    strike_step=100,
                    expiry_weekday=4,
                ),
            ),
            (
                "SENSEX Options 10 Lots (200 qty) | 2Y | Pure SL/TP (No TimeStop/BE)",
                OptionsBacktestConfig(
                    lot_size=20,
                    fixed_lots=10,
                    strike_step=100,
                    expiry_weekday=4,
                    use_time_stop=False,
                    use_breakeven_trail=False,
                ),
            ),
            (
                "SENSEX Options 10 Lots (200 qty) | 2Y | 1.0*ATR SL + 09:30-13:00 (No TimeStop/BE)",
                OptionsBacktestConfig(
                    lot_size=20,
                    fixed_lots=10,
                    strike_step=100,
                    expiry_weekday=4,
                    spot_sl_atr_buffer=1.0,
                    signal_end="13:00",
                    use_time_stop=False,
                    use_breakeven_trail=False,
                ),
            ),
        ]:
            _print_opt_summary(label, run_options_backtest(sensex_df, cfg))


if __name__ == "__main__":
    main()
