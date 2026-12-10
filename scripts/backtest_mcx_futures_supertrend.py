"""Positional / Swing Supertrend Trend-Following Backtester for MCX Mini Futures.

Strategy (#1 - Positional Mini Futures):
- Resample MCX bars to 1H or 4H IST candles and compute Supertrend(10, 3.0)
  on the full history for ATR warmup.
- Hold positions continuously across days/nights (no 23:00 forced square-off):
  - st_dir == +1 -> Long Mini Futures
  - st_dir == -1 -> Short Mini Futures
- Reverse position only when Supertrend flips direction, paying realistic
  1-tick slippage and exact MCX futures charges (CTT, exchange, SEBI, stamp, GST).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.backtest_mcx_supertrend_hourly import (
    MCX_MINI_CONFIGS,
    _normalize_ist_bars,
    fetch_mcx_bars,
)
from scripts.backtest_mcx_us_open_orb import _summarize_orb, compute_futures_charges
from strategy.indicators import compute_supertrend

logger = logging.getLogger("backtest.mcx_futures_supertrend")


@dataclass(frozen=True)
class McxFuturesStConfig:
    """Configuration for positional MCX Mini Futures Supertrend backtest."""

    symbol: str = "GOLDM"
    timeframe: str = "4h"  # "1h" or "4h"
    st_period: int = 10
    st_multiplier: float = 3.0
    lots: int = 2
    months: int = 5


def run_mcx_futures_supertrend(
    bars_df: pd.DataFrame,
    cfg: McxFuturesStConfig,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run positional Supertrend trend-following backtest on MCX mini futures."""
    sym = cfg.symbol.upper()
    spec = MCX_MINI_CONFIGS[sym].spec

    df = _normalize_ist_bars(bars_df)
    if df.empty:
        return pd.DataFrame(), _summarize_orb(pd.DataFrame())

    tf_rule = "4h" if cfg.timeframe.lower() == "4h" else "1h"
    resampled = (
        df.set_index("dt")
        .resample(tf_rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    st_val, st_dir = compute_supertrend(resampled, period=cfg.st_period, multiplier=cfg.st_multiplier)
    resampled["st_val"] = st_val
    resampled["st_dir"] = st_dir

    if cfg.months > 0:
        max_dt = resampled["dt"].max()
        cutoff_dt = (max_dt.normalize() + pd.Timedelta(days=1)) - pd.DateOffset(months=cfg.months)
        eval_df = resampled[resampled["dt"] >= cutoff_dt].copy()
    else:
        eval_df = resampled.copy()

    if eval_df.empty:
        return pd.DataFrame(), _summarize_orb(pd.DataFrame())

    qty = cfg.lots * spec.lot_size
    trades: List[Dict[str, Any]] = []
    pos: Optional[Dict[str, Any]] = None

    for row in eval_df.itertuples(index=False):
        bar_dt: datetime = row.dt.to_pydatetime() if hasattr(row.dt, "to_pydatetime") else row.dt
        price = float(row.close)
        cur_dir = int(row.st_dir)

        if pos is None:
            pos = _open_fut_pos(cur_dir, price, bar_dt, spec.tick_size, spec.lot_size, cfg.lots)
            continue

        if cur_dir != pos["direction"]:
            trades.append(_close_fut_pos(pos, price, bar_dt, spec.tick_size, spec.lot_size, cfg.lots, qty, "ST_FLIP"))
            pos = _open_fut_pos(cur_dir, price, bar_dt, spec.tick_size, spec.lot_size, cfg.lots)

    if pos is not None:
        last_row = eval_df.iloc[-1]
        last_dt = last_row["dt"].to_pydatetime() if hasattr(last_row["dt"], "to_pydatetime") else last_row["dt"]
        trades.append(
            _close_fut_pos(
                pos,
                float(last_row["close"]),
                last_dt,
                spec.tick_size,
                spec.lot_size,
                cfg.lots,
                qty,
                "EOD_MTM",
            )
        )

    trades_df = pd.DataFrame(trades)
    return trades_df, _summarize_orb(trades_df)


def _open_fut_pos(
    direction: int,
    price: float,
    bar_dt: datetime,
    tick_size: float,
    lot_size: int,
    lots: int,
) -> Dict[str, Any]:
    side = "BUY" if direction == 1 else "SELL"
    entry_price = price + tick_size * direction
    entry_fee = compute_futures_charges(side, entry_price, lot_size, lots)
    return {
        "direction": direction,
        "entry_time": bar_dt,
        "entry_price": entry_price,
        "entry_fee": entry_fee,
    }


def _close_fut_pos(
    pos: Dict[str, Any],
    price: float,
    bar_dt: datetime,
    tick_size: float,
    lot_size: int,
    lots: int,
    qty: int,
    reason: str,
) -> Dict[str, Any]:
    exit_side = "SELL" if pos["direction"] == 1 else "BUY"
    exit_price = price - tick_size * pos["direction"]
    exit_fee = compute_futures_charges(exit_side, exit_price, lot_size, lots)
    gross_pnl = round((exit_price - pos["entry_price"]) * pos["direction"] * qty, 2)
    total_costs = round(pos["entry_fee"] + exit_fee, 2)
    return {
        "month": bar_dt.strftime("%Y-%m"),
        "direction": pos["direction"],
        "entry_time": pos["entry_time"],
        "exit_time": bar_dt,
        "entry_price": pos["entry_price"],
        "exit_price": exit_price,
        "gross_pnl": gross_pnl,
        "total_costs": total_costs,
        "net_pnl": round(gross_pnl - total_costs, 2),
        "exit_reason": reason,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest Positional MCX Mini Futures Supertrend")
    parser.add_argument("--symbols", nargs="+", default=["GOLDM", "SILVERM", "CRUDEM"], choices=list(MCX_MINI_CONFIGS))
    parser.add_argument("--timeframes", nargs="+", default=["4h", "1h"], choices=["4h", "1h"])
    parser.add_argument("--months", type=int, default=5)
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument("--period", type=str, default="1y", help="yfinance lookback period (e.g. 1y, 2y)")
    parser.add_argument("--source", choices=["auto", "yf"], default="auto", help="Data source: auto (cache if available) or yf")
    args = parser.parse_args(argv)

    for sym in args.symbols:
        bars = fetch_mcx_bars(sym, period=args.period, force_yf=(args.source == "yf"))
        for tf in args.timeframes:
            cfg = McxFuturesStConfig(symbol=sym, timeframe=tf, lots=args.lots, months=args.months)
            tdf, summary = run_mcx_futures_supertrend(bars, cfg)
            print(f"\n=== MCX {sym} Positional Futures {tf.upper()} Supertrend(10, 3.0) ({args.months}M, {args.lots} lots) ===")
            print(
                f"Trades: {summary['trades']} | Win%: {summary['win_rate_pct']}% | "
                f"Gross: Rs {summary['gross_pnl']:,.2f} | Costs: Rs {summary['total_costs']:,.2f} | "
                f"Net: Rs {summary['net_pnl']:,.2f} | PF: {summary['profit_factor']} | MaxDD: Rs {summary['max_drawdown']:,.2f}"
            )
            if not tdf.empty:
                m_df = tdf.groupby("month", as_index=False)["net_pnl"].agg(["count", "sum"])
                print(m_df.to_string(index=False))
                out_path = ROOT_DIR / "data" / f"backtest_mcx_{sym.lower()}_fut_{tf}_{args.months}m.csv"
                tdf.to_csv(out_path, index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
