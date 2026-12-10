"""Backtest runner for STRAT_1015_1H_ROOF_FLOOR_REV_V1 over the last 1 month."""

from __future__ import annotations

import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from strategy.roof_floor_reversal import (  # noqa: E402
    BacktestSummary,
    Candle,
    RoofFloorConfig,
    run_backtest,
)

INDEX_TOKENS: dict[str, int] = {
    "NIFTY": 256265,
    "SENSEX": 265,
    "BANKNIFTY": 260105,
}

DEFAULT_CACHE_PATH = Path("data/cache_5m_roof_floor_1m.parquet")
DEFAULT_TRADES_CSV = Path("data/roof_floor_1m_trades.csv")


class HistoricalDataFeed(Protocol):
    """Protocol for historical candle provider."""

    def historical_data(
        self,
        instrument_token: int,
        from_date: str,
        to_date: str,
        interval: str,
    ) -> list[dict[str, Any]]:
        ...


def fetch_or_load_bars(
    cache_path: Path = DEFAULT_CACHE_PATH,
    days_back: int = 31,
    refresh: bool = False,
    feed: HistoricalDataFeed | None = None,
) -> pd.DataFrame:
    """Load cached 5m bars or fetch from Kite if missing/refresh requested."""
    if cache_path.exists() and not refresh:
        return pd.read_parquet(cache_path)

    client = feed
    if client is None:
        from kite import get_kite_client

        client = get_kite_client()

    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=days_back)
    frames: list[pd.DataFrame] = []
    for symbol, token in INDEX_TOKENS.items():
        records = client.historical_data(
            token,
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
            "5minute",
        )
        df = pd.DataFrame(records)
        df["symbol"] = symbol
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(cache_path, index=False)
    return combined


def dataframe_to_bars_by_day(df: pd.DataFrame, symbol: str) -> dict[date, list[Candle]]:
    """Convert a DataFrame slice for one symbol into date-keyed Candle lists."""
    sub = df[df["symbol"] == symbol].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date")

    bars_by_day: dict[date, list[Candle]] = {}
    for row in sub.itertuples(index=False):
        ts = row.date.to_pydatetime()
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)
        day = ts.date()
        candle = Candle(
            timestamp=ts,
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=float(getattr(row, "volume", 0.0) or 0.0),
        )
        bars_by_day.setdefault(day, []).append(candle)
    return bars_by_day


def format_summary_table(summaries: list[BacktestSummary]) -> str:
    """Format multi-index backtest summaries as a readable table."""
    header = (
        f"{'Symbol':<10} {'Days':>4} {'Abort':>5} {'Trades':>6} "
        f"{'Wins':>4} {'Loss':>4} {'EOD':>4} {'Win%':>6} "
        f"{'PnL(pts)':>10} {'TotalR':>8} {'AvgR':>7} {'PF':>6} {'MaxDD(pts)':>11}"
    )
    lines = [header, "-" * len(header)]
    for s in summaries:
        pf_str = f"{s.profit_factor:.2f}" if s.profit_factor != float("inf") else "INF"
        lines.append(
            f"{s.symbol:<10} {s.trading_days:>4} {s.aborted_days:>5} {s.total_trades:>6} "
            f"{s.wins:>4} {s.losses:>4} {s.eod_exits:>4} {s.win_rate_pct:>5.1f}% "
            f"{s.total_pnl_points:>10.2f} {s.total_r:>8.2f} {s.avg_r:>7.2f} {pf_str:>6} "
            f"{s.max_drawdown_points:>11.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    refresh = "--refresh" in sys.argv
    rolling = "--rolling" in sys.argv
    df = fetch_or_load_bars(refresh=refresh)
    cfg = RoofFloorConfig(rolling_anchor=rolling)
    out_csv = (
        Path("data/roof_floor_1m_rolling_trades.csv")
        if rolling
        else DEFAULT_TRADES_CSV
    )

    summaries: list[BacktestSummary] = []
    all_trade_rows: list[dict[str, Any]] = []

    for symbol in ("NIFTY", "SENSEX", "BANKNIFTY"):
        bars_by_day = dataframe_to_bars_by_day(df, symbol)
        summary = run_backtest(symbol, bars_by_day, cfg)
        summaries.append(summary)
        for t in summary.trades:
            all_trade_rows.append(
                {
                    "symbol": t.symbol,
                    "session_date": t.session_date.isoformat(),
                    "side": t.side,
                    "zone": t.zone,
                    "signal_time": t.signal_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "entry_price": round(t.entry_price, 2),
                    "sl": round(t.sl, 2),
                    "target": round(t.target, 2),
                    "exit_price": round(t.exit_price, 2),
                    "exit_reason": t.exit_reason,
                    "risk_points": round(t.risk_points, 2),
                    "pnl_points": round(t.pnl_points, 2),
                    "r_multiple": round(t.r_multiple, 2),
                }
            )

    if summaries and summaries[0].start_date and summaries[0].end_date:
        print(
            f"Backtest Window: {summaries[0].start_date} to {summaries[0].end_date} "
            f"(RR={cfg.rr_ratio}, SL_BUF={cfg.sl_buffer_points}, "
            f"BODY>={cfg.min_signal_body_ratio:.0%}, DOJI<={cfg.doji_max_body_ratio:.0%})"
        )
    print(format_summary_table(summaries))

    trades_df = pd.DataFrame(all_trade_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    trades_df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(trades_df)} trades to {out_csv}")

    if not trades_df.empty:
        print("\nTrade Log:")
        print(trades_df.to_string(index=False))


if __name__ == "__main__":
    main()
