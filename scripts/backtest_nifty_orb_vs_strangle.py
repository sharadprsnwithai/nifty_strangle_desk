"""Backtest NIFTY ORB (directional) vs Strangle (non-directional) using 1 year of Kite 5m data.

Strategy selection is deterministic (no LLM), using the 09:45 opening-range + ADX regime rules:

* DIRECTIONAL day  -> run ORB breakout (30m ORB, TWAP/EMA/ADX/RSI, 100 OTM naked, 50% SL)
* NON_DIRECTIONAL day -> run short strangle at 10:00 AM (ATR strikes, 70% single-leg SL, time exit 15:15)
* CASH_SKIP day     -> stand down

Outputs a day-by-day trade log and side-by-side performance summary for both desks.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kite import get_kite_client
from strategy.backtest import run_backtest_simulation
from scripts.backtest_directional_orb import run_directional_orb_backtest
from strategy.nifty_regime import (
    NiftyRegimeClassifier,
    extract_0945_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.orb_vs_strangle")

NIFTY_TOKEN = 256265  # NIFTY 50 index
IST = __import__("zoneinfo").ZoneInfo("Asia/Kolkata")


def fetch_nifty_5m(kite, start_dt: datetime, end_dt: datetime, chunk_days: int = 60) -> pd.DataFrame:
    """Fetch NIFTY 5-minute candles from Kite in chunks and return a cleaned DataFrame."""
    chunks: List[dict] = []
    cur_start = start_dt
    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)
        try:
            records = kite.historical_data(
                NIFTY_TOKEN,
                cur_start.strftime("%Y-%m-%d"),
                cur_end.strftime("%Y-%m-%d"),
                "5minute",
            )
            if records:
                chunks.extend(records)
        except Exception as e:
            logger.warning("Kite fetch error %s -> %s: %s", cur_start.date(), cur_end.date(), e)
        cur_start = cur_end + timedelta(days=1)

    if not chunks:
        return pd.DataFrame()

    df = pd.DataFrame(chunks)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def classify_day_regime(df_5m: pd.DataFrame, ref_date, now_dt: datetime) -> Dict[str, Any]:
    """Deterministic regime classification for a single day (no LLM)."""
    features = extract_0945_features(df_5m, now_dt=now_dt)
    if not features:
        return {
            "regime": "CASH_SKIP",
            "direction": "NEUTRAL",
            "features": {},
            "rationale": "No 09:15-09:45 candle data",
        }

    range_pct = float(features.get("range_pct", 0.0))
    adx14 = float(features.get("adx14", 20.0))
    ema9_above = bool(features.get("ema9_above_ema21", False))

    if range_pct >= 0.60 and adx14 >= 18.0:
        regime = "DIRECTIONAL"
        direction = "BULLISH" if ema9_above else "BEARISH"
        rationale = f"Range {range_pct:.2f}% >= 0.60% and ADX {adx14:.1f} >= 18"
    else:
        regime = "NON_DIRECTIONAL"
        direction = "NEUTRAL"
        rationale = f"Range {range_pct:.2f}% < 0.60% -> range-bound theta regime"

    return {
        "regime": regime,
        "direction": direction,
        "features": features,
        "rationale": rationale,
    }


def run_combined_backtest(df_5m: pd.DataFrame, lots: int = 10, strategy_max_loss: float = 0.0) -> Dict[str, Any]:
    """Run both desks day-by-day, gated by deterministic regime.

    Returns per-strategy trade logs and summaries, plus a combined day log
    showing which desk was active each day.
    """
    if df_5m.empty:
        return {"error": "No data"}

    df = df_5m.copy()
    if "timestamps" in df.columns:
        df["dt"] = pd.to_datetime(df["timestamps"])
    else:
        df["dt"] = pd.to_datetime(df["date"])
    df["trade_date"] = df["dt"].dt.date

    trade_dates = sorted(df["trade_date"].unique())
    classifier = NiftyRegimeClassifier(api_key="")  # deterministic-only; no LLM key

    orb_trades: List[Dict[str, Any]] = []
    strangle_trades: List[Dict[str, Any]] = []
    day_log: List[Dict[str, Any]] = []

    for t_date in trade_dates:
        day_df = df[df["trade_date"] == t_date].sort_values("dt")
        if day_df.empty:
            continue

        now_dt = datetime.combine(t_date, time(9, 45), tzinfo=IST)
        regime_res = classify_day_regime(day_df, t_date, now_dt)
        regime = regime_res["regime"]
        direction = regime_res["direction"]
        features = regime_res.get("features", {})

        day_entry = {
            "date": str(t_date),
            "regime": regime,
            "direction": direction,
            "range_pct": features.get("range_pct", 0.0),
            "adx14": features.get("adx14", 0.0),
            "ema9_above_ema21": features.get("ema9_above_ema21", False),
            "desk": None,
            "orb_net_pnl": 0.0,
            "strangle_net_pnl": 0.0,
        }

        if regime == "DIRECTIONAL":
            # Run ORB backtest on this single day's bars
            orb_res = run_directional_orb_backtest(
                day_df,
                orb_end_time=time(9, 45),
                entry_cutoff_time=time(13, 30),
                exit_cutoff_time=time(15, 15),
                otm_offset=100,
                hedge_width=0,
                leg_sl_pct=0.50,
                lots=lots,
                min_adx=20.0,
                max_orb_width_pct=0.65,
                use_rsi_filter=True,
                max_loss_rs=strategy_max_loss,
            )
            # The backtest function returns trades for all days in df; we passed one day so at most 1 trade
            if orb_res.get("trades"):
                t = orb_res["trades"][0]
                day_entry["desk"] = "ORB"
                day_entry["orb_net_pnl"] = t.get("net_pnl", 0.0)
                orb_trades.append(t)
            else:
                day_entry["desk"] = "ORB_SKIP"
        elif regime == "NON_DIRECTIONAL":
            # Run strangle backtest on this single day's bars
            str_res = run_backtest_simulation(
                day_df,
                entry_time=time(10, 0),
                lots=lots,
                morning_filter=False,
                use_atr_strikes=True,
                atr_multiplier=1.25,
                leg_sl_pct=0.70,
                strategy_max_loss=strategy_max_loss,
            )
            if str_res.get("trades"):
                t = str_res["trades"][0]
                day_entry["desk"] = "STRANGLE"
                day_entry["strangle_net_pnl"] = t.get("net_pnl", 0.0)
                strangle_trades.append(t)
            else:
                day_entry["desk"] = "STRANGLE_SKIP"
        else:
            day_entry["desk"] = "CASH_SKIP"

        day_log.append(day_entry)

    return {
        "day_log": day_log,
        "orb_trades": orb_trades,
        "strangle_trades": strangle_trades,
    }


def _summary(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not trades:
        return {"trades": 0, "net_pnl": 0.0, "wins": 0, "losses": 0, "win_rate_pct": 0.0, "max_dd": 0.0}
    net_pnls = [float(t.get("net_pnl", 0.0)) for t in trades]
    wins = sum(1 for p in net_pnls if p > 0)
    losses = sum(1 for p in net_pnls if p <= 0)
    cum = np.cumsum(net_pnls)
    peak = np.maximum.accumulate(cum)
    max_dd = float((peak - cum).max()) if len(cum) > 0 else 0.0
    return {
        "trades": len(trades),
        "net_pnl": round(sum(net_pnls), 2),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / len(trades)) * 100.0, 1) if trades else 0.0,
        "max_dd": round(max_dd, 2),
        "avg_per_trade": round(sum(net_pnls) / len(trades), 2) if trades else 0.0,
    }


def main(args=None) -> int:
    parser = argparse.ArgumentParser(description="NIFTY ORB vs Strangle deterministic regime backtest (1 year, Kite data)")
    parser.add_argument("--days", type=int, default=365, help="Number of days back to fetch (default: 365)")
    parser.add_argument("--lots", type=int, default=10, help="Lots per trade (default: 10)")
    parser.add_argument("--max-loss", type=float, default=0.0, dest="strategy_max_loss", help="Strategy total loss exit in Rs across all legs (<= 0 disables, default: 0.0 / No SL)")
    parser.add_argument("--no-max-loss", dest="strategy_max_loss", action="store_const", const=0.0, help="Disable strategy-level portfolio max loss stop loss (default)")
    parser.add_argument("--cache", type=str, default=None, help="Path to cached parquet to skip Kite fetch")
    parser.add_argument("--no-fetch", action="store_true", help="Do not fetch from Kite; use --cache only")
    parsed = parser.parse_args(args)

    df = pd.DataFrame()
    if parsed.cache and Path(parsed.cache).exists():
        df = pd.read_parquet(parsed.cache)
        logger.info("Loaded cached data: %d bars from %s", len(df), parsed.cache)
    elif not parsed.no_fetch:
        kite = get_kite_client(check_market_hours=False, ignore_holidays=True)
        end_dt = datetime.now(IST)
        start_dt = end_dt - timedelta(days=parsed.days)
        df = fetch_nifty_5m(kite, start_dt, end_dt)
        if not df.empty:
            out = Path("data/nifty_5m_1y.parquet")
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out)
            logger.info("Saved %d bars to %s", len(df), out)
    else:
        logger.error("No data source: pass --cache or drop --no-fetch")
        return 1

    if df.empty:
        logger.error("No data available for backtest")
        return 1

    result = run_combined_backtest(df, lots=parsed.lots, strategy_max_loss=parsed.strategy_max_loss)
    if "error" in result:
        logger.error(result["error"])
        return 1

    day_log = result["day_log"]
    orb_trades = result["orb_trades"]
    strangle_trades = result["strangle_trades"]

    orb_summary = _summary(orb_trades)
    str_summary = _summary(strangle_trades)

    # Day counts by regime
    regime_counts: Dict[str, int] = {}
    for d in day_log:
        regime_counts[d["regime"]] = regime_counts.get(d["regime"], 0) + 1

    combined_pnl = round(
        sum(d["orb_net_pnl"] for d in day_log) + sum(d["strangle_net_pnl"] for d in day_log), 2
    )

    print("\n" + "=" * 70)
    print("NIFTY ORB vs STRANGLE — Deterministic Regime Backtest (1 Year)")
    print("=" * 70)
    print(f"Trading days analysed : {len(day_log)}")
    print(f"Regime breakdown      : {regime_counts}")
    print()

    print(f"{'Metric':<28} {'ORB (Directional)':>18} {'Strangle (Non-Dir)':>20}")
    print("-" * 70)
    print(f"{'Trades taken':<28} {orb_summary['trades']:>18} {str_summary['trades']:>20}")
    print(f"{'Net P&L (Rs)':<28} {orb_summary['net_pnl']:>18} {str_summary['net_pnl']:>20}")
    print(f"{'Wins / Losses':<28} {orb_summary['wins']}/{orb_summary['losses']:>16} {str_summary['wins']}/{str_summary['losses']:>18}")
    print(f"{'Win rate %':<28} {orb_summary['win_rate_pct']:>17} {str_summary['win_rate_pct']:>19}")
    print(f"{'Avg per trade (Rs)':<28} {orb_summary['avg_per_trade']:>17} {str_summary['avg_per_trade']:>19}")
    print(f"{'Max drawdown (Rs)':<28} {orb_summary['max_dd']:>17} {str_summary['max_dd']:>19}")
    print("-" * 70)
    print(f"{'Combined net P&L (Rs)':<28} {combined_pnl:>46}")
    print("=" * 70)

    # Show last 10 days
    print("\nLast 10 trading days (regime -> desk -> P&L):")
    print(f"{'Date':<12} {'Regime':<16} {'Desk':<14} {'Range%':<8} {'ADX':<6} {'ORB P&L':>10} {'Strangle P&L':>12}")
    print("-" * 70)
    for d in day_log[-10:]:
        print(
            f"{d['date']:<12} {d['regime']:<16} {str(d['desk'] or '-'):<14} "
            f"{d['range_pct']:<8.2f} {d['adx14']:<6.1f} "
            f"{d['orb_net_pnl']:>10.2f} {d['strangle_net_pnl']:>12.2f}"
        )

    # Save day log
    out_log = Path("data/orb_vs_strangle_daylog.csv")
    out_log.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(day_log).to_csv(out_log, index=False)
    logger.info("Day log saved to %s", out_log)

    return 0


if __name__ == "__main__":
    sys.exit(main())
