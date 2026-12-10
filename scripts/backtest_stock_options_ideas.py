"""Backtest two F&O Stock Option strategies on cache_5m_3m_fno.parquet:
1. Stock ORB ATM Option Selling (09:20-09:30 ORB + ADX/EMA + single reversal, 15:10 exit)
2. Positional Credit Spreads in Final 10 DTE (Daily EMA(20) trend, 50% TP / 100% SL)
"""
from __future__ import annotations

import argparse
import calendar
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from strategy.costs import calculate_trade_costs
from strategy.indicators import compute_adx14
from strategy.options_model import black_76_price, compute_fractional_dte

logger = logging.getLogger("backtest.stock_options_ideas")
_DEFAULT_FNO_PATH = ROOT_DIR / "data" / "cache_5m_3m_fno.parquet"


@dataclass(frozen=True)
class StockOptionBacktestConfig:
    notional_per_trade: float = 200_000.0
    slippage_pct: float = 0.005  # 0.5% of option premium per leg
    min_slippage: float = 0.10
    min_adx: float = 20.0
    max_stocks: int = 30
    credit_tp_pct: float = 0.50
    credit_sl_mult: float = 2.0  # Exit if spread cost >= 2x entry credit


def resolve_monthly_stock_expiry(d: date) -> date:
    """Last Thursday of the month (rolls to next month if <= 1 day away)."""
    def _last_thursday(y: int, m: int) -> date:
        last_day = calendar.monthrange(y, m)[1]
        cand = date(y, m, last_day)
        while cand.weekday() != 3:
            cand -= timedelta(days=1)
        return cand

    exp = _last_thursday(d.year, d.month)
    if (exp - d).days <= 1:
        nm = d.month + 1 if d.month < 12 else 1
        ny = d.year if d.month < 12 else d.year + 1
        exp = _last_thursday(ny, nm)
    return exp


def _strike_step_for_price(price: float) -> float:
    if price < 200:
        return 5.0
    if price < 500:
        return 10.0
    if price < 1500:
        return 20.0
    if price < 3000:
        return 50.0
    return 100.0


def _round_strike(price: float, step: float) -> float:
    return float(round(price / step) * step)


def _select_liquid_universe(df: pd.DataFrame, max_stocks: int) -> List[str]:
    df = df.copy()
    df["turnover"] = df["close"].astype(float) * df["volume"].astype(float)
    ranked = df.groupby("symbol")["turnover"].sum().sort_values(ascending=False)
    return list(ranked.head(max_stocks).index)


def _summarize_trades(tdf: pd.DataFrame) -> Dict[str, Any]:
    if tdf.empty:
        return {"trades": 0, "win_rate_pct": 0.0, "gross_pnl": 0.0, "costs": 0.0, "net_pnl": 0.0, "pf": 0.0, "max_dd": 0.0}
    net = tdf["net_pnl"].astype(float)
    wins = int((net > 0).sum())
    gw = float(net[net > 0].sum())
    gl = abs(float(net[net < 0].sum()))
    eq = net.cumsum()
    dd = float((eq - eq.cummax()).min())
    return {
        "trades": len(tdf),
        "win_rate_pct": round(100.0 * wins / len(tdf), 2),
        "gross_pnl": round(float(tdf["gross_pnl"].sum()), 2),
        "costs": round(float(tdf["total_costs"].sum()), 2),
        "net_pnl": round(float(net.sum()), 2),
        "pf": round(gw / gl, 2) if gl > 0 else float("inf"),
        "max_dd": round(dd, 2),
    }


def run_stock_orb_option_selling(
    bars_df: pd.DataFrame,
    cfg: StockOptionBacktestConfig = StockOptionBacktestConfig(),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Idea #1: 09:20-09:30 ORB + ADX/EMA + Single Reversal ATM Option Selling on F&O stocks."""
    df = bars_df.copy()
    df["dt"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    syms = _select_liquid_universe(df, cfg.max_stocks)
    df = df[df["symbol"].isin(syms)].sort_values(["symbol", "dt"]).reset_index(drop=True)

    trades: List[Dict[str, Any]] = []
    for sym, sdf in df.groupby("symbol", sort=True):
        sdf = sdf.sort_values("dt").reset_index(drop=True)
        sdf["ema9"] = sdf["close"].ewm(span=9, adjust=False).mean()
        sdf["ema21"] = sdf["close"].ewm(span=21, adjust=False).mean()
        sdf["adx14"] = compute_adx14(sdf)
        sdf["trade_date"] = sdf["dt"].dt.date

        # Daily 20d realized volatility from daily closes
        daily_c = sdf.groupby("trade_date")["close"].last()
        daily_hv = (np.log(daily_c / daily_c.shift(1)).rolling(20, min_periods=5).std() * np.sqrt(252.0)).shift(1).clip(0.18, 0.70).fillna(0.30)

        for t_date, day_df in sdf.groupby("trade_date", sort=True):
            day_df = day_df.sort_values("dt")
            or_df = day_df[(day_df["dt"].dt.time >= time(9, 20)) & (day_df["dt"].dt.time < time(9, 30))]
            if len(or_df) < 2:
                continue
            r_high = float(or_df["high"].max())
            r_low = float(or_df["low"].min())
            if r_high <= r_low:
                continue

            iv = float(daily_hv.get(t_date, 0.30))
            expiry = resolve_monthly_stock_expiry(t_date)
            step = _strike_step_for_price(float(or_df["close"].iloc[-1]))

            in_trade = False
            trades_today = 0
            opt_type = ""
            strike = 0.0
            entry_px = 0.0
            entry_dt: Optional[datetime] = None
            qty = 0
            day_closed = False

            for row in day_df[day_df["dt"].dt.time >= time(9, 30)].itertuples(index=False):
                bar_dt: datetime = row.dt.to_pydatetime() if hasattr(row.dt, "to_pydatetime") else row.dt
                bar_t = bar_dt.time()
                c_px = float(row.close)
                h_px = float(row.high)
                l_px = float(row.low)

                if day_closed:
                    break

                if not in_trade:
                    if trades_today > 0 or bar_t >= time(14, 45):
                        continue
                    if float(row.adx14) < cfg.min_adx:
                        continue
                    if c_px > r_high and float(row.ema9) > float(row.ema21):
                        opt_type = "PE"
                    elif c_px < r_low and float(row.ema9) < float(row.ema21):
                        opt_type = "CE"
                    else:
                        continue

                    strike = _round_strike(c_px, step)
                    dte = compute_fractional_dte(expiry, bar_dt)
                    entry_px = black_76_price(c_px, strike, dte, iv, 0.065, opt_type)
                    qty = max(1, int(round(cfg.notional_per_trade / c_px)))
                    entry_dt = bar_dt
                    in_trade = True
                    trades_today = 1
                    continue

                dte = compute_fractional_dte(expiry, bar_dt)
                exit_reason = ""
                exit_spot = c_px
                if bar_t >= time(15, 10):
                    exit_reason = "EOD"
                elif opt_type == "PE" and l_px <= r_low:
                    exit_reason = "SPOT_SL"
                    exit_spot = r_low
                elif opt_type == "CE" and h_px >= r_high:
                    exit_reason = "SPOT_SL"
                    exit_spot = r_high

                if not exit_reason:
                    continue

                exit_px = black_76_price(exit_spot, strike, dte, iv, 0.065, opt_type)
                slip = max(cfg.min_slippage, cfg.slippage_pct * entry_px)
                costs = calculate_trade_costs(entry_px, exit_px, qty, slippage_per_share=slip)
                trades.append({
                    "symbol": sym,
                    "trade_date": t_date,
                    "opt_type": opt_type,
                    "strike": strike,
                    "entry_time": entry_dt,
                    "exit_time": bar_dt,
                    "entry_px": entry_px,
                    "exit_px": exit_px,
                    "qty": qty,
                    "gross_pnl": costs["gross_pnl"],
                    "total_costs": costs["total_costs"],
                    "net_pnl": costs["net_pnl"],
                    "exit_reason": exit_reason,
                })
                in_trade = False

                if exit_reason == "SPOT_SL" and trades_today == 1 and bar_t < time(14, 45):
                    opt_type = "CE" if opt_type == "PE" else "PE"
                    strike = _round_strike(exit_spot, step)
                    entry_px = black_76_price(exit_spot, strike, dte, iv, 0.065, opt_type)
                    qty = max(1, int(round(cfg.notional_per_trade / exit_spot)))
                    entry_dt = bar_dt
                    in_trade = True
                    trades_today = 2
                else:
                    day_closed = True

    tdf = pd.DataFrame(trades)
    if not tdf.empty:
        tdf = tdf.sort_values(["trade_date", "entry_time"]).reset_index(drop=True)
    return tdf, _summarize_trades(tdf)


def run_positional_stock_credit_spreads(
    bars_df: pd.DataFrame,
    cfg: StockOptionBacktestConfig = StockOptionBacktestConfig(),
    months: int = 0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Idea #2: Positional Bull Put / Bear Call Credit Spreads in final 10 DTE."""
    df = bars_df.copy()
    df["dt"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["trade_date"] = df["dt"].dt.date
    syms = _select_liquid_universe(df, cfg.max_stocks)
    df = df[df["symbol"].isin(syms)]

    cutoff_date: Optional[date] = None
    if months > 0 and not df.empty:
        max_dt = df["dt"].max()
        cutoff_date = ((max_dt.normalize() + pd.Timedelta(days=1)) - pd.DateOffset(months=months)).date()

    daily = (
        df.groupby(["symbol", "trade_date"], as_index=False)
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        .sort_values(["symbol", "trade_date"])
    )

    trades: List[Dict[str, Any]] = []
    for sym, sdf in daily.groupby("symbol", sort=True):
        sdf = sdf.sort_values("trade_date").reset_index(drop=True)
        sdf["ema20"] = sdf["close"].ewm(span=20, adjust=False).mean()
        sdf["hv20"] = (np.log(sdf["close"] / sdf["close"].shift(1)).rolling(20, min_periods=5).std() * np.sqrt(252.0)).clip(0.18, 0.70).fillna(0.30)

        pos: Optional[Dict[str, Any]] = None
        for idx, row in sdf.iterrows():
            if int(idx) < 20:
                continue
            t_date: date = row["trade_date"]
            spot = float(row["close"])
            iv = float(row["hv20"])
            ema20 = float(row["ema20"])
            prev_ema20 = float(sdf.loc[int(idx) - 1, "ema20"])

            if pos is not None:
                expiry = pos["expiry"]
                dte = max(1e-3, float((expiry - t_date).days))
                short_cur = black_76_price(spot, pos["short_k"], dte, iv, 0.065, pos["opt_type"])
                long_cur = black_76_price(spot, pos["long_k"], dte, iv, 0.065, pos["opt_type"])
                spread_cur = max(0.05, short_cur - long_cur)

                reason = ""
                if t_date >= expiry or (expiry - t_date).days <= 1:
                    reason = "EXPIRY"
                elif spread_cur <= pos["credit"] * (1.0 - cfg.credit_tp_pct):
                    reason = "TP_50"
                elif spread_cur >= pos["credit"] * cfg.credit_sl_mult:
                    reason = "SL_100"

                if reason:
                    slip = max(cfg.min_slippage, cfg.slippage_pct * pos["credit"]) * 2.0
                    c_short = calculate_trade_costs(pos["short_ent"], short_cur, pos["qty"], slippage_per_share=slip * 0.5)
                    c_long = calculate_trade_costs(long_cur, pos["long_ent"], pos["qty"], slippage_per_share=slip * 0.5)
                    gross = round(c_short["gross_pnl"] + c_long["gross_pnl"], 2)
                    costs = round(c_short["total_costs"] + c_long["total_costs"], 2)
                    trades.append({
                        "symbol": sym,
                        "trade_date": pos["entry_date"],
                        "exit_date": t_date,
                        "opt_type": pos["opt_type"],
                        "credit": pos["credit"],
                        "exit_spread": round(spread_cur, 2),
                        "qty": pos["qty"],
                        "gross_pnl": gross,
                        "total_costs": costs,
                        "net_pnl": round(gross - costs, 2),
                        "exit_reason": reason,
                    })
                    pos = None
                continue

            expiry = resolve_monthly_stock_expiry(t_date)
            cal_dte = (expiry - t_date).days
            if cutoff_date is not None and t_date < cutoff_date:
                continue
            if not (4 <= cal_dte <= 10):
                continue

            step = _strike_step_for_price(spot)
            if spot > ema20 and ema20 > prev_ema20:
                opt_type = "PE"
                short_k = _round_strike(spot * 0.99, step)
                long_k = _round_strike(spot * 0.96, step)
                if long_k >= short_k:
                    long_k = short_k - step
            elif spot < ema20 and ema20 < prev_ema20:
                opt_type = "CE"
                short_k = _round_strike(spot * 1.01, step)
                long_k = _round_strike(spot * 1.04, step)
                if long_k <= short_k:
                    long_k = short_k + step
            else:
                continue

            short_ent = black_76_price(spot, short_k, float(cal_dte), iv, 0.065, opt_type)
            long_ent = black_76_price(spot, long_k, float(cal_dte), iv, 0.065, opt_type)
            credit = round(short_ent - long_ent, 2)
            if credit <= 0.50:
                continue

            pos = {
                "entry_date": t_date,
                "expiry": expiry,
                "opt_type": opt_type,
                "short_k": short_k,
                "long_k": long_k,
                "short_ent": short_ent,
                "long_ent": long_ent,
                "credit": credit,
                "qty": max(1, int(round(cfg.notional_per_trade / spot))),
            }

    tdf = pd.DataFrame(trades)
    if not tdf.empty:
        tdf = tdf.sort_values("trade_date").reset_index(drop=True)
    return tdf, _summarize_trades(tdf)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Test F&O Stock Option Ideas")
    parser.add_argument("--data", type=Path, default=_DEFAULT_FNO_PATH)
    parser.add_argument("--max-stocks", type=int, default=30)
    parser.add_argument("--months", type=int, default=0)
    parser.add_argument("--idea", choices=["all", "orb", "credit_spreads"], default="all")
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.data)
    cfg = StockOptionBacktestConfig(max_stocks=args.max_stocks)

    if args.idea in ("all", "orb"):
        orb_df, orb_sum = run_stock_orb_option_selling(df, cfg)
        print(f"\n=== Idea #1: Stock ORB ATM Option Selling (Top {cfg.max_stocks} Stocks) ===")
        print(orb_sum)
        if not orb_df.empty:
            orb_df.to_csv(ROOT_DIR / "data" / "backtest_stock_orb_opt_selling_3m.csv", index=False)

    if args.idea in ("all", "credit_spreads"):
        cs_df, cs_sum = run_positional_stock_credit_spreads(df, cfg, months=args.months)
        label = f"{args.months}M" if args.months > 0 else "FULL"
        print(f"\n=== Idea #2: Positional Stock Credit Spreads Final 10 DTE (Top {cfg.max_stocks} Stocks, {label}) ===")
        print(cs_sum)
        if not cs_df.empty:
            cs_df["month"] = pd.to_datetime(cs_df["trade_date"]).dt.to_period("M").astype(str)
            print(cs_df.groupby("month")["net_pnl"].agg(["count", "sum"]).to_string())
            cs_df.to_csv(ROOT_DIR / "data" / f"backtest_stock_credit_spreads_top{cfg.max_stocks}_{label.lower()}.csv", index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
