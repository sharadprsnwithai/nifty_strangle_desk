"""Backtest Prahaar-style NIFTY Option Buying (Triple EMA 5/15/50 + MACD + ADX + VIX Strike)."""
import sys
from datetime import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.backtest_directional_orb import _compute_metrics
from scripts.compare_desk4_debit_spread import load_nifty_with_vix
from scripts.compare_directional_credit_spread import calculate_long_option_costs
from strategy.backtest import get_weekly_expiry_for_date
from strategy.directional_orb_desk import compute_adx14
from strategy.options_model import black_76_price, compute_fractional_dte


def prepare_bars(df_5m: pd.DataFrame, tf: str = "5min") -> pd.DataFrame:
    df = df_5m.copy().sort_values("dt")
    if tf != "5min":
        df = (
            df.set_index("dt")
            .resample(tf)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "vix": "last"})
            .dropna()
            .reset_index()
        )
    df["trade_date"] = df["dt"].dt.date
    df["ema5"] = df["close"].ewm(span=5, adjust=False).mean()
    df["ema15"] = df["close"].ewm(span=15, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["adx14"] = compute_adx14(df)
    df["adx_prev"] = df["adx14"].shift(1).fillna(0.0)
    return df


def select_vix_strike(spot: float, opt_type: str, vix: float) -> float:
    atm = round(spot / 50.0) * 50.0
    if vix < 12.0:
        offset = -100.0  # ITM
    elif vix <= 15.0:
        offset = 0.0     # ATM
    else:
        offset = 100.0   # OTM
    return atm + offset if opt_type == "CE" else atm - offset


def run_prahaar_backtest(
    df_5m: pd.DataFrame,
    tf: str = "5min",
    sl_pct: float = 0.30,
    target_pct: float = 0.60,
    scaled_targets: bool = False,
    min_adx: float = 20.0,
    max_trades_per_day: int = 2,
    lots: int = 2,
    lot_size: int = 65,
    slippage: float = 0.50,
    r: float = 0.065,
    expiry_weekday: int = 1,
) -> Dict[str, Any]:
    df = prepare_bars(df_5m, tf=tf)
    qty_per_lot = lot_size
    total_qty = lots * qty_per_lot
    trades: List[Dict[str, Any]] = []

    for t_date, day_df in df.groupby("trade_date", sort=True):
        day_df = day_df.sort_values("dt")
        target_expiry, _ = get_weekly_expiry_for_date(t_date, expiry_weekday=expiry_weekday)

        in_trade = False
        trades_today = 0
        opt_type = ""
        strike = 0.0
        entry_px = 0.0
        entry_dt = None
        rem_qty = 0
        t1_hit = False
        t2_hit = False
        partial_gross = 0.0
        partial_costs = 0.0
        last_exit_px = 0.0
        exit_reason = ""
        exit_dt = None

        for _, row in day_df.iterrows():
            bar_dt = row["dt"].to_pydatetime()
            bar_t = bar_dt.time()
            close = float(row["close"])
            bar_iv = max(float(row["vix"]) / 100.0, 0.05)
            vix_val = float(row["vix"])

            if not in_trade:
                if trades_today >= max_trades_per_day:
                    break
                if bar_t < time(9, 30) or bar_t > time(14, 30):
                    continue

                adx_ok = float(row["adx14"]) >= min_adx and float(row["adx14"]) > float(row["adx_prev"])
                if not adx_ok:
                    continue

                bull = (
                    close > float(row["ema5"]) > float(row["ema15"]) > float(row["ema50"])
                    and float(row["macd"]) > float(row["macd_sig"])
                )
                bear = (
                    close < float(row["ema5"]) < float(row["ema15"]) < float(row["ema50"])
                    and float(row["macd"]) < float(row["macd_sig"])
                )
                if not (bull or bear):
                    continue

                opt_type = "CE" if bull else "PE"
                strike = select_vix_strike(close, opt_type, vix_val)
                dte = compute_fractional_dte(target_expiry, bar_dt)
                entry_px = black_76_price(close, strike, dte, bar_iv, r, opt_type)
                if entry_px <= 5.0:
                    continue

                entry_dt = bar_dt
                rem_qty = total_qty
                t1_hit = False
                t2_hit = False
                partial_gross = 0.0
                partial_costs = 0.0
                exit_reason = ""
                in_trade = True
                trades_today += 1
                continue

            dte = compute_fractional_dte(target_expiry, bar_dt)
            cur_px = black_76_price(close, strike, dte, bar_iv, r, opt_type)

            if bar_t >= time(15, 10):
                exit_reason = "EOD_1510"
                last_exit_px = cur_px
                exit_dt = bar_dt
            elif cur_px <= entry_px * (1.0 - sl_pct):
                exit_reason = "SL"
                last_exit_px = cur_px
                exit_dt = bar_dt
            elif scaled_targets:
                # 3-stage scale out: 1/3 at +25%, 1/3 at +50%, final 1/3 at +100%
                chunk = max(qty_per_lot, total_qty // 3)
                if not t1_hit and cur_px >= entry_px * 1.25 and rem_qty > chunk:
                    c = calculate_long_option_costs(entry_px, cur_px, chunk, slippage_per_share=slippage)
                    partial_gross += c["gross_pnl"]
                    partial_costs += c["statutory_taxes"] + c["total_slippage"]
                    rem_qty -= chunk
                    t1_hit = True
                if not t2_hit and cur_px >= entry_px * 1.50 and rem_qty > chunk:
                    c = calculate_long_option_costs(entry_px, cur_px, chunk, slippage_per_share=slippage)
                    partial_gross += c["gross_pnl"]
                    partial_costs += c["statutory_taxes"] + c["total_slippage"]
                    rem_qty -= chunk
                    t2_hit = True
                if cur_px >= entry_px * 2.00:
                    exit_reason = "T3_100%"
                    last_exit_px = cur_px
                    exit_dt = bar_dt
            elif cur_px >= entry_px * (1.0 + target_pct):
                exit_reason = "TARGET"
                last_exit_px = cur_px
                exit_dt = bar_dt

            if exit_reason:
                if rem_qty > 0:
                    c = calculate_long_option_costs(entry_px, last_exit_px, rem_qty, slippage_per_share=slippage)
                    partial_gross += c["gross_pnl"]
                    partial_costs += c["statutory_taxes"] + c["total_slippage"]
                gross_pnl = round(partial_gross, 2)
                total_costs = round(partial_costs, 2)
                net_pnl = round(gross_pnl - total_costs, 2)
                trades.append({
                    "date": str(t_date),
                    "opt_type": opt_type,
                    "exit_reason": exit_reason,
                    "gross_pnl": gross_pnl,
                    "total_costs": total_costs,
                    "net_pnl": net_pnl,
                })
                in_trade = False

        if in_trade and rem_qty > 0:
            last_row = day_df.iloc[-1]
            dte = compute_fractional_dte(target_expiry, last_row["dt"].to_pydatetime())
            cur_px = black_76_price(float(last_row["close"]), strike, dte, max(float(last_row["vix"]) / 100.0, 0.05), r, opt_type)
            c = calculate_long_option_costs(entry_px, cur_px, rem_qty, slippage_per_share=slippage)
            gross_pnl = round(partial_gross + c["gross_pnl"], 2)
            total_costs = round(partial_costs + c["statutory_taxes"] + c["total_slippage"], 2)
            trades.append({
                "date": str(t_date),
                "opt_type": opt_type,
                "exit_reason": "SESSION_END",
                "gross_pnl": gross_pnl,
                "total_costs": total_costs,
                "net_pnl": round(gross_pnl - total_costs, 2),
            })

    return {"summary": _compute_metrics(trades), "trades": trades}


def main() -> None:
    df = load_nifty_with_vix()
    print(f"Dataset: {len(df)} 5m bars | {df['trade_date'].nunique()} trading days ({df['trade_date'].min()} to {df['trade_date'].max()})\n")

    configs = [
        ("5m | Triple EMA + MACD + ADX | 2 Lots (30% SL / 60% Tgt)", dict(tf="5min", lots=2, sl_pct=0.30, target_pct=0.60, scaled_targets=False)),
        ("5m | Triple EMA + MACD + ADX | 6 Lots Scaled (T1 +25%, T2 +50%, T3 +100%)", dict(tf="5min", lots=6, sl_pct=0.30, target_pct=1.00, scaled_targets=True)),
        ("15m | Triple EMA + MACD + ADX | 2 Lots (30% SL / 60% Tgt)", dict(tf="15min", lots=2, sl_pct=0.30, target_pct=0.60, scaled_targets=False)),
        ("15m | Triple EMA + MACD + ADX | 6 Lots Scaled (T1 +25%, T2 +50%, T3 +100%)", dict(tf="15min", lots=6, sl_pct=0.30, target_pct=1.00, scaled_targets=True)),
    ]

    rows = []
    for name, kw in configs:
        res = run_prahaar_backtest(df, **kw)
        s = res["summary"]
        rows.append([
            name,
            s["trades"],
            f"{s['win_rate_pct']:.1f}%",
            f"Rs. {s['gross_pnl']:+,.0f}",
            f"Rs. {s['total_costs']:,.0f}",
            f"Rs. {s['net_pnl']:+,.0f}",
            s["profit_factor"],
            f"Rs. {s['max_drawdown']:,.0f}",
            f"Rs. {s['avg_net_per_trade']:+,.0f}",
        ])

    print(tabulate(
        rows,
        headers=["Variant", "Trades", "Win%", "Gross P&L", "Costs+Slip", "Net P&L", "PF", "Max DD", "Avg/Trade"],
        tablefmt="github",
    ))


if __name__ == "__main__":
    main()
