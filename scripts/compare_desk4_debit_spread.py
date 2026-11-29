"""Compare Desk 4 Baseline (100 OTM Naked Short) vs Debit Spread (+100 OTM / -200 OTM)."""
import os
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

from scripts.backtest_directional_orb import _compute_metrics, run_directional_orb_backtest
from scripts.compare_directional_credit_spread import calculate_long_option_costs
from strategy.backtest import get_weekly_expiry_for_date
from strategy.costs import calculate_trade_costs
from strategy.directional_orb_desk import compute_adx14, compute_mtf_rsi
from strategy.options_model import black_76_price, compute_fractional_dte


def load_nifty_with_vix(
    nifty_path: Path = ROOT_DIR / "data" / "nifty_5m_3y.parquet",
    vix_path: Path = ROOT_DIR / "data" / "india_vix_3y.parquet",
) -> pd.DataFrame:
    df = pd.read_parquet(nifty_path)
    ts_col = "date" if "date" in df.columns else "timestamps"
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_localize(None)
    df["trade_date"] = df["dt"].dt.date

    if vix_path.exists():
        vdf = pd.read_parquet(vix_path)
        vts = "date" if "date" in vdf.columns else "timestamps"
        vdf["vdate"] = pd.to_datetime(vdf[vts]).dt.tz_localize(None).dt.date if pd.to_datetime(vdf[vts]).dt.tz is not None else pd.to_datetime(vdf[vts]).dt.date
        vmap = dict(zip(vdf["vdate"], vdf["close"].astype(float)))
        df["vix"] = df["trade_date"].map(vmap).ffill().bfill().fillna(13.0)
    else:
        df["vix"] = 13.0
    return df


def run_debit_spread_orb_backtest(
    bars_df: pd.DataFrame,
    orb_end_time: time = time(9, 45),
    entry_cutoff_time: time = time(13, 30),
    exit_cutoff_time: time = time(15, 15),
    buy_otm: int = 100,
    sell_otm: int = 200,
    sl_pct: Optional[float] = 0.50,
    trail_gain_pct: Optional[float] = None,
    target_gain_pct: Optional[float] = 0.75,
    min_adx: float = 20.0,
    max_orb_width_pct: float = 0.65,
    use_rsi_filter: bool = True,
    max_loss_rs: float = 6000.0,
    lots: int = 2,
    lot_size: int = 65,
    slippage: float = 0.50,
    r: float = 0.065,
    expiry_weekday: int = 1,
) -> Dict[str, Any]:
    """Simulate Desk 4 ORB signals using +100 OTM / -200 OTM Debit Spread."""
    df = bars_df.copy()
    df = compute_mtf_rsi(df, now_dt=None)
    df["trade_date"] = df["dt"].dt.date
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["tp"] = (df["high"] + df["low"] + df["close"]) / 3.0
    if "vix" not in df.columns:
        df["vix"] = 13.0
    df["adx14"] = compute_adx14(df)

    qty = lots * lot_size
    trades: List[Dict[str, Any]] = []

    for t_date, day_df in df.groupby("trade_date", sort=True):
        day_df = day_df.sort_values("dt").copy()
        day_df["twap"] = day_df["tp"].expanding().mean()

        orb_bars = day_df[day_df["dt"].dt.time < orb_end_time]
        if orb_bars.empty:
            continue
        orb_high = float(orb_bars["high"].max())
        orb_low = float(orb_bars["low"].min())
        orb_open = float(orb_bars.iloc[0]["open"])
        if max_orb_width_pct > 0 and orb_open > 0:
            if ((orb_high - orb_low) / orb_open) * 100.0 > max_orb_width_pct:
                continue

        target_expiry, _ = get_weekly_expiry_for_date(t_date, expiry_weekday=expiry_weekday)

        in_trade = False
        direction: Optional[str] = None
        opt_type = ""
        buy_strike = 0.0
        sell_strike = 0.0
        entry_dt = None
        buy_entry_px = 0.0
        sell_entry_px = 0.0
        entry_debit = 0.0
        trailed_to_cost = False
        exit_reason = ""
        exit_dt = None
        buy_exit_px = 0.0
        sell_exit_px = 0.0

        post_orb = day_df[day_df["dt"].dt.time >= orb_end_time]
        for _, row in post_orb.iterrows():
            bar_dt = row["dt"].to_pydatetime()
            bar_t = bar_dt.time()
            close = float(row["close"])
            twap = float(row["twap"])
            ema9 = float(row["ema9"])
            ema21 = float(row["ema21"])
            bar_iv = max(float(row["vix"]) / 100.0, 0.05)

            if not in_trade:
                if bar_t > entry_cutoff_time or bar_t >= exit_cutoff_time:
                    break
                if min_adx > 0 and float(row["adx14"]) < min_adx:
                    continue

                if close > orb_high and close > twap and ema9 > ema21:
                    if use_rsi_filter and not (float(row["rsi5"]) > float(row["rsi15"]) and float(row["rsi5"]) > 50.0):
                        continue
                    direction = "BULL"
                    opt_type = "CE"
                elif close < orb_low and close < twap and ema9 < ema21:
                    if use_rsi_filter and not (float(row["rsi5"]) < float(row["rsi15"]) and float(row["rsi5"]) < 50.0):
                        continue
                    direction = "BEAR"
                    opt_type = "PE"
                else:
                    continue

                atm = round(close / 50.0) * 50.0
                if opt_type == "CE":
                    buy_strike = atm + buy_otm
                    sell_strike = atm + sell_otm
                else:
                    buy_strike = atm - buy_otm
                    sell_strike = atm - sell_otm

                dte = compute_fractional_dte(target_expiry, bar_dt)
                buy_entry_px = black_76_price(close, buy_strike, dte, bar_iv, r, opt_type)
                sell_entry_px = black_76_price(close, sell_strike, dte, bar_iv, r, opt_type)
                entry_debit = buy_entry_px - sell_entry_px
                if entry_debit <= 1.0:
                    continue
                entry_dt = bar_dt
                in_trade = True
                continue

            dte = compute_fractional_dte(target_expiry, bar_dt)
            cur_buy_px = black_76_price(close, buy_strike, dte, bar_iv, r, opt_type)
            cur_sell_px = black_76_price(close, sell_strike, dte, bar_iv, r, opt_type)
            cur_spread = cur_buy_px - cur_sell_px
            unrealized = (cur_spread - entry_debit) * qty

            if trail_gain_pct is not None and not trailed_to_cost:
                if cur_spread >= entry_debit * (1.0 + trail_gain_pct):
                    trailed_to_cost = True

            if bar_t >= exit_cutoff_time:
                exit_reason = "EOD_CUTOFF"
            elif max_loss_rs > 0 and unrealized <= -abs(max_loss_rs):
                exit_reason = "MAX_LOSS_CAP"
            elif trailed_to_cost and cur_spread <= entry_debit:
                exit_reason = "COST_TRAIL_SL"
            elif sl_pct is not None and cur_spread <= entry_debit * (1.0 - sl_pct):
                exit_reason = "SPREAD_SL"
            elif target_gain_pct is not None and cur_spread >= entry_debit * (1.0 + target_gain_pct):
                exit_reason = "TARGET_GAIN"

            if exit_reason:
                exit_dt = bar_dt
                buy_exit_px = cur_buy_px
                sell_exit_px = cur_sell_px
                break

        if in_trade and not exit_reason:
            last_row = day_df.iloc[-1]
            exit_dt = last_row["dt"].to_pydatetime()
            dte = compute_fractional_dte(target_expiry, exit_dt)
            last_iv = max(float(last_row["vix"]) / 100.0, 0.05)
            buy_exit_px = black_76_price(float(last_row["close"]), buy_strike, dte, last_iv, r, opt_type)
            sell_exit_px = black_76_price(float(last_row["close"]), sell_strike, dte, last_iv, r, opt_type)
            exit_reason = "SESSION_END"

        if in_trade:
            long_c = calculate_long_option_costs(buy_entry_px, buy_exit_px, qty, slippage_per_share=slippage)
            short_c = calculate_trade_costs(sell_entry_px, sell_exit_px, qty, slippage_per_share=slippage)
            gross_pnl = round(long_c["gross_pnl"] + short_c["gross_pnl"], 2)
            total_costs = round(long_c["statutory_taxes"] + long_c["total_slippage"] + short_c["total_costs"], 2)
            net_pnl = round(gross_pnl - total_costs, 2)

            trades.append({
                "date": str(t_date),
                "direction": direction,
                "opt_type": opt_type,
                "entry_time": entry_dt.strftime("%H:%M"),
                "exit_time": exit_dt.strftime("%H:%M"),
                "entry_debit": round(entry_debit, 2),
                "exit_reason": exit_reason,
                "gross_pnl": gross_pnl,
                "total_costs": total_costs,
                "net_pnl": net_pnl,
            })

    return {"summary": _compute_metrics(trades), "trades": trades}


def main() -> None:
    df = load_nifty_with_vix()
    dmin, dmax = df["trade_date"].min(), df["trade_date"].max()
    print(f"Dataset: {len(df)} 5m bars | {df['trade_date'].nunique()} trading days ({dmin} to {dmax}) | Lots=2 (130 qty)\n")

    common = dict(
        orb_end_time=time(9, 45),
        min_adx=20.0,
        max_orb_width_pct=0.65,
        use_rsi_filter=True,
        max_loss_rs=6000.0,
        lots=2,
        slippage=0.50,
    )

    baseline = run_directional_orb_backtest(
        df,
        otm_offset=100,
        hedge_width=0,
        leg_sl_pct=0.50,
        trail_to_cost_decay_pct=0.30,
        target_decay_pct=0.75,
        use_ema_exit=False,
        **common,
    )

    spread_a = run_debit_spread_orb_backtest(
        df, sl_pct=0.50, trail_gain_pct=None, target_gain_pct=0.75, **common
    )
    spread_b = run_debit_spread_orb_backtest(
        df, sl_pct=0.50, trail_gain_pct=0.30, target_gain_pct=1.00, **common
    )
    spread_c = run_debit_spread_orb_backtest(
        df, sl_pct=None, trail_gain_pct=None, target_gain_pct=None, **common
    )

    variants = [
        ("Baseline: Desk 4 (Sell 100 OTM Naked, 50% SL / 75% Tgt)", baseline),
        ("Spread A: +100/-200 Debit (50% SL / +75% Tgt)", spread_a),
        ("Spread B: +100/-200 Debit (50% SL, 30% Trail, +100% Tgt)", spread_b),
        ("Spread C: +100/-200 Debit (No SL/Tgt, EOD 15:15 + 6k Cap)", spread_c),
    ]

    rows = []
    for name, res in variants:
        s = res["summary"]
        worst = min((t["net_pnl"] for t in res["trades"]), default=0.0)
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
            f"Rs. {worst:+,.0f}",
        ])

    print(tabulate(
        rows,
        headers=["Strategy", "Trades", "Win%", "Gross P&L", "Costs+Slip", "Net P&L", "PF", "Max DD", "Avg/Trade", "Worst"],
        tablefmt="github",
    ))

    # Year-wise Net P&L breakdown
    print("\nYear-wise Net P&L:")
    yr_rows = []
    for name, res in variants:
        tdf = pd.DataFrame(res["trades"])
        tdf["year"] = pd.to_datetime(tdf["date"]).dt.year
        by_yr = tdf.groupby("year")["net_pnl"].sum().to_dict()
        yr_rows.append([
            name,
            f"Rs. {by_yr.get(2023, 0.0):+,.0f}",
            f"Rs. {by_yr.get(2024, 0.0):+,.0f}",
            f"Rs. {by_yr.get(2025, 0.0):+,.0f}",
            f"Rs. {by_yr.get(2026, 0.0):+,.0f}",
        ])
    print(tabulate(yr_rows, headers=["Strategy", "2023", "2024", "2025", "2026"], tablefmt="github"))


if __name__ == "__main__":
    main()
