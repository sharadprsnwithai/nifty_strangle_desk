"""Does the ORB desk hedge the 10:00 strangle? Combined daily / monthly analysis.

Runs both desks with their docker-compose production settings on 3y of 5m NIFTY +
real 5m INDIA VIX, then measures:
  * monthly P&L of strangle alone, ORB alone and both together
  * how much ORB offset the strangle's worst days
  * what different ORB lot sizes do to losing months and drawdown

Usage:
    python scripts/fetch_nifty_vix_5m.py      # once
    python scripts/analyze_strangle_orb_hedge.py [--strangle-lots 2]
"""
import argparse
import os
import sys
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.backtest_directional_orb import run_directional_orb_backtest  # noqa: E402
from strategy.backtest import run_backtest_simulation  # noqa: E402

DATA = Path("data/nifty_vix_5m.parquet")
OUT_DIR = Path("data/orb_research")

# docker-compose.yml production commands
STRANGLE_PROD = dict(entry_time=time(10, 0), exit_cutoff_time=time(15, 15), use_leg_sl=True, leg_sl_pct=0.70,
                     trail_opposite_to_cost=False, roll_untested=True, morning_filter=False,
                     use_atr_strikes=True, atr_multiplier=1.25, strategy_max_loss=0.0, slippage=0.50)
ORB_PROD = dict(orb_end_time=time(9, 45), entry_cutoff_time=time(13, 30), exit_cutoff_time=time(15, 15),
                otm_offset=100, leg_sl_pct=0.50, trail_to_cost_decay_pct=0.30, target_decay_pct=0.75,
                use_ema_exit=False, min_adx=18.0, max_orb_width_pct=0.0, use_rsi_filter=True,
                max_loss_rs=0.0, slippage=0.50, intrabar_exits=True)


def daily(trades: list[dict]) -> pd.Series:
    if not trades:
        return pd.Series(dtype=float)
    t = pd.DataFrame(trades)
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    return t.groupby("date")["net_pnl"].sum()


def stats(pnl: pd.Series) -> dict:
    cum = pnl.cumsum()
    dd = float((cum.cummax().clip(lower=0) - cum).max())
    monthly = pnl.groupby(pnl.index.to_period("M")).sum()
    return {
        "net": round(float(pnl.sum()), 0),
        "max_dd": round(dd, 0),
        "net_to_dd": round(float(pnl.sum()) / dd, 2) if dd > 0 else None,
        "losing_months": int((monthly < 0).sum()),
        "months": int(len(monthly)),
        "worst_month": round(float(monthly.min()), 0),
        "worst_day": round(float(pnl.min()), 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strangle-lots", type=int, default=2)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA)

    s_res = run_backtest_simulation(df, lots=args.strangle_lots, **STRANGLE_PROD)
    strangle = daily(s_res["trades"])
    orb_by_lots = {lots: daily(run_directional_orb_backtest(df, lots=lots, **ORB_PROD)["trades"])
                   for lots in (1, 2, 3, 4)}

    days = pd.DatetimeIndex(sorted(set(strangle.index) | set(orb_by_lots[2].index)))
    S = strangle.reindex(days, fill_value=0.0)
    O = orb_by_lots[2].reindex(days, fill_value=0.0)
    both = S + O

    print(f"Data {df['date'].min()} -> {df['date'].max()} | strangle {args.strangle_lots} lots, ORB 2 lots (production)")
    summary = pd.DataFrame({"strangle": stats(S), "orb": stats(O), "both": stats(both)}).T
    print("\n=== Whole period ===")
    print(summary.to_string())

    monthly = pd.DataFrame({"strangle": S, "orb": O, "both": both}).groupby(days.to_period("M")).sum().round(0)
    monthly.to_csv(OUT_DIR / "monthly_strangle_orb.csv")
    print("\n=== Monthly P&L (Rs) ===")
    print(monthly.to_string())

    # hedge check on the days that hurt the strangle
    traded = S[S != 0]
    worst = traded.nsmallest(max(10, len(traded) // 10))
    o_on_worst = O.reindex(worst.index)
    print(f"\n=== Strangle's worst {len(worst)} days (bottom 10%) ===")
    print(f"strangle lost Rs {worst.sum():,.0f}; ORB on the same days made Rs {o_on_worst.sum():,.0f} "
          f"({(o_on_worst > 0).sum()} wins, {(o_on_worst < 0).sum()} losses, {(o_on_worst == 0).sum()} no trade)")
    print(f"daily P&L correlation strangle vs ORB: {np.corrcoef(S, O)[0, 1]:+.2f}")
    s_month, o_month = monthly["strangle"], monthly["orb"]
    bad = s_month[s_month < 0]
    print(f"strangle losing months: {len(bad)}; ORB P&L in those months: "
          + ", ".join(f"{p}: S {s_month[p]:,.0f} / O {o_month[p]:,.0f}" for p in bad.index))

    # ORB sizing
    rows = []
    for lots, o in [(0, pd.Series(0.0, index=days))] + [(k, v.reindex(days, fill_value=0.0)) for k, v in orb_by_lots.items()]:
        rows.append({"orb_lots": lots, **stats(S + o)})
    print(f"\n=== Strangle {args.strangle_lots} lots + ORB N lots ===")
    print(pd.DataFrame(rows).to_string(index=False))

    trades = pd.DataFrame(s_res["trades"])
    trades.to_csv(OUT_DIR / "strangle_prod_trades.csv", index=False)
    print(f"\nSaved monthly table and strangle trades to {OUT_DIR}")


if __name__ == "__main__":
    main()
