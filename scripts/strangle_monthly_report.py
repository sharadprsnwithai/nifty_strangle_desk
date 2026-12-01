"""Month-by-month backtest of the production 10:00 strangle with real intraday India VIX.

Compares the old model (day-open VIX held all day) with per-bar VIX repricing.

Usage:
    python scripts/fetch_nifty_vix_5m.py     # once
    python scripts/strangle_monthly_report.py [--months 12] [--lots 2]
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.analyze_strangle_orb_hedge import STRANGLE_PROD  # noqa: E402
from strategy.backtest import run_backtest_simulation  # noqa: E402

DATA = Path("data/nifty_vix_5m.parquet")
OUT_DIR = Path("data/orb_research")


def monthly(trades: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    t = trades.copy()
    t["date"] = pd.to_datetime(t["date"])
    t = t[t["date"] >= start]
    g = t.groupby(t["date"].dt.to_period("M"))
    out = pd.DataFrame({
        "days": g.size(),
        "win_days": g["net_pnl"].apply(lambda s: int((s > 0).sum())),
        "net_pnl": g["net_pnl"].sum().round(0),
        "worst_day": g["net_pnl"].min().round(0),
        "best_day": g["net_pnl"].max().round(0),
        "stop_losses": g.apply(lambda d: int((d["ce_reason"] == "STOP_LOSS").sum() + (d["pe_reason"] == "STOP_LOSS").sum())),
    })
    return out


def max_dd(pnl: pd.Series) -> float:
    cum = pnl.cumsum()
    return float((cum.cummax().clip(lower=0) - cum).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--lots", type=int, default=2)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA)
    last = pd.to_datetime(df["date"]).dt.tz_localize(None).max()
    start = (last.to_period("M") - (args.months - 1)).to_timestamp()

    runs = {}
    for label, per_bar in (("day_open_vix", False), ("per_bar_vix", True)):
        res = run_backtest_simulation(df, lots=args.lots, per_bar_iv=per_bar, **STRANGLE_PROD)
        runs[label] = pd.DataFrame(res["trades"])

    vix = df.assign(d=pd.to_datetime(df["date"]).dt.tz_localize(None))
    vix = vix[vix["d"] >= start].groupby(vix["d"].dt.to_period("M"))["vix"].agg(["mean", "max"]).round(1)

    old = monthly(runs["day_open_vix"], start)
    new = monthly(runs["per_bar_vix"], start)
    table = new.join(old[["net_pnl"]].rename(columns={"net_pnl": "net_pnl_old_model"}))
    table = table.join(vix.rename(columns={"mean": "vix_avg", "max": "vix_max"}))
    table.index = table.index.astype(str)
    total = pd.DataFrame([{
        "days": table["days"].sum(), "win_days": table["win_days"].sum(),
        "net_pnl": table["net_pnl"].sum(), "worst_day": table["worst_day"].min(),
        "best_day": table["best_day"].max(), "stop_losses": table["stop_losses"].sum(),
        "net_pnl_old_model": table["net_pnl_old_model"].sum(), "vix_avg": None, "vix_max": None,
    }], index=["TOTAL"])
    table = pd.concat([table, total])
    table.to_csv(OUT_DIR / "strangle_monthly_actual_vix.csv")

    newt = runs["per_bar_vix"]
    newt = newt[pd.to_datetime(newt["date"]) >= start]
    print(f"Production strangle, {args.lots} lots, {start.date()} -> {last.date()} (real 5m India VIX)")
    print(table.to_string())
    print(f"\nMax drawdown (per-bar VIX): Rs {max_dd(newt['net_pnl']):,.0f}")
    print("Worst 8 days (per-bar VIX):")
    print(newt.nsmallest(8, "net_pnl")[["date", "spot_10am", "ce_strike", "pe_strike", "ce_reason", "pe_reason",
                                        "net_pnl"]].to_string(index=False))
    newt.to_csv(OUT_DIR / "strangle_trades_actual_vix.csv", index=False)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
