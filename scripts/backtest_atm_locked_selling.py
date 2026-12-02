"""Backtest of Locked-ATM 5m Option Selling (09:15 Low Break + 34 EMA Trail) vs Strangle.

Uses strategy.options_model.black_76_price + data/india_vix_3y.parquet on data/nifty_5m_1y.parquet
to synthesize 5m ATM CE & PE OHLC bars, then compares month-wise against Strangle.
"""
from __future__ import annotations

import warnings
from datetime import date, datetime, time, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from strategy.options_model import black_76_price, compute_fractional_dte

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
NIFTY_1Y = ROOT / "data" / "nifty_5m_1y.parquet"
VIX_3Y = ROOT / "data" / "india_vix_3y.parquet"
STRANGLE_CSV = ROOT / "data" / "three_strategies_1year_side_by_side.csv"


def next_tuesday_expiry(d: date) -> date:
    # 1 = Tuesday; if today is Tuesday (0 DTE), roll to next Tuesday (+7d)
    days_ahead = (1 - d.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return d + timedelta(days=days_ahead)


def synth_option_bars(day_df: pd.DataFrame, strike: float, expiry: date, iv: float, opt_type: str) -> pd.DataFrame:
    rows = []
    for _, r in day_df.iterrows():
        dt = r["dt"].to_pydatetime()
        dte = compute_fractional_dte(expiry, dt)
        o = black_76_price(float(r["open"]), strike, dte, iv=iv, opt_type=opt_type)
        c = black_76_price(float(r["close"]), strike, dte, iv=iv, opt_type=opt_type)
        p_h = black_76_price(float(r["high"]), strike, dte, iv=iv, opt_type=opt_type)
        p_l = black_76_price(float(r["low"]), strike, dte, iv=iv, opt_type=opt_type)
        rows.append({
            "dt": dt,
            "open": o,
            "high": max(o, c, p_h, p_l),
            "low": min(o, c, p_h, p_l),
            "close": c,
        })
    odf = pd.DataFrame(rows)
    odf["ema34"] = odf["close"].ewm(span=34, adjust=False).mean()
    return odf


def sim_leg(odf: pd.DataFrame, exit_t: time = time(15, 10)) -> float | None:
    if len(odf) < 3:
        return None
    orb_low = float(odf.loc[0, "low"])
    orb_high = float(odf.loc[0, "high"])
    in_pos = False
    entry_px = 0.0
    sl_px = orb_high
    trail_trigger_high = None

    for i in range(1, len(odf)):
        r = odf.iloc[i]
        t = r["dt"].time()
        if in_pos and (t >= exit_t or i == len(odf) - 1):
            return entry_px - float(r["close"])

        if in_pos:
            if r["high"] >= sl_px:
                return entry_px - sl_px
            if trail_trigger_high is not None and r["high"] >= trail_trigger_high:
                return entry_px - trail_trigger_high
            if r["close"] > r["ema34"]:
                trail_trigger_high = float(r["high"])
            else:
                trail_trigger_high = None
        else:
            if t < time(15, 0) and r["low"] < orb_low:
                in_pos = True
                entry_px = min(orb_low, float(r["open"]))
                sl_px = orb_high
                if r["high"] >= sl_px:
                    return entry_px - sl_px
    return None


def main() -> None:
    df = pd.read_parquet(NIFTY_1Y)
    dt_col = "date" if "date" in df.columns else "datetime"
    df["dt"] = pd.to_datetime(df[dt_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.sort_values("dt").reset_index(drop=True)
    df["day"] = df["dt"].dt.date
    df["month"] = df["dt"].dt.to_period("M").astype(str)

    vix_df = pd.read_parquet(VIX_3Y)
    vix_dt = "date" if "date" in vix_df.columns else vix_df.columns[0]
    vix_df["day"] = pd.to_datetime(vix_df[vix_dt]).dt.date
    vix_map = dict(zip(vix_df["day"], vix_df["close"].astype(float) / 100.0))

    qty = 650  # 10 lots * 65
    charges_per_leg = 350.0
    records = []

    for day, day_df in df.groupby("day"):
        day_df = day_df.reset_index(drop=True)
        if len(day_df) < 10 or day_df.loc[0, "dt"].time() != time(9, 15):
            continue
        iv = float(vix_map.get(day, 0.13))
        atm = round(float(day_df.loc[0, "open"]) / 50.0) * 50.0
        expiry = next_tuesday_expiry(day)
        m = str(day_df["month"].iloc[0])

        for opt_type in ("CE", "PE"):
            odf = synth_option_bars(day_df, atm, expiry, iv, opt_type)
            pts = sim_leg(odf)
            if pts is not None:
                records.append((m, pts, pts * qty - charges_per_leg))

    res = pd.DataFrame(records, columns=["month", "pts", "net_pnl"])
    str_df = pd.read_csv(STRANGLE_CSV)
    str_map = dict(zip(str_df["Month"], str_df["Net Realized PnL (Rs)"]))

    print("Month     Legs  Win%   OptPts   ATM-Sell Net(Rs)   Strangle Net(Rs)")
    print("-" * 70)
    tot_sell, tot_str = 0.0, 0.0
    for m, g in res.groupby("month"):
        wr = 100.0 * (g["pts"] > 0).sum() / len(g)
        s_net = float(g["net_pnl"].sum())
        str_net = float(str_map.get(m, 0.0))
        tot_sell += s_net
        tot_str += str_net
        print(f"{m:<9} {len(g):>4} {wr:>5.1f}% {g['pts'].sum():>8.1f} {s_net:>17,.0f} {str_net:>18,.0f}")
    print("-" * 70)
    wr_all = 100.0 * (res["pts"] > 0).sum() / len(res)
    arr = res["net_pnl"].values
    pf = float(arr[arr > 0].sum()) / float(abs(arr[arr < 0].sum()))
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(peak - cum))
    print(f"TOTAL     {len(res):>4} {wr_all:>5.1f}% {res['pts'].sum():>8.1f} {tot_sell:>17,.0f} {tot_str:>18,.0f}")
    print(f"ATM-Sell Net PF: {pf:.2f} | Max DD: Rs {max_dd:,.0f} | Green Months: {(res.groupby('month')['net_pnl'].sum() > 0).sum()}/{res['month'].nunique()}")


if __name__ == "__main__":
    main()
