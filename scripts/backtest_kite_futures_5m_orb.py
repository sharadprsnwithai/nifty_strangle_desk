"""Backtest 5m ORB + 3-bar Swing Trailing SL (Max 2 Trades/Day) on Kite NFO & MCX Futures."""
from __future__ import annotations

import warnings
from datetime import datetime, time, timedelta
import numpy as np
import pandas as pd

from kite import get_kite_client

warnings.filterwarnings("ignore")

TARGETS = [
    # (exchange, name, multiplier_override_or_None, eod_exit_time, charges_per_rt_1lot)
    ("NFO", "RELIANCE", None, time(15, 10), 120.0),
    ("NFO", "TCS", None, time(15, 10), 120.0),
    ("NFO", "HDFCBANK", None, time(15, 10), 120.0),
    ("MCX", "GOLDM", 10, time(23, 15), 180.0),
    ("MCX", "SILVERM", 5, time(23, 15), 180.0),
    ("MCX", "CRUDEOILM", 10, time(23, 15), 120.0),
    ("MCX", "NATGASMINI", 250, time(23, 15), 120.0),
    ("MCX", "COPPER", 2500, time(23, 15), 250.0),
]


def backtest_5m_futures(df: pd.DataFrame, mult: int, exit_t: time, charges_rt: float) -> dict:
    if df.empty:
        return {"days": 0, "trades": 0, "win_rate": 0.0, "pts": 0.0, "net_pnl": 0.0, "pf": 0.0, "max_dd": 0.0}

    df = df.copy()
    df["dt"] = pd.to_datetime(df["date"])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.sort_values("dt").reset_index(drop=True)
    df["day"] = df["dt"].dt.date

    trades_pts = []
    days_traded = 0

    for day, day_df in df.groupby("day"):
        day_df = day_df.reset_index(drop=True)
        if len(day_df) < 10:
            continue
        orb_high = float(day_df.loc[0, "high"])
        orb_low = float(day_df.loc[0, "low"])
        trades_today = 0
        in_pos = False
        side = None
        entry_px = 0.0
        sl_px = 0.0

        for i in range(1, len(day_df)):
            row = day_df.iloc[i]
            bar_t = row["dt"].time()

            if in_pos and (bar_t >= exit_t or i == len(day_df) - 1):
                pts = (float(row["close"]) - entry_px) if side == "LONG" else (entry_px - float(row["close"]))
                trades_pts.append(pts)
                in_pos = False
                if bar_t >= exit_t:
                    break
                continue

            if in_pos:
                if side == "LONG":
                    if row["low"] <= sl_px:
                        trades_pts.append(sl_px - entry_px)
                        in_pos = False
                    elif i >= 3:
                        sl_px = max(sl_px, float(day_df.loc[i - 3 : i - 1, "low"].min()))
                else:
                    if row["high"] >= sl_px:
                        trades_pts.append(entry_px - sl_px)
                        in_pos = False
                    elif i >= 3:
                        sl_px = min(sl_px, float(day_df.loc[i - 3 : i - 1, "high"].max()))

            if not in_pos and trades_today < 2 and bar_t < exit_t:
                if row["high"] > orb_high and row["close"] > row["open"]:
                    in_pos = True
                    side = "LONG"
                    entry_px = max(orb_high, float(row["open"]))
                    sl_px = float(day_df.loc[max(0, i - 2) : i, "low"].min())
                    trades_today += 1
                elif row["low"] < orb_low and row["close"] < row["open"]:
                    in_pos = True
                    side = "SHORT"
                    entry_px = min(orb_low, float(row["open"]))
                    sl_px = float(day_df.loc[max(0, i - 2) : i, "high"].max())
                    trades_today += 1

        if trades_today > 0:
            days_traded += 1

    if not trades_pts:
        return {"days": days_traded, "trades": 0, "win_rate": 0.0, "pts": 0.0, "net_pnl": 0.0, "pf": 0.0, "max_dd": 0.0}

    net_arr = np.array([p * mult - charges_rt for p in trades_pts], dtype=float)
    wins = int((net_arr > 0).sum())
    gw = float(net_arr[net_arr > 0].sum())
    gl = float(abs(net_arr[net_arr < 0].sum()))
    pf = gw / gl if gl > 0 else float("inf")
    cum = np.cumsum(net_arr)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd = float(np.max(peak - cum))

    return {
        "days": days_traded,
        "trades": len(net_arr),
        "win_rate": round(100.0 * wins / len(net_arr), 1),
        "pts": round(float(sum(trades_pts)), 2),
        "net_pnl": round(float(net_arr.sum()), 0),
        "pf": round(pf, 2),
        "max_dd": round(mdd, 0),
    }


def main() -> None:
    kite = get_kite_client(check_market_hours=False, ignore_holidays=True)
    nfo = kite.instruments("NFO")
    mcx = kite.instruments("MCX")

    to_dt = datetime.now()
    from_dt = to_dt - timedelta(days=60)

    print("Contract             Days  Trades  Win%      Pts    Net PnL(1L)     PF    MaxDD(Rs)")
    print("-" * 82)
    tot_net = 0.0
    for exch, name, mult_ovr, exit_t, chg in TARGETS:
        pool = nfo if exch == "NFO" else mcx
        futs = sorted(
            [i for i in pool if i.get("name") == name and i.get("instrument_type") == "FUT"],
            key=lambda x: str(x["expiry"]),
        )
        if not futs:
            print(f"{name:<20} NO CONTRACT")
            continue
        f = futs[0]
        mult = mult_ovr if mult_ovr is not None else int(f.get("lot_size") or 1)
        bars = kite.historical_data(f["instrument_token"], from_dt, to_dt, "5minute")
        res = backtest_5m_futures(pd.DataFrame(bars), mult=mult, exit_t=exit_t, charges_rt=chg)
        tot_net += res["net_pnl"]
        print(
            f"{f['tradingsymbol']:<20} {res['days']:>4}  {res['trades']:>6} {res['win_rate']:>5.1f}% "
            f"{res['pts']:>8.1f} {res['net_pnl']:>14,.0f} {res['pf']:>6.2f} {res['max_dd']:>12,.0f}"
        )
    print("-" * 82)
    print(f"{'PORTFOLIO TOTAL (1L each)':<46} {tot_net:>14,.0f}")


if __name__ == "__main__":
    main()
