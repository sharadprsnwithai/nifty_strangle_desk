"""Backtest of the 5 Fundamental Option-Buying Rules on Nifty 5m (local parquet).

Rules from transcript:
1. Strike Selection: Deep ITM (Delta ~0.80, ~200 pts ITM).
2. Entry & Trend Riding (5m Market Structure):
   - Opening 5m candle breakout:
     - Break above 1st 5m High -> Long (Buy ITM Call)
     - Break below 1st 5m Low  -> Short (Buy ITM Put)
   - Trail SL using swing highs/lows (fractal pivot of 2 bars left/right, or previous 3-bar high/low).
   - If stopped out, allow 1 reversal trade (max 2 trades/day).
3. Strict SL, no averaging.
4. Max 2 trades per day.
5. Skip Expiry Day (Thursday for Nifty).
"""

from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "nifty_5m_1y.parquet"


def backtest_nifty_5m(df: pd.DataFrame, delta: float = 0.80, skip_expiry: bool = True) -> dict:
    df = df.copy()
    dt_col = "date" if "date" in df.columns else "datetime"
    df[dt_col] = pd.to_datetime(df[dt_col])
    df = df.sort_values(dt_col).reset_index(drop=True)
    df["day"] = df[dt_col].dt.date
    df["weekday"] = df[dt_col].dt.weekday  # 3 = Thursday

    trades_pts = []
    daily_pnl = []

    for day, day_df in df.groupby("day"):
        if skip_expiry and day_df["weekday"].iloc[0] == 3:
            continue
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
        day_pts = 0.0

        for i in range(1, len(day_df)):
            row = day_df.iloc[i]
            # EOD square-off at last bar
            if i == len(day_df) - 1 and in_pos:
                exit_px = float(row["close"])
                pts = (exit_px - entry_px) if side == "LONG" else (entry_px - exit_px)
                opt_pts = pts * delta
                trades_pts.append(opt_pts)
                day_pts += opt_pts
                in_pos = False
                break

            if in_pos:
                if side == "LONG":
                    if row["low"] <= sl_px:
                        pts = sl_px - entry_px
                        opt_pts = pts * delta
                        trades_pts.append(opt_pts)
                        day_pts += opt_pts
                        in_pos = False
                    else:
                        # Trail SL to 3-bar swing low
                        if i >= 3:
                            trail = float(day_df.loc[i - 3 : i - 1, "low"].min())
                            sl_px = max(sl_px, trail)
                else:
                    if row["high"] >= sl_px:
                        pts = entry_px - sl_px
                        opt_pts = pts * delta
                        trades_pts.append(opt_pts)
                        day_pts += opt_pts
                        in_pos = False
                    else:
                        # Trail SL to 3-bar swing high
                        if i >= 3:
                            trail = float(day_df.loc[i - 3 : i - 1, "high"].max())
                            sl_px = min(sl_px, trail)

            if not in_pos and trades_today < 2:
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
            daily_pnl.append(day_pts)

    arr = np.array(trades_pts)
    n = len(arr)
    if n == 0:
        return {"trades": 0}
    wins = int((arr > 0).sum())
    gross_win = float(arr[arr > 0].sum())
    gross_loss = float(abs(arr[arr < 0].sum()))
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(peak - cum))

    return {
        "trades": n,
        "days": len(daily_pnl),
        "win_rate": round(100.0 * wins / n, 1),
        "total_opt_pts": round(float(arr.sum()), 1),
        "avg_opt_pts": round(float(arr.mean()), 2),
        "pf": round(pf, 2),
        "max_dd_pts": round(max_dd, 1),
    }


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    for skip_exp in (True, False):
        res = backtest_nifty_5m(df, delta=0.80, skip_expiry=skip_exp)
        label = "Skip Expiry (Thu)" if skip_exp else "Include Expiry"
        print(f"=== Nifty 5m ({label}) | Delta=0.80 ITM Proxy | Max 2 Trades/Day ===")
        for k, v in res.items():
            print(f"  {k:<15}: {v}")


if __name__ == "__main__":
    main()
