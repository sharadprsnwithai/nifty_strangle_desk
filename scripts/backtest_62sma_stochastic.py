"""Backtest of the 62 SMA + Stochastic (25/75) Commodity Strategy.

Strategy rules (from transcript):
- Trend filter: 62-period Simple Moving Average (SMA_62) on Close.
  - Rising SMA_62 (SMA[i] > SMA[i-1]) -> Long only.
  - Falling SMA_62 (SMA[i] < SMA[i-1]) -> Short only.
- Momentum trigger: Stochastic %K (14, 3, 3) with 25 / 75 levels.
  - Long: %K[i-1] < 25 and %K[i] >= 25 on a bullish candle (Close > Open).
    Entry: Buy stop at High[i] (triggered on next bar if High >= Entry).
    SL: Low[i]. Target: Entry + RR * (Entry - SL).
  - Short: %K[i-1] > 75 and %K[i] <= 75 on a bearish candle (Close < Open).
    Entry: Sell stop at Low[i] (triggered on next bar if Low <= Entry).
    SL: High[i]. Target: Entry - RR * (SL - Entry).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

SYMBOLS = {
    "Gold (GC=F)": "GC=F",
    "Silver (SI=F)": "SI=F",
    "Crude Oil (CL=F)": "CL=F",
    "Natural Gas (NG=F)": "NG=F",
    "Copper (HG=F)": "HG=F",
}


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sma62"] = df["Close"].rolling(62).mean()
    low14 = df["Low"].rolling(14).min()
    high14 = df["High"].rolling(14).max()
    raw_k = 100.0 * (df["Close"] - low14) / (high14 - low14).replace(0, np.nan)
    df["stoch_k"] = raw_k.rolling(3).mean()
    return df


def backtest_symbol(df: pd.DataFrame, rr: float = 2.0) -> dict:
    df = compute_indicators(df).dropna().reset_index(drop=True)
    trades = []
    in_pos = False
    pos_side = None
    entry_px = sl_px = tp_px = 0.0
    pending = None  # dict with side, entry, sl, tp

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        # 1. Manage open position
        if in_pos:
            if pos_side == "LONG":
                if row["Low"] <= sl_px:
                    trades.append(-1.0)
                    in_pos = False
                elif row["High"] >= tp_px:
                    trades.append(rr)
                    in_pos = False
            else:
                if row["High"] >= sl_px:
                    trades.append(-1.0)
                    in_pos = False
                elif row["Low"] <= tp_px:
                    trades.append(rr)
                    in_pos = False
            if in_pos:
                continue

        # 2. Check pending stop-entry order (valid for 1 bar)
        if pending is not None and not in_pos:
            if pending["side"] == "LONG" and row["High"] >= pending["entry"]:
                in_pos = True
                pos_side = "LONG"
                entry_px = max(pending["entry"], row["Open"])
                sl_px = pending["sl"]
                risk = entry_px - sl_px
                if risk <= 0:
                    in_pos = False
                else:
                    tp_px = entry_px + rr * risk
                    # Check same-bar SL/TP
                    if row["Low"] <= sl_px:
                        trades.append(-1.0)
                        in_pos = False
                    elif row["High"] >= tp_px:
                        trades.append(rr)
                        in_pos = False
            elif pending["side"] == "SHORT" and row["Low"] <= pending["entry"]:
                in_pos = True
                pos_side = "SHORT"
                entry_px = min(pending["entry"], row["Open"])
                sl_px = pending["sl"]
                risk = sl_px - entry_px
                if risk <= 0:
                    in_pos = False
                else:
                    tp_px = entry_px - rr * risk
                    if row["High"] >= sl_px:
                        trades.append(-1.0)
                        in_pos = False
                    elif row["Low"] <= tp_px:
                        trades.append(rr)
                        in_pos = False
            pending = None
            if in_pos:
                continue

        # 3. Check new signal on bar i
        sma_rising = row["sma62"] > prev["sma62"]
        sma_falling = row["sma62"] < prev["sma62"]

        if sma_rising and prev["stoch_k"] < 25 and row["stoch_k"] >= 25 and row["Close"] > row["Open"]:
            if row["High"] > row["Low"]:
                pending = {
                    "side": "LONG",
                    "entry": float(row["High"]),
                    "sl": float(row["Low"]),
                }
        elif sma_falling and prev["stoch_k"] > 75 and row["stoch_k"] <= 75 and row["Close"] < row["Open"]:
            if row["High"] > row["Low"]:
                pending = {
                    "side": "SHORT",
                    "entry": float(row["Low"]),
                    "sl": float(row["High"]),
                }

    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "total_r": 0.0, "avg_r": 0.0, "pf": 0.0, "max_dd_r": 0.0}

    arr = np.array(trades)
    wins = int((arr > 0).sum())
    gross_win = float(arr[arr > 0].sum())
    gross_loss = float(abs(arr[arr < 0].sum()))
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(peak - cum)) if len(cum) > 0 else 0.0

    return {
        "trades": n,
        "win_rate": round(100.0 * wins / n, 1),
        "total_r": round(float(arr.sum()), 2),
        "avg_r": round(float(arr.mean()), 3),
        "pf": round(pf, 2),
        "max_dd_r": round(max_dd, 2),
    }


def main() -> None:
    configs = [
        ("15m", "59d", 2.0),
        ("15m", "59d", 3.0),
        ("1h", "729d", 2.0),
        ("1h", "729d", 3.0),
    ]

    for interval, period, rr in configs:
        print(f"\n=== Timeframe: {interval} | Period: {period} | R:R = 1:{int(rr)} ===")
        print(f"{'Symbol':<20} {'Trades':>6} {'Win%':>6} {'TotalR':>8} {'AvgR':>7} {'PF':>6} {'MaxDD(R)':>9}")
        print("-" * 68)
        tot_trades = 0
        tot_r = 0.0
        for name, ticker in SYMBOLS.items():
            df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty:
                print(f"{name:<20} NO DATA")
                continue
            res = backtest_symbol(df, rr=rr)
            tot_trades += res["trades"]
            tot_r += res["total_r"]
            print(
                f"{name:<20} {res['trades']:>6} {res['win_rate']:>5.1f}% "
                f"{res['total_r']:>8.2f} {res['avg_r']:>7.3f} {res['pf']:>6.2f} {res['max_dd_r']:>9.2f}"
            )
        print("-" * 68)
        print(f"{'PORTFOLIO TOTAL':<20} {tot_trades:>6} {'':>6} {tot_r:>8.2f}")


if __name__ == "__main__":
    main()
