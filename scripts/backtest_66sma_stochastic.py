"""Backtest of the 66 SMA + Stochastic (14, 2) with 35/75 bands & 2-candle SL.

Strategy rules (from Crude Oil transcript):
- Trend filter: 66-period Simple Moving Average (SMA_66) on Close.
  - Rising SMA_66 (SMA[i] > SMA[i-1]) -> Long only.
  - Falling SMA_66 (SMA[i] < SMA[i-1]) -> Short only.
- Momentum trigger: Stochastic %K (14, smooth=2) with 35 / 75 levels.
  - Long: %K[i-1] < 35 and %K[i] >= 35.
    Entry: Buy stop at High[i].
    SL: min(Low[i], Low[i-1]) (2-candle lower low).
    Target: Entry + 2 * (Entry - SL) (1:2 R:R).
  - Short: %K[i-1] > 75 and %K[i] <= 75.
    Entry: Sell stop at Low[i].
    SL: max(High[i], High[i-1]) (2-candle higher high).
    Target: Entry - 2 * (SL - Entry) (1:2 R:R).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

SYMBOLS = {
    "Crude Oil (CL=F)": "CL=F",
    "Gold (GC=F)": "GC=F",
    "Silver (SI=F)": "SI=F",
}


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sma66"] = df["Close"].rolling(66).mean()
    low14 = df["Low"].rolling(14).min()
    high14 = df["High"].rolling(14).max()
    raw_k = 100.0 * (df["Close"] - low14) / (high14 - low14).replace(0, np.nan)
    df["stoch_k"] = raw_k.rolling(2).mean()
    return df


def backtest_symbol(df: pd.DataFrame, rr: float = 2.0) -> dict:
    df = compute_indicators(df).dropna().reset_index(drop=True)
    trades = []
    in_pos = False
    pos_side = None
    entry_px = sl_px = tp_px = 0.0
    pending = None

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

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

        sma_rising = row["sma66"] > prev["sma66"]
        sma_falling = row["sma66"] < prev["sma66"]

        if sma_rising and prev["stoch_k"] < 35 and row["stoch_k"] >= 35:
            sl_val = float(min(row["Low"], prev["Low"]))
            if row["High"] > sl_val:
                pending = {"side": "LONG", "entry": float(row["High"]), "sl": sl_val}
        elif sma_falling and prev["stoch_k"] > 75 and row["stoch_k"] <= 75:
            sl_val = float(max(row["High"], prev["High"]))
            if sl_val > row["Low"]:
                pending = {"side": "SHORT", "entry": float(row["Low"]), "sl": sl_val}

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
        ("5m", "59d"),
        ("15m", "59d"),
        ("1h", "729d"),
        ("1d", "5y"),
    ]

    for interval, period in configs:
        print(f"\n=== Timeframe: {interval} | Period: {period} | R:R = 1:2 ===")
        print(f"{'Symbol':<20} {'Trades':>6} {'Win%':>6} {'TotalR':>8} {'AvgR':>7} {'PF':>6} {'MaxDD(R)':>9}")
        print("-" * 68)
        for name, ticker in SYMBOLS.items():
            df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty:
                print(f"{name:<20} NO DATA")
                continue
            res = backtest_symbol(df, rr=2.0)
            print(
                f"{name:<20} {res['trades']:>6} {res['win_rate']:>5.1f}% "
                f"{res['total_r']:>8.2f} {res['avg_r']:>7.3f} {res['pf']:>6.2f} {res['max_dd_r']:>9.2f}"
            )


if __name__ == "__main__":
    main()
