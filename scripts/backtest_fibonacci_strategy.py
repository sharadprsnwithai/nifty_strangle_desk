"""Backtest the 4-Step Fibonacci Retracement & Extension Strategy on NIFTY 50 (2015-2026)."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
NIFTY_DAILY_PATH = ROOT_DIR / "data" / "nifty_daily_10y.parquet"


def is_bullish_trigger(df: pd.DataFrame, i: int) -> bool:
    """Bullish Engulfing or Hammer/Pinbar trigger candle."""
    o, h, l, c = float(df["Open"].iloc[i]), float(df["High"].iloc[i]), float(df["Low"].iloc[i]), float(df["Close"].iloc[i])
    po, pc = float(df["Open"].iloc[i - 1]), float(df["Close"].iloc[i - 1])
    body = abs(c - o)
    rng = h - l
    if rng <= 0:
        return False

    # 1. Bullish Engulfing
    if c > o and pc < po and c >= po and o <= pc:
        return True

    # 2. Bullish Hammer / Pinbar (lower wick >= 1.5x body and close in upper 45% of range)
    lower_wick = min(o, c) - l
    if lower_wick >= 1.5 * max(body, rng * 0.05) and (c - l) / rng >= 0.55:
        return True

    return False


def run_fib_backtest(
    df: pd.DataFrame,
    zone_low_fib: float = 0.618,
    zone_high_fib: float = 0.382,
    stop_mode: str = "A",       # "A" = below trigger candle low, "B" = below 0.786
    target_mode: str = "HIGH",  # "HIGH" = prior swing high (0.0), "1.0" = measured move, "1.618" = fib ext
    require_ema_confluence: bool = True,
    pivot_n: int = 5,
    risk_pct: float = 0.01,
    cost_pts_rt: float = 8.0,   # ~0.04% round-trip friction on NIFTY
) -> Dict[str, Any]:
    df = df.copy().sort_index()
    df["sma200"] = df["Close"].rolling(200).mean()
    df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()

    n = len(df)
    last_pivot_low: Optional[Tuple[int, float]] = None
    last_pivot_high: Optional[Tuple[int, float]] = None

    equity = 1_000_000.0
    peak_eq = equity
    max_dd_pct = 0.0
    trades: List[Dict[str, Any]] = []

    in_trade = False
    entry_px = 0.0
    sl_px = 0.0
    tgt_px = 0.0
    entry_date = None
    traded_swing_id = None

    for i in range(max(200, pivot_n * 2 + 1), n):
        # Causal pivot confirmation at i - pivot_n
        p_idx = i - pivot_n
        win_h = df["High"].iloc[p_idx - pivot_n : p_idx + pivot_n + 1]
        win_l = df["Low"].iloc[p_idx - pivot_n : p_idx + pivot_n + 1]
        if float(df["High"].iloc[p_idx]) == float(win_h.max()):
            last_pivot_high = (p_idx, float(df["High"].iloc[p_idx]))
        if float(df["Low"].iloc[p_idx]) == float(win_l.min()):
            last_pivot_low = (p_idx, float(df["Low"].iloc[p_idx]))

        cur_o = float(df["Open"].iloc[i])
        cur_h = float(df["High"].iloc[i])
        cur_l = float(df["Low"].iloc[i])
        cur_c = float(df["Close"].iloc[i])

        if in_trade:
            exit_px = None
            reason = ""
            if cur_l <= sl_px:
                exit_px = min(cur_o, sl_px)
                reason = "SL"
            elif cur_h >= tgt_px:
                exit_px = max(cur_o, tgt_px)
                reason = "TARGET"

            if exit_px is not None:
                risk_per_unit = max(entry_px - sl_px, 1.0)
                r_mult = (exit_px - entry_px - cost_pts_rt) / risk_per_unit
                pnl = equity * risk_pct * r_mult
                equity += pnl
                peak_eq = max(peak_eq, equity)
                dd = (equity / peak_eq - 1.0) * 100.0
                max_dd_pct = min(max_dd_pct, dd)
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": df.index[i],
                    "r_mult": r_mult,
                    "pnl": pnl,
                    "reason": reason,
                })
                in_trade = False
            continue

        # Look for setup only in uptrend (Close > SMA200) and valid Low -> High impulse
        if last_pivot_low is None or last_pivot_high is None:
            continue
        if last_pivot_high[0] <= last_pivot_low[0]:
            continue
        if cur_c <= float(df["sma200"].iloc[i]):
            continue

        swing_id = (last_pivot_low[0], last_pivot_high[0])
        if swing_id == traded_swing_id:
            continue

        sw_low = last_pivot_low[1]
        sw_high = last_pivot_high[1]
        imp = sw_high - sw_low
        if imp <= 50.0:
            continue

        zone_top = sw_high - zone_high_fib * imp
        zone_bot = sw_high - zone_low_fib * imp

        # Price must dip into / touch the Fib zone and close above zone_bot
        touched_zone = (cur_l <= zone_top) and (cur_c >= zone_bot)
        if not touched_zone:
            continue

        if require_ema_confluence:
            ema50 = float(df["ema50"].iloc[i])
            if abs(ema50 - cur_c) / cur_c > 0.025:  # EMA50 within 2.5% of entry zone
                continue

        if not is_bullish_trigger(df, i):
            continue

        entry_px = cur_c
        if stop_mode == "A":
            sl_px = cur_l - 5.0
        elif stop_mode == "B":
            sl_px = sw_high - 0.786 * imp
        else:
            sl_px = sw_low - 5.0

        if sl_px >= entry_px - 10.0:
            continue

        if target_mode == "HIGH":
            tgt_px = sw_high
        elif target_mode == "1.0":
            tgt_px = entry_px + imp
        else:
            tgt_px = cur_l + 1.618 * imp

        if tgt_px <= entry_px:
            continue

        in_trade = True
        entry_date = df.index[i]
        traded_swing_id = swing_id

    if not trades:
        return {"trades": 0, "win_pct": 0.0, "avg_r": 0.0, "pf": 0.0, "ret_pct": 0.0, "max_dd_pct": 0.0}

    wins = sum(1 for t in trades if t["pnl"] > 0)
    gw = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gl = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
    pf = gw / gl if gl > 0 else 99.9
    avg_r = float(np.mean([t["r_mult"] for t in trades]))
    ret_pct = (equity / 1_000_000.0 - 1.0) * 100.0

    return {
        "trades": len(trades),
        "win_pct": (wins / len(trades)) * 100.0,
        "avg_r": avg_r,
        "pf": pf,
        "ret_pct": ret_pct,
        "max_dd_pct": max_dd_pct,
    }


def main() -> None:
    df = pd.read_parquet(NIFTY_DAILY_PATH)
    variants = [
        ("V1: Golden (0.5-0.618) | Stop A (Candle) | Tgt High", dict(zone_low_fib=0.618, zone_high_fib=0.50, stop_mode="A", target_mode="HIGH", require_ema_confluence=False)),
        ("V2: Golden (0.5-0.618) | Stop B (0.786)  | Tgt High", dict(zone_low_fib=0.618, zone_high_fib=0.50, stop_mode="B", target_mode="HIGH", require_ema_confluence=False)),
        ("V3: Golden (0.5-0.618) | Stop B (0.786)  | Tgt 1.0 Ext", dict(zone_low_fib=0.618, zone_high_fib=0.50, stop_mode="B", target_mode="1.0", require_ema_confluence=False)),
        ("V4: Beginner (0.382-0.618) | Stop A      | Tgt High", dict(zone_low_fib=0.618, zone_high_fib=0.382, stop_mode="A", target_mode="HIGH", require_ema_confluence=False)),
        ("V5: Beginner + EMA50 Confl | Stop B      | Tgt 1.618", dict(zone_low_fib=0.618, zone_high_fib=0.382, stop_mode="B", target_mode="1.618", require_ema_confluence=True)),
    ]

    rows = []
    for name, kw in variants:
        m = run_fib_backtest(df, **kw)
        rows.append([
            name,
            m["trades"],
            f"{m['win_pct']:.1f}%",
            f"{m['avg_r']:+.2f}R",
            f"{m['pf']:.2f}",
            f"{m['ret_pct']:+.1f}%",
            f"{m['max_dd_pct']:.1f}%",
        ])

    print(f"NIFTY 50 Daily Fibonacci Strategy Backtest ({df.index[0].date()} to {df.index[-1].date()}) | 1% Risk/Trade\n")
    print(tabulate(
        rows,
        headers=["Variant", "Trades", "Win%", "Avg R", "PF", "Total Ret", "Max DD"],
        tablefmt="github",
    ))


if __name__ == "__main__":
    main()
