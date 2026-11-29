"""Technical-only backtest for MCX Commodities Directional Option Selling.

Simulates the Technical Gateway signals, credit spread selection, Black-76 pricing,
and exit rules across 60 days of 15-minute commodity futures data without LLM.
"""
from __future__ import annotations

import math
import sys
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.pricing import black76_abs_delta, black76_price
from strategy.mcx_desk.specs import CommoditySpec

IST = ZoneInfo("Asia/Kolkata")

# Mapping Yahoo tickers to MCX commodity specs
COMMODITY_MAP = {
    "CL=F": {
        "symbol": "CRUDEOILM",
        "bucket": "ENERGY",
        "lot_size": 10,
        "rupees_per_point": 10.0,
        "strike_step": 50.0,
        "base_inr_price": 6000.0,
        "usd_unit": 70.0,  # approximate conversion baseline
        "tick_size": 0.1,
        "iv": 0.35,
    },
    "NG=F": {
        "symbol": "NATGASMINI",
        "bucket": "ENERGY",
        "lot_size": 250,
        "rupees_per_point": 250.0,
        "strike_step": 5.0,
        "base_inr_price": 250.0,
        "usd_unit": 3.0,
        "tick_size": 0.1,
        "iv": 0.55,
    },
    "GC=F": {
        "symbol": "GOLDM",
        "bucket": "PRECIOUS",
        "lot_size": 100,
        "rupees_per_point": 10.0,
        "strike_step": 100.0,
        "base_inr_price": 130000.0,
        "usd_unit": 2700.0,
        "tick_size": 0.5,
        "iv": 0.16,
    },
    "SI=F": {
        "symbol": "SILVERM",
        "bucket": "PRECIOUS",
        "lot_size": 5,
        "rupees_per_point": 5.0,
        "strike_step": 500.0,
        "base_inr_price": 95000.0,
        "usd_unit": 32.0,
        "tick_size": 1.0,
        "iv": 0.28,
    },
}


def _calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 15m indicators
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    # ATR(14)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / 14, adjust=False).mean()

    # ADX(14)
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = df["atr14"].replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / 14, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / 14, adjust=False).mean() / atr
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    df["adx14"] = dx.ewm(alpha=1.0 / 14, adjust=False).mean()

    # Anchored VWAP (anchored per session date)
    df["session_date"] = df.index.tz_convert(IST).date
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].replace(0, 1)
    df["cum_vol"] = vol.groupby(df["session_date"]).cumsum()
    df["cum_tp_vol"] = (tp * vol).groupby(df["session_date"]).cumsum()
    df["vwap"] = df["cum_tp_vol"] / df["cum_vol"]

    return df


def run_technical_backtest() -> pd.DataFrame:
    print("Downloading 60 days of 15m futures data for commodities...")
    tickers = list(COMMODITY_MAP.keys())
    raw = yf.download(tickers, period="60d", interval="15m", progress=False)

    trades = []
    daily_pnl: dict[str, float] = {}

    for ticker, info in COMMODITY_MAP.items():
        sub = pd.DataFrame({
            "open": raw["Open"][ticker],
            "high": raw["High"][ticker],
            "low": raw["Low"][ticker],
            "close": raw["Close"][ticker],
            "volume": raw["Volume"][ticker],
        }).dropna()

        # Rescale futures prices to MCX INR contract scale
        scale = info["base_inr_price"] / info["usd_unit"]
        sub["open"] *= scale
        sub["high"] *= scale
        sub["low"] *= scale
        sub["close"] *= scale

        df = _calc_indicators(sub)
        sym = info["symbol"]
        rpp = info["rupees_per_point"]
        step = info["strike_step"]
        iv = info["iv"]

        active_position = None

        for i in range(50, len(df)):
            row = df.iloc[i]
            ts = df.index[i].tz_convert(IST)

            # Restrict to liquid MCX window: 17:00 to 22:30 IST
            is_liquid_window = time(17, 0) <= ts.time() <= time(22, 0)
            is_eod = ts.time() >= time(23, 0)

            # Exit check if in position
            if active_position is not None:
                pos = active_position
                hold_bars = i - pos["entry_idx"]
                cur_fut = row["close"]

                # Recompute spread closing cost using Black-76
                t_remain = max(1, pos["dte"] - (hold_bars / 24.0)) / 365.0
                opt_type = "PE" if pos["direction"] == "BULLISH" else "CE"
                s_px = black76_price(cur_fut, pos["short_k"], t_remain, iv, opt_type)
                h_px = black76_price(cur_fut, pos["hedge_k"], t_remain, iv, opt_type)
                close_cost = max(0.1, s_px - h_px)

                exit_reason = None
                # Stop loss (cost reaches 1.5x initial credit)
                if close_cost >= pos["stop_cost"]:
                    exit_reason = "STOP_LOSS"
                # Target decay (captured 65% of net credit)
                elif close_cost <= pos["target_cost"]:
                    exit_reason = "TARGET_DECAY"
                # Thesis flip: only exit if underlying future crosses beyond the short strike (invalidation)
                elif pos["direction"] == "BULLISH" and cur_fut <= pos["short_k"]:
                    exit_reason = "THESIS_FLIP"
                elif pos["direction"] == "BEARISH" and cur_fut >= pos["short_k"]:
                    exit_reason = "THESIS_FLIP"
                # EOD flatten (for intraday)
                elif is_eod and pos["horizon"] == "INTRADAY":
                    exit_reason = "EOD_FLATTEN"

                if exit_reason:
                    gross_pnl_pts = pos["net_credit"] - close_cost
                    gross_pnl_inr = gross_pnl_pts * rpp * pos["lots"]
                    brokerage_and_taxes = 120.0  # round-trip 4 legs + CTT/STT
                    net_pnl_inr = gross_pnl_inr - brokerage_and_taxes

                    trades.append({
                        "symbol": sym,
                        "direction": pos["direction"],
                        "horizon": pos["horizon"],
                        "entry_time": pos["entry_time"],
                        "exit_time": ts.isoformat(),
                        "entry_futures": pos["entry_fut"],
                        "exit_futures": cur_fut,
                        "short_strike": pos["short_k"],
                        "hedge_strike": pos["hedge_k"],
                        "net_credit_pts": round(pos["net_credit"], 2),
                        "close_cost_pts": round(close_cost, 2),
                        "gross_pnl_inr": round(gross_pnl_inr, 2),
                        "net_pnl_inr": round(net_pnl_inr, 2),
                        "exit_reason": exit_reason,
                        "hold_bars": hold_bars,
                    })
                    active_position = None
                continue

            # Entry condition: Technical Gateway evaluation
            if not is_liquid_window or active_position is not None:
                continue

            # ADX trend filter: require stronger trend (ADX >= 25)
            if row["adx14"] < 25.0:
                continue

            # Multi-timeframe trend alignment (price, EMA9, EMA21, EMA50)
            bullish = (row["close"] > row["vwap"]) and (row["ema9"] > row["ema21"]) and (row["ema21"] > row["ema50"]) and (row["close"] > row["ema9"])
            bearish = (row["close"] < row["vwap"]) and (row["ema9"] < row["ema21"]) and (row["ema21"] < row["ema50"]) and (row["close"] < row["ema9"])

            if not (bullish or bearish):
                continue

            direction = "BULLISH" if bullish else "BEARISH"
            horizon = "POSITIONAL"  # let positional trades ride overnight to capture multi-day theta decay

            fut_px = row["close"]
            dte = 15
            t_years = dte / 365.0

            # Select strikes based on Black-76 deltas (target 0.18-0.25 delta short further OTM)
            opt_type = "PE" if direction == "BULLISH" else "CE"
            short_k = None
            hedge_k = None

            # Scan strikes in steps of step
            step_mult = -1 if direction == "BULLISH" else 1
            for k_step in range(2, 18):
                cand_k = fut_px + (step_mult * k_step * step)
                cand_k = round(cand_k / step) * step
                delta = black76_abs_delta(fut_px, cand_k, t_years, iv, opt_type)
                if 0.15 <= delta <= 0.25:
                    short_k = cand_k
                    hedge_k = short_k + (step_mult * 2 * step)
                    break

            if short_k is None or hedge_k is None:
                continue

            # Price spread
            s_entry = black76_price(fut_px, short_k, t_years, iv, opt_type)
            h_entry = black76_price(fut_px, hedge_k, t_years, iv, opt_type)
            net_credit = s_entry - h_entry
            width = abs(short_k - hedge_k)

            # Spread geometry check (min 0.15, max 0.40)
            if width <= 0 or not (0.15 <= (net_credit / width) <= 0.40):
                continue

            # Sizing (1 lot)
            active_position = {
                "symbol": sym,
                "direction": direction,
                "horizon": horizon,
                "entry_time": ts.isoformat(),
                "entry_idx": i,
                "entry_fut": fut_px,
                "short_k": short_k,
                "hedge_k": hedge_k,
                "net_credit": net_credit,
                "stop_cost": net_credit * (1.5 if horizon == "INTRADAY" else 2.0),
                "target_cost": net_credit * 0.35,
                "dte": dte,
                "lots": 1,
            }

    return pd.DataFrame(trades)


def main() -> int:
    df_trades = run_technical_backtest()
    out_file = Path("data/mcx_technical_backtest_report.csv")
    df_trades.to_csv(out_file, index=False)

    print("\n=======================================================")
    print("      MCX TECHNICAL-ONLY BACKTEST RESULTS (60-DAY)     ")
    print("=======================================================")
    total_trades = len(df_trades)
    if total_trades == 0:
        print("No trades generated with the given parameters.")
        return 0

    wins = df_trades[df_trades["net_pnl_inr"] > 0]
    losses = df_trades[df_trades["net_pnl_inr"] <= 0]
    win_rate = (len(wins) / total_trades) * 100.0
    total_net_pnl = df_trades["net_pnl_inr"].sum()
    avg_win = wins["net_pnl_inr"].mean() if len(wins) else 0.0
    avg_loss = losses["net_pnl_inr"].mean() if len(losses) else 0.0
    profit_factor = abs(wins["net_pnl_inr"].sum() / losses["net_pnl_inr"].sum()) if len(losses) and losses["net_pnl_inr"].sum() != 0 else float("inf")

    print(f"Total Trades Taken  : {total_trades}")
    print(f"Winning Trades      : {len(wins)} ({win_rate:.1f}%)")
    print(f"Losing Trades       : {len(losses)} ({100.0 - win_rate:.1f}%)")
    print(f"Total Net PnL (INR) : Rs {total_net_pnl:,.2f}")
    print(f"Average Win (INR)   : Rs {avg_win:,.2f}")
    print(f"Average Loss (INR)  : Rs {avg_loss:,.2f}")
    print(f"Profit Factor       : {profit_factor:.2f}")

    print("\n--- Breakdown by Commodity ---")
    by_sym = df_trades.groupby("symbol")["net_pnl_inr"].agg(["count", "sum", lambda s: (s > 0).mean() * 100.0])
    by_sym.columns = ["Trades", "Net PnL (INR)", "Win Rate (%)"]
    print(by_sym.to_string())

    print("\n--- Breakdown by Exit Reason ---")
    by_exit = df_trades.groupby("exit_reason")["net_pnl_inr"].agg(["count", "sum"])
    by_exit.columns = ["Count", "Net PnL (INR)"]
    print(by_exit.to_string())

    print(f"\nDetailed trade log saved to: {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
