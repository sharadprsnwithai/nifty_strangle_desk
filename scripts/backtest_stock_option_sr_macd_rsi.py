"""Stock Option Buying Strategy & 1-Year Backtest (Support/Resistance + MACD + RSI).

Evaluates 15-minute F&O stock bars (``data/cache_15m_1y/*.parquet``):
- Support / Resistance: Prior-N-bar Swing High (Resistance) & Swing Low (Support)
  with volume expansion (>= 1.5x 20-bar average volume).
- MACD (12, 26, 9): Histogram > 0 and rising for Calls; < 0 and falling for Puts.
- RSI (14): 55 <= RSI <= 72 for Calls (momentum without overbought exhaustion);
  28 <= RSI <= 45 for Puts (momentum without oversold exhaustion).
- Monthly expiry Black-76 pricing using each stock's rolling 20-day realized
  volatility (+10% VRP buffer), rolling to next month when DTE <= 3.
- Risk-managed exits: -25% SL, +60% Target, +25%/15% Trailing Stop, or EOD / Max Hold.
"""
from __future__ import annotations

import argparse
import calendar
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.backtest_option_buying_v1 import _calculate_option_buy_costs
from strategy.indicators import compute_rsi14
from strategy.options_model import black_76_price, compute_fractional_dte

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.stock_sr_macd_rsi")


@dataclass(frozen=True)
class StockOptionSRConfig:
    """Parameters for the S/R + MACD + RSI stock option buying strategy."""

    sr_lookback_bars: int = 20  # 20 x 15m = 5 hours (~1 trading day swing high/low)
    vol_ma_bars: int = 20
    vol_mult: float = 1.5
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    rsi_call_min: float = 55.0
    rsi_call_max: float = 72.0
    rsi_put_min: float = 28.0
    rsi_put_max: float = 45.0

    # Session & holding
    entry_start: time = time(9, 30)
    entry_cutoff: time = time(14, 30)
    eod_exit: time = time(15, 15)
    intraday_only: bool = True
    max_hold_bars: int = 24
    min_dte_roll: int = 3

    # Option pricing & risk
    capital_per_trade_inr: float = 50000.0
    opt_sl_pct: float = 25.0
    opt_tgt_pct: float = 60.0
    trail_activate_pct: float = 25.0
    trail_pct: float = 15.0
    slippage_pct_of_prem: float = 0.005  # 0.5% per leg bid-ask spread for stock options
    r: float = 0.065
    vrp_mult: float = 1.10
    iv_floor: float = 0.20
    iv_cap: float = 0.65


def resolve_monthly_expiry(trade_date: date, min_dte: int = 3) -> date:
    """Return last Tuesday (NSE post-Aug-2025) or Thursday of month, rolling if DTE <= min_dte."""
    target_wd = 3 if trade_date <= date(2025, 8, 28) else 1

    def _last_wd(yr: int, mo: int) -> date:
        last_day = calendar.monthrange(yr, mo)[1]
        d = date(yr, mo, last_day)
        while d.weekday() != target_wd:
            d -= timedelta(days=1)
        return d

    exp = _last_wd(trade_date.year, trade_date.month)
    if (exp - trade_date).days <= min_dte:
        ny, nm = (trade_date.year + 1, 1) if trade_date.month == 12 else (trade_date.year, trade_date.month + 1)
        exp = _last_wd(ny, nm)
    return exp


def compute_sr_macd_rsi(df_15m: pd.DataFrame, cfg: StockOptionSRConfig) -> pd.DataFrame:
    """Compute causal Support/Resistance, Volume ratio, MACD(12,26,9), RSI(14), and rolling IV."""
    df = df_15m.copy()
    ts_col = "date" if "date" in df.columns else df.columns[0]
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_localize(None)
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    # Prior-N-bar Resistance & Support (shifted by 1 to prevent lookahead)
    df["resistance"] = high.rolling(cfg.sr_lookback_bars, min_periods=cfg.sr_lookback_bars).max().shift(1)
    df["support"] = low.rolling(cfg.sr_lookback_bars, min_periods=cfg.sr_lookback_bars).min().shift(1)
    df["vol_ma"] = vol.rolling(cfg.vol_ma_bars, min_periods=cfg.vol_ma_bars).mean().shift(1)

    # MACD (12, 26, 9)
    ema_fast = close.ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.macd_slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=cfg.macd_signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_hist_prev"] = df["macd_hist"].shift(1)

    # RSI (14)
    df["rsi"] = compute_rsi14(close, cfg.rsi_period)

    # Rolling 20-day realized vol (causal, using prior daily closes)
    df["trade_date"] = df["dt"].dt.date
    daily_close = df.groupby("trade_date")["close"].last()
    daily_ret = daily_close.pct_change()
    daily_rv = (daily_ret.rolling(20, min_periods=10).std() * np.sqrt(252.0) * cfg.vrp_mult).shift(1)
    daily_rv = daily_rv.clip(lower=cfg.iv_floor, upper=cfg.iv_cap).fillna(0.28)
    df["iv"] = df["trade_date"].map(daily_rv.to_dict()).fillna(0.28)
    return df


def backtest_single_stock(
    symbol: str,
    df_15m: pd.DataFrame,
    cfg: Optional[StockOptionSRConfig] = None,
) -> List[Dict[str, Any]]:
    """Run S/R + MACD + RSI option-buying backtest on a single stock's 15m bars."""
    cfg = cfg or StockOptionSRConfig()
    df = compute_sr_macd_rsi(df_15m, cfg)
    if df.empty:
        return []

    trades: List[Dict[str, Any]] = []
    in_trade = False
    opt_type = ""
    strike = 0.0
    expiry: Optional[date] = None
    entry_dt: Optional[datetime] = None
    entry_spot = 0.0
    entry_prem = 0.0
    peak_prem = 0.0
    qty = 0
    bars_held = 0
    last_trade_date: Optional[date] = None
    traded_today = False

    for _, row in df.iterrows():
        bar_close_dt = row["dt"].to_pydatetime() + timedelta(minutes=15)
        bar_date = row["trade_date"]
        bar_t = bar_close_dt.time()
        close_px = float(row["close"])
        iv = float(row["iv"])

        if last_trade_date != bar_date:
            last_trade_date = bar_date
            traded_today = False

        if in_trade and expiry is not None and entry_dt is not None:
            bars_held += 1
            dte = compute_fractional_dte(expiry, bar_close_dt)
            cur_prem = black_76_price(close_px, strike, dte, iv, cfg.r, opt_type)
            peak_prem = max(peak_prem, cur_prem)

            exit_reason = ""
            if cfg.intraday_only and bar_t >= cfg.eod_exit:
                exit_reason = "EOD_EXIT"
            elif cur_prem <= entry_prem * (1.0 - cfg.opt_sl_pct / 100.0):
                exit_reason = "SL_HIT"
            elif cur_prem >= entry_prem * (1.0 + cfg.opt_tgt_pct / 100.0):
                exit_reason = "TGT_HIT"
            elif (
                peak_prem >= entry_prem * (1.0 + cfg.trail_activate_pct / 100.0)
                and cur_prem <= peak_prem * (1.0 - cfg.trail_pct / 100.0)
            ):
                exit_reason = "TRAIL_STOP"
            elif bars_held >= cfg.max_hold_bars:
                exit_reason = "TIME_STOP"

            if exit_reason:
                slip_per_sh = max(0.05, ((entry_prem + cur_prem) * 0.5) * cfg.slippage_pct_of_prem)
                costs = _calculate_option_buy_costs(entry_prem, cur_prem, qty, slippage_per_share=slip_per_sh)
                trades.append(
                    {
                        "symbol": symbol,
                        "date": str(entry_dt.date()),
                        "opt_type": opt_type,
                        "strike": strike,
                        "entry_time": entry_dt.strftime("%Y-%m-%d %H:%M"),
                        "exit_time": bar_close_dt.strftime("%Y-%m-%d %H:%M"),
                        "entry_spot": round(entry_spot, 2),
                        "exit_spot": round(close_px, 2),
                        "entry_price": round(entry_prem, 2),
                        "exit_price": round(cur_prem, 2),
                        "qty": qty,
                        "bars_held": bars_held,
                        "exit_reason": exit_reason,
                        "gross_pnl": costs["gross_pnl"],
                        "total_costs": costs["total_costs"],
                        "net_pnl": costs["net_pnl"],
                    }
                )
                in_trade = False
            continue

        # Entry evaluation (max 1 trade per stock per day)
        if traded_today or bar_t < cfg.entry_start or bar_t >= cfg.entry_cutoff:
            continue
        res_lvl = row["resistance"]
        sup_lvl = row["support"]
        vol_ma = row["vol_ma"]
        if pd.isna(res_lvl) or pd.isna(sup_lvl) or pd.isna(vol_ma) or vol_ma <= 0:
            continue
        if float(row["volume"]) < cfg.vol_mult * float(vol_ma):
            continue

        macd = float(row["macd"])
        macd_sig = float(row["macd_signal"])
        hist = float(row["macd_hist"])
        hist_prev = float(row["macd_hist_prev"]) if not pd.isna(row["macd_hist_prev"]) else hist
        rsi = float(row["rsi"])

        call_ok = (
            close_px > float(res_lvl)
            and macd > macd_sig
            and hist > 0
            and hist > hist_prev
            and cfg.rsi_call_min <= rsi <= cfg.rsi_call_max
        )
        put_ok = (
            close_px < float(sup_lvl)
            and macd < macd_sig
            and hist < 0
            and hist < hist_prev
            and cfg.rsi_put_min <= rsi <= cfg.rsi_put_max
        )
        if not (call_ok or put_ok):
            continue

        opt_type = "CE" if call_ok else "PE"
        expiry = resolve_monthly_expiry(bar_date, min_dte=cfg.min_dte_roll)
        # ATM strike rounded to ~1% step for generic stock strike grid
        step = max(1.0, round(close_px * 0.01 / 5.0) * 5.0 if close_px >= 500 else 5.0)
        strike = round(close_px / step) * step
        dte = compute_fractional_dte(expiry, bar_close_dt)
        entry_prem = max(black_76_price(close_px, strike, dte, iv, cfg.r, opt_type), 1.0)
        qty = max(1, int(cfg.capital_per_trade_inr // entry_prem))
        entry_dt = bar_close_dt
        entry_spot = close_px
        peak_prem = entry_prem
        bars_held = 0
        in_trade = True
        traded_today = True

    return trades


def main(args: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest Stock Option Buying (S/R + MACD + RSI)")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache_15m_1y"))
    parser.add_argument("--swing", action="store_true", help="Allow multi-day swing holds (disable intraday EOD exit)")
    parser.add_argument("--out-csv", type=Path, default=Path("data/stock_option_sr_macd_rsi_1y.csv"))
    parsed = parser.parse_args(args)

    cfg = StockOptionSRConfig(intraday_only=not parsed.swing, max_hold_bars=40 if parsed.swing else 24)
    all_trades: List[Dict[str, Any]] = []
    files = sorted(p for p in parsed.cache_dir.glob("*_15m.parquet") if not p.name.startswith("BANKNIFTY"))
    for p in files:
        sym = p.stem.replace("_15m", "")
        df = pd.read_parquet(p)
        all_trades.extend(backtest_single_stock(sym, df, cfg=cfg))

    if not all_trades:
        print("No trades generated.")
        return 0

    tdf = pd.DataFrame(all_trades).sort_values("entry_time").reset_index(drop=True)
    wins = int((tdf["net_pnl"] > 0).sum())
    losses = int((tdf["net_pnl"] <= 0).sum())
    gross_win = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum())
    gross_loss = abs(float(tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum()))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 99.99
    cum = np.cumsum(tdf["net_pnl"].values)
    max_dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum))

    summary = {
        "stocks": len(files),
        "trades": len(tdf),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wins / len(tdf) * 100.0, 1),
        "gross_pnl": round(float(tdf["gross_pnl"].sum()), 2),
        "total_costs": round(float(tdf["total_costs"].sum()), 2),
        "net_pnl": round(float(tdf["net_pnl"].sum()), 2),
        "profit_factor": pf,
        "max_drawdown": round(max_dd, 2),
        "avg_net_per_trade": round(float(tdf["net_pnl"].mean()), 2),
    }

    tdf["month"] = pd.to_datetime(tdf["date"]).dt.to_period("M").astype(str)
    m_rows = []
    c_net = 0.0
    for mo, grp in tdf.groupby("month", sort=True):
        net = float(grp["net_pnl"].sum())
        c_net += net
        m_rows.append(
            {
                "month": mo,
                "trades": len(grp),
                "wins": int((grp["net_pnl"] > 0).sum()),
                "win_pct": round((grp["net_pnl"] > 0).mean() * 100.0, 1),
                "gross_pnl": round(float(grp["gross_pnl"].sum()), 2),
                "costs": round(float(grp["total_costs"].sum()), 2),
                "net_pnl": round(net, 2),
                "cum_net_pnl": round(c_net, 2),
            }
        )

    mode_lbl = "Multi-Day Swing" if parsed.swing else "Intraday"
    print(f"\n=== Stock Option Buying (S/R + MACD + RSI, {mode_lbl}, {len(files)} Stocks, 1Y) ===")
    print(tabulate([summary], headers="keys", tablefmt="github", floatfmt=".2f"))
    print("\n=== Month-by-Month PnL ===")
    print(tabulate(m_rows, headers="keys", tablefmt="github", floatfmt=".2f"))
    print("\n=== Exit Reason Breakdown ===")
    ex_df = tdf.groupby("exit_reason")["net_pnl"].agg(["count", "sum", "mean"]).reset_index()
    print(tabulate(ex_df, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

    parsed.out_csv.parent.mkdir(parents=True, exist_ok=True)
    tdf.to_csv(parsed.out_csv, index=False)
    logger.info("Saved %d trades to %s", len(tdf), parsed.out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
