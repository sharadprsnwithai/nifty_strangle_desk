"""Backtest: Weekly RSI(14) crossing 50 + 20 EMA High/Low Band + 200 EMA swing strategy on NIFTY 50 stocks.

Features:
- Downloads daily OHLCV for all 50 NIFTY 50 stocks and ^NSEI via yfinance.
- Zero-lookahead multi-timeframe alignment: completed weekly (W-FRI) RSI(14) is
  mapped strictly to trading days AFTER the weekly candle's final trading date.
- Compares signal variants (`exact_week`, `recent_4w`, `above_50`, `weekly_only`),
  optional ^NSEI > 200 EMA regime filter, and realistic NSE CNC delivery charges.
- Reports trade-level metrics, portfolio CAGR/Sharpe/MaxDD vs NIFTY 50,
  split-half out-of-sample stability, and top/bottom NIFTY 50 stocks.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

NIFTY_50_NS_SYMBOLS: Tuple[str, ...] = (
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJAJFINSV.NS", "BAJFINANCE.NS", "BEL.NS", "BHARTIARTL.NS",
    "BSE.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS", "INFY.NS",
    "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS",
    "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SHRIRAMFIN.NS", "SUNPHARMA.NS", "TATACONSUM.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "TMPV.NS", "TRENT.NS", "ULTRACEMCO.NS",
)


@dataclass(frozen=True)
class SwingBacktestConfig:
    """Configuration for the Weekly RSI(14) + 20 EMA H/L Band + 200 EMA swing backtest."""

    period: str = "10y"
    rsi_period: int = 14
    rsi_threshold: float = 50.0
    ema_band_period: int = 20
    ema_trend_period: int = 200
    rsi_mode: str = "recent_4w"  # "exact_week", "recent_4w", "above_50", "weekly_only"
    recent_weeks: int = 4
    use_nifty_regime: bool = False
    hard_sl_pct: float = 0.0
    max_slots: int = 10
    initial_capital: float = 1_000_000.0
    slippage_bps_per_side: float = 5.0
    rf_annual: float = 0.0


def compute_wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder RSI without lookahead."""
    s = series.astype(float)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)
    rs = avg_gain / avg_loss
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def compute_cnc_costs(
    entry_px: float,
    exit_px: float,
    qty: int,
    slippage_bps_per_side: float = 5.0,
) -> Tuple[float, float, float]:
    """Compute NSE CNC equity delivery gross PnL, charges+slippage, and net PnL."""
    if qty <= 0:
        return 0.0, 0.0, 0.0
    gross = (exit_px - entry_px) * qty
    buy_tv = entry_px * qty
    sell_tv = exit_px * qty
    tot_tv = buy_tv + sell_tv
    stt = 0.001 * tot_tv
    exchange = 0.0000297 * tot_tv
    sebi = 0.000001 * tot_tv
    stamp = 0.00015 * buy_tv
    gst = 0.18 * (exchange + sebi)
    dp_charge = 15.93
    slippage = tot_tv * (slippage_bps_per_side / 10_000.0)
    total_costs = stt + exchange + sebi + stamp + gst + dp_charge + slippage
    return round(gross, 2), round(total_costs, 2), round(gross - total_costs, 2)


def add_strategy_indicators(
    daily_df: pd.DataFrame,
    cfg: SwingBacktestConfig,
) -> pd.DataFrame:
    """Compute daily 20 EMA High/Low band, 200 EMA, and zero-lookahead weekly RSI(14)."""
    if daily_df.empty:
        return daily_df

    df = daily_df.copy()
    df["d"] = pd.to_datetime(df.index).tz_localize(None).astype("datetime64[ns]")
    df = df.sort_values("d").drop_duplicates(subset=["d"]).reset_index(drop=True)

    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].astype(float)

    df["ema20_high"] = df["High"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema20_low"] = df["Low"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    df["ema200"] = df["Close"].ewm(span=cfg.ema_trend_period, adjust=False).mean()

    # Resample to completed weekly bars; record actual last daily trading date in each week
    w_src = df.set_index("d")
    weekly = (
        w_src.resample("W-FRI")
        .agg(
            w_open=("Open", "first"),
            w_high=("High", "max"),
            w_low=("Low", "min"),
            w_close=("Close", "last"),
            last_trade_d=("Close", lambda s: s.index.max() if len(s) else pd.NaT),
        )
        .dropna(subset=["w_close", "last_trade_d"])
        .reset_index(drop=True)
    )
    weekly["w_rsi"] = compute_wilder_rsi(weekly["w_close"], cfg.rsi_period)
    weekly["prev_w_rsi"] = weekly["w_rsi"].shift(1)
    weekly["w_rsi_cross_up"] = (weekly["w_rsi"] > cfg.rsi_threshold) & (
        weekly["prev_w_rsi"] <= cfg.rsi_threshold
    )
    weekly["w_rsi_recent_cross"] = (
        weekly["w_rsi_cross_up"].rolling(cfg.recent_weeks, min_periods=1).max().astype(bool)
        & (weekly["w_rsi"] > cfg.rsi_threshold)
    )
    weekly["w_ema20_high"] = weekly["w_high"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    weekly["w_ema20_low"] = weekly["w_low"].ewm(span=cfg.ema_band_period, adjust=False).mean()
    weekly["w_ema200"] = weekly["w_close"].ewm(span=cfg.ema_trend_period, adjust=False).mean()
    # Available strictly on trading days AFTER the week's final trading bar closes
    weekly["available_from"] = (
        pd.to_datetime(weekly["last_trade_d"]) + pd.Timedelta(days=1)
    ).astype("datetime64[ns]")
    weekly["is_week_end"] = True

    df = pd.merge_asof(
        df.sort_values("d"),
        weekly[
            [
                "available_from",
                "w_close",
                "w_rsi",
                "w_rsi_cross_up",
                "w_rsi_recent_cross",
                "w_ema20_high",
                "w_ema20_low",
                "w_ema200",
            ]
        ].sort_values("available_from"),
        left_on="d",
        right_on="available_from",
        direction="backward",
    )
    # Mark exact first trading day of each new week (for weekly_only evaluation)
    df["new_week_start"] = df["available_from"].ne(df["available_from"].shift(1)) & df["available_from"].notna()
    df["next_open"] = df["Open"].shift(-1)
    df["next_d"] = df["d"].shift(-1)
    df["trade_date"] = df["d"].dt.date
    df["next_trade_date"] = df["next_d"].dt.date
    return df


def download_nifty50_data(
    symbols: Sequence[str] = NIFTY_50_NS_SYMBOLS,
    period: str = "10y",
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Download adjusted OHLCV data for NIFTY 50 stocks and ^NSEI benchmark via yfinance."""
    tickers = list(symbols) + ["^NSEI"]
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned an empty DataFrame.")

    stock_data: Dict[str, pd.DataFrame] = {}
    top_levels = set(raw.columns.get_level_values(0))
    for sym in symbols:
        if sym not in top_levels:
            continue
        sub = raw[sym][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close", "Open", "High", "Low"])
        if len(sub) >= 250:
            stock_data[sym] = sub

    nifty_df = raw["^NSEI"][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]) if "^NSEI" in top_levels else pd.DataFrame()
    return stock_data, nifty_df


def evaluate_entry_exit_flags(row: Any, cfg: SwingBacktestConfig, entry_px: float) -> Tuple[bool, bool, str]:
    """Evaluate entry and exit conditions uniformly for the configured rsi_mode."""
    if pd.isna(row.w_rsi) or pd.isna(row.ema200) or pd.isna(row.ema20_high) or pd.isna(row.ema20_low):
        return False, False, ""

    if cfg.rsi_mode == "weekly_only":
        if not bool(row.new_week_start):
            return False, False, ""
        rsi_ok = bool(row.w_rsi_recent_cross)
        entry_ok = (
            rsi_ok
            and float(row.w_close) > float(row.w_ema20_high)
            and float(row.w_close) > float(row.w_ema200)
        )
        exit_ok = float(row.w_close) < float(row.w_ema20_low)
        return entry_ok, exit_ok, "W_EMA20_LOW" if exit_ok else ""

    if cfg.rsi_mode == "exact_week":
        rsi_ok = bool(row.w_rsi_cross_up)
    elif cfg.rsi_mode == "recent_4w":
        rsi_ok = bool(row.w_rsi_recent_cross)
    elif cfg.rsi_mode == "above_50":
        rsi_ok = float(row.w_rsi) > cfg.rsi_threshold
    else:
        raise ValueError(f"Unsupported rsi_mode: {cfg.rsi_mode!r}")

    c = float(row.Close)
    entry_ok = rsi_ok and (c > float(row.ema20_high)) and (c > float(row.ema200))
    if c < float(row.ema20_low):
        return entry_ok, True, "EMA20_LOW"
    if cfg.hard_sl_pct > 0 and entry_px > 0 and c <= entry_px * (1.0 - cfg.hard_sl_pct):
        return entry_ok, True, "HARD_SL"
    return entry_ok, False, ""


def run_portfolio_backtest(
    prepared_stocks: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    cfg: SwingBacktestConfig,
) -> Dict[str, Any]:
    """Run an equal-slot daily portfolio backtest across NIFTY 50 stocks."""
    nifty_regime_map: Dict[date, bool] = {}
    nifty_close_map: Dict[date, float] = {}
    if not nifty_df.empty:
        ndf = nifty_df.copy()
        ndf["d"] = pd.to_datetime(ndf.index).tz_localize(None).date
        ndf["n_ema200"] = ndf["Close"].astype(float).ewm(span=cfg.ema_trend_period, adjust=False).mean()
        for row in ndf.itertuples(index=False):
            nifty_close_map[row.d] = float(row.Close)
            nifty_regime_map[row.d] = float(row.Close) > float(row.n_ema200)

    # Build date -> {sym: namedtuple} lookup after 220-bar indicator warmup
    by_date: Dict[date, Dict[str, Any]] = {}
    for sym, df in prepared_stocks.items():
        if len(df) <= 220:
            continue
        warm = df.iloc[220:]
        for row in warm.itertuples(index=False):
            by_date.setdefault(row.trade_date, {})[sym] = row

    all_dates = sorted(by_date.keys())
    cash = cfg.initial_capital
    holdings: Dict[str, Dict[str, Any]] = {}
    nav_rows: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    rf_daily = cfg.rf_annual / 252.0

    for d_val in all_dates:
        row_map = by_date[d_val]
        cash *= 1.0 + rf_daily
        for sym, pos in holdings.items():
            if sym in row_map:
                pos["last_px"] = float(row_map[sym].Close)
        nav = cash + sum(pos["qty"] * pos["last_px"] for pos in holdings.values())
        nav_rows.append({"date": d_val, "nav": nav, "nifty": nifty_close_map.get(d_val, np.nan)})

        # 1. Process exits (signal on close d_val -> fill on next_open)
        for sym in list(holdings.keys()):
            row = row_map.get(sym)
            if row is None or pd.isna(row.next_open):
                continue
            pos = holdings[sym]
            pos["hold_days"] += 1
            _, should_exit, exit_reason = evaluate_entry_exit_flags(row, cfg, pos["entry_px"])
            if should_exit:
                exit_px = float(row.next_open)
                holdings.pop(sym)
                gross, costs, net = compute_cnc_costs(
                    pos["entry_px"], exit_px, pos["qty"], cfg.slippage_bps_per_side
                )
                cash += exit_px * pos["qty"] - costs
                cap = pos["entry_px"] * pos["qty"]
                trades.append(
                    {
                        "symbol": sym.replace(".NS", ""),
                        "entry_date": pos["entry_date"],
                        "exit_date": row.next_trade_date,
                        "hold_days": pos["hold_days"],
                        "qty": pos["qty"],
                        "entry_px": round(pos["entry_px"], 2),
                        "exit_px": round(exit_px, 2),
                        "capital": round(cap, 2),
                        "gross_pnl": gross,
                        "costs": costs,
                        "net_pnl": net,
                        "ret_pct": round((net / cap) * 100.0, 2) if cap > 0 else 0.0,
                        "exit_reason": exit_reason,
                    }
                )

        # 2. Process entries
        if cfg.use_nifty_regime and not nifty_regime_map.get(d_val, True):
            continue
        slots = cfg.max_slots - len(holdings)
        if slots <= 0:
            continue

        cands: List[Tuple[float, str, Any]] = []
        for sym, row in row_map.items():
            if sym in holdings or pd.isna(row.next_open) or float(row.next_open) <= 0:
                continue
            should_enter, should_exit, _ = evaluate_entry_exit_flags(row, cfg, 0.0)
            if should_enter and not should_exit:
                # Rank ties by distance above 200 EMA (relative strength)
                score = (float(row.Close) / float(row.ema200)) - 1.0
                cands.append((score, sym, row))

        cands.sort(key=lambda x: x[0], reverse=True)
        est_nav = cash + sum(pos["qty"] * pos["last_px"] for pos in holdings.values())
        slot_budget = est_nav / float(cfg.max_slots)

        for _, sym, row in cands[:slots]:
            entry_px = float(row.next_open)
            qty = int(min(slot_budget, cash * 0.995) / entry_px)
            if qty <= 0:
                continue
            cash -= qty * entry_px
            holdings[sym] = {
                "qty": qty,
                "entry_px": entry_px,
                "last_px": entry_px,
                "entry_date": row.next_trade_date,
                "hold_days": 0,
            }

    return {
        "nav_df": pd.DataFrame(nav_rows),
        "trades_df": pd.DataFrame(trades),
    }


def summarize_backtest(
    res: Dict[str, Any],
    label: str,
    initial_capital: float = 1_000_000.0,
) -> Dict[str, Any]:
    """Compute portfolio and trade-level performance summary."""
    nav_df: pd.DataFrame = res["nav_df"]
    tdf: pd.DataFrame = res["trades_df"]
    if nav_df.empty or tdf.empty:
        return {"variant": label, "trades": 0}

    n0, n1 = float(nav_df["nav"].iloc[0]), float(nav_df["nav"].iloc[-1])
    days = (nav_df["date"].iloc[-1] - nav_df["date"].iloc[0]).days
    yrs = max(days / 365.25, 0.1)
    cagr = ((n1 / n0) ** (1.0 / yrs) - 1.0) * 100.0
    rets = nav_df["nav"].pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * math.sqrt(252.0)) if rets.std() > 0 else 0.0
    max_dd = ((nav_df["nav"].cummax() - nav_df["nav"]) / nav_df["nav"].cummax()).max() * 100.0

    nifty_s = nav_df["nifty"].dropna()
    b_cagr = (((float(nifty_s.iloc[-1]) / float(nifty_s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0) if len(nifty_s) > 10 else 0.0
    b_dd = (((nifty_s.cummax() - nifty_s) / nifty_s.cummax()).max() * 100.0) if len(nifty_s) > 10 else 0.0

    n_trades = len(tdf)
    wins = int((tdf["net_pnl"] > 0).sum())
    pos = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum())
    neg = float(abs(tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum()))
    pf = round(pos / neg, 2) if neg > 0 else 99.9

    return {
        "variant": label,
        "trades": n_trades,
        "win%": round(wins / n_trades * 100.0, 1),
        "avg_ret%": round(float(tdf["ret_pct"].mean()), 2),
        "hold_d": round(float(tdf["hold_days"].mean()), 1),
        "net_PF": pf,
        "net_PnL": round(float(tdf["net_pnl"].sum()), 0),
        "costs": round(float(tdf["costs"].sum()), 0),
        "CAGR%": round(cagr, 1),
        "Sharpe": round(sharpe, 2),
        "MaxDD%": round(float(max_dd), 1),
        "Nifty_CAGR%": round(b_cagr, 1),
        "Nifty_DD%": round(float(b_dd), 1),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NIFTY 50 Weekly RSI(14)>50 + 20 EMA Band + 200 EMA Swing Backtest")
    parser.add_argument("--period", default="10y", help="yfinance history period (default: 10y)")
    parser.add_argument("--slots", type=int, default=10, help="Max concurrent portfolio positions (default: 10)")
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="Initial capital in INR")
    parser.add_argument("--rf", type=float, default=0.0, help="Annual yield on idle cash (default: 0.0)")
    args = parser.parse_args(argv)

    print(f"Downloading {args.period} daily data for {len(NIFTY_50_NS_SYMBOLS)} NIFTY 50 stocks + ^NSEI...", flush=True)
    stock_data, nifty_df = download_nifty50_data(NIFTY_50_NS_SYMBOLS, period=args.period)
    print(f"Loaded {len(stock_data)} stocks | ^NSEI bars={len(nifty_df)}", flush=True)

    base_cfg = SwingBacktestConfig(period=args.period, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)
    prepared = {sym: add_strategy_indicators(df, base_cfg) for sym, df in stock_data.items()}

    variants = [
        ("01_ExactWeekCross_NoRegime", SwingBacktestConfig(period=args.period, rsi_mode="exact_week", use_nifty_regime=False, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)),
        ("02_Recent4WkCross_NoRegime", SwingBacktestConfig(period=args.period, rsi_mode="recent_4w", use_nifty_regime=False, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)),
        ("03_Recent4WkCross_NiftyRegime", SwingBacktestConfig(period=args.period, rsi_mode="recent_4w", use_nifty_regime=True, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)),
        ("04_WeeklyRSI_Above50_NoRegime", SwingBacktestConfig(period=args.period, rsi_mode="above_50", use_nifty_regime=False, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)),
        ("05_WeeklyRSI_Above50_NiftyRegime", SwingBacktestConfig(period=args.period, rsi_mode="above_50", use_nifty_regime=True, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)),
        ("06_WeeklyOnly_Recent4W_NoRegime", SwingBacktestConfig(period=args.period, rsi_mode="weekly_only", use_nifty_regime=False, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)),
        ("07_Recent4W_NiftyRegime_SL10", SwingBacktestConfig(period=args.period, rsi_mode="recent_4w", use_nifty_regime=True, hard_sl_pct=0.10, max_slots=args.slots, initial_capital=args.capital, rf_annual=args.rf)),
    ]

    summary_rows = []
    detail_results: Dict[str, Dict[str, Any]] = {}
    for label, cfg in variants:
        res = run_portfolio_backtest(prepared, nifty_df, cfg)
        detail_results[label] = res
        summary_rows.append(summarize_backtest(res, label, cfg.initial_capital))

    print("\n=== NIFTY 50: WEEKLY RSI(14)>50 + 20 EMA H/L BAND + 200 EMA SWING BACKTEST ===", flush=True)
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)

    # Split-half OOS and per-stock breakdown on the primary MTF variant (02 & 03)
    for pick in ("02_Recent4WkCross_NoRegime", "03_Recent4WkCross_NiftyRegime", "05_WeeklyRSI_Above50_NiftyRegime"):
        res = detail_results[pick]
        nav_df = res["nav_df"]
        tdf = res["trades_df"]
        if nav_df.empty or tdf.empty:
            continue
        mid_d = nav_df["date"].iloc[len(nav_df) // 2]
        h1_res = {"nav_df": nav_df[nav_df["date"] < mid_d], "trades_df": tdf[tdf["entry_date"] < mid_d]}
        h2_res = {"nav_df": nav_df[nav_df["date"] >= mid_d], "trades_df": tdf[tdf["entry_date"] >= mid_d]}
        print(f"\n--- {pick} Split-Half OOS (Midpoint: {mid_d}) ---", flush=True)
        print(pd.DataFrame([summarize_backtest(h1_res, "H1"), summarize_backtest(h2_res, "H2")]).to_string(index=False), flush=True)

    best_tdf = detail_results["03_Recent4WkCross_NiftyRegime"]["trades_df"]
    if not best_tdf.empty:
        by_sym = (
            best_tdf.groupby("symbol")
            .agg(trades=("net_pnl", "count"), win_pct=("net_pnl", lambda s: round((s > 0).mean() * 100.0, 1)), avg_ret=("ret_pct", "mean"), net_pnl=("net_pnl", "sum"))
            .sort_values("net_pnl", ascending=False)
        )
        print("\nTop 10 NIFTY 50 Stocks (03_Recent4WkCross_NiftyRegime):", flush=True)
        print(by_sym.head(10).round(2).to_string(), flush=True)
        print("\nBottom 10 NIFTY 50 Stocks:", flush=True)
        print(by_sym.tail(10).round(2).to_string(), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
