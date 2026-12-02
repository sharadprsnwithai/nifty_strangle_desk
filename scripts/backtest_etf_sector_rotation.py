"""Backtest NSE ETF Sector Rotation (Dual Momentum) vs NIFTYBEES Buy & Hold."""
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT_DIR / "data" / "nse_sector_etfs_daily.parquet"

SECTOR_ETFS = [
    "BANKBEES.NS",
    "ITBEES.NS",
    "PHARMABEES.NS",
    "AUTOBEES.NS",
    "PSUBNKBEES.NS",
    "INFRABEES.NS",
    "CPSEETF.NS",
    "CONSUMBEES.NS",
]
DEFENSIVE_ETF = "GOLDBEES.NS"
BENCHMARK_ETF = "NIFTYBEES.NS"


def load_etf_prices(force_download: bool = False) -> pd.DataFrame:
    if CACHE_PATH.exists() and not force_download:
        return pd.read_parquet(CACHE_PATH)

    tickers = SECTOR_ETFS + [DEFENSIVE_ETF, BENCHMARK_ETF]
    raw = yf.download(tickers, start="2020-01-01", progress=False, auto_adjust=True)
    closes = raw["Close"].copy()
    closes = closes.dropna(how="all").sort_index()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    closes.to_parquet(CACHE_PATH)
    return closes


def compute_metrics(equity: pd.Series, turnover_events: int, total_days: int) -> Dict[str, float]:
    rets = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 0.1)
    total_ret = (equity.iloc[-1] / equity.iloc[0]) - 1.0
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0

    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    max_dd = float(dd.min())

    ann_vol = float(rets.std() * np.sqrt(252)) if len(rets) > 1 else 0.0
    sharpe = float((rets.mean() * 252 - 0.065) / ann_vol) if ann_vol > 0 else 0.0
    calmar = abs(cagr / max_dd) if max_dd < 0 else 0.0

    return {
        "final_val": float(equity.iloc[-1]),
        "total_ret_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_dd_pct": max_dd * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe": sharpe,
        "calmar": calmar,
        "trades": turnover_events,
    }


def run_rotation(
    prices: pd.DataFrame,
    start_date: str = "2021-01-01",
    top_n: int = 2,
    rebal_days: int = 21,
    sma_window: Optional[int] = 50,
    use_gold_defensive: bool = True,
    one_way_cost_pct: float = 0.0015,  # 0.15% per side (STT + stamp + exchange + ETF iNAV slippage)
    initial_capital: float = 1_000_000.0,
) -> Tuple[pd.Series, int, Dict[str, float]]:
    df = prices.copy().ffill()
    dates = df.index[df.index >= pd.Timestamp(start_date)]

    daily_cash_ret = (1.0 + 0.065) ** (1.0 / 252.0) - 1.0
    weights: Dict[str, float] = {"CASH": 1.0}
    equity_vals: List[float] = []
    equity_dates: List[pd.Timestamp] = []
    cur_eq = initial_capital
    trade_count = 0

    for idx_i, dt in enumerate(dates):
        pos_in_full = df.index.get_loc(dt)

        # Apply daily return from previous day's weights
        if idx_i > 0:
            prev_dt = dates[idx_i - 1]
            day_ret = 0.0
            for asset, w in weights.items():
                if asset == "CASH":
                    day_ret += w * daily_cash_ret
                else:
                    p0 = df.loc[prev_dt, asset]
                    p1 = df.loc[dt, asset]
                    if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                        day_ret += w * ((p1 / p0) - 1.0)
            cur_eq *= (1.0 + day_ret)

        # Rebalance check (uses data strictly up to dt close)
        if idx_i % rebal_days == 0 and pos_in_full >= 130:
            hist = df.iloc[: pos_in_full + 1]
            scored: List[Tuple[float, str]] = []

            for sym in SECTOR_ETFS:
                s = hist[sym].dropna()
                if len(s) < 130:
                    continue
                cur_px = float(s.iloc[-1])
                if sma_window is not None:
                    sma_val = float(s.iloc[-sma_window:].mean())
                    if cur_px <= sma_val:
                        continue

                r3m = (cur_px / float(s.iloc[-63])) - 1.0
                r6m = (cur_px / float(s.iloc[-126])) - 1.0
                vol60 = float(s.pct_change().iloc[-60:].std() * np.sqrt(252))
                if vol60 <= 0 or np.isnan(vol60):
                    continue
                score = (0.5 * r3m + 0.5 * r6m) / vol60
                scored.append((score, sym))

            scored.sort(reverse=True)
            selected = [sym for _, sym in scored[:top_n]]

            new_weights: Dict[str, float] = {}
            slot_w = 1.0 / top_n
            for sym in selected:
                new_weights[sym] = new_weights.get(sym, 0.0) + slot_w

            rem_slots = top_n - len(selected)
            if rem_slots > 0:
                rem_w = rem_slots * slot_w
                if use_gold_defensive:
                    g = hist[DEFENSIVE_ETF].dropna()
                    g_sma = float(g.iloc[-(sma_window or 50):].mean()) if len(g) >= (sma_window or 50) else 0.0
                    if len(g) > 0 and float(g.iloc[-1]) > g_sma:
                        new_weights[DEFENSIVE_ETF] = new_weights.get(DEFENSIVE_ETF, 0.0) + rem_w
                    else:
                        new_weights["CASH"] = new_weights.get("CASH", 0.0) + rem_w
                else:
                    new_weights["CASH"] = new_weights.get("CASH", 0.0) + rem_w

            # Compute turnover cost (excluding CASH)
            all_assets = set(weights.keys()) | set(new_weights.keys())
            traded_weight = sum(
                abs(new_weights.get(a, 0.0) - weights.get(a, 0.0))
                for a in all_assets
                if a != "CASH"
            )
            if traded_weight > 1e-6:
                cur_eq *= (1.0 - traded_weight * one_way_cost_pct)
                trade_count += sum(
                    1 for a in all_assets if a != "CASH" and abs(new_weights.get(a, 0.0) - weights.get(a, 0.0)) > 1e-6
                )
            weights = new_weights

        equity_vals.append(cur_eq)
        equity_dates.append(dt)

    return pd.Series(equity_vals, index=equity_dates), trade_count, weights


def main() -> None:
    prices = load_etf_prices()
    start_date = "2021-01-01"
    bench_s = prices.loc[prices.index >= pd.Timestamp(start_date), BENCHMARK_ETF].ffill()
    bench_eq = (bench_s / bench_s.iloc[0]) * 1_000_000.0

    configs = [
        ("Benchmark: NIFTYBEES Buy & Hold", None),
        ("V1: Monthly Top-2 | 50-DMA | Gold/Cash Def", dict(top_n=2, rebal_days=21, sma_window=50, use_gold_defensive=True)),
        ("V2: Bi-Weekly Top-2 | 100-DMA | Gold/Cash Def", dict(top_n=2, rebal_days=10, sma_window=100, use_gold_defensive=True)),
        ("V3: Monthly Top-3 | 50-DMA | Gold/Cash Def", dict(top_n=3, rebal_days=21, sma_window=50, use_gold_defensive=True)),
        ("V4: Monthly Top-2 | No Trend Filter (Always In)", dict(top_n=2, rebal_days=21, sma_window=None, use_gold_defensive=False)),
    ]

    rows = []
    eq_map: Dict[str, pd.Series] = {}
    last_weights: Dict[str, float] = {}

    for name, kw in configs:
        if kw is None:
            eq = bench_eq
            trades = 1
        else:
            eq, trades, w = run_rotation(prices, start_date=start_date, **kw)
            if name.startswith("V1:"):
                last_weights = w
        eq_map[name] = eq
        m = compute_metrics(eq, trades, len(eq))
        rows.append([
            name,
            f"Rs. {m['final_val']:,.0f}",
            f"{m['total_ret_pct']:+.1f}%",
            f"{m['cagr_pct']:.2f}%",
            f"{m['max_dd_pct']:.2f}%",
            f"{m['ann_vol_pct']:.1f}%",
            f"{m['sharpe']:.2f}",
            f"{m['calmar']:.2f}",
            m["trades"],
        ])

    print(f"NSE ETF Sector Rotation Backtest ({bench_eq.index[0].date()} to {bench_eq.index[-1].date()}) | Capital=Rs. 10,00,000 | Friction=0.15%/side\n")
    print(tabulate(
        rows,
        headers=["Strategy", "Final Value", "Total Ret", "CAGR", "Max DD", "Vol", "Sharpe", "Calmar", "Rebal Legs"],
        tablefmt="github",
    ))

    # Year-by-year returns
    print("\nYear-by-Year Return (%):")
    yr_rows = []
    years = sorted(set(bench_eq.index.year))
    for name, eq in eq_map.items():
        y_rets = []
        for y in years:
            sub = eq[eq.index.year == y]
            if len(sub) < 2:
                y_rets.append("-")
            else:
                prev_sub = eq[eq.index.year < y]
                base = float(prev_sub.iloc[-1]) if len(prev_sub) > 0 else float(sub.iloc[0])
                r = ((float(sub.iloc[-1]) / base) - 1.0) * 100.0
                y_rets.append(f"{r:+.1f}%")
        yr_rows.append([name] + y_rets)
    print(tabulate(yr_rows, headers=["Strategy"] + [str(y) for y in years], tablefmt="github"))

    print("\nLatest V1 Allocation as of", bench_eq.index[-1].date(), ":")
    for k, v in last_weights.items():
        print(f"  - {k}: {v * 100:.0f}%")


if __name__ == "__main__":
    main()
