"""MCX Crude Oil Dual-Supertrend Options Buying Backtest.

Implements the deterministic 1H Dual-Supertrend + Volume + RSI + MACD system:
- ST_agg(ATR=11, mult=2.0) crossing above/below ST_con(ATR=7, mult=3.0)
- Volume > VolSMA(20), RSI(14) >= 60 (CE) / <= 40 (PE), MACD > 0 & hist > 0 (CE) / < 0 (PE)
- Delta ~0.42 strike selection (50-pt grid), even lots (Q = 2*N)
- 5-state machine (S0-S4) with TP1 (+50%, book 50%, SL->BE), TP2 (+120%),
  -35% hard SL, ST_agg flip exit, and T-1 23:00 IST expiry cutoff
- Exact MCX fee schedule & spread/impact fill model from backtest_mcx_vol_regime
"""
from __future__ import annotations

import argparse
import calendar
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.backtest_mcx_vol_regime import (
    MCX_SPECS,
    _bs_delta,
    _synth_quote,
    compute_fill_price,
    compute_order_charges,
)
from strategy.indicators import compute_rsi14
from strategy.options_model import black_76_price, compute_fractional_dte

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backtest.mcx_crude_dual_st")

_IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class CrudeDualStConfig:
    st_agg_period: int = 11
    st_agg_mult: float = 2.0
    st_con_period: int = 7
    st_con_mult: float = 3.0
    vol_sma_period: int = 20
    rsi_period: int = 14
    rsi_bull: float = 60.0
    rsi_bear: float = 40.0
    lots: int = 2  # Must be even (2 * N)
    hard_sl_mult: float = 0.65
    tp1_mult: float = 1.50
    tp2_mult: float = 2.20
    mode: str = "ALL_SESSIONS"  # ALL_SESSIONS or VOLATILITY_WINDOW


def compute_supertrend(df: pd.DataFrame, period: int, multiplier: float) -> Tuple[pd.Series, pd.Series]:
    """Standard Wilder ATR Supertrend returning (st_val, st_dir in {+1, -1})."""
    high = df["high"].astype(float).to_numpy()
    low = df["low"].astype(float).to_numpy()
    close = df["close"].astype(float).to_numpy()
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float), pd.Series(dtype=int)

    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()

    hl2 = 0.5 * (high + low)
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    upper = np.copy(upper_basic)
    lower = np.copy(lower_basic)
    st_val = np.zeros(n, dtype=float)
    st_dir = np.ones(n, dtype=int)

    for i in range(1, n):
        upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]

        if st_dir[i - 1] == 1:
            if close[i] < lower[i]:
                st_dir[i] = -1
                st_val[i] = upper[i]
            else:
                st_dir[i] = 1
                st_val[i] = lower[i]
        else:
            if close[i] > upper[i]:
                st_dir[i] = 1
                st_val[i] = lower[i]
            else:
                st_dir[i] = -1
                st_val[i] = upper[i]

    st_val[0] = lower[0]
    return pd.Series(st_val, index=df.index), pd.Series(st_dir, index=df.index)


def _resolve_crude_expiry(d: date) -> date:
    """Crude Oil monthly option expiry (~19th-20th business day; roll at T-1 23:00)."""
    def _exp_for_month(yr: int, mo: int) -> date:
        cand = date(yr, mo, min(19, calendar.monthrange(yr, mo)[1]))
        while cand.weekday() >= 5:
            cand -= timedelta(days=1)
        return cand

    exp0 = _exp_for_month(d.year, d.month)
    if d < exp0:
        return exp0
    ny, nm = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    return _exp_for_month(ny, nm)


def _session_gate_open(ts: datetime, mode: str) -> bool:
    if mode == "ALL_SESSIONS":
        return True
    # VOLATILITY_WINDOW: Wed 09:00 IST through Thu 12:00 IST (EIA window)
    wd = ts.weekday()
    if wd == 2 and ts.time() >= time(9, 0):
        return True
    if wd == 3 and ts.time() <= time(12, 0):
        return True
    return False


def _select_crude_strike(spot: float, dte: float, iv: float, opt_type: str, atr14: float) -> float:
    spec = MCX_SPECS["CRUDEOIL"]
    atm = round(spot / 50.0) * 50.0
    best_k = None
    best_err = 999.0
    for off in range(-8, 9):
        k = atm + off * 50.0
        if k <= 0:
            continue
        d = abs(_bs_delta(spot, k, dte, iv, opt_type))
        if 0.35 <= d <= 0.50 and abs(d - 0.42) < best_err:
            best_err = abs(d - 0.42)
            best_k = k
    if best_k is not None:
        return float(best_k)
    offset = 100.0 if atr14 > 80.0 else 50.0
    return float(atm + offset if opt_type == "CE" else max(50.0, atm - offset))


def run_crude_dual_st_backtest(
    df_1h: pd.DataFrame,
    cfg: Optional[CrudeDualStConfig] = None,
) -> Dict[str, Any]:
    """Run deterministic 1H Dual-Supertrend Options Buying backtest."""
    cfg = cfg or CrudeDualStConfig()
    if cfg.lots < 2 or cfg.lots % 2 != 0:
        raise ValueError("lots must be an even integer >= 2")

    spec = MCX_SPECS["CRUDEOIL"]
    df = df_1h.copy()
    ts_col = "date" if "date" in df.columns else df.columns[0]
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert(_IST).dt.tz_localize(None)
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)
    if len(df) < 35:
        return {"trades": [], "metrics": {"trades": 0, "net_pnl": 0.0}}

    st_agg_val, st_agg_dir = compute_supertrend(df, cfg.st_agg_period, cfg.st_agg_mult)
    st_con_val, st_con_dir = compute_supertrend(df, cfg.st_con_period, cfg.st_con_mult)
    df["st_agg_val"] = st_agg_val
    df["st_agg_dir"] = st_agg_dir
    df["st_con_val"] = st_con_val
    df["st_con_dir"] = st_con_dir
    df["vol_sma20"] = df["volume"].astype(float).rolling(cfg.vol_sma_period, min_periods=cfg.vol_sma_period).mean()
    df["rsi14"] = compute_rsi14(df["close"], cfg.rsi_period)

    ema12 = df["close"].astype(float).ewm(span=12, adjust=False).mean()
    ema26 = df["close"].astype(float).ewm(span=26, adjust=False).mean()
    df["macd_line"] = ema12 - ema26
    df["macd_sig"] = df["macd_line"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd_line"] - df["macd_sig"]

    prev_c = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            df["high"].astype(float) - df["low"].astype(float),
            (df["high"].astype(float) - prev_c).abs(),
            (df["low"].astype(float) - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.rolling(14, min_periods=14).mean()

    # Causal rolling 20-day realized vol on daily closes
    df["trade_date"] = df["dt"].dt.date
    daily_c = df.groupby("trade_date")["close"].last()
    daily_rv = (daily_c.pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0) * 1.05).shift(1).clip(0.18, 0.70)
    df["iv"] = df["trade_date"].map(daily_rv.to_dict()).fillna(0.32)

    state = "IDLE_FLAT"
    side = ""
    strike = 0.0
    expiry: Optional[date] = None
    p_entry = 0.0
    entry_dt: Optional[datetime] = None
    entry_fee = 0.0
    rem_lots = 0
    realized_partial_gross = 0.0
    partial_exit_fees = 0.0
    trades: List[Dict[str, Any]] = []

    def _close_legs(exit_lots: int, exit_px: float, exit_dt: datetime, reason: str, lam: float = 1.0) -> None:
        nonlocal realized_partial_gross, partial_exit_fees, rem_lots, state
        chg = compute_order_charges("SELL", exit_px, spec.lot_size, exit_lots)
        gross_leg = (exit_px - p_entry) * spec.lot_size * exit_lots
        realized_partial_gross += gross_leg
        partial_exit_fees += chg["total"]
        rem_lots -= exit_lots
        if rem_lots <= 0:
            total_fees = round(entry_fee + partial_exit_fees, 2)
            net_pnl = round(realized_partial_gross - total_fees, 2)
            trades.append(
                {
                    "date": str(entry_dt.date()) if entry_dt else "",
                    "opt_type": side,
                    "strike": strike,
                    "lots": cfg.lots,
                    "entry_time": entry_dt.strftime("%Y-%m-%d %H:%M") if entry_dt else "",
                    "exit_time": exit_dt.strftime("%Y-%m-%d %H:%M"),
                    "entry_price": round(p_entry, 2),
                    "exit_price": round(exit_px, 2),
                    "exit_reason": reason,
                    "gross_pnl": round(realized_partial_gross, 2),
                    "total_fees": total_fees,
                    "net_pnl": net_pnl,
                }
            )
            state = "COOLDOWN"

    for i in range(26, len(df) - 1):
        row = df.iloc[i]
        prev_row = df.iloc[i - 1]
        next_row = df.iloc[i + 1]
        bar_close_dt = row["dt"].to_pydatetime() + timedelta(hours=1)
        next_open_dt = next_row["dt"].to_pydatetime()
        iv = float(row["iv"])

        if state == "COOLDOWN":
            state = "IDLE_FLAT"
            continue

        if state in ("OPEN_FULL", "OPEN_RUNNER") and expiry is not None:
            # Forced expiry cutoff (T-1 23:00 IST)
            cutoff_dt = datetime.combine(expiry - timedelta(days=1), time(23, 0))
            if bar_close_dt >= cutoff_dt:
                dte_e = compute_fractional_dte(expiry, bar_close_dt)
                b, a, _ = _synth_quote(float(row["close"]), strike, dte_e, iv, side, spec)
                ex_px = compute_fill_price("SELL", b, a, spec.tick_size, rem_lots, lambda_vol=1.0)
                _close_legs(rem_lots, ex_px, bar_close_dt, "EXPIRY_CUTOFF")
                continue

            # Intrabar option price bounds (worst & best spot within bar)
            dte_b = compute_fractional_dte(expiry, bar_close_dt)
            worst_spot = float(row["low"]) if side == "CE" else float(row["high"])
            best_spot = float(row["high"]) if side == "CE" else float(row["low"])
            p_worst = black_76_price(worst_spot, strike, dte_b, iv, 0.065, side)
            p_best = black_76_price(best_spot, strike, dte_b, iv, 0.065, side)
            sl_level = cfg.hard_sl_mult * p_entry if state == "OPEN_FULL" else p_entry

            if state == "OPEN_FULL":
                if p_worst <= sl_level:
                    b, a, _ = _synth_quote(worst_spot, strike, dte_b, iv, side, spec)
                    ex_px = compute_fill_price("SELL", b, a, spec.tick_size, rem_lots, lambda_vol=1.5)
                    _close_legs(rem_lots, ex_px, bar_close_dt, "HARD_SL_35PCT")
                    continue
                if p_best >= cfg.tp1_mult * p_entry:
                    half = cfg.lots // 2
                    b, a, _ = _synth_quote(best_spot, strike, dte_b, iv, side, spec)
                    ex_px = compute_fill_price("SELL", b, a, spec.tick_size, half, lambda_vol=1.0)
                    _close_legs(half, ex_px, bar_close_dt, "TP1_50PCT")
                    state = "OPEN_RUNNER"
            elif state == "OPEN_RUNNER":
                if p_worst <= p_entry:
                    b, a, _ = _synth_quote(worst_spot, strike, dte_b, iv, side, spec)
                    ex_px = compute_fill_price("SELL", b, a, spec.tick_size, rem_lots, lambda_vol=1.0)
                    _close_legs(rem_lots, ex_px, bar_close_dt, "BREAKEVEN_SL")
                    continue
                if p_best >= cfg.tp2_mult * p_entry:
                    b, a, _ = _synth_quote(best_spot, strike, dte_b, iv, side, spec)
                    ex_px = compute_fill_price("SELL", b, a, spec.tick_size, rem_lots, lambda_vol=1.0)
                    _close_legs(rem_lots, ex_px, bar_close_dt, "TP2_120PCT")
                    continue

            # Structural invalidation on 1H close
            if (side == "CE" and int(row["st_agg_dir"]) == -1) or (side == "PE" and int(row["st_agg_dir"]) == 1):
                b, a, _ = _synth_quote(float(row["close"]), strike, dte_b, iv, side, spec)
                ex_px = compute_fill_price("SELL", b, a, spec.tick_size, rem_lots, lambda_vol=1.0)
                _close_legs(rem_lots, ex_px, bar_close_dt, "ST_AGG_FLIP")
            continue

        # IDLE_FLAT
        if not _session_gate_open(bar_close_dt, cfg.mode):
            continue
        if pd.isna(row["vol_sma20"]) or pd.isna(row["atr14"]):
            continue
        if float(row["volume"]) <= float(row["vol_sma20"]):
            continue

        bull_cross = (
            int(row["st_agg_dir"]) == 1
            and float(row["st_agg_val"]) > float(row["st_con_val"])
            and (float(prev_row["st_agg_val"]) <= float(prev_row["st_con_val"]) or int(prev_row["st_agg_dir"]) == -1)
        )
        bear_cross = (
            int(row["st_agg_dir"]) == -1
            and float(row["st_agg_val"]) < float(row["st_con_val"])
            and (float(prev_row["st_agg_val"]) >= float(prev_row["st_con_val"]) or int(prev_row["st_agg_dir"]) == 1)
        )

        sig_side = ""
        if (
            bull_cross
            and float(row["rsi14"]) >= cfg.rsi_bull
            and float(row["macd_line"]) > 0
            and float(row["macd_hist"]) > 0
        ):
            sig_side = "CE"
        elif (
            bear_cross
            and float(row["rsi14"]) <= cfg.rsi_bear
            and float(row["macd_line"]) < 0
            and float(row["macd_hist"]) < 0
        ):
            sig_side = "PE"

        if not sig_side:
            continue

        # Fill at next bar open
        next_spot = float(next_row["open"])
        expiry = _resolve_crude_expiry(next_open_dt.date())
        dte_ent = compute_fractional_dte(expiry, next_open_dt)
        strike = _select_crude_strike(next_spot, dte_ent, iv, sig_side, float(row["atr14"]))
        b, a, mid = _synth_quote(next_spot, strike, dte_ent, iv, sig_side, spec)
        if mid <= 0 or (a - b) / mid > 0.03:
            continue
        p_entry = compute_fill_price("BUY", b, a, spec.tick_size, cfg.lots, lambda_vol=1.0)
        entry_fee = compute_order_charges("BUY", p_entry, spec.lot_size, cfg.lots)["total"]
        side = sig_side
        entry_dt = next_open_dt
        rem_lots = cfg.lots
        realized_partial_gross = 0.0
        partial_exit_fees = 0.0
        state = "OPEN_FULL"

    if not trades:
        return {"trades": [], "metrics": {"mode": cfg.mode, "trades": 0, "net_pnl": 0.0}}

    tdf = pd.DataFrame(trades)
    wins = int((tdf["net_pnl"] > 0).sum())
    gw = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum())
    gl = abs(float(tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum()))
    cum = np.cumsum(tdf["net_pnl"].values)
    max_dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum))
    return {
        "trades": trades,
        "metrics": {
            "mode": cfg.mode,
            "trades": len(tdf),
            "wins": wins,
            "losses": len(tdf) - wins,
            "win_rate_pct": round(wins / len(tdf) * 100.0, 1),
            "gross_pnl": round(float(tdf["gross_pnl"].sum()), 2),
            "total_fees": round(float(tdf["total_fees"].sum()), 2),
            "net_pnl": round(float(tdf["net_pnl"].sum()), 2),
            "profit_factor": round(gw / gl, 2) if gl > 0 else 99.99,
            "max_drawdown": round(max_dd, 2),
        },
    }


def fetch_crude_1h_inr(period: str = "1y", usdinr: float = 85.0) -> pd.DataFrame:
    """Fetch CL=F 1H bars from yfinance, convert to IST and INR/bbl, filter MCX hours."""
    import yfinance as yf

    raw = yf.download("CL=F", period=period, interval="1h", progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    df = raw.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
    df["date"] = pd.to_datetime(df[ts_col]).dt.tz_convert(_IST)
    for col in ("Open", "High", "Low", "Close"):
        df[col.lower()] = df[col].astype(float) * usdinr
    df["volume"] = df["Volume"].astype(float)
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    t = df["date"].dt.time
    df = df[(t >= time(9, 0)) & (t <= time(23, 30))].reset_index(drop=True)
    return df


def main(args: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest MCX Crude Oil Dual-Supertrend Options Buying")
    parser.add_argument("--period", default="1y")
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument("--out-csv", type=Path, default=Path("data/mcx_crude_dual_st_1y.csv"))
    parsed = parser.parse_args(args)

    df_1h = fetch_crude_1h_inr(period=parsed.period)
    for mode in ("ALL_SESSIONS", "VOLATILITY_WINDOW"):
        res = run_crude_dual_st_backtest(df_1h, CrudeDualStConfig(lots=parsed.lots, mode=mode))
        print(f"\n=== MCX CRUDEOIL Dual-Supertrend ({mode}, {parsed.lots} Lots, 1Y CL=F->INR) ===")
        print(tabulate([res["metrics"]], headers="keys", tablefmt="github", floatfmt=".2f"))
        if res["trades"] and mode == "ALL_SESSIONS":
            tdf = pd.DataFrame(res["trades"])
            tdf["month"] = pd.to_datetime(tdf["date"]).dt.to_period("M").astype(str)
            print("\n=== Month-by-Month PnL (ALL_SESSIONS) ===")
            print(tabulate(tdf.groupby("month")["net_pnl"].agg(["count", "sum", "mean"]).reset_index(), headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))
            print("\n=== Exit Reasons ===")
            print(tabulate(tdf.groupby("exit_reason")["net_pnl"].agg(["count", "sum", "mean"]).reset_index(), headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))
            parsed.out_csv.parent.mkdir(parents=True, exist_ok=True)
            tdf.to_csv(parsed.out_csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
