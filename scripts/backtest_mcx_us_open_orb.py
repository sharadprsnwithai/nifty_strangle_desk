"""MCX US-Open Breakout Momentum Backtester (GOLDM, SILVERM, CRUDEM).

Strategy (#4 - US-Open ORB):
- Build the Pre-US Opening Range (OR) over [07:30 ET, 09:30 ET) (~17:00-19:00 IST
  in EDT / 18:00-20:00 IST in EST).
- After US market open (09:30 ET) and before cutoff (11:30 ET), take at most 1
  breakout trade per day when a bar closes above OR_high (LONG / Buy ATM CE) or
  below OR_low (SHORT / Buy ATM PE).
- Supports two execution modes:
  - ``FUTURES``: Mini futures with stop-loss at OR midpoint, 2.0R target, and
    23:00 IST square-off.
  - ``OPTIONS``: Long ATM option (Black-76 + rolling 20d HV) with -35% premium
    stop-loss, +70% (2R) target, and 23:00 IST square-off.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.backtest_mcx_supertrend_hourly import (
    MCX_MINI_CONFIGS,
    _normalize_ist_bars,
    fetch_mcx_bars,
    resolve_mcx_monthly_expiry,
    resolve_us_open_ist,
)
from scripts.backtest_mcx_vol_regime import (
    McxInstrumentSpec,
    _synth_quote,
    compute_fill_price,
    compute_order_charges,
)
from strategy.options_model import compute_fractional_dte

logger = logging.getLogger("backtest.mcx_us_open_orb")
_NY = ZoneInfo("America/New_York")
_IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class McxOrbConfig:
    """Configuration for MCX US-Open Breakout Momentum backtest."""

    symbol: str = "GOLDM"
    mode: str = "FUTURES"  # "FUTURES" or "OPTIONS"
    lots: int = 2
    months: int = 5
    or_start_et: time = time(7, 30)
    or_end_et: time = time(9, 30)
    entry_cutoff_et: time = time(11, 30)
    exit_cutoff_ist: time = time(23, 0)
    rr_target: float = 2.0
    opt_sl_pct: float = 0.35
    opt_tp_pct: float = 0.70
    min_or_pct: float = 0.001  # Ignore ultra-flat OR < 0.1% of spot


def compute_futures_charges(side: str, fill_price: float, lot_size: int, lots: int) -> float:
    """Exact MCX futures per-order charges (brokerage + CTT + exch + SEBI + stamp + GST)."""
    turnover = float(fill_price) * int(lot_size) * int(lots)
    brokerage = 20.00
    side_u = side.upper()
    ctt = round(0.0001 * turnover, 0) if side_u == "SELL" else 0.0
    exch = 0.000021 * turnover
    sebi = 0.000001 * turnover
    stamp = round(0.00002 * turnover, 0) if side_u == "BUY" else 0.0
    gst = 0.18 * (brokerage + exch + sebi)
    return round(brokerage + ctt + exch + sebi + stamp + gst, 2)


def _attach_rolling_hv(df: pd.DataFrame, default_iv: float) -> pd.DataFrame:
    out = df.copy()
    log_ret = np.log(out["close"] / out["close"].shift(1))
    # Estimate bars per day from median spacing
    diffs = out["dt"].diff().dt.total_seconds().dropna()
    bar_mins = max(15.0, float(diffs.median()) / 60.0) if not diffs.empty else 60.0
    bars_per_day = max(1.0, (14.0 * 60.0) / bar_mins)
    win = int(20 * bars_per_day)
    hv = log_ret.rolling(win, min_periods=max(20, int(bars_per_day * 2))).std() * np.sqrt(252.0 * bars_per_day)
    out["iv"] = hv.clip(lower=0.10, upper=0.80).fillna(default_iv)
    return out


def _summarize_orb(trades_df: pd.DataFrame) -> Dict[str, Any]:
    if trades_df.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "gross_pnl": 0.0,
            "total_costs": 0.0,
            "net_pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }
    net = trades_df["net_pnl"].astype(float)
    wins = int((net > 0).sum())
    gw = float(net[net > 0].sum())
    gl = abs(float(net[net < 0].sum()))
    eq = net.cumsum()
    dd = float((eq - eq.cummax()).min())
    return {
        "trades": len(trades_df),
        "wins": wins,
        "losses": len(trades_df) - wins,
        "win_rate_pct": round(100.0 * wins / len(trades_df), 2),
        "gross_pnl": round(float(trades_df["gross_pnl"].sum()), 2),
        "total_costs": round(float(trades_df["total_costs"].sum()), 2),
        "net_pnl": round(float(net.sum()), 2),
        "profit_factor": round(gw / gl, 2) if gl > 0 else float("inf"),
        "max_drawdown": round(dd, 2),
    }


def run_mcx_us_open_orb(
    bars_df: pd.DataFrame,
    cfg: McxOrbConfig,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the MCX US-Open Breakout Momentum backtest."""
    sym = cfg.symbol.upper()
    inst = MCX_MINI_CONFIGS[sym]
    spec = inst.spec

    df = _normalize_ist_bars(bars_df)
    if df.empty:
        return pd.DataFrame(), _summarize_orb(pd.DataFrame())

    df = _attach_rolling_hv(df, inst.default_iv)
    if cfg.months > 0:
        max_dt = df["dt"].max()
        cutoff_dt = (max_dt.normalize() + pd.Timedelta(days=1)) - pd.DateOffset(months=cfg.months)
        df = df[df["dt"] >= cutoff_dt].copy()

    df["trade_date"] = df["dt"].dt.date
    qty = cfg.lots * spec.lot_size
    trades: List[Dict[str, Any]] = []

    for trade_date, day_df in df.groupby("trade_date", sort=True):
        day_df = day_df.sort_values("dt")
        or_start_ist = resolve_us_open_ist(trade_date, cfg.or_start_et)
        or_end_ist = resolve_us_open_ist(trade_date, cfg.or_end_et)
        cutoff_ist = resolve_us_open_ist(trade_date, cfg.entry_cutoff_et)

        or_bars = day_df[(day_df["dt"].dt.time >= or_start_ist) & (day_df["dt"].dt.time < or_end_ist)]
        if or_bars.empty:
            continue

        or_high = float(or_bars["high"].max())
        or_low = float(or_bars["low"].min())
        or_mid = 0.5 * (or_high + or_low)
        or_width = or_high - or_low
        if or_mid <= 0 or (or_width / or_mid) < cfg.min_or_pct:
            continue

        post_or = day_df[day_df["dt"].dt.time >= or_end_ist]
        if post_or.empty:
            continue

        expiry = resolve_mcx_monthly_expiry(trade_date, inst.expiry_day_of_month)
        pos: Optional[Dict[str, Any]] = None
        traded_today = False

        for row in post_or.itertuples(index=False):
            bar_dt: datetime = row.dt.to_pydatetime() if hasattr(row.dt, "to_pydatetime") else row.dt
            bar_t = bar_dt.time()
            c_price = float(row.close)
            h_price = float(row.high)
            l_price = float(row.low)
            iv = float(row.iv)

            if pos is not None:
                if bar_t >= cfg.exit_cutoff_ist:
                    trades.append(_close_orb_pos(trade_date, pos, bar_dt, c_price, iv, expiry, cfg, spec, qty, "EOD_CUTOFF"))
                    pos = None
                    break

                if cfg.mode == "FUTURES":
                    sl_hit, tp_hit = _check_fut_sl_tp(pos, h_price, l_price)
                    if sl_hit:
                        trades.append(_close_orb_pos(trade_date, pos, bar_dt, pos["sl"], iv, expiry, cfg, spec, qty, "SL"))
                        pos = None
                        break
                    if tp_hit:
                        trades.append(_close_orb_pos(trade_date, pos, bar_dt, pos["tp"], iv, expiry, cfg, spec, qty, "TP"))
                        pos = None
                        break
                else:
                    dte = compute_fractional_dte(expiry, bar_dt)
                    # Conservative worst-then-best check for long option
                    worst_spot = l_price if pos["opt_type"] == "CE" else h_price
                    best_spot = h_price if pos["opt_type"] == "CE" else l_price
                    _, _, worst_mid = _synth_quote(worst_spot, pos["strike"], dte, iv, pos["opt_type"], spec)
                    _, _, best_mid = _synth_quote(best_spot, pos["strike"], dte, iv, pos["opt_type"], spec)
                    if worst_mid <= pos["sl"]:
                        trades.append(_close_orb_pos(trade_date, pos, bar_dt, worst_spot, iv, expiry, cfg, spec, qty, "SL"))
                        pos = None
                        break
                    if best_mid >= pos["tp"]:
                        trades.append(_close_orb_pos(trade_date, pos, bar_dt, best_spot, iv, expiry, cfg, spec, qty, "TP"))
                        pos = None
                        break
                continue

            if traded_today or bar_t >= cutoff_ist or bar_t >= cfg.exit_cutoff_ist:
                continue

            direction = 1 if c_price > or_high else (-1 if c_price < or_low else 0)
            if direction == 0:
                continue

            traded_today = True
            pos = _open_orb_pos(direction, c_price, or_mid, bar_dt, iv, expiry, cfg, spec)

        if pos is not None:
            last_row = post_or.iloc[-1]
            last_dt = last_row["dt"].to_pydatetime() if hasattr(last_row["dt"], "to_pydatetime") else last_row["dt"]
            trades.append(
                _close_orb_pos(
                    trade_date,
                    pos,
                    last_dt,
                    float(last_row["close"]),
                    float(last_row["iv"]),
                    expiry,
                    cfg,
                    spec,
                    qty,
                    "SESSION_END",
                )
            )

    trades_df = pd.DataFrame(trades)
    return trades_df, _summarize_orb(trades_df)


def _check_fut_sl_tp(pos: Dict[str, Any], high: float, low: float) -> Tuple[bool, bool]:
    if pos["direction"] == 1:
        return low <= pos["sl"], high >= pos["tp"]
    return high >= pos["sl"], low <= pos["tp"]


def _open_orb_pos(
    direction: int,
    spot: float,
    or_mid: float,
    bar_dt: datetime,
    iv: float,
    expiry: date,
    cfg: McxOrbConfig,
    spec: McxInstrumentSpec,
) -> Dict[str, Any]:
    if cfg.mode == "FUTURES":
        risk = max(spec.tick_size, abs(spot - or_mid))
        sl = spot - direction * risk
        tp = spot + direction * risk * cfg.rr_target
        side = "BUY" if direction == 1 else "SELL"
        slip = spec.tick_size * direction
        entry_price = spot + slip
        entry_fee = compute_futures_charges(side, entry_price, spec.lot_size, cfg.lots)
        return {
            "direction": direction,
            "opt_type": "FUT",
            "strike": 0.0,
            "entry_time": bar_dt,
            "entry_price": entry_price,
            "entry_fee": entry_fee,
            "sl": sl,
            "tp": tp,
        }

    opt_type = "CE" if direction == 1 else "PE"
    strike = float(round(spot / spec.strike_step) * spec.strike_step)
    dte = compute_fractional_dte(expiry, bar_dt)
    bid, ask, _ = _synth_quote(spot, strike, dte, iv, opt_type, spec)
    entry_price = compute_fill_price("BUY", bid, ask, spec.tick_size, cfg.lots)
    entry_fee = compute_order_charges("BUY", entry_price, spec.lot_size, cfg.lots)["total"]
    return {
        "direction": direction,
        "opt_type": opt_type,
        "strike": strike,
        "entry_time": bar_dt,
        "entry_price": entry_price,
        "entry_fee": entry_fee,
        "sl": round(entry_price * (1.0 - cfg.opt_sl_pct), 2),
        "tp": round(entry_price * (1.0 + cfg.opt_tp_pct), 2),
    }


def _close_orb_pos(
    trade_date: date,
    pos: Dict[str, Any],
    exit_dt: datetime,
    spot_exit: float,
    iv_exit: float,
    expiry: date,
    cfg: McxOrbConfig,
    spec: McxInstrumentSpec,
    qty: int,
    reason: str,
) -> Dict[str, Any]:
    if cfg.mode == "FUTURES":
        exit_side = "SELL" if pos["direction"] == 1 else "BUY"
        exit_price = spot_exit - spec.tick_size * pos["direction"]
        exit_fee = compute_futures_charges(exit_side, exit_price, spec.lot_size, cfg.lots)
        gross_pnl = round((exit_price - pos["entry_price"]) * pos["direction"] * qty, 2)
    else:
        dte = compute_fractional_dte(expiry, exit_dt)
        bid, ask, _ = _synth_quote(spot_exit, pos["strike"], dte, iv_exit, pos["opt_type"], spec)
        exit_price = compute_fill_price("SELL", bid, ask, spec.tick_size, cfg.lots)
        exit_fee = compute_order_charges("SELL", exit_price, spec.lot_size, cfg.lots)["total"]
        gross_pnl = round((exit_price - pos["entry_price"]) * qty, 2)

    total_costs = round(pos["entry_fee"] + exit_fee, 2)
    return {
        "trade_date": trade_date,
        "month": trade_date.strftime("%Y-%m"),
        "mode": cfg.mode,
        "direction": pos["direction"],
        "opt_type": pos["opt_type"],
        "strike": pos["strike"],
        "entry_time": pos["entry_time"],
        "exit_time": exit_dt,
        "entry_price": pos["entry_price"],
        "exit_price": exit_price,
        "gross_pnl": gross_pnl,
        "total_costs": total_costs,
        "net_pnl": round(gross_pnl - total_costs, 2),
        "exit_reason": reason,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest MCX US-Open Breakout Momentum")
    parser.add_argument("--symbols", nargs="+", default=["GOLDM", "SILVERM", "CRUDEM"], choices=list(MCX_MINI_CONFIGS))
    parser.add_argument("--modes", nargs="+", default=["FUTURES", "OPTIONS"], choices=["FUTURES", "OPTIONS"])
    parser.add_argument("--months", type=int, default=5)
    parser.add_argument("--lots", type=int, default=2)
    args = parser.parse_args(argv)

    for sym in args.symbols:
        bars = fetch_mcx_bars(sym)
        for mode in args.modes:
            cfg = McxOrbConfig(symbol=sym, mode=mode, lots=args.lots, months=args.months)
            tdf, summary = run_mcx_us_open_orb(bars, cfg)
            print(f"\n=== MCX {sym} US-Open ORB ({mode}, {args.months}M, {args.lots} lots) ===")
            print(
                f"Trades: {summary['trades']} | Win%: {summary['win_rate_pct']}% | "
                f"Gross: Rs {summary['gross_pnl']:,.2f} | Costs: Rs {summary['total_costs']:,.2f} | "
                f"Net: Rs {summary['net_pnl']:,.2f} | PF: {summary['profit_factor']} | MaxDD: Rs {summary['max_drawdown']:,.2f}"
            )
            if not tdf.empty:
                m_df = tdf.groupby("month", as_index=False)["net_pnl"].agg(["count", "sum"])
                print(m_df.to_string(index=False))
                out_path = ROOT_DIR / "data" / f"backtest_mcx_{sym.lower()}_us_orb_{mode.lower()}_5m.csv"
                tdf.to_csv(out_path, index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
