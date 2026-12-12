"""Backtest Positional Credit Spreads in Final 10 DTE on MCX (GOLDM, SILVERM, CRUDEM)."""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from strategy.mcx_spreads.backtest_helpers import (
    MCX_MINI_CONFIGS,
    _normalize_ist_bars,
    _round_strike,
    _summarize_trades,
    _synth_quote,
    compute_fill_price,
    compute_order_charges,
    fetch_mcx_bars,
    resolve_mcx_monthly_expiry,
)
from strategy.options_model import compute_fractional_dte


def run_mcx_credit_spreads(
    bars_df: pd.DataFrame,
    symbol: str,
    lots: int = 2,
    months: int = 12,
    dte_min: int = 4,
    dte_max: int = 10,
    tp_pct: float = 0.50,
    sl_mult: float = 2.0,
    one_trade_per_expiry: bool = False,
    min_credit_abs: float = 10.0,
    min_credit_width_ratio: float = 0.05,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    sym = symbol.upper()
    inst = MCX_MINI_CONFIGS[sym]
    spec = inst.spec

    df = _normalize_ist_bars(bars_df)
    if df.empty:
        return pd.DataFrame(), _summarize_trades(pd.DataFrame())

    df["trade_date"] = df["dt"].dt.date
    daily = (
        df.groupby("trade_date", as_index=False)
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    daily["ema20"] = daily["close"].ewm(span=20, adjust=False).mean()
    daily["hv20"] = (
        np.log(daily["close"] / daily["close"].shift(1)).rolling(20, min_periods=5).std() * np.sqrt(252.0)
    ).clip(0.12, 0.70).fillna(inst.default_iv)

    cutoff_date: Optional[date] = None
    if months > 0:
        max_d = pd.Timestamp(daily["trade_date"].max())
        cutoff_date = ((max_d.normalize() + pd.Timedelta(days=1)) - pd.DateOffset(months=months)).date()

    qty = lots * spec.lot_size
    trades: List[Dict[str, Any]] = []
    pos: Optional[Dict[str, Any]] = None
    blocked_expiry: Optional[date] = None

    for idx, row in daily.iterrows():
        if int(idx) < 20:
            continue
        t_date: date = row["trade_date"]
        spot = float(row["close"])
        iv = float(row["hv20"])
        ema20 = float(row["ema20"])
        prev_ema20 = float(daily.loc[int(idx) - 1, "ema20"])

        if pos is not None:
            expiry = pos["expiry"]
            cur_dt = datetime.combine(t_date, time(18, 0))
            dte = compute_fractional_dte(expiry, cur_dt)
            sb, sa, _ = _synth_quote(spot, pos["short_k"], dte, iv, pos["opt_type"], spec)
            lb, la, _ = _synth_quote(spot, pos["long_k"], dte, iv, pos["opt_type"], spec)
            short_exit = compute_fill_price("BUY", sb, sa, spec.tick_size, lots)
            long_exit = compute_fill_price("SELL", lb, la, spec.tick_size, lots)
            spread_cur = max(spec.tick_size, short_exit - long_exit)

            reason = ""
            if t_date >= expiry or (expiry - t_date).days <= 1:
                reason = "EXPIRY_T_MINUS_1"
            elif spread_cur <= pos["credit"] * (1.0 - tp_pct):
                reason = f"TP_{int(round(tp_pct * 100))}"
            elif spread_cur >= pos["credit"] * sl_mult:
                reason = "SL_100"

            if reason:
                if one_trade_per_expiry:
                    blocked_expiry = expiry
                exit_fee = (
                    compute_order_charges("BUY", short_exit, spec.lot_size, lots)["total"]
                    + compute_order_charges("SELL", long_exit, spec.lot_size, lots)["total"]
                )
                gross = round(((pos["short_ent"] - short_exit) + (long_exit - pos["long_ent"])) * qty, 2)
                costs = round(pos["entry_fee"] + exit_fee, 2)
                trades.append({
                    "symbol": sym,
                    "trade_date": pos["entry_date"],
                    "exit_date": t_date,
                    "opt_type": pos["opt_type"],
                    "credit": pos["credit"],
                    "exit_spread": round(spread_cur, 2),
                    "gross_pnl": gross,
                    "total_costs": costs,
                    "net_pnl": round(gross - costs, 2),
                    "exit_reason": reason,
                })
                pos = None
            continue

        if cutoff_date is not None and t_date < cutoff_date:
            continue

        expiry = resolve_mcx_monthly_expiry(t_date, inst.expiry_day_of_month)
        cal_dte = (expiry - t_date).days
        if not (dte_min <= cal_dte <= dte_max):
            continue
        if one_trade_per_expiry and blocked_expiry == expiry:
            continue

        if spot > ema20 and ema20 > prev_ema20:
            opt_type = "PE"
            short_k = _round_strike(spot * 0.99, spec.strike_step)
            long_k = _round_strike(spot * 0.96, spec.strike_step)
            if long_k >= short_k:
                long_k = short_k - spec.strike_step
        elif spot < ema20 and ema20 < prev_ema20:
            opt_type = "CE"
            short_k = _round_strike(spot * 1.01, spec.strike_step)
            long_k = _round_strike(spot * 1.04, spec.strike_step)
            if long_k <= short_k:
                long_k = short_k + spec.strike_step
        else:
            continue

        ent_dt = datetime.combine(t_date, time(18, 0))
        dte_ent = compute_fractional_dte(expiry, ent_dt)
        sb, sa, _ = _synth_quote(spot, short_k, dte_ent, iv, opt_type, spec)
        lb, la, _ = _synth_quote(spot, long_k, dte_ent, iv, opt_type, spec)
        short_ent = compute_fill_price("SELL", sb, sa, spec.tick_size, lots)
        long_ent = compute_fill_price("BUY", lb, la, spec.tick_size, lots)
        credit = round(short_ent - long_ent, 2)
        width = abs(short_k - long_k)
        if credit <= max(spec.tick_size * 2, min_credit_abs):
            continue
        if width > 0 and (credit / width) < min_credit_width_ratio:
            continue

        entry_fee = (
            compute_order_charges("SELL", short_ent, spec.lot_size, lots)["total"]
            + compute_order_charges("BUY", long_ent, spec.lot_size, lots)["total"]
        )
        pos = {
            "entry_date": t_date,
            "expiry": expiry,
            "opt_type": opt_type,
            "short_k": short_k,
            "long_k": long_k,
            "short_ent": short_ent,
            "long_ent": long_ent,
            "credit": credit,
            "entry_fee": entry_fee,
        }

    tdf = pd.DataFrame(trades)
    return tdf, _summarize_trades(tdf)


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest MCX Final-10-DTE Credit Spreads")
    parser.add_argument("--symbols", nargs="+", default=["GOLDM", "SILVERM", "CRUDEM"], choices=list(MCX_MINI_CONFIGS))
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--dte-min", type=int, default=4)
    parser.add_argument("--dte-max", type=int, default=10)
    parser.add_argument("--tp-pct", type=float, default=0.50)
    parser.add_argument("--sl-mult", type=float, default=2.0)
    parser.add_argument("--one-trade-per-expiry", action="store_true")
    args = parser.parse_args()

    for sym in args.symbols:
        bars = fetch_mcx_bars(sym, period="2y", force_yf=True)
        tdf, summary = run_mcx_credit_spreads(
            bars,
            sym,
            lots=args.lots,
            months=args.months,
            dte_min=args.dte_min,
            dte_max=args.dte_max,
            tp_pct=args.tp_pct,
            sl_mult=args.sl_mult,
            one_trade_per_expiry=args.one_trade_per_expiry,
        )
        print(
            f"\n=== MCX {sym} {args.dte_min}-{args.dte_max} DTE Credit Spreads "
            f"({args.months}M, {args.lots} lots, TP={int(round(args.tp_pct * 100))}%, 1/exp={args.one_trade_per_expiry}) ==="
        )
        print(summary)
        if not tdf.empty:
            tdf.to_csv(ROOT_DIR / "data" / f"backtest_mcx_{sym.lower()}_credit_spreads_{args.months}m.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
