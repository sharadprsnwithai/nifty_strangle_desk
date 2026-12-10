"""MCX 10:00 AM Hourly Supertrend Option Selling Backtester (GOLDM, SILVERM, CRUDEM).

Applies the same intraday hourly Supertrend option-selling rule to MCX minis:
- At 10:00 IST, check the latest completed 1H Supertrend(10, 3.0):
  - Bullish (+1, ST below price): sell PE 2 strikes below ST.
  - Bearish (-1, ST above price): sell CE 2 strikes above ST.
- On every subsequent hourly close before 23:00 IST, if Supertrend flips,
  close the active short leg and immediately open the new leg per rule.
- Square off any open position at 23:00 IST.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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

from scripts.backtest_mcx_vol_regime import (
    McxInstrumentSpec,
    _synth_quote,
    compute_fill_price,
    compute_order_charges,
)
from scripts.backtest_nifty_supertrend_hourly import (
    BacktestSummary,
    _summarize,
    select_strike_from_supertrend,
)
from strategy.indicators import compute_supertrend
from strategy.options_model import black_76_price, compute_fractional_dte

logger = logging.getLogger("backtest.mcx_supertrend_hourly")

_IST = ZoneInfo("Asia/Kolkata")
_NY = ZoneInfo("America/New_York")
_TROY_OZ_PER_KG = 32.1507466
_GOLDM_CACHE_PATH = ROOT_DIR / "data" / "mcx_goldm_15m.parquet"


@dataclass(frozen=True)
class McxStInstrumentConfig:
    """Instrument-specific contract & volatility parameters for MCX minis."""

    spec: McxInstrumentSpec
    default_iv: float
    expiry_day_of_month: int
    yf_ticker: Optional[str] = None
    oz_to_unit_mult: float = 1.0


MCX_MINI_CONFIGS: Dict[str, McxStInstrumentConfig] = {
    "GOLDM": McxStInstrumentConfig(
        spec=McxInstrumentSpec("GOLDM", lot_size=10, tick_size=1.00, max_allowed_spread=15.00, strike_step=500.0),
        default_iv=0.16,
        expiry_day_of_month=25,
        yf_ticker="GC=F",
        oz_to_unit_mult=10.0 / _TROY_OZ_PER_KG,
    ),
    "SILVERM": McxStInstrumentConfig(
        spec=McxInstrumentSpec("SILVERM", lot_size=5, tick_size=1.00, max_allowed_spread=20.00, strike_step=500.0),
        default_iv=0.26,
        expiry_day_of_month=25,
        yf_ticker="SI=F",
        oz_to_unit_mult=_TROY_OZ_PER_KG,
    ),
    "CRUDEM": McxStInstrumentConfig(
        spec=McxInstrumentSpec("CRUDEM", lot_size=10, tick_size=1.00, max_allowed_spread=2.00, strike_step=50.0),
        default_iv=0.35,
        expiry_day_of_month=19,
        yf_ticker="CL=F",
        oz_to_unit_mult=1.0,
    ),
}


@dataclass(frozen=True)
class McxSupertrendConfig:
    """Backtest parameters for MCX 10:00 AM hourly Supertrend option selling."""

    symbol: str = "GOLDM"
    st_period: int = 10
    st_multiplier: float = 3.0
    strike_offset_steps: int = 2
    lots: int = 2
    entry_time: time = time(10, 0)
    exit_cutoff: time = time(23, 0)
    months: int = 5
    risk_free_rate: float = 0.065
    us_open_only: bool = False
    us_open_et: time = time(9, 30)


def resolve_us_open_ist(trade_date: date, us_open_et: time = time(9, 30)) -> time:
    """Convert US market open (e.g. 09:30 ET) on ``trade_date`` to IST (19:00 EDT / 20:00 EST)."""
    ny_dt = datetime.combine(trade_date, us_open_et, tzinfo=_NY)
    return ny_dt.astimezone(_IST).time()


def resolve_mcx_monthly_expiry(d: date, expiry_day: int = 20) -> date:
    """Resolve active monthly MCX option expiry (rolls to next month if <= 2 days away)."""
    y, m = d.year, d.month
    candidate = date(y, m, min(expiry_day, 28))
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    if (candidate - d).days <= 2:
        next_m = m + 1 if m < 12 else 1
        next_y = y if m < 12 else y + 1
        candidate = date(next_y, next_m, min(expiry_day, 28))
        while candidate.weekday() >= 5:
            candidate -= timedelta(days=1)
    return candidate


def _normalize_ist_bars(bars_df: pd.DataFrame) -> pd.DataFrame:
    df = bars_df.copy()
    ts_col = "date" if "date" in df.columns else ("Datetime" if "Datetime" in df.columns else df.columns[0])
    dt_series = pd.to_datetime(df[ts_col])
    if dt_series.dt.tz is not None:
        dt_series = dt_series.dt.tz_convert(_IST).dt.tz_localize(None)
    df["dt"] = dt_series
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)
    return df


def _build_hourly_with_hv(df: pd.DataFrame, st_period: int, st_multiplier: float, default_iv: float) -> pd.DataFrame:
    """Resample sub-hourly/hourly bars to 1H IST candles and compute Supertrend + rolling 20d HV."""
    indexed = df.set_index("dt")
    hourly = (
        indexed.resample("1h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    st_val, st_dir = compute_supertrend(hourly, period=st_period, multiplier=st_multiplier)
    hourly["st_val"] = st_val
    hourly["st_dir"] = st_dir
    hourly["close_dt"] = hourly["dt"] + pd.Timedelta(hours=1)

    # Annualized realized volatility over ~20 trading days (20 * 14 = 280 MCX hours)
    log_ret = np.log(hourly["close"] / hourly["close"].shift(1))
    hv = log_ret.rolling(280, min_periods=30).std() * np.sqrt(252.0 * 14.0)
    hourly["iv"] = hv.clip(lower=0.10, upper=0.80).fillna(default_iv)
    return hourly


def fetch_mcx_bars(symbol: str, period: str = "1y", force_yf: bool = False) -> pd.DataFrame:
    """Load MCX bars from local cache (GOLDM) or yfinance converted to INR (SILVERM, CRUDEM)."""
    sym = symbol.upper()
    if sym not in MCX_MINI_CONFIGS:
        raise ValueError(f"Unsupported MCX symbol: {symbol}. Choose from {list(MCX_MINI_CONFIGS)}")

    if not force_yf and sym == "GOLDM" and _GOLDM_CACHE_PATH.exists():
        logger.info("Loading GOLDM 15m bars from %s", _GOLDM_CACHE_PATH)
        return pd.read_parquet(_GOLDM_CACHE_PATH)

    import yfinance as yf

    inst = MCX_MINI_CONFIGS[sym]
    assert inst.yf_ticker is not None
    logger.info("Fetching %s (%s) 1H bars from yfinance...", sym, inst.yf_ticker)
    raw = yf.download(inst.yf_ticker, period=period, interval="1h", progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    fx_raw = yf.download("USDINR=X", period=period, interval="1d", progress=False)
    if isinstance(fx_raw.columns, pd.MultiIndex):
        fx_raw.columns = [c[0] for c in fx_raw.columns]
    fx_series = fx_raw["Close"].astype(float)
    fx_series.index = pd.to_datetime(fx_series.index).tz_localize(None).normalize()

    df = raw.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
    df["date"] = pd.to_datetime(df[ts_col]).dt.tz_convert(_IST)
    day_key = df["date"].dt.tz_localize(None).dt.normalize()
    usdinr = day_key.map(fx_series).ffill().bfill().fillna(85.0)
    conv = usdinr * inst.oz_to_unit_mult

    for col in ("Open", "High", "Low", "Close"):
        df[col.lower()] = df[col].astype(float) * conv
    df["volume"] = df["Volume"].astype(float)
    t = df["date"].dt.time
    df = df[(t >= time(9, 0)) & (t <= time(23, 30))][["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    return df


def run_mcx_supertrend_backtest(
    bars_df: pd.DataFrame,
    cfg: McxSupertrendConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, BacktestSummary]:
    """Run the 10:00 AM hourly Supertrend option-selling backtest for an MCX mini contract."""
    sym = cfg.symbol.upper()
    inst = MCX_MINI_CONFIGS[sym]
    spec = inst.spec

    df = _normalize_ist_bars(bars_df)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), _summarize(pd.DataFrame(), pd.DataFrame())

    hourly = _build_hourly_with_hv(df, cfg.st_period, cfg.st_multiplier, inst.default_iv)

    # Evaluate on the hourly bar stream (every completed 1H candle from 10:00 to 23:00)
    # Using close_dt as the execution timestamp (open of the new hour = close of the just-completed hour).
    eval_df = hourly.copy()
    if cfg.months > 0:
        max_dt = eval_df["close_dt"].max()
        cutoff_dt = (max_dt.normalize() + pd.Timedelta(days=1)) - pd.DateOffset(months=cfg.months)
        eval_df = eval_df[eval_df["close_dt"] >= cutoff_dt].copy()

    eval_df["trade_date"] = eval_df["close_dt"].dt.date
    legs: List[Dict[str, Any]] = []

    for trade_date, day_df in eval_df.groupby("trade_date", sort=True):
        day_df = day_df.sort_values("close_dt")
        expiry = resolve_mcx_monthly_expiry(trade_date, inst.expiry_day_of_month)
        session_start = resolve_us_open_ist(trade_date, cfg.us_open_et) if cfg.us_open_only else cfg.entry_time
        active: Optional[Dict[str, Any]] = None
        leg_idx = 0

        for row in day_df.itertuples(index=False):
            exec_dt: datetime = row.close_dt.to_pydatetime() if hasattr(row.close_dt, "to_pydatetime") else row.close_dt
            exec_t = exec_dt.time()
            if exec_t < session_start:
                continue

            spot = float(row.close)
            st_val = float(row.st_val)
            st_dir = int(row.st_dir)
            iv = float(row.iv)

            if exec_t >= cfg.exit_cutoff:
                if active is not None:
                    legs.append(_close_mcx_leg(trade_date, leg_idx, active, exec_dt, spot, st_val, iv, expiry, cfg, spec, "EOD_CUTOFF"))
                    active = None
                break

            if active is None and leg_idx == 0:
                leg_idx = 1
                active = _open_mcx_leg(spot, st_val, st_dir, exec_dt, expiry, iv, cfg, spec)
                continue

            if active is not None and st_dir != active["st_dir"]:
                legs.append(_close_mcx_leg(trade_date, leg_idx, active, exec_dt, spot, st_val, iv, expiry, cfg, spec, "ST_FLIP"))
                leg_idx += 1
                active = _open_mcx_leg(spot, st_val, st_dir, exec_dt, expiry, iv, cfg, spec)

        if active is not None:
            last_row = day_df.iloc[-1]
            last_dt = last_row["close_dt"].to_pydatetime() if hasattr(last_row["close_dt"], "to_pydatetime") else last_row["close_dt"]
            legs.append(
                _close_mcx_leg(
                    trade_date,
                    leg_idx,
                    active,
                    last_dt,
                    float(last_row["close"]),
                    float(last_row["st_val"]),
                    float(last_row["iv"]),
                    expiry,
                    cfg,
                    spec,
                    "SESSION_END",
                )
            )

    legs_df = pd.DataFrame(legs)
    if legs_df.empty:
        return legs_df, pd.DataFrame(), _summarize(legs_df, pd.DataFrame())

    daily_df = (
        legs_df.groupby("trade_date", as_index=False)
        .agg(
            legs=("leg_index", "count"),
            flips=("exit_reason", lambda s: int((s == "ST_FLIP").sum())),
            gross_pnl=("gross_pnl", "sum"),
            total_costs=("total_costs", "sum"),
            net_pnl=("net_pnl", "sum"),
        )
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    daily_df["month"] = pd.to_datetime(daily_df["trade_date"]).dt.to_period("M").astype(str)
    return legs_df, daily_df, _summarize(legs_df, daily_df)


def _open_mcx_leg(
    spot: float,
    st_val: float,
    st_dir: int,
    exec_dt: datetime,
    expiry: date,
    iv: float,
    cfg: McxSupertrendConfig,
    spec: McxInstrumentSpec,
) -> Dict[str, Any]:
    opt_type, strike = select_strike_from_supertrend(
        st_val=st_val,
        st_dir=st_dir,
        strike_step=spec.strike_step,
        offset_steps=cfg.strike_offset_steps,
    )
    dte = compute_fractional_dte(expiry, exec_dt)
    bid, ask, _ = _synth_quote(spot, strike, dte, iv, opt_type, spec)
    entry_price = compute_fill_price("SELL", bid, ask, spec.tick_size, cfg.lots)
    entry_fee = compute_order_charges("SELL", entry_price, spec.lot_size, cfg.lots)["total"]
    return {
        "st_dir": st_dir,
        "opt_type": opt_type,
        "strike": strike,
        "entry_time": exec_dt,
        "spot_entry": spot,
        "st_entry": st_val,
        "iv_entry": iv,
        "entry_price": entry_price,
        "entry_fee": entry_fee,
    }


def _close_mcx_leg(
    trade_date: date,
    leg_index: int,
    active: Dict[str, Any],
    exit_dt: datetime,
    spot_exit: float,
    st_exit: float,
    iv_exit: float,
    expiry: date,
    cfg: McxSupertrendConfig,
    spec: McxInstrumentSpec,
    exit_reason: str,
) -> Dict[str, Any]:
    dte = compute_fractional_dte(expiry, exit_dt)
    bid, ask, _ = _synth_quote(spot_exit, active["strike"], dte, iv_exit, active["opt_type"], spec)
    exit_price = compute_fill_price("BUY", bid, ask, spec.tick_size, cfg.lots)
    exit_fee = compute_order_charges("BUY", exit_price, spec.lot_size, cfg.lots)["total"]
    qty = cfg.lots * spec.lot_size
    gross_pnl = round((active["entry_price"] - exit_price) * qty, 2)
    total_costs = round(active["entry_fee"] + exit_fee, 2)
    net_pnl = round(gross_pnl - total_costs, 2)
    return {
        "trade_date": trade_date,
        "leg_index": leg_index,
        "st_dir": active["st_dir"],
        "opt_type": active["opt_type"],
        "strike": active["strike"],
        "expiry": expiry,
        "entry_time": active["entry_time"],
        "exit_time": exit_dt,
        "spot_entry": active["spot_entry"],
        "spot_exit": spot_exit,
        "entry_price": active["entry_price"],
        "exit_price": exit_price,
        "quantity": qty,
        "gross_pnl": gross_pnl,
        "total_costs": total_costs,
        "net_pnl": net_pnl,
        "exit_reason": exit_reason,
    }


def _print_mcx_report(
    symbol: str,
    legs_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    summary: BacktestSummary,
    cfg: McxSupertrendConfig,
) -> None:
    spec = MCX_MINI_CONFIGS[symbol].spec
    session_label = f"US-open {cfg.us_open_et.strftime('%H:%M')} ET" if cfg.us_open_only else cfg.entry_time.strftime("%H:%M")
    print(
        f"\n=== MCX {symbol} {session_label} Hourly Supertrend({cfg.st_period}, {cfg.st_multiplier}) "
        f"({cfg.months}M, {cfg.lots} lots x {spec.lot_size}, step={spec.strike_step:.0f}) ==="
    )
    print(f"Period          : {summary.start_date} to {summary.end_date} ({summary.trading_days} trading days)")
    print(f"Total Legs      : {summary.total_legs} (Flips: {summary.flip_count})")
    print(f"Day Win Rate    : {summary.day_win_rate_pct:.2f}% ({summary.winning_days}W / {summary.losing_days}L)")
    print(f"Gross P&L       : Rs {summary.total_gross_pnl:,.2f}")
    print(f"Total Costs     : Rs {summary.total_costs:,.2f}")
    print(f"Net P&L         : Rs {summary.total_net_pnl:,.2f}")
    print(f"Avg Daily Net   : Rs {summary.avg_daily_net_pnl:,.2f}")
    print(f"Profit Factor   : {summary.profit_factor:.2f}")
    print(f"Max Drawdown    : Rs {summary.max_drawdown:,.2f}")
    print(f"Best / Worst Day: Rs {summary.best_day_pnl:,.2f} / Rs {summary.worst_day_pnl:,.2f}")

    if not daily_df.empty:
        monthly = (
            daily_df.groupby("month", as_index=False)
            .agg(
                days=("trade_date", "count"),
                legs=("legs", "sum"),
                flips=("flips", "sum"),
                win_days=("net_pnl", lambda s: int((s > 0).sum())),
                net_pnl=("net_pnl", "sum"),
            )
            .sort_values("month")
        )
        print("\n--- Monthly Breakdown ---")
        print(monthly.to_string(index=False))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest MCX Minis 10:00 AM Hourly Supertrend Option Selling")
    parser.add_argument("--symbols", nargs="+", default=["GOLDM", "SILVERM", "CRUDEM"], choices=list(MCX_MINI_CONFIGS))
    parser.add_argument("--months", type=int, default=5)
    parser.add_argument("--st-period", type=int, default=10)
    parser.add_argument("--st-mult", type=float, default=3.0)
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument("--us-open-only", action="store_true", help="Trade only from US market open (09:30 ET -> 19:00/20:00 IST) to 23:00 IST")
    args = parser.parse_args(argv)

    for sym in args.symbols:
        cfg = McxSupertrendConfig(
            symbol=sym,
            st_period=args.st_period,
            st_multiplier=args.st_mult,
            lots=args.lots,
            months=args.months,
            us_open_only=args.us_open_only,
        )
        bars = fetch_mcx_bars(sym)
        legs_df, daily_df, summary = run_mcx_supertrend_backtest(bars, cfg)
        _print_mcx_report(sym, legs_df, daily_df, summary, cfg)
        suffix = "us_open_5m" if args.us_open_only else "supertrend_5m"
        out_path = ROOT_DIR / "data" / f"backtest_mcx_{sym.lower()}_{suffix}.csv"
        if not legs_df.empty:
            legs_df.to_csv(out_path, index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
