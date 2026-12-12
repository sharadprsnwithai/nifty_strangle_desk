"""Shared instrument specs, Black-76 quote synthesis, and bar helpers for MCX credit-spread backtesting."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from strategy.options_model import black_76_price

logger = logging.getLogger("strategy.mcx_spreads.backtest_helpers")

_IST = ZoneInfo("Asia/Kolkata")
_TROY_OZ_PER_KG = 32.1507466
_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
_GOLDM_CACHE_PATH = _ROOT_DIR / "data" / "mcx_goldm_15m.parquet"


@dataclass(frozen=True)
class McxInstrumentSpec:
    """Contract specification for an MCX futures/options instrument."""

    symbol: str
    lot_size: int
    tick_size: float
    max_allowed_spread: float
    strike_step: float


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
        spec=McxInstrumentSpec("GOLDM", lot_size=10, tick_size=0.50, max_allowed_spread=15.00, strike_step=500.0),
        default_iv=0.16,
        expiry_day_of_month=25,
        yf_ticker="GC=F",
        oz_to_unit_mult=_TROY_OZ_PER_KG / 100.0,
    ),
    "SILVERM": McxStInstrumentConfig(
        spec=McxInstrumentSpec("SILVERM", lot_size=5, tick_size=0.50, max_allowed_spread=20.00, strike_step=1000.0),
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


def ceil_to_tick(price: float, tick: float) -> float:
    return round(math.ceil((price - 1e-9) / tick) * tick, 6)


def floor_to_tick(price: float, tick: float) -> float:
    return round(math.floor((price + 1e-9) / tick) * tick, 6)


def compute_order_charges(
    side: str,
    fill_price: float,
    lot_size: int,
    lots: int,
    pct_cap_brokerage: bool = False,
) -> Dict[str, float]:
    """Exact MCX per-order fee calculation."""
    turnover = float(fill_price) * int(lot_size) * int(lots)
    brokerage = min(0.0003 * turnover, 20.00) if pct_cap_brokerage else 20.00
    side_u = side.upper()
    ctt = round(0.0005 * turnover, 0) if side_u == "SELL" else 0.0
    exch = 0.000418 * turnover
    sebi = 0.000001 * turnover
    stamp = round(0.00003 * turnover, 0) if side_u == "BUY" else 0.0
    gst = 0.18 * (brokerage + exch + sebi)
    total = round(brokerage + ctt + exch + sebi + stamp + gst, 2)
    return {
        "turnover": round(turnover, 2),
        "brokerage": round(brokerage, 2),
        "ctt": float(ctt),
        "exch": round(exch, 2),
        "sebi": round(sebi, 2),
        "stamp": float(stamp),
        "gst": round(gst, 2),
        "total": total,
    }


def compute_fill_price(
    side: str,
    bid: float,
    ask: float,
    tick_size: float,
    lots: int,
    lambda_vol: float = 1.0,
) -> float:
    """Realistic MCX slippage & fill model."""
    mid = 0.5 * (bid + ask)
    spread = max(0.0, ask - bid)
    s_spread = 0.5 * spread
    s_impact = tick_size * ((max(1, lots) - 1) // 5)
    slip = lambda_vol * (s_spread + s_impact)
    if side.upper() == "BUY":
        return ceil_to_tick(mid + slip, tick_size)
    return max(tick_size, floor_to_tick(mid - slip, tick_size))


def _synth_quote(
    spot: float,
    strike: float,
    dte: float,
    iv: float,
    opt_type: str,
    spec: McxInstrumentSpec,
) -> Tuple[float, float, float]:
    mid = max(spec.tick_size, black_76_price(spot, strike, dte, iv, 0.065, opt_type))
    spread = min(
        spec.max_allowed_spread,
        max(2.0 * spec.tick_size, round(mid * 0.008 / spec.tick_size) * spec.tick_size),
    )
    bid = max(spec.tick_size, floor_to_tick(mid - 0.5 * spread, spec.tick_size))
    ask = ceil_to_tick(bid + spread, spec.tick_size)
    return bid, ask, 0.5 * (bid + ask)


def _normalize_ist_bars(bars_df: pd.DataFrame) -> pd.DataFrame:
    df = bars_df.copy()
    ts_col = "date" if "date" in df.columns else ("Datetime" if "Datetime" in df.columns else df.columns[0])
    dt_series = pd.to_datetime(df[ts_col])
    if dt_series.dt.tz is not None:
        dt_series = dt_series.dt.tz_convert(_IST).dt.tz_localize(None)
    df["dt"] = dt_series
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)
    return df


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


def _round_strike(price: float, step: float) -> float:
    return float(round(price / step) * step)


def _summarize_trades(tdf: pd.DataFrame) -> Dict[str, Any]:
    if tdf.empty:
        return {"trades": 0, "win_rate_pct": 0.0, "gross_pnl": 0.0, "costs": 0.0, "net_pnl": 0.0, "pf": 0.0, "max_dd": 0.0}
    net = tdf["net_pnl"].astype(float)
    wins = int((net > 0).sum())
    gw = float(net[net > 0].sum())
    gl = abs(float(net[net < 0].sum()))
    eq = net.cumsum()
    dd = float((eq - eq.cummax()).min())
    return {
        "trades": len(tdf),
        "win_rate_pct": round(100.0 * wins / len(tdf), 2),
        "gross_pnl": round(float(tdf["gross_pnl"].sum()), 2),
        "costs": round(float(tdf["total_costs"].sum()), 2),
        "net_pnl": round(float(net.sum()), 2),
        "pf": round(gw / gl, 2) if gl > 0 else float("inf"),
        "max_dd": round(dd, 2),
    }
