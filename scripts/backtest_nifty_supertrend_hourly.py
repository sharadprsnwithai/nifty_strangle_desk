"""NIFTY 10:00 AM Hourly Supertrend Option Selling Backtester.

Strategy rules:
- At 10:00 AM, check the latest completed 1H Supertrend:
  - If Supertrend is below price (+1 / bullish): sell PE 2 strikes below Supertrend.
  - If Supertrend is above price (-1 / bearish): sell CE 2 strikes above Supertrend.
- On every subsequent completed hourly candle before square-off (11:00, 12:00,
  13:00, 14:00, 15:00 in clock-hour mode, or 10:15..14:15 in NSE 09:15-aligned mode):
  - If Supertrend direction flips, exit the active short option leg and
    immediately enter the new leg per the same rule.
- Square off any open position at 15:15.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from strategy.backtest import get_weekly_expiry_for_date
from strategy.costs import calculate_trade_costs
from strategy.indicators import compute_supertrend
from strategy.options_model import black_76_price, compute_fractional_dte

logger = logging.getLogger("backtest.supertrend_hourly")

DEFAULT_VIX_5M_PATH = ROOT_DIR / "data" / "nifty_vix_5m.parquet"
DEFAULT_5M_PATH = ROOT_DIR / "data" / "nifty_5m_1y.parquet"


@dataclass(frozen=True)
class SupertrendBacktestConfig:
    """Configuration for the 10:00 AM hourly Supertrend option-selling backtest."""

    st_period: int = 10
    st_multiplier: float = 3.0
    strike_step: float = 50.0
    strike_offset_steps: int = 2
    lots: int = 10
    lot_size: int = 65
    slippage: float = 0.50
    default_iv: float = 0.13
    risk_free_rate: float = 0.065
    expiry_weekday: int = 1
    entry_time: time = time(10, 0)
    exit_cutoff: time = time(15, 15)
    months: int = 5
    hourly_mode: str = "clock"  # "clock" (09:15-10:00 -> 10:00) or "nse" (09:15-10:15 -> 10:15)
    leg_sl_pct: float = 0.0  # 0.0 disables stop-loss; e.g. 0.70 = 70% leg SL
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SupertrendBacktestConfig":
        known_keys = {
            "st_period",
            "st_multiplier",
            "strike_step",
            "strike_offset_steps",
            "lots",
            "lot_size",
            "slippage",
            "default_iv",
            "risk_free_rate",
            "expiry_weekday",
            "entry_time",
            "exit_cutoff",
            "months",
            "hourly_mode",
            "leg_sl_pct",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}
        raw_entry = data.get("entry_time")
        raw_exit = data.get("exit_cutoff")
        entry_t = time.fromisoformat(raw_entry) if isinstance(raw_entry, str) else (raw_entry or time(10, 0))
        exit_t = time.fromisoformat(raw_exit) if isinstance(raw_exit, str) else (raw_exit or time(15, 15))
        return cls(
            st_period=int(data.get("st_period", 10)),
            st_multiplier=float(data.get("st_multiplier", 3.0)),
            strike_step=float(data.get("strike_step", 50.0)),
            strike_offset_steps=int(data.get("strike_offset_steps", 2)),
            lots=int(data.get("lots", 10)),
            lot_size=int(data.get("lot_size", 65)),
            slippage=float(data.get("slippage", 0.50)),
            default_iv=float(data.get("default_iv", 0.13)),
            risk_free_rate=float(data.get("risk_free_rate", 0.065)),
            expiry_weekday=int(data.get("expiry_weekday", 1)),
            entry_time=entry_t,
            exit_cutoff=exit_t,
            months=int(data.get("months", 5)),
            hourly_mode=str(data.get("hourly_mode", "clock")),
            leg_sl_pct=float(data.get("leg_sl_pct", 0.0)),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        extra = out.pop("extra", {})
        out["entry_time"] = self.entry_time.strftime("%H:%M")
        out["exit_cutoff"] = self.exit_cutoff.strftime("%H:%M")
        out.update(extra)
        return out


@dataclass(frozen=True)
class OptionTradeLeg:
    """Single closed short option leg record."""

    trade_date: date
    leg_index: int
    st_dir: int
    opt_type: str
    strike: float
    expiry: date
    entry_time: datetime
    exit_time: datetime
    spot_entry: float
    spot_exit: float
    st_entry: float
    st_exit: float
    iv_entry: float
    iv_exit: float
    entry_price: float
    exit_price: float
    quantity: int
    gross_pnl: float
    total_costs: float
    net_pnl: float
    exit_reason: str


@dataclass(frozen=True)
class BacktestSummary:
    """Aggregated backtest statistics."""

    start_date: Optional[date]
    end_date: Optional[date]
    trading_days: int
    total_legs: int
    flip_count: int
    winning_days: int
    losing_days: int
    day_win_rate_pct: float
    leg_win_rate_pct: float
    total_gross_pnl: float
    total_costs: float
    total_net_pnl: float
    avg_daily_net_pnl: float
    profit_factor: float
    max_drawdown: float
    best_day_pnl: float
    worst_day_pnl: float


def select_strike_from_supertrend(
    st_val: float,
    st_dir: int,
    strike_step: float = 50.0,
    offset_steps: int = 2,
) -> Tuple[str, float]:
    """Select option type and strike relative to the Supertrend level.

    Bullish (st_dir == +1, ST below price): sell PE ``offset_steps`` below ST.
    Bearish (st_dir == -1, ST above price): sell CE ``offset_steps`` above ST.
    """
    if st_dir not in (1, -1):
        raise ValueError(f"st_dir must be +1 or -1, got {st_dir}")
    if strike_step <= 0:
        raise ValueError(f"strike_step must be positive, got {strike_step}")

    base_strike = round(st_val / strike_step) * strike_step
    opt_type = "PE" if st_dir == 1 else "CE"
    strike = base_strike - st_dir * offset_steps * strike_step
    return opt_type, float(strike)


def _normalize_bars(bars_df: pd.DataFrame) -> pd.DataFrame:
    df = bars_df.copy()
    ts_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else df.columns[0])
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_localize(None)
    df = df.sort_values("dt").drop_duplicates(subset=["dt"]).reset_index(drop=True)
    return df


def build_hourly_supertrend_schedule(
    bars_df: pd.DataFrame,
    st_period: int = 10,
    st_multiplier: float = 3.0,
    hourly_mode: str = "clock",
) -> pd.DataFrame:
    """Resample 5m bars to 1H, compute Supertrend, and emit bar-close timestamps."""
    df = _normalize_bars(bars_df)
    if df.empty:
        return pd.DataFrame(columns=["close_dt", "st_val", "st_dir"])

    indexed = df.set_index("dt")
    offset = "15min" if hourly_mode == "nse" else None
    hourly = (
        indexed.resample("1h", offset=offset)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )

    st_val, st_dir = compute_supertrend(hourly, period=st_period, multiplier=st_multiplier)
    hourly["st_val"] = st_val
    hourly["st_dir"] = st_dir
    hourly["close_dt"] = hourly["dt"] + pd.Timedelta(hours=1)
    return hourly[["dt", "close_dt", "open", "high", "low", "close", "st_val", "st_dir"]]


def _resolve_bar_iv(row: Any, default_iv: float) -> float:
    raw_vix = getattr(row, "vix", None)
    if raw_vix is None or pd.isna(raw_vix) or float(raw_vix) <= 0:
        return default_iv
    return max(0.05, float(raw_vix) / 100.0)


def _close_leg(
    trade_date: date,
    leg_index: int,
    active: Dict[str, Any],
    exit_dt: datetime,
    spot_exit: float,
    st_exit: float,
    iv_exit: float,
    exit_price: float,
    quantity: int,
    slippage: float,
    exit_reason: str,
) -> OptionTradeLeg:
    costs = calculate_trade_costs(
        entry_price=active["entry_price"],
        exit_price=exit_price,
        quantity=quantity,
        slippage_per_share=slippage,
    )
    return OptionTradeLeg(
        trade_date=trade_date,
        leg_index=leg_index,
        st_dir=active["st_dir"],
        opt_type=active["opt_type"],
        strike=active["strike"],
        expiry=active["expiry"],
        entry_time=active["entry_time"],
        exit_time=exit_dt,
        spot_entry=active["spot_entry"],
        spot_exit=spot_exit,
        st_entry=active["st_entry"],
        st_exit=st_exit,
        iv_entry=active["iv_entry"],
        iv_exit=iv_exit,
        entry_price=active["entry_price"],
        exit_price=exit_price,
        quantity=quantity,
        gross_pnl=costs["gross_pnl"],
        total_costs=costs["total_costs"],
        net_pnl=costs["net_pnl"],
        exit_reason=exit_reason,
    )


def _open_leg(
    spot: float,
    st_val: float,
    st_dir: int,
    bar_dt: datetime,
    expiry: date,
    iv: float,
    cfg: SupertrendBacktestConfig,
) -> Dict[str, Any]:
    opt_type, strike = select_strike_from_supertrend(
        st_val=st_val,
        st_dir=st_dir,
        strike_step=cfg.strike_step,
        offset_steps=cfg.strike_offset_steps,
    )
    dte = compute_fractional_dte(expiry, bar_dt)
    entry_price = black_76_price(
        spot=spot,
        strike=strike,
        dte_days=dte,
        iv=iv,
        r=cfg.risk_free_rate,
        opt_type=opt_type,
    )
    return {
        "st_dir": st_dir,
        "opt_type": opt_type,
        "strike": strike,
        "expiry": expiry,
        "entry_time": bar_dt,
        "spot_entry": spot,
        "st_entry": st_val,
        "iv_entry": iv,
        "entry_price": entry_price,
    }


def _summarize(legs_df: pd.DataFrame, daily_df: pd.DataFrame) -> BacktestSummary:
    if daily_df.empty:
        return BacktestSummary(
            start_date=None,
            end_date=None,
            trading_days=0,
            total_legs=0,
            flip_count=0,
            winning_days=0,
            losing_days=0,
            day_win_rate_pct=0.0,
            leg_win_rate_pct=0.0,
            total_gross_pnl=0.0,
            total_costs=0.0,
            total_net_pnl=0.0,
            avg_daily_net_pnl=0.0,
            profit_factor=0.0,
            max_drawdown=0.0,
            best_day_pnl=0.0,
            worst_day_pnl=0.0,
        )

    net_daily = daily_df["net_pnl"].astype(float)
    wins = int((net_daily > 0).sum())
    losses = int((net_daily < 0).sum())
    gross_wins = float(net_daily[net_daily > 0].sum())
    gross_losses = abs(float(net_daily[net_daily < 0].sum()))
    pf = gross_wins / gross_losses if gross_losses > 0 else float("inf")

    equity = net_daily.cumsum()
    peak = equity.cummax()
    max_dd = float((equity - peak).min())

    leg_wins = int((legs_df["net_pnl"] > 0).sum()) if not legs_df.empty else 0
    flip_count = int((legs_df["exit_reason"] == "ST_FLIP").sum()) if not legs_df.empty else 0

    return BacktestSummary(
        start_date=daily_df["trade_date"].min(),
        end_date=daily_df["trade_date"].max(),
        trading_days=len(daily_df),
        total_legs=len(legs_df),
        flip_count=flip_count,
        winning_days=wins,
        losing_days=losses,
        day_win_rate_pct=round(100.0 * wins / len(daily_df), 2),
        leg_win_rate_pct=round(100.0 * leg_wins / len(legs_df), 2) if not legs_df.empty else 0.0,
        total_gross_pnl=round(float(daily_df["gross_pnl"].sum()), 2),
        total_costs=round(float(daily_df["total_costs"].sum()), 2),
        total_net_pnl=round(float(net_daily.sum()), 2),
        avg_daily_net_pnl=round(float(net_daily.mean()), 2),
        profit_factor=round(pf, 2),
        max_drawdown=round(max_dd, 2),
        best_day_pnl=round(float(net_daily.max()), 2),
        worst_day_pnl=round(float(net_daily.min()), 2),
    )


def run_supertrend_hourly_backtest(
    bars_df: pd.DataFrame,
    cfg: SupertrendBacktestConfig = SupertrendBacktestConfig(),
) -> Tuple[pd.DataFrame, pd.DataFrame, BacktestSummary]:
    """Run the 10:00 AM hourly Supertrend option-selling backtest.

    Computes 1H Supertrend on the full provided history first so ATR/bands are
    warmed up, then evaluates trades over the trailing ``cfg.months`` window.
    """
    df = _normalize_bars(bars_df)
    if df.empty:
        empty_legs = pd.DataFrame()
        empty_daily = pd.DataFrame()
        return empty_legs, empty_daily, _summarize(empty_legs, empty_daily)

    hourly = build_hourly_supertrend_schedule(
        df,
        st_period=cfg.st_period,
        st_multiplier=cfg.st_multiplier,
        hourly_mode=cfg.hourly_mode,
    )

    # Map latest completed hourly Supertrend onto every 5m bar with zero lookahead.
    df = pd.merge_asof(
        df.sort_values("dt"),
        hourly[["close_dt", "st_val", "st_dir"]].sort_values("close_dt"),
        left_on="dt",
        right_on="close_dt",
        direction="backward",
    )

    if cfg.months > 0:
        max_dt = df["dt"].max()
        cutoff_dt = (max_dt.normalize() + pd.Timedelta(days=1)) - pd.DateOffset(months=cfg.months)
        df = df[df["dt"] >= cutoff_dt].copy()

    df["trade_date"] = df["dt"].dt.date
    quantity = cfg.lots * cfg.lot_size
    legs: List[OptionTradeLeg] = []

    for trade_date, day_df in df.groupby("trade_date", sort=True):
        day_df = day_df.sort_values("dt")
        expiry, _ = get_weekly_expiry_for_date(trade_date, cfg.expiry_weekday)
        active: Optional[Dict[str, Any]] = None
        leg_idx = 0
        last_hourly_close_seen: Optional[pd.Timestamp] = None

        for row in day_df.itertuples(index=False):
            bar_dt: datetime = row.dt.to_pydatetime() if hasattr(row.dt, "to_pydatetime") else row.dt
            bar_t = bar_dt.time()
            if bar_t < cfg.entry_time:
                continue

            if pd.isna(row.st_val) or pd.isna(row.st_dir):
                continue

            spot = float(row.open)
            st_val = float(row.st_val)
            st_dir = int(row.st_dir)
            iv = _resolve_bar_iv(row, cfg.default_iv)
            hourly_close_dt = row.close_dt

            # Square off at or after exit cutoff.
            if bar_t >= cfg.exit_cutoff:
                if active is not None:
                    dte = compute_fractional_dte(expiry, bar_dt)
                    exit_price = black_76_price(
                        spot=spot,
                        strike=active["strike"],
                        dte_days=dte,
                        iv=iv,
                        r=cfg.risk_free_rate,
                        opt_type=active["opt_type"],
                    )
                    legs.append(
                        _close_leg(
                            trade_date,
                            leg_idx,
                            active,
                            bar_dt,
                            spot,
                            st_val,
                            iv,
                            exit_price,
                            quantity,
                            cfg.slippage,
                            "EOD_CUTOFF",
                        )
                    )
                    active = None
                break

            # Initial 10:00 AM entry.
            if active is None and leg_idx == 0:
                leg_idx = 1
                active = _open_leg(spot, st_val, st_dir, bar_dt, expiry, iv, cfg)
                last_hourly_close_seen = hourly_close_dt
                continue

            if active is None:
                continue

            # Optional per-leg stop loss check on 5m bar high/low spot excursion.
            if cfg.leg_sl_pct > 0:
                dte = compute_fractional_dte(expiry, bar_dt)
                worst_spot = float(row.low) if active["opt_type"] == "PE" else float(row.high)
                mark_price = black_76_price(
                    spot=worst_spot,
                    strike=active["strike"],
                    dte_days=dte,
                    iv=iv,
                    r=cfg.risk_free_rate,
                    opt_type=active["opt_type"],
                )
                sl_price = active["entry_price"] * (1.0 + cfg.leg_sl_pct)
                if mark_price >= sl_price:
                    legs.append(
                        _close_leg(
                            trade_date,
                            leg_idx,
                            active,
                            bar_dt,
                            worst_spot,
                            st_val,
                            iv,
                            sl_price,
                            quantity,
                            cfg.slippage,
                            "LEG_SL",
                        )
                    )
                    active = None
                    continue

            # Check for hourly Supertrend flip when a new hourly bar has closed.
            if hourly_close_dt != last_hourly_close_seen:
                last_hourly_close_seen = hourly_close_dt
                if st_dir != active["st_dir"]:
                    dte = compute_fractional_dte(expiry, bar_dt)
                    exit_price = black_76_price(
                        spot=spot,
                        strike=active["strike"],
                        dte_days=dte,
                        iv=iv,
                        r=cfg.risk_free_rate,
                        opt_type=active["opt_type"],
                    )
                    legs.append(
                        _close_leg(
                            trade_date,
                            leg_idx,
                            active,
                            bar_dt,
                            spot,
                            st_val,
                            iv,
                            exit_price,
                            quantity,
                            cfg.slippage,
                            "ST_FLIP",
                        )
                    )
                    leg_idx += 1
                    active = _open_leg(spot, st_val, st_dir, bar_dt, expiry, iv, cfg)

        # Fallback if a day ended before exit_cutoff (e.g., half-day/special session).
        if active is not None:
            last_row = day_df.iloc[-1]
            last_dt = last_row["dt"].to_pydatetime() if hasattr(last_row["dt"], "to_pydatetime") else last_row["dt"]
            last_spot = float(last_row["close"])
            last_st = float(last_row["st_val"]) if not pd.isna(last_row["st_val"]) else active["st_entry"]
            last_iv = _resolve_bar_iv(last_row, cfg.default_iv)
            dte = compute_fractional_dte(expiry, last_dt)
            exit_price = black_76_price(
                spot=last_spot,
                strike=active["strike"],
                dte_days=dte,
                iv=last_iv,
                r=cfg.risk_free_rate,
                opt_type=active["opt_type"],
            )
            legs.append(
                _close_leg(
                    trade_date,
                    leg_idx,
                    active,
                    last_dt,
                    last_spot,
                    last_st,
                    last_iv,
                    exit_price,
                    quantity,
                    cfg.slippage,
                    "SESSION_END",
                )
            )

    legs_df = pd.DataFrame([asdict(leg) for leg in legs])
    if legs_df.empty:
        daily_df = pd.DataFrame()
        return legs_df, daily_df, _summarize(legs_df, daily_df)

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


def load_nifty_5m_data(data_path: Optional[Path] = None) -> pd.DataFrame:
    """Load NIFTY 5m bars (preferring nifty_vix_5m.parquet for per-bar India VIX)."""
    if data_path is not None:
        return pd.read_parquet(data_path)
    if DEFAULT_VIX_5M_PATH.exists():
        return pd.read_parquet(DEFAULT_VIX_5M_PATH)
    if DEFAULT_5M_PATH.exists():
        return pd.read_parquet(DEFAULT_5M_PATH)
    raise FileNotFoundError("No NIFTY 5m parquet cache found in data/.")


def _print_report(legs_df: pd.DataFrame, daily_df: pd.DataFrame, summary: BacktestSummary, cfg: SupertrendBacktestConfig) -> None:
    print(
        f"\n=== NIFTY 10:00 AM Hourly Supertrend({cfg.st_period}, {cfg.st_multiplier}) "
        f"Option Selling ({cfg.months}M, mode={cfg.hourly_mode}, lots={cfg.lots}x{cfg.lot_size}) ==="
    )
    print(f"Period          : {summary.start_date} to {summary.end_date} ({summary.trading_days} trading days)")
    print(f"Total Legs      : {summary.total_legs} (Flips: {summary.flip_count})")
    print(f"Day Win Rate    : {summary.day_win_rate_pct:.2f}% ({summary.winning_days}W / {summary.losing_days}L)")
    print(f"Leg Win Rate    : {summary.leg_win_rate_pct:.2f}%")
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
                gross_pnl=("gross_pnl", "sum"),
                costs=("total_costs", "sum"),
                net_pnl=("net_pnl", "sum"),
            )
            .sort_values("month")
        )
        print("\n--- Monthly Breakdown ---")
        print(monthly.to_string(index=False))

    if not legs_df.empty:
        by_type = (
            legs_df.groupby("opt_type", as_index=False)
            .agg(
                legs=("leg_index", "count"),
                win_rate=("net_pnl", lambda s: round(100.0 * (s > 0).mean(), 2)),
                net_pnl=("net_pnl", "sum"),
            )
        )
        print("\n--- By Option Type ---")
        print(by_type.to_string(index=False))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest NIFTY 10:00 AM Hourly Supertrend Option Selling")
    parser.add_argument("--months", type=int, default=5)
    parser.add_argument("--st-period", type=int, default=10)
    parser.add_argument("--st-mult", type=float, default=3.0)
    parser.add_argument("--strike-step", type=float, default=50.0)
    parser.add_argument("--offset-steps", type=int, default=2)
    parser.add_argument("--lots", type=int, default=10)
    parser.add_argument("--lot-size", type=int, default=65)
    parser.add_argument("--expiry-weekday", type=int, default=1)
    parser.add_argument("--slippage", type=float, default=0.50)
    parser.add_argument("--hourly-mode", choices=["clock", "nse"], default="clock")
    parser.add_argument("--leg-sl-pct", type=float, default=0.0)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--output", type=str, default="data/backtest_nifty_supertrend_hourly_5m.csv")
    args = parser.parse_args(argv)

    cfg = SupertrendBacktestConfig(
        st_period=args.st_period,
        st_multiplier=args.st_mult,
        strike_step=args.strike_step,
        strike_offset_steps=args.offset_steps,
        lots=args.lots,
        lot_size=args.lot_size,
        expiry_weekday=args.expiry_weekday,
        slippage=args.slippage,
        months=args.months,
        hourly_mode=args.hourly_mode,
        leg_sl_pct=args.leg_sl_pct,
    )
    bars = load_nifty_5m_data(Path(args.data) if args.data else None)
    legs_df, daily_df, summary = run_supertrend_hourly_backtest(bars, cfg)
    _print_report(legs_df, daily_df, summary, cfg)

    if args.output and not legs_df.empty:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        legs_df.to_csv(out_path, index=False)
        print(f"\nSaved trade log to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
