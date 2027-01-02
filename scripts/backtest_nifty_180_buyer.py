"""1-minute real option-chain backtester for DESK5_NIFTY_180_BUYER (U3b & legacy comparison)."""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
import sys
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tabulate import tabulate

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from strategy.costs import calculate_long_option_costs
from strategy.nifty_180_buyer.specs import DEFAULT_180_SPECS

DEFAULT_PARQUET_1M = ROOT_DIR / "nifty50_2025.parquet"
MARKET_OPEN_MINUTE = 9 * 60 + 15
SESSION_MINUTES = 375
MIN_FULL_DAY_BARS = 300
MIN_OPTION_ENTRY_PRICE = 15.0
NIFTY_2025_LOT_SIZE = 75

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(OSError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class BacktestConfig:
    """Immutable run parameters for the NIFTY 180 Buyer 1m backtest."""

    lot_size: int = NIFTY_2025_LOT_SIZE
    lots: int = 1
    slippage_per_share: float = 0.25
    skip_dte0: bool = False
    strike_step: float = DEFAULT_180_SPECS.strike_step
    entry_end_min: int = 19  # 09:30..09:34 (300s grace matching DEFAULT_180_SPECS)
    hold_mins: int = DEFAULT_180_SPECS.hold_minutes
    exit_max_min: int = 34  # 09:49 close = 09:50 hard cap
    require_open_dir: bool = DEFAULT_180_SPECS.require_open_dir
    be_trigger_pts: float = DEFAULT_180_SPECS.be_trigger_points
    be_offset_pts: float = DEFAULT_180_SPECS.be_offset_points
    min_watch_price: float = DEFAULT_180_SPECS.min_watch_price
    max_open_ext_pct: float = DEFAULT_180_SPECS.max_open_ext_pct
    spot_momentum_mins: int = DEFAULT_180_SPECS.spot_momentum_minutes
    opp_decay_max_ratio: float = DEFAULT_180_SPECS.opp_decay_max_ratio
    stall_exit_mins: int = DEFAULT_180_SPECS.stall_exit_minutes
    stall_min_gain: float = DEFAULT_180_SPECS.stall_min_gain
    vix_min: float = 0.0
    vix_max: float = 0.0
    vix_ma_days: int = 0

    def __post_init__(self) -> None:
        if self.lot_size <= 0 or self.lots <= 0:
            raise ValueError("lot_size and lots must be positive")
        if self.slippage_per_share < 0:
            raise ValueError("slippage_per_share must be non-negative")
        if self.hold_mins < 0:
            raise ValueError("hold_mins must be non-negative")
        if self.entry_end_min < 15:
            raise ValueError("entry_end_min must be >= 15 (09:30)")
        if self.be_trigger_pts < 0:
            raise ValueError("be_trigger_pts must be non-negative")
        if self.be_trigger_pts > 0 and self.be_offset_pts > self.be_trigger_pts:
            raise ValueError("be_offset_pts must be <= be_trigger_pts")
        if self.min_watch_price < 0:
            raise ValueError("min_watch_price must be non-negative")
        if self.max_open_ext_pct < 0:
            raise ValueError("max_open_ext_pct must be non-negative")
        if self.spot_momentum_mins < 0:
            raise ValueError("spot_momentum_mins must be non-negative")
        if self.opp_decay_max_ratio < 0 or not math.isfinite(self.opp_decay_max_ratio):
            raise ValueError("opp_decay_max_ratio must be finite and non-negative")
        if self.stall_exit_mins < 0:
            raise ValueError("stall_exit_mins must be non-negative")
        if self.vix_min < 0 or self.vix_max < 0 or self.vix_ma_days < 0:
            raise ValueError("vix bounds and vix_ma_days must be non-negative")

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size


@dataclass(frozen=True)
class TradeRecord:
    """Completed option-buying trade record."""

    strategy: str
    trade_date: date
    is_expiry: bool
    opt_type: str  # "CE" or "PE"
    strike: int
    entry_min: int
    exit_min: int
    entry_spot: float
    exit_spot: float
    entry_price: float
    exit_price: float
    quantity: int
    exit_reason: str
    gross_pnl: float
    total_costs: float
    net_pnl: float
    brokerage: float = 0.0
    stt: float = 0.0
    other_taxes: float = 0.0
    slippage: float = 0.0

    @property
    def hold_mins(self) -> int:
        return self.exit_min - self.entry_min + 1

    @property
    def option_points(self) -> float:
        return self.exit_price - self.entry_price


@dataclass(frozen=True)
class OptionChain1m:
    """Pre-indexed 1-minute option chain and minute-level spot panel."""

    valid_days: Tuple[date, ...]
    is_expiry_by_day: np.ndarray
    day_panels: Tuple[pd.DataFrame, ...]
    keys_sorted: np.ndarray
    opt_open: np.ndarray
    opt_high: np.ndarray
    opt_low: np.ndarray
    opt_close: np.ndarray
    lot_size_by_day: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class SummaryMetrics:
    """Aggregated performance and risk metrics across a trade sequence."""

    label: str
    trades: int
    win_rate_pct: float
    avg_points: float
    gross_pnl: float
    total_costs: float
    net_pnl: float
    profit_factor: float
    max_drawdown: float
    ret_over_dd: float
    daily_sharpe: float
    h1_pnl: float
    h2_pnl: float
    non_exp_pnl: float
    exp_pnl: float
    avg_entry_price: float
    avg_hold_mins: float
    worst_trade: float
    best_trade: float
    positive_months: int
    total_months: int


def make_option_key(is_put: int, strike_i: int, day_idx: int, min_of_day: int) -> int:
    """Pack ``(is_put, strike, day_idx, min_of_day)`` into a sortable int64 key."""
    return (is_put << 48) | (strike_i << 24) | (day_idx << 10) | min_of_day


def lookup_option_index(keys_sorted: np.ndarray, key: int) -> int:
    """Return array index for ``key`` in ``keys_sorted``, or ``-1`` if absent."""
    pos = int(np.searchsorted(keys_sorted, key))
    if pos < len(keys_sorted) and int(keys_sorted[pos]) == key:
        return pos
    return -1


def _detect_expiry_days(
    atm_call: pd.DataFrame,
    atm_put: pd.DataFrame,
    num_days: int,
) -> np.ndarray:
    end_straddle = (
        atm_call.groupby("day_idx")["close"].last() + atm_put.groupby("day_idx")["close"].last()
    )
    open_straddle = (
        atm_call.groupby("day_idx")["open"].first() + atm_put.groupby("day_idx")["open"].first()
    )
    end_spot = atm_call.groupby("day_idx")["spot"].last()
    flags = np.zeros(num_days, dtype=bool)
    for i in range(num_days):
        e_straddle = float(end_straddle.get(i, 0.0) or 0.0)
        e_spot = float(end_spot.get(i, 0.0) or 0.0)
        if e_straddle <= 0.0 or e_spot <= 0.0:
            continue
        end_pct = e_straddle / max(e_spot, 1.0) * 100.0
        next_jump = False
        if i + 1 < num_days:
            n_open = float(open_straddle.get(i + 1, 0.0) or 0.0)
            next_jump = n_open > 1.8 * max(e_straddle, 1.0)
        if end_pct < 0.25 or next_jump:
            flags[i] = True
    return flags


def build_option_chain_1m(raw_df: pd.DataFrame, min_day_bars: int = MIN_FULL_DAY_BARS) -> OptionChain1m:
    """Normalize and index a 1-minute option-chain DataFrame without lookahead."""
    if {"timestamp", "expiry", "strike_price", "ltp", "underlying_spot_price"}.issubset(raw_df.columns):
        return _build_ltp_option_chain_1m(raw_df, min_day_bars=min_day_bars)

    df = raw_df.drop_duplicates(subset=["ist", "option_type", "strike"], keep="last").copy()
    df["trade_date"] = pd.to_datetime(df["ist"]).dt.date
    df["min_of_day"] = (
        pd.to_datetime(df["ist"]).dt.hour * 60 + pd.to_datetime(df["ist"]).dt.minute
    ) - MARKET_OPEN_MINUTE
    df = df[(df["min_of_day"] >= 0) & (df["min_of_day"] < SESSION_MINUTES)].copy()

    atm_c_all = df[(df["strike_offset"] == 0) & (df["option_type"] == "CALL")]
    counts = atm_c_all.groupby("trade_date")["min_of_day"].nunique()
    valid_days = tuple(sorted(counts[counts >= min_day_bars].index.tolist()))
    if not valid_days:
        empty_f = np.empty(0, dtype=np.float32)
        return OptionChain1m((), np.empty(0, dtype=bool), (), np.empty(0, dtype=np.int64), empty_f, empty_f, empty_f, empty_f)

    valid_set = set(valid_days)
    df = df[df["trade_date"].isin(valid_set)].copy()
    day_to_idx = {d: i for i, d in enumerate(valid_days)}
    df["day_idx"] = df["trade_date"].map(day_to_idx).astype(np.int32)
    df["is_put"] = (df["option_type"] == "PUT").astype(np.int8)
    df["strike_i"] = np.round(df["strike"]).astype(np.int32)

    atm_c = df[(df["strike_offset"] == 0) & (df["is_put"] == 0)].sort_values(["day_idx", "min_of_day"])
    atm_p = df[(df["strike_offset"] == 0) & (df["is_put"] == 1)].sort_values(["day_idx", "min_of_day"])
    is_expiry = _detect_expiry_days(atm_c, atm_p, len(valid_days))

    keys = (
        (df["is_put"].to_numpy(dtype=np.int64) << 48)
        | (df["strike_i"].to_numpy(dtype=np.int64) << 24)
        | (df["day_idx"].to_numpy(dtype=np.int64) << 10)
        | df["min_of_day"].to_numpy(dtype=np.int64)
    )
    order = np.argsort(keys)

    spot_panel = atm_c[["day_idx", "trade_date", "min_of_day", "spot", "strike_i"]].rename(
        columns={"strike_i": "atm_strike"}
    )
    spot_panel["is_expiry"] = spot_panel["day_idx"].map(lambda idx: bool(is_expiry[int(idx)]))

    panels = tuple(
        g.sort_values("min_of_day").reset_index(drop=True)
        for _, g in spot_panel.groupby("day_idx", sort=True)
    )
    return OptionChain1m(
        valid_days=valid_days,
        is_expiry_by_day=is_expiry,
        day_panels=panels,
        keys_sorted=keys[order],
        opt_open=df["open"].to_numpy(dtype=np.float32)[order],
        opt_high=df["high"].to_numpy(dtype=np.float32)[order],
        opt_low=df["low"].to_numpy(dtype=np.float32)[order],
        opt_close=df["close"].to_numpy(dtype=np.float32)[order],
    )


def _infer_contract_lot_size(volumes: Sequence[int], exp_date: date) -> int:
    """Infer NSE NIFTY lot size from contract volume GCD, falling back to NSE schedule."""
    pos_vols = [int(v) for v in volumes if v and int(v) > 0]
    if pos_vols:
        g = math.gcd(*pos_vols)
        if g in (25, 50, 65, 75):
            return g
    if exp_date >= date(2026, 1, 1):
        return 65
    if exp_date >= date(2025, 1, 1) and exp_date != date(2025, 1, 30):
        return 75
    return 25


def _build_ltp_option_chain_1m(
    raw_df: pd.DataFrame,
    min_day_bars: int = 35,
    strike_step: float = DEFAULT_180_SPECS.strike_step,
) -> OptionChain1m:
    """Normalize and index a 1-minute LTP snapshot DataFrame (final_merged_output schema)."""
    empty_f = np.empty(0, dtype=np.float32)
    if raw_df.empty:
        return OptionChain1m((), np.empty(0, dtype=bool), (), np.empty(0, dtype=np.int64), empty_f, empty_f, empty_f, empty_f, ())

    df = raw_df.copy()
    ts = pd.to_datetime(df["timestamp"])
    exp_ts = pd.to_datetime(df["expiry"])
    df["trade_date"] = ts.dt.date
    df["exp_date"] = exp_ts.dt.date
    df["min_of_day"] = (ts.dt.hour * 60 + ts.dt.minute) - MARKET_OPEN_MINUTE
    df = df[
        (df["min_of_day"] >= 0)
        & (df["min_of_day"] < SESSION_MINUTES)
        & (df["exp_date"] >= df["trade_date"])
    ].copy()
    if df.empty:
        return OptionChain1m((), np.empty(0, dtype=bool), (), np.empty(0, dtype=np.int64), empty_f, empty_f, empty_f, empty_f, ())

    nearest_exp = df.groupby("trade_date")["exp_date"].min()
    df = df.merge(nearest_exp.rename("nearest_exp"), on="trade_date", how="inner")
    df = df[df["exp_date"] == df["nearest_exp"]].copy()
    df = df.drop_duplicates(subset=["trade_date", "min_of_day", "option_type", "strike_price"], keep="last").copy()

    day_bar_counts = df.groupby("trade_date")["min_of_day"].nunique()
    valid_days = tuple(sorted(day_bar_counts[day_bar_counts >= min_day_bars].index.tolist()))
    if not valid_days:
        return OptionChain1m((), np.empty(0, dtype=bool), (), np.empty(0, dtype=np.int64), empty_f, empty_f, empty_f, empty_f, ())

    valid_set = set(valid_days)
    df = df[df["trade_date"].isin(valid_set)].copy()
    day_to_idx = {d: i for i, d in enumerate(valid_days)}
    df["day_idx"] = df["trade_date"].map(day_to_idx).astype(np.int32)
    opt_upper = df["option_type"].astype(str).str.upper()
    df["is_put"] = opt_upper.isin(("PE", "PUT")).astype(np.int8)
    df["strike_i"] = np.round(df["strike_price"]).astype(np.int32)

    is_expiry = np.array([nearest_exp[d] == d for d in valid_days], dtype=bool)
    exp_lot_sizes: Dict[date, int] = {}
    if "volume" in df.columns:
        for exp_d, grp in df.groupby("exp_date"):
            exp_lot_sizes[exp_d] = _infer_contract_lot_size(grp["volume"].tolist(), exp_d)
    lot_size_by_day = tuple(
        exp_lot_sizes.get(nearest_exp[d], _infer_contract_lot_size((), nearest_exp[d]))
        for d in valid_days
    )

    keys = (
        (df["is_put"].to_numpy(dtype=np.int64) << 48)
        | (df["strike_i"].to_numpy(dtype=np.int64) << 24)
        | (df["day_idx"].to_numpy(dtype=np.int64) << 10)
        | df["min_of_day"].to_numpy(dtype=np.int64)
    )
    order = np.argsort(keys)
    ltp_arr = df["ltp"].to_numpy(dtype=np.float32)[order]

    spot_panel = (
        df.dropna(subset=["underlying_spot_price"])
        .drop_duplicates(subset=["day_idx", "min_of_day"])
        [["day_idx", "trade_date", "min_of_day", "underlying_spot_price"]]
        .rename(columns={"underlying_spot_price": "spot"})
        .copy()
    )
    spot_panel["atm_strike"] = (np.round(spot_panel["spot"] / strike_step) * strike_step).astype(np.int32)
    spot_panel["is_expiry"] = spot_panel["day_idx"].map(lambda idx: bool(is_expiry[int(idx)]))
    panels = tuple(
        g.sort_values("min_of_day").reset_index(drop=True)
        for _, g in spot_panel.groupby("day_idx", sort=True)
    )
    return OptionChain1m(
        valid_days=valid_days,
        is_expiry_by_day=is_expiry,
        day_panels=panels,
        keys_sorted=keys[order],
        opt_open=ltp_arr,
        opt_high=ltp_arr,
        opt_low=ltp_arr,
        opt_close=ltp_arr,
        lot_size_by_day=lot_size_by_day,
    )


def load_1m_option_chain(
    parquet_path: Path,
    morning_only: bool = True,
) -> OptionChain1m:
    """Load and pre-index either OHLC (nifty50_2025) or LTP (final_merged_output) parquet."""
    pf = pq.ParquetFile(parquet_path)
    names = set(pf.schema_arrow.names)
    if {"timestamp", "expiry", "strike_price", "ltp", "underlying_spot_price"}.issubset(names):
        cols = ["timestamp", "expiry", "strike_price", "option_type", "ltp", "underlying_spot_price"]
        if "volume" in names:
            cols.append("volume")
        parts: List[pd.DataFrame] = []
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=cols)
            if morning_only:
                ts = tbl["timestamp"]
                mask = pc.and_(
                    pc.equal(pc.hour(ts), 9),
                    pc.and_(pc.greater_equal(pc.minute(ts), 15), pc.less_equal(pc.minute(ts), 59)),
                )
                tbl = tbl.filter(mask)
            if len(tbl) > 0:
                parts.append(tbl.to_pandas())
        raw_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
        return _build_ltp_option_chain_1m(raw_df, min_day_bars=35)

    cols = ["ist", "strike_offset", "option_type", "strike", "spot", "open", "high", "low", "close"]
    return build_option_chain_1m(pd.read_parquet(parquet_path, columns=cols))


def simulate_long_option_trade(
    chain: OptionChain1m,
    strategy: str,
    day_idx: int,
    trade_date: date,
    is_expiry: bool,
    opt_type: str,
    strike_i: int,
    entry_min: int,
    entry_spot: float,
    spot_by_min: np.ndarray,
    quantity: int,
    hold_mins: int = 15,
    sl_points: float = DEFAULT_180_SPECS.sl_points,
    tp_points: float = DEFAULT_180_SPECS.tp_points,
    be_trigger_points: float = 0.0,
    be_offset_points: float = 0.0,
    stall_exit_mins: int = 0,
    stall_min_gain: float = 0.0,
    max_exit_min: Optional[int] = None,
    slippage_per_share: float = 0.25,
    min_entry_price: float = MIN_OPTION_ENTRY_PRICE,
) -> Optional[TradeRecord]:
    """Simulate a fixed-strike long option fill at ``entry_min`` open with pessimistic SL-first exit."""
    is_put = 1 if opt_type == "PE" else 0
    ent_idx = lookup_option_index(chain.keys_sorted, make_option_key(is_put, strike_i, day_idx, entry_min))
    if ent_idx < 0:
        return None
    entry_px = float(chain.opt_open[ent_idx])
    if not np.isfinite(entry_px) or entry_px < min_entry_price:
        return None

    sl_px = max(0.0, entry_px - sl_points) if sl_points > 0.0 else 0.0
    tp_px = (entry_px + tp_points) if tp_points > 0.0 else float("inf")
    cap_min = SESSION_MINUTES - 5 if max_exit_min is None else min(SESSION_MINUTES - 5, max_exit_min)
    last_min = cap_min if hold_mins <= 0 else min(entry_min + hold_mins - 1, cap_min)

    exit_px = entry_px
    exit_min = entry_min
    exit_reason = "TIME_EXIT"
    last_close = entry_px
    last_valid_min = entry_min

    for m in range(entry_min, last_min + 1):
        idx = lookup_option_index(chain.keys_sorted, make_option_key(is_put, strike_i, day_idx, m))
        if idx < 0:
            continue
        bar_o = float(chain.opt_open[idx])
        bar_h = float(chain.opt_high[idx])
        bar_l = float(chain.opt_low[idx])
        bar_c = float(chain.opt_close[idx])
        last_close = bar_c
        last_valid_min = m

        # Pessimistic intrabar ordering: SL checked before TP on the same 1m bar.
        if sl_px > 0.0 and bar_l <= sl_px:
            exit_px = bar_o if (m > entry_min and bar_o < sl_px) else sl_px
            exit_min = m
            exit_reason = "SL_HIT"
            break
        if np.isfinite(tp_px) and bar_h >= tp_px:
            exit_px = tp_px
            exit_min = m
            exit_reason = "TP_HIT"
            break

        if (
            stall_exit_mins > 0
            and (m - entry_min + 1) >= stall_exit_mins
            and bar_c < (entry_px + stall_min_gain)
        ):
            exit_px = bar_c
            exit_min = m
            exit_reason = "STALL_EXIT"
            break

        # Causal breakeven upgrade evaluated at bar close for subsequent bars only.
        if be_trigger_points > 0.0 and (bar_c - entry_px) >= be_trigger_points:
            sl_px = max(sl_px, entry_px + be_offset_points)
    else:
        exit_px = last_close
        exit_min = last_valid_min

    exit_spot = (
        float(spot_by_min[exit_min])
        if exit_min < len(spot_by_min) and np.isfinite(spot_by_min[exit_min])
        else entry_spot
    )
    cost = calculate_long_option_costs(entry_px, exit_px, quantity, slippage_per_share)
    other_taxes = round(
        float(cost["exchange_turnover_fee"])
        + float(cost["sebi_fee"])
        + float(cost["stamp_duty"])
        + float(cost["gst"]),
        2,
    )
    return TradeRecord(
        strategy=strategy,
        trade_date=trade_date,
        is_expiry=is_expiry,
        opt_type=opt_type,
        strike=strike_i,
        entry_min=entry_min,
        exit_min=exit_min,
        entry_spot=entry_spot,
        exit_spot=exit_spot,
        entry_price=round(entry_px, 2),
        exit_price=round(exit_px, 2),
        quantity=quantity,
        exit_reason=exit_reason,
        gross_pnl=float(cost["gross_pnl"]),
        total_costs=float(cost["total_costs"]),
        net_pnl=float(cost["net_pnl"]),
        brokerage=float(cost["brokerage"]),
        stt=float(cost["stt"]),
        other_taxes=other_taxes,
        slippage=float(cost["total_slippage"]),
    )


def _spot_array(day_df: pd.DataFrame) -> np.ndarray:
    arr = np.full(SESSION_MINUTES, np.nan, dtype=np.float64)
    arr[day_df["min_of_day"].to_numpy(dtype=np.int32)] = day_df["spot"].to_numpy(dtype=np.float64)
    return arr


def load_vix_daily_context(vix_parquet: Path, ma_days: int = 20) -> Dict[date, Tuple[float, Optional[float]]]:
    """Load daily ``(vix_0930, prior_N_day_closing_ma)`` lookup from 5m India VIX parquet."""
    if not vix_parquet.exists():
        return {}
    df = pd.read_parquet(vix_parquet)
    if df.empty or "vix" not in df.columns:
        return {}
    ts_col = "date" if "date" in df.columns else df.columns[0]
    dt = pd.to_datetime(df[ts_col])
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.assign(_dt=dt, _d=dt.dt.date, _hhmm=dt.dt.hour * 100 + dt.dt.minute).sort_values("_dt")
    daily = df.groupby("_d").agg(vix_open=("vix", "first"), vix_close=("vix", "last"))
    v30 = df[df["_hhmm"] == 930].groupby("_d")["vix"].first()
    v25 = df[df["_hhmm"] == 925].groupby("_d")["vix"].first()
    daily["vix_0930"] = v30.fillna(v25).fillna(daily["vix_open"])
    daily["vix_ma"] = daily["vix_close"].shift(1).rolling(ma_days).mean() if ma_days > 0 else np.nan
    out: Dict[date, Tuple[float, Optional[float]]] = {}
    for d, row in daily.iterrows():
        v0 = float(row["vix_0930"])
        ma = float(row["vix_ma"]) if pd.notna(row["vix_ma"]) else None
        out[d] = (v0, ma)
    return out


def run_nifty_180_1m(
    chain: OptionChain1m,
    cfg: BacktestConfig,
    label: str = "DESK5_NIFTY_180_BUYER",
    skip_dte0: Optional[bool] = None,
    entry_end_min: Optional[int] = None,
    require_open_dir: Optional[bool] = None,
    be_trigger_points: Optional[float] = None,
    be_offset_points: Optional[float] = None,
    hold_mins: Optional[int] = None,
    max_exit_min: Optional[int] = None,
    min_watch_price: Optional[float] = None,
    max_open_ext_pct: Optional[float] = None,
    spot_momentum_mins: Optional[int] = None,
    opp_decay_max_ratio: Optional[float] = None,
    stall_exit_mins: Optional[int] = None,
    stall_min_gain: Optional[float] = None,
    vix_context: Optional[Mapping[date, Tuple[float, Optional[float]]]] = None,
    vix_min: Optional[float] = None,
    vix_max: Optional[float] = None,
    require_vix_le_ma: Optional[bool] = None,
    auto_lot_size: bool = False,
) -> List[TradeRecord]:
    """Mirror ``DESK5_NIFTY_180_BUYER`` U4M (09:25 [155,180], 09:30-09:35, Spot 3m + Opp <= -3%, ext<=0.30%, BE+15, 8m stall)."""
    eff_skip = cfg.skip_dte0 if skip_dte0 is None else skip_dte0
    eff_end_min = cfg.entry_end_min if entry_end_min is None else max(15, entry_end_min)
    eff_open_dir = cfg.require_open_dir if require_open_dir is None else require_open_dir
    eff_be_trig = cfg.be_trigger_pts if be_trigger_points is None else be_trigger_points
    eff_be_off = cfg.be_offset_pts if be_offset_points is None else be_offset_points
    eff_hold = cfg.hold_mins if hold_mins is None else hold_mins
    eff_max_exit = cfg.exit_max_min if max_exit_min is None else max_exit_min
    eff_min_watch = cfg.min_watch_price if min_watch_price is None else min_watch_price
    eff_max_ext = cfg.max_open_ext_pct if max_open_ext_pct is None else max_open_ext_pct
    eff_spot_mom = cfg.spot_momentum_mins if spot_momentum_mins is None else spot_momentum_mins
    eff_opp_decay = cfg.opp_decay_max_ratio if opp_decay_max_ratio is None else opp_decay_max_ratio
    eff_stall_mins = cfg.stall_exit_mins if stall_exit_mins is None else stall_exit_mins
    eff_stall_gain = cfg.stall_min_gain if stall_min_gain is None else stall_min_gain
    eff_vix_min = cfg.vix_min if vix_min is None else vix_min
    eff_vix_max = cfg.vix_max if vix_max is None else vix_max
    eff_vix_ma = (cfg.vix_ma_days > 0) if require_vix_le_ma is None else require_vix_le_ma
    step = int(round(DEFAULT_180_SPECS.strike_step))
    trades: List[TradeRecord] = []

    for ddf in chain.day_panels:
        day_idx = int(ddf["day_idx"].iloc[0])
        t_date: date = ddf["trade_date"].iloc[0]
        is_exp = bool(ddf["is_expiry"].iloc[0])
        if eff_skip and is_exp:
            continue
        if vix_context is not None and (eff_vix_min > 0.0 or eff_vix_max > 0.0 or eff_vix_ma):
            v_info = vix_context.get(t_date)
            if v_info is not None:
                v0, v_ma = v_info
                if eff_vix_min > 0.0 and v0 < eff_vix_min:
                    continue
                if eff_vix_max > 0.0 and v0 > eff_vix_max:
                    continue
                if eff_vix_ma and v_ma is not None and v0 > v_ma:
                    continue
        row_open = ddf[ddf["min_of_day"] == 0]
        row_25 = ddf[ddf["min_of_day"] == 10]
        if row_open.empty or row_25.empty:
            continue
        open_0915 = float(row_open["spot"].iloc[0])
        atm_25 = int(row_25["atm_strike"].iloc[0])
        spot_25 = float(row_25["spot"].iloc[0])
        spot_arr = _spot_array(ddf)

        watch: Dict[str, Tuple[int, float]] = {}
        for opt_type, is_put in (("CE", 0), ("PE", 1)):
            best: Optional[Tuple[float, float, int, float]] = None
            for off in range(-10, 11):
                st = atm_25 + step * off
                idx = lookup_option_index(chain.keys_sorted, make_option_key(is_put, st, day_idx, 10))
                if idx < 0:
                    continue
                px = float(chain.opt_open[idx])
                if px > 0.0 and eff_min_watch <= px <= DEFAULT_180_SPECS.entry_threshold:
                    sort_key = (px, -abs(st - spot_25), -st)
                    if best is None or sort_key > best[:3]:
                        best = (sort_key[0], sort_key[1], st, px)
            if best is not None:
                watch[opt_type] = (best[2], best[3])
        if not watch:
            continue

        chosen: Optional[Tuple[float, int, str, int, float, int]] = None
        for em in range(15, eff_end_min + 1):
            sp_e = float(spot_arr[em]) if em < len(spot_arr) and np.isfinite(spot_arr[em]) else np.nan
            if not np.isfinite(sp_e):
                continue
            qualified: List[Tuple[float, int, str, int, float, int]] = []
            for opt_type, (st, _w_px) in watch.items():
                if eff_open_dir and ((opt_type == "CE" and sp_e <= open_0915) or (opt_type == "PE" and sp_e >= open_0915)):
                    continue
                if eff_max_ext > 0.0 and open_0915 > 0.0:
                    signed_move = (sp_e - open_0915) if opt_type == "CE" else (open_0915 - sp_e)
                    if (signed_move / open_0915) * 100.0 > eff_max_ext:
                        continue
                if eff_spot_mom > 0:
                    ref_m = em - eff_spot_mom
                    sp_ref = float(spot_arr[ref_m]) if 0 <= ref_m < len(spot_arr) and np.isfinite(spot_arr[ref_m]) else np.nan
                    if not np.isfinite(sp_ref) or (opt_type == "CE" and sp_e <= sp_ref) or (opt_type == "PE" and sp_e >= sp_ref):
                        continue
                is_put = 1 if opt_type == "PE" else 0
                if eff_opp_decay > 0.0:
                    opp_type = "PE" if opt_type == "CE" else "CE"
                    if opp_type in watch:
                        opp_st, opp_w_px = watch[opp_type]
                        opp_idx = lookup_option_index(chain.keys_sorted, make_option_key(1 - is_put, opp_st, day_idx, em))
                        if opp_idx < 0 or float(chain.opt_open[opp_idx]) > opp_w_px * eff_opp_decay:
                            continue
                idx = lookup_option_index(chain.keys_sorted, make_option_key(is_put, st, day_idx, em))
                if idx < 0:
                    continue
                px = float(chain.opt_open[idx])
                if DEFAULT_180_SPECS.entry_threshold < px <= DEFAULT_180_SPECS.max_entry_price:
                    qualified.append((px, 1 if opt_type == "CE" else 0, opt_type, st, sp_e, em))
            if qualified:
                qualified.sort(reverse=True)
                chosen = qualified[0]
                break
        if chosen is None:
            continue

        _, _, win_type, win_strike, win_spot, win_em = chosen
        day_lot_size = (
            chain.lot_size_by_day[day_idx]
            if (auto_lot_size and chain.lot_size_by_day is not None and day_idx < len(chain.lot_size_by_day))
            else cfg.lot_size
        )
        trade = simulate_long_option_trade(
            chain=chain,
            strategy=label,
            day_idx=day_idx,
            trade_date=t_date,
            is_expiry=is_exp,
            opt_type=win_type,
            strike_i=win_strike,
            entry_min=win_em,
            entry_spot=win_spot,
            spot_by_min=spot_arr,
            quantity=cfg.lots * day_lot_size,
            hold_mins=eff_hold,
            sl_points=DEFAULT_180_SPECS.sl_points,
            tp_points=DEFAULT_180_SPECS.tp_points,
            be_trigger_points=eff_be_trig,
            be_offset_points=eff_be_off,
            stall_exit_mins=eff_stall_mins,
            stall_min_gain=eff_stall_gain,
            max_exit_min=eff_max_exit,
            slippage_per_share=cfg.slippage_per_share,
        )
        if trade is not None:
            trades.append(trade)
    return trades


def summarize_trades(
    label: str,
    trades: Sequence[TradeRecord],
    all_dates: Sequence[date],
) -> SummaryMetrics:
    """Compute portfolio performance and drawdown summary statistics."""
    if not trades:
        return SummaryMetrics(
            label=label, trades=0, win_rate_pct=0.0, avg_points=0.0,
            gross_pnl=0.0, total_costs=0.0, net_pnl=0.0, profit_factor=0.0,
            max_drawdown=0.0, ret_over_dd=0.0, daily_sharpe=0.0,
            h1_pnl=0.0, h2_pnl=0.0, non_exp_pnl=0.0, exp_pnl=0.0,
            avg_entry_price=0.0, avg_hold_mins=0.0, worst_trade=0.0,
            best_trade=0.0, positive_months=0, total_months=0,
        )

    nets = np.array([t.net_pnl for t in trades], dtype=np.float64)
    grosses = np.array([t.gross_pnl for t in trades], dtype=np.float64)
    costs = np.array([t.total_costs for t in trades], dtype=np.float64)
    pts = np.array([t.option_points for t in trades], dtype=np.float64)
    wins = nets > 0.0
    gp = float(nets[wins].sum())
    gl = float(-nets[~wins].sum())
    pf = (gp / gl) if gl > 0.0 else (99.9 if gp > 0.0 else 0.0)

    daily_totals: Dict[date, float] = {d: 0.0 for d in all_dates}
    for t in trades:
        daily_totals[t.trade_date] = daily_totals.get(t.trade_date, 0.0) + t.net_pnl
    daily_series = np.array([daily_totals[d] for d in sorted(daily_totals)], dtype=np.float64)
    equity = np.cumsum(daily_series)
    peaks = np.maximum.accumulate(np.maximum(0.0, equity))
    max_dd = float((equity - peaks).min())
    net_sum = float(nets.sum())
    ret_dd = (net_sum / abs(max_dd)) if max_dd < 0.0 else 0.0
    daily_std = float(np.std(daily_series, ddof=1)) if len(daily_series) > 1 else 0.0
    sharpe = (float(np.mean(daily_series)) / daily_std * float(np.sqrt(252.0))) if daily_std > 0.0 else 0.0

    half_cut = date(all_dates[0].year, 7, 1) if all_dates else date(2025, 7, 1)
    by_month: Dict[Tuple[int, int], float] = {}
    for t in trades:
        mk = (t.trade_date.year, t.trade_date.month)
        by_month[mk] = by_month.get(mk, 0.0) + t.net_pnl

    return SummaryMetrics(
        label=label,
        trades=len(trades),
        win_rate_pct=float(wins.mean() * 100.0),
        avg_points=float(pts.mean()),
        gross_pnl=float(grosses.sum()),
        total_costs=float(costs.sum()),
        net_pnl=net_sum,
        profit_factor=pf,
        max_drawdown=max_dd,
        ret_over_dd=ret_dd,
        daily_sharpe=sharpe,
        h1_pnl=float(sum(t.net_pnl for t in trades if t.trade_date < half_cut)),
        h2_pnl=float(sum(t.net_pnl for t in trades if t.trade_date >= half_cut)),
        non_exp_pnl=float(sum(t.net_pnl for t in trades if not t.is_expiry)),
        exp_pnl=float(sum(t.net_pnl for t in trades if t.is_expiry)),
        avg_entry_price=float(np.mean([t.entry_price for t in trades])),
        avg_hold_mins=float(np.mean([t.hold_mins for t in trades])),
        worst_trade=float(nets.min()),
        best_trade=float(nets.max()),
        positive_months=sum(1 for v in by_month.values() if v > 0.0),
        total_months=len(by_month),
    )


def _format_summary_table(metrics_list: Sequence[SummaryMetrics]) -> str:
    rows = [
        [
            m.label,
            m.trades,
            f"{m.win_rate_pct:.1f}%",
            f"{m.avg_points:+.2f}",
            f"₹{m.net_pnl:+,.0f}",
            f"{m.profit_factor:.2f}",
            f"₹{m.max_drawdown:,.0f}",
            f"{m.ret_over_dd:.2f}",
            f"{m.daily_sharpe:.2f}",
            f"₹{m.h1_pnl:+,.0f} / ₹{m.h2_pnl:+,.0f}",
            f"{m.positive_months}/{m.total_months}",
        ]
        for m in metrics_list
    ]
    headers = ["Strategy", "N", "Win%", "AvgPt", "Net P&L", "PF", "MaxDD", "Ret/DD", "Sharpe", "H1 / H2", "Mo+"]
    return tabulate(rows, headers=headers, tablefmt="github")


def _format_monthly_table(series_map: Dict[str, Sequence[TradeRecord]]) -> str:
    months = sorted({(t.trade_date.year, t.trade_date.month) for trs in series_map.values() for t in trs})
    if not months:
        return ""
    rows = []
    for yr, mo in months:
        line = [f"{yr}-{mo:02d}"]
        for trs in series_map.values():
            sub = [t.net_pnl for t in trs if (t.trade_date.year, t.trade_date.month) == (yr, mo)]
            line.append(f"₹{sum(sub):+,.0f} ({len(sub)})" if sub else "—")
        rows.append(line)
    return tabulate(rows, headers=["Month", *series_map.keys()], tablefmt="github")


def _format_monthly_detail_table(trades: Sequence[TradeRecord]) -> str:
    """Format month-by-month PnL with explicit brokerage, STT, taxes, and slippage columns."""
    months = sorted({(t.trade_date.year, t.trade_date.month) for t in trades})
    if not months:
        return ""
    rows: List[List[object]] = []
    for yr, mo in months:
        sub = [t for t in trades if (t.trade_date.year, t.trade_date.month) == (yr, mo)]
        wins = sum(1 for t in sub if t.net_pnl > 0.0)
        win_pct = (wins / len(sub) * 100.0) if sub else 0.0
        gross = sum(t.gross_pnl for t in sub)
        brok = sum(t.brokerage for t in sub)
        stt = sum(t.stt for t in sub)
        other = sum(t.other_taxes for t in sub)
        slip = sum(t.slippage for t in sub)
        costs = sum(t.total_costs for t in sub)
        net = sum(t.net_pnl for t in sub)
        rows.append(
            [
                f"{yr}-{mo:02d}",
                len(sub),
                f"{win_pct:.1f}%",
                f"₹{gross:+,.0f}",
                f"₹{brok:,.0f}",
                f"₹{stt:,.0f}",
                f"₹{other:,.0f}",
                f"₹{slip:,.0f}",
                f"₹{costs:,.0f}",
                f"₹{net:+,.0f}",
            ]
        )
    total_wins = sum(1 for t in trades if t.net_pnl > 0.0)
    total_win_pct = (total_wins / len(trades) * 100.0) if trades else 0.0
    rows.append(
        [
            "TOTAL",
            len(trades),
            f"{total_win_pct:.1f}%",
            f"₹{sum(t.gross_pnl for t in trades):+,.0f}",
            f"₹{sum(t.brokerage for t in trades):,.0f}",
            f"₹{sum(t.stt for t in trades):,.0f}",
            f"₹{sum(t.other_taxes for t in trades):,.0f}",
            f"₹{sum(t.slippage for t in trades):,.0f}",
            f"₹{sum(t.total_costs for t in trades):,.0f}",
            f"₹{sum(t.net_pnl for t in trades):+,.0f}",
        ]
    )
    headers = [
        "Month",
        "Trades",
        "Win%",
        "Gross P&L",
        "Brokerage",
        "STT",
        "Other Taxes",
        "Slippage",
        "Total Costs",
        "Final Net P&L",
    ]
    return tabulate(rows, headers=headers, tablefmt="github")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backtest DESK5_NIFTY_180_BUYER on 1-minute option data")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET_1M, help="1-min NIFTY options parquet")
    parser.add_argument("--lot-size", type=int, default=NIFTY_2025_LOT_SIZE, help="NIFTY lot size (75 for 2025, 65 for 2026)")
    parser.add_argument("--auto-lot-size", action="store_true", help="Use actual per-expiry NSE lot size when available in data")
    parser.add_argument("--lots", type=int, default=1, help="Lots traded")
    parser.add_argument("--slippage", type=float, default=0.25, help="Slippage Rs/share per leg")
    parser.add_argument("--skip-dte0", action="store_true", help="Filter default run to non-expiry days")
    parser.add_argument("--legacy-180", action="store_true", help="Use legacy 180 Buyer (09:30 snap, no open-dir, no BE)")
    parser.add_argument("--vix-parquet", type=Path, default=ROOT_DIR / "data" / "nifty_vix_5m.parquet", help="5m India VIX parquet for VIX band/MA gating")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional path to export trade CSV")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = BacktestConfig(
        lot_size=args.lot_size,
        lots=args.lots,
        slippage_per_share=args.slippage,
        skip_dte0=args.skip_dte0,
        entry_end_min=15 if args.legacy_180 else 19,
        exit_max_min=29 if args.legacy_180 else 34,
        require_open_dir=False if args.legacy_180 else DEFAULT_180_SPECS.require_open_dir,
        be_trigger_pts=0.0 if args.legacy_180 else DEFAULT_180_SPECS.be_trigger_points,
        be_offset_pts=0.0 if args.legacy_180 else DEFAULT_180_SPECS.be_offset_points,
    )

    chain = load_1m_option_chain(args.parquet)
    all_dates = list(chain.valid_days)
    if not all_dates:
        print(f"No valid full sessions found in {args.parquet}")
        return 1
    lot_desc = "AUTO (per-expiry)" if (args.auto_lot_size and chain.lot_size_by_day) else f"{cfg.lot_size}"
    print(f"Loaded {len(all_dates)} full sessions ({all_dates[0]} -> {all_dates[-1]}), expiry days={int(chain.is_expiry_by_day.sum())}")
    print(f"Config: lots={cfg.lots} x {lot_desc}, slip=₹{cfg.slippage_per_share:.2f}/sh/side")

    u4_end = 19
    u3b_end = 19
    u3b_max = cfg.exit_max_min if not args.legacy_180 else 34
    u3b_open_dir = cfg.require_open_dir if not args.legacy_180 else DEFAULT_180_SPECS.require_open_dir
    u3b_be_trig = cfg.be_trigger_pts if not args.legacy_180 else DEFAULT_180_SPECS.be_trigger_points
    u3b_be_off = cfg.be_offset_pts if not args.legacy_180 else DEFAULT_180_SPECS.be_offset_points

    for mode_label, skip_exp in (("ALL DAYS", False), ("SKIP 0-DTE", True)):
        if cfg.skip_dte0 and not skip_exp:
            continue
        u4m = run_nifty_180_1m(
            chain, cfg, label="NIFTY_180_U4M", skip_dte0=skip_exp,
            entry_end_min=u4_end, max_exit_min=u3b_max, require_open_dir=u3b_open_dir,
            be_trigger_points=u3b_be_trig, be_offset_points=u3b_be_off,
            min_watch_price=DEFAULT_180_SPECS.min_watch_price if args.legacy_180 else cfg.min_watch_price,
            max_open_ext_pct=DEFAULT_180_SPECS.max_open_ext_pct if args.legacy_180 else cfg.max_open_ext_pct,
            spot_momentum_mins=DEFAULT_180_SPECS.spot_momentum_minutes if args.legacy_180 else cfg.spot_momentum_mins,
            opp_decay_max_ratio=DEFAULT_180_SPECS.opp_decay_max_ratio if args.legacy_180 else cfg.opp_decay_max_ratio,
            stall_exit_mins=DEFAULT_180_SPECS.stall_exit_minutes if args.legacy_180 else cfg.stall_exit_mins,
            stall_min_gain=DEFAULT_180_SPECS.stall_min_gain if args.legacy_180 else cfg.stall_min_gain,
            vix_min=0.0, vix_max=0.0, require_vix_le_ma=False,
            auto_lot_size=args.auto_lot_size,
        )
        u4 = run_nifty_180_1m(
            chain, cfg, label="NIFTY_180_U4", skip_dte0=skip_exp,
            entry_end_min=u4_end, max_exit_min=u3b_max, require_open_dir=u3b_open_dir,
            be_trigger_points=u3b_be_trig, be_offset_points=u3b_be_off,
            min_watch_price=DEFAULT_180_SPECS.min_watch_price if args.legacy_180 else cfg.min_watch_price,
            max_open_ext_pct=DEFAULT_180_SPECS.max_open_ext_pct if args.legacy_180 else cfg.max_open_ext_pct,
            spot_momentum_mins=0, opp_decay_max_ratio=0.0,
            stall_exit_mins=DEFAULT_180_SPECS.stall_exit_minutes if args.legacy_180 else cfg.stall_exit_mins,
            stall_min_gain=DEFAULT_180_SPECS.stall_min_gain if args.legacy_180 else cfg.stall_min_gain,
            vix_min=0.0, vix_max=0.0, require_vix_le_ma=False,
            auto_lot_size=args.auto_lot_size,
        )
        u3b = run_nifty_180_1m(
            chain, cfg, label="NIFTY_180_U3b", skip_dte0=skip_exp,
            entry_end_min=u3b_end, max_exit_min=u3b_max, require_open_dir=u3b_open_dir,
            be_trigger_points=u3b_be_trig, be_offset_points=u3b_be_off,
            min_watch_price=0.0, max_open_ext_pct=0.0, spot_momentum_mins=0, opp_decay_max_ratio=0.0,
            stall_exit_mins=0, stall_min_gain=0.0,
            vix_min=0.0, vix_max=0.0, require_vix_le_ma=False,
            auto_lot_size=args.auto_lot_size,
        )
        legacy = run_nifty_180_1m(
            chain, cfg, label="NIFTY_180_Legacy", skip_dte0=skip_exp,
            entry_end_min=cfg.entry_end_min if args.legacy_180 else 15,
            max_exit_min=cfg.exit_max_min if args.legacy_180 else 29,
            require_open_dir=cfg.require_open_dir if args.legacy_180 else False,
            be_trigger_points=cfg.be_trigger_pts if args.legacy_180 else 0.0,
            be_offset_points=cfg.be_offset_pts if args.legacy_180 else 0.0,
            min_watch_price=0.0, max_open_ext_pct=0.0, spot_momentum_mins=0, opp_decay_max_ratio=0.0,
            stall_exit_mins=0, stall_min_gain=0.0,
            vix_min=0.0, vix_max=0.0, require_vix_le_ma=False,
            auto_lot_size=args.auto_lot_size,
        )
        print(f"\n## Real 1-Min NIFTY Options ({args.parquet.name}) — {mode_label}")
        print(_format_summary_table([
            summarize_trades("DESK5_NIFTY_180_U4M", u4m, all_dates),
            summarize_trades("DESK5_NIFTY_180_U4", u4, all_dates),
            summarize_trades("DESK5_NIFTY_180_U3b", u3b, all_dates),
            summarize_trades("DESK5_NIFTY_180_Legacy", legacy, all_dates),
        ]))
        print(f"\n### Monthly Net P&L ({mode_label})")
        print(_format_monthly_table({"U4M": u4m, "U4": u4, "U3b": u3b, "Legacy": legacy}))
        selected = legacy if args.legacy_180 else u4m
        print(f"\n### Monthly Cost & P&L Breakdown ({selected[0].strategy if selected else 'DESK5_NIFTY_180_U4M'} — {mode_label})")
        print(_format_monthly_detail_table(selected))
        if args.out_csv is not None and skip_exp == cfg.skip_dte0:
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            cols = [f.name for f in TradeRecord.__dataclass_fields__.values()]
            pd.DataFrame([t.__dict__ for t in selected], columns=cols).to_csv(args.out_csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
