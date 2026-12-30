"""Loader and fast 1-minute option lookup index for final_merged_output.parquet."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MARKET_OPEN_MINUTE = 9 * 60 + 15
SESSION_MINUTES = 375


def infer_contract_lot_size(volumes: Sequence[int], exp_date: date) -> int:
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


def make_option_key(is_put: int, strike_i: int, day_idx: int, min_of_day: int) -> int:
    """Pack ``(is_put, strike_i, day_idx, min_of_day)`` into a sortable int64 key."""
    return (is_put << 48) | (strike_i << 24) | (day_idx << 10) | min_of_day


@dataclass(frozen=True)
class OrbParquetChain:
    """Pre-indexed 1-minute real option LTP chain and spot array for ORB backtesting."""

    day_to_idx: Dict[date, int]
    expiry_by_day: Dict[date, date]
    lot_size_by_day: Dict[date, int]
    spot_by_day: Dict[date, np.ndarray]
    keys_sorted: np.ndarray
    ltp_arr: np.ndarray

    def lookup_ltp(
        self,
        trade_date: date,
        opt_type: str,
        strike: float,
        min_of_day: int,
        min_bound: Optional[int] = None,
    ) -> Optional[float]:
        """Return real option LTP at ``min_of_day`` (scanning backward to ``min_bound`` if sparse)."""
        day_idx = self.day_to_idx.get(trade_date)
        if day_idx is None:
            return None
        is_put = 1 if opt_type == "PE" else 0
        strike_i = int(round(strike))
        low_m = min_of_day if min_bound is None else max(0, min_bound)
        for m in range(min_of_day, low_m - 1, -1):
            key = make_option_key(is_put, strike_i, day_idx, m)
            pos = int(np.searchsorted(self.keys_sorted, key))
            if pos < len(self.keys_sorted) and int(self.keys_sorted[pos]) == key:
                val = float(self.ltp_arr[pos])
                if math.isfinite(val) and val > 0.0:
                    return val
        return None

    def min_ltp_in_range(
        self,
        trade_date: date,
        opt_type: str,
        strike: float,
        start_min: int,
        end_min: int,
    ) -> Optional[float]:
        """Return minimum observed option LTP across ``[start_min, end_min]``."""
        vals: List[float] = []
        for m in range(max(0, start_min), min(SESSION_MINUTES - 1, end_min) + 1):
            px = self.lookup_ltp(trade_date, opt_type, strike, m)
            if px is not None:
                vals.append(px)
        return min(vals) if vals else None

    def find_spot_breach_minute(
        self,
        trade_date: date,
        opt_type: str,
        start_min: int,
        end_min: int,
        range_high: float,
        range_low: float,
    ) -> Optional[int]:
        """Return first minute in ``[start_min, end_min]`` where spot breaches ORB stop."""
        arr = self.spot_by_day.get(trade_date)
        if arr is None:
            return None
        for m in range(max(0, start_min), min(SESSION_MINUTES - 1, end_min) + 1):
            sp = float(arr[m])
            if not math.isfinite(sp):
                continue
            if opt_type == "PE" and sp <= range_low:
                return m
            if opt_type == "CE" and sp >= range_high:
                return m
        return None


def _select_target_expiries(df: pd.DataFrame, skip_0_1_dte: bool) -> pd.Series:
    """Resolve target weekly expiry per trade date (skipping 0/1-DTE when requested)."""
    pairs = df[["trade_date", "exp_date"]].drop_duplicates()
    if skip_0_1_dte:
        dte_days = (pd.to_datetime(pairs["exp_date"]) - pd.to_datetime(pairs["trade_date"])).dt.days
        non_near = pairs[dte_days > 1].groupby("trade_date")["exp_date"].min()
        fallback = pairs.groupby("trade_date")["exp_date"].min()
        return non_near.combine_first(fallback)
    return pairs.groupby("trade_date")["exp_date"].min()


def build_orb_data_from_ltp_df(
    raw_df: pd.DataFrame,
    skip_0_1_dte: bool = False,
) -> Tuple[pd.DataFrame, OrbParquetChain]:
    """Convert an LTP option-chain DataFrame into 5m spot OHLC bars and a fast 1m chain index."""
    if raw_df.empty:
        empty_bars = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        empty_chain = OrbParquetChain(
            day_to_idx={},
            expiry_by_day={},
            lot_size_by_day={},
            spot_by_day={},
            keys_sorted=np.empty(0, dtype=np.int64),
            ltp_arr=np.empty(0, dtype=np.float32),
        )
        return empty_bars, empty_chain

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

    # Build deduplicated 1-minute spot series across all rows before expiry filtering
    spot_1m = (
        df.assign(ts=ts.loc[df.index])
        .sort_values(["ts", "underlying_spot_price"])
        .drop_duplicates(subset=["ts"], keep="first")[["ts", "trade_date", "min_of_day", "underlying_spot_price"]]
        .sort_values("ts")
    )
    spot_1m["spot"] = spot_1m.groupby("trade_date")["underlying_spot_price"].ffill().bfill()
    spot_1m = spot_1m.dropna(subset=["spot"])

    spot_5m = (
        spot_1m.set_index("ts")["spot"]
        .resample("5min")
        .agg(open="first", high="max", low="min", close="last")
        .dropna()
        .reset_index()
        .rename(columns={"ts": "date"})
    )
    spot_5m["volume"] = 0

    spot_by_day: Dict[date, np.ndarray] = {}
    for t_date, grp in spot_1m.groupby("trade_date", sort=True):
        arr = np.full(SESSION_MINUTES, np.nan, dtype=np.float64)
        arr[grp["min_of_day"].to_numpy(dtype=np.int32)] = grp["spot"].to_numpy(dtype=np.float64)
        spot_by_day[t_date] = arr

    target_exp_series = _select_target_expiries(df, skip_0_1_dte=skip_0_1_dte)
    df = df.merge(target_exp_series.rename("target_exp"), on="trade_date", how="inner")
    df = df[df["exp_date"] == df["target_exp"]].copy()
    df = df.drop_duplicates(subset=["trade_date", "min_of_day", "option_type", "strike_price"], keep="last").copy()

    valid_days = sorted(df["trade_date"].unique().tolist())
    day_to_idx = {d: i for i, d in enumerate(valid_days)}
    df["day_idx"] = df["trade_date"].map(day_to_idx).astype(np.int32)
    opt_upper = df["option_type"].astype(str).str.upper()
    df["is_put"] = opt_upper.isin(("PE", "PUT")).astype(np.int8)
    df["strike_i"] = np.round(df["strike_price"]).astype(np.int32)

    expiry_by_day: Dict[date, date] = {d: target_exp_series[d] for d in valid_days}
    exp_lot_sizes: Dict[date, int] = {}
    if "volume" in df.columns:
        for exp_d, grp in df.groupby("exp_date"):
            exp_lot_sizes[exp_d] = infer_contract_lot_size(grp["volume"].tolist(), exp_d)
    lot_size_by_day: Dict[date, int] = {
        d: exp_lot_sizes.get(expiry_by_day[d], infer_contract_lot_size((), expiry_by_day[d]))
        for d in valid_days
    }

    keys = (
        (df["is_put"].to_numpy(dtype=np.int64) << 48)
        | (df["strike_i"].to_numpy(dtype=np.int64) << 24)
        | (df["day_idx"].to_numpy(dtype=np.int64) << 10)
        | df["min_of_day"].to_numpy(dtype=np.int64)
    )
    order = np.argsort(keys)
    ltp_arr = df["ltp"].to_numpy(dtype=np.float32)[order]

    chain = OrbParquetChain(
        day_to_idx=day_to_idx,
        expiry_by_day=expiry_by_day,
        lot_size_by_day=lot_size_by_day,
        spot_by_day=spot_by_day,
        keys_sorted=keys[order],
        ltp_arr=ltp_arr,
    )
    return spot_5m, chain


def is_ltp_parquet_schema(parquet_path: Path) -> bool:
    """Return True if ``parquet_path`` matches the final_merged_output LTP schema."""
    pf = pq.ParquetFile(parquet_path)
    names = set(pf.schema_arrow.names)
    return {"timestamp", "expiry", "strike_price", "ltp", "underlying_spot_price"}.issubset(names)


def load_orb_data_from_parquet(
    parquet_path: Path,
    skip_0_1_dte: bool = False,
) -> Tuple[pd.DataFrame, OrbParquetChain]:
    """Load 5m spot bars and 1m real option prices from ``final_merged_output.parquet``."""
    pf = pq.ParquetFile(parquet_path)
    names = set(pf.schema_arrow.names)
    has_volume = "volume" in names

    # Pass 1: read only timestamp, expiry, underlying_spot_price to build 5m spot bars and target expiries
    spot_parts: List[pd.DataFrame] = []
    pair_parts: List[pd.DataFrame] = []
    for i in range(pf.num_row_groups):
        df_meta = pf.read_row_group(i, columns=["timestamp", "expiry", "underlying_spot_price"]).to_pandas()
        ts = pd.to_datetime(df_meta["timestamp"])
        exp_d = pd.to_datetime(df_meta["expiry"]).dt.date
        t_d = ts.dt.date
        min_od = (ts.dt.hour * 60 + ts.dt.minute) - MARKET_OPEN_MINUTE
        in_sess = (min_od >= 0) & (min_od < SESSION_MINUTES) & (exp_d >= t_d)
        if not in_sess.any():
            continue
        sub = df_meta.loc[in_sess].copy()
        sub["ts"] = ts.loc[in_sess]
        sub["trade_date"] = t_d.loc[in_sess]
        sub["exp_date"] = exp_d.loc[in_sess]
        sub["min_of_day"] = min_od.loc[in_sess]
        spot_parts.append(
            sub.sort_values(["ts", "underlying_spot_price"])
            .drop_duplicates(subset=["ts"], keep="first")[["ts", "trade_date", "min_of_day", "underlying_spot_price"]]
        )
        pair_parts.append(sub[["trade_date", "exp_date"]].drop_duplicates())

    if not spot_parts:
        return build_orb_data_from_ltp_df(pd.DataFrame(), skip_0_1_dte=skip_0_1_dte)

    spot_1m = (
        pd.concat(spot_parts, ignore_index=True)
        .sort_values(["ts", "underlying_spot_price"])
        .drop_duplicates(subset=["ts"], keep="first")
        .sort_values("ts")
    )
    spot_1m["spot"] = spot_1m.groupby("trade_date")["underlying_spot_price"].ffill().bfill()
    spot_1m = spot_1m.dropna(subset=["spot"])

    spot_5m = (
        spot_1m.set_index("ts")["spot"]
        .resample("5min")
        .agg(open="first", high="max", low="min", close="last")
        .dropna()
        .reset_index()
        .rename(columns={"ts": "date"})
    )
    spot_5m["volume"] = 0

    spot_by_day: Dict[date, np.ndarray] = {}
    for t_date, grp in spot_1m.groupby("trade_date", sort=True):
        arr = np.full(SESSION_MINUTES, np.nan, dtype=np.float64)
        arr[grp["min_of_day"].to_numpy(dtype=np.int32)] = grp["spot"].to_numpy(dtype=np.float64)
        spot_by_day[t_date] = arr

    pairs_df = pd.concat(pair_parts, ignore_index=True).drop_duplicates()
    target_exp_series = _select_target_expiries(pairs_df, skip_0_1_dte=skip_0_1_dte)
    expiry_by_day: Dict[date, date] = target_exp_series.to_dict()
    valid_days = sorted(expiry_by_day.keys())
    day_to_idx = {d: i for i, d in enumerate(valid_days)}

    # Pass 2: stream option rows per row group, filter to target expiry, and pack int64 keys + float32 ltp
    opt_cols = ["timestamp", "expiry", "strike_price", "option_type", "ltp"]
    if has_volume:
        opt_cols.append("volume")

    key_chunks: List[np.ndarray] = []
    ltp_chunks: List[np.ndarray] = []
    exp_vol_samples: Dict[date, List[int]] = {}

    for i in range(pf.num_row_groups):
        df_opt = pf.read_row_group(i, columns=opt_cols).to_pandas()
        ts = pd.to_datetime(df_opt["timestamp"])
        t_d = ts.dt.date
        exp_d = pd.to_datetime(df_opt["expiry"]).dt.date
        min_od = (ts.dt.hour * 60 + ts.dt.minute) - MARKET_OPEN_MINUTE
        target_for_row = t_d.map(expiry_by_day)
        mask = (min_od >= 0) & (min_od < SESSION_MINUTES) & (exp_d == target_for_row)
        if not mask.any():
            continue
        sub = df_opt.loc[mask]
        d_idx = t_d.loc[mask].map(day_to_idx).to_numpy(dtype=np.int64)
        m_arr = min_od.loc[mask].to_numpy(dtype=np.int64)
        is_put = sub["option_type"].astype(str).str.upper().isin(("PE", "PUT")).to_numpy(dtype=np.int64)
        strike_i = np.round(sub["strike_price"].to_numpy(dtype=np.float64)).astype(np.int64)
        keys = (is_put << 48) | (strike_i << 24) | (d_idx << 10) | m_arr
        key_chunks.append(keys)
        ltp_chunks.append(sub["ltp"].to_numpy(dtype=np.float32))

        if has_volume:
            # Sample first-session volumes per expiry to infer contract lot size without retaining all rows
            sub_exp = exp_d.loc[mask]
            sub_vol = sub["volume"]
            for ed, grp_v in sub_vol.groupby(sub_exp):
                if len(exp_vol_samples.get(ed, [])) < 500:
                    pos_v = [int(v) for v in grp_v.head(200) if v and int(v) > 0]
                    if pos_v:
                        exp_vol_samples.setdefault(ed, []).extend(pos_v)

    all_keys = np.concatenate(key_chunks) if key_chunks else np.empty(0, dtype=np.int64)
    all_ltp = np.concatenate(ltp_chunks) if ltp_chunks else np.empty(0, dtype=np.float32)
    order = np.argsort(all_keys)
    keys_sorted = all_keys[order]
    ltp_sorted = all_ltp[order]

    # Deduplicate sorted keys (keep last)
    if len(keys_sorted) > 1:
        uniq_mask = np.empty(len(keys_sorted), dtype=bool)
        uniq_mask[:-1] = keys_sorted[:-1] != keys_sorted[1:]
        uniq_mask[-1] = True
        keys_sorted = keys_sorted[uniq_mask]
        ltp_sorted = ltp_sorted[uniq_mask]

    lot_size_by_day: Dict[date, int] = {
        d: infer_contract_lot_size(exp_vol_samples.get(expiry_by_day[d], ()), expiry_by_day[d])
        for d in valid_days
    }

    chain = OrbParquetChain(
        day_to_idx=day_to_idx,
        expiry_by_day=expiry_by_day,
        lot_size_by_day=lot_size_by_day,
        spot_by_day=spot_by_day,
        keys_sorted=keys_sorted,
        ltp_arr=ltp_sorted,
    )
    return spot_5m, chain
