"""Purged chronological CSV exporter for Kronos finetune_csv (NSE & MCX pools)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Dict, List, Mapping
from zoneinfo import ZoneInfo

import pandas as pd

from ml.kronos_intraday.contracts import KRONOS_COLUMNS

FINETUNE_COLUMNS: tuple[str, ...] = ("timestamps",) + KRONOS_COLUMNS
_IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class SplitSummary:
    """Row counts and purge gap metadata for an exported finetune CSV pool."""

    train_rows: int
    val_rows: int
    test_rows: int
    purge_gap_days: int


def _normalize_symbol_frame(symbol: str, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validates columns, converts timestamps to naive IST, and sorts rows."""
    df = raw_df.copy()
    if "timestamps" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "timestamps"})

    missing = [col for col in FINETUNE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Symbol {symbol} missing required finetune columns: {missing}"
        )

    ts = pd.to_datetime(df["timestamps"])
    if bool(ts.isna().any()):
        raise ValueError(f"Symbol {symbol} contains invalid or NaT timestamps")
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = ts.dt.tz_convert(_IST).dt.tz_localize(None)

    df["timestamps"] = ts
    return df[list(FINETUNE_COLUMNS)].sort_values("timestamps").reset_index(drop=True)


def _concat_split(parts: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenates non-empty split frames while preserving exact finetune columns."""
    non_empty = [part for part in parts if not part.empty]
    if not non_empty:
        return pd.DataFrame(columns=list(FINETUNE_COLUMNS))
    return pd.concat(non_empty, ignore_index=True)


def _write_csv_atomic(dest: Path, frame: pd.DataFrame) -> None:
    """Writes a DataFrame to CSV atomically via sibling temp file and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(f"{dest.suffix}.tmp")
    try:
        frame.to_csv(tmp_path, index=False)
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def export_finetune_csv_pool(
    symbol_frames: Mapping[str, pd.DataFrame],
    output_dir: Path,
    pool_name: str,
    val_start: date,
    test_start: date,
    purge_days: int = 1,
) -> SplitSummary:
    """Exports purged chronological train/val/test CSVs with zero split leakage."""
    if not pool_name or not pool_name.strip():
        raise ValueError("pool_name must be a non-empty relative path without '..'")
    pool_rel = Path(pool_name)
    pool_win = PureWindowsPath(pool_name)
    pool_posix = PurePosixPath(pool_name)
    if (
        pool_rel.is_absolute()
        or bool(pool_rel.anchor)
        or bool(pool_rel.drive)
        or pool_win.is_absolute()
        or bool(pool_win.anchor)
        or bool(pool_win.drive)
        or pool_posix.is_absolute()
        or bool(pool_posix.anchor)
        or ".." in pool_rel.parts
        or ".." in pool_win.parts
        or ".." in pool_posix.parts
        or pool_name.strip() == "."
    ):
        raise ValueError("pool_name must be a non-empty relative path without '..'")

    base_dir = Path(output_dir).resolve()
    pool_dir = (base_dir / pool_rel).resolve()
    if not pool_dir.is_relative_to(base_dir) or pool_dir == base_dir:
        raise ValueError("pool_name must resolve to a subdirectory inside output_dir")
    if purge_days < 0:
        raise ValueError("purge_days must be >= 0")
    if not (val_start < test_start):
        raise ValueError("val_start must be strictly earlier than test_start")

    train_end = val_start - timedelta(days=purge_days)
    val_end = test_start - timedelta(days=purge_days)

    split_parts: Dict[str, List[pd.DataFrame]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    for sym, raw_df in sorted(symbol_frames.items()):
        df = _normalize_symbol_frame(sym, raw_df)
        d_col = df["timestamps"].dt.date

        split_parts["train"].append(df[d_col < train_end])
        split_parts["val"].append(df[(d_col >= val_start) & (d_col < val_end)])
        split_parts["test"].append(df[d_col >= test_start])

    split_counts: Dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        split_df = _concat_split(split_parts[split_name])
        _write_csv_atomic(pool_dir / f"{split_name}.csv", split_df)
        split_counts[split_name] = len(split_df)

    return SplitSummary(
        train_rows=split_counts["train"],
        val_rows=split_counts["val"],
        test_rows=split_counts["test"],
        purge_gap_days=purge_days,
    )
