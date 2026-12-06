import ast
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd
import pytest

from ml.kronos_intraday.contracts import KRONOS_COLUMNS
from ml.kronos_intraday.finetune_prep import (
    FINETUNE_COLUMNS,
    SplitSummary,
    export_finetune_csv_pool,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_ohlcva(
    timestamps: Sequence[object],
    base_price: float = 100.0,
) -> pd.DataFrame:
    n = len(timestamps)
    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": [base_price + i for i in range(n)],
            "high": [base_price + i + 2.0 for i in range(n)],
            "low": [base_price + i - 1.0 for i in range(n)],
            "close": [base_price + i + 1.0 for i in range(n)],
            "volume": [500.0] * n,
            "amount": [50500.0] * n,
        }
    )


def test_export_finetune_csv_pool_enforces_chronological_purge(
    tmp_path: Path,
) -> None:
    dates = [datetime(2026, 1, 1, 9, 15) + timedelta(days=i) for i in range(10)]
    df = pd.DataFrame(
        {
            "timestamps": dates,
            "open": [100.0] * 10,
            "high": [102.0] * 10,
            "low": [99.0] * 10,
            "close": [101.0] * 10,
            "volume": [500.0] * 10,
            "amount": [50500.0] * 10,
        }
    )
    summary = export_finetune_csv_pool(
        symbol_frames={"RELIANCE": df},
        output_dir=tmp_path,
        pool_name="nse_15m",
        val_start=date(2026, 1, 6),
        test_start=date(2026, 1, 9),
        purge_days=1,
    )
    # Train must stop strictly before val_start - 1 day (<= Jan 4 -> 4 rows: Jan 1..4)
    # Val runs Jan 6..7 (2 rows, purged before Jan 9)
    # Test runs Jan 9..10 (2 rows)
    assert summary == SplitSummary(
        train_rows=4, val_rows=2, test_rows=2, purge_gap_days=1
    )
    pool_dir = tmp_path / "nse_15m"
    assert (pool_dir / "train.csv").exists()
    assert (pool_dir / "val.csv").exists()
    assert (pool_dir / "test.csv").exists()

    expected_cols = ["timestamps", "open", "high", "low", "close", "volume", "amount"]
    assert list(FINETUNE_COLUMNS) == expected_cols

    train_out = pd.read_csv(pool_dir / "train.csv", parse_dates=["timestamps"])
    val_out = pd.read_csv(pool_dir / "val.csv", parse_dates=["timestamps"])
    test_out = pd.read_csv(pool_dir / "test.csv", parse_dates=["timestamps"])

    assert list(train_out.columns) == expected_cols
    assert list(val_out.columns) == expected_cols
    assert list(test_out.columns) == expected_cols

    train_dates = set(train_out["timestamps"].dt.date)
    val_dates = set(val_out["timestamps"].dt.date)
    test_dates = set(test_out["timestamps"].dt.date)

    assert train_dates == {
        date(2026, 1, 1),
        date(2026, 1, 2),
        date(2026, 1, 3),
        date(2026, 1, 4),
    }
    assert val_dates == {date(2026, 1, 6), date(2026, 1, 7)}
    assert test_dates == {date(2026, 1, 9), date(2026, 1, 10)}
    assert date(2026, 1, 5) not in train_dates | val_dates | test_dates
    assert date(2026, 1, 8) not in train_dates | val_dates | test_dates
    assert not any(pool_dir.glob("*.tmp"))


def test_export_separate_nse_and_mcx_pools_date_alias_and_ist_tz(
    tmp_path: Path,
) -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    # Unsorted NSE frames: "date" alias with IST tz + UTC crossing midnight:
    # 2026-01-04T19:00:00Z == 2026-01-05 00:30:00 IST -> purged before val_start.
    nse_nifty = pd.DataFrame(
        {
            "date": [
                datetime(2026, 1, 9, 9, 15, tzinfo=ist),
                datetime(2026, 1, 2, 9, 15, tzinfo=ist),
                datetime(2026, 1, 6, 9, 15, tzinfo=ist),
            ],
            "open": [24100.0, 24000.0, 24050.0],
            "high": [24120.0, 24020.0, 24070.0],
            "low": [24080.0, 23980.0, 24030.0],
            "close": [24110.0, 24010.0, 24060.0],
            "volume": [0.0, 0.0, 0.0],
            "amount": [0.0, 0.0, 0.0],
        }
    )
    nse_reliance = _sample_ohlcva(
        [
            # 2026-01-05 00:30 IST -> purged
            datetime(2026, 1, 4, 19, 0, tzinfo=timezone.utc),
            # 2026-01-03 09:30 IST -> train
            datetime(2026, 1, 3, 4, 0, tzinfo=timezone.utc),
            # 2026-01-07 09:30 IST -> val
            datetime(2026, 1, 7, 4, 0, tzinfo=timezone.utc),
            # 2026-01-10 09:30 IST -> test
            datetime(2026, 1, 10, 4, 0, tzinfo=timezone.utc),
        ],
        base_price=1300.0,
    )

    mcx_crude = _sample_ohlcva(
        [
            datetime(2026, 1, 4, 23, 0, tzinfo=ist),
            datetime(2026, 1, 6, 19, 15, tzinfo=ist),
            datetime(2026, 1, 9, 20, 0, tzinfo=ist),
        ],
        base_price=5800.0,
    )

    nse_summary = export_finetune_csv_pool(
        symbol_frames={"RELIANCE": nse_reliance, "NIFTY 50": nse_nifty},
        output_dir=tmp_path,
        pool_name="nse_15m",
        val_start=date(2026, 1, 6),
        test_start=date(2026, 1, 9),
        purge_days=1,
    )
    mcx_summary = export_finetune_csv_pool(
        symbol_frames={"CRUDEOILM": mcx_crude},
        output_dir=tmp_path,
        pool_name="mcx_15m",
        val_start=date(2026, 1, 6),
        test_start=date(2026, 1, 9),
        purge_days=1,
    )

    assert nse_summary == SplitSummary(
        train_rows=2, val_rows=2, test_rows=2, purge_gap_days=1
    )
    assert mcx_summary == SplitSummary(
        train_rows=1, val_rows=1, test_rows=1, purge_gap_days=1
    )

    nse_train = pd.read_csv(tmp_path / "nse_15m" / "train.csv")
    # Sorted by symbol ("NIFTY 50" before "RELIANCE") and naive IST timestamps
    assert nse_train["timestamps"].tolist() == [
        "2026-01-02 09:15:00",
        "2026-01-03 09:30:00",
    ]
    assert nse_train["open"].tolist() == [24000.0, 1301.0]

    mcx_test = pd.read_csv(tmp_path / "mcx_15m" / "test.csv")
    assert mcx_test["timestamps"].tolist() == ["2026-01-09 20:00:00"]


def test_export_finetune_csv_pool_handles_empty_frames_and_zero_purge(
    tmp_path: Path,
) -> None:
    empty_summary = export_finetune_csv_pool(
        symbol_frames={},
        output_dir=tmp_path,
        pool_name="empty_pool",
        val_start=date(2026, 1, 6),
        test_start=date(2026, 1, 9),
        purge_days=1,
    )
    assert empty_summary == SplitSummary(
        train_rows=0, val_rows=0, test_rows=0, purge_gap_days=1
    )
    empty_train = pd.read_csv(tmp_path / "empty_pool" / "train.csv")
    assert list(empty_train.columns) == ["timestamps", *KRONOS_COLUMNS]
    assert len(empty_train) == 0

    zero_row_symbol_df = _sample_ohlcva([])
    zero_row_summary = export_finetune_csv_pool(
        symbol_frames={"RELIANCE": zero_row_symbol_df},
        output_dir=tmp_path,
        pool_name="zero_row_pool",
        val_start=date(2026, 1, 6),
        test_start=date(2026, 1, 9),
        purge_days=1,
    )
    assert zero_row_summary == SplitSummary(
        train_rows=0, val_rows=0, test_rows=0, purge_gap_days=1
    )

    dates = [datetime(2026, 1, 4, 9, 15) + timedelta(days=i) for i in range(6)]
    df = _sample_ohlcva(dates)
    zero_purge = export_finetune_csv_pool(
        symbol_frames={"GOLDM": df},
        output_dir=tmp_path,
        pool_name="mcx_zero_purge",
        val_start=date(2026, 1, 6),
        test_start=date(2026, 1, 9),
        purge_days=0,
    )
    # Jan 4..5 -> train (2), Jan 6..8 -> val (3), Jan 9 -> test (1)
    assert zero_purge == SplitSummary(
        train_rows=2, val_rows=3, test_rows=1, purge_gap_days=0
    )


def test_export_finetune_csv_pool_rejects_invalid_inputs(tmp_path: Path) -> None:
    valid_df = _sample_ohlcva([datetime(2026, 1, 1, 9, 15)])

    with pytest.raises(ValueError, match="val_start"):
        export_finetune_csv_pool(
            symbol_frames={"RELIANCE": valid_df},
            output_dir=tmp_path,
            pool_name="nse_15m",
            val_start=date(2026, 1, 9),
            test_start=date(2026, 1, 9),
        )

    with pytest.raises(ValueError, match="purge_days"):
        export_finetune_csv_pool(
            symbol_frames={"RELIANCE": valid_df},
            output_dir=tmp_path,
            pool_name="nse_15m",
            val_start=date(2026, 1, 6),
            test_start=date(2026, 1, 9),
            purge_days=-1,
        )

    with pytest.raises(ValueError, match="pool_name"):
        export_finetune_csv_pool(
            symbol_frames={"RELIANCE": valid_df},
            output_dir=tmp_path,
            pool_name="   ",
            val_start=date(2026, 1, 6),
            test_start=date(2026, 1, 9),
        )

    with pytest.raises(ValueError, match="pool_name"):
        export_finetune_csv_pool(
            symbol_frames={"RELIANCE": valid_df},
            output_dir=tmp_path,
            pool_name="../escape",
            val_start=date(2026, 1, 6),
            test_start=date(2026, 1, 9),
        )

    missing_col_df = valid_df.drop(columns=["amount"])
    with pytest.raises(ValueError, match="amount"):
        export_finetune_csv_pool(
            symbol_frames={"RELIANCE": missing_col_df},
            output_dir=tmp_path,
            pool_name="nse_15m",
            val_start=date(2026, 1, 6),
            test_start=date(2026, 1, 9),
        )

    bad_ts_df = valid_df.copy()
    bad_ts_df["timestamps"] = [pd.NaT]
    with pytest.raises(ValueError, match="timestamps"):
        export_finetune_csv_pool(
            symbol_frames={"RELIANCE": bad_ts_df},
            output_dir=tmp_path,
            pool_name="nse_15m",
            val_start=date(2026, 1, 6),
            test_start=date(2026, 1, 9),
        )


def test_finetune_prep_has_zero_torch_or_lightgbm_imports() -> None:
    target = _REPO_ROOT / "ml" / "kronos_intraday" / "finetune_prep.py"
    tree = ast.parse(target.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "torch" not in imported_roots
    assert "lightgbm" not in imported_roots


@pytest.mark.parametrize("bad_pool_name", ["/escape", "\\escape", "C:escape", "..\\escape", "."])
def test_export_finetune_csv_pool_rejects_windows_path_escapes_and_dot(
    tmp_path: Path, bad_pool_name: str
) -> None:
    valid_df = _sample_ohlcva([datetime(2026, 1, 2, 9, 15)])
    with pytest.raises(ValueError, match="pool_name"):
        export_finetune_csv_pool(
            symbol_frames={"RELIANCE": valid_df},
            output_dir=tmp_path,
            pool_name=bad_pool_name,
            val_start=date(2026, 1, 6),
            test_start=date(2026, 1, 9),
        )
