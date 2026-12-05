"""Tests for point-in-time NSE and MCX exogenous feature builders."""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ml.kronos_intraday.exog_features import (
    ExogBundle,
    build_mcx_exog_bundle,
    build_nse_exog_bundle,
)


def _make_15m(start: datetime, n: int, base: float, step: float = 0.5) -> pd.DataFrame:
    ts = [start + timedelta(minutes=15 * i) for i in range(n)]
    close = base + step * np.arange(n)
    return pd.DataFrame(
        {
            "date": ts,
            "open": close - 0.2,
            "high": close + 0.8,
            "low": close - 0.8,
            "close": close,
            "volume": np.full(n, 1000.0),
        }
    )


def test_nse_exog_bundle_enforces_strict_point_in_time_cutoff():
    start = datetime(2026, 12, 4, 9, 15)
    sym = _make_15m(start, 40, 1000.0)
    # Inject extreme future spike at/after trigger_dt to verify zero leakage
    trigger_dt = start + timedelta(minutes=15 * 30)
    sym.loc[sym["date"] >= trigger_dt, ["open", "high", "low", "close"]] = 999999.0
    nifty = _make_15m(start, 40, 24000.0)
    nifty.loc[nifty["date"] >= trigger_dt, "close"] = 999999.0
    vix = _make_15m(start, 40, 14.0, step=0.01)
    vix.loc[vix["date"] >= trigger_dt, "close"] = 999.0

    bundle = build_nse_exog_bundle(
        symbol_15m=sym,
        nifty_15m=nifty,
        vix_15m=vix,
        trigger_dt=trigger_dt,
        atr14_daily=25.0,
        option_snapshot={"atm_iv": 0.18, "skew_25d": 0.03, "pcr": 1.15},
        us_overnight_ret=0.005,
    )
    assert isinstance(bundle, ExogBundle)
    assert bundle.seq_tensor.shape == (28, 5)
    assert bundle.static_vec.shape == (7,)
    assert bundle.seq_tensor.dtype == np.float32
    assert bundle.static_vec.dtype == np.float32
    assert np.all(np.isfinite(bundle.seq_tensor))
    assert np.all(np.isfinite(bundle.static_vec))
    assert float(np.max(np.abs(bundle.seq_tensor))) < 100.0
    assert abs(float(bundle.static_vec[2]) - 0.1429) < 0.01


def test_nse_exog_bundle_handles_tz_aware_and_missing_optional_feeds():
    ist = ZoneInfo("Asia/Kolkata")
    start_ist = datetime(2026, 12, 4, 9, 15, tzinfo=ist)
    sym = _make_15m(start_ist, 10, 1000.0)
    # UTC-aware trigger equivalent to start_ist + 8 bars (11:15 IST = 05:45 UTC)
    trigger_ist = start_ist + timedelta(minutes=15 * 8)
    trigger_utc = trigger_ist.astimezone(timezone.utc)
    sym.loc[sym["date"] >= trigger_ist, "close"] = 500000.0

    nifty = _make_15m(start_ist, 10, 24000.0)
    bundle = build_nse_exog_bundle(
        symbol_15m=sym,
        nifty_15m=nifty,
        vix_15m=None,
        trigger_dt=trigger_utc,
        atr14_daily=20.0,
        option_snapshot=None,
    )
    assert bundle.seq_tensor.shape == (28, 5)
    assert bundle.static_vec.shape == (7,)
    assert bundle.seq_tensor.dtype == np.float32
    assert bundle.static_vec.dtype == np.float32
    assert np.all(np.isfinite(bundle.seq_tensor))
    assert np.all(np.isfinite(bundle.static_vec))
    assert float(np.max(np.abs(bundle.seq_tensor))) < 100.0
    # Default vix_lvl=0.15, atm_iv=0.15, skew=0.0, pcr=1.0
    assert np.isclose(bundle.static_vec[2], 0.15)
    assert np.isclose(bundle.static_vec[3], 0.15)
    assert np.isclose(bundle.static_vec[4], 0.0)
    assert np.isclose(bundle.static_vec[5], 1.0)


def test_nse_exog_bundle_handles_empty_or_short_frames():
    empty = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    bundle = build_nse_exog_bundle(
        symbol_15m=empty,
        nifty_15m=empty,
        vix_15m=None,
        trigger_dt=datetime(2026, 12, 4, 10, 0),
        atr14_daily=0.0,
    )
    assert bundle.seq_tensor.shape == (28, 5)
    assert bundle.static_vec.shape == (7,)
    assert np.all(np.isfinite(bundle.seq_tensor))
    assert np.all(np.isfinite(bundle.static_vec))


def test_mcx_exog_bundle_handles_missing_feeds_cleanly():
    start = datetime(2026, 12, 5, 9, 0)
    fut = _make_15m(start, 40, 5800.0)
    usdinr = _make_15m(start, 40, 84.5, step=0.01)
    trigger_dt = start + timedelta(minutes=15 * 36)

    bundle = build_mcx_exog_bundle(
        futures_15m=fut,
        usdinr_15m=usdinr,
        dxy_15m=None,
        peer_15m=None,
        trigger_dt=trigger_dt,
        calendar_spread_pct=-0.004,
        atm_iv=0.31,
        hours_to_eia=12.0,
        days_to_expiry=8.0,
    )
    assert bundle.seq_tensor.shape == (32, 5)
    assert bundle.static_vec.shape == (7,)
    assert bundle.seq_tensor.dtype == np.float32
    assert bundle.static_vec.dtype == np.float32
    assert np.all(np.isfinite(bundle.seq_tensor))
    assert np.all(np.isfinite(bundle.static_vec))
    # 18:00 trigger -> is_us_overlap == 1.0
    assert np.isclose(bundle.static_vec[4], 1.0)


def test_mcx_exog_bundle_cutoff_and_evening_overlap():
    start = datetime(2026, 12, 5, 9, 0)
    fut = _make_15m(start, 45, 5800.0)
    dxy = _make_15m(start, 45, 105.0, step=0.02)
    peer = _make_15m(start, 45, 70.0, step=0.05)
    trigger_dt = datetime(2026, 12, 5, 17, 0)
    fut.loc[fut["date"] >= trigger_dt, "close"] = 999999.0
    dxy.loc[dxy["date"] >= trigger_dt, "close"] = 999999.0
    peer.loc[peer["date"] >= trigger_dt, "close"] = 999999.0

    bundle = build_mcx_exog_bundle(
        futures_15m=fut,
        usdinr_15m=None,
        dxy_15m=dxy,
        peer_15m=peer,
        trigger_dt=trigger_dt,
        atm_iv=None,
    )
    assert bundle.seq_tensor.shape == (32, 5)
    assert bundle.static_vec.shape == (7,)
    assert np.all(np.isfinite(bundle.seq_tensor))
    assert np.all(np.isfinite(bundle.static_vec))
    assert float(np.max(np.abs(bundle.seq_tensor))) < 100.0
    assert np.isclose(bundle.static_vec[1], 0.25)
    assert np.isclose(bundle.static_vec[4], 0.0)


def test_exog_features_has_no_torch_or_lightgbm_imports():
    path = Path("ml/kronos_intraday/exog_features.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert "lightgbm" not in imported
