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


def test_completed_bar_cutoff_excludes_in_progress_bar_at_trigger_seconds():
    start = datetime(2026, 12, 4, 9, 15)
    sym = _make_15m(start, 6, 1000.0)
    nifty = _make_15m(start, 6, 24000.0)
    vix = _make_15m(start, 6, 14.0, step=0.01)

    in_progress_start = datetime(2026, 12, 4, 10, 0)
    sym.loc[sym["date"] >= in_progress_start, ["open", "high", "low", "close"]] = 999999.0
    nifty.loc[nifty["date"] >= in_progress_start, "close"] = 999999.0
    vix.loc[vix["date"] >= in_progress_start, "close"] = 999.0

    bundle_sec = build_nse_exog_bundle(
        symbol_15m=sym,
        nifty_15m=nifty,
        vix_15m=vix,
        trigger_dt=datetime(2026, 12, 4, 10, 0, 5),
        atr14_daily=25.0,
    )
    bundle_exact = build_nse_exog_bundle(
        symbol_15m=sym,
        nifty_15m=nifty,
        vix_15m=vix,
        trigger_dt=datetime(2026, 12, 4, 10, 0, 0),
        atr14_daily=25.0,
    )
    assert np.allclose(bundle_sec.seq_tensor, bundle_exact.seq_tensor)
    assert np.allclose(bundle_sec.static_vec, bundle_exact.static_vec)
    assert float(np.max(np.abs(bundle_sec.seq_tensor[:, :4]))) < 0.01
    # Last completed VIX bar is 09:45 (index 2 -> 14.02)
    assert np.isclose(bundle_sec.static_vec[2], 0.1402, atol=1e-5)

    mcx_start = datetime(2026, 12, 5, 17, 30)
    fut = _make_15m(mcx_start, 6, 5800.0)
    fut.loc[fut["date"] >= datetime(2026, 12, 5, 18, 30), "close"] = 999999.0
    mcx_bundle = build_mcx_exog_bundle(
        futures_15m=fut,
        usdinr_15m=None,
        dxy_15m=None,
        peer_15m=None,
        trigger_dt=datetime(2026, 12, 5, 18, 30, 5),
    )
    assert float(np.max(np.abs(mcx_bundle.seq_tensor[:, :4]))) < 0.01


def test_mcx_exog_bundle_aligns_stopped_and_late_aux_feeds_by_timestamp():
    start = datetime(2026, 12, 5, 9, 0)
    # 40 bars: 09:00..18:45; tail(32) covers 11:00..18:45 (index 0 = 11:00, index 23 = 16:45)
    fut = _make_15m(start, 40, 5800.0, step=1.0)
    trigger_dt = datetime(2026, 12, 5, 19, 0, 5)

    # USDINR stops at 17:00 (bars 09:00..16:45); unique +0.02 log-return at 16:45 (index 23)
    usdinr = _make_15m(start, 32, 84.0, step=0.0)
    usdinr.loc[usdinr["date"] == datetime(2026, 12, 5, 16, 45), "close"] = 84.0 * float(np.exp(0.02))

    # DXY starts late at 15:00 (index 16 in 11:00..18:45); +0.03 log-return at 15:15 (index 17)
    dxy = _make_15m(datetime(2026, 12, 5, 15, 0), 16, 100.0, step=0.0)
    dxy.loc[dxy["date"] >= datetime(2026, 12, 5, 15, 15), "close"] = 100.0 * float(np.exp(0.03))

    # Peer runs 11:00..16:15 (22 bars); +0.01 log-return at 16:15 (index 21), then flat 0 afterward
    peer = _make_15m(datetime(2026, 12, 5, 11, 0), 22, 70.0, step=0.0)
    peer.loc[peer["date"] == datetime(2026, 12, 5, 16, 15), "close"] = 70.0 * float(np.exp(0.01))

    bundle = build_mcx_exog_bundle(
        futures_15m=fut,
        usdinr_15m=usdinr,
        dxy_15m=dxy,
        peer_15m=peer,
        trigger_dt=trigger_dt,
    )
    seq = bundle.seq_tensor
    assert seq.shape == (32, 5)

    # FX return lands at index 23 (16:45), NOT shifted to index 31; 17:00..18:45 are 0.0
    assert np.allclose(seq[:23, 1], 0.0, atol=1e-6)
    assert np.isclose(seq[23, 1], 0.02, atol=1e-5)
    assert np.allclose(seq[24:, 1], 0.0, atol=1e-6)

    # DXY is 0.0 prior to and at first available bar (15:00, idx 16), +0.03 at 15:15 (idx 17)
    assert np.allclose(seq[:17, 2], 0.0, atol=1e-6)
    assert np.isclose(seq[17, 2], 0.03, atol=1e-5)
    assert np.allclose(seq[18:, 2], 0.0, atol=1e-6)

    # Peer spread subtracts peer_ret at 16:15 (idx 21) and equals fut_ret after peer stops
    assert np.isclose(seq[21, 3], seq[21, 0] - 0.01, atol=1e-5)
    assert np.allclose(seq[22:, 3], seq[22:, 0], atol=1e-6)


def test_nse_exog_bundle_aligns_shorter_nifty_and_vix_feeds_by_timestamp():
    start = datetime(2026, 12, 4, 9, 15)
    # 10 bars: 09:15..11:30 -> padded with 18 leading zeros (idx 18 = 09:15, idx 20 = 09:45, idx 24 = 10:45)
    sym = _make_15m(start, 10, 1000.0, step=1.0)
    trigger_dt = datetime(2026, 12, 4, 11, 45, 5)

    # Nifty only covers 09:15..10:00 (4 bars), with +0.02 move at 09:45 (idx 20)
    nifty = _make_15m(start, 4, 24000.0, step=0.0)
    nifty.loc[nifty["date"] >= datetime(2026, 12, 4, 9, 45), "close"] = 24000.0 * float(np.exp(0.02))

    # VIX only covers 10:30..10:45 (2 bars), with +0.04 move at 10:45 (idx 24)
    vix = _make_15m(datetime(2026, 12, 4, 10, 30), 2, 15.0, step=0.0)
    vix.loc[vix["date"] == datetime(2026, 12, 4, 10, 45), "close"] = 15.0 * float(np.exp(0.04))

    bundle = build_nse_exog_bundle(
        symbol_15m=sym,
        nifty_15m=nifty,
        vix_15m=vix,
        trigger_dt=trigger_dt,
        atr14_daily=20.0,
    )
    seq = bundle.seq_tensor
    assert seq.shape == (28, 5)
    assert np.isclose(seq[20, 1], 0.02, atol=1e-5)
    assert np.allclose(seq[21:, 1], 0.0, atol=1e-6)
    assert np.isclose(seq[20, 2], seq[20, 0] - 0.02, atol=1e-5)
    assert np.allclose(seq[21:, 2], seq[21:, 0], atol=1e-6)
    assert np.allclose(seq[:24, 3], 0.0, atol=1e-6)
    assert np.isclose(seq[24, 3], 0.04, atol=1e-5)
    assert np.allclose(seq[25:, 3], 0.0, atol=1e-6)


def test_nse_gap_and_orb_work_outside_10am_and_with_partial_same_day_bars():
    prior = _make_15m(datetime(2026, 12, 3, 14, 15), 5, 100.0, step=0.0)
    prior["low"] = 80.0
    prior["close"] = 100.0

    # Today has 7 bars (09:15..10:45) with ORB (first 3 bars) = [103.0, 107.0] -> range 4.0,
    # while later bars (10:00..10:45) expand to [110.0, 130.0].
    today_7 = _make_15m(datetime(2026, 12, 4, 9, 15), 7, 105.0, step=0.0)
    today_7.loc[:2, "open"] = 105.0
    today_7.loc[:2, "high"] = 107.0
    today_7.loc[:2, "low"] = 103.0
    today_7.loc[3:, "open"] = 115.0
    today_7.loc[3:, "high"] = 130.0
    today_7.loc[3:, "low"] = 110.0

    sym_7 = pd.concat([prior, today_7], ignore_index=True)
    nifty_7 = _make_15m(datetime(2026, 12, 4, 9, 15), 7, 24000.0)
    bundle_7 = build_nse_exog_bundle(
        symbol_15m=sym_7,
        nifty_15m=nifty_7,
        vix_15m=None,
        trigger_dt=datetime(2026, 12, 4, 11, 0, 5),
        atr14_daily=10.0,
    )
    assert np.isclose(bundle_7.static_vec[0], 0.05, atol=1e-6)
    assert np.isclose(bundle_7.static_vec[1], 0.40, atol=1e-6)

    # Partial morning bars: only 2 same-day bars (09:15, 09:30) with range [104.0, 106.5] -> 2.5
    today_2 = _make_15m(datetime(2026, 12, 4, 9, 15), 2, 105.0, step=0.0)
    today_2["open"] = 105.0
    today_2["high"] = 106.5
    today_2["low"] = 104.0
    sym_2 = pd.concat([prior, today_2], ignore_index=True)
    bundle_2 = build_nse_exog_bundle(
        symbol_15m=sym_2,
        nifty_15m=nifty_7,
        vix_15m=None,
        trigger_dt=datetime(2026, 12, 4, 9, 45, 5),
        atr14_daily=10.0,
    )
    assert np.isclose(bundle_2.static_vec[0], 0.05, atol=1e-6)
    assert np.isclose(bundle_2.static_vec[1], 0.25, atol=1e-6)

    # Missing prior day -> gap 0.0, ORB still computed; missing same day -> both 0.0
    bundle_no_prior = build_nse_exog_bundle(
        symbol_15m=today_2,
        nifty_15m=nifty_7,
        vix_15m=None,
        trigger_dt=datetime(2026, 12, 4, 9, 45, 5),
        atr14_daily=10.0,
    )
    assert np.isclose(bundle_no_prior.static_vec[0], 0.0, atol=1e-6)
    assert np.isclose(bundle_no_prior.static_vec[1], 0.25, atol=1e-6)

    bundle_no_today = build_nse_exog_bundle(
        symbol_15m=prior,
        nifty_15m=nifty_7,
        vix_15m=None,
        trigger_dt=datetime(2026, 12, 4, 9, 20, 0),
        atr14_daily=10.0,
    )
    assert np.isclose(bundle_no_today.static_vec[0], 0.0, atol=1e-6)
    assert np.isclose(bundle_no_today.static_vec[1], 0.0, atol=1e-6)

    # More same-day bars than seq_len (30 bars today) still preserves prior-day close and 09:15 ORB
    today_30 = _make_15m(datetime(2026, 12, 4, 9, 15), 30, 105.0, step=0.0)
    today_30.loc[:2, "open"] = 105.0
    today_30.loc[:2, "high"] = 107.0
    today_30.loc[:2, "low"] = 103.0
    today_30.loc[3:, "open"] = 120.0
    today_30.loc[3:, "high"] = 140.0
    today_30.loc[3:, "low"] = 115.0
    sym_30 = pd.concat([prior, today_30], ignore_index=True)
    bundle_30 = build_nse_exog_bundle(
        symbol_15m=sym_30,
        nifty_15m=nifty_7,
        vix_15m=None,
        trigger_dt=datetime(2026, 12, 4, 16, 45, 5),
        atr14_daily=10.0,
    )
    assert np.isclose(bundle_30.static_vec[0], 0.05, atol=1e-6)
    assert np.isclose(bundle_30.static_vec[1], 0.40, atol=1e-6)
