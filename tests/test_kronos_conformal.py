"""Tests for Stage 3 rolling conformal calibrator and promotion gate."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ml.kronos_intraday.conformal import (
    ChallengerMetrics,
    ConformalShifts,
    RollingConformalCalibrator,
    select_promoted_model,
)

_CONFORMAL_PATH = (
    Path(__file__).resolve().parents[1] / "ml" / "kronos_intraday" / "conformal.py"
)


def test_rolling_conformal_calibrator_achieves_target_coverage_and_persists(
    tmp_path: Path,
) -> None:
    cal = RollingConformalCalibrator(window_size=100)
    # Model systematically under-predicts upside by +0.005
    for _ in range(100):
        cal.update(
            actual_up=0.025,
            pred_up_90=0.020,
            actual_down=0.015,
            pred_down_90=0.018,
        )

    shifts = cal.compute_shifts(alpha=0.10)
    assert shifts.q90_up == pytest.approx(0.005)
    assert shifts.q90_down == pytest.approx(-0.003)
    assert shifts.sample_size == 100

    l10_cal, u90_cal = cal.apply(S0=1000.0, e_up_q90=0.020, e_down_q90=0.018)
    assert u90_cal == pytest.approx(1025.0)
    assert l10_cal == pytest.approx(985.0)

    state_file = tmp_path / "conformal.json"
    cal.save(state_file)
    assert state_file.exists()
    assert not state_file.with_suffix(".json.tmp").exists()

    reloaded = RollingConformalCalibrator.load(state_file, window_size=100)
    assert reloaded.compute_shifts(alpha=0.10) == shifts


def test_promotion_gate_requires_beating_baseline_and_calibration_bounds() -> None:
    baseline = ChallengerMetrics("baseline_orb_har", 0.0040, 0.22, 0.90, 0.045, 0.80)
    worse_ml = ChallengerMetrics("kronos_only", 0.0045, 0.24, 0.82, 0.040, 0.60)
    winner = ChallengerMetrics("kronos_exog_lstm", 0.0031, 0.17, 0.91, 0.039, 1.35)
    runner_up = ChallengerMetrics("kronos_lgbm", 0.0034, 0.18, 0.89, 0.041, 1.15)

    assert select_promoted_model([baseline, worse_ml]) == "baseline_orb_har"
    promoted = select_promoted_model([baseline, worse_ml, runner_up, winner])
    assert promoted == "kronos_exog_lstm"


def test_conformal_module_has_zero_torch_or_lightgbm_imports() -> None:
    tree = ast.parse(_CONFORMAL_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "torch" not in imported_roots
    assert "lightgbm" not in imported_roots


def test_rolling_window_eviction_floor_validation_and_corrupt_load(
    tmp_path: Path,
) -> None:
    empty_cal = RollingConformalCalibrator(window_size=5)
    assert empty_cal.window_size == 10
    assert empty_cal.compute_shifts() == ConformalShifts(
        q90_up=0.0, q90_down=0.0, sample_size=0
    )

    # Enforces minimum excursion floor of 0.002 even with tiny/negative residuals
    l10_floor, u90_floor = empty_cal.apply(S0=1000.0, e_up_q90=0.0, e_down_q90=0.0005)
    assert u90_floor == pytest.approx(1002.0)
    assert l10_floor == pytest.approx(998.0)

    # Seed with 10 high residuals, then evict them all with 10 recent residuals
    for _ in range(10):
        empty_cal.update(
            actual_up=0.050, pred_up_90=0.010, actual_down=0.050, pred_down_90=0.010
        )
    assert empty_cal.compute_shifts(alpha=0.10).q90_up == pytest.approx(0.040)

    for _ in range(10):
        empty_cal.update(
            actual_up=0.010, pred_up_90=0.010, actual_down=0.012, pred_down_90=0.010
        )
    evicted_shifts = empty_cal.compute_shifts(alpha=0.10)
    assert evicted_shifts.sample_size == 10
    assert evicted_shifts.q90_up == pytest.approx(0.0)
    assert evicted_shifts.q90_down == pytest.approx(0.002)

    # Missing, corrupt, or malformed payloads fall back safely to an empty calibrator
    missing = RollingConformalCalibrator.load(
        tmp_path / "does_not_exist.json", window_size=25
    )
    assert missing.window_size == 25
    assert missing.compute_shifts().sample_size == 0

    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not-json", encoding="utf-8")
    loaded_corrupt = RollingConformalCalibrator.load(corrupt_path, window_size=30)
    assert loaded_corrupt.compute_shifts().sample_size == 0

    bad_schema_path = tmp_path / "bad_schema.json"
    bad_schema_path.write_text(
        json.dumps({"window_size": None, "res_up": "invalid", "res_down": ["bad"]}),
        encoding="utf-8",
    )
    loaded_bad = RollingConformalCalibrator.load(bad_schema_path, window_size=20)
    assert loaded_bad.window_size == 20
    assert loaded_bad.compute_shifts().sample_size == 0

    mismatched_path = tmp_path / "mismatched.json"
    mismatched_path.write_text(
        json.dumps({"res_up": [0.001, 0.002], "res_down": [0.001]}),
        encoding="utf-8",
    )
    loaded_mismatch = RollingConformalCalibrator.load(mismatched_path, window_size=15)
    assert loaded_mismatch.window_size == 15
    assert loaded_mismatch.compute_shifts().sample_size == 0

    bool_path = tmp_path / "bool_payload.json"
    bool_path.write_text(
        json.dumps({"window_size": True, "res_up": [True], "res_down": [False]}),
        encoding="utf-8",
    )
    loaded_bool = RollingConformalCalibrator.load(bool_path, window_size=18)
    assert loaded_bool.window_size == 18
    assert loaded_bool.compute_shifts().sample_size == 0

    # Input validation
    with pytest.raises(ValueError, match="alpha"):
        empty_cal.compute_shifts(alpha=1.0)
    with pytest.raises(ValueError, match="alpha"):
        empty_cal.compute_shifts(alpha=0.0)
    with pytest.raises(ValueError, match="S0"):
        empty_cal.apply(S0=0.0, e_up_q90=0.01, e_down_q90=0.01)
    with pytest.raises(ValueError, match="finite"):
        empty_cal.update(
            actual_up=float("nan"),
            pred_up_90=0.01,
            actual_down=0.01,
            pred_down_90=0.01,
        )
    with pytest.raises(ValueError, match="bool"):
        empty_cal.update(
            actual_up=True,
            pred_up_90=0.01,
            actual_down=0.01,
            pred_down_90=0.01,
        )


def test_promotion_gate_edge_cases_and_tie_breakers() -> None:
    baseline = ChallengerMetrics("baseline_orb_har", 0.0040, 0.22, 0.90, 0.045, 0.80)

    with pytest.raises(ValueError, match="missing"):
        select_promoted_model([])

    with pytest.raises(ValueError, match="Duplicate"):
        select_promoted_model([baseline, baseline])

    # Must strictly beat pinball, brier, and Sharpe AND hold coverage >= 0.87
    low_cov = ChallengerMetrics("kronos_only", 0.0030, 0.15, 0.869, 0.030, 1.50)
    tied_brier = ChallengerMetrics("kronos_lgbm", 0.0030, 0.22, 0.91, 0.035, 1.40)
    nan_width = ChallengerMetrics(
        "kronos_exog_lstm", 0.0030, 0.15, 0.91, float("nan"), 1.40
    )
    assert (
        select_promoted_model([baseline, low_cov, tied_brier, nan_width])
        == "baseline_orb_har"
    )

    # Tie-breaker: equal Sharpe -> lower pinball -> narrower mean_interval_width
    challenger_a = ChallengerMetrics("kronos_lgbm", 0.0032, 0.18, 0.90, 0.042, 1.25)
    challenger_b = ChallengerMetrics(
        "kronos_exog_lstm", 0.0032, 0.19, 0.90, 0.038, 1.25
    )
    assert (
        select_promoted_model([baseline, challenger_a, challenger_b])
        == "kronos_exog_lstm"
    )
