"""Tests for Stage 2 challengers: HAR+ORB baseline, Kronos passthrough, ExogLSTM, and LightGBM."""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ml.kronos_intraday.baseline_har import (
    HarOrbBaseline,
    KronosPassthroughModel,
    pinball_loss_np,
)
from ml.kronos_intraday.contracts import FusionModelPort
from ml.kronos_intraday.exog_lstm import ExogLstmFusionModel
from ml.kronos_intraday.fusion_lgbm import (
    LgbmFusionModel,
    _align_multiclass_probs,
    _flatten_features,
)

_ML_DIR = Path(__file__).resolve().parents[1] / "ml" / "kronos_intraday"


def _dummy_inputs(batch: int = 4, seq_len: int = 28) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    kronos_vecs = np.tile(
        np.array([[0.75, 0.25, 0.01, 0.015, 0.020, 0.012, 0.018, 0.22, 0.01]], dtype=np.float32),
        (batch, 1),
    )
    exog_seqs = rng.normal(0.0, 0.003, size=(batch, seq_len, 5)).astype(np.float32)
    static_feats = np.tile(
        np.array([[0.002, 0.45, 0.14, 0.18, 0.02, 1.1, 0.004]], dtype=np.float32),
        (batch, 1),
    )
    return kronos_vecs, exog_seqs, static_feats


def test_har_baseline_and_kronos_passthrough_predictions() -> None:
    k_vecs, seqs, statics = _dummy_inputs()
    har = HarOrbBaseline(horizon_bars=21, bars_per_year=252.0 * 25.0)
    preds_har = har.predict_batch(k_vecs, seqs, statics)
    assert len(preds_har) == 4
    for p in preds_har:
        assert p.e_up_q90 >= p.e_up_q85 > 0.0
        assert p.e_down_q90 >= p.e_down_q85 > 0.0
        assert p.probs.p_bull + p.probs.p_range + p.probs.p_bear == pytest.approx(1.0)

    kp = KronosPassthroughModel()
    preds_kp = kp.predict_batch(k_vecs, seqs, statics)
    assert preds_kp[0].e_up_q90 == pytest.approx(0.020)
    assert preds_kp[0].probs.p_bull == pytest.approx(0.75)
    assert pinball_loss_np(np.array([0.03, 0.01]), np.array([0.02, 0.02]), 0.90) == pytest.approx(0.005)


def test_stage2_modules_use_lazy_ml_imports_and_satisfy_port_names() -> None:
    assert HarOrbBaseline.name == "baseline_orb_har"
    assert KronosPassthroughModel.name == "kronos_only"
    assert ExogLstmFusionModel.name == "kronos_exog_lstm"
    assert LgbmFusionModel.name == "kronos_lgbm"

    har_port: FusionModelPort = HarOrbBaseline()
    kp_port: FusionModelPort = KronosPassthroughModel()
    lgbm_port: FusionModelPort = LgbmFusionModel()

    def _accept_lstm(model: ExogLstmFusionModel) -> FusionModelPort:
        return model

    _ = _accept_lstm
    assert har_port.name == "baseline_orb_har"
    assert kp_port.name == "kronos_only"
    assert lgbm_port.name == "kronos_lgbm"

    for fname in ("baseline_har.py", "exog_lstm.py", "fusion_lgbm.py"):
        tree = ast.parse((_ML_DIR / fname).read_text(encoding="utf-8"))
        top_level_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module.split(".")[0])
        assert "torch" not in top_level_imports
        assert "lightgbm" not in top_level_imports


def test_lazy_import_runtime_error_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        ExogLstmFusionModel()

    monkeypatch.setitem(sys.modules, "lightgbm", None)
    k_vecs, seqs, statics = _dummy_inputs(batch=6, seq_len=12)
    zeros = np.zeros(6, dtype=np.float32)
    cls_labels = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    lgbm = LgbmFusionModel(n_estimators=5)
    with pytest.raises(RuntimeError, match="must be fit"):
        lgbm.predict_batch(k_vecs, seqs, statics)
    with pytest.raises(RuntimeError, match="lightgbm is required"):
        lgbm.fit(k_vecs, seqs, statics, zeros, zeros, zeros, cls_labels)


def test_har_baseline_stability_and_edge_cases() -> None:
    har = HarOrbBaseline(horizon_bars=21, bars_per_year=252.0 * 25.0)
    k_vecs, seqs, statics = _dummy_inputs(batch=3, seq_len=28)
    # Extreme negative drift, extreme positive drift, and non-finite inputs must remain finite
    seqs[0, -4:, 0] = -5.0
    seqs[1, -4:, 0] = 5.0
    seqs[2, :, 0] = np.nan
    preds = har.predict_batch(k_vecs, seqs, statics)
    assert len(preds) == 3
    for p in preds:
        assert np.isfinite([p.e_up_q85, p.e_up_q90, p.e_down_q85, p.e_down_q90, p.predicted_rv]).all()
        assert p.probs.p_bull + p.probs.p_range + p.probs.p_bear == pytest.approx(1.0)
        assert 0.0 <= p.probs.p_bull <= 1.0
        assert 0.10 <= p.probs.p_range <= 1.0
        assert 0.0 <= p.probs.p_bear <= 1.0

    empty_k = np.empty((0, 9), dtype=np.float32)
    empty_s = np.empty((0, 28, 5), dtype=np.float32)
    empty_f = np.empty((0, 7), dtype=np.float32)
    assert har.predict_batch(empty_k, empty_s, empty_f) == []

    with pytest.raises(ValueError, match="horizon_bars"):
        HarOrbBaseline(horizon_bars=0)
    with pytest.raises(ValueError, match="bars_per_year"):
        HarOrbBaseline(bars_per_year=0.0)


def test_kronos_passthrough_normalization_and_monotonicity() -> None:
    kp = KronosPassthroughModel()
    k_vecs = np.array(
        [
            [0.7, 0.6, 0.0, 0.025, 0.010, 0.001, 0.0005, 0.01, 0.0],  # sum > 1, inverted quantiles, below floor
            [0.0, 0.0, 0.0, np.nan, 0.02, 0.01, np.inf, 0.25, 0.0],  # zero probs + non-finite values
        ],
        dtype=np.float32,
    )
    seqs = np.zeros((2, 28, 5), dtype=np.float32)
    statics = np.zeros((2, 7), dtype=np.float32)
    preds = kp.predict_batch(k_vecs, seqs, statics)
    assert len(preds) == 2

    assert preds[0].probs.p_bull == pytest.approx(0.7 / 1.3)
    assert preds[0].probs.p_bear == pytest.approx(0.6 / 1.3)
    assert preds[0].probs.p_range == pytest.approx(0.0)
    assert preds[0].e_up_q85 == pytest.approx(0.025)
    assert preds[0].e_up_q90 == pytest.approx(0.025)
    assert preds[0].e_down_q85 == pytest.approx(0.002)
    assert preds[0].e_down_q90 == pytest.approx(0.002)
    assert preds[0].predicted_rv == pytest.approx(0.05)

    assert preds[1].probs.p_range == pytest.approx(1.0)
    assert preds[1].e_up_q85 == pytest.approx(0.002)
    assert preds[1].e_up_q90 == pytest.approx(0.02)
    assert preds[1].e_down_q90 >= preds[1].e_down_q85 >= 0.002


def test_pinball_loss_np_validation() -> None:
    with pytest.raises(ValueError, match="empty"):
        pinball_loss_np(np.array([]), np.array([]), 0.9)
    with pytest.raises(ValueError, match="shape"):
        pinball_loss_np(np.array([0.1, 0.2]), np.array([0.1]), 0.9)
    with pytest.raises(ValueError, match="quantile"):
        pinball_loss_np(np.array([0.1]), np.array([0.1]), 1.5)


def test_lgbm_flatten_features_and_class_alignment() -> None:
    k_vecs, seqs, statics = _dummy_inputs(batch=4, seq_len=28)
    flat = _flatten_features(k_vecs, seqs, statics)
    assert flat.shape == (4, 9 + 7 + 4 * 5)
    assert flat.dtype == np.float32
    assert np.allclose(flat[:, 16:21], seqs[:, -1, :])
    assert np.allclose(flat[:, 21:26], np.mean(seqs[:, -4:, :], axis=1))
    assert np.allclose(flat[:, 26:31], np.mean(seqs, axis=1))
    assert np.allclose(flat[:, 31:36], np.std(seqs, axis=1))

    aligned = _align_multiclass_probs(np.array([[0.3, 0.7], [0.0, 0.0]]), classes=np.array([0, 2]))
    assert aligned.shape == (2, 3)
    assert aligned[0] == pytest.approx([0.3, 0.0, 0.7])
    assert aligned[1] == pytest.approx([0.0, 1.0, 0.0])

    with pytest.raises(ValueError, match="time step"):
        _flatten_features(k_vecs, np.empty((4, 0, 5), dtype=np.float32), statics)
    with pytest.raises(ValueError, match="Batch sizes"):
        _flatten_features(k_vecs, seqs[:2], statics)


def test_exog_lstm_save_writes_atomic_via_tmp_and_replaces_dest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_targets: list[Path] = []

    def _fake_save(_state: object, target: Path) -> None:
        p = Path(target)
        seen_targets.append(p)
        p.write_bytes(b"new-checkpoint")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(save=_fake_save))
    model = object.__new__(ExogLstmFusionModel)
    model._net = SimpleNamespace(state_dict=lambda: {"layer": [1.0]})

    dest = tmp_path / "nested" / "exog_lstm.pt"
    model.save(dest)

    expected_tmp = dest.with_suffix(".pt.tmp")
    assert seen_targets == [expected_tmp]
    assert dest.exists() and dest.read_bytes() == b"new-checkpoint"
    assert not expected_tmp.exists()


def test_exog_lstm_save_cleans_up_tmp_and_preserves_existing_dest_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _failing_save(_state: object, target: Path) -> None:
        Path(target).write_bytes(b"partial-corrupt")
        raise OSError("disk full")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(save=_failing_save))
    model = object.__new__(ExogLstmFusionModel)
    model._net = SimpleNamespace(state_dict=lambda: {"layer": [1.0]})

    dest = tmp_path / "exog_lstm.pt"
    dest.write_bytes(b"existing-good-checkpoint")
    expected_tmp = dest.with_suffix(".pt.tmp")

    with pytest.raises(OSError, match="disk full"):
        model.save(dest)

    assert not expected_tmp.exists()
    assert dest.read_bytes() == b"existing-good-checkpoint"


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch optional extra not installed")
def test_exog_lstm_fit_and_predict(tmp_path: Path) -> None:
    k_vecs, seqs, statics = _dummy_inputs(batch=16, seq_len=28)
    y_up = np.full(16, 0.02, dtype=np.float32)
    y_dn = np.full(16, 0.018, dtype=np.float32)
    y_rv = np.full(16, 0.24, dtype=np.float32)
    y_cls = np.array([0, 1, 2] * 5 + [0], dtype=np.int64)

    model = ExogLstmFusionModel(exog_dim=5, static_dim=7, kronos_dim=9, hidden_dim=16)
    loss = model.fit(k_vecs, seqs, statics, y_up, y_dn, y_rv, y_cls, epochs=2, batch_size=8)
    assert np.isfinite(loss)
    out = model.predict_batch(k_vecs[:3], seqs[:3], statics[:3])
    assert len(out) == 3
    assert all(p.e_up_q90 >= p.e_up_q85 > 0.0 for p in out)

    ckpt = tmp_path / "exog_lstm.pt"
    model.save(ckpt)
    reloaded = ExogLstmFusionModel(exog_dim=5, static_dim=7, kronos_dim=9, hidden_dim=16)
    reloaded.load(ckpt)
    out_reloaded = reloaded.predict_batch(k_vecs[:3], seqs[:3], statics[:3])
    assert [p.e_up_q90 for p in out_reloaded] == pytest.approx([p.e_up_q90 for p in out])


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm optional extra not installed")
def test_lgbm_fusion_fit_and_predict() -> None:
    k_vecs, seqs, statics = _dummy_inputs(batch=30, seq_len=28)
    y_up = np.linspace(0.01, 0.03, 30).astype(np.float32)
    y_dn = np.linspace(0.01, 0.025, 30).astype(np.float32)
    y_rv = np.linspace(0.15, 0.35, 30).astype(np.float32)
    y_cls = np.array([0, 1, 2] * 10, dtype=np.int64)

    model = LgbmFusionModel(n_estimators=10)
    model.fit(k_vecs, seqs, statics, y_up, y_dn, y_rv, y_cls)
    out = model.predict_batch(k_vecs[:3], seqs[:3], statics[:3])
    assert len(out) == 3
    assert all(p.probs.p_bull + p.probs.p_range + p.probs.p_bear == pytest.approx(1.0) for p in out)
