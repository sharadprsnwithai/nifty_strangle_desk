"""Stage 2B tabular LightGBM fusion challenger (lazy lightgbm import)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ml.kronos_intraday.contracts import FusionPrediction, RegimeProbs

_MIN_EXCURSION = 0.002
_MIN_RV = 0.05
_REGRESSOR_SPECS: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
    ("up85", "up", {"objective": "quantile", "alpha": 0.85}),
    ("up90", "up", {"objective": "quantile", "alpha": 0.90}),
    ("dn85", "down", {"objective": "quantile", "alpha": 0.85}),
    ("dn90", "down", {"objective": "quantile", "alpha": 0.90}),
    ("rv", "rv", {"objective": "huber"}),
)


def _require_lgbm() -> Any:
    try:
        import lightgbm as lgb

        return lgb
    except ImportError as exc:
        raise RuntimeError(
            "lightgbm is required for LgbmFusionModel. Install extras: `uv pip install -e .[ml]`"
        ) from exc


def _flatten_features(kronos_vecs: np.ndarray, exog_seqs: np.ndarray, static_feats: np.ndarray) -> np.ndarray:
    """Summarizes exogenous sequences into tabular short/full rolling stats concatenated with Kronos & statics."""
    if kronos_vecs.ndim != 2 or exog_seqs.ndim != 3 or static_feats.ndim != 2:
        raise ValueError(
            f"Invalid feature ranks: kronos={kronos_vecs.ndim}, exog={exog_seqs.ndim}, static={static_feats.ndim}"
        )
    if exog_seqs.shape[1] == 0:
        raise ValueError("exog_seqs must have at least 1 time step")
    if not (kronos_vecs.shape[0] == exog_seqs.shape[0] == static_feats.shape[0]):
        raise ValueError(
            f"Batch sizes must match: kronos={kronos_vecs.shape[0]}, "
            f"exog={exog_seqs.shape[0]}, static={static_feats.shape[0]}"
        )

    last_bar = exog_seqs[:, -1, :]
    short_mean = np.mean(exog_seqs[:, -4:, :], axis=1)
    full_mean = np.mean(exog_seqs, axis=1)
    full_std = np.std(exog_seqs, axis=1)
    return np.concatenate([kronos_vecs, static_feats, last_bar, short_mean, full_mean, full_std], axis=1).astype(
        np.float32
    )


def _finite_float(value: Any, default: float = 0.0) -> float:
    scalar = float(value)
    return scalar if math.isfinite(scalar) else default


def _align_multiclass_probs(raw_probs: np.ndarray, classes: Sequence[int] | np.ndarray) -> np.ndarray:
    """Maps classifier output columns into fixed [BULL=0, RANGE=1, BEAR=2] order and normalizes rows."""
    n = int(raw_probs.shape[0])
    aligned = np.zeros((n, 3), dtype=np.float64)
    for col_idx, cls_id in enumerate(classes):
        cls_int = int(cls_id)
        if 0 <= cls_int < 3 and col_idx < raw_probs.shape[1]:
            aligned[:, cls_int] = np.maximum(0.0, raw_probs[:, col_idx].astype(np.float64))
    row_sums = np.sum(aligned, axis=1, keepdims=True)
    valid = row_sums[:, 0] > 0.0
    aligned[valid] = aligned[valid] / row_sums[valid]
    aligned[~valid] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return aligned


class LgbmFusionModel:
    """Tabular gradient-boosted tree challenger sharing exact FusionModelPort interface."""

    name: str = "kronos_lgbm"

    def __init__(self, n_estimators: int = 120, learning_rate: float = 0.05, num_leaves: int = 15) -> None:
        if n_estimators <= 0 or learning_rate <= 0.0 or num_leaves < 2:
            raise ValueError(
                f"Invalid LightGBM params: n_estimators={n_estimators}, "
                f"learning_rate={learning_rate}, num_leaves={num_leaves}"
            )
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self._models: Dict[str, Any] = {}
        self._const_class: Optional[int] = None

    def fit(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
        y_up: np.ndarray,
        y_down: np.ndarray,
        y_rv: np.ndarray,
        y_regime: np.ndarray,
    ) -> None:
        lgb = _require_lgbm()
        x = _flatten_features(kronos_vecs, exog_seqs, static_feats)
        n = len(x)
        if n == 0:
            raise ValueError("Cannot fit LgbmFusionModel on empty training batch")
        if len(y_up) != n or len(y_down) != n or len(y_rv) != n or len(y_regime) != n:
            raise ValueError("Target arrays must match batch length")

        common: Dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "verbose": -1,
            "random_state": 42,
        }
        targets = {"up": y_up, "down": y_down, "rv": y_rv}
        fitted: Dict[str, Any] = {}
        for model_key, target_key, params in _REGRESSOR_SPECS:
            fitted[model_key] = lgb.LGBMRegressor(**params, **common).fit(x, targets[target_key])

        valid_cls = y_regime >= 0
        self._const_class = None
        if not np.any(valid_cls):
            self._const_class = 1
        else:
            y_valid = y_regime[valid_cls]
            unique_classes = np.unique(y_valid)
            if len(unique_classes) == 1:
                cls_val = int(unique_classes[0])
                self._const_class = cls_val if 0 <= cls_val < 3 else 1
            elif len(unique_classes) == 2:
                fitted["cls"] = lgb.LGBMClassifier(objective="binary", **common).fit(x[valid_cls], y_valid)
            else:
                fitted["cls"] = lgb.LGBMClassifier(
                    objective="multiclass", num_class=len(unique_classes), **common
                ).fit(x[valid_cls], y_valid)

        self._models = fitted

    def predict_batch(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> List[FusionPrediction]:
        if not self._models:
            raise RuntimeError("LgbmFusionModel must be fit() before calling predict_batch()")
        x = _flatten_features(kronos_vecs, exog_seqs, static_feats)
        if len(x) == 0:
            return []

        up85 = self._models["up85"].predict(x)
        up90 = self._models["up90"].predict(x)
        dn85 = self._models["dn85"].predict(x)
        dn90 = self._models["dn90"].predict(x)
        rv = self._models["rv"].predict(x)
        if self._const_class is not None:
            probs = np.zeros((len(x), 3), dtype=np.float64)
            probs[:, self._const_class] = 1.0
        else:
            clf = self._models["cls"]
            probs = _align_multiclass_probs(clf.predict_proba(x), clf.classes_)

        out: List[FusionPrediction] = []
        for i in range(len(x)):
            u85 = max(_MIN_EXCURSION, _finite_float(up85[i], _MIN_EXCURSION))
            u90 = max(u85, _finite_float(up90[i], u85))
            d85 = max(_MIN_EXCURSION, _finite_float(dn85[i], _MIN_EXCURSION))
            d90 = max(d85, _finite_float(dn90[i], d85))
            out.append(
                FusionPrediction(
                    e_up_q85=u85,
                    e_up_q90=u90,
                    e_down_q85=d85,
                    e_down_q90=d90,
                    predicted_rv=max(_MIN_RV, _finite_float(rv[i], _MIN_RV)),
                    probs=RegimeProbs(
                        p_bull=float(probs[i, 0]),
                        p_range=float(probs[i, 1]),
                        p_bear=float(probs[i, 2]),
                    ),
                )
            )
        return out
