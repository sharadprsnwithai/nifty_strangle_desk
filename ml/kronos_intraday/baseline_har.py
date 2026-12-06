"""Classical ORB + HAR-RV challenger baseline and Kronos passthrough adapter."""
from __future__ import annotations

import math
from typing import Any, List

import numpy as np

from ml.kronos_intraday.contracts import FusionPrediction, RegimeProbs

_MIN_EXCURSION_PASSTHROUGH = 0.002
_MIN_RV_PASSTHROUGH = 0.05
_MIN_EXCURSION_HAR = 0.003
_MIN_RV_HAR = 0.08


def _finite_float(value: Any, default: float = 0.0) -> float:
    scalar = float(value)
    return scalar if math.isfinite(scalar) else default


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Computes mean pinball (quantile) loss."""
    if not (0.0 <= quantile <= 1.0):
        raise ValueError(f"quantile must be in [0.0, 1.0], got {quantile}")
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.size == 0 or y_p.size == 0:
        raise ValueError("y_true and y_pred cannot be empty")
    if y_t.shape != y_p.shape:
        raise ValueError(f"y_true and y_pred shapes must match, got {y_t.shape} vs {y_p.shape}")
    diff = y_t - y_p
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


class KronosPassthroughModel:
    """Adapts raw Stage 1 Kronos summary vectors into FusionPrediction records."""

    name: str = "kronos_only"

    def predict_batch(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> List[FusionPrediction]:
        _ = (exog_seqs, static_feats)
        arr = np.asarray(kronos_vecs, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 8:
            raise ValueError(f"Expected kronos_vecs shape (B, >=8), got {arr.shape}")
        if arr.shape[0] == 0:
            return []

        preds: List[FusionPrediction] = []
        for vec in arr:
            p_up = min(1.0, max(0.0, _finite_float(vec[0])))
            p_dn = min(1.0, max(0.0, _finite_float(vec[1])))
            p_flat = max(0.0, 1.0 - p_up - p_dn)
            norm = p_up + p_flat + p_dn
            probs = RegimeProbs(p_bull=p_up / norm, p_range=p_flat / norm, p_bear=p_dn / norm)

            u85 = max(_MIN_EXCURSION_PASSTHROUGH, _finite_float(vec[3]))
            u90 = max(u85, _finite_float(vec[4]))
            d85 = max(_MIN_EXCURSION_PASSTHROUGH, _finite_float(vec[5]))
            d90 = max(d85, _finite_float(vec[6]))
            preds.append(
                FusionPrediction(
                    e_up_q85=u85,
                    e_up_q90=u90,
                    e_down_q85=d85,
                    e_down_q90=d90,
                    predicted_rv=max(_MIN_RV_PASSTHROUGH, _finite_float(vec[7])),
                    probs=probs,
                )
            )
        return preds


class HarOrbBaseline:
    """Classical zero-ML baseline combining realized volatility (HAR-style) and recent drift."""

    name: str = "baseline_orb_har"

    def __init__(self, horizon_bars: int = 21, bars_per_year: float = 252.0 * 25.0) -> None:
        if horizon_bars <= 0:
            raise ValueError(f"horizon_bars must be positive, got {horizon_bars}")
        if bars_per_year <= 0.0:
            raise ValueError(f"bars_per_year must be positive, got {bars_per_year}")
        self.horizon_bars = int(horizon_bars)
        self.bars_per_year = float(bars_per_year)

    def predict_batch(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> List[FusionPrediction]:
        _ = (kronos_vecs, static_feats)
        seqs = np.asarray(exog_seqs, dtype=np.float64)
        if seqs.ndim != 3 or seqs.shape[1] == 0 or seqs.shape[2] < 1:
            raise ValueError(f"Expected exog_seqs shape (B, T>0, C>=1), got {seqs.shape}")
        if seqs.shape[0] == 0:
            return []

        preds: List[FusionPrediction] = []
        horizon_scale = math.sqrt(self.horizon_bars / self.bars_per_year)
        for seq in seqs:
            rets = np.nan_to_num(seq[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
            short_rv = float(np.sqrt(np.mean(rets[-4:] ** 2) * self.bars_per_year))
            full_rv = float(np.sqrt(np.mean(rets**2) * self.bars_per_year))
            pred_rv = max(_MIN_RV_HAR, 0.5 * short_rv + 0.5 * full_rv)
            sigma_h = pred_rv * horizon_scale

            # Expected max excursion of Brownian motion (~1.65 sigma at 85%, ~1.96 sigma at 90%)
            e85 = max(_MIN_EXCURSION_HAR, 1.65 * sigma_h)
            e90 = max(e85, 1.96 * sigma_h)

            drift_z = float(np.sum(rets[-4:])) / max(sigma_h, 1e-4)
            p_bull = _sigmoid(1.2 * drift_z)
            p_bear = 1.0 - p_bull
            p_range = min(1.0, max(0.10, 0.40 * math.exp(-abs(drift_z))))
            rem = 1.0 - p_range
            probs = RegimeProbs(p_bull=rem * p_bull, p_range=p_range, p_bear=rem * p_bear)
            preds.append(
                FusionPrediction(
                    e_up_q85=e85,
                    e_up_q90=e90,
                    e_down_q85=e85,
                    e_down_q90=e90,
                    predicted_rv=pred_rv,
                    probs=probs,
                )
            )
        return preds
