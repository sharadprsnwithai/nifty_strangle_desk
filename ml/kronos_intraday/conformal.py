"""Stage 3 rolling conformal calibration and 4-way walk-forward promotion gate."""
from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import numpy as np

from ml.kronos_intraday.persistence import read_json_safe, write_json_atomic

logger = logging.getLogger("ml.kronos_intraday.conformal")

_MIN_WINDOW_SIZE = 10
_MIN_CALIBRATED_EXCURSION = 0.002
_MIN_EMPIRICAL_COVERAGE_90 = 0.87


@dataclass(frozen=True)
class ConformalShifts:
    """Finite-sample conformal quantile shifts for upper and lower excursions."""

    q90_up: float
    q90_down: float
    sample_size: int


@dataclass(frozen=True)
class ChallengerMetrics:
    """Out-of-sample walk-forward metrics for one Stage 2/3 challenger model."""

    model_name: str
    pinball_90: float
    brier_score: float
    empirical_coverage_90: float
    mean_interval_width: float
    net_spread_sharpe: float


def _require_finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a real number, got bool")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{label} must be finite, got {value}")
    return scalar


def _conformal_quantile(
    residuals: Sequence[float] | Deque[float],
    alpha: float,
) -> float:
    n = len(residuals)
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    arr = np.asarray(residuals, dtype=np.float64)
    return float(np.quantile(arr, level, method="higher"))


def _parse_residual_sequence(raw: Any, maxlen: int) -> Optional[Deque[float]]:
    if raw is None:
        return deque(maxlen=maxlen)
    if not isinstance(raw, list):
        return None
    parsed: Deque[float] = deque(maxlen=maxlen)
    for item in raw:
        try:
            parsed.append(_require_finite(item, "residual"))
        except (TypeError, ValueError):
            return None
    return parsed


def _metrics_are_finite(metrics: ChallengerMetrics) -> bool:
    return all(
        math.isfinite(val)
        for val in (
            metrics.pinball_90,
            metrics.brier_score,
            metrics.empirical_coverage_90,
            metrics.mean_interval_width,
            metrics.net_spread_sharpe,
        )
    )


class RollingConformalCalibrator:
    """Rolling window of M embargoed nonconformity scores for 90% intervals."""

    def __init__(self, window_size: int = 100) -> None:
        self.window_size = max(_MIN_WINDOW_SIZE, int(window_size))
        self._res_up: Deque[float] = deque(maxlen=self.window_size)
        self._res_down: Deque[float] = deque(maxlen=self.window_size)

    def update(
        self,
        actual_up: float,
        pred_up_90: float,
        actual_down: float,
        pred_down_90: float,
    ) -> None:
        """Records one realized vs predicted excursion pair in the rolling window."""
        a_up = _require_finite(actual_up, "actual_up")
        p_up = _require_finite(pred_up_90, "pred_up_90")
        a_dn = _require_finite(actual_down, "actual_down")
        p_dn = _require_finite(pred_down_90, "pred_down_90")
        self._res_up.append(a_up - p_up)
        self._res_down.append(a_dn - p_dn)

    def compute_shifts(self, alpha: float = 0.10) -> ConformalShifts:
        """Computes finite-sample (1 - alpha) nonconformity quantile shifts."""
        alpha_val = _require_finite(alpha, "alpha")
        if not (0.0 < alpha_val < 1.0):
            raise ValueError(f"alpha must be in (0.0, 1.0), got {alpha}")
        n = min(len(self._res_up), len(self._res_down))
        if n == 0:
            return ConformalShifts(q90_up=0.0, q90_down=0.0, sample_size=0)
        q_up = _conformal_quantile(self._res_up, alpha_val)
        q_dn = _conformal_quantile(self._res_down, alpha_val)
        return ConformalShifts(q90_up=q_up, q90_down=q_dn, sample_size=n)

    def apply(
        self,
        S0: float,
        e_up_q90: float,
        e_down_q90: float,
        alpha: float = 0.10,
    ) -> Tuple[float, float]:
        """Applies shifts and minimum excursion floor to return (L10_cal, U90_cal)."""
        spot = _require_finite(S0, "S0")
        if spot <= 0.0:
            raise ValueError(f"S0 must be positive, got {S0}")
        up_pred = _require_finite(e_up_q90, "e_up_q90")
        dn_pred = _require_finite(e_down_q90, "e_down_q90")

        shifts = self.compute_shifts(alpha=alpha)
        adj_up = max(_MIN_CALIBRATED_EXCURSION, up_pred + shifts.q90_up)
        adj_dn = max(_MIN_CALIBRATED_EXCURSION, dn_pred + shifts.q90_down)
        l10_cal = spot * (1.0 - adj_dn)
        u90_cal = spot * (1.0 + adj_up)
        return float(l10_cal), float(u90_cal)

    def save(self, path: Path) -> None:
        """Atomically persists rolling conformal residual history to JSON."""
        write_json_atomic(
            path,
            {
                "window_size": self.window_size,
                "res_up": list(self._res_up),
                "res_down": list(self._res_down),
            },
        )

    @classmethod
    def load(
        cls,
        path: Path,
        window_size: int = 100,
    ) -> RollingConformalCalibrator:
        """Loads persisted residual state; returns an empty calibrator if invalid."""
        data = read_json_safe(path)
        if not data:
            return cls(window_size=window_size)

        raw_ws = data.get("window_size")
        resolved_ws = window_size
        if raw_ws is not None and not isinstance(raw_ws, bool):
            try:
                resolved_ws = int(raw_ws)
            except (TypeError, ValueError):
                resolved_ws = window_size

        obj = cls(window_size=resolved_ws)
        raw_up = data.get("res_up")
        raw_dn = data.get("res_down")
        res_up = _parse_residual_sequence(raw_up, obj.window_size)
        res_down = _parse_residual_sequence(raw_dn, obj.window_size)
        raw_len_mismatch = (
            isinstance(raw_up, list)
            and isinstance(raw_dn, list)
            and len(raw_up) != len(raw_dn)
        )
        if (
            res_up is None
            or res_down is None
            or raw_len_mismatch
            or len(res_up) != len(res_down)
        ):
            logger.warning(
                "Invalid conformal residual payload in %s; starting empty.", path
            )
            return obj

        obj._res_up = res_up
        obj._res_down = res_down
        return obj


def select_promoted_model(
    metrics: Sequence[ChallengerMetrics],
    baseline_name: str = "baseline_orb_har",
) -> str:
    """
    Promotes the best ML challenger only if it strictly beats the baseline on
    pinball loss, Brier score, and net-of-cost Sharpe while holding coverage >= 0.87.
    """
    by_name: Dict[str, ChallengerMetrics] = {}
    for metric in metrics:
        if metric.model_name in by_name:
            raise ValueError(
                f"Duplicate challenger model '{metric.model_name}' in evaluation"
            )
        by_name[metric.model_name] = metric

    if baseline_name not in by_name:
        raise ValueError(
            f"Baseline model '{baseline_name}' missing from challenger evaluation"
        )
    base = by_name[baseline_name]

    eligible = [
        m
        for m in metrics
        if m.model_name != baseline_name
        and _metrics_are_finite(m)
        and m.empirical_coverage_90 >= _MIN_EMPIRICAL_COVERAGE_90
        and m.pinball_90 < base.pinball_90
        and m.brier_score < base.brier_score
        and m.net_spread_sharpe > base.net_spread_sharpe
    ]
    if not eligible:
        return baseline_name
    eligible.sort(
        key=lambda m: (
            -m.net_spread_sharpe,
            m.pinball_90,
            m.mean_interval_width,
            m.brier_score,
            m.model_name,
        )
    )
    return eligible[0].model_name
