"""Stage 2A pooled 2-layer Exogenous LSTM + residual fusion head (lazy PyTorch import)."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from ml.kronos_intraday.contracts import FusionPrediction, RegimeProbs

_MIN_EXCURSION = 0.002
_MIN_RV = 0.05
_PINBALL_SPECS: Tuple[Tuple[str, int, float], ...] = (
    ("up", 0, 0.85),
    ("up", 1, 0.90),
    ("down", 2, 0.85),
    ("down", 3, 0.90),
)


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for ExogLstmFusionModel. Install extras: `uv pip install -e .[ml]`"
        ) from exc


def _build_lstm_net(
    torch: Any,
    exog_dim: int,
    static_dim: int,
    kronos_dim: int,
    hidden_dim: int,
    dropout: float,
) -> Any:
    nn = torch.nn

    class _Net(nn.Module):  # type: ignore[name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=exog_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
                dropout=dropout,
            )
            fused_dim = hidden_dim + kronos_dim + static_dim
            self.trunk = nn.Sequential(
                nn.LayerNorm(fused_dim),
                nn.Linear(fused_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.excursion_head = nn.Linear(hidden_dim, 4)  # residual shifts for [up85, up90, dn85, dn90]
            self.rv_head = nn.Linear(hidden_dim, 1)
            self.regime_head = nn.Linear(hidden_dim, 3)  # [BULL, RANGE, BEAR]

        def forward(self, k_vec: Any, seq: Any, static: Any) -> Tuple[Any, Any, Any]:
            _, (h_n, _) = self.lstm(seq)
            h = self.trunk(torch.cat([h_n[-1], k_vec, static], dim=-1))
            # Residual adjustments around Stage 1 Kronos raw quantiles (indices 3, 4, 5, 6)
            raw_q = k_vec[:, 3:7]
            exc = torch.nn.functional.softplus(raw_q + 0.1 * self.excursion_head(h)) + 1e-3
            rv = torch.nn.functional.softplus(self.rv_head(h)).squeeze(-1) + 0.05
            logits = self.regime_head(h)
            return exc, rv, logits

    return _Net()


def _finite_float(value: Any, default: float = 0.0) -> float:
    scalar = float(value)
    return scalar if math.isfinite(scalar) else default


def _normalized_regime_probs(row: np.ndarray) -> RegimeProbs:
    clean = np.maximum(np.nan_to_num(row.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    total = float(np.sum(clean))
    if total <= 0.0:
        return RegimeProbs(p_bull=0.0, p_range=1.0, p_bear=0.0)
    clean = clean / total
    return RegimeProbs(p_bull=float(clean[0]), p_range=float(clean[1]), p_bear=float(clean[2]))


class ExogLstmFusionModel:
    """
    2-layer pooled LSTM over exogenous 15m sequences fused with Stage 1 Kronos summary vectors.
    Predicts residual excursion adjustments over Kronos raw quantiles, session RV, and 3-class regime.
    """

    name: str = "kronos_exog_lstm"

    def __init__(
        self,
        exog_dim: int = 5,
        static_dim: int = 7,
        kronos_dim: int = 9,
        hidden_dim: int = 48,
        dropout: float = 0.25,
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        torch = _require_torch()
        if exog_dim <= 0 or static_dim < 0 or kronos_dim < 7 or hidden_dim <= 0:
            raise ValueError(
                f"Invalid model dims: exog={exog_dim}, static={static_dim}, "
                f"kronos={kronos_dim}, hidden={hidden_dim}"
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.exog_dim = int(exog_dim)
        self.static_dim = int(static_dim)
        self.kronos_dim = int(kronos_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._net = _build_lstm_net(
            torch=torch,
            exog_dim=self.exog_dim,
            static_dim=self.static_dim,
            kronos_dim=self.kronos_dim,
            hidden_dim=self.hidden_dim,
            dropout=float(dropout),
        ).to(self.device)

    def _validate_inputs(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> int:
        if kronos_vecs.ndim != 2 or kronos_vecs.shape[1] != self.kronos_dim:
            raise ValueError(f"Expected kronos_vecs shape (B, {self.kronos_dim}), got {kronos_vecs.shape}")
        if exog_seqs.ndim != 3 or exog_seqs.shape[1] == 0 or exog_seqs.shape[2] != self.exog_dim:
            raise ValueError(f"Expected exog_seqs shape (B, T>0, {self.exog_dim}), got {exog_seqs.shape}")
        if static_feats.ndim != 2 or static_feats.shape[1] != self.static_dim:
            raise ValueError(f"Expected static_feats shape (B, {self.static_dim}), got {static_feats.shape}")
        n = int(kronos_vecs.shape[0])
        if exog_seqs.shape[0] != n or static_feats.shape[0] != n:
            raise ValueError(
                f"Batch dimensions must match: kronos={n}, exog={exog_seqs.shape[0]}, static={static_feats.shape[0]}"
            )
        return n

    def fit(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
        y_up: np.ndarray,
        y_down: np.ndarray,
        y_rv: np.ndarray,
        y_regime: np.ndarray,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 1e-3,
    ) -> float:
        torch = _require_torch()
        n = self._validate_inputs(kronos_vecs, exog_seqs, static_feats)
        if n == 0:
            raise ValueError("Cannot fit ExogLstmFusionModel on empty training batch")
        if len(y_up) != n or len(y_down) != n or len(y_rv) != n or len(y_regime) != n:
            raise ValueError("Target arrays must match batch length")
        if epochs <= 0 or batch_size <= 0:
            raise ValueError(f"epochs and batch_size must be positive, got epochs={epochs}, batch_size={batch_size}")

        self._net.train()
        opt = torch.optim.AdamW(self._net.parameters(), lr=lr, weight_decay=1e-4)
        huber = torch.nn.HuberLoss()
        ce = torch.nn.CrossEntropyLoss()
        rng = np.random.default_rng(self.seed)

        def _pinball(target: Any, pred: Any, q: float) -> Any:
            diff = target - pred
            return torch.mean(torch.maximum(q * diff, (q - 1.0) * diff))

        last_loss = 0.0
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                k_t = torch.tensor(kronos_vecs[idx], dtype=torch.float32, device=self.device)
                s_t = torch.tensor(exog_seqs[idx], dtype=torch.float32, device=self.device)
                f_t = torch.tensor(static_feats[idx], dtype=torch.float32, device=self.device)
                targets = {
                    "up": torch.tensor(y_up[idx], dtype=torch.float32, device=self.device),
                    "down": torch.tensor(y_down[idx], dtype=torch.float32, device=self.device),
                }
                r_t = torch.tensor(y_rv[idx], dtype=torch.float32, device=self.device)
                c_t = torch.tensor(y_regime[idx], dtype=torch.long, device=self.device)

                opt.zero_grad()
                exc, rv, logits = self._net(k_t, s_t, f_t)
                pinball_terms = [_pinball(targets[key], exc[:, col], q) for key, col, q in _PINBALL_SPECS]
                loss_q = pinball_terms[0]
                for term in pinball_terms[1:]:
                    loss_q = loss_q + term
                valid_cls = c_t >= 0
                loss_ce = ce(logits[valid_cls], c_t[valid_cls]) if bool(valid_cls.any()) else logits.sum() * 0.0
                loss = 4.0 * loss_q + huber(rv, r_t) + 0.5 * loss_ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), 1.0)
                opt.step()
                last_loss = float(loss.item())
        return last_loss

    def predict_batch(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> List[FusionPrediction]:
        torch = _require_torch()
        n = self._validate_inputs(kronos_vecs, exog_seqs, static_feats)
        if n == 0:
            return []

        self._net.eval()
        with torch.no_grad():
            k_t = torch.tensor(kronos_vecs, dtype=torch.float32, device=self.device)
            s_t = torch.tensor(exog_seqs, dtype=torch.float32, device=self.device)
            f_t = torch.tensor(static_feats, dtype=torch.float32, device=self.device)
            exc, rv, logits = self._net(k_t, s_t, f_t)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            exc_np = exc.cpu().numpy()
            rv_np = rv.cpu().numpy()

        out: List[FusionPrediction] = []
        for i in range(n):
            u85 = max(_MIN_EXCURSION, _finite_float(exc_np[i, 0], _MIN_EXCURSION))
            u90 = max(u85, _finite_float(exc_np[i, 1], u85))
            d85 = max(_MIN_EXCURSION, _finite_float(exc_np[i, 2], _MIN_EXCURSION))
            d90 = max(d85, _finite_float(exc_np[i, 3], d85))
            out.append(
                FusionPrediction(
                    e_up_q85=u85,
                    e_up_q90=u90,
                    e_down_q85=d85,
                    e_down_q90=d90,
                    predicted_rv=max(_MIN_RV, _finite_float(rv_np[i], _MIN_RV)),
                    probs=_normalized_regime_probs(probs[i]),
                )
            )
        return out

    def save(self, path: Path) -> None:
        torch = _require_torch()
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_suffix(f"{dest.suffix}.tmp")
        try:
            torch.save(self._net.state_dict(), tmp_path)
            os.replace(tmp_path, dest)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def load(self, path: Path) -> None:
        torch = _require_torch()
        state = torch.load(Path(path), map_location=self.device, weights_only=True)
        self._net.load_state_dict(state)
