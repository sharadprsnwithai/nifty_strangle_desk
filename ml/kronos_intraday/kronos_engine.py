"""Stage 1 un-averaged Kronos Monte Carlo trajectory sampler and path summary statistics."""
from __future__ import annotations

from typing import List, Optional, Protocol, Sequence

import numpy as np
import pandas as pd

from ml.kronos_intraday.contracts import KRONOS_COLUMNS, KronosRawStats


class KronosBatchPredictorPort(Protocol):
    """Protocol for batched Kronos predictors supporting sample_count=1."""

    def predict_batch(
        self,
        df_list: Sequence[pd.DataFrame],
        x_timestamp_list: Sequence[pd.Series],
        y_timestamp_list: Sequence[pd.Series],
        pred_len: int,
        T: float,
        top_p: float,
        sample_count: int,
        verbose: bool = False,
    ) -> Sequence[pd.DataFrame]: ...


def _seed_rngs(seed: int) -> None:
    """Seed NumPy and (if installed) PyTorch RNGs deterministically."""
    np.random.seed(seed % (2**32 - 1))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class ChunkedBatchKronosSampler:
    """
    Wraps KronosPredictor.predict_batch while forcing sample_count=1 on replicated batches
    so every stochastic trajectory is returned un-averaged with shape (B, N, pred_len, 6).
    """

    def __init__(
        self,
        predictor: KronosBatchPredictorPort,
        temperature: float = 1.0,
        top_p: float = 0.9,
        chunk_size: int = 128,
    ) -> None:
        self.predictor = predictor
        self.temperature = temperature
        self.top_p = top_p
        self.chunk_size = max(1, int(chunk_size))

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "NeoQuasar/Kronos-small",
        tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base",
        device: Optional[str] = None,
        max_context: int = 512,
        chunk_size: int = 128,
    ) -> ChunkedBatchKronosSampler:
        import torch
        from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore[import-not-found]

        resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
        model = Kronos.from_pretrained(model_id)
        predictor = KronosPredictor(model, tokenizer, device=resolved_device, max_context=max_context)
        return cls(predictor=predictor, chunk_size=chunk_size)

    def sample_paths_batch(
        self,
        df_list: Sequence[pd.DataFrame],
        x_timestamps: Sequence[pd.Series],
        y_timestamps: Sequence[pd.Series],
        pred_len: int,
        sample_count: int,
        seed: int,
    ) -> np.ndarray:
        if len(x_timestamps) != len(df_list) or len(y_timestamps) != len(df_list):
            raise ValueError(
                "Sequence lengths must match: "
                f"df_list={len(df_list)}, x_timestamps={len(x_timestamps)}, y_timestamps={len(y_timestamps)}"
            )
        if sample_count <= 0:
            raise ValueError(f"sample_count must be positive, got {sample_count}")
        if pred_len <= 0:
            raise ValueError(f"pred_len must be positive, got {pred_len}")

        if not df_list:
            return np.empty((0, sample_count, pred_len, len(KRONOS_COLUMNS)), dtype=np.float32)

        lengths = {len(df) for df in df_list}
        if len(lengths) != 1:
            raise ValueError(f"All input DataFrames in batch must share identical lookback length; got {lengths}")

        _seed_rngs(seed)
        rep_dfs: List[pd.DataFrame] = []
        rep_x_ts: List[pd.Series] = []
        rep_y_ts: List[pd.Series] = []
        for df, x_ts, y_ts in zip(df_list, x_timestamps, y_timestamps):
            for _ in range(sample_count):
                rep_dfs.append(df)
                rep_x_ts.append(x_ts)
                rep_y_ts.append(y_ts)

        collected: List[np.ndarray] = []
        col_list = list(KRONOS_COLUMNS)
        for start in range(0, len(rep_dfs), self.chunk_size):
            end = start + self.chunk_size
            preds = self.predictor.predict_batch(
                df_list=rep_dfs[start:end],
                x_timestamp_list=rep_x_ts[start:end],
                y_timestamp_list=rep_y_ts[start:end],
                pred_len=pred_len,
                T=self.temperature,
                top_p=self.top_p,
                sample_count=1,
                verbose=False,
            )
            for pred_df in preds:
                arr = pred_df[col_list].to_numpy(dtype=np.float32)
                collected.append(arr)

        stacked = np.stack(collected, axis=0)
        return stacked.reshape(len(df_list), sample_count, pred_len, len(KRONOS_COLUMNS))


def summarize_paths(paths: np.ndarray, S0: float, bars_per_year: float) -> KronosRawStats:
    """Computes consensus probabilities, path-extreme quantiles, and implied RV from (N, H, 6) paths."""
    if paths.ndim != 3 or paths.shape[0] == 0 or paths.shape[1] == 0 or paths.shape[2] < 4:
        raise ValueError(f"Expected paths shape (N, H, 6) with N>0 and H>0, got {paths.shape}")
    if S0 <= 0.0:
        raise ValueError(f"S0 must be positive, got {S0}")
    if bars_per_year <= 0.0:
        raise ValueError(f"bars_per_year must be positive, got {bars_per_year}")

    highs = paths[:, :, 1]
    lows = paths[:, :, 2]
    closes = paths[:, :, 3]
    c_end = closes[:, -1]

    prob_up = float(np.mean(c_end > S0))
    prob_down = float(np.mean(c_end < S0))
    median_ret = float((np.median(c_end) - S0) / S0)

    max_high = np.max(highs, axis=1)
    min_low = np.min(lows, axis=1)
    u90 = float(np.percentile(max_high, 90))
    l10 = float(np.percentile(min_low, 10))
    u85 = float(np.percentile(max_high, 85))
    l15 = float(np.percentile(min_low, 15))

    e_up_q90 = max(0.0, (u90 - S0) / S0)
    e_up_q85 = max(0.0, (u85 - S0) / S0)
    e_down_q90 = max(0.0, (S0 - l10) / S0)
    e_down_q85 = max(0.0, (S0 - l15) / S0)

    # Compute per-path annualized RV across consecutive log returns anchored at S0
    anchored = np.concatenate([np.full((paths.shape[0], 1), S0, dtype=np.float64), closes.astype(np.float64)], axis=1)
    safe_prices = np.clip(anchored, 1e-6, None)
    log_rets = np.diff(np.log(safe_prices), axis=1)
    path_rv = np.sqrt(np.mean(log_rets**2, axis=1) * bars_per_year)
    kronos_rv = float(np.median(path_rv))

    iqr = float((np.percentile(c_end, 75) - np.percentile(c_end, 25)) / S0)

    return KronosRawStats(
        prob_up=prob_up,
        prob_down=prob_down,
        L10=l10,
        U90=u90,
        rv=kronos_rv,
        median_return=median_ret,
        e_up_q85=e_up_q85,
        e_up_q90=e_up_q90,
        e_down_q85=e_down_q85,
        e_down_q90=e_down_q90,
        path_dispersion=iqr,
    )
