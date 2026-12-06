import sys

import numpy as np
import pandas as pd
import pytest

from ml.kronos_intraday.contracts import TrajectorySamplerPort
from ml.kronos_intraday.kronos_engine import ChunkedBatchKronosSampler, summarize_paths


class _FakePredictor:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def predict_batch(
        self,
        df_list,
        x_timestamp_list,
        y_timestamp_list,
        pred_len,
        T,
        top_p,
        sample_count,
        verbose=False,
    ):
        assert sample_count == 1  # critical: never average internally
        self.calls.append(len(df_list))
        out = []
        for idx, df in enumerate(df_list):
            base = float(df["close"].iloc[-1])
            step = (idx % 5) - 2.0
            vals = base + step * np.arange(1, pred_len + 1)
            out.append(
                pd.DataFrame(
                    {
                        "open": vals,
                        "high": vals + 5.0,
                        "low": vals - 5.0,
                        "close": vals,
                        "volume": np.zeros(pred_len),
                        "amount": np.zeros(pred_len),
                    }
                )
            )
        return out


def _sample_df(close_val: float, rows: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [close_val] * rows,
            "high": [close_val + 1.0] * rows,
            "low": [close_val - 1.0] * rows,
            "close": [close_val] * rows,
            "volume": [0.0] * rows,
            "amount": [0.0] * rows,
        }
    )


def test_chunked_sampler_returns_unaveraged_tensor_shape():
    fake = _FakePredictor()
    sampler = ChunkedBatchKronosSampler(predictor=fake, chunk_size=16)
    df1 = _sample_df(100.0)
    df2 = _sample_df(200.0)
    ts = pd.Series(pd.date_range("2026-12-05 09:45", periods=1, freq="15min"))
    y_ts = pd.Series(pd.date_range("2026-12-05 10:00", periods=4, freq="15min"))

    paths = sampler.sample_paths_batch([df1, df2], [ts, ts], [y_ts, y_ts], pred_len=4, sample_count=10, seed=42)
    assert paths.shape == (2, 10, 4, 6)
    assert paths.dtype == np.float32
    assert fake.calls == [16, 4]
    assert sum(fake.calls) == 20
    # Verify individual trajectories were preserved (non-zero variance across sample axis)
    assert np.std(paths[0, :, -1, 3]) > 0.0
    # Verify symbols were not mixed when reshaped
    assert np.all(paths[1, :, 0, 3] > 150.0)


def test_chunked_sampler_empty_batch_and_validation():
    fake = _FakePredictor()
    sampler: TrajectorySamplerPort = ChunkedBatchKronosSampler(predictor=fake, chunk_size=8)
    empty = sampler.sample_paths_batch([], [], [], pred_len=4, sample_count=10, seed=1)
    assert empty.shape == (0, 10, 4, 6)
    assert empty.dtype == np.float32
    assert fake.calls == []

    ts1 = pd.Series(pd.date_range("2026-12-05 09:45", periods=1, freq="15min"))
    ts2 = pd.Series(pd.date_range("2026-12-05 09:45", periods=2, freq="15min"))
    y_ts = pd.Series(pd.date_range("2026-12-05 10:00", periods=4, freq="15min"))

    with pytest.raises(ValueError, match="lookback length"):
        sampler.sample_paths_batch([_sample_df(100.0, 1), _sample_df(200.0, 2)], [ts1, ts2], [y_ts, y_ts], 4, 2, 1)

    with pytest.raises(ValueError, match="Sequence lengths"):
        sampler.sample_paths_batch([_sample_df(100.0, 1)], [ts1, ts1], [y_ts], 4, 2, 1)

    with pytest.raises(ValueError, match="sample_count"):
        sampler.sample_paths_batch([_sample_df(100.0, 1)], [ts1], [y_ts], 4, 0, 1)

    with pytest.raises(ValueError, match="pred_len"):
        sampler.sample_paths_batch([_sample_df(100.0, 1)], [ts1], [y_ts], 0, 2, 1)


def test_torch_is_not_imported_at_module_import_time():
    assert "ml.kronos_intraday.kronos_engine" in sys.modules
    # Importing kronos_engine in a clean process should not require torch.
    # Verify torch is not imported by _FakePredictor execution if not present in sys.modules,
    # or check module source has no top-level torch import.
    import inspect
    from ml.kronos_intraday import kronos_engine

    top_level_lines = [
        line.strip()
        for line in inspect.getsource(kronos_engine).splitlines()
        if line and not line.startswith((" ", "\t"))
    ]
    assert not any("torch" in line for line in top_level_lines)


def test_summarize_paths_computes_exact_quantiles_and_consensus():
    # 10 paths, pred_len=2, S0=100.0: 8 bullish (+5..+12), 2 bearish (-10, -5)
    paths = np.zeros((10, 2, 6), dtype=np.float32)
    ends = np.array([-10, -5, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.float32) + 100.0
    for k, c_end in enumerate(ends):
        paths[k, :, 0] = 100.0
        paths[k, :, 1] = c_end + 2.0  # high
        paths[k, :, 2] = c_end - 2.0  # low
        paths[k, 0, 3] = 100.0
        paths[k, 1, 3] = c_end

    stats = summarize_paths(paths, S0=100.0, bars_per_year=252.0 * 25.0)
    assert stats.prob_up == pytest.approx(0.8)
    assert stats.prob_down == pytest.approx(0.2)
    assert stats.L10 == pytest.approx(float(np.percentile(ends - 2.0, 10)))
    assert stats.U90 == pytest.approx(float(np.percentile(ends + 2.0, 90)))
    assert stats.rv > 0.0

    vec = stats.to_feature_vector()
    assert vec.shape == (9,)
    assert vec.dtype == np.float32
    expected_vec = np.array(
        [
            stats.prob_up,
            stats.prob_down,
            stats.median_return,
            stats.e_up_q85,
            stats.e_up_q90,
            stats.e_down_q85,
            stats.e_down_q90,
            stats.rv,
            stats.path_dispersion,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(vec, expected_vec)
    assert stats.median_return == pytest.approx((np.median(ends) - 100.0) / 100.0)
    assert stats.path_dispersion == pytest.approx((np.percentile(ends, 75) - np.percentile(ends, 25)) / 100.0)


def test_summarize_paths_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="Expected paths shape"):
        summarize_paths(np.zeros((4, 6), dtype=np.float32), S0=100.0, bars_per_year=252.0 * 25.0)

    with pytest.raises(ValueError, match="Expected paths shape"):
        summarize_paths(np.zeros((0, 2, 6), dtype=np.float32), S0=100.0, bars_per_year=252.0 * 25.0)

    with pytest.raises(ValueError, match="S0 must be positive"):
        summarize_paths(np.ones((2, 2, 6), dtype=np.float32), S0=0.0, bars_per_year=252.0 * 25.0)

    with pytest.raises(ValueError, match="bars_per_year must be positive"):
        summarize_paths(np.ones((2, 2, 6), dtype=np.float32), S0=100.0, bars_per_year=0.0)
