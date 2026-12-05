import json
from pathlib import Path
import numpy as np
import pytest

from ml.kronos_intraday.contracts import (
    MCX_CONTRACT_SPECS,
    SESSION_SPECS,
    ForecastRecord,
    ForecastSnapshot,
    KronosRawStats,
    RegimeProbs,
)
from ml.kronos_intraday.persistence import read_json_safe, write_json_atomic


def test_session_and_mcx_registries_match_spec():
    assert SESSION_SPECS["NSE"].lookback == 512
    assert SESSION_SPECS["NSE"].pred_len == 21
    assert SESSION_SPECS["NSE"].k_max_range_atr == pytest.approx(1.6)
    assert SESSION_SPECS["MCX_DAY"].pred_len == 28
    assert SESSION_SPECS["MCX_DAY"].k_max_range_atr == pytest.approx(1.4)
    assert SESSION_SPECS["MCX_EVE"].pred_len == 16
    assert SESSION_SPECS["MCX_EVE"].k_max_range_atr == pytest.approx(1.8)

    assert MCX_CONTRACT_SPECS["CRUDEOILM"].kite_qty_per_lot == 1
    assert MCX_CONTRACT_SPECS["CRUDEOILM"].point_multiplier == 10.0
    assert MCX_CONTRACT_SPECS["GOLDM"].default_tick_size == pytest.approx(0.50)
    assert MCX_CONTRACT_SPECS["GOLDM"].point_multiplier == 10.0
    assert MCX_CONTRACT_SPECS["SILVERM"].point_multiplier == 5.0
    assert MCX_CONTRACT_SPECS["NATGASMINI"].point_multiplier == 250.0
    assert MCX_CONTRACT_SPECS["COPPER"].execution_enabled is False


def test_forecast_snapshot_lossless_roundtrip_preserves_extra_keys():
    raw_payload = {
        "schema_version": "2.1",
        "session": "MCX_EVE",
        "generated_at_ist": "2026-12-05T19:15:18+05:30",
        "ttl_seconds": 90,
        "active_model": "kronos_exog_lstm",
        "model_health": "OK",
        "model_checkpoint": "kronos-mcx-15m-v1",
        "sample_count": 128,
        "pred_len": 16,
        "seed": 202612052,
        "custom_top_field": "keep-me",
        "forecasts": [
            {
                "symbol": "CRUDEOILM",
                "segment": "MCX",
                "underlying_contract": "MCX:CRUDEOIL26DECFUT",
                "execution_enabled": True,
                "S0": 5842.0,
                "ref_anchor_type": "VWAP",
                "ref_anchor": 5818.5,
                "probabilities": {
                    "p_bull": 0.71,
                    "p_range": 0.17,
                    "p_bear": 0.12,
                    "prob_note": "preserved",
                },
                "median_close": 5895.0,
                "L10_cal": 5758.0,
                "U90_cal": 5998.0,
                "predicted_rv": 0.295,
                "kronos_raw": {
                    "prob_up": 0.7656,
                    "prob_down": 0.2266,
                    "L10": 5765.0,
                    "U90": 5990.0,
                    "rv": 0.285,
                    "raw_note": "kept",
                },
                "atr14_daily": 165.0,
                "range_to_atr": 1.45,
                "regime": "BULLISH",
                "trade_eligible": True,
                "block_reasons": [],
                "extra_metric": 42,
            }
        ],
    }
    snap = ForecastSnapshot.from_dict(raw_payload)
    dumped = snap.to_dict()
    assert dumped["custom_top_field"] == "keep-me"
    assert dumped["forecasts"][0]["extra_metric"] == 42
    assert dumped["forecasts"][0]["probabilities"]["p_bull"] == pytest.approx(0.71)
    assert dumped["forecasts"][0]["probabilities"]["prob_note"] == "preserved"
    assert dumped["forecasts"][0]["kronos_raw"]["raw_note"] == "kept"
    assert dumped["forecasts"][0]["L10_cal"] == pytest.approx(5758.0)
    assert isinstance(snap.forecasts[0], ForecastRecord)
    assert isinstance(snap.forecasts[0].probabilities, RegimeProbs)
    assert isinstance(snap.forecasts[0].kronos_raw, KronosRawStats)
    vec = snap.forecasts[0].kronos_raw.to_feature_vector()
    assert vec.dtype == np.float32
    assert vec.shape == (9,)


def test_write_and_read_json_atomic(tmp_path: Path):
    target = tmp_path / "nested" / "forecast.json"
    write_json_atomic(target, {"schema_version": "2.1", "ok": True})
    assert target.exists()
    assert not target.with_suffix(".json.tmp").exists()
    assert read_json_safe(target) == {"schema_version": "2.1", "ok": True}

    assert read_json_safe(tmp_path / "missing.json") is None

    non_dict = tmp_path / "list.json"
    non_dict.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    assert read_json_safe(non_dict) is None

    bad = tmp_path / "corrupt.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert read_json_safe(bad) is None
