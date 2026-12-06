"""Tests for Stage A signal aggregator, pure HTML formatter, and PREDICT_ONLY CLI."""
from __future__ import annotations

import ast
import logging
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import scripts.run_kronos_forecast as kronos_cli
from ml.kronos_intraday.baseline_har import KronosPassthroughModel
from ml.kronos_intraday.conformal import RollingConformalCalibrator
from ml.kronos_intraday.contracts import (
    ForecastRecord,
    ForecastSnapshot,
    FusionPrediction,
    KronosRawStats,
    RegimeProbs,
)
from ml.kronos_intraday.data_builder import PreparedSeries
from ml.kronos_intraday.exog_features import ExogBundle
from ml.kronos_intraday.formatter import (
    format_forecast_telegram_chunks,
    format_forecast_telegram_html,
)
from ml.kronos_intraday.persistence import read_json_safe
from ml.kronos_intraday.signal_aggregator import (
    classify_and_build_record,
    run_forecast_pipeline,
)
from ml.kronos_intraday.universe_loader import UniverseInstrument

IST = ZoneInfo("Asia/Kolkata")
_REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubSampler:
    def __init__(self, bullish: bool = True, wide_vol: bool = False) -> None:
        self.bullish = bullish
        self.wide_vol = wide_vol
        self.calls = 0

    def sample_paths_batch(
        self, df_list, x_timestamps, y_timestamps, pred_len, sample_count, seed
    ) -> np.ndarray:
        self.calls += 1
        b = len(df_list)
        out = np.zeros((b, sample_count, pred_len, 6), dtype=np.float32)
        for i, df in enumerate(df_list):
            s0 = float(df["close"].iloc[-1])
            drift = 40.0 if self.bullish else -40.0
            span = 400.0 if self.wide_vol else 60.0
            out[i, :, :, 0] = s0
            out[i, :, :, 1] = s0 + span
            out[i, :, :, 2] = s0 - span
            out[i, :, :, 3] = s0 + drift
        return out


def _prepared(symbol: str, s0: float, anchor: float, atr: float) -> PreparedSeries:
    df = pd.DataFrame(
        {
            "open": [s0],
            "high": [s0 + 1],
            "low": [s0 - 1],
            "close": [s0],
            "volume": [0.0],
            "amount": [0.0],
        }
    )
    ts = pd.Series([datetime(2026, 12, 7, 9, 45)])
    return PreparedSeries(
        symbol,
        df,
        ts,
        s0,
        "TWAP" if symbol == "NIFTY 50" else "VWAP",
        anchor,
        atr,
        0,
    )


def _raw_stats(s0: float = 1000.0, median_return: float = 0.01) -> KronosRawStats:
    return KronosRawStats(
        prob_up=0.75,
        prob_down=0.10,
        L10=s0 * 0.99,
        U90=s0 * 1.01,
        rv=0.18,
        median_return=median_return,
    )


def test_pipeline_writes_atomic_json_and_enforces_dimensionless_atr_veto(
    tmp_path: Path,
) -> None:
    inst = UniverseInstrument("NIFTY 50", "NSE", "NSE:NIFTY 50", 256265, "INDEX", True)
    prep = _prepared("NIFTY 50", s0=24000.0, anchor=23950.0, atr=180.0)
    exog = ExogBundle(
        seq_tensor=np.zeros((28, 5), dtype=np.float32),
        static_vec=np.zeros(7, dtype=np.float32),
    )
    out_file = tmp_path / "kronos_forecast_nse.json"

    # Normal vol: range = 120, ATR = 180 -> ratio = 0.67 <= 1.6 -> BULLISH eligible
    snap = run_forecast_pipeline(
        session="NSE",
        trade_date=date(2026, 12, 7),
        now_ist=datetime(2026, 12, 7, 10, 0, 5, tzinfo=IST),
        instruments=[inst],
        prepared_map={"NIFTY 50": prep},
        exog_map={"NIFTY 50": exog},
        sampler=_StubSampler(bullish=True, wide_vol=False),
        fusion_model=KronosPassthroughModel(),
        calibrator=RollingConformalCalibrator(),
        output_path=out_file,
        model_checkpoint="kronos-nse-15m",
        sample_count=16,
    )
    assert out_file.exists()
    assert not out_file.with_suffix(".json.tmp").exists()
    assert snap.model_health == "OK"
    assert snap.forecasts[0].regime == "BULLISH"
    assert snap.forecasts[0].trade_eligible is True
    assert snap.forecasts[0].range_to_atr == pytest.approx(120.0 / 180.0, rel=1e-2)
    payload = read_json_safe(out_file)
    assert payload is not None
    assert payload["schema_version"] == "2.1"

    # Wide vol: range = 800, ATR = 180 -> ratio = 4.44 > 1.6 -> NO_TRADE_HIGH_VOL
    snap_wide = run_forecast_pipeline(
        session="NSE",
        trade_date=date(2026, 12, 7),
        now_ist=datetime(2026, 12, 7, 10, 0, 5, tzinfo=IST),
        instruments=[inst],
        prepared_map={"NIFTY 50": prep},
        exog_map={"NIFTY 50": exog},
        sampler=_StubSampler(bullish=True, wide_vol=True),
        fusion_model=KronosPassthroughModel(),
        calibrator=RollingConformalCalibrator(),
        output_path=out_file,
        model_checkpoint="kronos-nse-15m",
        sample_count=16,
    )
    assert snap_wide.forecasts[0].regime == "NO_TRADE_HIGH_VOL"
    assert snap_wide.forecasts[0].trade_eligible is False
    blocks = snap_wide.forecasts[0].block_reasons
    assert any(r.startswith("RANGE_TO_ATR:") for r in blocks)

    html_msg = format_forecast_telegram_html(snap)
    assert "NIFTY 50" in html_msg
    assert "BULLISH" in html_msg


def test_classify_gating_twap_vwap_thresholds_exclusions_and_zero_atr() -> None:
    cal = RollingConformalCalibrator()
    inst = UniverseInstrument("RELIANCE", "NSE", "NSE:RELIANCE", 738561, "ENERGY", True)
    raw = _raw_stats(s0=1200.0, median_return=-0.01)

    # Bearish eligible: p_bear >= 0.70 and S0 < VWAP
    bear_fused = FusionPrediction(
        e_up_q85=0.004,
        e_up_q90=0.005,
        e_down_q85=0.004,
        e_down_q90=0.005,
        predicted_rv=0.20,
        probs=RegimeProbs(p_bull=0.10, p_range=0.15, p_bear=0.75),
    )
    bear_rec = classify_and_build_record(
        inst=inst,
        prep=_prepared("RELIANCE", s0=1200.0, anchor=1210.0, atr=30.0),
        raw=raw,
        fused=bear_fused,
        calibrator=cal,
        session="NSE",
        active_model="kronos_only",
        blackout_reasons=[],
    )
    assert bear_rec.regime == "BEARISH"
    assert bear_rec.trade_eligible is True

    # Anchor mismatch forces NO_TRADE (unclear) even when directional probability is high
    mismatch_rec = classify_and_build_record(
        inst=inst,
        prep=_prepared("RELIANCE", s0=1200.0, anchor=1190.0, atr=30.0),
        raw=raw,
        fused=bear_fused,
        calibrator=cal,
        session="NSE",
        active_model="kronos_only",
        blackout_reasons=[],
    )
    assert mismatch_rec.regime == "NO_TRADE"
    assert mismatch_rec.trade_eligible is False

    # 0.67 is NO_TRADE for kronos_only (0.70), BULLISH for kronos_lgbm (0.65)
    borderline_bull = FusionPrediction(
        e_up_q85=0.004,
        e_up_q90=0.005,
        e_down_q85=0.004,
        e_down_q90=0.005,
        predicted_rv=0.20,
        probs=RegimeProbs(p_bull=0.67, p_range=0.23, p_bear=0.10),
    )
    prep_bull = _prepared("RELIANCE", s0=1220.0, anchor=1210.0, atr=30.0)
    rec_k_only = classify_and_build_record(
        inst=inst,
        prep=prep_bull,
        raw=raw,
        fused=borderline_bull,
        calibrator=cal,
        session="NSE",
        active_model="kronos_only",
        blackout_reasons=[],
    )
    rec_lgbm = classify_and_build_record(
        inst=inst,
        prep=prep_bull,
        raw=raw,
        fused=borderline_bull,
        calibrator=cal,
        session="NSE",
        active_model="kronos_lgbm",
        blackout_reasons=[],
    )
    assert rec_k_only.regime == "NO_TRADE"
    assert rec_k_only.trade_eligible is False
    assert rec_lgbm.regime == "BULLISH"
    assert rec_lgbm.trade_eligible is True

    # Balanced probs + tight ATR -> NEUTRAL (eligible for Strangle); wide ATR -> NO_TRADE
    balanced_fused = FusionPrediction(
        e_up_q85=0.008,
        e_up_q90=0.010,
        e_down_q85=0.008,
        e_down_q90=0.010,
        predicted_rv=0.14,
        probs=RegimeProbs(p_bull=0.35, p_range=0.35, p_bear=0.30),
    )
    strangle_rec = classify_and_build_record(
        inst=inst,
        prep=_prepared("RELIANCE", s0=1000.0, anchor=1000.0, atr=20.0),  # range=20, 1.0x ATR <= 1.25
        raw=raw,
        fused=balanced_fused,
        calibrator=cal,
        session="NSE",
        active_model="baseline_orb_har",
        blackout_reasons=[],
    )
    wide_unclear_rec = classify_and_build_record(
        inst=inst,
        prep=_prepared("RELIANCE", s0=1000.0, anchor=1000.0, atr=14.0),  # range=20, 1.43x ATR > 1.25
        raw=raw,
        fused=balanced_fused,
        calibrator=cal,
        session="NSE",
        active_model="baseline_orb_har",
        blackout_reasons=[],
    )
    assert strangle_rec.regime == "NEUTRAL"
    assert strangle_rec.trade_eligible is True
    assert wide_unclear_rec.regime == "NO_TRADE"
    assert wide_unclear_rec.trade_eligible is False

    # Blackout or execution_enabled=False blocks trade eligibility while keeping regime
    blocked_inst = UniverseInstrument(
        "COPPER",
        "MCX",
        "MCX:COPPER26DECFUT",
        112233,
        "BASE_METAL",
        False,
        excluded_reasons=["BASE_METAL_WATCH_ONLY"],
    )
    blocked_rec = classify_and_build_record(
        inst=blocked_inst,
        prep=_prepared("COPPER", s0=850.0, anchor=845.0, atr=20.0),
        raw=raw,
        fused=borderline_bull,
        calibrator=cal,
        session="MCX_DAY",
        active_model="kronos_lgbm",
        blackout_reasons=["CALENDAR_BLACKOUT:TEST"],
    )
    assert blocked_rec.regime == "BULLISH"
    assert blocked_rec.trade_eligible is False
    assert blocked_rec.block_reasons == [
        "BASE_METAL_WATCH_ONLY",
        "CALENDAR_BLACKOUT:TEST",
    ]

    # Zero ATR uses 1e-6 denominator guard and vetoes as NO_TRADE_HIGH_VOL
    zero_atr_rec = classify_and_build_record(
        inst=inst,
        prep=_prepared("RELIANCE", s0=1220.0, anchor=1210.0, atr=0.0),
        raw=raw,
        fused=borderline_bull,
        calibrator=cal,
        session="NSE",
        active_model="kronos_lgbm",
        blackout_reasons=[],
    )
    assert zero_atr_rec.regime == "NO_TRADE_HIGH_VOL"
    assert zero_atr_rec.trade_eligible is False


def test_pipeline_degraded_snapshot_and_blackout_integration(tmp_path: Path) -> None:
    # Missing from prepared_map -> DEGRADED without invoking sampler
    sampler = _StubSampler()
    out_degraded = tmp_path / "degraded.json"
    inst = UniverseInstrument(
        "CRUDEOILM", "MCX", "MCX:CRUDEOILM26DECFUT", 445566, "ENERGY", True
    )

    degraded = run_forecast_pipeline(
        session="MCX_EVE",
        trade_date=date(2026, 12, 9),  # Wednesday (EIA crude blackout)
        now_ist=datetime(2026, 12, 9, 19, 15, 5, tzinfo=IST),
        instruments=[inst],
        prepared_map={},
        exog_map={},
        sampler=sampler,
        fusion_model=KronosPassthroughModel(),
        calibrator=RollingConformalCalibrator(),
        output_path=out_degraded,
        model_checkpoint="kronos-mcx-15m",
        sample_count=8,
    )
    assert sampler.calls == 0
    assert degraded.model_health == "DEGRADED"
    assert degraded.forecasts == []
    assert read_json_safe(out_degraded) is not None

    # Active MCX_EVE on Wednesday merges EIA_CRUDE_WINDOW blackout
    prep = _prepared("CRUDEOILM", s0=6000.0, anchor=5950.0, atr=120.0)
    exog = ExogBundle(
        seq_tensor=np.zeros((32, 5), dtype=np.float32),
        static_vec=np.zeros(7, dtype=np.float32),
    )
    out_eia = tmp_path / "eia.json"
    snap_eia = run_forecast_pipeline(
        session="MCX_EVE",
        trade_date=date(2026, 12, 9),
        now_ist=datetime(2026, 12, 9, 19, 15, 5, tzinfo=IST),
        instruments=[inst],
        prepared_map={"CRUDEOILM": prep},
        exog_map={"CRUDEOILM": exog},
        sampler=sampler,
        fusion_model=KronosPassthroughModel(),
        calibrator=RollingConformalCalibrator(),
        output_path=out_eia,
        model_checkpoint="kronos-mcx-15m",
        sample_count=8,
    )
    assert sampler.calls == 1
    assert snap_eia.forecasts[0].trade_eligible is False
    assert "EIA_CRUDE_WINDOW" in snap_eia.forecasts[0].block_reasons


def test_formatter_escapes_html_special_characters() -> None:
    rec = ForecastRecord(
        symbol="M&M<EQ>",
        segment="NSE",
        underlying_contract="NSE:M&M",
        execution_enabled=False,
        S0=3000.0,
        ref_anchor_type="VWAP<15m>",
        ref_anchor=2990.0,
        probabilities=RegimeProbs(p_bull=0.8, p_range=0.1, p_bear=0.1),
        median_close=3020.0,
        L10_cal=2970.0,
        U90_cal=3030.0,
        predicted_rv=0.22,
        kronos_raw=_raw_stats(s0=3000.0),
        atr14_daily=60.0,
        range_to_atr=1.0,
        regime="BULL&TEST",
        trade_eligible=False,
    )
    snap = ForecastSnapshot(
        schema_version="2.1",
        session="NSE<1>",
        generated_at_ist="2026-12-07T10:00:05+05:30",
        ttl_seconds=90,
        active_model="model<a&b>",
        model_health="OK&READY",
        model_checkpoint="ckpt",
        sample_count=16,
        pred_len=21,
        seed=1,
        forecasts=[rec],
    )
    msg = format_forecast_telegram_html(snap)
    assert "<b>Kronos Intraday Forecast [NSE&lt;1&gt;]</b>" in msg
    assert "<code>model&lt;a&amp;b&gt;</code>" in msg
    assert "<b>OK&amp;READY</b>" in msg
    assert "<b>M&amp;M&lt;EQ&gt;</b>" in msg
    assert "[BULL&amp;TEST/WATCH]" in msg
    assert "(VWAP&lt;15m&gt;=2990.00)" in msg
    assert "<EQ>" not in msg


def test_cli_check_window_and_dry_run_flags(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    with caplog.at_level(logging.INFO, logger="scripts.run_kronos_forecast"):
        rc_check = kronos_cli.main(["--session", "MCX_EVE", "--check-window"])
        rc_dry = kronos_cli.main(["--session", "MCX_EVE", "--dry-run"])

    assert rc_check == 0
    assert rc_dry == 0
    assert (
        kronos_cli.parse_args(["--session", "NSE", "--check-window"]).check_window
        is True
    )
    assert (
        kronos_cli.parse_args(["--session", "NSE", "--dry-run"]).check_window is True
    )
    assert "Resolved MCX_EVE window" in caplog.text

    called: list[str] = []
    monkeypatch.setattr(
        kronos_cli,
        "load_config",
        lambda: type("_Cfg", (), {"telegram_bot_token": "tok", "telegram_chat_id": "cid"})(),
    )
    monkeypatch.setattr(kronos_cli, "ensure_kite_session", lambda *a, **kw: object())

    def _fake_live(config, kite, notifier=None):  # type: ignore[no-untyped-def]
        _ = (kite, notifier)
        called.append(config.session)
        return type("_Snap", (), {"active_model": "baseline_orb_har", "forecasts": []})()

    monkeypatch.setattr(kronos_cli, "run_live_forecast_session", _fake_live)
    assert kronos_cli.main(["--session", "NSE", "--notify"]) == 0
    assert called == ["NSE"]


def test_stage_a_aggregator_formatter_cli_have_zero_torch_or_lightgbm_imports() -> None:
    targets = [
        _REPO_ROOT / "ml" / "kronos_intraday" / "signal_aggregator.py",
        _REPO_ROOT / "ml" / "kronos_intraday" / "formatter.py",
        _REPO_ROOT / "scripts" / "run_kronos_forecast.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        assert "torch" not in imported_roots, f"Unexpected torch import in {path}"
        assert "lightgbm" not in imported_roots, f"Unexpected lightgbm import in {path}"


def test_format_forecast_telegram_chunks_splits_31_nse_symbols_under_4096() -> None:
    symbols = [f"NSE_SYMBOL_{i:02d}_LONG_NAME" for i in range(1, 32)]
    records = [
        ForecastRecord(
            symbol=sym,
            segment="NSE",
            underlying_contract=f"NSE:{sym}",
            execution_enabled=True,
            S0=1500.25 + idx,
            ref_anchor_type="TWAP" if idx == 0 else "VWAP",
            ref_anchor=1495.10 + idx,
            probabilities=RegimeProbs(p_bull=0.72, p_range=0.18, p_bear=0.10),
            median_close=1510.0 + idx,
            L10_cal=1460.0 + idx,
            U90_cal=1540.0 + idx,
            predicted_rv=0.18,
            kronos_raw=_raw_stats(s0=1500.25 + idx),
            atr14_daily=35.5,
            range_to_atr=1.10,
            regime="BULLISH",
            trade_eligible=True,
        )
        for idx, sym in enumerate(symbols)
    ]
    snap = ForecastSnapshot(
        schema_version="2.1",
        session="NSE",
        generated_at_ist="2026-12-07T10:00:05+05:30",
        ttl_seconds=90,
        active_model="kronos_lgbm",
        model_health="OK",
        model_checkpoint="kronos-nse-15m",
        sample_count=16,
        pred_len=21,
        seed=42,
        forecasts=records,
    )

    chunks = format_forecast_telegram_chunks(snap)
    assert len(chunks) >= 2
    assert all(len(c) <= 4096 for c in chunks)
    assert "<b>Kronos Intraday Forecast [NSE]</b>" in chunks[0]
    joined = "\n".join(chunks)
    for sym in symbols:
        assert f"<b>{sym}</b>" in joined
