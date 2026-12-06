"""Stage 1->2->3 forecast orchestration, gating, and atomic snapshot emission."""
from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ml.kronos_intraday.conformal import RollingConformalCalibrator
from ml.kronos_intraday.contracts import (
    SCHEMA_VERSION,
    SESSION_SPECS,
    ForecastRecord,
    ForecastSnapshot,
    FusionModelPort,
    FusionPrediction,
    KronosRawStats,
    SessionSpec,
    TrajectorySamplerPort,
)
from ml.kronos_intraday.data_builder import PreparedSeries
from ml.kronos_intraday.exog_features import ExogBundle
from ml.kronos_intraday.kronos_engine import summarize_paths
from ml.kronos_intraday.persistence import write_json_atomic
from ml.kronos_intraday.session_clock import (
    evaluate_session_blackout,
    resolve_session_window,
)
from ml.kronos_intraday.universe_loader import UniverseInstrument

SESSION_IDS: Dict[str, int] = {"NSE": 1, "MCX_DAY": 2, "MCX_EVE": 3}
_BARS_PER_DAY: Dict[str, float] = {"NSE": 25.0, "MCX": 59.0}
_TRADING_DAYS_PER_YEAR = 252.0
_PROB_THRESHOLD_KRONOS_ONLY = 0.70
_PROB_THRESHOLD_FUSION = 0.65
_STRANGLE_MAX_DIR_PROB = 0.55
_STRANGLE_MIN_RANGE_PROB = 0.45


def _get_session_spec(session: str) -> Tuple[str, SessionSpec]:
    sess_key = session.upper()
    if sess_key not in SESSION_SPECS:
        raise ValueError(f"Unknown session: {session}")
    return sess_key, SESSION_SPECS[sess_key]


def _classify_regime(
    range_to_atr: float,
    k_max_range_atr: float,
    k_strangle_max_atr: float,
    p_bull: float,
    p_range: float,
    p_bear: float,
    prob_threshold: float,
    active_model: str,
    s0: float,
    ref_anchor: float,
) -> Tuple[str, List[str]]:
    if range_to_atr > k_max_range_atr:
        reason = f"RANGE_TO_ATR:{range_to_atr:.2f}>{k_max_range_atr:.2f}"
        return "NO_TRADE_HIGH_VOL", [reason]
    if p_bull >= prob_threshold and s0 > ref_anchor:
        return "BULLISH", []
    if p_bear >= prob_threshold and s0 < ref_anchor:
        return "BEARISH", []

    # Strangle-safe NEUTRAL requires balanced direction, tight ATR envelope,
    # and strong range confidence for 3-class fusion models.
    needs_range_prob = active_model in ("kronos_exog_lstm", "kronos_lgbm")
    range_ok = (not needs_range_prob) or (p_range >= _STRANGLE_MIN_RANGE_PROB)
    if (
        range_to_atr <= k_strangle_max_atr
        and max(p_bull, p_bear) < _STRANGLE_MAX_DIR_PROB
        and range_ok
    ):
        return "NEUTRAL", []

    if range_to_atr > k_strangle_max_atr:
        return "NO_TRADE", [f"RANGE_WIDE_FOR_STRANGLE:{range_to_atr:.2f}>{k_strangle_max_atr:.2f}"]
    return "NO_TRADE", ["UNCLEAR_DIRECTION_OR_ANCHOR"]


def classify_and_build_record(
    inst: UniverseInstrument,
    prep: PreparedSeries,
    raw: KronosRawStats,
    fused: FusionPrediction,
    calibrator: RollingConformalCalibrator,
    session: str,
    active_model: str,
    blackout_reasons: Sequence[str],
) -> ForecastRecord:
    """Applies calibration, dimensionless ATR veto, and TWAP/VWAP directional gates."""
    _, spec = _get_session_spec(session)
    if not math.isfinite(prep.atr14_daily):
        raise ValueError(
            f"atr14_daily must be finite for {inst.symbol}, got {prep.atr14_daily}"
        )

    l10_cal, u90_cal = calibrator.apply(prep.S0, fused.e_up_q90, fused.e_down_q90)
    range_to_atr = (u90_cal - l10_cal) / max(prep.atr14_daily, 1e-6)

    prob_threshold = (
        _PROB_THRESHOLD_KRONOS_ONLY
        if active_model == "kronos_only"
        else _PROB_THRESHOLD_FUSION
    )
    regime, atr_blocks = _classify_regime(
        range_to_atr=range_to_atr,
        k_max_range_atr=spec.k_max_range_atr,
        k_strangle_max_atr=spec.k_strangle_max_atr,
        p_bull=fused.probs.p_bull,
        p_range=fused.probs.p_range,
        p_bear=fused.probs.p_bear,
        prob_threshold=prob_threshold,
        active_model=active_model,
        s0=prep.S0,
        ref_anchor=prep.ref_anchor,
    )
    block_reasons = list(inst.excluded_reasons) + list(blackout_reasons) + atr_blocks

    trade_eligible = bool(
        inst.execution_enabled
        and regime in ("BULLISH", "BEARISH", "NEUTRAL")
        and not block_reasons
    )
    median_close = prep.S0 * (1.0 + raw.median_return)

    return ForecastRecord(
        symbol=inst.symbol,
        segment=inst.segment,
        underlying_contract=inst.underlying_contract,
        execution_enabled=inst.execution_enabled,
        S0=round(prep.S0, 4),
        ref_anchor_type=prep.ref_anchor_type,
        ref_anchor=round(prep.ref_anchor, 4),
        probabilities=fused.probs,
        median_close=round(median_close, 4),
        L10_cal=round(l10_cal, 4),
        U90_cal=round(u90_cal, 4),
        predicted_rv=round(fused.predicted_rv, 4),
        kronos_raw=raw,
        atr14_daily=round(prep.atr14_daily, 4),
        range_to_atr=round(range_to_atr, 4),
        regime=regime,
        trade_eligible=trade_eligible,
        block_reasons=block_reasons,
    )


def run_forecast_pipeline(
    session: str,
    trade_date: date,
    now_ist: datetime,
    instruments: Sequence[UniverseInstrument],
    prepared_map: Mapping[str, PreparedSeries],
    exog_map: Mapping[str, ExogBundle],
    sampler: TrajectorySamplerPort,
    fusion_model: FusionModelPort,
    calibrator: RollingConformalCalibrator,
    output_path: Path,
    model_checkpoint: str,
    sample_count: Optional[int] = None,
    extra_macro_events: Sequence[Mapping[str, Any]] = (),
) -> ForecastSnapshot:
    """Runs Stage 1->2->3 for one session and atomically writes ForecastSnapshot."""
    sess_key, spec = _get_session_spec(session)
    window = resolve_session_window(sess_key, trade_date)
    n_samples = int(spec.sample_count if sample_count is None else sample_count)
    if n_samples <= 0:
        raise ValueError(f"sample_count must be positive, got {n_samples}")

    seed = int(trade_date.strftime("%Y%m%d")) * 10 + SESSION_IDS[sess_key]
    bars_per_year = _TRADING_DAYS_PER_YEAR * _BARS_PER_DAY[spec.segment]

    active_insts = [
        inst
        for inst in instruments
        if inst.symbol in prepared_map and inst.symbol in exog_map
    ]
    records: List[ForecastRecord] = []

    if active_insts:
        df_list = [prepared_map[i.symbol].x_df for i in active_insts]
        x_ts_list = [prepared_map[i.symbol].x_timestamp for i in active_insts]
        y_ts_list = [window.expected_y_timestamps for _ in active_insts]

        paths_batch = sampler.sample_paths_batch(
            df_list=df_list,
            x_timestamps=x_ts_list,
            y_timestamps=y_ts_list,
            pred_len=window.pred_len,
            sample_count=n_samples,
            seed=seed,
        )
        if paths_batch.shape[0] != len(active_insts):
            raise ValueError(
                "Sampler batch mismatch: "
                f"expected {len(active_insts)}, got {paths_batch.shape[0]}"
            )

        raw_list: List[KronosRawStats] = [
            summarize_paths(
                paths_batch[idx], prepared_map[inst.symbol].S0, bars_per_year
            )
            for idx, inst in enumerate(active_insts)
        ]

        k_vecs = np.stack([r.to_feature_vector() for r in raw_list], axis=0)
        exog_seqs = np.stack(
            [exog_map[i.symbol].seq_tensor for i in active_insts], axis=0
        )
        static_feats = np.stack(
            [exog_map[i.symbol].static_vec for i in active_insts], axis=0
        )
        fused_list = fusion_model.predict_batch(k_vecs, exog_seqs, static_feats)
        if len(fused_list) != len(active_insts):
            raise ValueError(
                "Fusion batch mismatch: "
                f"expected {len(active_insts)}, got {len(fused_list)}"
            )

        for inst, raw, fused in zip(active_insts, raw_list, fused_list, strict=True):
            blackouts = evaluate_session_blackout(
                sess_key, inst.symbol, trade_date, now_ist, extra_macro_events
            )
            records.append(
                classify_and_build_record(
                    inst=inst,
                    prep=prepared_map[inst.symbol],
                    raw=raw,
                    fused=fused,
                    calibrator=calibrator,
                    session=sess_key,
                    active_model=fusion_model.name,
                    blackout_reasons=blackouts,
                )
            )

    snapshot = ForecastSnapshot(
        schema_version=SCHEMA_VERSION,
        session=sess_key,
        generated_at_ist=now_ist.isoformat(),
        ttl_seconds=spec.ttl_seconds,
        active_model=fusion_model.name,
        model_health="OK" if records else "DEGRADED",
        model_checkpoint=model_checkpoint,
        sample_count=n_samples,
        pred_len=window.pred_len,
        seed=seed,
        forecasts=records,
    )
    write_json_atomic(output_path, snapshot.to_dict())
    return snapshot
