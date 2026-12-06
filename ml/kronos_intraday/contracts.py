"""Typed domain contracts, frozen segment registries, and Protocol ports for Stage A."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Protocol, Sequence

import numpy as np
import pandas as pd

KRONOS_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "amount")
SCHEMA_VERSION = "2.1"


@dataclass(frozen=True)
class SessionSpec:
    name: str
    segment: str
    lookback: int
    pred_len: int
    k_max_range_atr: float
    exog_seq_len: int
    k_strangle_max_atr: float = 1.25
    ttl_seconds: int = 90
    sample_count: int = 128


@dataclass(frozen=True)
class McxContractSpec:
    symbol: str
    underlying_futures: str
    asset_group: str  # "ENERGY" | "BULLION" | "BASE_METAL"
    kite_qty_per_lot: int
    point_multiplier: float
    default_tick_size: float
    execution_enabled: bool


SESSION_SPECS: Dict[str, SessionSpec] = {
    "NSE": SessionSpec(
        name="NSE",
        segment="NSE",
        lookback=512,
        pred_len=21,
        k_max_range_atr=1.6,
        k_strangle_max_atr=1.25,
        exog_seq_len=28,
    ),
    "MCX_DAY": SessionSpec(
        name="MCX_DAY",
        segment="MCX",
        lookback=512,
        pred_len=28,
        k_max_range_atr=1.4,
        k_strangle_max_atr=1.20,
        exog_seq_len=32,
    ),
    "MCX_EVE": SessionSpec(
        name="MCX_EVE",
        segment="MCX",
        lookback=512,
        pred_len=16,
        k_max_range_atr=1.8,
        k_strangle_max_atr=1.40,
        exog_seq_len=32,
    ),
}


MCX_CONTRACT_SPECS: Dict[str, McxContractSpec] = {
    "CRUDEOILM": McxContractSpec("CRUDEOILM", "CRUDEOIL", "ENERGY", 1, 10.0, 0.05, True),
    "CRUDEOIL": McxContractSpec("CRUDEOIL", "CRUDEOIL", "ENERGY", 1, 100.0, 0.05, True),
    "NATGASMINI": McxContractSpec("NATGASMINI", "NATURALGAS", "ENERGY", 1, 250.0, 0.05, True),
    "NATURALGAS": McxContractSpec("NATURALGAS", "NATURALGAS", "ENERGY", 1, 1250.0, 0.05, True),
    "GOLDM": McxContractSpec("GOLDM", "GOLD", "BULLION", 1, 10.0, 0.50, True),
    "GOLD": McxContractSpec("GOLD", "GOLD", "BULLION", 1, 100.0, 0.50, True),
    "SILVERM": McxContractSpec("SILVERM", "SILVER", "BULLION", 1, 5.0, 0.50, True),
    "SILVER": McxContractSpec("SILVER", "SILVER", "BULLION", 1, 30.0, 0.50, True),
    "COPPER": McxContractSpec("COPPER", "COPPER", "BASE_METAL", 1, 2500.0, 0.05, False),
    "ZINC": McxContractSpec("ZINC", "ZINC", "BASE_METAL", 1, 5000.0, 0.05, False),
}


def _opt_float(data: Dict[str, Any], key: str, default: float = 0.0) -> float:
    raw = data.get(key)
    return float(raw) if raw is not None else default


@dataclass
class RegimeProbs:
    p_bull: float
    p_range: float
    p_bear: float
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.extra)
        out.update({"p_bull": self.p_bull, "p_range": self.p_range, "p_bear": self.p_bear})
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RegimeProbs:
        known = {"p_bull", "p_range", "p_bear"}
        return cls(
            p_bull=_opt_float(data, "p_bull"),
            p_range=_opt_float(data, "p_range"),
            p_bear=_opt_float(data, "p_bear"),
            extra={k: v for k, v in data.items() if k not in known},
        )


@dataclass
class KronosRawStats:
    prob_up: float
    prob_down: float
    L10: float
    U90: float
    rv: float
    median_return: float = 0.0
    e_up_q85: float = 0.0
    e_up_q90: float = 0.0
    e_down_q85: float = 0.0
    e_down_q90: float = 0.0
    path_dispersion: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_feature_vector(self) -> np.ndarray:
        return np.array(
            [
                self.prob_up,
                self.prob_down,
                self.median_return,
                self.e_up_q85,
                self.e_up_q90,
                self.e_down_q85,
                self.e_down_q90,
                self.rv,
                self.path_dispersion,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.extra)
        out.update(
            {
                "prob_up": self.prob_up,
                "prob_down": self.prob_down,
                "L10": self.L10,
                "U90": self.U90,
                "rv": self.rv,
                "median_return": self.median_return,
                "e_up_q85": self.e_up_q85,
                "e_up_q90": self.e_up_q90,
                "e_down_q85": self.e_down_q85,
                "e_down_q90": self.e_down_q90,
                "path_dispersion": self.path_dispersion,
            }
        )
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> KronosRawStats:
        known = {
            "prob_up",
            "prob_down",
            "L10",
            "U90",
            "rv",
            "median_return",
            "e_up_q85",
            "e_up_q90",
            "e_down_q85",
            "e_down_q90",
            "path_dispersion",
        }
        return cls(
            prob_up=_opt_float(data, "prob_up"),
            prob_down=_opt_float(data, "prob_down"),
            L10=_opt_float(data, "L10"),
            U90=_opt_float(data, "U90"),
            rv=_opt_float(data, "rv"),
            median_return=_opt_float(data, "median_return"),
            e_up_q85=_opt_float(data, "e_up_q85"),
            e_up_q90=_opt_float(data, "e_up_q90"),
            e_down_q85=_opt_float(data, "e_down_q85"),
            e_down_q90=_opt_float(data, "e_down_q90"),
            path_dispersion=_opt_float(data, "path_dispersion"),
            extra={k: v for k, v in data.items() if k not in known},
        )


@dataclass
class ForecastRecord:
    symbol: str
    segment: str
    underlying_contract: str
    execution_enabled: bool
    S0: float
    ref_anchor_type: str
    ref_anchor: float
    probabilities: RegimeProbs
    median_close: float
    L10_cal: float
    U90_cal: float
    predicted_rv: float
    kronos_raw: KronosRawStats
    atr14_daily: float
    range_to_atr: float
    regime: str
    trade_eligible: bool
    block_reasons: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.extra)
        out.update(
            {
                "symbol": self.symbol,
                "segment": self.segment,
                "underlying_contract": self.underlying_contract,
                "execution_enabled": self.execution_enabled,
                "S0": self.S0,
                "ref_anchor_type": self.ref_anchor_type,
                "ref_anchor": self.ref_anchor,
                "probabilities": self.probabilities.to_dict(),
                "median_close": self.median_close,
                "L10_cal": self.L10_cal,
                "U90_cal": self.U90_cal,
                "predicted_rv": self.predicted_rv,
                "kronos_raw": self.kronos_raw.to_dict(),
                "atr14_daily": self.atr14_daily,
                "range_to_atr": self.range_to_atr,
                "regime": self.regime,
                "trade_eligible": self.trade_eligible,
                "block_reasons": list(self.block_reasons),
            }
        )
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ForecastRecord:
        known = {
            "symbol",
            "segment",
            "underlying_contract",
            "execution_enabled",
            "S0",
            "ref_anchor_type",
            "ref_anchor",
            "probabilities",
            "median_close",
            "L10_cal",
            "U90_cal",
            "predicted_rv",
            "kronos_raw",
            "atr14_daily",
            "range_to_atr",
            "regime",
            "trade_eligible",
            "block_reasons",
        }
        return cls(
            symbol=str(data["symbol"]),
            segment=str(data["segment"]),
            underlying_contract=str(data["underlying_contract"]),
            execution_enabled=bool(data.get("execution_enabled", False)),
            S0=_opt_float(data, "S0"),
            ref_anchor_type=str(data.get("ref_anchor_type", "VWAP")),
            ref_anchor=_opt_float(data, "ref_anchor"),
            probabilities=RegimeProbs.from_dict(dict(data.get("probabilities") or {})),
            median_close=_opt_float(data, "median_close"),
            L10_cal=_opt_float(data, "L10_cal"),
            U90_cal=_opt_float(data, "U90_cal"),
            predicted_rv=_opt_float(data, "predicted_rv"),
            kronos_raw=KronosRawStats.from_dict(dict(data.get("kronos_raw") or {})),
            atr14_daily=_opt_float(data, "atr14_daily"),
            range_to_atr=_opt_float(data, "range_to_atr"),
            regime=str(data.get("regime", "NEUTRAL")),
            trade_eligible=bool(data.get("trade_eligible", False)),
            block_reasons=[str(r) for r in (data.get("block_reasons") or [])],
            extra={k: v for k, v in data.items() if k not in known},
        )


@dataclass
class ForecastSnapshot:
    schema_version: str
    session: str
    generated_at_ist: str
    ttl_seconds: int
    active_model: str
    model_health: str
    model_checkpoint: str
    sample_count: int
    pred_len: int
    seed: int
    forecasts: List[ForecastRecord] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.extra)
        out.update(
            {
                "schema_version": self.schema_version,
                "session": self.session,
                "generated_at_ist": self.generated_at_ist,
                "ttl_seconds": self.ttl_seconds,
                "active_model": self.active_model,
                "model_health": self.model_health,
                "model_checkpoint": self.model_checkpoint,
                "sample_count": self.sample_count,
                "pred_len": self.pred_len,
                "seed": self.seed,
                "forecasts": [f.to_dict() for f in self.forecasts],
            }
        )
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ForecastSnapshot:
        known = {
            "schema_version",
            "session",
            "generated_at_ist",
            "ttl_seconds",
            "active_model",
            "model_health",
            "model_checkpoint",
            "sample_count",
            "pred_len",
            "seed",
            "forecasts",
        }
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            session=str(data["session"]),
            generated_at_ist=str(data["generated_at_ist"]),
            ttl_seconds=int(data.get("ttl_seconds", 90)),
            active_model=str(data.get("active_model", "kronos_only")),
            model_health=str(data.get("model_health", "OK")),
            model_checkpoint=str(data.get("model_checkpoint", "")),
            sample_count=int(data.get("sample_count", 128)),
            pred_len=int(data.get("pred_len", 21)),
            seed=int(data.get("seed", 0)),
            forecasts=[ForecastRecord.from_dict(item) for item in (data.get("forecasts") or [])],
            extra={k: v for k, v in data.items() if k not in known},
        )


@dataclass(frozen=True)
class FusionPrediction:
    e_up_q85: float
    e_up_q90: float
    e_down_q85: float
    e_down_q90: float
    predicted_rv: float
    probs: RegimeProbs


class HistoricalDataPort(Protocol):
    def fetch_candles(
        self,
        instrument_token: int,
        from_dt: datetime,
        to_dt: datetime,
        interval: str,
    ) -> List[Dict[str, Any]]: ...


class TrajectorySamplerPort(Protocol):
    def sample_paths_batch(
        self,
        df_list: Sequence[pd.DataFrame],
        x_timestamps: Sequence[pd.Series],
        y_timestamps: Sequence[pd.Series],
        pred_len: int,
        sample_count: int,
        seed: int,
    ) -> np.ndarray:
        """Returns float32 array of shape (batch, sample_count, pred_len, 6)."""
        ...


class FusionModelPort(Protocol):
    name: str

    def predict_batch(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> List[FusionPrediction]: ...


class NotifierPort(Protocol):
    def send_message(self, message: str) -> bool: ...
