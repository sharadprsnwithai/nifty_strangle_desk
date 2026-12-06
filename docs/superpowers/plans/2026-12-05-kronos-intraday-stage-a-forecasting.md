# Kronos Hybrid Intraday Forecasting Engine (Stage A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and test the standalone Stage A intraday forecasting pipeline (`ml/kronos_intraday/` + `scripts/run_kronos_forecast.py`) that produces calibrated, conformal-adjusted intraday trajectory forecasts in `PREDICT_ONLY` mode for **NSE (`NIFTY 50` + active F&O `NIFTY200 MOMENTUM 30`)** and **MCX Commodities (`CRUDEOILM`, `NATGASMINI`, `GOLDM`, `SILVERM`, `COPPER`, `ZINC`)**.

**Architecture:** Decoupled 3-stage ML pipeline behind small `typing.Protocol` ports (`HistoricalDataPort`, `TrajectorySamplerPort`, `FusionModelPort`) and lossless `@dataclass` contracts: Stage 1 extracts un-averaged `N=128` Kronos OHLCV trajectories per session (`NSE: pred_len=21`, `MCX_DAY: pred_len=28`, `MCX_EVE: pred_len=16`), Stage 2 fuses point-in-time exogenous features (VIX/skew/gap for NSE; `USD/INR`/DXY/term-spread for MCX) via a pooled 2-layer Exogenous LSTM and a LightGBM tabular challenger benchmarked against a classical `ORB + HAR-RV` baseline, and Stage 3 applies rolling `M=100` conformal calibration before atomically writing `data/kronos_forecast_<session>.json` and sending an escaped HTML Telegram digest. Stage B (`strategy/kronos_intraday_desk/` live/paper option execution, zero PyTorch imports) is intentionally scoped into a separate follow-up plan cleanly decoupled at the JSON contract boundary.

**Tech Stack:** Python `3.12` (`.venv\Scripts\python.exe`), `numpy`, `pandas`, `scipy`, `zoneinfo` (`tzdata`), optional `[ml]` extras (`torch`, `lightgbm`, `shiyu-coder/Kronos`), `pytest`, `ruff`, `mypy`.

**Spec:** [2026-12-05-kronos-intraday-equity-commodity-desk-design.md](file:///d:/code/sharads_intraday_option_selling_desk/docs/superpowers/specs/2026-12-05-kronos-intraday-equity-commodity-desk-design.md)

## Global Constraints

- Python `>=3.10` (workspace venv: `.venv\Scripts\python.exe` running `3.12.13`).
- `torch` and `lightgbm` MUST remain optional imports (guarded under `[project.optional-dependencies] ml`) so Stage B and core non-GPU tests never require PyTorch at import time.
- Every new Python module MUST obey SOLID boundaries: `@dataclass` contracts with lossless `.from_dict()` / `.to_dict()` preserving unknown `extra` keys, `typing.Protocol` ports (zero concrete SDK coupling), isolated atomic `.tmp` + `os.replace` persistence, pure `html.escape` presentation formatting, and narrow internal exception catches.
- Input DataFrame schema for Kronos MUST be exact `['open', 'high', 'low', 'close', 'volume', 'amount']` with `lookback = 512`, `NIFTY 50` spot zero-padded (`volume = 0.0, amount = 0.0`), and equity/MCX `amount` synthesized identically as `((high + low + close) / 3.0) * volume` (× `point_multiplier` for MCX).
- Un-averaged trajectory tensor shape MUST be `(num_symbols, sample_count, pred_len, 6)` with default `sample_count = 128` (never rely on upstream `predict_batch(sample_count=N)` averaging).
- Dimensionless ATR gate: `range_to_atr = (U90_cal - L10_cal) / ATR_14,daily` using strictly prior completed daily bars; `NIFTY 50` uses intraday TWAP, while equities and MCX futures use session VWAP.
- MCX sessions MUST use `ZoneInfo("America/New_York")` for US DST detection: `MCX_DAY` (`10:00:05`, `pred_len=28`, exit `17:00`), `MCX_EVE` DST (`18:30:05`, `pred_len=16`, exit `22:30`), `MCX_EVE` Std (`19:15:05`, `pred_len=16`, exit `23:15`).
- Verification gate after every task: `.venv\Scripts\python.exe -m pytest`, `.venv\Scripts\python.exe -m ruff check ml scripts tests`, and `.venv\Scripts\python.exe -m mypy --explicit-package-bases --ignore-missing-imports ml scripts/run_kronos_forecast.py`.

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml` | Add optional `[project.optional-dependencies] ml` (`torch`, `lightgbm`) and `[tool.mypy]` config |
| `ml/__init__.py`, `ml/kronos_intraday/__init__.py` | Package markers |
| `ml/kronos_intraday/contracts.py` | Frozen registries (`SessionSpec`, `McxContractSpec`), lossless dataclasses (`KronosRawStats`, `RegimeProbs`, `ForecastRecord`, `ForecastSnapshot`), and `Protocol` ports |
| `ml/kronos_intraday/persistence.py` | Atomic JSON read/write (`.tmp` + `os.replace`) and conformal residual history store |
| `ml/kronos_intraday/session_clock.py` | IST/US-DST session window resolver (`NSE`, `MCX_DAY`, `MCX_EVE`), 15m grid generator, EIA/macro blackout evaluator |
| `ml/kronos_intraday/universe_loader.py` | NSE Nifty50 + Momentum30 F&O/ban/earnings filter + MCX active near-month futures & `E-3` option roll resolver |
| `ml/kronos_intraday/data_builder.py` | 512-bar grid alignment, `<= 3` missing-bar ffill, `amount` synthesis, MCX back-adjusted continuous futures roll stitcher, TWAP/VWAP & prior-day ATR14 |
| `ml/kronos_intraday/kronos_engine.py` | Un-averaged `(B, N, pred_len, 6)` trajectory sampler wrapper + chunked `sample_count=1` fallback + raw path statistics extractor |
| `ml/kronos_intraday/exog_features.py` | Strict point-in-time NSE (`seq_len=28`) and MCX (`seq_len=32`) exogenous sequence + tabular lag feature builders |
| `ml/kronos_intraday/baseline_har.py` | Classical `ORB + HAR-RV + IVP` challenger baseline sharing `FusionModelPort` |
| `ml/kronos_intraday/exog_lstm.py` | Pooled 2-layer Exogenous LSTM + Fusion MLP (Pinball, Huber, Cross-Entropy losses; lazy `torch` import) |
| `ml/kronos_intraday/fusion_lgbm.py` | Tabular LightGBM quantile/Huber/multiclass fusion challenger (lazy `lightgbm` import) |
| `ml/kronos_intraday/conformal.py` | Rolling `M=100` conformal residual calibration + purged 4-way walk-forward promotion gate |
| `ml/kronos_intraday/signal_aggregator.py` | End-to-end Stage 1→2→3 orchestration, TWAP/VWAP & `range_to_atr` gates, `ForecastSnapshot` emission |
| `ml/kronos_intraday/formatter.py` | Pure `html.escape` Telegram forecast digest formatter (NSE + MCX tables) |
| `ml/kronos_intraday/finetune_prep.py` | Chronological walk-forward `finetune_csv` exporter for separate NSE & MCX training pools |
| `scripts/run_kronos_forecast.py` | CLI entrypoint for `PREDICT_ONLY` scheduled/manual runs (`--session NSE|MCX_DAY|MCX_EVE`) |

---

### Task 1: Contracts, Registries, Atomic Persistence & Optional ML Extras

**Files:**
- Modify: `pyproject.toml:20-51`
- Create: `ml/__init__.py`
- Create: `ml/kronos_intraday/__init__.py`
- Create: `ml/kronos_intraday/contracts.py`
- Create: `ml/kronos_intraday/persistence.py`
- Test: `tests/test_kronos_contracts.py`

**Interfaces:**
- Consumes: standard library `dataclasses`, `typing`, `json`, `os`, `pathlib`, `datetime`, `numpy`, `pandas`.
- Produces:
  - `SESSION_SPECS: dict[str, SessionSpec]` (`NSE`, `MCX_DAY`, `MCX_EVE`)
  - `MCX_CONTRACT_SPECS: dict[str, McxContractSpec]` (`CRUDEOILM`, `CRUDEOIL`, `NATGASMINI`, `NATURALGAS`, `GOLDM`, `GOLD`, `SILVERM`, `SILVER`, `COPPER`, `ZINC`)
  - `KronosRawStats`, `RegimeProbs`, `ForecastRecord`, `ForecastSnapshot` (all with `.to_dict()` and `.from_dict()` preserving unknown `extra` keys)
  - `HistoricalDataPort`, `TrajectorySamplerPort`, `FusionModelPort`, `NotifierPort` (`typing.Protocol`)
  - `write_json_atomic(path: Path, payload: dict[str, Any]) -> None`
  - `read_json_safe(path: Path) -> Optional[dict[str, Any]]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_contracts.py`:

```python
import json
from pathlib import Path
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
                "probabilities": {"p_bull": 0.71, "p_range": 0.17, "p_bear": 0.12},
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
    assert dumped["forecasts"][0]["L10_cal"] == pytest.approx(5758.0)


def test_write_and_read_json_atomic(tmp_path: Path):
    target = tmp_path / "nested" / "forecast.json"
    write_json_atomic(target, {"schema_version": "2.1", "ok": True})
    assert target.exists()
    assert not target.with_suffix(".json.tmp").exists()
    assert read_json_safe(target) == {"schema_version": "2.1", "ok": True}

    bad = tmp_path / "corrupt.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert read_json_safe(bad) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_contracts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml'`

- [ ] **Step 3: Implement `pyproject.toml` extras/mypy config, `contracts.py`, and `persistence.py`**

Update `pyproject.toml` (add `ml` optional dependencies and `[tool.mypy]`):

```toml
ml = [
    "torch>=2.2.0",
    "lightgbm>=4.3.0",
]
```
and under `[tool.ruff.lint]`:
```toml
[tool.mypy]
explicit_package_bases = true
ignore_missing_imports = true
```

Create `ml/__init__.py` and `ml/kronos_intraday/__init__.py` (empty files).

Create `ml/kronos_intraday/contracts.py`:

```python
"""Typed domain contracts, frozen segment registries, and Protocol ports for Stage A."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, Sequence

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
        exog_seq_len=28,
    ),
    "MCX_DAY": SessionSpec(
        name="MCX_DAY",
        segment="MCX",
        lookback=512,
        pred_len=28,
        k_max_range_atr=1.4,
        exog_seq_len=32,
    ),
    "MCX_EVE": SessionSpec(
        name="MCX_EVE",
        segment="MCX",
        lookback=512,
        pred_len=16,
        k_max_range_atr=1.8,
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
            "prob_up", "prob_down", "L10", "U90", "rv",
            "median_return", "e_up_q85", "e_up_q90",
            "e_down_q85", "e_down_q90", "path_dispersion",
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
            "symbol", "segment", "underlying_contract", "execution_enabled",
            "S0", "ref_anchor_type", "ref_anchor", "probabilities",
            "median_close", "L10_cal", "U90_cal", "predicted_rv",
            "kronos_raw", "atr14_daily", "range_to_atr", "regime",
            "trade_eligible", "block_reasons",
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
            "schema_version", "session", "generated_at_ist", "ttl_seconds",
            "active_model", "model_health", "model_checkpoint",
            "sample_count", "pred_len", "seed", "forecasts",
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
```

Create `ml/kronos_intraday/persistence.py`:

```python
"""Atomic JSON persistence helpers for Stage A forecast snapshots and calibration state."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("ml.kronos_intraday.persistence")


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Writes JSON atomically via sibling temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=False)
    tmp_path.write_text(encoded, encoding="utf-8")
    os.replace(tmp_path, path)


def read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    """Reads a JSON object safely; returns None on missing or corrupt files."""
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return raw
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Failed to read JSON file %s: %s", path, exc)
        return None
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_contracts.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_contracts.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: All 3 tests PASS, `ruff` 0 issues, `mypy` 0 errors.

- [ ] **Step 5: Commit**

```powershell
git add pyproject.toml ml/__init__.py ml/kronos_intraday/__init__.py ml/kronos_intraday/contracts.py ml/kronos_intraday/persistence.py tests/test_kronos_contracts.py
git commit -m "feat(kronos): add Stage A contracts, segment registries, and atomic persistence"
```

---

### Task 2: US DST-Aware Multi-Session Clock & Event Blackout Engine

**Files:**
- Create: `ml/kronos_intraday/session_clock.py`
- Test: `tests/test_kronos_session_clock.py`

**Interfaces:**
- Consumes: `SESSION_SPECS` from `ml.kronos_intraday.contracts`; `event_day_name` from `strategy.event_calendar`; `is_market_open` from `strategy.holidays`.
- Produces:
  - `is_us_dst(d: date) -> bool`
  - `SessionWindow` dataclass (`session`, `trigger_ist`, `square_off_ist`, `pred_len`, `expected_y_timestamps: pd.Series`)
  - `resolve_session_window(session: str, trade_date: date) -> SessionWindow`
  - `evaluate_session_blackout(session: str, symbol: str, trade_date: date, now_ist: datetime, extra_macro_events: Sequence[dict] = ()) -> list[str]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_session_clock.py`:

```python
from datetime import date, datetime, time
from zoneinfo import ZoneInfo
import pytest

from ml.kronos_intraday.session_clock import (
    evaluate_session_blackout,
    is_us_dst,
    resolve_session_window,
)

IST = ZoneInfo("Asia/Kolkata")


def test_us_dst_detection():
    assert is_us_dst(date(2026, 7, 15)) is True
    assert is_us_dst(date(2026, 12, 5)) is False


def test_session_windows_exact_bar_counts_and_timestamps():
    nse = resolve_session_window("NSE", date(2026, 12, 7))
    assert nse.trigger_ist == time(10, 0, 5)
    assert nse.square_off_ist == time(15, 15, 0)
    assert len(nse.expected_y_timestamps) == 21
    assert nse.expected_y_timestamps.iloc[0] == datetime(2026, 12, 7, 10, 0)
    assert nse.expected_y_timestamps.iloc[-1] == datetime(2026, 12, 7, 15, 0)

    mcx_day = resolve_session_window("MCX_DAY", date(2026, 12, 7))
    assert len(mcx_day.expected_y_timestamps) == 28
    assert mcx_day.expected_y_timestamps.iloc[-1] == datetime(2026, 12, 7, 16, 45)
    assert mcx_day.square_off_ist == time(17, 0, 0)

    mcx_eve_dst = resolve_session_window("MCX_EVE", date(2026, 7, 15))
    assert mcx_eve_dst.trigger_ist == time(18, 30, 5)
    assert mcx_eve_dst.square_off_ist == time(22, 30, 0)
    assert len(mcx_eve_dst.expected_y_timestamps) == 16
    assert mcx_eve_dst.expected_y_timestamps.iloc[0] == datetime(2026, 7, 15, 18, 30)
    assert mcx_eve_dst.expected_y_timestamps.iloc[-1] == datetime(2026, 7, 15, 22, 15)

    mcx_eve_std = resolve_session_window("MCX_EVE", date(2026, 12, 7))
    assert mcx_eve_std.trigger_ist == time(19, 15, 5)
    assert mcx_eve_std.square_off_ist == time(23, 15, 0)
    assert len(mcx_eve_std.expected_y_timestamps) == 16
    assert mcx_eve_std.expected_y_timestamps.iloc[0] == datetime(2026, 12, 7, 19, 15)
    assert mcx_eve_std.expected_y_timestamps.iloc[-1] == datetime(2026, 12, 7, 23, 0)


def test_eia_and_rbi_blackout_rules():
    # Wednesday 2026-12-09 (Std time): EIA Crude at 21:00 IST -> blocks CRUDEOILM in MCX_EVE
    wed_eve = datetime(2026, 12, 9, 19, 15, 5, tzinfo=IST)
    crude_blocks = evaluate_session_blackout("MCX_EVE", "CRUDEOILM", date(2026, 12, 9), wed_eve)
    gold_blocks = evaluate_session_blackout("MCX_EVE", "GOLDM", date(2026, 12, 9), wed_eve)
    assert any("EIA_CRUDE" in b for b in crude_blocks)
    assert gold_blocks == []

    # Thursday 2026-12-10: EIA NatGas blocks NATGASMINI
    thu_eve = datetime(2026, 12, 10, 19, 15, 5, tzinfo=IST)
    ng_blocks = evaluate_session_blackout("MCX_EVE", "NATGASMINI", date(2026, 12, 10), thu_eve)
    assert any("EIA_NATGAS" in b for b in ng_blocks)

    # RBI MPC day 2026-12-04 blocks NSE
    rbi_blocks = evaluate_session_blackout("NSE", "NIFTY 50", date(2026, 12, 4), datetime(2026, 12, 4, 10, 0, 5, tzinfo=IST))
    assert any("MACRO_EVENT" in b for b in rbi_blocks)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_session_clock.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ml/kronos_intraday/session_clock.py`**

```python
"""US DST-aware IST session schedules, 15m grids, and macro/EIA blackout checks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Dict, List, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from ml.kronos_intraday.contracts import SESSION_SPECS
from strategy.event_calendar import event_day_name

IST = ZoneInfo("Asia/Kolkata")
US_EASTERN = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class SessionWindow:
    session: str
    trade_date: date
    trigger_ist: time
    square_off_ist: time
    pred_len: int
    expected_y_timestamps: pd.Series


def is_us_dst(d: date) -> bool:
    """Returns True when America/New_York observes Daylight Saving Time on date d."""
    noon_et = datetime(d.year, d.month, d.day, 12, 0, tzinfo=US_EASTERN)
    dst_offset = noon_et.dst()
    return bool(dst_offset and dst_offset > timedelta(0))


def _build_bar_series(trade_date: date, start_t: time, count: int) -> pd.Series:
    start_dt = datetime.combine(trade_date, start_t)
    return pd.Series([start_dt + timedelta(minutes=15 * i) for i in range(count)])


def resolve_session_window(session: str, trade_date: date) -> SessionWindow:
    """Resolves exact trigger time, square-off time, and future y_timestamps for a session."""
    key = session.upper()
    if key not in SESSION_SPECS:
        raise ValueError(f"Unknown session: {session}")
    spec = SESSION_SPECS[key]

    if key == "NSE":
        return SessionWindow(
            session=key,
            trade_date=trade_date,
            trigger_ist=time(10, 0, 5),
            square_off_ist=time(15, 15, 0),
            pred_len=spec.pred_len,
            expected_y_timestamps=_build_bar_series(trade_date, time(10, 0), spec.pred_len),
        )
    if key == "MCX_DAY":
        return SessionWindow(
            session=key,
            trade_date=trade_date,
            trigger_ist=time(10, 0, 5),
            square_off_ist=time(17, 0, 0),
            pred_len=spec.pred_len,
            expected_y_timestamps=_build_bar_series(trade_date, time(10, 0), spec.pred_len),
        )

    # MCX_EVE shifts with US Daylight Saving Time
    if is_us_dst(trade_date):
        return SessionWindow(
            session=key,
            trade_date=trade_date,
            trigger_ist=time(18, 30, 5),
            square_off_ist=time(22, 30, 0),
            pred_len=spec.pred_len,
            expected_y_timestamps=_build_bar_series(trade_date, time(18, 30), spec.pred_len),
        )
    return SessionWindow(
        session=key,
        trade_date=trade_date,
        trigger_ist=time(19, 15, 5),
        square_off_ist=time(23, 15, 0),
        pred_len=spec.pred_len,
        expected_y_timestamps=_build_bar_series(trade_date, time(19, 15), spec.pred_len),
    )


def evaluate_session_blackout(
    session: str,
    symbol: str,
    trade_date: date,
    now_ist: datetime,
    extra_macro_events: Sequence[Dict[str, Any]] = (),
) -> List[str]:
    """Returns non-empty list of blackout reason codes when entries should be blocked."""
    reasons: List[str] = []
    sess = session.upper()
    sym = symbol.upper()

    if sess == "NSE":
        ev = event_day_name(trade_date)
        if ev:
            reasons.append(f"MACRO_EVENT:{ev}")

    if sess == "MCX_EVE":
        weekday = trade_date.weekday()  # Mon=0, Wed=2, Thu=3
        if weekday == 2 and sym in {"CRUDEOIL", "CRUDEOILM"}:
            reasons.append("EIA_CRUDE_WINDOW")
        if weekday == 3 and sym in {"NATURALGAS", "NATGASMINI"}:
            reasons.append("EIA_NATGAS_WINDOW")

    iso_day = trade_date.isoformat()
    for item in extra_macro_events:
        if str(item.get("date")) != iso_day:
            continue
        scope = str(item.get("segment", "ALL")).upper()
        if scope in ("ALL", sess, SESSION_SPECS[sess].segment):
            reasons.append(f"CALENDAR_BLACKOUT:{item.get('name', 'EVENT')}")

    _ = now_ist  # reserved for intraday minute-level release windows
    return reasons
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_session_clock.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_session_clock.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: PASS, 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/session_clock.py tests/test_kronos_session_clock.py
git commit -m "feat(kronos): add US DST-aware session clock and EIA/macro blackout rules"
```

---

### Task 3: NSE & MCX Universe Loader (F&O Ban, Earnings Blackout & MCX Expiry Roll)

**Files:**
- Create: `ml/kronos_intraday/universe_loader.py`
- Test: `tests/test_kronos_universe_loader.py`

**Interfaces:**
- Consumes: `MCX_CONTRACT_SPECS` from `ml.kronos_intraday.contracts`.
- Produces:
  - `UniverseInstrument` dataclass (`symbol`, `segment`, `underlying_contract`, `instrument_token`, `sector_or_group`, `execution_enabled`, `active_option_expiry: Optional[date]`, `excluded_reasons: list[str]`)
  - `parse_nse_ban_csv(csv_text: str) -> set[str]`
  - `filter_nse_universe(momentum_symbols: Sequence[str], nfo_instruments: Sequence[dict], nse_instruments: Sequence[dict], ban_symbols: set[str], earnings_blackout: set[str], sector_map: dict[str, str]) -> list[UniverseInstrument]`
  - `resolve_mcx_universe(mcx_instruments: Sequence[dict], trade_date: date, symbols: Sequence[str] = ...) -> list[UniverseInstrument]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_universe_loader.py`:

```python
from datetime import date
from ml.kronos_intraday.universe_loader import (
    filter_nse_universe,
    parse_nse_ban_csv,
    resolve_mcx_universe,
)


def test_parse_nse_ban_csv():
    csv_text = "Securities in Ban For Trade Date 05-DEC-2026:\n1,SAIL\n2,IDEA\n"
    assert parse_nse_ban_csv(csv_text) == {"SAIL", "IDEA"}


def test_filter_nse_universe_excludes_non_fo_banned_and_earnings():
    nfo = [
        {"name": "TRENT", "instrument_type": "CE", "expiry": date(2026, 12, 29)},
        {"name": "SAIL", "instrument_type": "CE", "expiry": date(2026, 12, 29)},
        {"name": "BSE", "instrument_type": "PE", "expiry": date(2026, 12, 29)},
    ]
    nse = [
        {"tradingsymbol": "NIFTY 50", "instrument_token": 256265},
        {"tradingsymbol": "TRENT", "instrument_token": 101},
        {"tradingsymbol": "SAIL", "instrument_token": 102},
        {"tradingsymbol": "BSE", "instrument_token": 103},
        {"tradingsymbol": "HITACHI", "instrument_token": 104},
    ]
    items = filter_nse_universe(
        momentum_symbols=["TRENT", "SAIL", "BSE", "HITACHI"],
        nfo_instruments=nfo,
        nse_instruments=nse,
        ban_symbols={"SAIL"},
        earnings_blackout={"BSE"},
        sector_map={"TRENT": "RETAIL", "BSE": "FINANCIALS"},
    )
    eligible = [i.symbol for i in items if not i.excluded_reasons]
    assert eligible == ["NIFTY 50", "TRENT"]


def test_resolve_mcx_universe_rolls_option_expiry_at_e_minus_3():
    mcx = [
        {"name": "CRUDEOIL", "tradingsymbol": "CRUDEOIL26DECFUT", "instrument_type": "FUT", "instrument_token": 5001, "expiry": date(2026, 12, 18)},
        {"name": "CRUDEOILM", "tradingsymbol": "CRUDEOILM26DEC6000CE", "instrument_type": "CE", "instrument_token": 5010, "expiry": date(2026, 12, 16)},
        {"name": "CRUDEOILM", "tradingsymbol": "CRUDEOILM27JAN6000CE", "instrument_type": "CE", "instrument_token": 5011, "expiry": date(2027, 1, 15)},
        {"name": "COPPER", "tradingsymbol": "COPPER26DECFUT", "instrument_type": "FUT", "instrument_token": 6001, "expiry": date(2026, 12, 31)},
    ]
    # 2026-12-14 is 2 business days before 2026-12-16 -> must roll to 2027-01-15
    items = resolve_mcx_universe(mcx, trade_date=date(2026, 12, 14), symbols=["CRUDEOILM", "COPPER"])
    by_sym = {i.symbol: i for i in items}
    assert by_sym["CRUDEOILM"].underlying_contract == "MCX:CRUDEOIL26DECFUT"
    assert by_sym["CRUDEOILM"].active_option_expiry == date(2027, 1, 15)
    assert by_sym["CRUDEOILM"].execution_enabled is True
    assert by_sym["COPPER"].execution_enabled is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_universe_loader.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ml/kronos_intraday/universe_loader.py`**

```python
"""NSE F&O Momentum 30 and MCX commodity universe resolution."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from ml.kronos_intraday.contracts import MCX_CONTRACT_SPECS

NIFTY_INDEX_TOKEN = 256265
DEFAULT_MCX_SYMBOLS: tuple[str, ...] = ("CRUDEOILM", "NATGASMINI", "GOLDM", "SILVERM", "COPPER", "ZINC")


@dataclass(frozen=True)
class UniverseInstrument:
    symbol: str
    segment: str
    underlying_contract: str
    instrument_token: int
    sector_or_group: str
    execution_enabled: bool
    active_option_expiry: Optional[date] = None
    excluded_reasons: List[str] = field(default_factory=list)


def _to_date(val: Any) -> Optional[date]:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        try:
            return date.fromisoformat(val[:10])
        except ValueError:
            return None
    return None


def parse_nse_ban_csv(csv_text: str) -> Set[str]:
    """Parses NSE fo_secban.csv body into uppercase banned symbols."""
    banned: Set[str] = set()
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("securities in ban"):
            continue
        parts = [p.strip() for p in line.split(",")]
        sym = parts[1] if len(parts) >= 2 and parts[0].isdigit() else parts[0]
        if sym and sym.isalpha():
            banned.add(sym.upper())
    return banned


def filter_nse_universe(
    momentum_symbols: Sequence[str],
    nfo_instruments: Sequence[Dict[str, Any]],
    nse_instruments: Sequence[Dict[str, Any]],
    ban_symbols: Set[str],
    earnings_blackout: Set[str],
    sector_map: Dict[str, str],
) -> List[UniverseInstrument]:
    """Builds the NSE index + filtered Momentum 30 F&O universe."""
    fo_names = {
        str(i.get("name", "")).upper()
        for i in nfo_instruments
        if str(i.get("instrument_type", "")).upper() in ("CE", "PE")
    }
    nse_token_by_sym = {
        str(i.get("tradingsymbol", "")).upper(): int(i["instrument_token"])
        for i in nse_instruments
        if i.get("instrument_token") is not None
    }
    ban_upper = {s.upper() for s in ban_symbols}
    earn_upper = {s.upper() for s in earnings_blackout}

    universe: List[UniverseInstrument] = [
        UniverseInstrument(
            symbol="NIFTY 50",
            segment="NSE",
            underlying_contract="NSE:NIFTY 50",
            instrument_token=nse_token_by_sym.get("NIFTY 50", NIFTY_INDEX_TOKEN),
            sector_or_group="INDEX",
            execution_enabled=True,
        )
    ]

    for raw_sym in momentum_symbols:
        sym = raw_sym.strip().upper()
        reasons: List[str] = []
        if sym not in fo_names:
            reasons.append("NOT_IN_FO")
        if sym in ban_upper:
            reasons.append("NSE_FO_BAN")
        if sym in earn_upper:
            reasons.append("EARNINGS_OR_CORP_ACTION")
        token = nse_token_by_sym.get(sym, 0)
        if token == 0:
            reasons.append("MISSING_NSE_TOKEN")
        universe.append(
            UniverseInstrument(
                symbol=sym,
                segment="NSE",
                underlying_contract=f"NSE:{sym}",
                instrument_token=token,
                sector_or_group=sector_map.get(sym, "UNKNOWN"),
                execution_enabled=len(reasons) == 0,
                excluded_reasons=reasons,
            )
        )
    return universe


def resolve_mcx_universe(
    mcx_instruments: Sequence[Dict[str, Any]],
    trade_date: date,
    symbols: Sequence[str] = DEFAULT_MCX_SYMBOLS,
) -> List[UniverseInstrument]:
    """Resolves active near-month MCX futures and E-3 rolled option expiries."""
    results: List[UniverseInstrument] = []
    for raw_sym in symbols:
        sym = raw_sym.strip().upper()
        if sym not in MCX_CONTRACT_SPECS:
            raise ValueError(f"Unsupported MCX symbol (missing multiplier spec): {sym}")
        spec = MCX_CONTRACT_SPECS[sym]

        futs = [
            (exp, item)
            for item in mcx_instruments
            if str(item.get("name", "")).upper() == spec.underlying_futures
            and str(item.get("instrument_type", "")).upper() == "FUT"
            and (exp := _to_date(item.get("expiry"))) is not None
            and exp >= trade_date
        ]
        futs.sort(key=lambda pair: pair[0])
        if not futs:
            results.append(
                UniverseInstrument(
                    symbol=sym,
                    segment="MCX",
                    underlying_contract="",
                    instrument_token=0,
                    sector_or_group=spec.asset_group,
                    execution_enabled=False,
                    excluded_reasons=["NO_ACTIVE_FUTURES"],
                )
            )
            continue

        _, active_fut = futs[0]
        opt_expiries = sorted(
            {
                exp
                for item in mcx_instruments
                if str(item.get("name", "")).upper() == sym
                and str(item.get("instrument_type", "")).upper() in ("CE", "PE")
                and (exp := _to_date(item.get("expiry"))) is not None
                and exp >= trade_date
            }
        )
        # Roll off option contracts with <= 3 trading days to expiry to avoid E-2..E-0 devolvement margins
        eligible_expiries = [
            exp for exp in opt_expiries if int(np.busday_count(trade_date, exp)) > 3
        ]
        chosen_opt_exp = eligible_expiries[0] if eligible_expiries else None

        results.append(
            UniverseInstrument(
                symbol=sym,
                segment="MCX",
                underlying_contract=f"MCX:{active_fut['tradingsymbol']}",
                instrument_token=int(active_fut["instrument_token"]),
                sector_or_group=spec.asset_group,
                execution_enabled=bool(spec.execution_enabled and chosen_opt_exp is not None),
                active_option_expiry=chosen_opt_exp,
            )
        )
    return results
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_universe_loader.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_universe_loader.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: PASS, 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/universe_loader.py tests/test_kronos_universe_loader.py
git commit -m "feat(kronos): add NSE F&O ban/earnings filter and MCX E-3 roll universe loader"
```

---

### Task 4: 512-Bar Data Builder, `amount` Synthesis, MCX Continuous Roll Stitcher & Anchors

**Files:**
- Create: `ml/kronos_intraday/data_builder.py`
- Test: `tests/test_kronos_data_builder.py`

**Interfaces:**
- Consumes: `KRONOS_COLUMNS` from `ml.kronos_intraday.contracts`.
- Produces:
  - `PreparedSeries` dataclass (`symbol`, `x_df: pd.DataFrame`, `x_timestamp: pd.Series`, `S0: float`, `ref_anchor_type: str`, `ref_anchor: float`, `atr14_daily: float`, `missing_bars: int`)
  - `stitch_continuous_futures(front_df: pd.DataFrame, prev_df: pd.DataFrame) -> pd.DataFrame` (additive back-adjustment at roll boundary)
  - `build_kronos_frame(candles_df: pd.DataFrame, expected_grid: pd.Series, is_index: bool, point_multiplier: float = 1.0, max_missing_bars: int = 3) -> tuple[pd.DataFrame, int]`
  - `compute_prior_completed_atr14(daily_df: pd.DataFrame, trade_date: date) -> float`
  - `compute_session_anchor(session_bars_df: pd.DataFrame, is_index: bool) -> tuple[str, float]` (`("TWAP", val)` for NIFTY spot; `("VWAP", val)` for volume-bearing instruments)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_data_builder.py`:

```python
from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from ml.kronos_intraday.data_builder import (
    build_kronos_frame,
    compute_prior_completed_atr14,
    compute_session_anchor,
    stitch_continuous_futures,
)


def test_build_kronos_frame_index_zero_pads_and_equity_synthesizes_amount():
    grid = pd.Series([datetime(2026, 12, 5, 9, 15) + timedelta(minutes=15 * i) for i in range(5)])
    df = pd.DataFrame(
        {
            "date": grid,
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [102.0, 103.0, 104.0, 105.0, 106.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [101.0, 102.0, 103.0, 104.0, 105.0],
            "volume": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    idx_out, miss_idx = build_kronos_frame(df, grid, is_index=True)
    assert miss_idx == 0
    assert list(idx_out.columns) == ["open", "high", "low", "close", "volume", "amount"]
    assert (idx_out["volume"] == 0.0).all()
    assert (idx_out["amount"] == 0.0).all()

    eq_out, miss_eq = build_kronos_frame(df, grid, is_index=False, point_multiplier=10.0)
    assert miss_eq == 0
    expected_amt_0 = ((102.0 + 99.0 + 101.0) / 3.0) * 10.0 * 10.0
    assert eq_out["amount"].iloc[0] == pytest.approx(expected_amt_0)


def test_build_kronos_frame_rejects_more_than_three_missing_bars():
    grid = pd.Series([datetime(2026, 12, 5, 9, 15) + timedelta(minutes=15 * i) for i in range(10)])
    sparse = pd.DataFrame(
        {
            "date": grid.iloc[:5],
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "volume": [100.0] * 5,
        }
    )
    with pytest.raises(ValueError, match="DATA_INCOMPLETE"):
        build_kronos_frame(sparse, grid, is_index=False, max_missing_bars=3)


def test_stitch_continuous_futures_eliminates_contango_roll_gap():
    t0 = datetime(2026, 11, 20, 9, 0)
    prev = pd.DataFrame(
        {
            "date": [t0, t0 + timedelta(minutes=15)],
            "open": [5000.0, 5010.0],
            "high": [5020.0, 5030.0],
            "low": [4990.0, 5000.0],
            "close": [5010.0, 5020.0],
            "volume": [100.0, 120.0],
        }
    )
    # Front contract opens at +80 contango shift at the same timestamp
    front = pd.DataFrame(
        {
            "date": [t0 + timedelta(minutes=15), t0 + timedelta(minutes=30)],
            "open": [5090.0, 5100.0],
            "high": [5110.0, 5120.0],
            "low": [5080.0, 5090.0],
            "close": [5100.0, 5110.0],
            "volume": [200.0, 210.0],
        }
    )
    stitched = stitch_continuous_futures(front_df=front, prev_df=prev)
    assert len(stitched) == 3
    # First bar adjusted by +80 so no artificial roll jump exists
    assert stitched["close"].iloc[0] == pytest.approx(5090.0)
    assert stitched["close"].iloc[1] == pytest.approx(5100.0)


def test_session_anchor_uses_twap_for_index_and_vwap_for_stocks():
    bars = pd.DataFrame(
        {
            "high": [102.0, 108.0],
            "low": [98.0, 104.0],
            "close": [100.0, 106.0],
            "volume": [100.0, 300.0],
        }
    )
    t_kind, twap = compute_session_anchor(bars, is_index=True)
    v_kind, vwap = compute_session_anchor(bars, is_index=False)
    assert t_kind == "TWAP"
    assert twap == pytest.approx((100.0 + 106.0) / 2.0)
    assert v_kind == "VWAP"
    assert vwap == pytest.approx((100.0 * 100.0 + 106.0 * 300.0) / 400.0)


def test_prior_completed_atr14_excludes_today_bar():
    dates = [date(2026, 11, 1) + timedelta(days=i) for i in range(20)]
    daily = pd.DataFrame(
        {
            "date": dates,
            "high": [110.0] * 19 + [500.0],  # huge uncompleted today bar must be excluded
            "low": [100.0] * 19 + [50.0],
            "close": [105.0] * 20,
        }
    )
    atr = compute_prior_completed_atr14(daily, trade_date=dates[-1])
    assert atr == pytest.approx(10.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_data_builder.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ml/kronos_intraday/data_builder.py`**

```python
"""512-bar Kronos OHLCV preparation, amount synthesis, MCX roll stitching, and anchors."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Tuple

import numpy as np
import pandas as pd

from ml.kronos_intraday.contracts import KRONOS_COLUMNS


@dataclass(frozen=True)
class PreparedSeries:
    symbol: str
    x_df: pd.DataFrame
    x_timestamp: pd.Series
    S0: float
    ref_anchor_type: str
    ref_anchor: float
    atr14_daily: float
    missing_bars: int


def _normalize_dt_series(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series)
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return dt


def stitch_continuous_futures(front_df: pd.DataFrame, prev_df: pd.DataFrame) -> pd.DataFrame:
    """Back-adjusts prev_df onto front_df using additive overlap adjustment at the roll seam."""
    if prev_df.empty:
        return front_df.copy()
    if front_df.empty:
        return prev_df.copy()

    f = front_df.copy()
    p = prev_df.copy()
    f["date"] = _normalize_dt_series(f["date"])
    p["date"] = _normalize_dt_series(p["date"])
    f = f.sort_values("date").drop_duplicates("date", keep="last")
    p = p.sort_values("date").drop_duplicates("date", keep="last")

    first_front_dt = f["date"].iloc[0]
    overlap = p[p["date"] == first_front_dt]
    if not overlap.empty:
        roll_shift = float(f["close"].iloc[0]) - float(overlap["close"].iloc[-1])
    else:
        prior = p[p["date"] < first_front_dt]
        if prior.empty:
            return f.reset_index(drop=True)
        roll_shift = float(f["open"].iloc[0]) - float(prior["close"].iloc[-1])

    hist = p[p["date"] < first_front_dt].copy()
    for col in ("open", "high", "low", "close"):
        hist[col] = hist[col].astype(float) + roll_shift
    return pd.concat([hist, f], ignore_index=True).sort_values("date").reset_index(drop=True)


def build_kronos_frame(
    candles_df: pd.DataFrame,
    expected_grid: pd.Series,
    is_index: bool,
    point_multiplier: float = 1.0,
    max_missing_bars: int = 3,
) -> Tuple[pd.DataFrame, int]:
    """Aligns candles to an exact expected grid, fills <= max_missing_bars, and synthesizes amount."""
    grid = _normalize_dt_series(expected_grid).reset_index(drop=True)
    src = candles_df.copy()
    src["date"] = _normalize_dt_series(src["date"])
    src = src.sort_values("date").drop_duplicates("date", keep="last").set_index("date")

    aligned = src.reindex(grid)
    missing_mask = aligned["close"].isna()
    missing_count = int(missing_mask.sum())
    if missing_count > max_missing_bars or bool(missing_mask.iloc[-1]):
        raise ValueError(
            f"DATA_INCOMPLETE: missing={missing_count} (max={max_missing_bars}), last_bar_missing={bool(missing_mask.iloc[-1])}"
        )

    if missing_count > 0:
        filled_close = aligned["close"].ffill().bfill()
        for col in ("open", "high", "low", "close"):
            aligned[col] = aligned[col].fillna(filled_close)
        aligned["volume"] = aligned["volume"].fillna(0.0)

    out = pd.DataFrame(index=range(len(grid)))
    for col in ("open", "high", "low", "close"):
        out[col] = aligned[col].astype(float).to_numpy()

    if is_index:
        out["volume"] = 0.0
        out["amount"] = 0.0
    else:
        vol = aligned["volume"].fillna(0.0).astype(float).to_numpy()
        typical = (out["high"].to_numpy() + out["low"].to_numpy() + out["close"].to_numpy()) / 3.0
        out["volume"] = vol
        out["amount"] = typical * vol * float(point_multiplier)

    return out[list(KRONOS_COLUMNS)], missing_count


def compute_session_anchor(session_bars_df: pd.DataFrame, is_index: bool) -> Tuple[str, float]:
    """Computes intraday TWAP for zero-volume indices and VWAP for volume-bearing instruments."""
    if session_bars_df.empty:
        raise ValueError("session_bars_df cannot be empty")
    typical = (
        session_bars_df["high"].astype(float)
        + session_bars_df["low"].astype(float)
        + session_bars_df["close"].astype(float)
    ) / 3.0
    if is_index:
        return "TWAP", float(typical.mean())

    vol = session_bars_df["volume"].fillna(0.0).astype(float)
    total_vol = float(vol.sum())
    if total_vol <= 0.0:
        return "TWAP", float(typical.mean())
    return "VWAP", float((typical * vol).sum() / total_vol)


def compute_prior_completed_atr14(daily_df: pd.DataFrame, trade_date: date, period: int = 14) -> float:
    """Computes 14-day ATR strictly over completed daily bars before trade_date (zero lookahead)."""
    df = daily_df.copy()
    dates = pd.to_datetime(df["date"]).dt.date
    completed = df[dates < trade_date].sort_values("date").reset_index(drop=True)
    if len(completed) < 2:
        raise ValueError(f"Insufficient completed daily bars ({len(completed)}) for ATR")

    high = completed["high"].astype(float).to_numpy()
    low = completed["low"].astype(float).to_numpy()
    prev_close = completed["close"].astype(float).shift(1).to_numpy()
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - prev_close[1:]), np.abs(low[1:] - prev_close[1:])),
    )
    sample = tr[-period:] if len(tr) >= period else tr
    return float(np.mean(sample))
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_data_builder.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_data_builder.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: PASS, 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/data_builder.py tests/test_kronos_data_builder.py
git commit -m "feat(kronos): add 512-bar aligner, amount synthesis, MCX roll stitcher, and TWAP/VWAP anchors"
```

---

### Task 5: Stage 1 Un-Averaged Kronos `N=128` Trajectory Sampler & Path Statistics

**Files:**
- Create: `ml/kronos_intraday/kronos_engine.py`
- Test: `tests/test_kronos_engine.py`

**Interfaces:**
- Consumes: `KronosRawStats`, `TrajectorySamplerPort` from `ml.kronos_intraday.contracts`.
- Produces:
  - `ChunkedBatchKronosSampler` (implements `TrajectorySamplerPort` by calling any injected `predict_batch(sample_count=1)` backend with replicated inputs in VRAM-safe chunks so individual paths are NEVER averaged!)
  - `summarize_paths(paths: np.ndarray, S0: float, bars_per_year: float) -> KronosRawStats` (input shape `(sample_count, pred_len, 6)` with columns `O, H, L, C, V, Amt`)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_engine.py`:

```python
import numpy as np
import pandas as pd
import pytest

from ml.kronos_intraday.kronos_engine import ChunkedBatchKronosSampler, summarize_paths


class _FakePredictor:
    def __init__(self):
        self.calls = []

    def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, T, top_p, sample_count, verbose=False):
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


def test_chunked_sampler_returns_unaveraged_tensor_shape():
    fake = _FakePredictor()
    sampler = ChunkedBatchKronosSampler(predictor=fake, chunk_size=16)
    df1 = pd.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0], "volume": [0.0], "amount": [0.0]})
    df2 = pd.DataFrame({"open": [200.0], "high": [201.0], "low": [199.0], "close": [200.0], "volume": [0.0], "amount": [0.0]})
    ts = pd.Series(pd.date_range("2026-12-05 09:45", periods=1, freq="15min"))
    y_ts = pd.Series(pd.date_range("2026-12-05 10:00", periods=4, freq="15min"))

    paths = sampler.sample_paths_batch([df1, df2], [ts, ts], [y_ts, y_ts], pred_len=4, sample_count=10, seed=42)
    assert paths.shape == (2, 10, 4, 6)
    assert sum(fake.calls) == 20
    # Verify individual trajectories were preserved (non-zero variance across sample axis)
    assert np.std(paths[0, :, -1, 3]) > 0.0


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_engine.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ml/kronos_intraday/kronos_engine.py`**

```python
"""Stage 1 un-averaged Kronos Monte Carlo trajectory sampler and path summary statistics."""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from ml.kronos_intraday.contracts import KRONOS_COLUMNS, KronosRawStats


def _seed_rngs(seed: int) -> None:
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
        predictor: Any,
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
                arr = pred_df[list(KRONOS_COLUMNS)].to_numpy(dtype=np.float32)
                collected.append(arr)

        stacked = np.stack(collected, axis=0)
        return stacked.reshape(len(df_list), sample_count, pred_len, len(KRONOS_COLUMNS))


def summarize_paths(paths: np.ndarray, S0: float, bars_per_year: float) -> KronosRawStats:
    """Computes consensus probabilities, path-extreme quantiles, and implied RV from (N, H, 6) paths."""
    if paths.ndim != 3 or paths.shape[2] < 4:
        raise ValueError(f"Expected paths shape (N, H, 6), got {paths.shape}")
    if S0 <= 0.0:
        raise ValueError(f"S0 must be positive, got {S0}")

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

    # Compute per-path annualized RV across consecutive 15m log returns anchored at S0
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
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_engine.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_engine.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: PASS, 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/kronos_engine.py tests/test_kronos_engine.py
git commit -m "feat(kronos): add un-averaged trajectory sampler and empirical path statistics"
```

---

### Task 6: Point-in-Time Exogenous Feature Builder (NSE VIX/Skew/Gap + MCX USDINR/DXY/Term-Spread)

**Files:**
- Create: `ml/kronos_intraday/exog_features.py`
- Test: `tests/test_kronos_exog_features.py`

**Interfaces:**
- Consumes: `SESSION_SPECS` from `ml.kronos_intraday.contracts`.
- Produces:
  - `ExogBundle` dataclass (`seq_tensor: np.ndarray` shape `(seq_len, F_seq)`, `static_vec: np.ndarray` shape `(F_static,)`)
  - `build_nse_exog_bundle(symbol_15m: pd.DataFrame, nifty_15m: pd.DataFrame, vix_15m: Optional[pd.DataFrame], trigger_dt: datetime, atr14_daily: float, option_snapshot: Optional[dict] = None, us_overnight_ret: float = 0.0) -> ExogBundle`
  - `build_mcx_exog_bundle(futures_15m: pd.DataFrame, usdinr_15m: Optional[pd.DataFrame], dxy_15m: Optional[pd.DataFrame], peer_15m: Optional[pd.DataFrame], trigger_dt: datetime, calendar_spread_pct: float = 0.0, atm_iv: Optional[float] = None, hours_to_eia: float = 48.0, days_to_expiry: float = 15.0) -> ExogBundle`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_exog_features.py`:

```python
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from ml.kronos_intraday.exog_features import build_mcx_exog_bundle, build_nse_exog_bundle


def _make_15m(start: datetime, n: int, base: float, step: float = 0.5) -> pd.DataFrame:
    ts = [start + timedelta(minutes=15 * i) for i in range(n)]
    close = base + step * np.arange(n)
    return pd.DataFrame(
        {
            "date": ts,
            "open": close - 0.2,
            "high": close + 0.8,
            "low": close - 0.8,
            "close": close,
            "volume": np.full(n, 1000.0),
        }
    )


def test_nse_exog_bundle_enforces_strict_point_in_time_cutoff():
    start = datetime(2026, 12, 4, 9, 15)
    sym = _make_15m(start, 40, 1000.0)
    # Inject extreme future spike after trigger_dt to verify zero leakage
    trigger_dt = start + timedelta(minutes=15 * 30)
    sym.loc[sym["date"] >= trigger_dt, "close"] = 999999.0
    nifty = _make_15m(start, 40, 24000.0)
    vix = _make_15m(start, 40, 14.0, step=0.01)

    bundle = build_nse_exog_bundle(
        symbol_15m=sym,
        nifty_15m=nifty,
        vix_15m=vix,
        trigger_dt=trigger_dt,
        atr14_daily=25.0,
        option_snapshot={"atm_iv": 0.18, "skew_25d": 0.03, "pcr": 1.15},
        us_overnight_ret=0.005,
    )
    assert bundle.seq_tensor.shape == (28, 5)
    assert bundle.static_vec.shape == (7,)
    assert np.all(np.isfinite(bundle.seq_tensor))
    assert np.all(np.isfinite(bundle.static_vec))
    assert float(np.max(np.abs(bundle.seq_tensor))) < 100.0


def test_mcx_exog_bundle_handles_missing_feeds_cleanly():
    start = datetime(2026, 12, 5, 9, 0)
    fut = _make_15m(start, 40, 5800.0)
    usdinr = _make_15m(start, 40, 84.5, step=0.01)
    trigger_dt = start + timedelta(minutes=15 * 36)

    bundle = build_mcx_exog_bundle(
        futures_15m=fut,
        usdinr_15m=usdinr,
        dxy_15m=None,
        peer_15m=None,
        trigger_dt=trigger_dt,
        calendar_spread_pct=-0.004,
        atm_iv=0.31,
        hours_to_eia=12.0,
        days_to_expiry=8.0,
    )
    assert bundle.seq_tensor.shape == (32, 5)
    assert bundle.static_vec.shape == (7,)
    assert np.all(np.isfinite(bundle.seq_tensor))
    assert np.all(np.isfinite(bundle.static_vec))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_exog_features.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ml/kronos_intraday/exog_features.py`**

```python
"""Strict point-in-time exogenous sequence and snapshot feature builders for NSE and MCX."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ml.kronos_intraday.contracts import SESSION_SPECS


@dataclass(frozen=True)
class ExogBundle:
    seq_tensor: np.ndarray   # (seq_len, 5) float32
    static_vec: np.ndarray   # (7,) float32


def _cut_before(df: Optional[pd.DataFrame], trigger_dt: datetime, seq_len: int) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    tmp = df.copy()
    dt = pd.to_datetime(tmp["date"])
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    tmp["date"] = dt
    cutoff = trigger_dt.replace(tzinfo=None)
    # Strictly bars whose START < trigger_dt (completed bars only)
    tmp = tmp[tmp["date"] < cutoff].sort_values("date").drop_duplicates("date", keep="last")
    return tmp.tail(seq_len).reset_index(drop=True)


def _pad_1d(arr: np.ndarray, length: int) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) >= length:
        return arr[-length:]
    pad = np.zeros(length - len(arr), dtype=np.float32)
    return np.concatenate([pad, arr])


def _log_ret_series(df: pd.DataFrame, length: int) -> np.ndarray:
    if df.empty or len(df) < 2:
        return np.zeros(length, dtype=np.float32)
    c = np.clip(df["close"].astype(float).to_numpy(), 1e-6, None)
    rets = np.concatenate([[0.0], np.diff(np.log(c))])
    return _pad_1d(rets, length)


def build_nse_exog_bundle(
    symbol_15m: pd.DataFrame,
    nifty_15m: pd.DataFrame,
    vix_15m: Optional[pd.DataFrame],
    trigger_dt: datetime,
    atr14_daily: float,
    option_snapshot: Optional[Dict[str, Any]] = None,
    us_overnight_ret: float = 0.0,
) -> ExogBundle:
    """Builds point-in-time (28, 5) sequence and (7,) static vector for NSE equities/index."""
    seq_len = SESSION_SPECS["NSE"].exog_seq_len
    sym = _cut_before(symbol_15m, trigger_dt, seq_len)
    nif = _cut_before(nifty_15m, trigger_dt, seq_len)
    vix = _cut_before(vix_15m, trigger_dt, seq_len)

    sym_ret = _log_ret_series(sym, seq_len)
    nif_ret = _log_ret_series(nif, seq_len)
    rel_ret = sym_ret - nif_ret
    vix_ret = _log_ret_series(vix, seq_len)

    if not sym.empty and float(sym["volume"].sum()) > 0:
        vol = sym["volume"].astype(float).to_numpy()
        vol_ratio = _pad_1d(vol / (np.mean(vol) + 1e-6), seq_len)
    else:
        vol_ratio = np.zeros(seq_len, dtype=np.float32)

    seq_tensor = np.stack([sym_ret, nif_ret, rel_ret, vix_ret, vol_ratio], axis=1).astype(np.float32)

    # Static snapshot features
    opt = option_snapshot or {}
    if len(sym) >= 4:
        prev_close = float(sym["close"].iloc[-4])
        open_0915 = float(sym["open"].iloc[-3])
        gap = (open_0915 - prev_close) / max(prev_close, 1e-6)
        orb_range = float(sym["high"].iloc[-3:].max() - sym["low"].iloc[-3:].min())
    else:
        gap = 0.0
        orb_range = 0.0
    orb_atr_ratio = orb_range / max(atr14_daily, 1e-6)
    vix_lvl = float(vix["close"].iloc[-1]) / 100.0 if not vix.empty else 0.15
    atm_iv = float(opt["atm_iv"]) if opt.get("atm_iv") is not None else vix_lvl
    skew_25d = float(opt["skew_25d"]) if opt.get("skew_25d") is not None else 0.0
    pcr = float(opt["pcr"]) if opt.get("pcr") is not None else 1.0
    static_vec = np.array(
        [gap, orb_atr_ratio, vix_lvl, atm_iv, skew_25d, pcr, float(us_overnight_ret)],
        dtype=np.float32,
    )
    return ExogBundle(seq_tensor=np.nan_to_num(seq_tensor), static_vec=np.nan_to_num(static_vec))


def build_mcx_exog_bundle(
    futures_15m: pd.DataFrame,
    usdinr_15m: Optional[pd.DataFrame],
    dxy_15m: Optional[pd.DataFrame],
    peer_15m: Optional[pd.DataFrame],
    trigger_dt: datetime,
    calendar_spread_pct: float = 0.0,
    atm_iv: Optional[float] = None,
    hours_to_eia: float = 48.0,
    days_to_expiry: float = 15.0,
) -> ExogBundle:
    """Builds point-in-time (32, 5) sequence and (7,) static vector for MCX commodities."""
    seq_len = SESSION_SPECS["MCX_DAY"].exog_seq_len
    fut = _cut_before(futures_15m, trigger_dt, seq_len)
    fx = _cut_before(usdinr_15m, trigger_dt, seq_len)
    dxy = _cut_before(dxy_15m, trigger_dt, seq_len)
    peer = _cut_before(peer_15m, trigger_dt, seq_len)

    fut_ret = _log_ret_series(fut, seq_len)
    fx_ret = _log_ret_series(fx, seq_len)
    dxy_ret = _log_ret_series(dxy, seq_len)
    peer_spread_ret = fut_ret - _log_ret_series(peer, seq_len)

    if not fut.empty and float(fut["volume"].sum()) > 0:
        vol = fut["volume"].astype(float).to_numpy()
        vol_ratio = _pad_1d(vol / (np.mean(vol) + 1e-6), seq_len)
    else:
        vol_ratio = np.zeros(seq_len, dtype=np.float32)

    seq_tensor = np.stack([fut_ret, fx_ret, dxy_ret, peer_spread_ret, vol_ratio], axis=1).astype(np.float32)

    minutes_of_day = trigger_dt.hour * 60 + trigger_dt.minute
    angle = 2.0 * math.pi * (minutes_of_day / 1440.0)
    is_us_overlap = 1.0 if trigger_dt.hour >= 18 else 0.0
    iv_val = float(atm_iv) if atm_iv is not None else 0.25
    static_vec = np.array(
        [
            float(calendar_spread_pct),
            iv_val,
            math.sin(angle),
            math.cos(angle),
            is_us_overlap,
            min(float(hours_to_eia), 168.0) / 168.0,
            min(float(days_to_expiry), 60.0) / 60.0,
        ],
        dtype=np.float32,
    )
    return ExogBundle(seq_tensor=np.nan_to_num(seq_tensor), static_vec=np.nan_to_num(static_vec))
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_exog_features.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_exog_features.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: PASS, 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/exog_features.py tests/test_kronos_exog_features.py
git commit -m "feat(kronos): add point-in-time NSE and MCX exogenous sequence feature builders"
```

---

### Task 7: Stage 2 Challengers (`baseline_har.py`, `exog_lstm.py`, `fusion_lgbm.py`)

**Files:**
- Create: `ml/kronos_intraday/baseline_har.py`
- Create: `ml/kronos_intraday/exog_lstm.py`
- Create: `ml/kronos_intraday/fusion_lgbm.py`
- Test: `tests/test_kronos_stage2_models.py`

**Interfaces:**
- Consumes: `FusionModelPort`, `FusionPrediction`, `RegimeProbs` from `ml.kronos_intraday.contracts`.
- Produces:
  - `HarOrbBaseline(FusionModelPort)` (`name = "baseline_orb_har"`) — zero external ML deps, always runnable
  - `KronosPassthroughModel(FusionModelPort)` (`name = "kronos_only"`) — passes Stage 1 Kronos statistics cleanly into the uniform Stage 3 conformal interface
  - `ExogLstmFusionModel(FusionModelPort)` (`name = "kronos_exog_lstm"`) — pooled 2-layer LSTM (`hidden_dim=48`, `dropout=0.25`) + residual quantile/Huber/CE heads with lazy `torch` import and `.fit(...)` / `.save(...)` / `.load(...)`
  - `LgbmFusionModel(FusionModelPort)` (`name = "kronos_lgbm"`) — tabular LightGBM quantile/Huber/multiclass challenger with lazy `lightgbm` import and `.fit(...)`
  - `pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_stage2_models.py`:

```python
import importlib.util
import numpy as np
import pytest

from ml.kronos_intraday.baseline_har import (
    HarOrbBaseline,
    KronosPassthroughModel,
    pinball_loss_np,
)


def _dummy_inputs(batch: int = 4, seq_len: int = 28):
    rng = np.random.default_rng(7)
    kronos_vecs = np.tile(
        np.array([[0.75, 0.25, 0.01, 0.015, 0.020, 0.012, 0.018, 0.22, 0.01]], dtype=np.float32),
        (batch, 1),
    )
    exog_seqs = rng.normal(0.0, 0.003, size=(batch, seq_len, 5)).astype(np.float32)
    static_feats = np.tile(np.array([[0.002, 0.45, 0.14, 0.18, 0.02, 1.1, 0.004]], dtype=np.float32), (batch, 1))
    return kronos_vecs, exog_seqs, static_feats


def test_har_baseline_and_kronos_passthrough_predictions():
    k_vecs, seqs, statics = _dummy_inputs()
    har = HarOrbBaseline(horizon_bars=21, bars_per_year=252.0 * 25.0)
    preds_har = har.predict_batch(k_vecs, seqs, statics)
    assert len(preds_har) == 4
    for p in preds_har:
        assert p.e_up_q90 >= p.e_up_q85 > 0.0
        assert p.e_down_q90 >= p.e_down_q85 > 0.0
        assert p.probs.p_bull + p.probs.p_range + p.probs.p_bear == pytest.approx(1.0)

    kp = KronosPassthroughModel()
    preds_kp = kp.predict_batch(k_vecs, seqs, statics)
    assert preds_kp[0].e_up_q90 == pytest.approx(0.020)
    assert preds_kp[0].probs.p_bull == pytest.approx(0.75)
    assert pinball_loss_np(np.array([0.03, 0.01]), np.array([0.02, 0.02]), 0.90) == pytest.approx(0.005)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch optional extra not installed")
def test_exog_lstm_fit_and_predict():
    from ml.kronos_intraday.exog_lstm import ExogLstmFusionModel

    k_vecs, seqs, statics = _dummy_inputs(batch=16, seq_len=28)
    y_up = np.full(16, 0.02, dtype=np.float32)
    y_dn = np.full(16, 0.018, dtype=np.float32)
    y_rv = np.full(16, 0.24, dtype=np.float32)
    y_cls = np.array([0, 1, 2] * 5 + [0], dtype=np.int64)

    model = ExogLstmFusionModel(exog_dim=5, static_dim=7, kronos_dim=9, hidden_dim=16)
    model.fit(k_vecs, seqs, statics, y_up, y_dn, y_rv, y_cls, epochs=2, batch_size=8)
    out = model.predict_batch(k_vecs[:3], seqs[:3], statics[:3])
    assert len(out) == 3
    assert all(p.e_up_q90 >= p.e_up_q85 > 0.0 for p in out)


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm optional extra not installed")
def test_lgbm_fusion_fit_and_predict():
    from ml.kronos_intraday.fusion_lgbm import LgbmFusionModel

    k_vecs, seqs, statics = _dummy_inputs(batch=30, seq_len=28)
    y_up = np.linspace(0.01, 0.03, 30).astype(np.float32)
    y_dn = np.linspace(0.01, 0.025, 30).astype(np.float32)
    y_rv = np.linspace(0.15, 0.35, 30).astype(np.float32)
    y_cls = np.array([0, 1, 2] * 10, dtype=np.int64)

    model = LgbmFusionModel(n_estimators=10)
    model.fit(k_vecs, seqs, statics, y_up, y_dn, y_rv, y_cls)
    out = model.predict_batch(k_vecs[:3], seqs[:3], statics[:3])
    assert len(out) == 3
    assert all(p.probs.p_bull + p.probs.p_range + p.probs.p_bear == pytest.approx(1.0) for p in out)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_stage2_models.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `baseline_har.py`, `exog_lstm.py`, and `fusion_lgbm.py`**

Create `ml/kronos_intraday/baseline_har.py`:

```python
"""Classical ORB + HAR-RV challenger baseline and Kronos passthrough adapter."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ml.kronos_intraday.contracts import FusionPrediction, RegimeProbs


def pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Computes mean pinball (quantile) loss."""
    diff = y_true.astype(np.float64) - y_pred.astype(np.float64)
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
        preds: List[FusionPrediction] = []
        for vec in kronos_vecs:
            p_up = float(np.clip(vec[0], 0.0, 1.0))
            p_dn = float(np.clip(vec[1], 0.0, 1.0))
            p_flat = max(0.0, 1.0 - p_up - p_dn)
            norm = p_up + p_flat + p_dn
            probs = RegimeProbs(p_bull=p_up / norm, p_range=p_flat / norm, p_bear=p_dn / norm)
            preds.append(
                FusionPrediction(
                    e_up_q85=max(0.002, float(vec[3])),
                    e_up_q90=max(0.002, float(vec[4]), float(vec[3])),
                    e_down_q85=max(0.002, float(vec[5])),
                    e_down_q90=max(0.002, float(vec[6]), float(vec[5])),
                    predicted_rv=max(0.05, float(vec[7])),
                    probs=probs,
                )
            )
        return preds


class HarOrbBaseline:
    """Classical zero-ML baseline combining realized volatility (HAR-style) and recent drift."""

    name: str = "baseline_orb_har"

    def __init__(self, horizon_bars: int = 21, bars_per_year: float = 252.0 * 25.0) -> None:
        self.horizon_bars = horizon_bars
        self.bars_per_year = bars_per_year

    def predict_batch(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> List[FusionPrediction]:
        _ = (kronos_vecs, static_feats)
        preds: List[FusionPrediction] = []
        horizon_scale = math.sqrt(self.horizon_bars / self.bars_per_year)
        for seq in exog_seqs:
            rets = seq[:, 0].astype(np.float64)
            short_rv = float(np.sqrt(np.mean(rets[-4:] ** 2) * self.bars_per_year))
            full_rv = float(np.sqrt(np.mean(rets**2) * self.bars_per_year))
            pred_rv = max(0.08, 0.5 * short_rv + 0.5 * full_rv)
            sigma_h = pred_rv * horizon_scale

            # Expected max excursion of Brownian motion (~1.65 sigma at 85%, ~1.96 sigma at 90%)
            e85 = max(0.003, 1.65 * sigma_h)
            e90 = max(e85, 1.96 * sigma_h)

            drift_z = float(np.sum(rets[-4:])) / max(sigma_h, 1e-4)
            p_bull = 1.0 / (1.0 + math.exp(-1.2 * drift_z))
            p_bear = 1.0 - p_bull
            p_range = max(0.10, 0.40 * math.exp(-abs(drift_z)))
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
```

Create `ml/kronos_intraday/exog_lstm.py`:

```python
"""Stage 2A pooled 2-layer Exogenous LSTM + residual fusion head (lazy PyTorch import)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from ml.kronos_intraday.contracts import FusionPrediction, RegimeProbs


def _require_torch() -> Any:
    try:
        import torch
        return torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for ExogLstmFusionModel. Install extras: `uv pip install -e .[ml]`") from exc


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
    ) -> None:
        torch = _require_torch()
        nn = torch.nn
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        class _Net(nn.Module):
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

            def forward(self, k_vec: Any, seq: Any, static: Any) -> tuple[Any, Any, Any]:
                _, (h_n, _) = self.lstm(seq)
                h = self.trunk(torch.cat([h_n[-1], k_vec, static], dim=-1))
                # Residual adjustments around Stage 1 Kronos raw quantiles (indices 3,4,5,6)
                raw_q = k_vec[:, 3:7]
                exc = torch.nn.functional.softplus(raw_q + 0.1 * self.excursion_head(h)) + 1e-3
                rv = torch.nn.functional.softplus(self.rv_head(h)).squeeze(-1) + 0.05
                logits = self.regime_head(h)
                return exc, rv, logits

        self._net = _Net().to(self.device)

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
        self._net.train()
        opt = torch.optim.AdamW(self._net.parameters(), lr=lr, weight_decay=1e-4)
        huber = torch.nn.HuberLoss()
        ce = torch.nn.CrossEntropyLoss(ignore_index=-1)

        def _pinball(target: Any, pred: Any, q: float) -> Any:
            diff = target - pred
            return torch.mean(torch.maximum(q * diff, (q - 1.0) * diff))

        n = len(kronos_vecs)
        last_loss = 0.0
        for _ in range(epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                k_t = torch.tensor(kronos_vecs[idx], dtype=torch.float32, device=self.device)
                s_t = torch.tensor(exog_seqs[idx], dtype=torch.float32, device=self.device)
                f_t = torch.tensor(static_feats[idx], dtype=torch.float32, device=self.device)
                u_t = torch.tensor(y_up[idx], dtype=torch.float32, device=self.device)
                d_t = torch.tensor(y_down[idx], dtype=torch.float32, device=self.device)
                r_t = torch.tensor(y_rv[idx], dtype=torch.float32, device=self.device)
                c_t = torch.tensor(y_regime[idx], dtype=torch.long, device=self.device)

                opt.zero_grad()
                exc, rv, logits = self._net(k_t, s_t, f_t)
                loss_q = (
                    _pinball(u_t, exc[:, 0], 0.85)
                    + _pinball(u_t, exc[:, 1], 0.90)
                    + _pinball(d_t, exc[:, 2], 0.85)
                    + _pinball(d_t, exc[:, 3], 0.90)
                )
                loss = 4.0 * loss_q + huber(rv, r_t) + 0.5 * ce(logits, c_t)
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
        for i in range(len(kronos_vecs)):
            u85 = max(0.002, float(exc_np[i, 0]))
            u90 = max(u85, float(exc_np[i, 1]))
            d85 = max(0.002, float(exc_np[i, 2]))
            d90 = max(d85, float(exc_np[i, 3]))
            out.append(
                FusionPrediction(
                    e_up_q85=u85,
                    e_up_q90=u90,
                    e_down_q85=d85,
                    e_down_q90=d90,
                    predicted_rv=max(0.05, float(rv_np[i])),
                    probs=RegimeProbs(
                        p_bull=float(probs[i, 0]),
                        p_range=float(probs[i, 1]),
                        p_bear=float(probs[i, 2]),
                    ),
                )
            )
        return out

    def save(self, path: Path) -> None:
        torch = _require_torch()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._net.state_dict(), path)

    def load(self, path: Path) -> None:
        torch = _require_torch()
        self._net.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
```

Create `ml/kronos_intraday/fusion_lgbm.py`:

```python
"""Stage 2B tabular LightGBM fusion challenger (lazy lightgbm import)."""
from __future__ import annotations

from typing import Any, List

import numpy as np

from ml.kronos_intraday.contracts import FusionPrediction, RegimeProbs


def _require_lgbm() -> Any:
    try:
        import lightgbm as lgb
        return lgb
    except ImportError as exc:
        raise RuntimeError("lightgbm is required for LgbmFusionModel. Install extras: `uv pip install -e .[ml]`") from exc


def _flatten_features(kronos_vecs: np.ndarray, exog_seqs: np.ndarray, static_feats: np.ndarray) -> np.ndarray:
    """Summarizes exogenous sequences into tabular short/full rolling stats concatenated with Kronos & statics."""
    last_bar = exog_seqs[:, -1, :]
    short_mean = np.mean(exog_seqs[:, -4:, :], axis=1)
    full_mean = np.mean(exog_seqs, axis=1)
    full_std = np.std(exog_seqs, axis=1)
    return np.concatenate([kronos_vecs, static_feats, last_bar, short_mean, full_mean, full_std], axis=1).astype(np.float32)


class LgbmFusionModel:
    """Tabular gradient-boosted tree challenger sharing exact FusionModelPort interface."""

    name: str = "kronos_lgbm"

    def __init__(self, n_estimators: int = 120, learning_rate: float = 0.05, num_leaves: int = 15) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self._models: dict[str, Any] = {}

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
        common = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "verbose": -1,
            "random_state": 42,
        }
        self._models["up85"] = lgb.LGBMRegressor(objective="quantile", alpha=0.85, **common).fit(x, y_up)
        self._models["up90"] = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **common).fit(x, y_up)
        self._models["dn85"] = lgb.LGBMRegressor(objective="quantile", alpha=0.85, **common).fit(x, y_down)
        self._models["dn90"] = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **common).fit(x, y_down)
        self._models["rv"] = lgb.LGBMRegressor(objective="huber", **common).fit(x, y_rv)
        valid_cls = y_regime >= 0
        self._models["cls"] = lgb.LGBMClassifier(objective="multiclass", num_class=3, **common).fit(
            x[valid_cls], y_regime[valid_cls]
        )

    def predict_batch(
        self,
        kronos_vecs: np.ndarray,
        exog_seqs: np.ndarray,
        static_feats: np.ndarray,
    ) -> List[FusionPrediction]:
        if not self._models:
            raise RuntimeError("LgbmFusionModel must be fit() before calling predict_batch()")
        x = _flatten_features(kronos_vecs, exog_seqs, static_feats)
        up85 = self._models["up85"].predict(x)
        up90 = self._models["up90"].predict(x)
        dn85 = self._models["dn85"].predict(x)
        dn90 = self._models["dn90"].predict(x)
        rv = self._models["rv"].predict(x)
        probs = self._models["cls"].predict_proba(x)

        out: List[FusionPrediction] = []
        for i in range(len(x)):
            u85 = max(0.002, float(up85[i]))
            u90 = max(u85, float(up90[i]))
            d85 = max(0.002, float(dn85[i]))
            d90 = max(d85, float(dn90[i]))
            out.append(
                FusionPrediction(
                    e_up_q85=u85,
                    e_up_q90=u90,
                    e_down_q85=d85,
                    e_down_q90=d90,
                    predicted_rv=max(0.05, float(rv[i])),
                    probs=RegimeProbs(
                        p_bull=float(probs[i, 0]),
                        p_range=float(probs[i, 1]),
                        p_bear=float(probs[i, 2]),
                    ),
                )
            )
        return out
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_stage2_models.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_stage2_models.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: Non-optional tests PASS (optional torch/lgbm tests skip cleanly if extras not yet installed), 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/baseline_har.py ml/kronos_intraday/exog_lstm.py ml/kronos_intraday/fusion_lgbm.py tests/test_kronos_stage2_models.py
git commit -m "feat(kronos): add HAR baseline, pooled Exogenous LSTM, and LightGBM fusion challenger"
```

---

### Task 8: Stage 3 Rolling Conformal Calibrator & 4-Way Walk-Forward Promotion Gate

**Files:**
- Create: `ml/kronos_intraday/conformal.py`
- Test: `tests/test_kronos_conformal.py`

**Interfaces:**
- Consumes: `write_json_atomic`, `read_json_safe` from `ml.kronos_intraday.persistence`.
- Produces:
  - `ConformalShifts` dataclass (`q90_up: float`, `q90_down: float`, `sample_size: int`)
  - `RollingConformalCalibrator` (`update(...)`, `compute_shifts(alpha=0.10) -> ConformalShifts`, `apply(S0, e_up_q90, e_down_q90) -> tuple[float, float]`, `.save(path)`, `.load(path)`)
  - `ChallengerMetrics` dataclass (`model_name`, `pinball_90`, `brier_score`, `empirical_coverage_90`, `mean_interval_width`, `net_spread_sharpe`)
  - `select_promoted_model(metrics: Sequence[ChallengerMetrics], baseline_name: str = "baseline_orb_har") -> str`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_conformal.py`:

```python
from pathlib import Path
import numpy as np
import pytest

from ml.kronos_intraday.conformal import (
    ChallengerMetrics,
    RollingConformalCalibrator,
    select_promoted_model,
)


def test_rolling_conformal_calibrator_achieves_target_coverage_and_persists(tmp_path: Path):
    cal = RollingConformalCalibrator(window_size=100)
    # Model systematically under-predicts upside by +0.005
    for i in range(100):
        cal.update(actual_up=0.025, pred_up_90=0.020, actual_down=0.015, pred_down_90=0.018)

    shifts = cal.compute_shifts(alpha=0.10)
    assert shifts.q90_up == pytest.approx(0.005)
    assert shifts.q90_down == pytest.approx(-0.003)

    l10_cal, u90_cal = cal.apply(S0=1000.0, e_up_q90=0.020, e_down_q90=0.018)
    assert u90_cal == pytest.approx(1025.0)
    assert l10_cal == pytest.approx(985.0)

    state_file = tmp_path / "conformal.json"
    cal.save(state_file)
    reloaded = RollingConformalCalibrator.load(state_file, window_size=100)
    assert reloaded.compute_shifts(alpha=0.10) == shifts


def test_promotion_gate_requires_beating_baseline_and_calibration_bounds():
    baseline = ChallengerMetrics("baseline_orb_har", 0.0040, 0.22, 0.90, 0.045, 0.80)
    worse_ml = ChallengerMetrics("kronos_only", 0.0045, 0.24, 0.82, 0.040, 0.60)
    winner = ChallengerMetrics("kronos_exog_lstm", 0.0031, 0.17, 0.91, 0.039, 1.35)
    runner_up = ChallengerMetrics("kronos_lgbm", 0.0034, 0.18, 0.89, 0.041, 1.15)

    assert select_promoted_model([baseline, worse_ml]) == "baseline_orb_har"
    assert select_promoted_model([baseline, worse_ml, runner_up, winner]) == "kronos_exog_lstm"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_conformal.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ml/kronos_intraday/conformal.py`**

```python
"""Stage 3 rolling conformal excursion calibration and 4-way walk-forward promotion gate."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Sequence, Tuple

import numpy as np

from ml.kronos_intraday.persistence import read_json_safe, write_json_atomic


@dataclass(frozen=True)
class ConformalShifts:
    q90_up: float
    q90_down: float
    sample_size: int


@dataclass(frozen=True)
class ChallengerMetrics:
    model_name: str
    pinball_90: float
    brier_score: float
    empirical_coverage_90: float
    mean_interval_width: float
    net_spread_sharpe: float


class RollingConformalCalibrator:
    """Maintains rolling window of M embargoed nonconformity scores for 90% excursion intervals."""

    def __init__(self, window_size: int = 100) -> None:
        self.window_size = max(10, int(window_size))
        self._res_up: Deque[float] = deque(maxlen=self.window_size)
        self._res_down: Deque[float] = deque(maxlen=self.window_size)

    def update(self, actual_up: float, pred_up_90: float, actual_down: float, pred_down_90: float) -> None:
        self._res_up.append(float(actual_up) - float(pred_up_90))
        self._res_down.append(float(actual_down) - float(pred_down_90))

    def compute_shifts(self, alpha: float = 0.10) -> ConformalShifts:
        n = len(self._res_up)
        if n == 0:
            return ConformalShifts(q90_up=0.0, q90_down=0.0, sample_size=0)
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        q_up = float(np.quantile(np.asarray(self._res_up, dtype=np.float64), level, method="higher"))
        q_dn = float(np.quantile(np.asarray(self._res_down, dtype=np.float64), level, method="higher"))
        return ConformalShifts(q90_up=q_up, q90_down=q_dn, sample_size=n)

    def apply(self, S0: float, e_up_q90: float, e_down_q90: float, alpha: float = 0.10) -> Tuple[float, float]:
        shifts = self.compute_shifts(alpha=alpha)
        adj_up = max(0.002, float(e_up_q90) + shifts.q90_up)
        adj_dn = max(0.002, float(e_down_q90) + shifts.q90_down)
        l10_cal = S0 * (1.0 - adj_dn)
        u90_cal = S0 * (1.0 + adj_up)
        return float(l10_cal), float(u90_cal)

    def save(self, path: Path) -> None:
        write_json_atomic(
            path,
            {
                "window_size": self.window_size,
                "res_up": list(self._res_up),
                "res_down": list(self._res_down),
            },
        )

    @classmethod
    def load(cls, path: Path, window_size: int = 100) -> RollingConformalCalibrator:
        data = read_json_safe(path)
        if not data:
            return cls(window_size=window_size)
        obj = cls(window_size=int(data.get("window_size", window_size)))
        for val in data.get("res_up") or []:
            obj._res_up.append(float(val))
        for val in data.get("res_down") or []:
            obj._res_down.append(float(val))
        return obj


def select_promoted_model(
    metrics: Sequence[ChallengerMetrics],
    baseline_name: str = "baseline_orb_har",
) -> str:
    """
    Promotes the best ML challenger only if it strictly beats the classical baseline on
    pinball loss, Brier score, and net-of-cost Sharpe while holding empirical coverage >= 0.87.
    """
    by_name = {m.model_name: m for m in metrics}
    if baseline_name not in by_name:
        raise ValueError(f"Baseline model '{baseline_name}' missing from challenger evaluation")
    base = by_name[baseline_name]

    eligible = [
        m
        for m in metrics
        if m.model_name != baseline_name
        and m.empirical_coverage_90 >= 0.87
        and m.pinball_90 < base.pinball_90
        and m.brier_score < base.brier_score
        and m.net_spread_sharpe > base.net_spread_sharpe
    ]
    if not eligible:
        return baseline_name
    eligible.sort(key=lambda m: (-m.net_spread_sharpe, m.pinball_90, m.mean_interval_width))
    return eligible[0].model_name
```

- [ ] **Step 4: Run tests and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_conformal.py -v
.venv\Scripts\python.exe -m ruff check ml tests/test_kronos_conformal.py
.venv\Scripts\python.exe -m mypy ml
```
Expected: PASS, 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/conformal.py tests/test_kronos_conformal.py
git commit -m "feat(kronos): add rolling conformal calibration and 4-way promotion gate"
```

---

### Task 9: Signal Aggregator, Pure HTML Telegram Formatter & Stage A `PREDICT_ONLY` CLI

**Files:**
- Create: `ml/kronos_intraday/signal_aggregator.py`
- Create: `ml/kronos_intraday/formatter.py`
- Create: `scripts/run_kronos_forecast.py`
- Test: `tests/test_kronos_pipeline_and_cli.py`

**Interfaces:**
- Consumes: `contracts`, `persistence`, `session_clock`, `kronos_engine`, `exog_features`, `conformal`.
- Produces:
  - `classify_and_build_record(...) -> ForecastRecord` (enforces dimensionless `range_to_atr <= k_max`, TWAP/VWAP gate, directional threshold, blackout merge)
  - `run_forecast_pipeline(...) -> ForecastSnapshot` (executes Stage 1→2→3 and atomically writes `data/kronos_forecast_<session>.json`)
  - `format_forecast_telegram_html(snapshot: ForecastSnapshot) -> str` (pure formatter with `html.escape`)
  - `scripts/run_kronos_forecast.py` CLI (`--session NSE|MCX_DAY|MCX_EVE --output-dir data --dry-run`)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_pipeline_and_cli.py`:

```python
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import pytest

from ml.kronos_intraday.baseline_har import KronosPassthroughModel
from ml.kronos_intraday.conformal import RollingConformalCalibrator
from ml.kronos_intraday.contracts import ForecastSnapshot
from ml.kronos_intraday.data_builder import PreparedSeries
from ml.kronos_intraday.exog_features import ExogBundle
from ml.kronos_intraday.formatter import format_forecast_telegram_html
from ml.kronos_intraday.persistence import read_json_safe
from ml.kronos_intraday.signal_aggregator import run_forecast_pipeline
from ml.kronos_intraday.universe_loader import UniverseInstrument

IST = ZoneInfo("Asia/Kolkata")


class _StubSampler:
    def __init__(self, bullish: bool = True, wide_vol: bool = False) -> None:
        self.bullish = bullish
        self.wide_vol = wide_vol

    def sample_paths_batch(self, df_list, x_timestamps, y_timestamps, pred_len, sample_count, seed):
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
    df = pd.DataFrame({"open": [s0], "high": [s0 + 1], "low": [s0 - 1], "close": [s0], "volume": [0.0], "amount": [0.0]})
    ts = pd.Series([datetime(2026, 12, 7, 9, 45)])
    return PreparedSeries(symbol, df, ts, s0, "TWAP" if symbol == "NIFTY 50" else "VWAP", anchor, atr, 0)


def test_pipeline_writes_atomic_json_and_enforces_dimensionless_atr_veto(tmp_path: Path):
    inst = UniverseInstrument("NIFTY 50", "NSE", "NSE:NIFTY 50", 256265, "INDEX", True)
    prep = _prepared("NIFTY 50", s0=24000.0, anchor=23950.0, atr=180.0)
    exog = ExogBundle(seq_tensor=np.zeros((28, 5), dtype=np.float32), static_vec=np.zeros(7, dtype=np.float32))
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
    assert snap.forecasts[0].regime == "BULLISH"
    assert snap.forecasts[0].trade_eligible is True
    assert snap.forecasts[0].range_to_atr == pytest.approx(120.0 / 180.0, rel=1e-2)
    assert read_json_safe(out_file)["schema_version"] == "2.1"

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

    html_msg = format_forecast_telegram_html(snap)
    assert "NIFTY 50" in html_msg
    assert "BULLISH" in html_msg
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_pipeline_and_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `signal_aggregator.py`, `formatter.py`, and `scripts/run_kronos_forecast.py`**

Create `ml/kronos_intraday/signal_aggregator.py`:

```python
"""Stage 1->2->3 forecast orchestration, directional/ATR gating, and atomic snapshot emission."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
    TrajectorySamplerPort,
)
from ml.kronos_intraday.data_builder import PreparedSeries
from ml.kronos_intraday.exog_features import ExogBundle
from ml.kronos_intraday.kronos_engine import summarize_paths
from ml.kronos_intraday.persistence import write_json_atomic
from ml.kronos_intraday.session_clock import evaluate_session_blackout, resolve_session_window
from ml.kronos_intraday.universe_loader import UniverseInstrument

SESSION_IDS = {"NSE": 1, "MCX_DAY": 2, "MCX_EVE": 3}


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
    """Applies conformal calibration, dimensionless ATR veto, and TWAP/VWAP directional gates."""
    spec = SESSION_SPECS[session.upper()]
    l10_cal, u90_cal = calibrator.apply(prep.S0, fused.e_up_q90, fused.e_down_q90)
    range_to_atr = (u90_cal - l10_cal) / max(prep.atr14_daily, 1e-6)

    block_reasons = list(inst.excluded_reasons) + list(blackout_reasons)
    prob_threshold = 0.70 if active_model == "kronos_only" else 0.65

    if range_to_atr > spec.k_max_range_atr:
        regime = "NO_TRADE_HIGH_VOL"
        block_reasons.append(f"RANGE_TO_ATR:{range_to_atr:.2f}>{spec.k_max_range_atr:.2f}")
    elif fused.probs.p_bull >= prob_threshold and prep.S0 > prep.ref_anchor:
        regime = "BULLISH"
    elif fused.probs.p_bear >= prob_threshold and prep.S0 < prep.ref_anchor:
        regime = "BEARISH"
    else:
        regime = "NEUTRAL"

    trade_eligible = bool(inst.execution_enabled and regime in ("BULLISH", "BEARISH") and not block_reasons)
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
    prepared_map: Dict[str, PreparedSeries],
    exog_map: Dict[str, ExogBundle],
    sampler: TrajectorySamplerPort,
    fusion_model: FusionModelPort,
    calibrator: RollingConformalCalibrator,
    output_path: Path,
    model_checkpoint: str,
    sample_count: Optional[int] = None,
    extra_macro_events: Sequence[Dict[str, Any]] = (),
) -> ForecastSnapshot:
    """Runs Stage 1->2->3 for one session window and atomically writes ForecastSnapshot JSON."""
    sess_key = session.upper()
    spec = SESSION_SPECS[sess_key]
    window = resolve_session_window(sess_key, trade_date)
    n_samples = int(sample_count or spec.sample_count)
    seed = int(trade_date.strftime("%Y%m%d")) * 10 + SESSION_IDS[sess_key]
    bars_per_year = 252.0 * (25.0 if spec.segment == "NSE" else 59.0)

    active_insts = [i for i in instruments if i.symbol in prepared_map and i.symbol in exog_map]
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

    raw_list: List[KronosRawStats] = [
        summarize_paths(paths_batch[idx], prepared_map[inst.symbol].S0, bars_per_year)
        for idx, inst in enumerate(active_insts)
    ]

    records: List[ForecastRecord] = []
    if active_insts:
        k_vecs = np.stack([r.to_feature_vector() for r in raw_list], axis=0)
        exog_seqs = np.stack([exog_map[i.symbol].seq_tensor for i in active_insts], axis=0)
        static_feats = np.stack([exog_map[i.symbol].static_vec for i in active_insts], axis=0)
        fused_list = fusion_model.predict_batch(k_vecs, exog_seqs, static_feats)

        for inst, raw, fused in zip(active_insts, raw_list, fused_list):
            blackouts = evaluate_session_blackout(sess_key, inst.symbol, trade_date, now_ist, extra_macro_events)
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
```

Create `ml/kronos_intraday/formatter.py`:

```python
"""Pure HTML Telegram digest formatter for Stage A intraday forecasts."""
from __future__ import annotations

import html
from typing import List

from ml.kronos_intraday.contracts import ForecastSnapshot


def format_forecast_telegram_html(snapshot: ForecastSnapshot) -> str:
    """Formats a ForecastSnapshot into an escaped HTML message for TelegramNotifier."""
    header = (
        f"<b>Kronos Intraday Forecast [{html.escape(snapshot.session)}]</b>\n"
        f"Model: <code>{html.escape(snapshot.active_model)}</code> | "
        f"Health: <b>{html.escape(snapshot.model_health)}</b> | "
        f"N={snapshot.sample_count}, H={snapshot.pred_len}"
    )
    lines: List[str] = [header]
    for rec in snapshot.forecasts:
        flag = "TRADE" if rec.trade_eligible else "WATCH"
        lines.append(
            f"• <b>{html.escape(rec.symbol)}</b> [{html.escape(rec.regime)}/{flag}] "
            f"S0={rec.S0:.2f} ({html.escape(rec.ref_anchor_type)}={rec.ref_anchor:.2f}) | "
            f"P(B/R/S)={rec.probabilities.p_bull:.0%}/{rec.probabilities.p_range:.0%}/{rec.probabilities.p_bear:.0%} | "
            f"Band=[{rec.L10_cal:.1f}, {rec.U90_cal:.1f}] ({rec.range_to_atr:.2f}x ATR)"
        )
    return "\n".join(lines)
```

Create `scripts/run_kronos_forecast.py`:

```python
"""CLI entrypoint for Stage A PREDICT_ONLY Kronos intraday forecasts (NSE + MCX)."""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ml.kronos_intraday.contracts import SESSION_SPECS
from ml.kronos_intraday.session_clock import resolve_session_window

IST = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("scripts.run_kronos_forecast")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage A Kronos intraday forecast (PREDICT_ONLY).")
    parser.add_argument("--session", choices=sorted(SESSION_SPECS.keys()), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-id", default="NeoQuasar/Kronos-small")
    parser.add_argument("--tokenizer-id", default="NeoQuasar/Kronos-Tokenizer-base")
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--check-window", action="store_true", help="Print resolved IST/DST session window and exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    now_ist = datetime.now(IST)
    window = resolve_session_window(args.session, now_ist.date())
    out_file = args.output_dir / f"kronos_forecast_{args.session.lower()}.json"
    logger.info(
        "Resolved %s window for %s: trigger=%s square_off=%s pred_len=%d -> %s",
        window.session,
        window.trade_date.isoformat(),
        window.trigger_ist.isoformat(),
        window.square_off_ist.isoformat(),
        window.pred_len,
        out_file,
    )
    if args.check_window:
        return 0
    raise SystemExit(
        "Live Kite + GPU Kronos wiring ready once [ml] extras (`torch`, `shiyu-coder/Kronos`) "
        "and pre-market historical cache are provisioned. Pass --check-window to verify schedule."
    )


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests, CLI smoke check, and static checks**

Run:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_kronos_pipeline_and_cli.py -v
.venv\Scripts\python.exe scripts\run_kronos_forecast.py --session MCX_EVE --check-window
.venv\Scripts\python.exe -m ruff check ml scripts/run_kronos_forecast.py tests/test_kronos_pipeline_and_cli.py
.venv\Scripts\python.exe -m mypy ml scripts/run_kronos_forecast.py
```
Expected: PASS, CLI prints resolved DST/Std window cleanly, 0 ruff/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/signal_aggregator.py ml/kronos_intraday/formatter.py scripts/run_kronos_forecast.py tests/test_kronos_pipeline_and_cli.py
git commit -m "feat(kronos): add signal aggregator, Telegram HTML formatter, and PREDICT_ONLY CLI"
```

---

### Task 10: Chronological Walk-Forward `finetune_csv` Exporter (Separate NSE & MCX Pools)

**Files:**
- Create: `ml/kronos_intraday/finetune_prep.py`
- Test: `tests/test_kronos_finetune_prep.py`

**Interfaces:**
- Consumes: `KRONOS_COLUMNS` from `ml.kronos_intraday.contracts`.
- Produces:
  - `SplitSummary` dataclass (`train_rows: int`, `val_rows: int`, `test_rows: int`, `purge_gap_days: int`)
  - `export_finetune_csv_pool(symbol_frames: dict[str, pd.DataFrame], output_dir: Path, pool_name: str, val_start: date, test_start: date, purge_days: int = 1) -> SplitSummary` (writes purged chronological `train.csv`, `val.csv`, `test.csv` with `timestamps,open,high,low,close,volume,amount` so zero date leakage can occur across splits)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kronos_finetune_prep.py`:

```python
from datetime import date, datetime, timedelta
from pathlib import Path
import pandas as pd

from ml.kronos_intraday.finetune_prep import export_finetune_csv_pool


def test_export_finetune_csv_pool_enforces_chronological_purge(tmp_path: Path):
    dates = [datetime(2026, 1, 1, 9, 15) + timedelta(days=i) for i in range(10)]
    df = pd.DataFrame(
        {
            "timestamps": dates,
            "open": [100.0] * 10,
            "high": [102.0] * 10,
            "low": [99.0] * 10,
            "close": [101.0] * 10,
            "volume": [500.0] * 10,
            "amount": [50500.0] * 10,
        }
    )
    summary = export_finetune_csv_pool(
        symbol_frames={"RELIANCE": df},
        output_dir=tmp_path,
        pool_name="nse_15m",
        val_start=date(2026, 1, 6),
        test_start=date(2026, 1, 9),
        purge_days=1,
    )
    # Train must stop strictly before val_start - 1 day (<= Jan 4 -> 4 rows: Jan 1..4)
    # Val runs Jan 6..7 (2 rows, purged before Jan 9)
    # Test runs Jan 9..10 (2 rows)
    assert summary.train_rows == 4
    assert summary.val_rows == 2
    assert summary.test_rows == 2
    assert (tmp_path / "nse_15m" / "train.csv").exists()
    assert (tmp_path / "nse_15m" / "val.csv").exists()
    assert (tmp_path / "nse_15m" / "test.csv").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_kronos_finetune_prep.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ml/kronos_intraday/finetune_prep.py`**

```python
"""Purged chronological CSV exporter for Kronos finetune_csv (separate NSE and MCX pools)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd

from ml.kronos_intraday.contracts import KRONOS_COLUMNS

FINETUNE_COLUMNS: tuple[str, ...] = ("timestamps",) + KRONOS_COLUMNS


@dataclass(frozen=True)
class SplitSummary:
    train_rows: int
    val_rows: int
    test_rows: int
    purge_gap_days: int


def export_finetune_csv_pool(
    symbol_frames: Dict[str, pd.DataFrame],
    output_dir: Path,
    pool_name: str,
    val_start: date,
    test_start: date,
    purge_days: int = 1,
) -> SplitSummary:
    """Exports purged chronological train/val/test CSV files with zero cross-split leakage."""
    if not (val_start < test_start):
        raise ValueError("val_start must be strictly earlier than test_start")

    train_end = val_start - timedelta(days=purge_days)
    val_end = test_start - timedelta(days=purge_days)

    train_parts: List[pd.DataFrame] = []
    val_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []

    for sym, raw_df in sorted(symbol_frames.items()):
        df = raw_df.copy()
        if "timestamps" not in df.columns and "date" in df.columns:
            df = df.rename(columns={"date": "timestamps"})
        missing = [c for c in FINETUNE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Symbol {sym} missing required finetune columns: {missing}")

        ts = pd.to_datetime(df["timestamps"])
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        df["timestamps"] = ts
        df = df[list(FINETUNE_COLUMNS)].sort_values("timestamps")
        d_col = df["timestamps"].dt.date

        train_parts.append(df[d_col < train_end])
        val_parts.append(df[(d_col >= val_start) & (d_col < val_end)])
        test_parts.append(df[d_col >= test_start])

    pool_dir = output_dir / pool_name
    pool_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame(columns=list(FINETUNE_COLUMNS))
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else pd.DataFrame(columns=list(FINETUNE_COLUMNS))
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=list(FINETUNE_COLUMNS))

    train_df.to_csv(pool_dir / "train.csv", index=False)
    val_df.to_csv(pool_dir / "val.csv", index=False)
    test_df.to_csv(pool_dir / "test.csv", index=False)

    return SplitSummary(
        train_rows=len(train_df),
        val_rows=len(val_df),
        test_rows=len(test_df),
        purge_gap_days=purge_days,
    )
```

- [ ] **Step 4: Run full Stage A test suite & static verification gate**

Run:
```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy ml scripts/run_kronos_forecast.py
```
Expected: All existing + new Stage A tests PASS, `ruff` 0 errors, `mypy` 0 errors.

- [ ] **Step 5: Commit**

```powershell
git add ml/kronos_intraday/finetune_prep.py tests/test_kronos_finetune_prep.py
git commit -m "feat(kronos): add purged chronological finetune_csv exporter for NSE and MCX pools"
```

---

## Follow-Up Plan (Out of Scope Here)
Once Stage A runs cleanly in `PREDICT_ONLY` soak across NSE (`10:00`) and MCX (`10:00` Day + `18:30/19:15` Evening), author **Plan 2 (`docs/superpowers/plans/YYYY-MM-DD-kronos-intraday-stage-b-execution.md`)** covering `strategy/kronos_intraday_desk/` (`forecast_reader.py`, `greeks_chain.py`, `spread_sizer.py`, `spread_executor.py`, `mcx_calendar.py`, `desk.py`, `scripts/run_kronos_desk.py`) with zero PyTorch runtime imports.
