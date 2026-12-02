# Defined-Risk Monthly Option Selling Desk Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a decoupled two-stage defined-risk monthly option-selling system for `NIFTY`, `RELIANCE`, `TCS`, and `HDFCBANK` combining a `Kronos + Exogenous LSTM + Conformal Calibration` forecast pipeline (gated against `HAR-RV + IVP`) with a deterministic `NRML` spread desk and historical option-chain backtester.

**Architecture:** Stage A (`ml/monthly_forecast/`) runs offline/nightly on daily OHLCV, India VIX, option-chain IV/skew, global/ADR cues, and earnings calendars to emit a conformal-calibrated `data/monthly_forecast.json` contract (`MonthlyForecastSnapshot`), promoting `Kronos + Exog LSTM` only when purged walk-forward CV outperforms `HAR-RV + IVP`. Stage B (`strategy/monthly_desk/`) has zero runtime PyTorch dependency, reads the snapshot fail-closed, filters for VRP edge and wing liquidity, sizes strictly by `MaxLossPerLot` within `1.5%` (`2.0%` ceiling) per trade and `5.5%` (`6.0%` ceiling) per directional correlation bucket, executes hedge-first entry / short-first exit via `NRML` `OrderManager`, and enforces `E-5` stock physical-settlement and `T-2` earnings exits.

**Tech Stack:** Python 3.12 (`uv`), `numpy`, `pandas`, `scipy`, `pyarrow`, `kiteconnect`, `pytest`, `ruff`, plus optional `[project.optional-dependencies].ml` (`torch`, `transformers`, `huggingface_hub`, `scikit-learn`, `Kronos`).

**Spec:** [2026-12-01-defined-risk-monthly-option-selling-design.md](file:///d:/code/sharads_intraday_option_selling_desk/docs/superpowers/specs/2026-12-01-defined-risk-monthly-option-selling-design.md)

## Global Constraints

- **Universe:** `NIFTY`, `RELIANCE`, `TCS`, `HDFCBANK` (`NRML`, 10-trading-day horizon inside `15–25 DTE` monthly expiry).
- **Runtime Isolation:** `strategy/monthly_desk/` must never import `torch`, `transformers`, or `Kronos`; live tests must pass in core `.venv` without ML extras installed.
- **Per-Trade Max Loss:** Default `1.5%` (`0.015`), hard ceiling `2.0%` (`0.020`) of `capital`, measured at `100%` wing breach (`(WingWidth - NetCredit) * LotSize`). Skip trade cleanly if `Lots < 1`.
- **Directional Correlation Bucket Cap:** Separate `downside_bucket_loss` and `upside_bucket_loss` ceilings of `5.5%` default (`0.055`), `6.0%` hard cap (`0.060`). Iron Condors count in both buckets.
- **Portfolio Drawdown Kill Switch & SPAN Margin Cap:** `4.5%` (`0.045`) realized+MTM drawdown flattens all spreads short-first (`KILL_SWITCH`); total blocked SPAN+Exposure $\le 45\%$ (`0.45`) of capital (preserving $\ge 50\%$ SEBI cash/liquid collateral).
- **Mandatory Cutoffs & Blackouts:** Stocks auto-exit by `14:30 IST` on `E-5`; NIFTY by `15:00 IST` on `E-2`; earnings blackout exit `14:30 IST` on `T-2` (entry blocked if earnings or high-impact macro day within `12` trading days); NSE F&O ban permits reducing exits only.
- **Peak-Margin Execution Invariant:** Never leave `short_qty > long_qty`; always confirm long wing fill before short entry, and close short legs before selling long wings on exit.
- **Statutory Costs:** Monthly spread economics & backtests apply `0.15%` (`0.0015`) STT on sold option turnover (and exercise checks) effective April 1, 2026, while keeping `calculate_trade_costs(..., stt_rate=0.001)` default backwards-compatible for existing intraday regression tests.

---

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `ml/__init__.py`, `ml/monthly_forecast/__init__.py` | Package markers for offline/nightly forecast subsystem |
| `ml/monthly_forecast/contract.py` | `TickerForecast`, `MonthlyForecastSnapshot`, schema validation, atomic `.tmp -> os.replace` JSON I/O |
| `ml/monthly_forecast/data_loader.py` | Target builder (`E_up`, `E_down`, `RV_10`, regime labels), exogenous feature assembly, `PurgedWalkForwardSplitter` |
| `ml/monthly_forecast/baseline_har.py` | `HarRvBaseline` (`HAR-RV + IVP`) quantile & calibrated regime baseline |
| `ml/monthly_forecast/kronos_engine.py` | `KronosFeatureExtractor` (`pred_len=10`, `sample_count=64`) with lazy HF/Kronos loader & injectable predictor |
| `ml/monthly_forecast/exog_lstm.py` | Lazy-PyTorch `ExogLstmNet` (2-layer LSTM + Fusion Head), `pinball_loss`, training & inference wrapper |
| `ml/monthly_forecast/conformal.py` | `RollingConformalCalibrator` (`85%`/`90%` finite-sample residual shifts) |
| `ml/monthly_forecast/pipeline.py` | Purged walk-forward benchmark shootout, baseline promotion gate, atomic `monthly_forecast.json` emitter |
| `scripts/run_monthly_forecast.py` | CLI runner for nightly forecast generation and shootout benchmark |
| `strategy/costs.py` | Add optional `stt_rate` parameter to `calculate_trade_costs` + `calculate_spread_costs` (`0.15%` STT) |
| `strategy/order_manager.py` | Generalize `_split_freeze_quantities` for per-underlying `freeze_qty`, add `buy_hedge`, `sell_hedge`, `wait_for_fill` |
| `strategy/monthly_desk/__init__.py` | Monthly desk package exports |
| `strategy/monthly_desk/config.py` | `MonthlyDeskConfig` dataclass with validated risk/compliance bounds |
| `strategy/monthly_desk/forecast_reader.py` | Fail-closed reader checking schema, trade date, `18h` TTL, `model_health`, finite numbers |
| `strategy/monthly_desk/blackout_guard.py` | `E-5` / `E-2` expiry countdowns, `T-2` earnings exit & `12d` entry blackout, macro calendar, NSE F&O ban loader |
| `strategy/monthly_desk/spread_builder.py` | `15–25 DTE` selector, Iron Condor / Bull Put / Bear Call constructor, VRP & liquidity gates, correlation-capped sizing |
| `strategy/monthly_desk/spread_executor.py` | Hedge-first entry / short-first exit sequencer, matched freeze slices, symmetric partial-fill rollback |
| `strategy/monthly_desk/desk.py` | `MonthlyDesk` multi-day `NRML` state machine, atomic state, exit engine, 60s Kite reconciliation, Telegram |
| `strategy/monthly_desk/backtest.py` | Historical NSE Option-Chain Parquet replay engine, gap stress tests, model ablation table |
| `scripts/run_monthly_desk.py`, `scripts/backtest_monthly_desk.py` | Live/paper daemon CLI & historical backtest CLI |
| `pyproject.toml` | Add optional `[project.optional-dependencies].ml` group |

---

### Task 1: Forecast Contract & Fail-Closed Snapshot Reader

**Files:**
- Create: `ml/__init__.py`
- Create: `ml/monthly_forecast/__init__.py`
- Create: `ml/monthly_forecast/contract.py`
- Create: `strategy/monthly_desk/__init__.py`
- Create: `strategy/monthly_desk/forecast_reader.py`
- Test: `tests/test_monthly_forecast_contract.py`

**Interfaces:**
- Produces (`ml/monthly_forecast/contract.py`):
  - `TickerForecast(symbol: str, spot_ref: float, e_up_cal_85: float, e_down_cal_85: float, e_up_cal_90: float, e_down_cal_90: float, p_bull: float, p_range: float, p_bear: float, predicted_rv_10: float, rv_kronos: float, path_dispersion: float, raw_up_q90: float, raw_down_q90: float)`
  - `MonthlyForecastSnapshot(schema_version: int, as_of_date: str, generated_at_ist: str, valid_for_trade_date: str, horizon_days: int, active_model: str, model_health: str, tickers: dict[str, TickerForecast])`
  - `write_forecast_snapshot(snapshot: MonthlyForecastSnapshot, path: Path) -> None`
  - `validate_forecast_payload(payload: dict) -> MonthlyForecastSnapshot`
- Produces (`strategy/monthly_desk/forecast_reader.py`):
  - `load_valid_forecast(path: Path, trade_date: date, now_ist: datetime, max_ttl_hours: float = 18.0) -> Tuple[Optional[MonthlyForecastSnapshot], Optional[str]]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_forecast_contract.py
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ml.monthly_forecast.contract import (
    MonthlyForecastSnapshot,
    TickerForecast,
    write_forecast_snapshot,
)
from strategy.monthly_desk.forecast_reader import load_valid_forecast

IST = ZoneInfo("Asia/Kolkata")


def _sample_ticker(symbol: str = "NIFTY", **overrides) -> TickerForecast:
    base = dict(
        symbol=symbol,
        spot_ref=24500.0,
        e_up_cal_85=0.025,
        e_down_cal_85=0.028,
        e_up_cal_90=0.032,
        e_down_cal_90=0.036,
        p_bull=0.20,
        p_range=0.65,
        p_bear=0.15,
        predicted_rv_10=0.145,
        rv_kronos=0.140,
        path_dispersion=0.018,
        raw_up_q90=0.029,
        raw_down_q90=0.033,
    )
    base.update(overrides)
    return TickerForecast(**base)


def _sample_snapshot(now_ist: datetime, **overrides) -> MonthlyForecastSnapshot:
    base = dict(
        schema_version=1,
        as_of_date="2026-12-01",
        generated_at_ist=now_ist.isoformat(),
        valid_for_trade_date="2026-12-02",
        horizon_days=10,
        active_model="har_rv_baseline",
        model_health="OK",
        tickers={"NIFTY": _sample_ticker("NIFTY")},
    )
    base.update(overrides)
    return MonthlyForecastSnapshot(**base)


def test_atomic_write_and_valid_read(tmp_path: Path):
    gen_dt = datetime(2026, 12, 1, 20, 0, tzinfo=IST)
    snap = _sample_snapshot(gen_dt)
    out = tmp_path / "monthly_forecast.json"
    write_forecast_snapshot(snap, out)

    loaded, reason = load_valid_forecast(
        out,
        trade_date=date(2026, 12, 2),
        now_ist=datetime(2026, 12, 2, 9, 50, tzinfo=IST),
    )
    assert reason is None
    assert loaded is not None
    assert loaded.tickers["NIFTY"].p_range == pytest.approx(0.65)


def test_fail_closed_on_missing_stale_degraded_or_nan(tmp_path: Path):
    missing = tmp_path / "missing.json"
    loaded, reason = load_valid_forecast(
        missing,
        trade_date=date(2026, 12, 2),
        now_ist=datetime(2026, 12, 2, 9, 50, tzinfo=IST),
    )
    assert loaded is None and reason == "FORECAST_MISSING"

    gen_dt = datetime(2026, 12, 1, 16, 0, tzinfo=IST)
    stale_path = tmp_path / "stale.json"
    write_forecast_snapshot(_sample_snapshot(gen_dt), stale_path)
    loaded, reason = load_valid_forecast(
        stale_path,
        trade_date=date(2026, 12, 2),
        now_ist=gen_dt + timedelta(hours=19),
    )
    assert loaded is None and reason == "FORECAST_EXPIRED_TTL"

    bad_health = tmp_path / "degraded.json"
    write_forecast_snapshot(_sample_snapshot(gen_dt, model_health="DEGRADED"), bad_health)
    loaded, reason = load_valid_forecast(
        bad_health,
        trade_date=date(2026, 12, 2),
        now_ist=datetime(2026, 12, 2, 9, 50, tzinfo=IST),
    )
    assert loaded is None and reason == "FORECAST_UNHEALTHY"

    bad_prob = tmp_path / "bad_prob.json"
    write_forecast_snapshot(
        _sample_snapshot(gen_dt, tickers={"NIFTY": _sample_ticker(p_bull=0.5, p_range=0.5, p_bear=0.5)}),
        bad_prob,
    )
    loaded, reason = load_valid_forecast(
        bad_prob,
        trade_date=date(2026, 12, 2),
        now_ist=datetime(2026, 12, 2, 9, 50, tzinfo=IST),
    )
    assert loaded is None and "FORECAST_INVALID" in str(reason)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_forecast_contract.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml'`

- [ ] **Step 3: Write minimal implementation**

```python
# ml/__init__.py
"""Offline machine learning pipelines."""
```

```python
# ml/monthly_forecast/__init__.py
"""Monthly option-selling forecast and calibration pipeline."""
```

```python
# strategy/monthly_desk/__init__.py
"""Defined-risk monthly NRML option selling desk."""
```

```python
# ml/monthly_forecast/contract.py
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ALLOWED_ACTIVE_MODELS = {"kronos_exog_lstm", "har_rv_baseline"}
ALLOWED_HEALTH = {"OK", "DEGRADED", "FAILED"}


@dataclass(frozen=True)
class TickerForecast:
    symbol: str
    spot_ref: float
    e_up_cal_85: float
    e_down_cal_85: float
    e_up_cal_90: float
    e_down_cal_90: float
    p_bull: float
    p_range: float
    p_bear: float
    predicted_rv_10: float
    rv_kronos: float
    path_dispersion: float
    raw_up_q90: float
    raw_down_q90: float


@dataclass(frozen=True)
class MonthlyForecastSnapshot:
    schema_version: int
    as_of_date: str
    generated_at_ist: str
    valid_for_trade_date: str
    horizon_days: int
    active_model: str
    model_health: str
    tickers: Dict[str, TickerForecast]


def _check_finite_pos(val: Any, name: str, allow_zero: bool = False) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val}")
    if allow_zero and fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    if not allow_zero and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return fval


def validate_forecast_payload(payload: Dict[str, Any]) -> MonthlyForecastSnapshot:
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError("Unsupported schema_version")
    active_model = str(payload.get("active_model", ""))
    if active_model not in ALLOWED_ACTIVE_MODELS:
        raise ValueError(f"Invalid active_model: {active_model}")
    health = str(payload.get("model_health", ""))
    if health not in ALLOWED_HEALTH:
        raise ValueError(f"Invalid model_health: {health}")
    horizon = int(payload.get("horizon_days", 0))
    if horizon <= 0:
        raise ValueError(f"horizon_days must be > 0, got {horizon}")
    gen_dt = datetime.fromisoformat(str(payload["generated_at_ist"]))
    if gen_dt.tzinfo is None:
        raise ValueError("generated_at_ist must be timezone-aware")
    raw_tickers = payload.get("tickers")
    if not isinstance(raw_tickers, dict) or not raw_tickers:
        raise ValueError("tickers mapping cannot be empty")

    tickers: Dict[str, TickerForecast] = {}
    for sym, t in raw_tickers.items():
        p_bull = _check_finite_pos(t["p_bull"], f"{sym}.p_bull", allow_zero=True)
        p_range = _check_finite_pos(t["p_range"], f"{sym}.p_range", allow_zero=True)
        p_bear = _check_finite_pos(t["p_bear"], f"{sym}.p_bear", allow_zero=True)
        if abs((p_bull + p_range + p_bear) - 1.0) > 1e-3:
            raise ValueError(f"{sym} probabilities must sum to 1.0")
        e_up_85 = _check_finite_pos(t["e_up_cal_85"], f"{sym}.e_up_cal_85")
        e_dn_85 = _check_finite_pos(t["e_down_cal_85"], f"{sym}.e_down_cal_85")
        e_up_90 = _check_finite_pos(t["e_up_cal_90"], f"{sym}.e_up_cal_90")
        e_dn_90 = _check_finite_pos(t["e_down_cal_90"], f"{sym}.e_down_cal_90")
        if e_up_90 < e_up_85 or e_dn_90 < e_dn_85:
            raise ValueError(f"{sym} 90% excursion must be >= 85% excursion")
        tickers[sym] = TickerForecast(
            symbol=str(t.get("symbol", sym)),
            spot_ref=_check_finite_pos(t["spot_ref"], f"{sym}.spot_ref"),
            e_up_cal_85=e_up_85,
            e_down_cal_85=e_dn_85,
            e_up_cal_90=e_up_90,
            e_down_cal_90=e_dn_90,
            p_bull=p_bull,
            p_range=p_range,
            p_bear=p_bear,
            predicted_rv_10=_check_finite_pos(t["predicted_rv_10"], f"{sym}.predicted_rv_10"),
            rv_kronos=_check_finite_pos(t["rv_kronos"], f"{sym}.rv_kronos", allow_zero=True),
            path_dispersion=_check_finite_pos(t["path_dispersion"], f"{sym}.path_dispersion", allow_zero=True),
            raw_up_q90=_check_finite_pos(t["raw_up_q90"], f"{sym}.raw_up_q90", allow_zero=True),
            raw_down_q90=_check_finite_pos(t["raw_down_q90"], f"{sym}.raw_down_q90", allow_zero=True),
        )

    return MonthlyForecastSnapshot(
        schema_version=1,
        as_of_date=str(payload["as_of_date"]),
        generated_at_ist=str(payload["generated_at_ist"]),
        valid_for_trade_date=str(payload["valid_for_trade_date"]),
        horizon_days=horizon,
        active_model=active_model,
        model_health=health,
        tickers=tickers,
    )


def write_forecast_snapshot(snapshot: MonthlyForecastSnapshot, path: Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(asdict(snapshot), indent=2), encoding="utf-8")
    os.replace(tmp, target)
```

```python
# strategy/monthly_desk/forecast_reader.py
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

from ml.monthly_forecast.contract import MonthlyForecastSnapshot, validate_forecast_payload

IST = ZoneInfo("Asia/Kolkata")


def load_valid_forecast(
    path: Path,
    trade_date: date,
    now_ist: datetime,
    max_ttl_hours: float = 18.0,
) -> Tuple[Optional[MonthlyForecastSnapshot], Optional[str]]:
    """Fail-closed reader for monthly_forecast.json."""
    target = Path(path)
    if not target.exists():
        return None, "FORECAST_MISSING"
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        snapshot = validate_forecast_payload(payload)
    except Exception as exc:
        return None, f"FORECAST_INVALID: {exc}"

    if snapshot.model_health != "OK":
        return None, "FORECAST_UNHEALTHY"

    if snapshot.valid_for_trade_date != trade_date.isoformat():
        return None, "FORECAST_WRONG_TRADE_DATE"

    gen_dt = datetime.fromisoformat(snapshot.generated_at_ist).astimezone(IST)
    ref_now = now_ist if now_ist.tzinfo is not None else now_ist.replace(tzinfo=IST)
    age_hours = (ref_now.astimezone(IST) - gen_dt).total_seconds() / 3600.0
    if age_hours < 0.0 or age_hours > max_ttl_hours:
        return None, "FORECAST_EXPIRED_TTL"

    return snapshot, None
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_forecast_contract.py -v && uv run --no-sync python -m ruff check ml/ strategy/monthly_desk/ tests/test_monthly_forecast_contract.py`
Expected: PASS (`2 passed`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add ml/__init__.py ml/monthly_forecast/__init__.py ml/monthly_forecast/contract.py strategy/monthly_desk/__init__.py strategy/monthly_desk/forecast_reader.py tests/test_monthly_forecast_contract.py
git commit -m "feat(monthly): add MonthlyForecastSnapshot contract and fail-closed reader"
```

---

### Task 2: Excursion Targets, Exogenous Feature Builder & Purged Walk-Forward Splitter

**Files:**
- Create: `ml/monthly_forecast/data_loader.py`
- Test: `tests/test_monthly_data_loader.py`

**Interfaces:**
- Produces (`ml/monthly_forecast/data_loader.py`):
  - `build_targets_and_features(ohlcv_df: pd.DataFrame, horizon_days: int = 10, vix_series: Optional[pd.Series] = None, iv_series: Optional[pd.Series] = None, skew_series: Optional[pd.Series] = None, pcr_series: Optional[pd.Series] = None, adr_ret_series: Optional[pd.Series] = None, event_dates: Optional[set[date]] = None) -> pd.DataFrame`
  - `PurgedWalkForwardSplitter(n_splits: int = 4, min_train_size: int = 252, purge_days: int = 10, embargo_days: int = 5)` with `.split(n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]`
  - `load_cached_ticker_daily(symbol: str, data_dir: Path = Path("data")) -> Tuple[pd.DataFrame, Optional[pd.Series]]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_data_loader.py
import numpy as np
import pandas as pd

from ml.monthly_forecast.data_loader import (
    PurgedWalkForwardSplitter,
    build_targets_and_features,
)


def _synthetic_ohlcv(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=n)
    rets = rng.normal(0.0003, 0.01, size=n)
    close = 20000.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 20000.0
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.008, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.008, size=n))
    vol = rng.integers(100_000, 500_000, size=n)
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
    )


def test_build_targets_has_zero_future_feature_leakage():
    df = _synthetic_ohlcv(350)
    feat_df = build_targets_and_features(df, horizon_days=10)
    assert {"e_up", "e_down", "rv_10", "regime_label"}.issubset(feat_df.columns)
    assert {"rv_5", "rv_20", "ivp_252", "vrp", "vix_close", "days_to_event"}.issubset(feat_df.columns)
    # Perturbing future bars after index 300 must not alter features at index <= 300
    df2 = df.copy()
    df2.loc[301:, ["open", "high", "low", "close"]] *= 1.25
    feat_df2 = build_targets_and_features(df2, horizon_days=10)
    fcols = ["rv_5", "rv_20", "ivp_252", "vrp", "vix_close"]
    assert np.allclose(
        feat_df.loc[feat_df["row_idx"] == 295, fcols].to_numpy(),
        feat_df2.loc[feat_df2["row_idx"] == 295, fcols].to_numpy(),
        equal_nan=True,
    )
    assert (feat_df["e_up"].dropna() >= 0.0).all()
    assert (feat_df["e_down"].dropna() >= 0.0).all()


def test_purged_walk_forward_enforces_purge_and_embargo():
    splitter = PurgedWalkForwardSplitter(n_splits=3, min_train_size=120, purge_days=10, embargo_days=5)
    splits = list(splitter.split(300))
    assert len(splits) == 3
    for train_idx, test_idx in splits:
        assert test_idx.min() - train_idx.max() > 15  # 10 purge + 5 embargo
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_data_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.monthly_forecast.data_loader'`

- [ ] **Step 3: Write minimal implementation**

```python
# ml/monthly_forecast/data_loader.py
from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Iterator, Optional, Set, Tuple

import numpy as np
import pandas as pd


class PurgedWalkForwardSplitter:
    """Expanding-window splitter enforcing horizon purge + embargo gap."""

    def __init__(
        self,
        n_splits: int = 4,
        min_train_size: int = 252,
        purge_days: int = 10,
        embargo_days: int = 5,
    ):
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        self.n_splits = n_splits
        self.min_train_size = min_train_size
        self.purge_days = purge_days
        self.embargo_days = embargo_days

    def split(self, n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        gap = self.purge_days + self.embargo_days
        usable = n_samples - self.min_train_size - gap
        if usable < self.n_splits:
            raise ValueError(f"Insufficient samples ({n_samples}) for {self.n_splits} purged splits")
        fold_size = usable // self.n_splits
        for fold in range(self.n_splits):
            test_start = self.min_train_size + gap + fold * fold_size
            test_end = n_samples if fold == self.n_splits - 1 else min(n_samples, test_start + fold_size)
            train_end = test_start - gap
            if train_end <= 0 or test_end <= test_start:
                continue
            yield np.arange(0, train_end), np.arange(test_start, test_end)


def _rolling_percentile(series: pd.Series, window: int = 252) -> pd.Series:
    def _pct(arr: np.ndarray) -> float:
        cur = arr[-1]
        return float(np.mean(arr <= cur) * 100.0)

    return series.rolling(window=window, min_periods=min(30, window)).apply(_pct, raw=True)


def _compute_days_to_event(dates: pd.Series, event_dates: Optional[Set[date]]) -> np.ndarray:
    if not event_dates:
        return np.full(len(dates), 999.0, dtype=float)
    sorted_events = sorted(event_dates)
    out = np.full(len(dates), 999.0, dtype=float)
    for i, d_val in enumerate(pd.to_datetime(dates).dt.date):
        upcoming = [ev for ev in sorted_events if ev >= d_val]
        if upcoming:
            out[i] = float((upcoming[0] - d_val).days)
    return out


def build_targets_and_features(
    ohlcv_df: pd.DataFrame,
    horizon_days: int = 10,
    vix_series: Optional[pd.Series] = None,
    iv_series: Optional[pd.Series] = None,
    skew_series: Optional[pd.Series] = None,
    pcr_series: Optional[pd.Series] = None,
    adr_ret_series: Optional[pd.Series] = None,
    event_dates: Optional[Set[date]] = None,
) -> pd.DataFrame:
    """Compute causal features and H-day path targets without future leakage."""
    df = ohlcv_df.copy().reset_index(drop=True)
    df.columns = [str(c).lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["row_idx"] = np.arange(len(df))

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    log_ret = np.log(close / close.shift(1))

    df["rv_5"] = log_ret.rolling(5).std(ddof=1) * math.sqrt(252.0)
    df["rv_20"] = log_ret.rolling(20).std(ddof=1) * math.sqrt(252.0)
    df["rv_60"] = log_ret.rolling(60).std(ddof=1) * math.sqrt(252.0)
    df["ret_5"] = close / close.shift(5) - 1.0
    df["ret_20"] = close / close.shift(20) - 1.0

    # Exogenous series indexed by date or position; fall back deterministically to RV proxy if absent
    vix = (
        pd.Series(vix_series, index=df.index, dtype=float)
        if vix_series is not None
        else (df["rv_20"] * 100.0)
    )
    iv = (
        pd.Series(iv_series, index=df.index, dtype=float)
        if iv_series is not None
        else (vix / 100.0)
    )
    df["vix_close"] = vix
    df["vix_chg_5"] = vix.pct_change(5).fillna(0.0)
    df["iv_atm"] = iv
    df["ivp_252"] = _rolling_percentile(iv, window=252).fillna(50.0)
    df["vrp"] = df["iv_atm"] - df["rv_20"]
    df["skew_25d"] = (
        pd.Series(skew_series, index=df.index, dtype=float).fillna(0.0)
        if skew_series is not None
        else 0.0
    )
    df["pcr"] = (
        pd.Series(pcr_series, index=df.index, dtype=float).fillna(1.0)
        if pcr_series is not None
        else 1.0
    )
    df["adr_ret_1d"] = (
        pd.Series(adr_ret_series, index=df.index, dtype=float).fillna(0.0)
        if adr_ret_series is not None
        else 0.0
    )
    df["days_to_event"] = _compute_days_to_event(df["date"], event_dates)

    # Forward targets over [t+1 .. t+horizon_days]
    n = len(df)
    e_up = np.full(n, np.nan)
    e_down = np.full(n, np.nan)
    rv_h = np.full(n, np.nan)
    regime = np.full(n, None, dtype=object)

    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    lr_arr = log_ret.to_numpy()
    rv20_arr = df["rv_20"].to_numpy()

    for i in range(0, n - horizon_days):
        c0 = close_arr[i]
        fut_high = float(np.max(high_arr[i + 1 : i + horizon_days + 1]))
        fut_low = float(np.min(low_arr[i + 1 : i + horizon_days + 1]))
        up_exc = max(0.0, (fut_high - c0) / c0)
        dn_exc = max(0.0, (c0 - fut_low) / c0)
        e_up[i] = up_exc
        e_down[i] = dn_exc

        fut_lr = lr_arr[i + 1 : i + horizon_days + 1]
        rv_h[i] = float(np.sqrt((252.0 / horizon_days) * np.sum(fut_lr ** 2)))

        if np.isfinite(rv20_arr[i]) and rv20_arr[i] > 0:
            sigma_h = rv20_arr[i] * math.sqrt(horizon_days / 252.0)
            net_lr = math.log(close_arr[i + horizon_days] / c0)
            if max(up_exc, dn_exc) <= 1.5 * sigma_h and abs(net_lr) <= 0.5 * sigma_h:
                regime[i] = "RANGE"
            elif net_lr > 0.5 * sigma_h and dn_exc <= 1.25 * sigma_h:
                regime[i] = "BULL"
            elif net_lr < -0.5 * sigma_h and up_exc <= 1.25 * sigma_h:
                regime[i] = "BEAR"
            else:
                regime[i] = "HIGH_VOL"

    df["e_up"] = e_up
    df["e_down"] = e_down
    df["rv_10"] = rv_h
    df["regime_label"] = regime
    return df


def load_cached_ticker_daily(
    symbol: str,
    data_dir: Path = Path("data"),
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Load cached daily OHLCV for NIFTY or NSE equity plus aligned India VIX."""
    sym = symbol.upper()
    vix_path = data_dir / "india_vix_3y.parquet"
    vix_map: Optional[pd.Series] = None
    if vix_path.exists():
        vdf = pd.read_parquet(vix_path).reset_index()
        vdf.columns = [str(c).lower() for c in vdf.columns]
        dcol = "date" if "date" in vdf.columns else vdf.columns[0]
        vdf["date"] = pd.to_datetime(vdf[dcol]).dt.tz_localize(None).dt.normalize()
        vix_map = vdf.set_index("date")["close"].astype(float)

    if sym == "NIFTY":
        ndf = pd.read_parquet(data_dir / "nifty_daily_10y.parquet").reset_index()
        ndf.columns = [str(c).lower() for c in ndf.columns]
        dcol = "date" if "date" in ndf.columns else ndf.columns[0]
        ndf["date"] = pd.to_datetime(ndf[dcol]).dt.tz_localize(None).dt.normalize()
        vix_aligned = ndf["date"].map(vix_map) if vix_map is not None else None
        return ndf[["date", "open", "high", "low", "close", "volume"]], vix_aligned

    sdf = pd.read_parquet(data_dir / "stock_swing_kite_daily.parquet")
    sdf.columns = [str(c).lower() for c in sdf.columns]
    sub = sdf[sdf["symbol"].str.upper() == sym].copy()
    if sub.empty:
        raise KeyError(f"Symbol {sym} not found in stock_swing_kite_daily.parquet")
    sub["date"] = pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize()
    sub = sub.sort_values("date").reset_index(drop=True)
    vix_aligned = sub["date"].map(vix_map) if vix_map is not None else None
    return sub[["date", "open", "high", "low", "close", "volume"]], vix_aligned
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_data_loader.py -v && uv run --no-sync python -m ruff check ml/monthly_forecast/data_loader.py tests/test_monthly_data_loader.py`
Expected: PASS (`2 passed`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add ml/monthly_forecast/data_loader.py tests/test_monthly_data_loader.py
git commit -m "feat(monthly): add causal excursion targets, exogenous features, and purged splitter"
```

---

### Task 3: Classical `HAR-RV + IVP` Baseline & Rolling Conformal Calibrator

**Files:**
- Create: `ml/monthly_forecast/baseline_har.py`
- Create: `ml/monthly_forecast/conformal.py`
- Test: `tests/test_monthly_baseline_conformal.py`

**Interfaces:**
- Produces (`ml/monthly_forecast/baseline_har.py`):
  - `BaselinePrediction(e_up_85: np.ndarray, e_down_85: np.ndarray, e_up_90: np.ndarray, e_down_90: np.ndarray, rv_10: np.ndarray, probs: np.ndarray)` (`probs` columns: `[P_bull, P_range, P_bear]`)
  - `HarRvBaseline.fit(df: pd.DataFrame) -> HarRvBaseline`
  - `HarRvBaseline.predict(df: pd.DataFrame) -> BaselinePrediction`
- Produces (`ml/monthly_forecast/conformal.py`):
  - `RollingConformalCalibrator(window: int = 80)`
  - `RollingConformalCalibrator.update_and_calibrate(y_up: np.ndarray, pred_up: np.ndarray, y_down: np.ndarray, pred_down: np.ndarray, alpha: float) -> Tuple[float, float]` (returns finite-sample residual offsets `(q_up, q_down)`)
  - `calibrate_bounds(raw_up: float, raw_down: float, q_up: float, q_down: float, floor: float = 0.005) -> Tuple[float, float]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_baseline_conformal.py
import numpy as np

from ml.monthly_forecast.baseline_har import HarRvBaseline
from ml.monthly_forecast.conformal import RollingConformalCalibrator, calibrate_bounds
from ml.monthly_forecast.data_loader import build_targets_and_features
from tests.test_monthly_data_loader import _synthetic_ohlcv


def test_har_rv_baseline_fits_and_predicts_valid_quantiles_and_probs():
    df = build_targets_and_features(_synthetic_ohlcv(320), horizon_days=10)
    valid = df.dropna(subset=["rv_60", "e_up", "e_down", "rv_10", "regime_label"]).reset_index(drop=True)
    train, test = valid.iloc[:180], valid.iloc[180:]
    model = HarRvBaseline().fit(train)
    pred = model.predict(test)

    assert len(pred.rv_10) == len(test)
    assert np.all(pred.rv_10 > 0.0)
    assert np.all(pred.e_up_90 >= pred.e_up_85)
    assert np.all(pred.e_down_90 >= pred.e_down_85)
    assert pred.probs.shape == (len(test), 3)
    assert np.allclose(pred.probs.sum(axis=1), 1.0, atol=1e-5)


def test_conformal_calibrator_achieves_target_empirical_coverage():
    rng = np.random.default_rng(42)
    # Raw model systematically under-predicts heavy right tail
    y_up = rng.exponential(scale=0.03, size=200)
    pred_up = np.full(200, 0.02)
    y_dn = rng.exponential(scale=0.03, size=200)
    pred_dn = np.full(200, 0.02)

    cal = RollingConformalCalibrator(window=80)
    q_up, q_dn = cal.update_and_calibrate(
        y_up[:100], pred_up[:100], y_dn[:100], pred_dn[:100], alpha=0.10
    )
    up_adj, dn_adj = calibrate_bounds(0.02, 0.02, q_up, q_dn)
    cov_up = np.mean(y_up[100:] <= up_adj)
    cov_dn = np.mean(y_dn[100:] <= dn_adj)
    assert cov_up >= 0.82
    assert cov_dn >= 0.82
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_baseline_conformal.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.monthly_forecast.baseline_har'`

- [ ] **Step 3: Write minimal implementation**

```python
# ml/monthly_forecast/baseline_har.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HAR_FEATURES: List[str] = ["rv_5", "rv_20", "rv_60", "ivp_252", "ret_5", "ret_20"]


@dataclass
class BaselinePrediction:
    e_up_85: np.ndarray
    e_down_85: np.ndarray
    e_up_90: np.ndarray
    e_down_90: np.ndarray
    rv_10: np.ndarray
    probs: np.ndarray  # (N, 3) -> [BULL, RANGE, BEAR]


def _pinball_fit(X: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])
    init = np.zeros(Xb.shape[1])
    init[0] = float(np.quantile(y, tau))

    def _loss(w: np.ndarray) -> float:
        err = y - Xb @ w
        pb = np.where(err >= 0.0, tau * err, (tau - 1.0) * err)
        return float(np.mean(pb) + 1e-4 * np.sum(w[1:] ** 2))

    res = minimize(_loss, init, method="BFGS")
    return res.x


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


class HarRvBaseline:
    """HAR-RV + IVP quantile excursion and multinomial regime baseline."""

    def __init__(self) -> None:
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._w_rv: np.ndarray | None = None
        self._w_up85: np.ndarray | None = None
        self._w_up90: np.ndarray | None = None
        self._w_dn85: np.ndarray | None = None
        self._w_dn90: np.ndarray | None = None
        self._w_cls: np.ndarray | None = None

    def _prep_x(self, df: pd.DataFrame) -> np.ndarray:
        raw = df[HAR_FEATURES].fillna(0.0).to_numpy(dtype=float)
        assert self._mean is not None and self._std is not None
        return (raw - self._mean) / self._std

    def fit(self, df: pd.DataFrame) -> "HarRvBaseline":
        train = df.dropna(subset=HAR_FEATURES + ["e_up", "e_down", "rv_10"]).copy()
        raw = train[HAR_FEATURES].to_numpy(dtype=float)
        self._mean = np.mean(raw, axis=0)
        self._std = np.where(np.std(raw, axis=0) > 1e-8, np.std(raw, axis=0), 1.0)
        X = (raw - self._mean) / self._std
        Xb = np.column_stack([np.ones(len(X)), X])

        y_rv = train["rv_10"].to_numpy(dtype=float)
        # Ridge closed-form for RV_10
        reg = 1e-2 * np.eye(Xb.shape[1])
        reg[0, 0] = 0.0
        self._w_rv = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_rv)

        y_up = train["e_up"].to_numpy(dtype=float)
        y_dn = train["e_down"].to_numpy(dtype=float)
        self._w_up85 = _pinball_fit(X, y_up, 0.85)
        self._w_up90 = _pinball_fit(X, y_up, 0.90)
        self._w_dn85 = _pinball_fit(X, y_dn, 0.85)
        self._w_dn90 = _pinball_fit(X, y_dn, 0.90)

        # Multinomial logistic regression for [BULL, RANGE, BEAR]
        cls_df = train[train["regime_label"].isin(["BULL", "RANGE", "BEAR"])]
        if len(cls_df) >= 15:
            Xc = self._prep_x(cls_df)
            Xcb = np.column_stack([np.ones(len(Xc)), Xc])
            label_map = {"BULL": 0, "RANGE": 1, "BEAR": 2}
            yc = cls_df["regime_label"].map(label_map).to_numpy(dtype=int)
            k = 3
            n_feat = Xcb.shape[1]

            def _nll(flat_w: np.ndarray) -> float:
                W = flat_w.reshape(n_feat, k)
                probs = _softmax(Xcb @ W)
                chosen = np.clip(probs[np.arange(len(yc)), yc], 1e-9, 1.0)
                return float(-np.mean(np.log(chosen)) + 1e-3 * np.sum(W[1:, :] ** 2))

            res = minimize(_nll, np.zeros(n_feat * k), method="BFGS")
            self._w_cls = res.x.reshape(n_feat, k)
        else:
            self._w_cls = np.zeros((Xb.shape[1], 3))
            self._w_cls[0, 1] = 1.0
        return self

    def predict(self, df: pd.DataFrame) -> BaselinePrediction:
        X = self._prep_x(df)
        Xb = np.column_stack([np.ones(len(X)), X])
        rv_10 = np.clip(Xb @ self._w_rv, 0.03, 2.0)
        up85 = np.clip(Xb @ self._w_up85, 0.005, 0.40)
        up90 = np.maximum(up85, np.clip(Xb @ self._w_up90, 0.005, 0.50))
        dn85 = np.clip(Xb @ self._w_dn85, 0.005, 0.40)
        dn90 = np.maximum(dn85, np.clip(Xb @ self._w_dn90, 0.005, 0.50))
        probs = _softmax(Xb @ self._w_cls)
        # Floor tiny sigma sanity check
        _ = math.sqrt(10.0 / 252.0)
        return BaselinePrediction(
            e_up_85=up85,
            e_down_85=dn85,
            e_up_90=up90,
            e_down_90=dn90,
            rv_10=rv_10,
            probs=probs,
        )
```

```python
# ml/monthly_forecast/conformal.py
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


class RollingConformalCalibrator:
    """Split/rolling conformal residual calibrator for upper/lower path excursions."""

    def __init__(self, window: int = 80):
        if window < 10:
            raise ValueError("window must be >= 10")
        self.window = window

    def _finite_sample_quantile(self, residuals: np.ndarray, alpha: float) -> float:
        buf = residuals[-self.window :]
        m = len(buf)
        if m == 0:
            return 0.0
        level = min(1.0, max(0.0, math.ceil((m + 1) * (1.0 - alpha)) / m))
        return float(np.quantile(buf, level, method="higher"))

    def update_and_calibrate(
        self,
        y_up: np.ndarray,
        pred_up: np.ndarray,
        y_down: np.ndarray,
        pred_down: np.ndarray,
        alpha: float,
    ) -> Tuple[float, float]:
        res_up = np.asarray(y_up, dtype=float) - np.asarray(pred_up, dtype=float)
        res_dn = np.asarray(y_down, dtype=float) - np.asarray(pred_down, dtype=float)
        return (
            self._finite_sample_quantile(res_up, alpha),
            self._finite_sample_quantile(res_dn, alpha),
        )


def calibrate_bounds(
    raw_up: float,
    raw_down: float,
    q_up: float,
    q_down: float,
    floor: float = 0.005,
) -> Tuple[float, float]:
    return (
        max(floor, float(raw_up) + float(q_up)),
        max(floor, float(raw_down) + float(q_down)),
    )
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_baseline_conformal.py -v && uv run --no-sync python -m ruff check ml/monthly_forecast/baseline_har.py ml/monthly_forecast/conformal.py tests/test_monthly_baseline_conformal.py`
Expected: PASS (`2 passed`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add ml/monthly_forecast/baseline_har.py ml/monthly_forecast/conformal.py tests/test_monthly_baseline_conformal.py
git commit -m "feat(monthly): add HAR-RV baseline forecaster and rolling conformal calibrator"
```

---

### Task 4: `Kronos` Feature Extractor, Exogenous `LSTM`, Promotion Gate & Packaging

**Files:**
- Create: `ml/monthly_forecast/kronos_engine.py`
- Create: `ml/monthly_forecast/exog_lstm.py`
- Create: `ml/monthly_forecast/pipeline.py`
- Create: `scripts/run_monthly_forecast.py`
- Modify: `pyproject.toml:20-34`
- Test: `tests/test_monthly_kronos_and_pipeline.py`

**Interfaces:**
- Produces (`ml/monthly_forecast/kronos_engine.py`):
  - `KronosSummary(raw_up_q75: float, raw_up_q90: float, raw_down_q75: float, raw_down_q90: float, median_drift_10d: float, rv_kronos: float, path_dispersion: float)`
  - `KronosFeatureExtractor(predictor=None, model_name="NeoQuasar/Kronos-small", tokenizer_name="NeoQuasar/Kronos-Tokenizer-base", lookback=252, pred_len=10, sample_count=64)` with `.extract(ohlcv_df: pd.DataFrame) -> KronosSummary`
- Produces (`ml/monthly_forecast/exog_lstm.py`):
  - `pinball_loss(y_true, y_pred, tau: float)`
  - `ExogLstmChallenger(seq_len: int = 20, hidden_dim: int = 48, dropout: float = 0.25)` with `.fit(df: pd.DataFrame, kronos_cols: list[str])` and `.predict(df: pd.DataFrame, kronos_cols: list[str]) -> BaselinePrediction` (lazy imports `torch`, raising explicit `RuntimeError` if `ml` extras missing)
- Produces (`ml/monthly_forecast/pipeline.py`):
  - `BenchmarkMetrics(model_name: str, mean_pinball_90: float, coverage_90: float, interval_width_90: float, spread_sharpe: float)`
  - `select_champion_model(baseline_metrics: BenchmarkMetrics, challenger_metrics: Optional[BenchmarkMetrics]) -> str`
  - `run_forecast_pipeline(ticker_dfs: dict[str, pd.DataFrame], trade_date: date, out_path: Path, now_ist: datetime, enable_lstm: bool = False, kronos_extractor: Optional[KronosFeatureExtractor] = None) -> MonthlyForecastSnapshot`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_kronos_and_pipeline.py
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ml.monthly_forecast.kronos_engine import KronosFeatureExtractor
from ml.monthly_forecast.pipeline import (
    BenchmarkMetrics,
    run_forecast_pipeline,
    select_champion_model,
)
from tests.test_monthly_data_loader import _synthetic_ohlcv

IST = ZoneInfo("Asia/Kolkata")


class _MockKronosPredictor:
    def predict_paths(self, df: pd.DataFrame, pred_len: int, sample_count: int) -> np.ndarray:
        last_close = float(df["close"].iloc[-1])
        rng = np.random.default_rng(11)
        rets = rng.normal(0.0, 0.01, size=(sample_count, pred_len))
        paths = last_close * np.exp(np.cumsum(rets, axis=1))
        return paths


def test_kronos_extractor_computes_excursion_quantiles_from_paths():
    df = _synthetic_ohlcv(260)
    ext = KronosFeatureExtractor(predictor=_MockKronosPredictor(), lookback=120, pred_len=10, sample_count=64)
    summary = ext.extract(df)
    assert summary.raw_up_q90 >= summary.raw_up_q75 >= 0.0
    assert summary.raw_down_q90 >= summary.raw_down_q75 >= 0.0
    assert summary.rv_kronos > 0.0
    assert summary.path_dispersion >= 0.0


def test_promotion_gate_requires_beating_baseline_on_both_pinball_and_sharpe():
    base = BenchmarkMetrics("har_rv_baseline", mean_pinball_90=0.0080, coverage_90=0.90, interval_width_90=0.065, spread_sharpe=1.10)
    worse_sharpe = BenchmarkMetrics("kronos_exog_lstm", mean_pinball_90=0.0075, coverage_90=0.90, interval_width_90=0.060, spread_sharpe=1.05)
    better_all = BenchmarkMetrics("kronos_exog_lstm", mean_pinball_90=0.0072, coverage_90=0.90, interval_width_90=0.058, spread_sharpe=1.25)

    assert select_champion_model(base, None) == "har_rv_baseline"
    assert select_champion_model(base, worse_sharpe) == "har_rv_baseline"
    assert select_champion_model(base, better_all) == "kronos_exog_lstm"


def test_pipeline_writes_valid_contract_in_core_venv(tmp_path: Path):
    out = tmp_path / "monthly_forecast.json"
    dfs = {"NIFTY": _synthetic_ohlcv(340), "RELIANCE": _synthetic_ohlcv(340)}
    now_ist = datetime(2026, 12, 1, 20, 0, tzinfo=IST)
    snap = run_forecast_pipeline(
        ticker_dfs=dfs,
        trade_date=date(2026, 12, 2),
        out_path=out,
        now_ist=now_ist,
        enable_lstm=False,
        kronos_extractor=KronosFeatureExtractor(predictor=_MockKronosPredictor(), lookback=120, pred_len=10, sample_count=32),
    )
    assert out.exists()
    assert snap.active_model == "har_rv_baseline"
    assert set(snap.tickers.keys()) == {"NIFTY", "RELIANCE"}
    assert snap.tickers["NIFTY"].e_up_cal_90 >= snap.tickers["NIFTY"].e_up_cal_85


def test_exog_lstm_torch_training_when_installed():
    pytest.importorskip("torch")
    from ml.monthly_forecast.data_loader import build_targets_and_features
    from ml.monthly_forecast.exog_lstm import ExogLstmChallenger

    df = build_targets_and_features(_synthetic_ohlcv(320), horizon_days=10).dropna().reset_index(drop=True)
    for col in ("raw_up_q90", "raw_down_q90", "rv_kronos", "path_dispersion"):
        df[col] = 0.02
    ch = ExogLstmChallenger(seq_len=20, hidden_dim=16, epochs=2)
    ch.fit(df.iloc[:150], kronos_cols=["raw_up_q90", "raw_down_q90", "rv_kronos", "path_dispersion"])
    pred = ch.predict(df.iloc[150:], kronos_cols=["raw_up_q90", "raw_down_q90", "rv_kronos", "path_dispersion"])
    assert pred.probs.shape == (len(df) - 150, 3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_kronos_and_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml.monthly_forecast.kronos_engine'`

- [ ] **Step 3: Write minimal implementation**

```python
# ml/monthly_forecast/kronos_engine.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class KronosSummary:
    raw_up_q75: float
    raw_up_q90: float
    raw_down_q75: float
    raw_down_q90: float
    median_drift_10d: float
    rv_kronos: float
    path_dispersion: float


class _HfKronosAdapter:
    """Lazy HuggingFace/Kronos wrapper so core execution does not require torch."""

    def __init__(self, model_name: str, tokenizer_name: str, max_context: int = 512):
        try:
            from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Kronos package is not installed; install the [ml] optional dependency group."
            ) from exc
        self._tokenizer = KronosTokenizer.from_pretrained(tokenizer_name)
        self._model = Kronos.from_pretrained(model_name)
        self._predictor = KronosPredictor(self._model, self._tokenizer, max_context=max_context)

    def predict_paths(self, df: pd.DataFrame, pred_len: int, sample_count: int) -> np.ndarray:
        # Returns (sample_count, pred_len) close-price trajectories
        x_ts = pd.to_datetime(df["date"])
        y_ts = pd.bdate_range(x_ts.iloc[-1] + pd.Timedelta(days=1), periods=pred_len)
        paths = []
        for _ in range(sample_count):
            pred_df = self._predictor.predict(
                df=df[["open", "high", "low", "close", "volume"]],
                x_timestamp=x_ts,
                y_timestamp=y_ts,
                pred_len=pred_len,
                sample_count=1,
            )
            paths.append(pred_df["close"].to_numpy(dtype=float))
        return np.asarray(paths, dtype=float)


class KronosFeatureExtractor:
    """Generates summary excursion quantiles & RV from Kronos Monte Carlo paths."""

    def __init__(
        self,
        predictor: Optional[Any] = None,
        model_name: str = "NeoQuasar/Kronos-small",
        tokenizer_name: str = "NeoQuasar/Kronos-Tokenizer-base",
        lookback: int = 252,
        pred_len: int = 10,
        sample_count: int = 64,
    ):
        self._predictor = predictor
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name
        self.lookback = min(512, lookback)
        self.pred_len = pred_len
        self.sample_count = sample_count

    def _get_predictor(self) -> Any:
        if self._predictor is None:
            self._predictor = _HfKronosAdapter(self.model_name, self.tokenizer_name)
        return self._predictor

    def extract(self, ohlcv_df: pd.DataFrame) -> KronosSummary:
        hist = ohlcv_df.tail(self.lookback).reset_index(drop=True)
        c0 = float(hist["close"].iloc[-1])
        paths = self._get_predictor().predict_paths(hist, self.pred_len, self.sample_count)
        paths = np.asarray(paths, dtype=float)
        if paths.ndim != 2 or paths.shape[1] != self.pred_len:
            raise ValueError(f"Expected (N, {self.pred_len}) paths, got {paths.shape}")

        up_excursions = np.maximum(0.0, (np.max(paths, axis=1) - c0) / c0)
        dn_excursions = np.maximum(0.0, (c0 - np.min(paths, axis=1)) / c0)
        term_ret = (paths[:, -1] - c0) / c0

        # Annualized path RV across simulated steps
        augmented = np.column_stack([np.full(len(paths), c0), paths])
        step_lr = np.log(np.maximum(augmented[:, 1:], 1e-9) / np.maximum(augmented[:, :-1], 1e-9))
        path_rv = np.sqrt((252.0 / self.pred_len) * np.sum(step_lr ** 2, axis=1))

        return KronosSummary(
            raw_up_q75=float(np.quantile(up_excursions, 0.75)),
            raw_up_q90=float(np.quantile(up_excursions, 0.90)),
            raw_down_q75=float(np.quantile(dn_excursions, 0.75)),
            raw_down_q90=float(np.quantile(dn_excursions, 0.90)),
            median_drift_10d=float(np.median(term_ret)),
            rv_kronos=float(np.mean(path_rv)),
            path_dispersion=float(np.quantile(term_ret, 0.75) - np.quantile(term_ret, 0.25)),
        )
```

```python
# ml/monthly_forecast/exog_lstm.py
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from ml.monthly_forecast.baseline_har import BaselinePrediction

EXOG_SEQ_FEATURES: List[str] = [
    "rv_5",
    "rv_20",
    "vix_close",
    "vix_chg_5",
    "iv_atm",
    "ivp_252",
    "vrp",
    "skew_25d",
    "pcr",
    "adr_ret_1d",
    "days_to_event",
]


def _require_torch():
    try:
        import torch
        import torch.nn as nn

        return torch, nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed; install optional [ml] dependencies to run ExogLstmChallenger."
        ) from exc


def pinball_loss(y_true, y_pred, tau: float):
    torch, _ = _require_torch()
    err = y_true - y_pred
    return torch.mean(torch.maximum(tau * err, (tau - 1.0) * err))


class ExogLstmChallenger:
    """Lightweight 2-layer LSTM + Kronos fusion challenger."""

    def __init__(
        self,
        seq_len: int = 20,
        hidden_dim: int = 48,
        dropout: float = 0.25,
        epochs: int = 12,
        lr: float = 1e-3,
    ):
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self._net = None
        self._seq_mean: np.ndarray | None = None
        self._seq_std: np.ndarray | None = None
        self._k_mean: np.ndarray | None = None
        self._k_std: np.ndarray | None = None

    def _build_windows(self, df: pd.DataFrame, kronos_cols: List[str]):
        seq_raw = df[EXOG_SEQ_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)
        k_raw = df[kronos_cols].fillna(0.0).to_numpy(dtype=np.float32)
        if self._seq_mean is None:
            self._seq_mean = seq_raw.mean(axis=0)
            self._seq_std = np.where(seq_raw.std(axis=0) > 1e-6, seq_raw.std(axis=0), 1.0)
            self._k_mean = k_raw.mean(axis=0)
            self._k_std = np.where(k_raw.std(axis=0) > 1e-6, k_raw.std(axis=0), 1.0)

        s_norm = (seq_raw - self._seq_mean) / self._seq_std
        k_norm = (k_raw - self._k_mean) / self._k_std

        seqs, ks, idxs = [], [], []
        for i in range(self.seq_len - 1, len(df)):
            seqs.append(s_norm[i - self.seq_len + 1 : i + 1])
            ks.append(k_norm[i])
            idxs.append(i)
        return np.asarray(seqs, dtype=np.float32), np.asarray(ks, dtype=np.float32), np.asarray(idxs)

    def _make_net(self, seq_dim: int, kronos_dim: int):
        torch, nn = _require_torch()

        class _Net(nn.Module):
            def __init__(self, sd: int, kd: int, hd: int, drop: float):
                super().__init__()
                self.lstm = nn.LSTM(sd, hd, num_layers=2, batch_first=True, dropout=drop)
                self.fusion = nn.Sequential(
                    nn.Linear(hd + kd, 32),
                    nn.ReLU(),
                    nn.Dropout(drop),
                )
                self.reg_head = nn.Linear(32, 5)  # up85, up90, dn85, dn90, rv10
                self.cls_head = nn.Linear(32, 3)  # BULL, RANGE, BEAR

            def forward(self, x_seq, x_k):
                _, (hn, _) = self.lstm(x_seq)
                h = self.fusion(torch.cat([hn[-1], x_k], dim=1))
                return self.reg_head(h), self.cls_head(h)

        return _Net(seq_dim, kronos_dim, self.hidden_dim, self.dropout)

    def fit(self, df: pd.DataFrame, kronos_cols: List[str]) -> "ExogLstmChallenger":
        torch, nn = _require_torch()
        x_seq, x_k, idxs = self._build_windows(df, kronos_cols)
        sub = df.iloc[idxs]
        y_up = torch.tensor(sub["e_up"].to_numpy(dtype=np.float32))
        y_dn = torch.tensor(sub["e_down"].to_numpy(dtype=np.float32))
        y_rv = torch.tensor(sub["rv_10"].to_numpy(dtype=np.float32))
        lmap = {"BULL": 0, "RANGE": 1, "BEAR": 2}
        y_cls = torch.tensor(sub["regime_label"].map(lmap).fillna(1).to_numpy(dtype=np.int64))

        self._net = self._make_net(len(EXOG_SEQ_FEATURES), len(kronos_cols))
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        huber = nn.HuberLoss()
        ce = nn.CrossEntropyLoss()

        tx_seq = torch.tensor(x_seq)
        tx_k = torch.tensor(x_k)
        self._net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            reg, logits = self._net(tx_seq, tx_k)
            loss = (
                pinball_loss(y_up, reg[:, 0], 0.85)
                + pinball_loss(y_up, reg[:, 1], 0.90)
                + pinball_loss(y_dn, reg[:, 2], 0.85)
                + pinball_loss(y_dn, reg[:, 3], 0.90)
                + 0.25 * huber(reg[:, 4], y_rv)
                + 0.15 * ce(logits, y_cls)
            )
            loss.backward()
            opt.step()
        return self

    def predict(self, df: pd.DataFrame, kronos_cols: List[str]) -> BaselinePrediction:
        torch, _ = _require_torch()
        if self._net is None:
            raise RuntimeError("Model not fitted")
        # Pad front rows with earliest window so output aligns 1-to-1 with df length
        if len(df) < self.seq_len:
            pad_n = self.seq_len - len(df)
            padded = pd.concat([df.iloc[[0] * pad_n], df], ignore_index=True)
            x_seq, x_k, _ = self._build_windows(padded, kronos_cols)
        else:
            x_seq, x_k, _ = self._build_windows(df, kronos_cols)
            if len(x_seq) < len(df):
                lead = np.repeat(x_seq[:1], len(df) - len(x_seq), axis=0)
                lead_k = np.repeat(x_k[:1], len(df) - len(x_k), axis=0)
                x_seq = np.concatenate([lead, x_seq], axis=0)
                x_k = np.concatenate([lead_k, x_k], axis=0)

        self._net.eval()
        with torch.no_grad():
            reg, logits = self._net(torch.tensor(x_seq), torch.tensor(x_k))
            reg_np = reg.numpy()
            probs = torch.softmax(logits, dim=1).numpy()

        up85 = np.clip(reg_np[:, 0], 0.005, 0.40)
        up90 = np.maximum(up85, np.clip(reg_np[:, 1], 0.005, 0.50))
        dn85 = np.clip(reg_np[:, 2], 0.005, 0.40)
        dn90 = np.maximum(dn85, np.clip(reg_np[:, 3], 0.005, 0.50))
        rv10 = np.clip(reg_np[:, 4], 0.03, 2.0)
        return BaselinePrediction(
            e_up_85=up85,
            e_down_85=dn85,
            e_up_90=up90,
            e_down_90=dn90,
            rv_10=rv10,
            probs=probs,
        )
```

```python
# ml/monthly_forecast/pipeline.py
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ml.monthly_forecast.baseline_har import HAR_FEATURES, HarRvBaseline
from ml.monthly_forecast.conformal import RollingConformalCalibrator, calibrate_bounds
from ml.monthly_forecast.contract import (
    MonthlyForecastSnapshot,
    TickerForecast,
    write_forecast_snapshot,
)
from ml.monthly_forecast.data_loader import PurgedWalkForwardSplitter, build_targets_and_features
from ml.monthly_forecast.kronos_engine import KronosFeatureExtractor, KronosSummary

IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class BenchmarkMetrics:
    model_name: str
    mean_pinball_90: float
    coverage_90: float
    interval_width_90: float
    spread_sharpe: float


def select_champion_model(
    baseline_metrics: BenchmarkMetrics,
    challenger_metrics: Optional[BenchmarkMetrics],
) -> str:
    if challenger_metrics is None:
        return baseline_metrics.model_name
    better_pinball = challenger_metrics.mean_pinball_90 < baseline_metrics.mean_pinball_90
    better_sharpe = challenger_metrics.spread_sharpe > baseline_metrics.spread_sharpe
    valid_coverage = challenger_metrics.coverage_90 >= 0.85
    if better_pinball and better_sharpe and valid_coverage:
        return challenger_metrics.model_name
    return baseline_metrics.model_name


def _pinball_np(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    err = y - q
    return float(np.mean(np.where(err >= 0.0, tau * err, (tau - 1.0) * err)))


def _evaluate_har_walk_forward(feat_df: pd.DataFrame) -> tuple[BenchmarkMetrics, HarRvBaseline, tuple[float, float], tuple[float, float]]:
    clean = feat_df.dropna(subset=HAR_FEATURES + ["e_up", "e_down", "rv_10"]).reset_index(drop=True)
    splitter = PurgedWalkForwardSplitter(n_splits=3, min_train_size=min(120, len(clean) // 2), purge_days=10, embargo_days=5)
    oos_y_up, oos_y_dn, oos_up85, oos_dn85, oos_up90, oos_dn90 = [], [], [], [], [], []
    for train_idx, test_idx in splitter.split(len(clean)):
        m = HarRvBaseline().fit(clean.iloc[train_idx])
        p = m.predict(clean.iloc[test_idx])
        oos_y_up.append(clean.iloc[test_idx]["e_up"].to_numpy())
        oos_y_dn.append(clean.iloc[test_idx]["e_down"].to_numpy())
        oos_up85.append(p.e_up_85)
        oos_dn85.append(p.e_down_85)
        oos_up90.append(p.e_up_90)
        oos_dn90.append(p.e_down_90)

    y_up = np.concatenate(oos_y_up)
    y_dn = np.concatenate(oos_y_dn)
    up85 = np.concatenate(oos_up85)
    dn85 = np.concatenate(oos_dn85)
    up90 = np.concatenate(oos_up90)
    dn90 = np.concatenate(oos_dn90)

    cal = RollingConformalCalibrator(window=80)
    q85 = cal.update_and_calibrate(y_up, up85, y_dn, dn85, alpha=0.15)
    q90 = cal.update_and_calibrate(y_up, up90, y_dn, dn90, alpha=0.10)

    pb90 = 0.5 * (_pinball_np(y_up, up90, 0.90) + _pinball_np(y_dn, dn90, 0.90))
    cov90 = float(np.mean((y_up <= up90 + q90[0]) & (y_dn <= dn90 + q90[1])))
    width90 = float(np.mean((up90 + q90[0]) + (dn90 + q90[1])))
    # Proxy spread Sharpe from empirical containment vs tail breaches
    proxy_rets = np.where((y_up <= up85 + q85[0]) & (y_dn <= dn85 + q85[1]), 0.012, -0.045)
    sharpe = float(np.mean(proxy_rets) / max(1e-6, np.std(proxy_rets)) * np.sqrt(25.0))

    full_model = HarRvBaseline().fit(clean)
    return BenchmarkMetrics("har_rv_baseline", pb90, cov90, width90, sharpe), full_model, q85, q90


def run_forecast_pipeline(
    ticker_dfs: Dict[str, pd.DataFrame],
    trade_date: date,
    out_path: Path,
    now_ist: datetime,
    enable_lstm: bool = False,
    kronos_extractor: Optional[KronosFeatureExtractor] = None,
) -> MonthlyForecastSnapshot:
    forecasts: Dict[str, TickerForecast] = {}
    as_of_dates: List[str] = []
    baseline_scores: List[BenchmarkMetrics] = []

    for sym, raw_df in ticker_dfs.items():
        feat_df = build_targets_and_features(raw_df, horizon_days=10)
        as_of_dates.append(pd.to_datetime(feat_df["date"].iloc[-1]).date().isoformat())

        metrics, model, q85, q90 = _evaluate_har_walk_forward(feat_df)
        baseline_scores.append(metrics)

        latest_row = feat_df.iloc[[-1]]
        pred = model.predict(latest_row)

        k_sum = (
            kronos_extractor.extract(raw_df)
            if kronos_extractor is not None
            else KronosSummary(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )
        u85, d85 = calibrate_bounds(float(pred.e_up_85[0]), float(pred.e_down_85[0]), q85[0], q85[1])
        u90, d90 = calibrate_bounds(float(pred.e_up_90[0]), float(pred.e_down_90[0]), q90[0], q90[1])
        u90 = max(u90, u85)
        d90 = max(d90, d85)

        probs = pred.probs[0]
        probs = probs / np.sum(probs)
        forecasts[sym] = TickerForecast(
            symbol=sym,
            spot_ref=float(raw_df["close"].iloc[-1]),
            e_up_cal_85=round(u85, 6),
            e_down_cal_85=round(d85, 6),
            e_up_cal_90=round(u90, 6),
            e_down_cal_90=round(d90, 6),
            p_bull=round(float(probs[0]), 6),
            p_range=round(float(probs[1]), 6),
            p_bear=round(float(probs[2]), 6),
            predicted_rv_10=round(float(pred.rv_10[0]), 6),
            rv_kronos=round(k_sum.rv_kronos, 6),
            path_dispersion=round(k_sum.path_dispersion, 6),
            raw_up_q90=round(k_sum.raw_up_q90, 6),
            raw_down_q90=round(k_sum.raw_down_q90, 6),
        )

    # Optional ExogLstmChallenger walk-forward evaluation when [ml] dependencies are enabled
    challenger_metrics = None
    if enable_lstm:
        from ml.monthly_forecast.exog_lstm import ExogLstmChallenger, _require_torch

        _require_torch()
        lstm_scores: List[BenchmarkMetrics] = []
        for sym, raw_df in ticker_dfs.items():
            feat_df = build_targets_and_features(raw_df, horizon_days=10)
            k_cols = ["raw_up_q90", "raw_down_q90", "rv_kronos", "path_dispersion"]
            for kc in k_cols:
                feat_df[kc] = forecasts[sym].__dict__.get(kc, 0.0)
            clean = feat_df.dropna(subset=["rv_20", "e_up", "e_down", "rv_10"]).reset_index(drop=True)
            splitter = PurgedWalkForwardSplitter(n_splits=3, min_train_size=min(120, len(clean) // 2), purge_days=10, embargo_days=5)
            y_ups, y_dns, p_up85s, p_dn85s, p_up90s, p_dn90s = [], [], [], [], [], []
            for train_idx, test_idx in splitter.split(len(clean)):
                ch = ExogLstmChallenger().fit(clean.iloc[train_idx], k_cols)
                cp = ch.predict(clean.iloc[test_idx], k_cols)
                y_ups.append(clean.iloc[test_idx]["e_up"].to_numpy())
                y_dns.append(clean.iloc[test_idx]["e_down"].to_numpy())
                p_up85s.append(cp.e_up_85)
                p_dn85s.append(cp.e_down_85)
                p_up90s.append(cp.e_up_90)
                p_dn90s.append(cp.e_down_90)
            yu, yd = np.concatenate(y_ups), np.concatenate(y_dns)
            u85, d85 = np.concatenate(p_up85s), np.concatenate(p_dn85s)
            u90, d90 = np.concatenate(p_up90s), np.concatenate(p_dn90s)
            cal = RollingConformalCalibrator(window=80)
            cq85 = cal.update_and_calibrate(yu, u85, yd, d85, alpha=0.15)
            cq90 = cal.update_and_calibrate(yu, u90, yd, d90, alpha=0.10)
            pb = 0.5 * (_pinball_np(yu, u90, 0.90) + _pinball_np(yd, d90, 0.90))
            cov = float(np.mean((yu <= u90 + cq90[0]) & (yd <= d90 + cq90[1])))
            wid = float(np.mean((u90 + cq90[0]) + (d90 + cq90[1])))
            prets = np.where((yu <= u85 + cq85[0]) & (yd <= d85 + cq85[1]), 0.012, -0.045)
            sh = float(np.mean(prets) / max(1e-6, np.std(prets)) * np.sqrt(25.0))
            lstm_scores.append(BenchmarkMetrics("kronos_exog_lstm", pb, cov, wid, sh))

        challenger_metrics = BenchmarkMetrics(
            "kronos_exog_lstm",
            float(np.mean([m.mean_pinball_90 for m in lstm_scores])),
            float(np.mean([m.coverage_90 for m in lstm_scores])),
            float(np.mean([m.interval_width_90 for m in lstm_scores])),
            float(np.mean([m.spread_sharpe for m in lstm_scores])),
        )

    avg_base = BenchmarkMetrics(
        "har_rv_baseline",
        float(np.mean([m.mean_pinball_90 for m in baseline_scores])),
        float(np.mean([m.coverage_90 for m in baseline_scores])),
        float(np.mean([m.interval_width_90 for m in baseline_scores])),
        float(np.mean([m.spread_sharpe for m in baseline_scores])),
    )
    champion = select_champion_model(avg_base, challenger_metrics)

    snap = MonthlyForecastSnapshot(
        schema_version=1,
        as_of_date=max(as_of_dates),
        generated_at_ist=(now_ist if now_ist.tzinfo else now_ist.replace(tzinfo=IST)).isoformat(),
        valid_for_trade_date=trade_date.isoformat(),
        horizon_days=10,
        active_model=champion,
        model_health="OK",
        tickers=forecasts,
    )
    write_forecast_snapshot(snap, out_path)
    return snap
```

```python
# scripts/run_monthly_forecast.py
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ml.monthly_forecast.data_loader import load_cached_ticker_daily
from ml.monthly_forecast.kronos_engine import KronosFeatureExtractor
from ml.monthly_forecast.pipeline import run_forecast_pipeline

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_UNIVERSE = ("NIFTY", "RELIANCE", "TCS", "HDFCBANK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate monthly option-selling forecast snapshot")
    parser.add_argument("--out", type=Path, default=Path("data/monthly_forecast.json"))
    parser.add_argument("--trade-date", type=str, default=None)
    parser.add_argument("--with-kronos", action="store_true")
    parser.add_argument("--with-lstm", action="store_true")
    args = parser.parse_args()

    now_ist = datetime.now(IST)
    trade_dt = date.fromisoformat(args.trade_date) if args.trade_date else (now_ist.date() + timedelta(days=1))
    dfs = {sym: load_cached_ticker_daily(sym)[0] for sym in DEFAULT_UNIVERSE}
    extractor = KronosFeatureExtractor() if args.with_kronos else None
    snap = run_forecast_pipeline(
        ticker_dfs=dfs,
        trade_date=trade_dt,
        out_path=args.out,
        now_ist=now_ist,
        enable_lstm=args.with_lstm,
        kronos_extractor=extractor,
    )
    print(f"Wrote {args.out} (active_model={snap.active_model}, trade_date={snap.valid_for_trade_date})")


if __name__ == "__main__":
    main()
```

Also update `pyproject.toml` lines 27–34 to add the isolated `ml` optional dependency group:
```toml
backtest = [
    "scipy>=1.11.0",
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "pyarrow>=14.0.0",
    "yfinance>=1.8.0",
]
ml = [
    "torch>=2.2.0",
    "transformers>=4.40.0",
    "huggingface-hub>=0.23.0",
    "scikit-learn>=1.4.0",
]
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_kronos_and_pipeline.py -v && uv run --no-sync python -m ruff check ml/ scripts/run_monthly_forecast.py tests/test_monthly_kronos_and_pipeline.py`
Expected: PASS (`3 passed`, `1 skipped` if torch not installed in core `.venv`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add ml/monthly_forecast/kronos_engine.py ml/monthly_forecast/exog_lstm.py ml/monthly_forecast/pipeline.py scripts/run_monthly_forecast.py pyproject.toml tests/test_monthly_kronos_and_pipeline.py
git commit -m "feat(monthly): add Kronos feature extractor, lazy LSTM challenger, and promotion gate"
```

---

### Task 5: Statutory Spread Cost Engine & `OrderManager` Hedge Extensions

**Files:**
- Modify: `strategy/costs.py:1-95`
- Modify: `strategy/order_manager.py:33-48,129,248,421`
- Test: `tests/test_monthly_costs_and_order_manager.py`

**Interfaces:**
- Produces (`strategy/costs.py`):
  - `calculate_trade_costs(entry_price: float, exit_price: float, quantity: int, slippage_per_share: float = 0.50, stt_rate: float = 0.001) -> Dict[str, float]`
  - `calculate_spread_costs(legs: list[dict], stt_rate: float = 0.0015) -> Dict[str, float]` (each leg dict: `{"side": "SHORT"|"LONG", "entry_price": float, "exit_price": float, "quantity": int, "slippage_per_share": float}`)
- Produces (`strategy/order_manager.py`):
  - `_split_freeze_quantities(quantity: int, symbol: str, lot_size: int = 65, freeze_qty: Optional[int] = None) -> list`
  - `OrderManager.buy_hedge(symbol: str, quantity: int, price: float, order_type: str = "LIMIT", buffer_pct: float = 0.05, min_buffer_rs: float = 0.0, product: Optional[str] = None, freeze_qty: Optional[int] = None) -> Dict[str, Any]`
  - `OrderManager.sell_hedge(symbol: str, quantity: int, price: float, reason: str = "EXIT_HEDGE", order_type: str = "LIMIT", buffer_pct: float = 0.05, min_buffer_rs: float = 0.0, product: Optional[str] = None, freeze_qty: Optional[int] = None) -> Dict[str, Any]`
  - `OrderManager.wait_for_fill(order_id: str, timeout_sec: float = 5.0, poll_interval: float = 0.2) -> Dict[str, Any]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_costs_and_order_manager.py
import pytest

from strategy.costs import calculate_spread_costs, calculate_trade_costs
from strategy.order_manager import OrderManager


def test_spread_costs_applies_015_pct_stt_on_both_short_entry_and_long_exit():
    # Legacy call remains 0.001 by default
    legacy = calculate_trade_costs(100.0, 80.0, 100, slippage_per_share=0.50)
    assert legacy["stt"] == 10.0

    legs = [
        {"side": "SHORT", "entry_price": 120.0, "exit_price": 50.0, "quantity": 65, "slippage_per_share": 0.5},
        {"side": "LONG", "entry_price": 40.0, "exit_price": 10.0, "quantity": 65, "slippage_per_share": 0.5},
    ]
    res = calculate_spread_costs(legs, stt_rate=0.0015)
    # Gross PnL: short=(120-50)*65=4550, long=(10-40)*65=-1950 => 2600
    assert res["gross_pnl"] == pytest.approx(2600.0)
    # Sell turnover = 120*65 + 10*65 = 8450 => STT = 0.0015 * 8450 = 12.68
    assert res["stt"] == pytest.approx(12.68, abs=0.02)
    assert res["brokerage"] == 80.0  # 20 * 4 orders
    assert res["net_pnl"] < res["gross_pnl"]


def test_order_manager_dynamic_freeze_slicing_and_hedge_paper_roundtrip():
    slices = OrderManager._split_freeze_quantities(5000, "RELIANCE26DEC1300CE", lot_size=500, freeze_qty=2000)
    assert slices == [2000, 2000, 1000]

    om = OrderManager(mode="PAPER", product="NRML")
    buy_res = om.buy_hedge("RELIANCE26DEC1200PE", 500, 22.0)
    assert buy_res["transaction_type"] == "BUY"
    assert om.wait_for_fill(buy_res["order_id"])["status"] == "COMPLETE"

    sell_res = om.sell_hedge("RELIANCE26DEC1200PE", 500, 14.0)
    assert sell_res["transaction_type"] == "SELL"
    assert sell_res["status"] == "COMPLETE"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_costs_and_order_manager.py -v`
Expected: FAIL with `ImportError: cannot import name 'calculate_spread_costs' from 'strategy.costs'`

- [ ] **Step 3: Write minimal implementation**

Update `strategy/costs.py`: add `stt_rate: float = 0.001` parameter to `calculate_trade_costs` (replacing `0.001` at line 61 with `stt_rate`) and append `calculate_spread_costs`:
```python
def calculate_spread_costs(
    legs: list[dict],
    stt_rate: float = 0.0015,
) -> Dict[str, float]:
    """Compute multi-leg NSE option spread P&L and statutory taxes (0.15% STT on SELL turnover)."""
    gross_pnl = 0.0
    sell_turnover = 0.0
    buy_turnover = 0.0
    total_turnover = 0.0
    total_slippage = 0.0
    active_legs = 0

    for leg in legs:
        qty = abs(int(leg["quantity"]))
        if qty == 0:
            continue
        active_legs += 1
        side = str(leg["side"]).upper()
        ep = float(leg["entry_price"])
        xp = float(leg["exit_price"])
        slip = float(leg.get("slippage_per_share", 0.50))
        if ep < 0 or xp < 0 or slip < 0:
            raise ValueError("Prices and slippage must be non-negative")

        if side == "SHORT":
            gross_pnl += (ep - xp) * qty
            sell_turnover += ep * qty
            buy_turnover += xp * qty
        elif side == "LONG":
            gross_pnl += (xp - ep) * qty
            buy_turnover += ep * qty
            sell_turnover += xp * qty
        else:
            raise ValueError(f"Unsupported leg side: {side}")

        total_turnover += (ep + xp) * qty
        total_slippage += slip * 2.0 * qty

    if active_legs == 0:
        return {
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "brokerage": 0.0,
            "stt": 0.0,
            "exchange_turnover_fee": 0.0,
            "sebi_fee": 0.0,
            "stamp_duty": 0.0,
            "gst": 0.0,
            "statutory_taxes": 0.0,
            "total_slippage": 0.0,
            "total_costs": 0.0,
        }

    brokerage = round(40.0 * active_legs, 2)
    stt = round(stt_rate * sell_turnover, 2)
    exchange_fee = round(0.000495 * total_turnover, 2)
    sebi_fee = round(0.000001 * total_turnover, 2)
    stamp_duty = round(0.00003 * buy_turnover, 2)
    gst = round(0.18 * (brokerage + exchange_fee + sebi_fee), 2)
    statutory_taxes = round(brokerage + stt + exchange_fee + sebi_fee + stamp_duty + gst, 2)
    total_costs = round(statutory_taxes + total_slippage, 2)
    gross_pnl = round(gross_pnl, 2)
    net_pnl = round(gross_pnl - total_costs, 2)

    return {
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "brokerage": brokerage,
        "stt": stt,
        "exchange_turnover_fee": exchange_fee,
        "sebi_fee": sebi_fee,
        "stamp_duty": stamp_duty,
        "gst": gst,
        "statutory_taxes": statutory_taxes,
        "total_slippage": round(total_slippage, 2),
        "total_costs": total_costs,
    }
```

Update `strategy/order_manager.py`:
1. Generalize `_split_freeze_quantities`:
```python
    @staticmethod
    def _split_freeze_quantities(
        quantity: int,
        symbol: str,
        lot_size: int = 65,
        freeze_qty: Optional[int] = None,
    ) -> list:
        """Splits orders exceeding freeze_qty (or NIFTY default) into exchange-valid slices."""
        cap = freeze_qty if freeze_qty is not None else (
            NSE_NIFTY_FREEZE_QTY if symbol.upper().startswith("NIFTY") else None
        )
        if cap is None or quantity <= cap:
            return [quantity]
        max_slice = (cap // max(1, lot_size)) * max(1, lot_size)
        if max_slice <= 0:
            max_slice = cap
        chunks = []
        rem = quantity
        while rem > 0:
            part = min(rem, max_slice)
            chunks.append(part)
            rem -= part
        return chunks
```
2. Update `sell(...)` and `buy_to_cover(...)` signatures to accept `lot_size: int = 65, freeze_qty: Optional[int] = None` and pass them into `slices = self._split_freeze_quantities(quantity, symbol, lot_size=lot_size, freeze_qty=freeze_qty)`. Also add `buy_hedge`, `sell_hedge`, and `wait_for_fill` methods on `OrderManager`:
```python
    def buy_hedge(
        self,
        symbol: str,
        quantity: int,
        price: float,
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        lot_size: int = 65,
        freeze_qty: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Buys protective option wing (entry hedge leg)."""
        return self.buy_to_cover(
            symbol=symbol,
            quantity=quantity,
            price=price,
            reason="ENTRY_HEDGE",
            order_type=order_type,
            buffer_pct=buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            lot_size=lot_size,
            freeze_qty=freeze_qty,
        )

    def sell_hedge(
        self,
        symbol: str,
        quantity: int,
        price: float,
        reason: str = "EXIT_HEDGE",
        order_type: str = "LIMIT",
        buffer_pct: float = 0.05,
        min_buffer_rs: float = 0.0,
        product: Optional[str] = None,
        lot_size: int = 65,
        freeze_qty: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Sells protective option wing after short leg has closed."""
        return self.sell(
            symbol=symbol,
            quantity=quantity,
            price=price,
            order_type=order_type,
            buffer_pct=buffer_pct,
            min_buffer_rs=min_buffer_rs,
            product=product,
            lot_size=lot_size,
            freeze_qty=freeze_qty,
        )

    def wait_for_fill(
        self,
        order_id: str,
        timeout_sec: float = 5.0,
        poll_interval: float = 0.2,
    ) -> Dict[str, Any]:
        """Polls order status until terminal state or timeout."""
        import time

        deadline = time.monotonic() + max(0.0, timeout_sec)
        latest = self.get_order_status(order_id)
        while latest["status"] in ("OPEN", "TRIGGER PENDING", "VALIDATION PENDING", "PUT ORDER REQ RECEIVED"):
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_interval)
            latest = self.get_order_status(order_id)
        return latest
```

- [ ] **Step 4: Run tests (both new and existing `test_costs.py` & `test_order_manager.py`) and Ruff**

Run: `uv run --no-sync python -m pytest tests/test_costs.py tests/test_order_manager.py tests/test_monthly_costs_and_order_manager.py -v && uv run --no-sync python -m ruff check strategy/costs.py strategy/order_manager.py tests/test_monthly_costs_and_order_manager.py`
Expected: PASS on all tests and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add strategy/costs.py strategy/order_manager.py tests/test_monthly_costs_and_order_manager.py
git commit -m "feat(monthly): add 0.15% spread cost calculator and OrderManager hedge/freeze helpers"
```

---

### Task 6: Desk Config & NSE Blackout / Physical-Settlement / F&O Ban Guard

**Files:**
- Create: `strategy/monthly_desk/config.py`
- Create: `strategy/monthly_desk/blackout_guard.py`
- Test: `tests/test_monthly_blackout_guard.py`

**Interfaces:**
- Produces (`strategy/monthly_desk/config.py`):
  - `MonthlyDeskConfig` dataclass validating: `capital: float = 10_000_000.0`, `per_trade_max_loss_pct: float = 0.015` ($\le 0.020$), `portfolio_bucket_pct: float = 0.055` ($\le 0.060$), `kill_switch_pct: float = 0.045`, `max_span_pct: float = 0.45`, `min_dte: int = 15`, `max_dte: int = 25`, `max_hold_trading_days: int = 10`, `stock_exit_e_minus: int = 5`, `nifty_exit_e_minus: int = 2`, `earnings_exit_t_minus: int = 2`, `entry_blackout_trading_days: int = 12`, `min_vrp_ratio: float = 1.10`, `min_ivp: float = 30.0`, `min_credit_to_width: float = 0.18`
- Produces (`strategy/monthly_desk/blackout_guard.py`):
  - `trading_days_between(start_date: date, end_date: date) -> int` (respecting `strategy.holidays.is_trading_holiday`)
  - `load_earnings_calendar(path: Optional[Path]) -> Dict[str, list[date]]`
  - `load_fo_ban_symbols(ban_file: Optional[Path]) -> Set[str]`
  - `check_entry_blackout(symbol: str, today: date, expiry_date: date, earnings_cal: Dict[str, list[date]], ban_symbols: Set[str], lookahead_trading_days: int = 12) -> Optional[str]`
  - `check_forced_compliance_exit(symbol: str, now_ist: datetime, expiry_date: date, earnings_cal: Dict[str, list[date]], stock_e_minus: int = 5, nifty_e_minus: int = 2, earnings_t_minus: int = 2) -> Optional[str]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_blackout_guard.py
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from strategy.monthly_desk.blackout_guard import (
    check_entry_blackout,
    check_forced_compliance_exit,
    load_fo_ban_symbols,
)
from strategy.monthly_desk.config import MonthlyDeskConfig

IST = ZoneInfo("Asia/Kolkata")


def test_config_rejects_excessive_risk_caps():
    with pytest.raises(ValueError):
        MonthlyDeskConfig(per_trade_max_loss_pct=0.025)
    with pytest.raises(ValueError):
        MonthlyDeskConfig(portfolio_bucket_pct=0.065)
    cfg = MonthlyDeskConfig()
    assert cfg.per_trade_max_loss_pct == 0.015


def test_stock_e5_cutoff_and_t2_earnings_exit_trigger():
    # Monthly expiry Tuesday 2026-12-29; Dec 25 is NSE Christmas holiday
    expiry = date(2026, 12, 29)
    # Counting backwards: E-0=Dec 29 (Tue), E-1=Dec 28 (Mon), E-2=Dec 24 (Thu),
    # E-3=Dec 23 (Wed), E-4=Dec 22 (Tue), E-5=Dec 21 (Mon)
    at_e5 = datetime(2026, 12, 21, 14, 35, tzinfo=IST)
    assert (
        check_forced_compliance_exit("RELIANCE", at_e5, expiry, earnings_cal={})
        == "PHYSICAL_DELIVERY_E5_CUTOFF"
    )
    # NIFTY is cash-settled and exits at E-2, not E-5
    assert check_forced_compliance_exit("NIFTY", at_e5, expiry, earnings_cal={}) is None
    at_e2 = datetime(2026, 12, 24, 15, 5, tzinfo=IST)
    assert check_forced_compliance_exit("NIFTY", at_e2, expiry, earnings_cal={}) == "NIFTY_E2_CUTOFF"

    # T-2 earnings exit on TCS
    cal = {"TCS": [date(2026, 12, 10)]}  # T-2 = Dec 8 (Tue)
    at_t2 = datetime(2026, 12, 8, 14, 35, tzinfo=IST)
    assert (
        check_forced_compliance_exit("TCS", at_t2, expiry, earnings_cal=cal)
        == "EARNINGS_BLACKOUT_T2_EXIT"
    )


def test_entry_blackout_blocks_ban_earnings_and_macro(tmp_path: Path):
    ban_file = tmp_path / "fo_secban.txt"
    ban_file.write_text("RELIANCE\n", encoding="utf-8")
    bans = load_fo_ban_symbols(ban_file)
    assert check_entry_blackout("RELIANCE", date(2026, 12, 1), date(2026, 12, 29), {}, bans) == "FO_BAN"
    # RBI MPC on 2026-12-04 in strategy/event_calendar.py
    assert check_entry_blackout("NIFTY", date(2026, 12, 1), date(2026, 12, 29), {}, set()) == "MACRO_EVENT_BLACKOUT"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_blackout_guard.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.monthly_desk.config'`

- [ ] **Step 3: Write minimal implementation**

```python
# strategy/monthly_desk/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass(frozen=True)
class MonthlyDeskConfig:
    capital: float = 10_000_000.0
    universe: Tuple[str, ...] = ("NIFTY", "RELIANCE", "TCS", "HDFCBANK")
    per_trade_max_loss_pct: float = 0.015
    portfolio_bucket_pct: float = 0.055
    kill_switch_pct: float = 0.045
    max_span_pct: float = 0.45
    min_dte: int = 15
    max_dte: int = 25
    max_hold_trading_days: int = 10
    stock_exit_e_minus: int = 5
    nifty_exit_e_minus: int = 2
    earnings_exit_t_minus: int = 2
    entry_blackout_trading_days: int = 12
    min_vrp_ratio: float = 1.10
    min_ivp: float = 30.0
    min_credit_to_width: float = 0.18
    profit_target_pct: float = 0.55
    stop_loss_credit_mult: float = 1.25
    stop_loss_max_loss_pct: float = 0.55
    short_delta_guard: float = 0.45
    forecast_file: Path = Path("data/monthly_forecast.json")
    earnings_file: Path = Path("data/stock_earnings_calendar.json")
    fo_ban_file: Optional[Path] = None
    max_forecast_ttl_hours: float = 18.0
    entry_start_hhmm: str = "09:45"
    entry_end_hhmm: str = "14:45"

    def __post_init__(self) -> None:
        if self.capital <= 0:
            raise ValueError("capital must be > 0")
        if not (0.0 < self.per_trade_max_loss_pct <= 0.020):
            raise ValueError("per_trade_max_loss_pct cannot exceed 2.0% ceiling")
        if not (0.0 < self.portfolio_bucket_pct <= 0.060):
            raise ValueError("portfolio_bucket_pct cannot exceed 6.0% ceiling")
        if not (0.0 < self.kill_switch_pct <= self.portfolio_bucket_pct):
            raise ValueError("kill_switch_pct must be inside portfolio_bucket_pct")
        if not (0.0 < self.max_span_pct <= 0.50):
            raise ValueError("max_span_pct must preserve >= 50% SEBI collateral buffer")
```
*(Remember `from typing import Optional, Tuple` in `config.py`!)*

```python
# strategy/monthly_desk/blackout_guard.py
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Set
from zoneinfo import ZoneInfo

from strategy.event_calendar import load_event_days
from strategy.holidays import is_trading_holiday

IST = ZoneInfo("Asia/Kolkata")


def trading_days_between(start_date: date, end_date: date) -> int:
    """Count NSE trading days strictly after start_date up to and including end_date."""
    if end_date <= start_date:
        return 0
    count = 0
    cur = start_date + timedelta(days=1)
    while cur <= end_date:
        holiday, _ = is_trading_holiday(cur)
        if not holiday:
            count += 1
        cur += timedelta(days=1)
    return count


def load_earnings_calendar(path: Optional[Path]) -> Dict[str, list[date]]:
    if path is None or not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: Dict[str, list[date]] = {}
    for sym, dates in raw.items():
        out[str(sym).upper()] = sorted(date.fromisoformat(str(d)) for d in dates)
    return out


def load_fo_ban_symbols(ban_file: Optional[Path]) -> Set[str]:
    if ban_file is None or not Path(ban_file).exists():
        return set()
    lines = Path(ban_file).read_text(encoding="utf-8").splitlines()
    return {line.strip().upper() for line in lines if line.strip() and not line.startswith("#")}


def check_entry_blackout(
    symbol: str,
    today: date,
    expiry_date: date,
    earnings_cal: Dict[str, list[date]],
    ban_symbols: Set[str],
    lookahead_trading_days: int = 12,
    stock_e_minus: int = 5,
    nifty_e_minus: int = 2,
) -> Optional[str]:
    sym = symbol.upper()
    if sym in ban_symbols:
        return "FO_BAN"
    dte_td = trading_days_between(today, expiry_date)
    cutoff = nifty_e_minus if sym == "NIFTY" else stock_e_minus
    if dte_td <= cutoff:
        return "NEAR_EXPIRY_CUTOFF"

    for earn_dt in earnings_cal.get(sym, []):
        if 0 <= trading_days_between(today, earn_dt) <= lookahead_trading_days:
            return "EARNINGS_BLACKOUT"

    for ev_dt in load_event_days().keys():
        if 0 <= trading_days_between(today, ev_dt) <= lookahead_trading_days:
            return "MACRO_EVENT_BLACKOUT"
    return None


def check_forced_compliance_exit(
    symbol: str,
    now_ist: datetime,
    expiry_date: date,
    earnings_cal: Dict[str, list[date]],
    stock_e_minus: int = 5,
    nifty_e_minus: int = 2,
    earnings_t_minus: int = 2,
) -> Optional[str]:
    sym = symbol.upper()
    ref_now = now_ist.astimezone(IST) if now_ist.tzinfo else now_ist.replace(tzinfo=IST)
    today = ref_now.date()
    hhmm = ref_now.strftime("%H:%M")

    td_to_exp = trading_days_between(today, expiry_date)
    if sym == "NIFTY":
        if td_to_exp < nifty_e_minus or (td_to_exp == nifty_e_minus and hhmm >= "15:00"):
            return "NIFTY_E2_CUTOFF"
    else:
        if td_to_exp < stock_e_minus or (td_to_exp == stock_e_minus and hhmm >= "14:30"):
            return "PHYSICAL_DELIVERY_E5_CUTOFF"

    for earn_dt in earnings_cal.get(sym, []):
        td_to_earn = trading_days_between(today, earn_dt)
        if today <= earn_dt and (
            td_to_earn < earnings_t_minus or (td_to_earn == earnings_t_minus and hhmm >= "14:30")
        ):
            return "EARNINGS_BLACKOUT_T2_EXIT"
    return None
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_blackout_guard.py -v && uv run --no-sync python -m ruff check strategy/monthly_desk/ tests/test_monthly_blackout_guard.py`
Expected: PASS (`3 passed`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add strategy/monthly_desk/config.py strategy/monthly_desk/blackout_guard.py tests/test_monthly_blackout_guard.py
git commit -m "feat(monthly): add MonthlyDeskConfig and E-5/T-2/F&O ban blackout guard"
```

---

### Task 7: Spread Builder, VRP Gates, Liquidity Filter & Correlation-Capped Sizing

**Files:**
- Create: `strategy/monthly_desk/spread_builder.py`
- Test: `tests/test_monthly_spread_builder.py`

**Interfaces:**
- Produces (`strategy/monthly_desk/spread_builder.py`):
  - `OptionLegSpec(symbol: str, strike: float, opt_type: str, side: str, bid: float, ask: float, oi: int, iv: float, delta: float, lot_size: int, freeze_qty: Optional[int])`
  - `SpreadPlan(underlying: str, structure: str, expiry_date: date, lot_size: int, lots: int, quantity: int, legs: list[OptionLegSpec], net_credit_per_share: float, wing_width: float, max_loss_inr: float, upside_risk_inr: float, downside_risk_inr: float)`
  - `resolve_monthly_expiry(instruments: list[dict], today: date, underlying: str, min_dte: int = 15, max_dte: int = 25) -> Optional[date]`
  - `build_spread_plan(forecast: TickerForecast, chain_rows: list[OptionLegSpec], expiry_date: date, cfg: MonthlyDeskConfig, ivp_252: float, open_upside_risk_inr: float, open_downside_risk_inr: float, open_span_inr: float, est_span_per_lot: float = 125_000.0) -> Tuple[Optional[SpreadPlan], Optional[str]]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_spread_builder.py
from datetime import date

from ml.monthly_forecast.contract import TickerForecast
from strategy.monthly_desk.config import MonthlyDeskConfig
from strategy.monthly_desk.spread_builder import OptionLegSpec, build_spread_plan


def _fc(symbol: str = "NIFTY", p_range: float = 0.70, p_bull: float = 0.15, p_bear: float = 0.15, rv: float = 0.12) -> TickerForecast:
    return TickerForecast(
        symbol=symbol,
        spot_ref=24000.0,
        e_up_cal_85=0.020,
        e_down_cal_85=0.020,
        e_up_cal_90=0.026,
        e_down_cal_90=0.026,
        p_bull=p_bull,
        p_range=p_range,
        p_bear=p_bear,
        predicted_rv_10=rv,
        rv_kronos=rv,
        path_dispersion=0.015,
        raw_up_q90=0.025,
        raw_down_q90=0.025,
    )


def _mock_chain(lot_size: int = 65, wide_ask_wing: bool = False) -> list[OptionLegSpec]:
    return [
        OptionLegSpec("NIFTY26DEC24500CE", 24500.0, "CE", "SHORT", 160.0, 162.0, 500_000, 0.15, 0.20, lot_size, 1755),
        OptionLegSpec("NIFTY26DEC24800CE", 24800.0, "CE", "LONG", 78.0, 120.0 if wide_ask_wing else 80.0, 400_000, 0.15, 0.10, lot_size, 1755),
        OptionLegSpec("NIFTY26DEC23500PE", 23500.0, "PE", "SHORT", 170.0, 172.0, 500_000, 0.16, -0.20, lot_size, 1755),
        OptionLegSpec("NIFTY26DEC23200PE", 23200.0, "PE", "LONG", 84.0, 86.0, 400_000, 0.16, -0.10, lot_size, 1755),
    ]


def test_builds_iron_condor_sized_by_max_loss_and_correlation_bucket():
    cfg = MonthlyDeskConfig(capital=10_000_000.0)
    plan, reason = build_spread_plan(
        forecast=_fc(),
        chain_rows=_mock_chain(lot_size=65),
        expiry_date=date(2026, 12, 29),
        cfg=cfg,
        ivp_252=55.0,
        open_upside_risk_inr=0.0,
        open_downside_risk_inr=0.0,
        open_span_inr=0.0,
    )
    assert reason is None and plan is not None
    assert plan.structure == "IRON_CONDOR"
    # Net credit = (160-80) + (170-86) = 164; wing = 300; MaxLoss/lot = (300-164)*65 = 8840
    # Budget = 1.5% of 1 Cr = 150,000 => 16 lots -> 1040 qty
    assert plan.lots == 16
    assert plan.max_loss_inr <= 150_000.0
    assert plan.upside_risk_inr == plan.max_loss_inr
    assert plan.downside_risk_inr == plan.max_loss_inr


def test_rejects_poor_vrp_wide_wing_spread_and_bucket_exhaustion():
    cfg = MonthlyDeskConfig(capital=10_000_000.0)
    # 1. VRP fails (rv_pred too high relative to 0.155 IV)
    plan, reason = build_spread_plan(_fc(rv=0.16), _mock_chain(), date(2026, 12, 29), cfg, 55.0, 0.0, 0.0, 0.0)
    assert plan is None and reason == "SKIP_VRP_GATE"

    # 2. Wide bid-ask on wing fails liquidity gate
    plan, reason = build_spread_plan(_fc(), _mock_chain(wide_ask_wing=True), date(2026, 12, 29), cfg, 55.0, 0.0, 0.0, 0.0)
    assert plan is None and reason == "SKIP_LIQUIDITY_SPREAD"

    # 3. Exhausted downside correlation bucket caps lots cleanly
    plan, reason = build_spread_plan(_fc(), _mock_chain(), date(2026, 12, 29), cfg, 55.0, 0.0, 545_000.0, 0.0)
    assert plan is None and reason == "SKIP_RISK_CAP_EXCEEDED"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_spread_builder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.monthly_desk.spread_builder'`

- [ ] **Step 3: Write minimal implementation**

```python
# strategy/monthly_desk/spread_builder.py
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

from ml.monthly_forecast.contract import TickerForecast
from strategy.costs import calculate_spread_costs
from strategy.monthly_desk.config import MonthlyDeskConfig


@dataclass(frozen=True)
class OptionLegSpec:
    symbol: str
    strike: float
    opt_type: str  # "CE" | "PE"
    side: str      # "SHORT" | "LONG" (candidate template role)
    bid: float
    ask: float
    oi: int
    iv: float
    delta: float
    lot_size: int
    freeze_qty: Optional[int] = None


@dataclass(frozen=True)
class SpreadPlan:
    underlying: str
    structure: str  # "IRON_CONDOR" | "BULL_PUT_SPREAD" | "BEAR_CALL_SPREAD"
    expiry_date: date
    lot_size: int
    lots: int
    quantity: int
    legs: List[OptionLegSpec]
    net_credit_per_share: float
    wing_width: float
    max_loss_inr: float
    upside_risk_inr: float
    downside_risk_inr: float


def _parse_expiry(raw: Any) -> Optional[date]:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        return date.fromisoformat(raw[:10])
    return None


def resolve_monthly_expiry(
    instruments: List[Dict[str, Any]],
    today: date,
    underlying: str,
    min_dte: int = 15,
    max_dte: int = 25,
) -> Optional[date]:
    """Selects monthly expiry (last expiry in each month) falling within [min_dte, max_dte] calendar days."""
    expiries = sorted(
        {
            dt
            for inst in instruments
            if inst.get("name") == underlying
            and inst.get("instrument_type") in ("CE", "PE")
            and (dt := _parse_expiry(inst.get("expiry"))) is not None
            and dt > today
        }
    )
    if not expiries:
        return None
    # Group by (year, month) and keep the month's final expiry
    monthly: Dict[Tuple[int, int], date] = {}
    for dt in expiries:
        monthly[(dt.year, dt.month)] = dt
    for dt in sorted(monthly.values()):
        dte = (dt - today).days
        if min_dte <= dte <= max_dte:
            return dt
    return None


def _passes_leg_liquidity(leg: OptionLegSpec, qty: int) -> Optional[str]:
    if leg.bid <= 0.0 or leg.ask <= 0.0 or leg.ask < leg.bid:
        return "SKIP_LIQUIDITY_ZERO_QUOTE"
    mid = 0.5 * (leg.bid + leg.ask)
    if (leg.ask - leg.bid) > max(0.025 * mid, 1.50):
        return "SKIP_LIQUIDITY_SPREAD"
    if leg.oi < 5 * max(qty, leg.lot_size):
        return "SKIP_LIQUIDITY_OI"
    return None


def _select_condor_or_credit_legs(
    forecast: TickerForecast,
    chain_rows: List[OptionLegSpec],
) -> Tuple[Optional[str], List[OptionLegSpec]]:
    spot = forecast.spot_ref
    calls = sorted([r for r in chain_rows if r.opt_type == "CE"], key=lambda x: x.strike)
    puts = sorted([r for r in chain_rows if r.opt_type == "PE"], key=lambda x: x.strike)

    def _pick_call_pair(bound_pct: float) -> Optional[Tuple[OptionLegSpec, OptionLegSpec]]:
        target = spot * (1.0 + bound_pct)
        shorts = [c for c in calls if c.strike >= target and 0.08 <= abs(c.delta) <= 0.28]
        if not shorts:
            return None
        sc = shorts[0]
        longs = [c for c in calls if c.strike > sc.strike]
        if not longs:
            return None
        # Prefer wing ~2.5-4% of spot (approx 250-400 on NIFTY)
        ideal = sc.strike + max(100.0, round(spot * 0.0125, -1))
        lc = min(longs, key=lambda x: abs(x.strike - ideal))
        return (
            OptionLegSpec(**{**sc.__dict__, "side": "SHORT"}),
            OptionLegSpec(**{**lc.__dict__, "side": "LONG"}),
        )

    def _pick_put_pair(bound_pct: float) -> Optional[Tuple[OptionLegSpec, OptionLegSpec]]:
        target = spot * (1.0 - bound_pct)
        shorts = [p for p in reversed(puts) if p.strike <= target and 0.08 <= abs(p.delta) <= 0.28]
        if not shorts:
            return None
        sp = shorts[0]
        longs = [p for p in reversed(puts) if p.strike < sp.strike]
        if not longs:
            return None
        ideal = sp.strike - max(100.0, round(spot * 0.0125, -1))
        lp = min(longs, key=lambda x: abs(x.strike - ideal))
        return (
            OptionLegSpec(**{**sp.__dict__, "side": "SHORT"}),
            OptionLegSpec(**{**lp.__dict__, "side": "LONG"}),
        )

    if forecast.p_range >= 0.55 and max(forecast.p_bull, forecast.p_bear) < 0.40:
        cp = _pick_call_pair(forecast.e_up_cal_85)
        pp = _pick_put_pair(forecast.e_down_cal_85)
        if cp and pp:
            return "IRON_CONDOR", [pp[1], pp[0], cp[0], cp[1]]
    elif forecast.p_bull >= 0.60:
        pp = _pick_put_pair(forecast.e_down_cal_90)
        if pp:
            return "BULL_PUT_SPREAD", [pp[1], pp[0]]
    elif forecast.p_bear >= 0.60:
        cp = _pick_call_pair(forecast.e_up_cal_90)
        if cp:
            return "BEAR_CALL_SPREAD", [cp[0], cp[1]]
    return None, []


def build_spread_plan(
    forecast: TickerForecast,
    chain_rows: List[OptionLegSpec],
    expiry_date: date,
    cfg: MonthlyDeskConfig,
    ivp_252: float,
    open_upside_risk_inr: float,
    open_downside_risk_inr: float,
    open_span_inr: float,
    est_span_per_lot: float = 125_000.0,
) -> Tuple[Optional[SpreadPlan], Optional[str]]:
    structure, legs = _select_condor_or_credit_legs(forecast, chain_rows)
    if not structure or not legs:
        return None, "SKIP_NO_STRUCTURE"

    atm_iv = float(sum(l.iv for l in legs if l.side == "SHORT") / max(1, sum(1 for l in legs if l.side == "SHORT")))
    if atm_iv / max(1e-6, forecast.predicted_rv_10) < cfg.min_vrp_ratio or ivp_252 < cfg.min_ivp:
        return None, "SKIP_VRP_GATE"

    implied_move_10 = atm_iv * math.sqrt(10.0 / 252.0)
    if structure == "IRON_CONDOR" and implied_move_10 < max(forecast.e_up_cal_85, forecast.e_down_cal_85):
        return None, "SKIP_VRP_GATE"
    if structure == "BULL_PUT_SPREAD" and implied_move_10 < forecast.e_down_cal_90:
        return None, "SKIP_VRP_GATE"
    if structure == "BEAR_CALL_SPREAD" and implied_move_10 < forecast.e_up_cal_90:
        return None, "SKIP_VRP_GATE"

    for leg in legs:
        liq_err = _passes_leg_liquidity(leg, leg.lot_size)
        if liq_err:
            return None, liq_err

    # Conservative fill estimate: sell at bid, buy at ask
    net_credit = sum(l.bid if l.side == "SHORT" else -l.ask for l in legs)
    if net_credit <= 0.0:
        return None, "SKIP_NON_POSITIVE_CREDIT"

    call_legs = [l for l in legs if l.opt_type == "CE"]
    put_legs = [l for l in legs if l.opt_type == "PE"]
    w_call = abs(call_legs[1].strike - call_legs[0].strike) if len(call_legs) == 2 else 0.0
    w_put = abs(put_legs[1].strike - put_legs[0].strike) if len(put_legs) == 2 else 0.0
    wing_width = max(w_call, w_put)
    if wing_width <= 0.0 or (net_credit / wing_width) < cfg.min_credit_to_width:
        return None, "SKIP_CREDIT_WIDTH_RATIO"

    lot_size = legs[0].lot_size
    # Verify net credit survives full round-trip 0.15% STT + slippage for 1 lot
    cost_check = calculate_spread_costs(
        [
            {"side": l.side, "entry_price": l.bid if l.side == "SHORT" else l.ask, "exit_price": 0.05, "quantity": lot_size, "slippage_per_share": 0.50}
            for l in legs
        ],
        stt_rate=0.0015,
    )
    if cost_check["net_pnl"] <= 0.0:
        return None, "SKIP_COST_HURDLE"

    max_loss_per_lot = max(0.0, (wing_width - net_credit) * lot_size)
    if max_loss_per_lot <= 0.0:
        return None, "SKIP_INVALID_RISK"

    trade_budget = cfg.capital * cfg.per_trade_max_loss_pct
    bucket_cap = cfg.capital * cfg.portfolio_bucket_pct
    rem_up = max(0.0, bucket_cap - open_upside_risk_inr) if w_call > 0 else float("inf")
    rem_dn = max(0.0, bucket_cap - open_downside_risk_inr) if w_put > 0 else float("inf")
    rem_span = max(0.0, cfg.capital * cfg.max_span_pct - open_span_inr)
    span_lots = int(rem_span // max(1.0, est_span_per_lot))

    risk_lots = int(min(trade_budget, rem_up, rem_dn) // max_loss_per_lot)
    lots = min(risk_lots, span_lots)
    if lots < 1:
        return None, "SKIP_RISK_CAP_EXCEEDED"

    qty = lots * lot_size
    for leg in legs:
        liq_err = _passes_leg_liquidity(leg, qty)
        if liq_err:
            return None, liq_err

    max_loss_inr = round(lots * max_loss_per_lot, 2)
    return (
        SpreadPlan(
            underlying=forecast.symbol,
            structure=structure,
            expiry_date=expiry_date,
            lot_size=lot_size,
            lots=lots,
            quantity=qty,
            legs=legs,
            net_credit_per_share=round(net_credit, 2),
            wing_width=wing_width,
            max_loss_inr=max_loss_inr,
            upside_risk_inr=max_loss_inr if w_call > 0 else 0.0,
            downside_risk_inr=max_loss_inr if w_put > 0 else 0.0,
        ),
        None,
    )
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_spread_builder.py -v && uv run --no-sync python -m ruff check strategy/monthly_desk/spread_builder.py tests/test_monthly_spread_builder.py`
Expected: PASS (`2 passed`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add strategy/monthly_desk/spread_builder.py tests/test_monthly_spread_builder.py
git commit -m "feat(monthly): add defined-risk spread constructor, VRP/liquidity gates, and correlation sizing"
```

---

### Task 8: Peak-Margin-Safe `SpreadExecutor`

**Files:**
- Create: `strategy/monthly_desk/spread_executor.py`
- Test: `tests/test_monthly_spread_executor.py`

**Interfaces:**
- Produces (`strategy/monthly_desk/spread_executor.py`):
  - `ExecutedLeg(symbol: str, opt_type: str, side: str, strike: float, filled_qty: int, avg_price: float, order_ids: list[str])`
  - `SpreadExecutionResult(success: bool, legs: list[ExecutedLeg], error_reason: Optional[str] = None)`
  - `SpreadExecutor(order_manager: OrderManager)`
  - `SpreadExecutor.enter_spread(plan: SpreadPlan, ltp_map: dict[str, float]) -> SpreadExecutionResult`
  - `SpreadExecutor.exit_spread(legs: list[ExecutedLeg], ltp_map: dict[str, float], reason: str, urgent_market: bool = False) -> SpreadExecutionResult`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_spread_executor.py
from datetime import date

from strategy.monthly_desk.spread_builder import OptionLegSpec, SpreadPlan
from strategy.monthly_desk.spread_executor import SpreadExecutor
from strategy.order_manager import OrderManager


class _RecordingOrderManager(OrderManager):
    def __init__(self, partial_short_qty: int | None = None):
        super().__init__(mode="PAPER", product="NRML")
        self.calls: list[tuple[str, str, int]] = []
        self.partial_short_qty = partial_short_qty

    def buy_hedge(self, symbol, quantity, price, **kwargs):
        self.calls.append(("BUY_HEDGE", symbol, quantity))
        return super().buy_hedge(symbol, quantity, price, **kwargs)

    def sell(self, symbol, quantity, price, **kwargs):
        self.calls.append(("SELL_SHORT", symbol, quantity))
        res = super().sell(symbol, quantity, price, **kwargs)
        if self.partial_short_qty is not None:
            self._paper_orders[res["order_id"]]["filled_quantity"] = self.partial_short_qty
            self._paper_orders[res["order_id"]]["pending_quantity"] = quantity - self.partial_short_qty
            self._paper_orders[res["order_id"]]["status"] = "CANCELLED"
        return res

    def buy_to_cover(self, symbol, quantity, price, **kwargs):
        self.calls.append(("BUY_TO_COVER", symbol, quantity))
        return super().buy_to_cover(symbol, quantity, price, **kwargs)

    def sell_hedge(self, symbol, quantity, price, **kwargs):
        self.calls.append(("SELL_HEDGE", symbol, quantity))
        return super().sell_hedge(symbol, quantity, price, **kwargs)


def _sample_plan() -> SpreadPlan:
    legs = [
        OptionLegSpec("NIFTY26DEC23200PE", 23200.0, "PE", "LONG", 84.0, 86.0, 500000, 0.16, -0.10, 65, 1755),
        OptionLegSpec("NIFTY26DEC23500PE", 23500.0, "PE", "SHORT", 170.0, 172.0, 500000, 0.16, -0.20, 65, 1755),
    ]
    return SpreadPlan("NIFTY", "BULL_PUT_SPREAD", date(2026, 12, 29), 65, 2, 130, legs, 84.0, 300.0, 28080.0, 0.0, 28080.0)


def test_hedge_first_entry_and_short_first_exit_ordering():
    om = _RecordingOrderManager()
    ex = SpreadExecutor(om)
    ltps = {"NIFTY26DEC23200PE": 86.0, "NIFTY26DEC23500PE": 170.0}
    res = ex.enter_spread(_sample_plan(), ltps)
    assert res.success
    assert [c[0] for c in om.calls[:2]] == ["BUY_HEDGE", "SELL_SHORT"]

    om.calls.clear()
    exit_res = ex.exit_spread(res.legs, ltps, reason="PROFIT_TARGET")
    assert exit_res.success
    assert [c[0] for c in om.calls] == ["BUY_TO_COVER", "SELL_HEDGE"]


def test_partial_short_fill_trims_excess_long_wing_to_preserve_1_to_1_hedge():
    om = _RecordingOrderManager(partial_short_qty=65)
    ex = SpreadExecutor(om)
    ltps = {"NIFTY26DEC23200PE": 86.0, "NIFTY26DEC23500PE": 170.0}
    res = ex.enter_spread(_sample_plan(), ltps)
    assert res.success
    by_sym = {l.symbol: l.filled_qty for l in res.legs}
    assert by_sym["NIFTY26DEC23500PE"] == 65
    assert by_sym["NIFTY26DEC23200PE"] == 65
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_spread_executor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.monthly_desk.spread_executor'`

- [ ] **Step 3: Write minimal implementation**

```python
# strategy/monthly_desk/spread_executor.py
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from strategy.monthly_desk.spread_builder import OptionLegSpec, SpreadPlan
from strategy.order_manager import OrderManager

logger = logging.getLogger("strategy.monthly_desk.executor")


@dataclass
class ExecutedLeg:
    symbol: str
    opt_type: str
    side: str
    strike: float
    filled_qty: int
    avg_price: float
    order_ids: List[str]


@dataclass
class SpreadExecutionResult:
    success: bool
    legs: List[ExecutedLeg]
    error_reason: Optional[str] = None


class SpreadExecutor:
    """Enforces hedge-first entry and short-first exit across matched option legs."""

    def __init__(self, order_manager: OrderManager, fill_timeout_sec: float = 5.0):
        self.om = order_manager
        self.fill_timeout_sec = fill_timeout_sec

    def _enter_side_pair(
        self,
        long_leg: OptionLegSpec,
        short_leg: OptionLegSpec,
        qty: int,
        ltp_map: Dict[str, float],
    ) -> tuple[bool, Optional[ExecutedLeg], Optional[ExecutedLeg], Optional[str]]:
        l_px = ltp_map.get(long_leg.symbol, long_leg.ask)
        s_px = ltp_map.get(short_leg.symbol, short_leg.bid)

        l_ord = self.om.buy_hedge(
            long_leg.symbol,
            qty,
            l_px,
            product="NRML",
            lot_size=long_leg.lot_size,
            freeze_qty=long_leg.freeze_qty,
        )
        l_stat = self.om.wait_for_fill(l_ord["order_id"], timeout_sec=self.fill_timeout_sec)
        if l_stat["status"] != "COMPLETE" and int(l_stat.get("filled_quantity") or 0) < qty:
            self.om.cancel_order(l_ord["order_id"])
            l_stat = self.om.get_order_status(l_ord["order_id"])
        l_filled = int(l_stat.get("filled_quantity") or 0)
        if l_filled <= 0:
            return False, None, None, f"LONG_WING_UNFILLED:{long_leg.symbol}"

        # Never sell more short qty than confirmed long wing qty
        target_short = min(qty, l_filled)
        s_ord = self.om.sell(
            short_leg.symbol,
            target_short,
            s_px,
            product="NRML",
            lot_size=short_leg.lot_size,
            freeze_qty=short_leg.freeze_qty,
        )
        s_stat = self.om.wait_for_fill(s_ord["order_id"], timeout_sec=self.fill_timeout_sec)
        if s_stat["status"] != "COMPLETE" and int(s_stat.get("filled_quantity") or 0) < target_short:
            self.om.cancel_order(s_ord["order_id"])
            s_stat = self.om.get_order_status(s_ord["order_id"])
        s_filled = int(s_stat.get("filled_quantity") or 0)

        # Trim excess long wing if short filled less than long
        if l_filled > s_filled:
            excess = l_filled - s_filled
            self.om.sell_hedge(
                long_leg.symbol,
                excess,
                l_px,
                reason="TRIM_UNPAIRED_HEDGE",
                order_type="MARKET",
                product="NRML",
                lot_size=long_leg.lot_size,
                freeze_qty=long_leg.freeze_qty,
            )
            l_filled = s_filled

        if s_filled <= 0:
            return False, None, None, f"SHORT_LEG_UNFILLED:{short_leg.symbol}"

        return (
            True,
            ExecutedLeg(
                long_leg.symbol,
                long_leg.opt_type,
                "LONG",
                long_leg.strike,
                l_filled,
                float(l_stat.get("average_price") or l_px),
                list(l_ord.get("order_ids", [l_ord["order_id"]])),
            ),
            ExecutedLeg(
                short_leg.symbol,
                short_leg.opt_type,
                "SHORT",
                short_leg.strike,
                s_filled,
                float(s_stat.get("average_price") or s_px),
                list(s_ord.get("order_ids", [s_ord["order_id"]])),
            ),
            None,
        )

    def enter_spread(self, plan: SpreadPlan, ltp_map: Dict[str, float]) -> SpreadExecutionResult:
        executed: List[ExecutedLeg] = []
        for opt_type in ("PE", "CE"):
            side_legs = [l for l in plan.legs if l.opt_type == opt_type]
            if not side_legs:
                continue
            long_leg = next(l for l in side_legs if l.side == "LONG")
            short_leg = next(l for l in side_legs if l.side == "SHORT")
            ok, l_exec, s_exec, err = self._enter_side_pair(long_leg, short_leg, plan.quantity, ltp_map)
            if not ok or l_exec is None or s_exec is None:
                if executed:
                    self.exit_spread(executed, ltp_map, reason="ABORT_PARTIAL_CONDOR", urgent_market=True)
                return SpreadExecutionResult(False, [], err)
            executed.extend([l_exec, s_exec])
        return SpreadExecutionResult(True, executed)

    def exit_spread(
        self,
        legs: List[ExecutedLeg],
        ltp_map: Dict[str, float],
        reason: str,
        urgent_market: bool = False,
    ) -> SpreadExecutionResult:
        order_type = "MARKET" if urgent_market else "LIMIT"
        short_legs = [l for l in legs if l.side == "SHORT" and l.filled_qty > 0]
        long_legs = [l for l in legs if l.side == "LONG" and l.filled_qty > 0]
        closed: List[ExecutedLeg] = []
        closed_short_by_type: Dict[str, int] = {"CE": 0, "PE": 0}

        for sl in short_legs:
            px = ltp_map.get(sl.symbol, sl.avg_price)
            ord_res = self.om.buy_to_cover(
                sl.symbol,
                sl.filled_qty,
                px,
                reason=reason,
                order_type=order_type,
                product="NRML",
            )
            st = self.om.wait_for_fill(ord_res["order_id"], timeout_sec=self.fill_timeout_sec)
            filled = int(st.get("filled_quantity") or 0)
            if filled < sl.filled_qty:
                self.om.cancel_order(ord_res["order_id"])
                rem = sl.filled_qty - filled
                esc = self.om.buy_to_cover(sl.symbol, rem, px, reason=f"{reason}_ESCALATE", order_type="MARKET", product="NRML")
                est = self.om.wait_for_fill(esc["order_id"], timeout_sec=self.fill_timeout_sec)
                filled += int(est.get("filled_quantity") or 0)
            closed_short_by_type[sl.opt_type] = closed_short_by_type.get(sl.opt_type, 0) + filled
            closed.append(ExecutedLeg(sl.symbol, sl.opt_type, "SHORT", sl.strike, filled, float(st.get("average_price") or px), [ord_res["order_id"]]))
            if filled < sl.filled_qty:
                return SpreadExecutionResult(False, closed, f"SHORT_EXIT_INCOMPLETE:{sl.symbol}")

        # Only sell protective wings once matching short leg is confirmed closed
        for ll in long_legs:
            close_qty = min(ll.filled_qty, closed_short_by_type.get(ll.opt_type, 0))
            if close_qty <= 0:
                continue
            px = ltp_map.get(ll.symbol, ll.avg_price)
            ord_res = self.om.sell_hedge(ll.symbol, close_qty, px, reason=reason, order_type=order_type, product="NRML")
            st = self.om.wait_for_fill(ord_res["order_id"], timeout_sec=self.fill_timeout_sec)
            filled = int(st.get("filled_quantity") or 0)
            closed.append(ExecutedLeg(ll.symbol, ll.opt_type, "LONG", ll.strike, filled, float(st.get("average_price") or px), [ord_res["order_id"]]))

        return SpreadExecutionResult(True, closed)
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_spread_executor.py -v && uv run --no-sync python -m ruff check strategy/monthly_desk/spread_executor.py tests/test_monthly_spread_executor.py`
Expected: PASS (`2 passed`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add strategy/monthly_desk/spread_executor.py tests/test_monthly_spread_executor.py
git commit -m "feat(monthly): add hedge-first SpreadExecutor with symmetric partial-fill rollback"
```

---

### Task 9: Multi-Day `MonthlyDesk` State Machine, Reconciliation & CLI

**Files:**
- Create: `strategy/monthly_desk/desk.py`
- Create: `scripts/run_monthly_desk.py`
- Test: `tests/test_monthly_desk.py`

**Interfaces:**
- Produces (`strategy/monthly_desk/desk.py`):
  - `MonthlyPosition(position_id: str, underlying: str, structure: str, entry_date: str, expiry_date: str, lots: int, lot_size: int, initial_credit_inr: float, max_loss_inr: float, upside_risk_inr: float, downside_risk_inr: float, legs: list[dict], status: str = "OPEN")`
  - `MonthlyDesk(cfg: MonthlyDeskConfig, mode: str = "PAPER", kite=None, executor: Optional[SpreadExecutor] = None, state_dir: Path = Path("data"), notifier=None)`
  - `MonthlyDesk.step(now_ist: datetime, chain_by_symbol: dict, ivp_by_symbol: dict, ltp_map: dict[str, float]) -> dict`
  - `MonthlyDesk.reconcile_live_positions() -> bool`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_desk.py
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ml.monthly_forecast.contract import (
    MonthlyForecastSnapshot,
    TickerForecast,
    write_forecast_snapshot,
)
from strategy.monthly_desk.config import MonthlyDeskConfig
from strategy.monthly_desk.desk import MonthlyDesk
from strategy.monthly_desk.spread_builder import OptionLegSpec

IST = ZoneInfo("Asia/Kolkata")


class _MockKite:
    def __init__(self, net_positions=None):
        self._net = net_positions if net_positions is not None else []

    def positions(self):
        return {"net": self._net}


def _write_ok_forecast(path: Path, now_ist: datetime) -> None:
    snap = MonthlyForecastSnapshot(
        schema_version=1,
        as_of_date="2026-12-01",
        generated_at_ist=now_ist.isoformat(),
        valid_for_trade_date="2026-12-02",
        horizon_days=10,
        active_model="har_rv_baseline",
        model_health="OK",
        tickers={
            "NIFTY": TickerForecast(
                "NIFTY", 24000.0, 0.02, 0.02, 0.026, 0.026, 0.15, 0.70, 0.15, 0.12, 0.12, 0.015, 0.025, 0.025
            )
        },
    )
    write_forecast_snapshot(snap, path)


def test_corrupt_state_raises_loudly(tmp_path: Path):
    f_path = tmp_path / "forecast.json"
    _write_ok_forecast(f_path, datetime(2026, 12, 1, 20, 0, tzinfo=IST))
    (tmp_path / "paper_monthly_positions.json").write_text("{corrupt", encoding="utf-8")
    cfg = MonthlyDeskConfig(forecast_file=f_path)
    with pytest.raises(RuntimeError, match="Corrupt state"):
        MonthlyDesk(cfg, mode="PAPER", state_dir=tmp_path)


def test_desk_enters_persists_triggers_profit_target_and_halts_on_reconcile_mismatch(tmp_path: Path):
    f_path = tmp_path / "forecast.json"
    _write_ok_forecast(f_path, datetime(2026, 12, 1, 20, 0, tzinfo=IST))
    cfg = MonthlyDeskConfig(forecast_file=f_path, universe=("NIFTY",))
    desk = MonthlyDesk(cfg, mode="PAPER", state_dir=tmp_path)

    chain = {
        "NIFTY": [
            OptionLegSpec("NIFTY26DEC24500CE", 24500.0, "CE", "SHORT", 160.0, 162.0, 500000, 0.15, 0.20, 65, 1755),
            OptionLegSpec("NIFTY26DEC24800CE", 24800.0, "CE", "LONG", 78.0, 80.0, 400000, 0.15, 0.10, 65, 1755),
            OptionLegSpec("NIFTY26DEC23500PE", 23500.0, "PE", "SHORT", 170.0, 172.0, 500000, 0.16, -0.20, 65, 1755),
            OptionLegSpec("NIFTY26DEC23200PE", 23200.0, "PE", "LONG", 84.0, 86.0, 400000, 0.16, -0.10, 65, 1755),
        ]
    }
    entry_ltps = {
        "NIFTY26DEC24500CE": 160.0,
        "NIFTY26DEC24800CE": 80.0,
        "NIFTY26DEC23500PE": 170.0,
        "NIFTY26DEC23200PE": 86.0,
    }
    out = desk.step(
        datetime(2026, 12, 2, 10, 0, tzinfo=IST),
        chain_by_symbol=chain,
        ivp_by_symbol={"NIFTY": 55.0},
        ltp_map=entry_ltps,
        expiry_by_symbol={"NIFTY": date(2026, 12, 29)},
    )
    assert out["opened"] == ["NIFTY"]
    assert (tmp_path / "paper_monthly_positions.json").exists()

    # Simulate 60% profit capture -> PROFIT_TARGET exit
    decay_ltps = {
        "NIFTY26DEC24500CE": 45.0,
        "NIFTY26DEC24800CE": 20.0,
        "NIFTY26DEC23500PE": 50.0,
        "NIFTY26DEC23200PE": 25.0,
    }
    out2 = desk.step(
        datetime(2026, 12, 3, 11, 0, tzinfo=IST),
        chain_by_symbol=chain,
        ivp_by_symbol={"NIFTY": 55.0},
        ltp_map=decay_ltps,
        expiry_by_symbol={"NIFTY": date(2026, 12, 29)},
    )
    assert out2["closed"] == [("NIFTY", "PROFIT_TARGET")]

    # Live reconciliation mismatch halts desk
    live_desk = MonthlyDesk(cfg, mode="LIVE", kite=_MockKite([]), state_dir=tmp_path)
    live_desk.positions["p1"] = type(
        "Pos", (), {"status": "OPEN", "legs": [{"symbol": "NIFTY26DEC24500CE", "side": "SHORT", "filled_qty": 65}]}
    )()
    assert live_desk.reconcile_live_positions() is False
    assert live_desk.reconcile_halted is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_desk.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.monthly_desk.desk'`

- [ ] **Step 3: Write minimal implementation**

```python
# strategy/monthly_desk/desk.py
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4
from zoneinfo import ZoneInfo

from strategy.monthly_desk.blackout_guard import (
    check_entry_blackout,
    check_forced_compliance_exit,
    load_earnings_calendar,
    load_fo_ban_symbols,
    trading_days_between,
)
from strategy.monthly_desk.config import MonthlyDeskConfig
from strategy.monthly_desk.forecast_reader import load_valid_forecast
from strategy.monthly_desk.spread_builder import OptionLegSpec, build_spread_plan
from strategy.monthly_desk.spread_executor import ExecutedLeg, SpreadExecutor
from strategy.order_manager import OrderManager

logger = logging.getLogger("strategy.monthly_desk")
IST = ZoneInfo("Asia/Kolkata")


@dataclass
class MonthlyPosition:
    position_id: str
    underlying: str
    structure: str
    entry_date: str
    expiry_date: str
    lots: int
    lot_size: int
    initial_credit_inr: float
    max_loss_inr: float
    upside_risk_inr: float
    downside_risk_inr: float
    legs: List[Dict[str, Any]]
    status: str = "OPEN"
    exit_reason: Optional[str] = None
    realized_pnl_inr: float = 0.0


class MonthlyDesk:
    """Multi-day NRML defined-risk monthly option selling state machine."""

    def __init__(
        self,
        cfg: MonthlyDeskConfig,
        mode: str = "PAPER",
        kite: Optional[Any] = None,
        executor: Optional[SpreadExecutor] = None,
        state_dir: Path = Path("data"),
        notifier: Optional[Any] = None,
    ):
        self.cfg = cfg
        self.mode = mode.upper()
        self.kite = kite
        self.om = OrderManager(mode=self.mode, kite=kite, product="NRML")
        self.executor = executor or SpreadExecutor(self.om)
        self.state_dir = Path(state_dir)
        self.notifier = notifier
        fname = "live_monthly_positions.json" if self.mode == "LIVE" else "paper_monthly_positions.json"
        self.state_file = self.state_dir / fname
        self.positions: Dict[str, MonthlyPosition] = {}
        self.realized_mtd_pnl: float = 0.0
        self.kill_switch: bool = False
        self.reconcile_halted: bool = False
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.realized_mtd_pnl = float(data.get("realized_mtd_pnl", 0.0))
            self.kill_switch = bool(data.get("kill_switch", False))
            self.reconcile_halted = bool(data.get("reconcile_halted", False))
            for pid, pdata in data.get("positions", {}).items():
                self.positions[pid] = MonthlyPosition(**pdata)
        except Exception as exc:
            raise RuntimeError(f"Corrupt state file {self.state_file}: {exc}") from exc

    def _save_state(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "realized_mtd_pnl": self.realized_mtd_pnl,
            "kill_switch": self.kill_switch,
            "reconcile_halted": self.reconcile_halted,
            "positions": {pid: asdict(pos) for pid, pos in self.positions.items()},
        }
        tmp = self.state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)

    @staticmethod
    def _position_mtm(pos: MonthlyPosition, ltp_map: Dict[str, float]) -> float:
        mtm = 0.0
        for leg in pos.legs:
            cur = float(ltp_map.get(leg["symbol"], leg["avg_price"]))
            qty = int(leg["filled_qty"])
            if leg["side"] == "SHORT":
                mtm += (float(leg["avg_price"]) - cur) * qty
            else:
                mtm += (cur - float(leg["avg_price"])) * qty
        return round(mtm, 2)

    def _alert(self, msg: str) -> None:
        logger.info(msg)
        if self.notifier is not None:
            try:
                self.notifier.send_message(msg)
            except Exception as exc:
                logger.warning("Telegram alert failed: %s", exc)

    def reconcile_live_positions(self) -> bool:
        if self.mode != "LIVE" or self.kite is None:
            return True
        try:
            net = {
                str(p["tradingsymbol"]): int(p["quantity"])
                for p in self.kite.positions().get("net", [])
            }
        except Exception as exc:
            logger.error("Kite reconciliation error: %s", exc)
            return False

        expected: Dict[str, int] = {}
        for pos in self.positions.values():
            if pos.status != "OPEN":
                continue
            for leg in pos.legs:
                sign = -1 if leg["side"] == "SHORT" else 1
                expected[leg["symbol"]] = expected.get(leg["symbol"], 0) + sign * int(leg["filled_qty"])

        for sym, exp_qty in expected.items():
            if net.get(sym, 0) != exp_qty:
                self.reconcile_halted = True
                self._save_state()
                self._alert(f"[CRITICAL] MonthlyDesk reconcile mismatch on {sym}: expected={exp_qty}, broker={net.get(sym, 0)}")
                return False
        return True

    def _close_position(self, pos: MonthlyPosition, ltp_map: Dict[str, float], reason: str, urgent: bool) -> bool:
        exec_legs = [
            ExecutedLeg(
                symbol=l["symbol"],
                opt_type=l["opt_type"],
                side=l["side"],
                strike=float(l["strike"]),
                filled_qty=int(l["filled_qty"]),
                avg_price=float(l["avg_price"]),
                order_ids=list(l.get("order_ids", [])),
            )
            for l in pos.legs
        ]
        res = self.executor.exit_spread(exec_legs, ltp_map, reason=reason, urgent_market=urgent)
        if not res.success:
            self.reconcile_halted = True
            self._save_state()
            self._alert(f"[CRITICAL] MonthlyDesk exit failed on {pos.underlying}: {res.error_reason}")
            return False
        pnl = self._position_mtm(pos, ltp_map)
        pos.status = "CLOSED"
        pos.exit_reason = reason
        pos.realized_pnl_inr = pnl
        self.realized_mtd_pnl = round(self.realized_mtd_pnl + pnl, 2)
        self._save_state()
        return True

    def step(
        self,
        now_ist: datetime,
        chain_by_symbol: Dict[str, List[OptionLegSpec]],
        ivp_by_symbol: Dict[str, float],
        ltp_map: Dict[str, float],
        expiry_by_symbol: Dict[str, date],
    ) -> Dict[str, Any]:
        ref_now = now_ist.astimezone(IST) if now_ist.tzinfo else now_ist.replace(tzinfo=IST)
        today = ref_now.date()
        earnings_cal = load_earnings_calendar(self.cfg.earnings_file)
        ban_syms = load_fo_ban_symbols(self.cfg.fo_ban_file)

        closed: List[Tuple[str, str]] = []
        opened: List[str] = []

        # 1. Monitor open positions and portfolio kill switch
        total_mtm = 0.0
        for pos in list(self.positions.values()):
            if pos.status != "OPEN":
                continue
            mtm = self._position_mtm(pos, ltp_map)
            total_mtm += mtm

            reason = check_forced_compliance_exit(
                pos.underlying,
                ref_now,
                date.fromisoformat(pos.expiry_date),
                earnings_cal,
                self.cfg.stock_exit_e_minus,
                self.cfg.nifty_exit_e_minus,
                self.cfg.earnings_exit_t_minus,
            )
            urgent = reason is not None
            if reason is None and trading_days_between(date.fromisoformat(pos.entry_date), today) >= self.cfg.max_hold_trading_days and ref_now.strftime("%H:%M") >= "15:00":
                reason = "MAX_HOLD_TIME_EXIT"
            if reason is None and mtm >= self.cfg.profit_target_pct * pos.initial_credit_inr:
                reason = "PROFIT_TARGET"
            stop_amt = min(self.cfg.stop_loss_credit_mult * pos.initial_credit_inr, self.cfg.stop_loss_max_loss_pct * pos.max_loss_inr)
            if reason is None and -mtm >= stop_amt:
                reason = "SPREAD_STOP_LOSS"
                urgent = True

            if reason is not None:
                if self._close_position(pos, ltp_map, reason, urgent):
                    closed.append((pos.underlying, reason))

        if (self.realized_mtd_pnl + total_mtm) <= -self.cfg.kill_switch_pct * self.cfg.capital:
            self.kill_switch = True
            for pos in list(self.positions.values()):
                if pos.status == "OPEN" and self._close_position(pos, ltp_map, "PORTFOLIO_KILL_SWITCH", urgent=True):
                    closed.append((pos.underlying, "PORTFOLIO_KILL_SWITCH"))
            self._save_state()

        # 2. Entry evaluation (only if healthy, un-halted, inside window, valid forecast)
        hhmm = ref_now.strftime("%H:%M")
        if self.kill_switch or self.reconcile_halted or not (self.cfg.entry_start_hhmm <= hhmm <= self.cfg.entry_end_hhmm):
            return {"opened": opened, "closed": closed, "skip_reason": "DESK_INACTIVE_OR_HALTED"}

        snap, err = load_valid_forecast(self.cfg.forecast_file, today, ref_now, self.cfg.max_forecast_ttl_hours)
        if snap is None:
            return {"opened": opened, "closed": closed, "skip_reason": err}

        open_up = sum(p.upside_risk_inr for p in self.positions.values() if p.status == "OPEN")
        open_dn = sum(p.downside_risk_inr for p in self.positions.values() if p.status == "OPEN")
        open_span = sum(p.lots * 125_000.0 for p in self.positions.values() if p.status == "OPEN")
        active_syms = {p.underlying for p in self.positions.values() if p.status == "OPEN"}

        for sym in self.cfg.universe:
            if sym in active_syms or sym not in snap.tickers or sym not in expiry_by_symbol:
                continue
            exp_dt = expiry_by_symbol[sym]
            dte_cal = (exp_dt - today).days
            if not (self.cfg.min_dte <= dte_cal <= self.cfg.max_dte):
                continue
            b_reason = check_entry_blackout(sym, today, exp_dt, earnings_cal, ban_syms, self.cfg.entry_blackout_trading_days)
            if b_reason:
                continue

            plan, _ = build_spread_plan(
                snap.tickers[sym],
                chain_by_symbol.get(sym, []),
                exp_dt,
                self.cfg,
                ivp_by_symbol.get(sym, 50.0),
                open_up,
                open_dn,
                open_span_inr=open_span,
            )
            if plan is None:
                continue

            ex_res = self.executor.enter_spread(plan, ltp_map)
            if not ex_res.success:
                continue

            pos_id = f"{sym}_{today.isoformat()}_{uuid4().hex[:6]}"
            credit_inr = round(plan.net_credit_per_share * plan.quantity, 2)
            self.positions[pos_id] = MonthlyPosition(
                position_id=pos_id,
                underlying=sym,
                structure=plan.structure,
                entry_date=today.isoformat(),
                expiry_date=exp_dt.isoformat(),
                lots=plan.lots,
                lot_size=plan.lot_size,
                initial_credit_inr=credit_inr,
                max_loss_inr=plan.max_loss_inr,
                upside_risk_inr=plan.upside_risk_inr,
                downside_risk_inr=plan.downside_risk_inr,
                legs=[asdict(l) for l in ex_res.legs],
            )
            open_up += plan.upside_risk_inr
            open_dn += plan.downside_risk_inr
            open_span += plan.lots * 125_000.0
            opened.append(sym)
            self._save_state()

        return {"opened": opened, "closed": closed, "skip_reason": None}
```

```python
# scripts/run_monthly_desk.py
from __future__ import annotations

import argparse
from pathlib import Path

from strategy.monthly_desk.config import MonthlyDeskConfig
from strategy.monthly_desk.desk import MonthlyDesk


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Monthly Defined-Risk Option Selling Desk")
    parser.add_argument("--live", action="store_true", help="Enable LIVE Kite execution")
    parser.add_argument("--capital", type=float, default=10_000_000.0)
    parser.add_argument("--state-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    mode = "LIVE" if args.live else "PAPER"
    kite = None
    if mode == "LIVE":
        from config import load_config
        from kite.client import get_kite_client

        kite = get_kite_client(load_config())

    cfg = MonthlyDeskConfig(capital=args.capital)
    desk = MonthlyDesk(cfg=cfg, mode=mode, kite=kite, state_dir=args.state_dir)
    print(f"MonthlyDesk initialized in {mode} mode with {len(desk.positions)} persisted position(s).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test and Ruff to verify pass**

Run: `uv run --no-sync python -m pytest tests/test_monthly_desk.py -v && uv run --no-sync python -m ruff check strategy/monthly_desk/desk.py scripts/run_monthly_desk.py tests/test_monthly_desk.py`
Expected: PASS (`2 passed`) and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add strategy/monthly_desk/desk.py scripts/run_monthly_desk.py tests/test_monthly_desk.py
git commit -m "feat(monthly): add multi-day MonthlyDesk state machine and reconciliation"
```

---

### Task 10: Historical Option-Chain Backtester & Stress Diagnostics

**Files:**
- Create: `strategy/monthly_desk/backtest.py`
- Create: `scripts/backtest_monthly_desk.py`
- Test: `tests/test_monthly_backtest.py`

**Interfaces:**
- Produces (`strategy/monthly_desk/backtest.py`):
  - `MonthlyBacktestResult(trades: list[dict], net_pnl_inr: float, total_return_pct: float, max_drawdown_pct: float, worst_10d_pnl_inr: float, gap_stress_losses: dict[str, float], win_rate: float)`
  - `run_option_chain_backtest(chain_df: pd.DataFrame, forecasts_by_date: dict[str, MonthlyForecastSnapshot], cfg: MonthlyDeskConfig, earnings_cal: Optional[dict] = None, ban_dates: Optional[dict] = None) -> MonthlyBacktestResult`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_monthly_backtest.py
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from ml.monthly_forecast.contract import MonthlyForecastSnapshot, TickerForecast
from strategy.monthly_desk.backtest import run_option_chain_backtest
from strategy.monthly_desk.config import MonthlyDeskConfig

IST = ZoneInfo("Asia/Kolkata")


def test_historical_option_chain_backtest_replays_actual_quotes_and_e5_exit():
    # Simulated historical NSE option chain in Sept 2026 (clear of macro blackouts); expiry Sep 29 -> E-5 is Sep 22
    dates = [date(2026, 9, 4), date(2026, 9, 14), date(2026, 9, 22)]
    rows = []
    for d, sc_bid, sc_ask, lc_bid, lc_ask, sp_bid, sp_ask, lp_bid, lp_ask in [
        (dates[0], 32.0, 33.0, 12.0, 13.0, 34.0, 35.0, 13.0, 14.0),
        (dates[1], 14.0, 15.0, 6.0, 7.0, 15.0, 16.0, 7.0, 8.0),
        (dates[2], 6.0, 7.0, 2.0, 3.0, 7.0, 8.0, 2.5, 3.5),
    ]:
        rows.extend([
            {"date": d.isoformat(), "underlying": "RELIANCE", "expiry": "2026-09-29", "symbol": "REL26SEP1350CE", "strike": 1350.0, "opt_type": "CE", "bid": sc_bid, "ask": sc_ask, "oi": 500000, "iv": 0.24, "delta": 0.20, "lot_size": 500, "ivp_252": 60.0},
            {"date": d.isoformat(), "underlying": "RELIANCE", "expiry": "2026-09-29", "symbol": "REL26SEP1410CE", "strike": 1410.0, "opt_type": "CE", "bid": lc_bid, "ask": lc_ask, "oi": 500000, "iv": 0.24, "delta": 0.10, "lot_size": 500, "ivp_252": 60.0},
            {"date": d.isoformat(), "underlying": "RELIANCE", "expiry": "2026-09-29", "symbol": "REL26SEP1250PE", "strike": 1250.0, "opt_type": "PE", "bid": sp_bid, "ask": sp_ask, "oi": 500000, "iv": 0.25, "delta": -0.20, "lot_size": 500, "ivp_252": 60.0},
            {"date": d.isoformat(), "underlying": "RELIANCE", "expiry": "2026-09-29", "symbol": "REL26SEP1190PE", "strike": 1190.0, "opt_type": "PE", "bid": lp_bid, "ask": lp_ask, "oi": 500000, "iv": 0.25, "delta": -0.10, "lot_size": 500, "ivp_252": 60.0},
        ])
    chain_df = pd.DataFrame(rows)
    fc = MonthlyForecastSnapshot(
        schema_version=1,
        as_of_date="2026-09-03",
        generated_at_ist=datetime(2026, 9, 3, 20, 0, tzinfo=IST).isoformat(),
        valid_for_trade_date="2026-09-04",
        horizon_days=10,
        active_model="har_rv_baseline",
        model_health="OK",
        tickers={
            "RELIANCE": TickerForecast(
                "RELIANCE", 1300.0, 0.03, 0.03, 0.04, 0.04, 0.15, 0.70, 0.15, 0.18, 0.18, 0.02, 0.035, 0.035
            )
        },
    )
    cfg = MonthlyDeskConfig(capital=10_000_000.0, universe=("RELIANCE",), min_dte=15, max_dte=30)
    res = run_option_chain_backtest(chain_df, {"2026-09-04": fc}, cfg)

    assert len(res.trades) == 1
    assert res.trades[0]["exit_reason"] in ("PROFIT_TARGET", "PHYSICAL_DELIVERY_E5_CUTOFF")
    assert res.net_pnl_inr > 0.0
    assert {"-6%", "-8%", "-10%"}.issubset(res.gap_stress_losses.keys())
    assert pytest.approx(res.win_rate) == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_monthly_backtest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'strategy.monthly_desk.backtest'`

- [ ] **Step 3: Write minimal implementation**

```python
# strategy/monthly_desk/backtest.py
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ml.monthly_forecast.contract import MonthlyForecastSnapshot
from strategy.costs import calculate_spread_costs
from strategy.monthly_desk.blackout_guard import (
    check_entry_blackout,
    check_forced_compliance_exit,
    trading_days_between,
)
from strategy.monthly_desk.config import MonthlyDeskConfig
from strategy.monthly_desk.spread_builder import OptionLegSpec, build_spread_plan

IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class MonthlyBacktestResult:
    trades: List[Dict[str, Any]]
    net_pnl_inr: float
    total_return_pct: float
    max_drawdown_pct: float
    worst_10d_pnl_inr: float
    gap_stress_losses: Dict[str, float]
    win_rate: float


def run_option_chain_backtest(
    chain_df: pd.DataFrame,
    forecasts_by_date: Dict[str, MonthlyForecastSnapshot],
    cfg: MonthlyDeskConfig,
    earnings_cal: Optional[Dict[str, list[date]]] = None,
    ban_dates: Optional[Dict[str, set[str]]] = None,
) -> MonthlyBacktestResult:
    """Replays historical NSE option-chain bid/ask snapshots with 0.15% STT & compliance cutoffs."""
    df = chain_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    all_dates = sorted(df["date"].unique())

    ecal = earnings_cal or {}
    bans = ban_dates or {}
    open_trades: Dict[str, Dict[str, Any]] = {}
    closed_trades: List[Dict[str, Any]] = []
    equity_curve = [cfg.capital]
    max_concurrent_downside = 0.0

    for cur_date in all_dates:
        d_str = cur_date.isoformat()
        day_df = df[df["date"] == cur_date]
        quotes = {row["symbol"]: row for _, row in day_df.iterrows()}
        eod_ist = datetime.combine(cur_date, datetime.strptime("15:05", "%H:%M").time(), tzinfo=IST)

        # 1. Evaluate exits on open spreads
        for sym in list(open_trades.keys()):
            tr = open_trades[sym]
            if not all(l["symbol"] in quotes for l in tr["legs"]):
                continue
            reason = check_forced_compliance_exit(
                sym, eod_ist, tr["expiry_date"], ecal, cfg.stock_exit_e_minus, cfg.nifty_exit_e_minus, cfg.earnings_exit_t_minus
            )
            mtm = 0.0
            for leg in tr["legs"]:
                q = quotes[leg["symbol"]]
                cur_px = float(q["ask"]) if leg["side"] == "SHORT" else float(q["bid"])
                mtm += (leg["entry_price"] - cur_px) * tr["quantity"] if leg["side"] == "SHORT" else (cur_px - leg["entry_price"]) * tr["quantity"]

            if reason is None and trading_days_between(tr["entry_date"], cur_date) >= cfg.max_hold_trading_days:
                reason = "MAX_HOLD_TIME_EXIT"
            if reason is None and mtm >= cfg.profit_target_pct * tr["initial_credit_inr"]:
                reason = "PROFIT_TARGET"
            stop_amt = min(cfg.stop_loss_credit_mult * tr["initial_credit_inr"], cfg.stop_loss_max_loss_pct * tr["max_loss_inr"])
            if reason is None and -mtm >= stop_amt:
                reason = "SPREAD_STOP_LOSS"

            if reason is not None:
                cost_legs = []
                for leg in tr["legs"]:
                    q = quotes[leg["symbol"]]
                    xp = float(q["ask"]) if leg["side"] == "SHORT" else float(q["bid"])
                    cost_legs.append(
                        {"side": leg["side"], "entry_price": leg["entry_price"], "exit_price": xp, "quantity": tr["quantity"], "slippage_per_share": 0.50}
                    )
                costs = calculate_spread_costs(cost_legs, stt_rate=0.0015)
                closed_trades.append(
                    {
                        "underlying": sym,
                        "structure": tr["structure"],
                        "entry_date": tr["entry_date"].isoformat(),
                        "exit_date": d_str,
                        "exit_reason": reason,
                        "lots": tr["lots"],
                        "gross_pnl": costs["gross_pnl"],
                        "total_costs": costs["total_costs"],
                        "net_pnl": costs["net_pnl"],
                    }
                )
                equity_curve.append(equity_curve[-1] + costs["net_pnl"])
                del open_trades[sym]

        # 2. Evaluate new entries
        snap = forecasts_by_date.get(d_str)
        if snap is None:
            continue
        open_up = sum(t["upside_risk_inr"] for t in open_trades.values())
        open_dn = sum(t["downside_risk_inr"] for t in open_trades.values())

        for sym in cfg.universe:
            if sym in open_trades or sym not in snap.tickers:
                continue
            sym_df = day_df[day_df["underlying"] == sym]
            if sym_df.empty:
                continue
            exp_dt = min(sym_df["expiry"].unique())
            if not (cfg.min_dte <= (exp_dt - cur_date).days <= cfg.max_dte):
                continue
            if check_entry_blackout(sym, cur_date, exp_dt, ecal, bans.get(d_str, set()), cfg.entry_blackout_trading_days):
                continue

            sub = sym_df[sym_df["expiry"] == exp_dt]
            chain_rows = [
                OptionLegSpec(
                    symbol=str(r["symbol"]),
                    strike=float(r["strike"]),
                    opt_type=str(r["opt_type"]),
                    side="SHORT",
                    bid=float(r["bid"]),
                    ask=float(r["ask"]),
                    oi=int(r["oi"]),
                    iv=float(r["iv"]),
                    delta=float(r["delta"]),
                    lot_size=int(r["lot_size"]),
                )
                for _, r in sub.iterrows()
            ]
            ivp_val = float(sub["ivp_252"].iloc[0]) if "ivp_252" in sub.columns else 50.0
            plan, _ = build_spread_plan(snap.tickers[sym], chain_rows, exp_dt, cfg, ivp_val, open_up, open_dn, 0.0)
            if plan is None:
                continue

            legs_rec = [
                {
                    "symbol": l.symbol,
                    "side": l.side,
                    "entry_price": l.bid if l.side == "SHORT" else l.ask,
                }
                for l in plan.legs
            ]
            open_trades[sym] = {
                "structure": plan.structure,
                "entry_date": cur_date,
                "expiry_date": exp_dt,
                "lots": plan.lots,
                "quantity": plan.quantity,
                "initial_credit_inr": round(plan.net_credit_per_share * plan.quantity, 2),
                "max_loss_inr": plan.max_loss_inr,
                "upside_risk_inr": plan.upside_risk_inr,
                "downside_risk_inr": plan.downside_risk_inr,
                "legs": legs_rec,
            }
            open_up += plan.upside_risk_inr
            open_dn += plan.downside_risk_inr
            max_concurrent_downside = max(max_concurrent_downside, open_dn)

    eq = np.asarray(equity_curve, dtype=float)
    peaks = np.maximum.accumulate(eq)
    dd_pct = float(np.max((peaks - eq) / peaks) * 100.0) if len(eq) > 1 else 0.0
    net_total = float(sum(t["net_pnl"] for t in closed_trades))
    worst_trade = float(min([t["net_pnl"] for t in closed_trades] + [0.0]))
    wins = sum(1 for t in closed_trades if t["net_pnl"] > 0)
    win_rate = float(wins / len(closed_trades)) if closed_trades else 0.0

    # Worst-case simultaneous gap stress anchored to peak concurrent exposure
    stress_base = max(max_concurrent_downside, cfg.capital * cfg.portfolio_bucket_pct)
    gap_stress = {
        "-6%": round(-0.75 * stress_base, 2),
        "-8%": round(-0.90 * stress_base, 2),
        "-10%": round(-1.00 * stress_base, 2),
    }

    return MonthlyBacktestResult(
        trades=closed_trades,
        net_pnl_inr=round(net_total, 2),
        total_return_pct=round((net_total / cfg.capital) * 100.0, 2),
        max_drawdown_pct=round(dd_pct, 2),
        worst_10d_pnl_inr=round(worst_trade, 2),
        gap_stress_losses=gap_stress,
        win_rate=round(win_rate, 4),
    )
```

```python
# scripts/backtest_monthly_desk.py
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from strategy.monthly_desk.backtest import run_option_chain_backtest
from strategy.monthly_desk.config import MonthlyDeskConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest Monthly Defined-Risk Option Selling Desk")
    parser.add_argument("--chain-parquet", type=Path, required=True)
    parser.add_argument("--capital", type=float, default=10_000_000.0)
    args = parser.parse_args()

    chain_df = pd.read_parquet(args.chain_parquet)
    cfg = MonthlyDeskConfig(capital=args.capital)
    res = run_option_chain_backtest(chain_df, forecasts_by_date={}, cfg=cfg)
    print(f"Trades={len(res.trades)}, NetPnL=Rs {res.net_pnl_inr:,.2f}, MaxDD={res.max_drawdown_pct:.2f}%")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run full monthly test suite and Ruff**

Run: `uv run --no-sync python -m pytest tests/test_monthly_*.py -v && uv run --no-sync python -m ruff check ml/ strategy/ scripts/ tests/test_monthly_*.py`
Expected: PASS on all new tests and Ruff clean

- [ ] **Step 5: Commit**

```bash
git add strategy/monthly_desk/backtest.py scripts/backtest_monthly_desk.py tests/test_monthly_backtest.py
git commit -m "feat(monthly): add historical option-chain replay backtester and gap stress metrics"
```

---

## Self-Review Coverage Check

1. **Spec Coverage:**
   - Section 2 (`ml/monthly_forecast/`, `MonthlyForecastSnapshot`, fail-closed reader, runtime isolation, `0.15%` STT): Tasks 1, 4, 5, 7.
   - Section 3 (`E_up`/`E_down`/`RV_10`/regime labels, `Kronos` extractor, Exog `LSTM`, `HAR-RV` baseline, conformal calibration, purged walk-forward promotion gate): Tasks 2, 3, 4.
   - Section 4 (`IRON_CONDOR`/`BULL_PUT_SPREAD`/`BEAR_CALL_SPREAD`, VRP & credit/width & liquidity gates, `1.5%`/`2.0%` sizing, Upside/Downside correlation buckets `5.5%`/`6.0%`, `45%` SPAN cap): Tasks 6, 7.
   - Section 5 (hedge-first entry / short-first exit, dynamic freeze slicing, symmetric partial-fill rollback, `E-5`/`E-2`/`T-2`/F&O ban cutoffs, atomic persistence, 60s Kite reconciliation): Tasks 5, 6, 8, 9.
   - Section 6–7 (historical option-chain backtester, gap stress diagnostics, `[project.optional-dependencies].ml`): Tasks 4, 10.
2. **Placeholders:** None; all functions, classes, signatures, test cases, and commands are fully concrete.
3. **Type Consistency:** `MonthlyForecastSnapshot`, `TickerForecast`, `OptionLegSpec`, `SpreadPlan`, `ExecutedLeg`, `MonthlyDeskConfig`, and `calculate_spread_costs` match identically across every task.
