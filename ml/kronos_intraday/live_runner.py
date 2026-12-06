"""Live Stage A forecast runner: Kite data assembly, model resolution, and Telegram dispatch."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ml.kronos_intraday.baseline_har import HarOrbBaseline
from ml.kronos_intraday.conformal import RollingConformalCalibrator
from ml.kronos_intraday.contracts import (
    KRONOS_COLUMNS,
    MCX_CONTRACT_SPECS,
    SESSION_SPECS,
    ForecastSnapshot,
    FusionModelPort,
    NotifierPort,
    TrajectorySamplerPort,
)
from ml.kronos_intraday.data_builder import (
    PreparedSeries,
    build_kronos_frame,
    compute_prior_completed_atr14,
    compute_session_anchor,
)
from ml.kronos_intraday.exog_features import ExogBundle, build_mcx_exog_bundle, build_nse_exog_bundle
from ml.kronos_intraday.formatter import format_forecast_telegram_chunks
from ml.kronos_intraday.kite_adapter import (
    KiteClientPort,
    KiteHistoricalFeed,
)
from ml.kronos_intraday.kronos_engine import ChunkedBatchKronosSampler
from ml.kronos_intraday.session_clock import resolve_session_window
from ml.kronos_intraday.signal_aggregator import run_forecast_pipeline
from ml.kronos_intraday.universe_loader import (
    NIFTY_INDEX_TOKEN,
    UniverseInstrument,
    filter_nse_universe,
    resolve_mcx_universe,
)
from strategy.holidays import is_trading_holiday

IST = ZoneInfo("Asia/Kolkata")
logger = logging.getLogger("ml.kronos_intraday.live_runner")
_BAR_DURATION = pd.Timedelta(minutes=15)


@dataclass(frozen=True)
class LiveRunConfig:
    session: str
    output_dir: Path = Path("data")
    model_id: str = "NeoQuasar/Kronos-small"
    tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base"
    sample_count: int = 128
    engine: str = "auto"  # "auto" | "kronos" | "har"
    notify: bool = True


class HarOnlyZeroSampler:
    """Neutral trajectory stub used when running baseline_orb_har without GPU Kronos installed."""

    def sample_paths_batch(
        self,
        df_list: Sequence[pd.DataFrame],
        x_timestamps: Sequence[pd.Series],
        y_timestamps: Sequence[pd.Series],
        pred_len: int,
        sample_count: int,
        seed: int,
    ) -> np.ndarray:
        _ = (x_timestamps, y_timestamps, seed)
        out = np.zeros((len(df_list), sample_count, pred_len, len(KRONOS_COLUMNS)), dtype=np.float32)
        for idx, df in enumerate(df_list):
            s0 = float(df["close"].iloc[-1]) if not df.empty else 1.0
            out[idx, :, :, :4] = s0
        return out


def resolve_sampler_and_model(
    engine: str,
    model_id: str,
    tokenizer_id: str,
    horizon_bars: int,
    bars_per_year: float,
) -> Tuple[TrajectorySamplerPort, FusionModelPort, str]:
    """Resolves Stage 1 sampler and Stage 2 model with safe fallback in auto mode."""
    mode = engine.lower()
    if mode not in ("auto", "kronos", "har"):
        raise ValueError(f"Invalid engine mode: {engine}")

    if mode in ("auto", "kronos"):
        try:
            sampler = ChunkedBatchKronosSampler.from_pretrained(model_id=model_id, tokenizer_id=tokenizer_id)
            from ml.kronos_intraday.baseline_har import KronosPassthroughModel

            return sampler, KronosPassthroughModel(), model_id
        except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
            if mode == "kronos":
                raise RuntimeError(f"Kronos engine requested but unavailable: {exc}") from exc
            logger.warning("Kronos runtime unavailable (%s); falling back to baseline_orb_har.", exc)

    return HarOnlyZeroSampler(), HarOrbBaseline(horizon_bars=horizon_bars, bars_per_year=bars_per_year), "har-baseline-only"


def _candles_to_df(rows: Sequence[Dict[str, Any]], cutoff_naive: datetime) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows)
    dt = pd.to_datetime(df["date"])
    if isinstance(dt.dtype, pd.DatetimeTZDtype):
        dt = dt.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["date"] = dt
    df = df[df["date"] + _BAR_DURATION <= cutoff_naive].sort_values("date").drop_duplicates("date", keep="last")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _prepare_instrument_series(
    inst: UniverseInstrument,
    candles_15m: pd.DataFrame,
    daily_df: pd.DataFrame,
    trade_date: date,
    lookback: int,
) -> PreparedSeries:
    if len(candles_15m) < lookback:
        raise ValueError(f"DATA_INCOMPLETE: {inst.symbol} has {len(candles_15m)} < {lookback} completed 15m bars")
    tail_df = candles_15m.tail(lookback).reset_index(drop=True)
    expected_grid = tail_df["date"]
    is_index = inst.symbol == "NIFTY 50"
    mult = 1.0 if inst.segment == "NSE" else MCX_CONTRACT_SPECS[inst.symbol].point_multiplier
    x_df, missing_count = build_kronos_frame(tail_df, expected_grid, is_index=is_index, point_multiplier=mult)
    today_bars = tail_df[tail_df["date"].dt.date == trade_date]
    anchor_bars = today_bars if not today_bars.empty else tail_df.tail(3)
    anchor_type, anchor_val = compute_session_anchor(anchor_bars, is_index=is_index)
    atr14 = compute_prior_completed_atr14(daily_df, trade_date=trade_date)
    return PreparedSeries(
        symbol=inst.symbol,
        x_df=x_df,
        x_timestamp=expected_grid,
        S0=float(x_df["close"].iloc[-1]),
        ref_anchor_type=anchor_type,
        ref_anchor=anchor_val,
        atr14_daily=atr14,
        missing_bars=missing_count,
    )


def run_live_forecast_session(
    config: LiveRunConfig,
    kite: KiteClientPort,
    now_ist: Optional[datetime] = None,
    notifier: Optional[NotifierPort] = None,
    momentum_symbols: Optional[Sequence[str]] = None,
    sector_map: Optional[Dict[str, str]] = None,
    ban_symbols: Optional[Set[str]] = None,
    earnings_blackout: Optional[Set[str]] = None,
    mcx_symbols: Optional[Sequence[str]] = None,
    min_request_interval: float = 0.38,
) -> ForecastSnapshot:
    """Runs one end-to-end PREDICT_ONLY forecast session using Kite Connect and dispatches Telegram chunks."""
    now = now_ist or datetime.now(IST)
    trade_date = now.date()
    sess_key = config.session.upper()
    spec = SESSION_SPECS[sess_key]
    window = resolve_session_window(sess_key, trade_date)
    cutoff_naive = now.astimezone(IST).replace(tzinfo=None)
    feed = KiteHistoricalFeed(kite, min_interval_seconds=min_request_interval)

    if spec.segment == "NSE":
        nse_insts = kite.instruments("NSE")
        nifty_token = next(
            (int(i["instrument_token"]) for i in nse_insts if str(i.get("tradingsymbol", "")).upper() == "NIFTY 50"),
            NIFTY_INDEX_TOKEN,
        )
        instruments = [
            UniverseInstrument(
                symbol="NIFTY 50",
                segment="NSE",
                underlying_contract="NSE:NIFTY 50",
                instrument_token=nifty_token,
                sector_or_group="INDEX",
                execution_enabled=True,
            )
        ]
        if momentum_symbols:
            nfo_insts = kite.instruments("NFO")
            instruments = filter_nse_universe(
                momentum_symbols=list(momentum_symbols),
                nfo_instruments=nfo_insts,
                nse_instruments=nse_insts,
                ban_symbols=ban_symbols or set(),
                earnings_blackout=earnings_blackout or set(),
                sector_map=sector_map or {},
            )
        lookback_start = now - timedelta(days=38)
    else:
        mcx_insts = kite.instruments("MCX")
        instruments = (
            resolve_mcx_universe(mcx_insts, trade_date=trade_date, symbols=mcx_symbols)
            if mcx_symbols is not None
            else resolve_mcx_universe(mcx_insts, trade_date=trade_date)
        )
        lookback_start = now - timedelta(days=18)

    daily_start = now - timedelta(days=45)
    prepared_map: Dict[str, PreparedSeries] = {}
    exog_map: Dict[str, ExogBundle] = {}

    nifty_15m: Optional[pd.DataFrame] = None
    vix_15m: Optional[pd.DataFrame] = None
    if spec.segment == "NSE":
        nifty_rows = feed.fetch_candles(NIFTY_INDEX_TOKEN, lookback_start, now, "15minute")
        nifty_15m = _candles_to_df(nifty_rows, cutoff_naive)
        vix_token = next(
            (int(i["instrument_token"]) for i in nse_insts if str(i.get("tradingsymbol", "")).upper() == "INDIA VIX"),
            None,
        )
        if vix_token:
            vix_15m = _candles_to_df(feed.fetch_candles(vix_token, now - timedelta(days=10), now, "15minute"), cutoff_naive)

    for inst in instruments:
        if inst.instrument_token <= 0:
            continue
        try:
            if inst.symbol == "NIFTY 50" and nifty_15m is not None:
                c15 = nifty_15m
            else:
                c15 = _candles_to_df(feed.fetch_candles(inst.instrument_token, lookback_start, now, "15minute"), cutoff_naive)
            daily_rows = feed.fetch_candles(inst.instrument_token, daily_start, now, "day")
            daily_df = pd.DataFrame(daily_rows)
            prep = _prepare_instrument_series(inst, c15, daily_df, trade_date, spec.lookback)
            prepared_map[inst.symbol] = prep
            if spec.segment == "NSE":
                assert nifty_15m is not None
                exog_map[inst.symbol] = build_nse_exog_bundle(c15, nifty_15m, vix_15m, now, prep.atr14_daily)
            else:
                days_exp = float((inst.active_option_expiry - trade_date).days) if inst.active_option_expiry else 15.0
                exog_map[inst.symbol] = build_mcx_exog_bundle(c15, None, None, None, now, days_to_expiry=days_exp)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            logger.warning("Skipping %s during %s data build: %s", inst.symbol, sess_key, exc)

    bars_per_year = 252.0 * (25.0 if spec.segment == "NSE" else 59.0)
    sampler, fusion_model, ckpt = resolve_sampler_and_model(
        engine=config.engine,
        model_id=config.model_id,
        tokenizer_id=config.tokenizer_id,
        horizon_bars=window.pred_len,
        bars_per_year=bars_per_year,
    )
    cal_path = config.output_dir / f"kronos_conformal_{sess_key.lower()}.json"
    calibrator = RollingConformalCalibrator.load(cal_path, window_size=100)
    out_path = config.output_dir / f"kronos_forecast_{sess_key.lower()}.json"

    snapshot = run_forecast_pipeline(
        session=sess_key,
        trade_date=trade_date,
        now_ist=now,
        instruments=instruments,
        prepared_map=prepared_map,
        exog_map=exog_map,
        sampler=sampler,
        fusion_model=fusion_model,
        calibrator=calibrator,
        output_path=out_path,
        model_checkpoint=ckpt,
        sample_count=config.sample_count,
    )

    if config.notify and notifier is not None:
        for chunk in format_forecast_telegram_chunks(snapshot, max_chars=4096):
            notifier.send_message(chunk)

    return snapshot


def next_daemon_runs(
    now_ist: datetime,
    sessions: Sequence[str] = ("NSE", "MCX_DAY", "MCX_EVE"),
) -> Tuple[datetime, List[str]]:
    """Finds the next chronological IST trigger timestamp and all sessions firing at that timestamp."""
    ref = now_ist.astimezone(IST)
    candidates: List[Tuple[datetime, str]] = []
    for day_offset in range(0, 10):
        d = ref.date() + timedelta(days=day_offset)
        for raw_sess in sessions:
            sess = raw_sess.upper()
            if sess == "NSE" and is_trading_holiday(d)[0]:
                continue
            if sess in ("MCX_DAY", "MCX_EVE") and d.weekday() >= 5:
                continue
            win = resolve_session_window(sess, d)
            trig = datetime.combine(d, win.trigger_ist, tzinfo=IST)
            if trig > ref:
                candidates.append((trig, sess))
    if not candidates:
        raise RuntimeError("No upcoming trading session trigger found within 10 days.")
    earliest_ts = min(ts for ts, _ in candidates)
    due = [sess for ts, sess in candidates if ts == earliest_ts]
    return earliest_ts, due
