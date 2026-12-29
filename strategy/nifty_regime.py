"""NIFTY 09:45 opening-range and ADX gateway for new intraday positions."""
from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from kite.client import is_token_error
from notifications.formatters import format_nifty_regime_classified
from notifications.telegram import TelegramNotifier
from strategy.indicators import compute_adx14, compute_mtf_rsi
from strategy.option_chain import NIFTY_INDEX_TOKEN
from strategy.state_store import JsonStateStore

logger = logging.getLogger("strategy.nifty_regime")
IST = ZoneInfo("Asia/Kolkata")
INDIA_VIX_SYMBOL = "NSE:INDIA VIX"
DEFAULT_STATE_FILE = Path("data/nifty_regime.json")
DEFAULT_LOG_FILE = Path("data/nifty_regime_log.csv")
_KNOWN_DECISION_KEYS = {
    "regime",
    "direction",
    "confidence",
    "conviction",
    "primary_driver",
    "rationale",
    "source",
    "timestamp",
    "features",
}
_VALID_REGIMES = ("DIRECTIONAL", "NON_DIRECTIONAL", "CASH_SKIP")
_VALID_DIRECTIONS = ("BULLISH", "BEARISH", "NEUTRAL")
_VALID_SOURCES = ("LLM_GEMINI", "DETERMINISTIC_FALLBACK", "OPENING_RANGE_V1")


@dataclass
class NiftyRegimeDecision:
    regime: Literal["DIRECTIONAL", "NON_DIRECTIONAL", "CASH_SKIP"]
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    confidence: float
    conviction: str
    primary_driver: str
    rationale: str
    source: Literal["LLM_GEMINI", "DETERMINISTIC_FALLBACK", "OPENING_RANGE_V1"]
    timestamp: str
    features: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(self.extra)
        payload.update({
            "regime": self.regime,
            "direction": self.direction,
            "confidence": self.confidence,
            "conviction": self.conviction,
            "primary_driver": self.primary_driver,
            "rationale": self.rationale,
            "source": self.source,
            "timestamp": self.timestamp,
            "features": dict(self.features),
        })
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NiftyRegimeDecision":
        raw_regime = str(data.get("regime", "CASH_SKIP")).upper()
        regime = cast(
            Literal["DIRECTIONAL", "NON_DIRECTIONAL", "CASH_SKIP"],
            raw_regime if raw_regime in _VALID_REGIMES else "CASH_SKIP",
        )
        raw_dir = str(data.get("direction", "NEUTRAL")).upper()
        direction = cast(
            Literal["BULLISH", "BEARISH", "NEUTRAL"],
            raw_dir if raw_dir in _VALID_DIRECTIONS else "NEUTRAL",
        )
        raw_src = str(data.get("source", "OPENING_RANGE_V1")).upper()
        source = cast(
            Literal["LLM_GEMINI", "DETERMINISTIC_FALLBACK", "OPENING_RANGE_V1"],
            raw_src if raw_src in _VALID_SOURCES else "OPENING_RANGE_V1",
        )
        raw_conf = data.get("confidence", 0.0)
        raw_features = data.get("features")
        extra = {k: v for k, v in data.items() if k not in _KNOWN_DECISION_KEYS}
        return cls(
            regime=regime,
            direction=direction,
            confidence=float(raw_conf) if raw_conf is not None else 0.0,
            conviction=str(data.get("conviction", "UNRATED")),
            primary_driver=str(data.get("primary_driver", "")),
            rationale=str(data.get("rationale", "")),
            source=source,
            timestamp=str(data.get("timestamp", "")),
            features=dict(raw_features) if isinstance(raw_features, dict) else {},
            extra=extra,
        )


def extract_0945_features(
    df_5m: pd.DataFrame,
    vix_data: Optional[Dict[str, Any]] = None,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Computes standard feature vector from 09:15-09:45 5m candles."""
    if df_5m.empty:
        return {}

    df = df_5m.copy()
    ts_col = "date" if "date" in df.columns else ("timestamps" if "timestamps" in df.columns else df.columns[0])
    df["dt"] = pd.to_datetime(df[ts_col])
    if df["dt"].dt.tz is not None:
        df["dt"] = df["dt"].dt.tz_convert(IST).dt.tz_localize(None)
    df = df.sort_values("dt")

    ref_date = now_dt.date() if now_dt else df["dt"].dt.date.max()
    day_df = df[df["dt"].dt.date == ref_date].sort_values("dt").reset_index(drop=True)
    if day_df.empty:
        return {}

    # Filter strictly to completed bars before 09:45:00
    expected = pd.date_range(datetime.combine(ref_date, time(9, 15)), periods=6, freq="5min")
    m_bars = day_df[day_df["dt"].between(expected[0], expected[-1])]
    if list(m_bars["dt"]) != list(expected) or (now_dt and now_dt.time() < time(9, 45)):
        return {}
    prices = m_bars[["open", "high", "low", "close"]]
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        return {}

    open_px = float(m_bars.iloc[0]["open"])
    high_px = float(m_bars["high"].max())
    low_px = float(m_bars["low"].min())
    close_px = float(m_bars.iloc[-1]["close"])
    range_pts = high_px - low_px
    range_pct = (range_pts / open_px) * 100.0 if open_px > 0 else 0.0

    # Indicators on entire df for accuracy
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["adx14"] = compute_adx14(df)
    df_mtf = compute_mtf_rsi(df, now_dt=now_dt)

    last_idx = m_bars.index[-1]
    latest_row = day_df.loc[last_idx]
    ema9_val = float(df.loc[df["dt"] == latest_row["dt"], "ema9"].iloc[-1]) if "ema9" in df else close_px
    ema21_val = float(df.loc[df["dt"] == latest_row["dt"], "ema21"].iloc[-1]) if "ema21" in df else close_px
    adx_val = float(df.loc[df["dt"] == latest_row["dt"], "adx14"].iloc[-1]) if "adx14" in df else 20.0
    rsi5_val = float(df_mtf.loc[df_mtf["dt"] == latest_row["dt"], "rsi5"].iloc[-1]) if "rsi5" in df_mtf else 50.0
    rsi15_val = float(df_mtf.loc[df_mtf["dt"] == latest_row["dt"], "rsi15"].iloc[-1]) if "rsi15" in df_mtf else 50.0

    # Cumulative TP / VWAP
    tp = (m_bars["high"] + m_bars["low"] + m_bars["close"]) / 3.0
    vwap = float(tp.expanding().mean().iloc[-1])

    # India VIX
    vix_ltp = None
    vix_change_pct = None
    if vix_data and vix_data.get("last_price"):
        vix_ltp = float(vix_data["last_price"])
        vix_ohlc = vix_data.get("ohlc", {})
        prev_close = float(vix_ohlc.get("close") or 0.0)
        if prev_close > 0:
            vix_change_pct = round(((vix_ltp - prev_close) / prev_close) * 100.0, 2)

    return {
        "open": round(open_px, 2),
        "high": round(high_px, 2),
        "low": round(low_px, 2),
        "close": round(close_px, 2),
        "range_pts": round(range_pts, 2),
        "range_pct": range_pct,
        "vwap": round(vwap, 2),
        "ema9": round(ema9_val, 2),
        "ema21": round(ema21_val, 2),
        "adx14": adx_val,
        "rsi5": round(rsi5_val, 1),
        "rsi15": round(rsi15_val, 1),
        "ema9_above_ema21": ema9_val > ema21_val,
        "price_above_vwap": close_px > vwap,
        "india_vix": round(vix_ltp, 2) if vix_ltp is not None else None,
        "vix_change_pct": vix_change_pct,
    }


class NiftyRegimeClassifier:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-3.5-flash-lite",
        state_file: Optional[Path | str] = None,
        log_file: Optional[Path | str] = None,
        notifier: Optional[TelegramNotifier] = None,
        timeout_ms: int = 15000,
        client: Any = None,
    ) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "") if api_key is None else api_key
        self.model = model
        # Which model actually answered last (may be the hardcoded fallback, not self.model).
        self.last_served_model: Optional[str] = None
        self.state_file = Path(state_file or DEFAULT_STATE_FILE)
        self.log_file = Path(log_file or DEFAULT_LOG_FILE)
        self.notifier = notifier
        self.timeout_ms = timeout_ms
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            return None
        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=self.timeout_ms),
        )
        return self._client

    def _fallback_decision(self, features: Dict[str, Any], now_ist: datetime, reason: str) -> NiftyRegimeDecision:
        range_pct = float(features.get("range_pct", 0.0))
        adx14 = float(features.get("adx14", 20.0))
        ema9_above = bool(features.get("ema9_above_ema21", False))

        regime: Literal["DIRECTIONAL", "NON_DIRECTIONAL", "CASH_SKIP"]
        direction: Literal["BULLISH", "BEARISH", "NEUTRAL"]
        # Deterministic 0.60% rule
        if range_pct >= 0.60 and adx14 >= 18.0:
            regime = "DIRECTIONAL"
            direction = "BULLISH" if ema9_above else "BEARISH"
            rationale = f"Deterministic fallback ({reason}): Range {range_pct:.2f}% >= 0.60% and ADX {adx14:.1f} >= 18.0"
        else:
            regime = "NON_DIRECTIONAL"
            direction = "NEUTRAL"
            rationale = f"Deterministic fallback ({reason}): Range {range_pct:.2f}% < 0.60% indicates range-bound theta regime"

        return NiftyRegimeDecision(
            regime=regime,
            direction=direction,
            confidence=0.70,
            conviction="MEDIUM",
            primary_driver="FALLBACK_RANGE_THRESHOLD",
            rationale=rationale,
            source="DETERMINISTIC_FALLBACK",
            timestamp=now_ist.isoformat(),
            features=features,
        )

    def classify_with_llm(
        self,
        features: Dict[str, Any],
        headlines: List[str],
        now_ist: datetime,
    ) -> NiftyRegimeDecision:
        client = self._get_client()
        if client is None:
            return self._fallback_decision(features, now_ist, "No GEMINI_API_KEY configured")

        prompt = (
            "You are an expert quantitative derivative strategist classifying NIFTY 50 morning market regime at 09:45 AM IST.\n"
            f"Today: {now_ist.strftime('%Y-%m-%d')} ({now_ist.strftime('%A')}).\n"
            "Task: Decide which desk trades today — DIRECTIONAL (30m ORB / credit spread), "
            "NON_DIRECTIONAL (10:00 AM short strangle for theta decay), or CASH_SKIP (event risk / erratic chop).\n"
            f"Market Features (09:15-09:45 IST): {json.dumps(features)}\n"
            "News Headlines: " + (" | ".join(headlines[:5]) if headlines else "NONE PROVIDED") + "\n"
            "Rules (apply in order, first match wins):\n"
            "1. If features are missing or incomplete -> CASH_SKIP. Never guess from absent data.\n"
            "2. Range < 0.50% AND ADX14 < 18 AND abs(VIX change %) < 3 -> NON_DIRECTIONAL.\n"
            "3. Range >= 0.60% AND ADX14 >= 18 -> DIRECTIONAL. Direction: BULLISH if ema9_above_ema21 is true, "
            "BEARISH if false; use NEUTRAL only when ema9_above_ema21 and price_above_vwap disagree.\n"
            "4. Range 0.50-0.60%, conflicting signals, or a high-impact event in the headlines -> CASH_SKIP.\n"
            "5. When torn between NON_DIRECTIONAL and CASH_SKIP, choose CASH_SKIP: a skipped day is cheaper "
            "than a naked short on a trend day.\n"
            "Return ONLY this JSON (rationale max 25 words):\n"
            '{"regime": "DIRECTIONAL|NON_DIRECTIONAL|CASH_SKIP", "direction": "BULLISH|BEARISH|NEUTRAL", '
            '"confidence": 0.0-1.0, "conviction": "LOW|MEDIUM|HIGH", "primary_driver": "short string", '
            '"rationale": "max 25 words"}'
        )

        models_to_try = [self.model]
        if self.model != "gemini-3.5-flash-lite":
            models_to_try.append("gemini-3.5-flash-lite")

        for m in models_to_try:
            try:
                try:
                    from google.genai import types
                    cfg = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2)
                    resp = client.models.generate_content(model=m, contents=prompt, config=cfg)
                except Exception:
                    resp = client.models.generate_content(model=m, contents=prompt)

                raw_text = (getattr(resp, "text", "") or "").strip()
                if raw_text.startswith("```"):
                    raw_text = raw_text.strip("`").lstrip("json").strip()
                data = json.loads(raw_text)

                regime = data["regime"]
                direction = data["direction"]
                if regime not in ("DIRECTIONAL", "NON_DIRECTIONAL", "CASH_SKIP"):
                    raise ValueError(f"Invalid regime: {regime}")
                if direction not in ("BULLISH", "BEARISH", "NEUTRAL"):
                    raise ValueError(f"Invalid direction: {direction}")

                confidence = max(0.0, min(1.0, float(data.get("confidence", 0.75))))
                conviction = str(data.get("conviction", "MEDIUM")).strip().upper()
                if conviction not in ("LOW", "MEDIUM", "HIGH"):
                    conviction = "MEDIUM"
                self.last_served_model = m
                if m != self.model:
                    logger.warning(
                        "Configured regime model %r failed; this decision came from the fallback %r. "
                        "Fix GEMINI_MODEL to make the configured model take effect.",
                        self.model, m,
                    )
                return NiftyRegimeDecision(
                    regime=regime,
                    direction=direction,
                    confidence=confidence,
                    conviction=conviction,
                    primary_driver=str(data.get("primary_driver", "MACRO_PRICE_ACTION")),
                    rationale=str(data.get("rationale", ""))[:300],
                    source="LLM_GEMINI",
                    timestamp=now_ist.isoformat(),
                    features=features,
                )
            except Exception as e:
                logger.warning("Gemini model %s failed: %s", m, e)
                continue

        return self._fallback_decision(features, now_ist, "Gemini API error/timeout")

    def save_state(self, decision: NiftyRegimeDecision) -> None:
        JsonStateStore(self.state_file).save(decision.to_dict())

    def load_today_state(self, today: date) -> Optional[NiftyRegimeDecision]:
        if not self.state_file.exists():
            return None
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            ts = str(data.get("timestamp") or "")
            if ts and datetime.fromisoformat(ts).date() == today:
                return NiftyRegimeDecision.from_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.warning("Error reading %s: %s", self.state_file, e)
        return None

    def log_verdict_csv(self, decision: NiftyRegimeDecision) -> None:
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.log_file.exists() or self.log_file.stat().st_size == 0
            cols = [
                "timestamp", "regime", "direction", "confidence", "conviction",
                "primary_driver", "source", "range_pct", "adx14", "india_vix", "rationale"
            ]
            row = {
                "timestamp": decision.timestamp,
                "regime": decision.regime,
                "direction": decision.direction,
                "confidence": decision.confidence,
                "conviction": decision.conviction,
                "primary_driver": decision.primary_driver,
                "source": decision.source,
                "range_pct": decision.features.get("range_pct", ""),
                "adx14": decision.features.get("adx14", ""),
                "india_vix": decision.features.get("india_vix", ""),
                "rationale": decision.rationale,
            }
            with open(self.log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=cols)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
        except (OSError, csv.Error, TypeError, ValueError) as e:
            logger.warning("Failed to log regime decision to %s: %s", self.log_file, e)

    def evaluate_0945(
        self,
        kite: Any,
        now_dt: Optional[datetime] = None,
        headlines: Optional[List[str]] = None,
        df_5m: Optional[pd.DataFrame] = None,
    ) -> NiftyRegimeDecision:
        now = now_dt or datetime.now(IST)

        # Check if already evaluated today
        existing = self.load_today_state(now.date())
        if existing is not None and existing.source == "OPENING_RANGE_V1":
            return existing

        # Fetch 5m candles if not provided
        if df_5m is None and kite is not None and hasattr(kite, "historical_data"):
            start_dt = now - timedelta(days=10)
            try:
                records = kite.historical_data(NIFTY_INDEX_TOKEN, start_dt, now, "5minute")
                df_5m = pd.DataFrame(records)
            except Exception as e:
                if is_token_error(e):
                    logger.error("Auth/token failure fetching 5m candles for NIFTY: %s", e)
                    raise
                logger.error("Failed to fetch 5m candles for NIFTY: %s", e)

        # Fetch India VIX quote if available
        vix_data = None
        if kite is not None and hasattr(kite, "quote"):
            try:
                vq = kite.quote([INDIA_VIX_SYMBOL])
                vix_data = vq.get(INDIA_VIX_SYMBOL, {})
            except Exception as e:
                if is_token_error(e):
                    logger.error("Auth/token failure fetching India VIX quote: %s", e)
                    raise
                logger.debug("Failed to fetch India VIX quote: %s", e)

        effective_df = df_5m if df_5m is not None else pd.DataFrame()
        features = extract_0945_features(effective_df, vix_data=vix_data, now_dt=now)
        regime: Literal["DIRECTIONAL", "NON_DIRECTIONAL", "CASH_SKIP"] = "CASH_SKIP"
        if features:
            width, adx = features["range_pct"], features["adx14"]
            if width < 0.50 and adx < 18:
                regime = "NON_DIRECTIONAL"
            elif 0.60 <= width <= 0.65 and adx >= 18:
                regime = "DIRECTIONAL"
            reason = f"Opening range {width:.4f}%, ADX {adx:.2f}"
        else:
            reason = "Complete opening candles unavailable"
        decision = NiftyRegimeDecision(
            regime=regime, direction="NEUTRAL", confidence=0.0, conviction="UNRATED",
            primary_driver="OPENING_RANGE_ADX", rationale=reason, source="OPENING_RANGE_V1",
            timestamp=now.isoformat(), features=features,
        )
        if now.time() < time(9, 45):
            return decision
        self.save_state(decision)
        self.log_verdict_csv(decision)

        # Telegram Alert
        if self.notifier:
            try:
                self.notifier.send_message(
                    format_nifty_regime_classified(
                        regime=decision.regime,
                        direction=decision.direction,
                        conviction=decision.conviction,
                        confidence=decision.confidence,
                        source=decision.source,
                        range_pct=decision.features.get("range_pct") or 0.0,
                        india_vix=decision.features.get("india_vix", 0.0),
                        rationale=decision.rationale,
                    )
                )
            except Exception as te:
                logger.warning("Failed to dispatch regime Telegram alert: %s", te)

        logger.info(
            "[REGIME 09:45] Decision: %s (%s) | Conviction=%s Conf=%.2f Source=%s | Range=%.2f%% VIX=%s",
            decision.regime,
            decision.direction,
            decision.conviction,
            decision.confidence,
            decision.source,
            decision.features.get("range_pct", 0.0),
            decision.features.get("india_vix", 0.0),
        )
        return decision
