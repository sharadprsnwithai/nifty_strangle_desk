import json
from datetime import datetime
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from strategy.nifty_regime import (
    NiftyRegimeClassifier,
    extract_0945_features,
)

IST = ZoneInfo("Asia/Kolkata")


def _make_morning_df(range_pct=0.40, base_dt=None):
    if base_dt is None:
        base_dt = datetime(2026, 11, 30, 9, 15)
    rows = []
    open_p = 24000.0
    half_range = (open_p * (range_pct / 100.0)) / 2.0
    # 6 bars: 09:15, 09:20, 09:25, 09:30, 09:35, 09:40
    for i in range(6):
        dt = base_dt + pd.Timedelta(minutes=5 * i)
        c = open_p + (half_range if i % 2 == 0 else -half_range)
        rows.append({
            "date": dt,
            "open": open_p,
            "high": open_p + half_range,
            "low": open_p - half_range,
            "close": c,
            "volume": 1000,
        })
    return pd.DataFrame(rows)


def test_extract_0945_features():
    df = _make_morning_df(range_pct=0.50)
    vix = {"last_price": 14.5, "ohlc": {"close": 15.0}}
    feat = extract_0945_features(df, vix_data=vix, now_dt=datetime(2026, 11, 30, 9, 45, tzinfo=IST))

    assert "range_pct" in feat
    assert abs(feat["range_pct"] - 0.50) < 0.05
    assert feat["india_vix"] == 14.5
    assert feat["vix_change_pct"] < 0  # 14.5 vs 15.0


def test_deterministic_fallback_decision(tmp_path):
    classifier = NiftyRegimeClassifier(
        api_key="",
        state_file=tmp_path / "nifty_regime.json",
        log_file=tmp_path / "nifty_regime_log.csv",
    )
    now = datetime(2026, 11, 30, 9, 45, tzinfo=IST)

    # 1. Low range -> NON_DIRECTIONAL
    feat_low = {"range_pct": 0.35, "adx14": 15.0, "ema9_above_ema21": True}
    d1 = classifier.classify_with_llm(feat_low, [], now)
    assert d1.regime == "NON_DIRECTIONAL"
    assert d1.source == "DETERMINISTIC_FALLBACK"

    # 2. High range >= 0.60% -> DIRECTIONAL
    feat_high = {"range_pct": 0.75, "adx14": 24.0, "ema9_above_ema21": True}
    d2 = classifier.classify_with_llm(feat_high, [], now)
    assert d2.regime == "DIRECTIONAL"
    assert d2.direction == "BULLISH"
    assert d2.source == "DETERMINISTIC_FALLBACK"


def test_llm_classification_with_mock_client(tmp_path):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = json.dumps({
        "regime": "DIRECTIONAL",
        "direction": "BEARISH",
        "confidence": 0.88,
        "conviction": "HIGH",
        "primary_driver": "BREAKOUT_DOWN",
        "rationale": "Violent gap down breakdown below support.",
    })
    mock_client.models.generate_content.return_value = mock_resp

    classifier = NiftyRegimeClassifier(
        api_key="fake-key",
        state_file=tmp_path / "nifty_regime.json",
        log_file=tmp_path / "nifty_regime_log.csv",
        client=mock_client,
    )

    now = datetime(2026, 11, 30, 9, 45, tzinfo=IST)
    df = _make_morning_df(range_pct=0.70)
    decision = classifier.classify_with_llm(extract_0945_features(df, now_dt=now), [], now)
    classifier.save_state(decision)
    classifier.log_verdict_csv(decision)

    assert decision.regime == "DIRECTIONAL"
    assert decision.direction == "BEARISH"
    assert decision.confidence == 0.88
    assert decision.source == "LLM_GEMINI"

    # Verify state saved
    loaded = classifier.load_today_state(now.date())
    assert loaded is not None
    assert loaded.regime == "DIRECTIONAL"

    # Verify CSV logged
    assert classifier.log_file.exists()
    content = classifier.log_file.read_text(encoding="utf-8")
    assert "DIRECTIONAL" in content
    assert "BEARISH" in content


def test_evaluate_0945_with_no_candles_skips_llm(tmp_path):
    """Rule 1 enforced in code: no 09:15-09:45 feature data -> fallback, never ask the LLM."""
    mock_client = MagicMock()
    classifier = NiftyRegimeClassifier(
        api_key="fake-key",
        state_file=tmp_path / "nifty_regime.json",
        log_file=tmp_path / "nifty_regime_log.csv",
        client=mock_client,
    )
    now = datetime(2026, 11, 30, 9, 45, tzinfo=IST)

    decision = classifier.evaluate_0945(kite=None, now_dt=now, df_5m=pd.DataFrame())

    assert decision.regime == "CASH_SKIP"
    assert decision.source == "OPENING_RANGE_V1"
    mock_client.models.generate_content.assert_not_called()


def test_llm_response_confidence_and_conviction_are_sanitized(tmp_path):
    """Model returning confidence as a percent and a free-text conviction must be normalized."""
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = json.dumps({
        "regime": "DIRECTIONAL",
        "direction": "BEARISH",
        "confidence": 85,
        "conviction": "HIGH-ish",
        "primary_driver": "BREAKDOWN",
        "rationale": "Gap down below support with expanding ADX.",
    })
    mock_client.models.generate_content.return_value = mock_resp

    classifier = NiftyRegimeClassifier(
        api_key="fake-key",
        state_file=tmp_path / "nifty_regime.json",
        log_file=tmp_path / "nifty_regime_log.csv",
        client=mock_client,
    )
    now = datetime(2026, 11, 30, 9, 45, tzinfo=IST)

    decision = classifier.classify_with_llm(extract_0945_features(_make_morning_df(range_pct=0.70), now_dt=now), [], now)

    assert decision.confidence == 1.0
    assert decision.conviction == "MEDIUM"


def test_prompt_carries_date_context_and_low_temperature(tmp_path):
    """Prompt must state the date (event/expiry awareness) and the call must pin temperature."""
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.text = json.dumps({
        "regime": "NON_DIRECTIONAL",
        "direction": "NEUTRAL",
        "confidence": 0.7,
        "conviction": "MEDIUM",
        "primary_driver": "RANGE_BOUND",
        "rationale": "Quiet range, low ADX.",
    })
    mock_client.models.generate_content.return_value = mock_resp

    classifier = NiftyRegimeClassifier(
        api_key="fake-key",
        state_file=tmp_path / "nifty_regime.json",
        log_file=tmp_path / "nifty_regime_log.csv",
        client=mock_client,
    )
    now = datetime(2026, 11, 30, 9, 45, tzinfo=IST)

    classifier.classify_with_llm(extract_0945_features(_make_morning_df(range_pct=0.40), now_dt=now), [], now)

    call = mock_client.models.generate_content.call_args
    prompt = call.kwargs["contents"]
    assert "2026-11-30" in prompt
    assert "Monday" in prompt
    config = call.kwargs.get("config")
    temperature = getattr(config, "temperature", None)
    assert temperature is not None and temperature <= 0.2


@pytest.mark.parametrize(("width", "adx", "expected"), [
    (0.499, 17.99, "NON_DIRECTIONAL"), (0.5, 17, "CASH_SKIP"),
    (0.4, 18, "CASH_SKIP"), (0.52, 35.7, "CASH_SKIP"),
    (0.60, 18, "DIRECTIONAL"), (0.65, 22, "DIRECTIONAL"),
    (0.651, 30, "CASH_SKIP"),
])
def test_opening_range_gateway(tmp_path, monkeypatch, width, adx, expected):
    classifier = NiftyRegimeClassifier(state_file=tmp_path / "state.json", log_file=tmp_path / "log.csv")
    now = datetime(2026, 11, 30, 9, 45, tzinfo=IST)
    monkeypatch.setattr("strategy.nifty_regime.extract_0945_features",
                        lambda *args, **kwargs: {"range_pct": width, "adx14": adx})
    result = classifier.evaluate_0945(kite=None, now_dt=now)
    assert result.regime == expected
    assert result.direction == "NEUTRAL"
    assert classifier.load_today_state(now.date()) == result


def test_partial_opening_cannot_authorize_or_cache_early(tmp_path):
    classifier = NiftyRegimeClassifier(state_file=tmp_path / "state.json", log_file=tmp_path / "log.csv")
    bars = _make_morning_df()
    early = datetime(2026, 11, 30, 9, 44, tzinfo=IST)
    assert classifier.evaluate_0945(None, early, df_5m=bars).regime == "CASH_SKIP"
    assert not classifier.state_file.exists()
    result = classifier.evaluate_0945(None, early.replace(minute=45), df_5m=bars.drop(index=2))
    assert result.regime == "CASH_SKIP"



def test_nifty_regime_decision_from_dict_lossless_and_vix_token_propagation(tmp_path):
    from kiteconnect.exceptions import TokenException
    from strategy.nifty_regime import NiftyRegimeDecision

    raw = {
        "regime": "NON_DIRECTIONAL",
        "direction": "NEUTRAL",
        "confidence": 0.75,
        "conviction": "MEDIUM",
        "primary_driver": "OPENING_RANGE_ADX",
        "rationale": "Quiet morning range.",
        "source": "OPENING_RANGE_V1",
        "timestamp": "2026-11-30T09:45:00+05:30",
        "features": {"range_pct": 0.35, "adx14": 14.0},
        "schema_version": 2,
        "desk_note": "preserve me",
    }
    dec = NiftyRegimeDecision.from_dict(raw)
    assert dec.to_dict()["schema_version"] == 2
    assert dec.to_dict()["desk_note"] == "preserve me"

    mock_kite = MagicMock()
    mock_kite.quote.side_effect = TokenException("Token expired on VIX quote")
    classifier = NiftyRegimeClassifier(state_file=tmp_path / "r.json", log_file=tmp_path / "r.csv")
    now = datetime(2026, 11, 30, 9, 45, tzinfo=IST)
    bars = _make_morning_df(range_pct=0.40)
    with pytest.raises(TokenException):
        classifier.evaluate_0945(mock_kite, now_dt=now, df_5m=bars)
