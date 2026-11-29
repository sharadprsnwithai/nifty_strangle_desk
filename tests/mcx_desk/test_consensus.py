from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from strategy.mcx_desk.models import GatewayVerdict
from strategy.mcx_desk.consensus import ConsensusEngine, log_verdict_csv

IST = ZoneInfo("Asia/Kolkata")


def _v(name, direction, horizon="INTRADAY", conf=0.8, conv=None, veto=False, err=None):
    now = datetime(2026, 11, 29, 18, 0, tzinfo=IST)
    return GatewayVerdict(
        gateway_name=name,
        direction=direction,
        horizon=horizon,
        confidence=conf,
        conviction=conv,
        veto=veto,
        veto_reason="macro_risk" if veto else None,
        rationale="ok",
        generated_at=now,
        expires_at=now + timedelta(minutes=15),
        inputs_hash="h1",
        error_code=err,
        evaluation_id="eval-1",
    )


def test_consensus_direction_veto_downgrade_and_logging(tmp_path):
    eng = ConsensusEngine()
    now = datetime(2026, 11, 29, 18, 5, tzinfo=IST)

    # Technical POSITIONAL + LLM INTRADAY -> downgrades to INTRADAY
    sig, reason = eng.evaluate(
        "CRUDEOILM", "ENERGY",
        _v("technical", "BULLISH", "POSITIONAL", 0.8),
        _v("llm_gemini", "BULLISH", "INTRADAY", 0.0, "HIGH", False),
        now,
    )
    assert sig is not None and reason == "PASS"
    assert sig.horizon == "INTRADAY"
    assert sig.combined_confidence == 0.8

    # LLM POSITIONAL never upgrades Technical INTRADAY
    sig_up, _ = eng.evaluate(
        "CRUDEOILM", "ENERGY",
        _v("technical", "BULLISH", "INTRADAY", 0.8),
        _v("llm_gemini", "BULLISH", "POSITIONAL", 0.0, "HIGH", False),
        now,
    )
    assert sig_up is not None and sig_up.horizon == "INTRADAY"

    # LLM veto
    sig2, reason2 = eng.evaluate("CRUDEOILM", "ENERGY", _v("technical", "BULLISH"), _v("llm_gemini", "BULLISH", conv="HIGH", veto=True), now)
    assert sig2 is None and reason2 == "LLM_VETO"

    # Direction mismatch
    sig3, reason3 = eng.evaluate("CRUDEOILM", "ENERGY", _v("technical", "BULLISH"), _v("llm_gemini", "BEARISH", conv="HIGH"), now)
    assert sig3 is None and reason3 == "DIRECTION_MISMATCH"

    # LLM failure surfaces as NEUTRAL_GATEWAY + logs error_code
    v_err = _v("llm_gemini", "NEUTRAL", "NONE", 0.0, "LOW", False, err="LLM_TIMEOUT")
    sig4, reason4 = eng.evaluate("CRUDEOILM", "ENERGY", _v("technical", "BULLISH"), v_err, now)
    assert sig4 is None and reason4 == "NEUTRAL_GATEWAY"

    csv_path = tmp_path / "verdict_log.csv"
    log_verdict_csv(csv_path, "eval-1", "CRUDEOILM", _v("technical", "BULLISH"), v_err, "REJECT", reason4, 6000.0, 25.0, 45.0, "ENFORCED", False)
    text = csv_path.read_text(encoding="utf-8")
    assert "LLM_TIMEOUT" in text and "eval-1" in text
