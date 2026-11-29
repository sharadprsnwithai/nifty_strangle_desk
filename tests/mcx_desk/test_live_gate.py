from strategy.mcx_desk.config import load_config
from strategy.mcx_desk.live_gate import check_live_gates


def test_live_gates_reject_when_requirements_missing(tmp_path):
    cfg = load_config()
    preflight = tmp_path / "preflight.json"
    details = tmp_path / "details.csv"

    # 1. No preflight, no IV history, no paper trades
    ok, failures = check_live_gates(cfg, preflight_path=preflight, details_csv=details, iv_store=None)
    assert ok is False
    assert any("PREFLIGHT" in f for f in failures)
    assert any("LIVE_ENABLED" in f for f in failures)
    assert any("TRADES" in f for f in failures)
