from strategy.mcx_desk.iv_store import IvStore


def test_iv_store_enforces_iv_rv_from_day_one_and_matches_dte(tmp_path):
    store = IvStore(tmp_path / "iv.json", min_history_sessions=5)
    # Record 4 sessions (still in warm-up) at DTE ~15, plus 1 outlier at DTE 45
    for i, iv in enumerate([0.20, 0.25, 0.30, 0.35]):
        store.record_iv("CRUDEOILM", f"2026-11-0{i+1}", iv, dte=15)
    store.record_iv("CRUDEOILM", "2026-11-01", 0.90, dte=45)

    # During warm-up: IV/RV < 1.0 MUST still reject!
    ok, reason, mode = store.passes_filter("CRUDEOILM", 0.20, 0.30, min_pct=40.0, min_iv_rv=1.0)
    assert ok is False
    assert reason == "IV_BELOW_RV"
    assert mode == "WARMUP"

    # During warm-up: IV/RV >= 1.0 passes in WARMUP mode
    ok2, reason2, mode2 = store.passes_filter("CRUDEOILM", 0.32, 0.30, min_pct=40.0, min_iv_rv=1.0)
    assert ok2 is True
    assert reason2 == "WARMUP_IV_RV_OK"
    assert mode2 == "WARMUP"

    # 5th session completes warm-up
    store.record_iv("CRUDEOILM", "2026-11-05", 0.40, dte=16)
    # DTE-matched percentile ignores the 0.90 outlier at DTE 45
    pct = store.iv_percentile("CRUDEOILM", 0.32, dte=15)
    assert pct is not None and 50.0 <= pct <= 70.0

    # Reload from disk preserves history
    reloaded = IvStore(tmp_path / "iv.json", min_history_sessions=5)
    ok3, reason3, mode3 = reloaded.passes_filter("CRUDEOILM", 0.22, 0.20, min_pct=40.0, min_iv_rv=1.0)
    assert ok3 is False
    assert reason3 == "IV_PERCENTILE_LOW"
    assert mode3 == "ENFORCED"
