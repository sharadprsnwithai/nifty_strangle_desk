"""Unit tests for Phase 1 shared utilities: state_store, broker_utils, specs, and holidays."""
from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from kiteconnect.exceptions import TokenException

from strategy.broker_utils import (
    get_broker_net_short,
    reconcile_pre_exit_short,
    strip_exchange_prefix,
)
from strategy.holidays import is_trading_holiday, load_nse_holidays
from strategy.specs import (
    DEFAULT_ATR_MIN_DISTANCE_PTS,
    DEFAULT_DECAY_TARGET_MULT,
    DEFAULT_EXIT_MIN_BUFFER_RS,
    DEFAULT_PORTFOLIO_MAX_LOSS_RS,
    DEFAULT_RECONCILE_INTERVAL_SEC,
    UNDERLYING_SPECS,
    get_underlying_spec,
)
from strategy.state_store import JsonStateStore


def test_json_state_store_roundtrip_and_clear(tmp_path: Path):
    target = tmp_path / "state.json"
    store = JsonStateStore(target, enable_fallback=False)
    assert store.load() is None

    payload = {"date": "2026-12-03", "status": "OPEN", "qty": 65}
    assert store.save(payload) is True
    assert store.load() == payload

    store.clear()
    assert not target.exists()
    assert store.load() is None


def test_json_state_store_fallback_and_corrupt_recovery(tmp_path: Path):
    target = tmp_path / "primary_state_test.json"
    fb_callbacks = []
    store = JsonStateStore(
        target,
        enable_fallback=True,
        on_fallback=lambda primary, err, fb: fb_callbacks.append((primary, err, fb)),
    )
    # Ensure isolated fallback cleanup before/after test
    fb_path = Path(tempfile.gettempdir()) / "trading_state" / target.name
    if fb_path.exists():
        fb_path.unlink()

    try:
        orig_atomic = JsonStateStore._atomic_write_json

        def fail_primary_only(dest: Path, payload: dict) -> None:
            if dest == store.state_file:
                raise PermissionError("read-only mount")
            orig_atomic(dest, payload)

        with patch.object(JsonStateStore, "_atomic_write_json", side_effect=fail_primary_only):
            assert store.save({"status": "OPEN", "ok": True}) is True

        assert len(fb_callbacks) == 1
        assert fb_callbacks[0][2] == fb_path
        assert store.load() == {"status": "OPEN", "ok": True}

        store.clear()
        assert not fb_path.exists()

        # Corrupt JSON loads gracefully as None instead of raising
        target.write_text("{corrupt json", encoding="utf-8")
        assert store.load() is None
    finally:
        if fb_path.exists():
            fb_path.unlink()


def test_broker_utils_strip_and_net_short():
    assert strip_exchange_prefix("NFO:NIFTY26DEC25000CE") == "NIFTY26DEC25000CE"
    assert strip_exchange_prefix(" NIFTY26DEC25000PE ") == "NIFTY26DEC25000PE"

    kite = MagicMock()
    kite.positions.return_value = {
        "net": [
            {"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -65, "average_price": 120.0},
            {"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -65, "average_price": 140.0},
            {"tradingsymbol": "NIFTY26DEC24500PE", "quantity": 65, "average_price": 50.0},
        ]
    }
    qty, avg_px = get_broker_net_short(kite, "NFO:NIFTY26DEC25000CE")
    assert qty == 130
    assert avg_px == pytest.approx(130.0)

    flat_qty, flat_px = get_broker_net_short(kite, "NFO:NIFTY26DEC24500PE")
    assert (flat_qty, flat_px) == (0, 0.0)


def test_reconcile_pre_exit_short_cases():
    kite = MagicMock()
    kite.positions.return_value = {"net": []}
    assert reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC25000CE", 130, label="ORB") == (True, 0)

    kite.positions.return_value = {
        "net": [{"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -65}]
    }
    assert reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC25000CE", 130, label="ORB") == (False, 65)

    kite.positions.return_value = {
        "net": [{"tradingsymbol": "NIFTY26DEC25000CE", "quantity": -195}]
    }
    assert reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC25000CE", 130, label="ORB") == (False, 130)

    kite.positions.side_effect = RuntimeError("network hiccup")
    assert reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC25000CE", 130, label="ORB") == (False, 130)

    kite.positions.side_effect = TokenException("expired")
    with pytest.raises(TokenException):
        reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC25000CE", 130, label="ORB")


def test_specs_lookup_and_defaults():
    nifty = get_underlying_spec("NIFTY")
    assert nifty is not None
    assert nifty == UNDERLYING_SPECS["NIFTY"]
    assert nifty.freeze_qty == 1755
    assert nifty.default_lot_size == 65
    assert get_underlying_spec("NFO:NIFTY26DEC25000PE") == nifty

    bnf = get_underlying_spec("NFO:BANKNIFTY26DEC52000CE")
    assert bnf is not None
    assert bnf.freeze_qty is None
    assert bnf.default_lot_size == 30

    assert get_underlying_spec("FINNIFTY") is None
    assert DEFAULT_EXIT_MIN_BUFFER_RS == 1.5
    assert DEFAULT_DECAY_TARGET_MULT == 0.20
    assert DEFAULT_ATR_MIN_DISTANCE_PTS == 150.0
    assert DEFAULT_PORTFOLIO_MAX_LOSS_RS == 10000.0
    assert DEFAULT_RECONCILE_INTERVAL_SEC == 60.0


def test_holidays_custom_json_override_and_corrupt_fallback(tmp_path: Path):
    custom_day = date(2027, 4, 15)
    holiday_file = tmp_path / "nse_holidays.json"
    holiday_file.write_text(
        json.dumps({"holidays": [{"date": "2027-04-15", "name": "Special Settlement Holiday"}]}),
        encoding="utf-8",
    )

    loaded = load_nse_holidays(extra_file=holiday_file)
    assert loaded[custom_day] == "Special Settlement Holiday"

    is_hol, reason = is_trading_holiday(custom_day, extra_file=holiday_file)
    assert is_hol is True
    assert reason == "NSE Holiday: Special Settlement Holiday"

    holiday_file.write_text("{not valid json", encoding="utf-8")
    fallback_loaded = load_nse_holidays(extra_file=holiday_file)
    assert date(2026, 1, 26) in fallback_loaded
    assert custom_day not in fallback_loaded
