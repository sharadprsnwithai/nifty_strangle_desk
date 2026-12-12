"""Tests for strategy/broker_utils.py shared long/short broker reconciliation helpers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from kiteconnect.exceptions import TokenException

from strategy.broker_utils import (
    get_broker_net_long,
    get_broker_net_position,
    get_broker_net_short,
    reconcile_pre_exit_long,
    reconcile_pre_exit_position,
    reconcile_pre_exit_short,
)


def _mock_kite(net_rows):
    return SimpleNamespace(positions=lambda: {"net": net_rows})


def test_get_broker_net_long_returns_positive_qty_and_weighted_avg():
    kite = _mock_kite(
        [
            {"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": 550, "average_price": 42.0},
            {"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": 550, "average_price": 46.0},
        ]
    )
    qty, avg = get_broker_net_long(kite, "NFO:TATAMOTORS26DEC740CE")
    assert qty == 1100
    assert avg == pytest.approx(44.0)


def test_get_broker_net_long_returns_zero_when_flat_or_short():
    kite = _mock_kite([{"tradingsymbol": "TATAMOTORS26DEC740CE", "quantity": -550, "average_price": 42.0}])
    assert get_broker_net_long(kite, "NFO:TATAMOTORS26DEC740CE") == (0, 0.0)


def test_reconcile_pre_exit_long_handles_flat_partial_and_full():
    flat_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 0}])
    assert reconcile_pre_exit_long(flat_kite, "NFO:ABC", 550, label="BUYER") == (True, 0)

    partial_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 275, "average_price": 10.0}])
    assert reconcile_pre_exit_long(partial_kite, "NFO:ABC", 550, label="BUYER") == (False, 275)

    full_kite = _mock_kite([{"tradingsymbol": "ABC", "quantity": 550, "average_price": 10.0}])
    assert reconcile_pre_exit_long(full_kite, "NFO:ABC", 550, label="BUYER") == (False, 550)


def test_short_wrappers_remain_unchanged():
    kite = _mock_kite([{"tradingsymbol": "NIFTY26DEC24000CE", "quantity": -65, "average_price": 120.0}])
    assert get_broker_net_short(kite, "NFO:NIFTY26DEC24000CE") == (65, 120.0)
    assert reconcile_pre_exit_short(kite, "NFO:NIFTY26DEC24000CE", 130) == (False, 65)


def test_get_broker_net_position_invalid_side_raises():
    kite = _mock_kite([])
    with pytest.raises(ValueError, match="Invalid side"):
        get_broker_net_position(kite, "NFO:ABC", side="INVALID")


def test_reconcile_pre_exit_position_invalid_side_raises():
    kite = _mock_kite([])
    with pytest.raises(ValueError, match="Invalid side"):
        reconcile_pre_exit_position(kite, "NFO:ABC", 100, side="INVALID")


def test_reconcile_pre_exit_position_propagates_token_error():
    def _raise_token():
        raise TokenException("Token expired")

    kite = SimpleNamespace(positions=_raise_token)
    with pytest.raises(TokenException):
        reconcile_pre_exit_long(kite, "NFO:ABC", 100, label="BUYER")


def test_reconcile_pre_exit_position_falls_back_on_non_token_error():
    def _raise_network():
        raise RuntimeError("transient timeout")

    kite = SimpleNamespace(positions=_raise_network)
    assert reconcile_pre_exit_long(kite, "NFO:ABC", 100, label="BUYER") == (False, 100)
    assert reconcile_pre_exit_position(None, "NFO:ABC", 100, side="LONG") == (False, 100)


def test_get_broker_net_position_nets_opposite_rows_and_filters_other_symbols():
    kite = _mock_kite(
        [
            {"tradingsymbol": "ABC", "quantity": 550, "average_price": 40.0},
            {"tradingsymbol": "ABC", "quantity": -200, "average_price": 50.0},
            {"tradingsymbol": "OTHER", "quantity": 999, "average_price": 10.0},
        ]
    )
    assert get_broker_net_long(kite, "NFO:ABC") == (350, pytest.approx(40.0))
    assert get_broker_net_short(kite, "NFO:ABC") == (0, 0.0)
    assert reconcile_pre_exit_short(kite, "NFO:ABC", 100) == (True, 0)
    assert reconcile_pre_exit_long(kite, "NFO:ABC", 500) == (False, 350)


def test_reconcile_pre_exit_empty_net_list_does_not_skip_exit():
    empty_net_kite = _mock_kite([])
    assert reconcile_pre_exit_short(empty_net_kite, "NFO:ABC", 130, label="ORB") == (False, 130)
    assert reconcile_pre_exit_long(empty_net_kite, "NFO:ABC", 550, label="MCX") == (False, 550)
